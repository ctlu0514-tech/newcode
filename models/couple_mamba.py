import torch
import torch.nn as nn
import torch.nn.functional as F

class MambaBlock3D(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(MambaBlock3D, self).__init__()
        self.conv_in = nn.Conv3d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv_state = nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv_out = nn.Conv3d(hidden_channels, out_channels, kernel_size=3, padding=1)
        self.norm = nn.BatchNorm3d(hidden_channels)
        self.activation = nn.SiLU()

    def forward(self, x, state):
        x = self.conv_in(x)
        x = self.norm(x)
        x = self.activation(x)
        
        state = self.conv_state(state)
        state = self.norm(state)
        state = self.activation(state)
        
        out = self.conv_out(x + state)
        out = self.activation(out)
        return out, x

class CoupledMamba3D(nn.Module):
    def __init__(self, num_modalities, in_channels, hidden_channels, out_channels, num_classes=2):
        super(CoupledMamba3D, self).__init__()
        self.num_modalities = num_modalities
        self.mamba_blocks = nn.ModuleList([MambaBlock3D(in_channels, hidden_channels, out_channels) for _ in range(num_modalities)])
        self.fusion_conv = nn.Conv3d(num_modalities * out_channels, out_channels, kernel_size=1)
        self.final_conv = nn.Conv3d(out_channels, 1, kernel_size=1)  # Assuming binary classification
        self.fc = nn.Linear(8 * 64 * 64, num_classes)

    def forward(self, *modalities):
        # Initialize states for each modality
        states = [torch.zeros(modality.size(0), self.mamba_blocks[0].conv_state.out_channels, *modality.shape[2:]).to(modality.device) for modality in modalities]
        outputs = []
        
        # Process each modality with its corresponding MambaBlock
        for modality, block, state in zip(modalities, self.mamba_blocks, states):
            out, state = block(modality, state)
            outputs.append(out)
        
        # Concatenate outputs from all modalities
        fused = torch.cat(outputs, dim=1)
        fused = self.fusion_conv(fused)
        fused = F.relu(fused)
        
        # Final convolution for classification
        final_out = self.final_conv(fused)
        final_out = final_out.view(final_out.size(0), -1)
        final_out = self.fc(final_out)
        return F.softmax(final_out, dim=1)

def coupleMamba(num_modalities=5, in_channels = 1, hidden_channels = 64, out_channels = 32, num_classes=2):
    return CoupledMamba3D(num_modalities=num_modalities, in_channels=in_channels, hidden_channels=hidden_channels, out_channels=out_channels, num_classes=num_classes)