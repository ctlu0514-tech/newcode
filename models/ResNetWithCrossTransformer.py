import math
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

def get_inplanes():
    return [64, 128, 256, 512]

class hswish(nn.Module):
    def forward(self, x):
        out = x * F.relu6(x + 3, inplace=True) / 6
        return out

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv3x3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out

class Bottleneck_MHSA(nn.Module):
    expansion = 4
    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv1x1x1(in_planes, planes)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = MHSA(n_dims=planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = conv1x1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm3d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out
    
    
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv1x1x1(in_planes, planes)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = conv3x3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = conv1x1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm3d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)

        return out


#SE
class SEModule(nn.Module):

    def __init__(self, channels, reduction, kernel_size):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Conv3d(channels, channels // reduction, kernel_size=1,
                             padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv3d(channels // reduction, channels, kernel_size=1,
                             padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        module_input = x
        x = self.avg_pool(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return module_input * x
    
class addse_BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv3x3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride = stride
        self.se = SEModule(planes, 16, 7)

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)
        out = self.se(out)
        out += residual
        out = self.relu(out)

        return out

class addse_Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv1x1x1(in_planes, planes)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = conv3x3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = conv1x1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm3d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.se = SEModule(planes * self.expansion, 16, 7)

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.downsample is not None:
            residual = self.downsample(x)
        out = self.se(out)
        out += residual
        out = self.relu(out)

        return out

#CBAM
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        self.fc1 = nn.Conv3d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv3d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv3d(2, 1, kernel_size, padding=padding, bias=False)  # 7,3     3,1
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x_out = x * self.ca(x)
        x_out = x_out * self.sa(x_out)
        return x_out
    
class addcbam_BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv3x3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride = stride
        self.cbam = CBAM(planes, 16, 7)


    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.cbam(out)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.cbam(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

# NAM
class NAM(nn.Module):
    def __init__(self, channels=4, t=16):
        super(NAM, self).__init__()
        self.channels = channels
        self.bn2 = nn.BatchNorm3d(self.channels)

    def forward(self, x):
        residual = x
        x = self.bn2(x)
        weight_bn = self.bn2.weight.abs() / torch.sum(self.bn2.weight.abs())
        x = x.permute(0, 4, 2, 3, 1).contiguous()
        x = torch.mul(weight_bn, x)
        x = x.permute(0, 4, 2, 1, 3).contiguous()
        x = torch.sigmoid(x) * residual

        return x
    
class addnam_BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv3x3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride = stride
        self.nam = NAM(channels=planes)


    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)
        out = self.nam(out)
        out += residual
        out = self.relu(out)

        return out

# AFF
class AFF(nn.Module):
    '''
    多特征融合 AFF
    '''
    def __init__(self, channels=64, r=4):
        super(AFF, self).__init__()
        inter_channels = int(channels // r)

        self.local_att = nn.Sequential(
            nn.Conv3d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm3d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm3d(channels),
        )

        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm3d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm3d(channels),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, residual):
        xa = x + residual
        xl = self.local_att(xa)
        xg = self.global_att(xa)
        xlg = xl + xg
        wei = self.sigmoid(xlg)

        xo = 2 * x * wei + 2 * residual * (1 - wei)
        return xo

class addAFF_Bottleneck(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv1x1x1(in_planes, planes)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = conv3x3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = conv1x1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm3d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.aff = AFF(channels=planes)


    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)
        out = self.aff(out, residual)
        out += residual
        out = self.relu(out)

        return out

class addAFF_BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv3x3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride = stride
        self.aff = AFF(channels=planes)


    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)
        out = self.aff(out, residual)
        out += residual
        out = self.relu(out)

        return out



def conv3x3x3(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes,
                     out_planes,
                     kernel_size=3,
                     stride=stride,
                     padding=1,
                     bias=False)


def conv1x1x1(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes,
                     out_planes,
                     kernel_size=1,
                     stride=stride,
                     bias=False)
    
    

class MHSA(nn.Module):
    def __init__(self, n_dims, width=14, height=14, depth=14, heads=4):
        super(MHSA, self).__init__()
        self.heads = heads

        self.query = nn.Conv3d(n_dims, n_dims, kernel_size=1)
        self.key = nn.Conv3d(n_dims, n_dims, kernel_size=1)
        self.value = nn.Conv3d(n_dims, n_dims, kernel_size=1)

        self.rel_h = nn.Parameter(torch.randn([1, heads, n_dims // heads, 1, height, depth]), requires_grad=True)
        self.rel_w = nn.Parameter(torch.randn([1, heads, n_dims // heads, width, 1, depth]), requires_grad=True)
        self.rel_d = nn.Parameter(torch.randn([1, heads, n_dims // heads, width, height, 1]), requires_grad=True)

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        n_batch, C, width, height, depth = x.size()
        q = self.query(x).view(n_batch, self.heads, C // self.heads, -1)
        k = self.key(x).view(n_batch, self.heads, C // self.heads, -1)
        v = self.value(x).view(n_batch, self.heads, C // self.heads, -1)

        content_content = torch.matmul(q.permute(0, 1, 3, 2), k)
        c1, c2, c3, c4 = content_content.size()
        
        content_position = (self.rel_h + self.rel_w + self.rel_d).view(1, self.heads, C // self.heads, -1).permute(0, 1, 3, 2)
        content_position = torch.matmul(content_position, q)
        content_position = content_position if (content_content.shape == content_position.shape) else content_position[:, :, :c3, ]
        assert (content_content.shape == content_position.shape)
        
        
        energy = content_content + content_position
        attention = self.softmax(energy)

        out = torch.matmul(v, attention.permute(0, 1, 3, 2))
        out = out.view(n_batch, C, width, height, depth)

        return out

'''
class CrossTransformerFusion(nn.Module):
    def __init__(self, d_model, nhead, num_layers):
        super(CrossTransformerFusion, self).__init__()
        # 定义两个Transformer编码器层，分别用于处理两个分支
        self.transformer_branch1 = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead)
        self.transformer_branch2 = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead)
        # 定义Transformer编码器
        self.transformer_encoder1 = nn.TransformerEncoder(self.transformer_branch1, num_layers=num_layers)
        self.transformer_encoder2 = nn.TransformerEncoder(self.transformer_branch2, num_layers=num_layers)
        # 定义用于融合两个分支的线性层
        self.fusion_layer = nn.Linear(d_model * 2, d_model)

    def forward(self, branch1, branch2):
        # 调整分支1的形状以适应Transformer输入
        #print(branch1.shape)
        branch1 = rearrange(branch1, 'b c h w -> (b h w) c')
        #print(branch1.shape)
        # 通过Transformer编码器1处理分支1
        branch1 = self.transformer_encoder1(branch1)
        #print(branch1.shape)
        # 调整回原始形状
        branch1 = rearrange(branch1, '(b h w) c -> b c h w', b=branch1.size(0), h=1, w=1)
        branch1 = branch1.view(branch1.size(0), -1)

        # 调整分支2的形状以适应Transformer输入（如果需要，根据branch2的实际形状调整）
        branch2 = rearrange(branch2, 'b c h w -> (b h w) c')
        # 通过Transformer编码器2处理分支2
        branch2 = self.transformer_encoder2(branch2)
        # 调整回原始形状
        branch2 = rearrange(branch2, '(b h w) c -> b c h w', b=branch2.size(0), h=1, w=1)
        branch2 = branch2.view(branch2.size(0), -1)  # 将特征维度调整为d_model

        # 拼接两个分支的特征
        fused = torch.cat([branch1, branch2], dim=1)
        #print(branch1.shape)
        #print(branch2.shape)
        #print(fused.shape)
        # 通过融合线性层
        fused = self.fusion_layer(fused)
        return fused
'''

class CrossBranchAttention(nn.Module):
    def __init__(self, d_model):
        super(CrossBranchAttention, self).__init__()
        # 使用二维卷积来生成Q, K, V
        self.query_conv = nn.Conv2d(d_model, d_model, kernel_size=1)
        self.key_conv = nn.Conv2d(d_model, d_model, kernel_size=1)
        self.value_conv = nn.Conv2d(d_model, d_model, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x1, x2):
        # 计算query, key, value
        Q1 = self.query_conv(x1).view(x1.size(0), x1.size(1), -1).permute(0, 2, 1)
        K1 = self.key_conv(x1).view(x1.size(0), x1.size(1), -1).permute(0, 2, 1)
        V1 = self.value_conv(x1).view(x1.size(0), x1.size(1), -1).permute(0, 2, 1)

        Q2 = self.query_conv(x2).view(x2.size(0), x2.size(1), -1).permute(0, 2, 1)
        K2 = self.key_conv(x2).view(x2.size(0), x2.size(1), -1).permute(0, 2, 1)
        V2 = self.value_conv(x2).view(x2.size(0), x2.size(1), -1).permute(0, 2, 1)

        # 跨分支注意力
        attention1_to_2 = torch.matmul(Q1, K2.transpose(-2, -1))
        attention2_to_1 = torch.matmul(Q2, K1.transpose(-2, -1))

        # 应用softmax并计算加权和
        out1 = torch.matmul(self.softmax(attention1_to_2), V2).permute(0, 2, 1).view(x1.size(0), x1.size(1), x1.size(2), x1.size(3))
        out2 = torch.matmul(self.softmax(attention2_to_1), V1).permute(0, 2, 1).view(x2.size(0), x2.size(1), x2.size(2), x2.size(3))

        return out1, out2

class CrossTransformerFusion(nn.Module):
    def __init__(self, d_model, nhead, num_layers):
        super(CrossTransformerFusion, self).__init__()
        self.cross_branch_attention = CrossBranchAttention(d_model)
        # 定义两个Transformer编码器层，分别用于处理两个分支
        self.transformer_branch1 = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead)
        self.transformer_branch2 = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead)
        # 定义Transformer编码器
        self.transformer_encoder1 = nn.TransformerEncoder(self.transformer_branch1, num_layers=num_layers)
        self.transformer_encoder2 = nn.TransformerEncoder(self.transformer_branch2, num_layers=num_layers)
        # 定义用于融合两个分支的线性层
        self.fusion_layer = nn.Linear(d_model * 2, d_model)

    def forward(self, branch1, branch2):
        branch1, branch2 = self.cross_branch_attention(branch1, branch2)
        # 调整分支1的形状以适应Transformer输入
        branch1 = rearrange(branch1, 'b c h w -> (b h w) c')
        # 通过Transformer编码器1处理分支1
        branch1 = self.transformer_encoder1(branch1)
        # 调整回原始形状
        branch1 = rearrange(branch1, '(b h w) c -> b c h w', b=branch1.size(0), h=1, w=1)
        branch1 = branch1.view(branch1.size(0), -1)

        # 调整分支2的形状以适应Transformer输入（如果需要，根据branch2的实际形状调整）
        branch2 = rearrange(branch2, 'b c h w -> (b h w) c')
        # 通过Transformer编码器2处理分支2
        branch2 = self.transformer_encoder2(branch2)
        # 调整回原始形状
        branch2 = rearrange(branch2, '(b h w) c -> b c h w', b=branch2.size(0), h=1, w=1)
        branch2 = branch2.view(branch2.size(0), -1)

        # 融合两个分支的注意力特征
        fused = torch.cat([branch1, branch2], dim=-1)
        # 通过融合线性层
        fused = self.fusion_layer(fused)
        return fused

class ResNetWithCrossTransformer(nn.Module):
    def __init__(self, block, layers, block_inplanes, n_input_channels=1, conv1_t_size=7, conv1_t_stride=1, no_max_pool=False, shortcut_type='B', widen_factor=1.0, n_classes=2):
        super().__init__()
        block_inplanes = [int(x * widen_factor) for x in block_inplanes]

        self.in_planes = block_inplanes[0]
        self.no_max_pool = no_max_pool

        # 为每个模态创建独立的conv1层和bn1层
        self.conv1_list = nn.ModuleList([
            nn.Conv3d(n_input_channels,
                      self.in_planes,
                      kernel_size=(conv1_t_size, 7, 7),
                      stride=(conv1_t_stride, 2, 2),
                      padding=(conv1_t_size // 2, 3, 3),
                      bias=False)
            for _ in range(5)
        ])

        self.bn1_list = nn.ModuleList([
            nn.BatchNorm3d(self.in_planes) for _ in range(5)
        ])

        self.relu = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(
            block,
            block_inplanes[0],
            layers[0],
            shortcut_type)

        self.layer2 = self._make_layer(
            block,
            block_inplanes[1],
            layers[1],
            shortcut_type,
            stride=2)

        self.layer3 = self._make_layer(
            block,
            block_inplanes[2],
            layers[2],
            shortcut_type,
            stride=2)

        self.layer4 = self._make_layer(
            block,
            block_inplanes[3],
            layers[3],
            shortcut_type,
            stride=1)

        #self.dropout = nn.Dropout(p=0.65)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))

        self.adjust_channel = conv1x1x1(6144,2048)
        self.adjust_channel2 = conv1x1x1(4096,2048)

        # 定义交叉Transformer融合模块
        self.cross_transformer_fusion = CrossTransformerFusion(2048, 8, 2)  # 根据ResNet输出特征维度调整参数
        self.fc = nn.Linear(2048, n_classes)  # 根据融合后的特征维度调整

        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight,
                                        mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _downsample_basic_block(self, x, planes, stride):
        out = F.avg_pool3d(x, kernel_size=1, stride=stride)
        zero_pads = torch.zeros(out.size(0), planes - out.size(1), out.size(2),
                                out.size(3), out.size(4))
        if isinstance(out.data, torch.cuda.FloatTensor):
            zero_pads = zero_pads.cuda()

        out = torch.cat([out.data, zero_pads], dim=1)

        return out

    def _make_layer(self, block, planes, blocks, shortcut_type, stride=1):
        downsample = None
        if stride!= 1 or self.in_planes!= planes * block.expansion:
            if shortcut_type == 'A':
                downsample = partial(self._downsample_basic_block,
                                     planes=planes * block.expansion,
                                     stride=stride)
            else:
                downsample = nn.Sequential(
                    conv1x1x1(self.in_planes, planes * block.expansion, stride),
                    nn.BatchNorm3d(planes * block.expansion))

        layers = []
        layers.append(
            block(in_planes=self.in_planes,
                  planes=planes,
                  stride=stride,
                  downsample=downsample))
        self.in_planes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.in_planes, planes))

        return nn.Sequential(*layers)



    def forward(self, modal1, modal2, modal3, modal4, modal5):
        # 分别对5个模态进行conv1处理
        x1 = self.conv1_list[0](modal1)
        x1 = self.bn1_list[0](x1)
        x1 = self.relu(x1)

        x2 = self.conv1_list[1](modal2)
        x2 = self.bn1_list[1](x2)
        x2 = self.relu(x2)

        x3 = self.conv1_list[2](modal3)
        x3 = self.bn1_list[2](x3)
        x3 = self.relu(x3)

        x4 = self.conv1_list[3](modal4)
        x4 = self.bn1_list[3](x4)
        x4 = self.relu(x4)

        x5 = self.conv1_list[4](modal5)
        x5 = self.bn1_list[4](x5)
        x5 = self.relu(x5)

        if not self.no_max_pool:
            x1 = self.maxpool(x1)
            x2 = self.maxpool(x2)
            x3 = self.maxpool(x3)
            x4 = self.maxpool(x4)
            x5 = self.maxpool(x5)

        x1 = self.layer1(x1)
        x2 = self.layer1(x2)
        x3 = self.layer1(x3)
        x4 = self.layer1(x4)
        x5 = self.layer1(x5)

        x1 = self.layer2(x1)
        x2 = self.layer2(x2)
        x3 = self.layer2(x3)
        x4 = self.layer2(x4)
        x5 = self.layer2(x5)

        x1 = self.layer3(x1)
        x2 = self.layer3(x2)
        x3 = self.layer3(x3)
        x4 = self.layer3(x4)
        x5 = self.layer3(x5)

        x1 = self.layer4(x1)
        x2 = self.layer4(x2)
        x3 = self.layer4(x3)
        x4 = self.layer4(x4)
        x5 = self.layer4(x5)

        x1 = self.avgpool(x1)
        #print(x1.shape)
        #x1 = x1.squeeze(2)  # 去除深度维度（假设深度为1）
        #print(x1.shape)
        x2 = self.avgpool(x2)
        #x2 = x2.squeeze(2)
        x3 = self.avgpool(x3)
        #x3 = x3.squeeze(2)
        x4 = self.avgpool(x4)
        #x4 = x4.squeeze(2)

        x5 = self.avgpool(x5)
        #x5 = x5.squeeze(2)

        # 分组处理
        #branch1 = torch.cat([x1, x2, x3, x4], dim=1)  # 根据新的形状调整拼接维度
        branch1 = torch.cat([x1, x2, x3], dim=1)
        #print(branch1.shape)
        branch1 = self.adjust_channel(branch1)
        branch1 = branch1.squeeze(2)
        #print(branch1.shape)
        #branch1 = branch1.view(branch1.size(0), -1, 1, 1)  # 调整为适合Transformer输入的形状
        #branch2 = x5
        branch2 = torch.cat([x4,x5], dim=1)
        branch2 = self.adjust_channel2(branch2)
        branch2 = branch2.squeeze(2)
        #print(branch2.shape)

        # 交叉Transformer融合
        fused = self.cross_transformer_fusion(branch1, branch2)

        #fused = self.dropout(fused)

        output = self.fc(fused)
        return output


def ResNet50WithCrossTransformer(input_channels=1, num_classes=2):
    return ResNetWithCrossTransformer(Bottleneck, [3, 4, 6, 3], get_inplanes(), n_input_channels=input_channels, n_classes=num_classes)



