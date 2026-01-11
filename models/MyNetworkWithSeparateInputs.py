import torch
import torch.nn as nn

# 定义3D不对称卷积块（ACB）
class ACB3D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super(ACB3D, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=(kernel_size, 1, 1), stride=(stride, 1, 1), padding=(kernel_size // 2, 0, 0))
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=(1, kernel_size, 1), stride=(1, stride, 1), padding=(0, kernel_size // 2, 0))
        self.conv3 = nn.Conv3d(out_channels, out_channels, kernel_size=(1, 1, kernel_size), stride=(1, 1, stride), padding=(0, 0, kernel_size // 2))

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return x

# 定义双域注意力机制模块（可根据需要为每个模态单独使用或共享）
class DualDomainAttention3D(nn.Module):
    def __init__(self, in_channels):
        super(DualDomainAttention3D, self).__init__()
        # 通道注意力部分（修改通道数相关设置）
        self.channel_attention = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=1),  # 将输出通道数修改为32
            ACB3D(64, 64, kernel_size=3),
            nn.AvgPool3d(kernel_size=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.Conv3d(64, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        # 空间注意力部分
        self.spatial_attention = nn.Sequential(
            nn.Conv3d(in_channels, 1, kernel_size=1),
            nn.AvgPool3d(kernel_size=1),
            nn.Conv3d(1, 1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(1, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 通道注意力
        channel_att = self.channel_attention(x)
        x = x * channel_att
        # 空间注意力
        spatial_att = self.spatial_attention(x)
        x = x * spatial_att
        return x

# 定义多分支卷积（MB conv）块（为每个模态单独使用）
class MBConv3DForModal(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MBConv3DForModal, self).__init__()
        self.branch1 = nn.Sequential(
            ACB3D(in_channels, out_channels, kernel_size=3, stride=2),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.branch2 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1),
            ACB3D(out_channels, out_channels, kernel_size=3, stride=2),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.branch3 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1),
            nn.MaxPool3d(kernel_size=3, stride=1, padding=1),
            ACB3D(out_channels, out_channels, kernel_size=3, stride=2),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.concat = nn.Conv3d(out_channels * 3, out_channels, kernel_size=1)

    def forward(self, x):
        branch1_out = self.branch1(x)
        branch2_out = self.branch2(x)
        branch3_out = self.branch3(x)
        out = torch.cat([branch1_out, branch2_out, branch3_out], dim=1)
        out = self.concat(out)
        return out

# 定义卷积 - 池化（C - P）块（为每个模态单独使用）
class CPBlock3DForModal(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CPBlock3DForModal, self).__init__()
        self.conv = ACB3D(in_channels, out_channels, kernel_size=3, stride=2)  # 调整输入通道数与MBConv3D输出匹配
        self.pool = nn.MaxPool3d(kernel_size=1)
        self.bn_relu = nn.Sequential(
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        #residual = x
        x = self.conv(x)
        x = self.pool(x)
        x = self.bn_relu(x)
        #x = x + residual
        return x

# 定义多分支池化（MB pool）块（为每个模态单独使用）
class MBPool3DForModal(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MBPool3DForModal, self).__init__()
        self.branch1 = nn.Sequential(
            nn.AvgPool3d(kernel_size=(1,8,8)),
            nn.Conv3d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.branch2 = nn.Sequential(
            ACB3D(in_channels, out_channels, kernel_size=3),
            nn.AvgPool3d(kernel_size=(1,8,8)),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.branch3 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=(1, 8, 8)),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.concat = nn.Conv3d(out_channels * 3, out_channels, kernel_size=1)

    def forward(self, x):
        branch1_out = self.branch1(x)
        #print(branch1_out.shape)
        branch2_out = self.branch2(x)
        #print(branch2_out.shape)
        branch3_out = self.branch3(x)
        #print(branch3_out.shape)
        out = torch.cat([branch1_out, branch2_out, branch3_out], dim=1)
        out = self.concat(out)
        return out

class MBPool3DForModal2(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MBPool3DForModal2, self).__init__()
        self.branch1 = nn.Sequential(
            nn.AvgPool3d(kernel_size=(1,4,4)),
            nn.Conv3d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.branch2 = nn.Sequential(
            ACB3D(in_channels, out_channels, kernel_size=3),
            nn.AvgPool3d(kernel_size=(1,4,4)),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.branch3 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=(1, 4, 4)),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.concat = nn.Conv3d(out_channels * 3, out_channels, kernel_size=1)

    def forward(self, x):
        branch1_out = self.branch1(x)
        #print(branch1_out.shape)
        branch2_out = self.branch2(x)
        #print(branch2_out.shape)
        branch3_out = self.branch3(x)
        #print(branch3_out.shape)
        out = torch.cat([branch1_out, branch2_out, branch3_out], dim=1)
        out = self.concat(out)
        return out

class MBPool3DForModal3(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MBPool3DForModal3, self).__init__()
        self.branch1 = nn.Sequential(
            nn.AvgPool3d(kernel_size=1),
            nn.Conv3d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.branch2 = nn.Sequential(
            ACB3D(in_channels, out_channels, kernel_size=3),
            nn.AvgPool3d(kernel_size=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.branch3 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.concat = nn.Conv3d(out_channels * 3, out_channels, kernel_size=1)

    def forward(self, x):
        branch1_out = self.branch1(x)
        #print(branch1_out.shape)
        branch2_out = self.branch2(x)
        #print(branch2_out.shape)
        branch3_out = self.branch3(x)
        #print(branch3_out.shape)
        out = torch.cat([branch1_out, branch2_out, branch3_out], dim=1)
        out = self.concat(out)
        return out

# 定义多模态信息融合模块（融合各模态分支的输出）
class MultiModalFusion3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiModalFusion3D, self).__init__()
        self.fusion_conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)  # 调整输入通道数与前面模块输出匹配
        self.mb_reduction = nn.Sequential(
            MBConv3DForModal(out_channels, out_channels),
            MBPool3DForModal(out_channels, out_channels)
        )

    def forward(self, modal1_output, modal2_output, modal3_output, modal4_output, modal5_output):
        # 先将各模态输出在通道维度上拼接
        x = torch.cat([modal1_output, modal2_output, modal3_output, modal4_output, modal5_output], dim=1)
        x = self.fusion_conv(x)
        x = self.mb_reduction(x)
        return x
    
class MultiModalFusion3D2(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiModalFusion3D2, self).__init__()
        self.fusion_conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)  # 调整输入通道数与前面模块输出匹配
        self.mb_reduction = nn.Sequential(
            MBConv3DForModal(out_channels, out_channels),
            MBPool3DForModal2(out_channels, out_channels)
        )

    def forward(self, modal1_output, modal2_output, modal3_output, modal4_output, modal5_output):
        # 先将各模态输出在通道维度上拼接
        x = torch.cat([modal1_output, modal2_output, modal3_output, modal4_output, modal5_output], dim=1)
        x = self.fusion_conv(x)
        x = self.mb_reduction(x)
        return x

class MultiModalInfoFusion3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiModalInfoFusion3D, self).__init__()
        self.fusion_conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)  # 调整输入通道数与前面模块输出匹配
        self.mb_reduction = nn.Sequential(
            MBConv3DForModal(out_channels, out_channels),
            MBPool3DForModal3(out_channels, out_channels)
        )

    def forward(self, modal1_output, modal2_output, modal3_output, modal4_output, modal5_output, modals_x2, modals_x3):
        # 先将各模态输出在通道维度上拼接
        x = torch.cat([modal1_output, modal2_output, modal3_output, modal4_output, modal5_output, modals_x2, modals_x3], dim=1)
        x = self.fusion_conv(x)
        x = self.mb_reduction(x)
        return x

# 定义整体网络
class MyNetworkWithSeparateInputs(nn.Module):
    def __init__(self, num_classes):
        super(MyNetworkWithSeparateInputs, self).__init__()
        # 为每个模态定义双域注意力机制（可选择共享或不共享）
        self.attention_modal1 = DualDomainAttention3D(1)  # 假设每个模态数据为单通道（可根据实际情况调整）
        self.attention_modal2 = DualDomainAttention3D(1)
        self.attention_modal3 = DualDomainAttention3D(1)
        self.attention_modal4 = DualDomainAttention3D(1)
        self.attention_modal5 = DualDomainAttention3D(1)
        # 为每个模态定义多尺度特征提取模块
        self.mb_conv1_modal1 = MBConv3DForModal(1, 64)  # 输入通道为1（单模态），输出32通道
        self.mb_conv1_modal2 = MBConv3DForModal(1, 64)
        self.mb_conv1_modal3 = MBConv3DForModal(1, 64)
        self.mb_conv1_modal4 = MBConv3DForModal(1, 64)
        self.mb_conv1_modal5 = MBConv3DForModal(1, 64)
        self.cp_block1_modal1 = CPBlock3DForModal(64, 64)
        self.cp_block1_modal2 = CPBlock3DForModal(64, 64)
        self.cp_block1_modal3 = CPBlock3DForModal(64, 64)
        self.cp_block1_modal4 = CPBlock3DForModal(64, 64)
        self.cp_block1_modal5 = CPBlock3DForModal(64, 64)
        self.cp_block2_modal1 = CPBlock3DForModal(64, 64)
        self.cp_block2_modal2 = CPBlock3DForModal(64, 64)
        self.cp_block2_modal3 = CPBlock3DForModal(64, 64)
        self.cp_block2_modal4 = CPBlock3DForModal(64, 64)
        self.cp_block2_modal5 = CPBlock3DForModal(64, 64)
        self.mb_pool1_modal1 = MBPool3DForModal(64, 64)
        self.mb_pool1_modal2 = MBPool3DForModal(64, 64)
        self.mb_pool1_modal3 = MBPool3DForModal(64, 64)
        self.mb_pool1_modal4 = MBPool3DForModal(64, 64)
        self.mb_pool1_modal5 = MBPool3DForModal(64, 64)
        # 多模态信息融合模块
        self.mm_fusion = MultiModalFusion3D(64 * 5, 64)  # 融合5个模态的特征图（每个模态128通道）
        self.mm_fusion2 = MultiModalFusion3D2(64 * 5, 64)
        self.mm_fusion_total = MultiModalInfoFusion3D(64 * 7, 64 * 7)
        # 分类器
        #self.dropout = nn.Dropout(p=0.25)
        self.classifier = nn.Linear(64 * 7, num_classes)
        #self.softmax = nn.Softmax(dim=1)

    def forward(self, modal1_input, modal2_input, modal3_input, modal4_input, modal5_input):
        # 对每个模态应用注意力机制和多尺度特征提取
        modal1_x = self.attention_modal1(modal1_input)
        #print(modal1_x.shape)
        modal1_x1 = self.mb_conv1_modal1(modal1_x)
        #print(modal1_x1.shape)
        modal1_x2 = self.cp_block1_modal1(modal1_x1)
        #print(modal1_x2.shape)
        modal1_x3 = self.cp_block2_modal1(modal1_x2)
        #print(modal1_x3.shape)
        modal1_x4 = self.mb_pool1_modal1(modal1_x3)
        #print(modal1_x4.shape)

        modal2_x = self.attention_modal2(modal2_input)
        modal2_x1 = self.mb_conv1_modal2(modal2_x)
        modal2_x2 = self.cp_block1_modal2(modal2_x1)
        modal2_x3 = self.cp_block2_modal2(modal2_x2)
        modal2_x4 = self.mb_pool1_modal2(modal2_x3)

        modal3_x = self.attention_modal3(modal3_input)
        modal3_x1 = self.mb_conv1_modal3(modal3_x)
        modal3_x2 = self.cp_block1_modal3(modal3_x1)
        modal3_x3 = self.cp_block2_modal3(modal3_x2)
        modal3_x4 = self.mb_pool1_modal3(modal3_x3)

        modal4_x = self.attention_modal4(modal4_input)
        modal4_x1 = self.mb_conv1_modal4(modal4_x)
        modal4_x2 = self.cp_block1_modal4(modal4_x1)
        modal4_x3 = self.cp_block2_modal4(modal4_x2)
        modal4_x4 = self.mb_pool1_modal4(modal4_x3)

        modal5_x = self.attention_modal5(modal5_input)
        modal5_x1 = self.mb_conv1_modal5(modal5_x)
        modal5_x2 = self.cp_block1_modal5(modal5_x1)
        modal5_x3 = self.cp_block2_modal5(modal5_x2)
        modal5_x4 = self.mb_pool1_modal5(modal5_x3)

        modals_x2 = self.mm_fusion(modal1_x2, modal2_x2, modal3_x2, modal4_x2, modal5_x2)
        #print(modals_x2.shape)
        modals_x3 = self.mm_fusion2(modal1_x3, modal2_x3, modal3_x3, modal4_x3, modal5_x3)
        #print(modals_x3.shape)

        #print(modal1_x4.shape)
        #print(modal2_x4.shape)
        #print(modal3_x4.shape)
        #print(modal4_x4.shape)
        #print(modal5_x4.shape)


        # 融合各模态特征
        x_fusion = self.mm_fusion_total(modal1_x4, modal2_x4, modal3_x4, modal4_x4, modal5_x4, modals_x2, modals_x3)

        # 全局平均池化
        x_fusion = nn.functional.adaptive_avg_pool3d(x_fusion, (1, 1, 1))
        x_fusion = x_fusion.view(x_fusion.size(0), -1)
        #x_fusion = self.dropout(x_fusion)

        # 分类
        out = self.classifier(x_fusion)
        #out = self.softmax(out)
        return out