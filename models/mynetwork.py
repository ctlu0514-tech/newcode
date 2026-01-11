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

# 定义双域注意力机制模块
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
        print(channel_att.shape)
        print(x.shape)
        x = x * channel_att
        # 空间注意力
        spatial_att = self.spatial_attention(x)
        print(spatial_att.shape)
        x = x * spatial_att
        return x

# 定义多分支卷积（MB conv）块
class MBConv3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MBConv3D, self).__init__()
        self.branch1 = nn.Sequential(
            ACB3D(in_channels, out_channels, kernel_size=3),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.branch2 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1),
            ACB3D(out_channels, out_channels, kernel_size=3),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        self.branch3 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1),
            nn.MaxPool3d(kernel_size=3, stride=1, padding=1),
            ACB3D(out_channels, out_channels, kernel_size=3),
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

# 定义卷积 - 池化（C - P）块
class CPBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CPBlock3D, self).__init__()
        self.conv = ACB3D(in_channels, out_channels, kernel_size=3)  # 调整输入通道数与MBConv3D输出匹配
        self.pool = nn.MaxPool3d(kernel_size=1)
        self.bn_relu = nn.Sequential(
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        residual = x
        x = self.conv(x)
        x = self.pool(x)
        x = self.bn_relu(x)
        print(x.shape)
        print(residual.shape)
        x = x + residual
        return x

# 定义多分支池化（MB pool）块
class MBPool3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MBPool3D, self).__init__()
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
        branch2_out = self.branch2(x)
        branch3_out = self.branch3(x)
        out = torch.cat([branch1_out, branch2_out, branch3_out], dim=1)
        out = self.concat(out)
        return out

# 定义多模态信息融合模块
class MultiModalFusion3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiModalFusion3D, self).__init__()
        self.fusion_conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)  # 调整输入通道数与前面模块输出匹配
        self.mb_reduction = nn.Sequential(
            MBConv3D(out_channels, out_channels),
            MBPool3D(out_channels, out_channels)
        )

    def forward(self, x):
        x = self.fusion_conv(x)
        x = self.mb_reduction(x)
        return x

# 定义整体网络
class MyNetwork(nn.Module):
    def __init__(self, num_classes):
        super(MyNetwork, self).__init__()
        # 双域注意力机制
        self.attention = DualDomainAttention3D(5)  # 5个模态
        # 多尺度特征提取模块
        self.mb_conv1 = MBConv3D(5, 32)  # 5个模态输入，输出32通道（根据修改后的通道数设置）
        self.cp_block1 = CPBlock3D(32, 32)  # 调整输入通道数与MBConv3D输出匹配
        self.cp_block2 = CPBlock3D(32, 32)
        self.mb_pool1 = MBPool3D(32, 64)
        # 多模态信息融合模块
        self.mm_fusion = MultiModalFusion3D(64 * 3, 128)  # 融合3个尺度的特征图（根据修改后的通道数调整）
        # 分类器
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        # 注意力机制
        x = self.attention(x)
        # 多尺度特征提取
        x1 = self.mb_conv1(x)
        x2 = self.cp_block1(x1)
        x3 = self.cp_block2(x2)
        x4 = self.mb_pool1(x3)
        # 多模态信息融合
        x_fusion = self.mm_fusion(torch.cat([x2, x3, x4], dim=1))
        # 全局平均池化
        x_fusion = nn.functional.adaptive_avg_pool3d(x_fusion, (1, 1, 1))
        x_fusion = x_fusion.view(x_fusion.size(0), -1)
        # 分类
        out = self.classifier(x_fusion)
        return out