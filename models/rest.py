import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial

def get_inplanes():
    return [64, 128, 256, 512]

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

class TransformerModule(nn.Module):
    def __init__(self, in_planes):
        super(TransformerModule, self).__init__()
        self.mhsa = MHSA(n_dims=in_planes)
        self.norm = nn.LayerNorm([in_planes, 1, 4, 4])
        self.feed_forward = nn.Sequential(
            nn.Conv3d(in_planes, in_planes * 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv3d(in_planes * 4, in_planes, kernel_size=1)
        )

    def forward(self, x):
        x = self.norm(x)
        x = self.mhsa(x)
        x = self.feed_forward(x)
        return x

class Rest(nn.Module):
    def __init__(self,
                 block,
                 layers,
                 block_inplanes,
                 n_input_channels=1,
                 conv1_t_size=7,
                 conv1_t_stride=1,
                 no_max_pool=False,
                 shortcut_type='B',
                 widen_factor=1.0,
                 n_classes=2,
                 attention='false'):
        super().__init__()

        block_inplanes = [int(x * widen_factor) for x in block_inplanes]

        self.in_planes = block_inplanes[0]
        self.no_max_pool = no_max_pool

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

        self.dropout = nn.Dropout(p=0.65)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(block_inplanes[3] * block.expansion * 2, n_classes)  # 注意这里的输入维度变化，考虑了两个分支拼接后的维度
        self.softmax = nn.Softmax(dim=1)

        self.transformer = TransformerModule(in_planes=block_inplanes[3] * block.expansion)

        # 用于调整合并后特征的通道数
        self.conv_merge = nn.Conv3d(block_inplanes[3] * block.expansion * 4, block_inplanes[3] * block.expansion, kernel_size=1)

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

    def forward(self, modal1, modal2, modal3, modal4, modal5, feature=None, meta=None):
        # 分支1: 前4个模态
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

        if not self.no_max_pool:
            x1 = self.maxpool(x1)
            x2 = self.maxpool(x2)
            x3 = self.maxpool(x3)
            x4 = self.maxpool(x4)

        x1 = self.layer1(x1)
        x2 = self.layer1(x2)
        x3 = self.layer1(x3)
        x4 = self.layer1(x4)

        x1 = self.layer2(x1)
        x2 = self.layer2(x2)
        x3 = self.layer2(x3)
        x4 = self.layer2(x4)

        x1 = self.layer3(x1)
        x2 = self.layer3(x2)
        x3 = self.layer3(x3)
        x4 = self.layer3(x4)

        x1 = self.layer4(x1)
        x2 = self.layer4(x2)
        x3 = self.layer4(x3)
        x4 = self.layer4(x4)

        # 分支2: 第5个模态
        x5 = self.conv1_list[4](modal5)
        x5 = self.bn1_list[4](x5)
        x5 = self.relu(x5)
        if not self.no_max_pool:
            x5 = self.maxpool(x5)

        x5 = self.layer1(x5)
        x5 = self.layer2(x5)
        x5 = self.layer3(x5)
        x5 = self.layer4(x5)

        # 合并前4个模态的特征
        x_branch1 = torch.cat((x1, x2, x3, x4), dim=1)
        x_branch1 = self.conv_merge(x_branch1)  # 调整通道数
        #x_branch1 = self.avgpool(x_branch1)
        #x_branch1 = x_branch1.view(x_branch1.size(0), -1, 1, 1, 1)  # 调整形状以适应3D卷积

        # 第5个模态的特征
        #x_branch2 = self.avgpool(x5)
        #x_branch2 = x_branch2.view(x_branch2.size(0), -1, 1, 1, 1)

        # 通过Transformer模块
        x_branch1 = self.transformer(x_branch1)
        x_branch2 = self.transformer(x5)

        # 交互：计算两个分支的qkv
        q1 = self.transformer.mhsa.query(x_branch1)
        k1 = self.transformer.mhsa.key(x_branch1)
        v1 = self.transformer.mhsa.value(x_branch1)

        q2 = self.transformer.mhsa.query(x_branch2)
        k2 = self.transformer.mhsa.key(x_branch2)
        v2 = self.transformer.mhsa.value(x_branch2)

        # 计算注意力权重
        attention1 = F.softmax(torch.matmul(q1, k2.transpose(-2, -1)), dim=-1)
        attention2 = F.softmax(torch.matmul(q2, k1.transpose(-2, -1)), dim=-1)

        # 应用注意力权重
        x_branch1 = torch.matmul(attention1, v2)
        x_branch2 = torch.matmul(attention2, v1)

        x_branch1 = self.avgpool(x_branch1)
        x_branch2 = self.avgpool(x_branch2)

        x_branch1 = x_branch1.view(x_branch1.size(0), -1)
        x_branch2 = x_branch2.view(x_branch2.size(0), -1)        

        # 合并两个分支的特征
        x = torch.cat((x_branch1, x_branch2), dim=1)

        # 应用dropout
        x = self.dropout(x)

        # 全连接层
        x = self.fc(x)

        # Softmax分类
        x = self.softmax(x)

        return x
    
def rest50(input_channels=1, num_classes=2):
    return Rest(Bottleneck, [3, 4, 6, 3], get_inplanes(), n_input_channels=input_channels, n_classes=num_classes)
