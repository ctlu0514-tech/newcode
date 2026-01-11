from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F

def get_inplanes():
    return [64, 128, 256, 512]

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

def couple_modalities(modalities, weights, current_modality_index):
        coupled_features = []
        for i, modality in enumerate(modalities):
            if i!= current_modality_index:
                # 只对其他模态根据权重进行加权变换
                weighted_modality = modality * weights[i]
                coupled_features.append(weighted_modality)

        # 将其他模态融合后的结果相加
        coupled_output = sum(coupled_features)

        return coupled_output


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

class ResNet(nn.Module):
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

        self.conv1 = nn.Conv3d(n_input_channels,
                               self.in_planes,
                               
                               kernel_size=(conv1_t_size, 7, 7),
                               stride=(conv1_t_stride, 2, 2),
                               padding=(conv1_t_size // 2, 3, 3),
                               bias=False)
        
        self.bn1 = nn.BatchNorm3d(self.in_planes)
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
        self.fc = nn.Linear(block_inplanes[3] * block.expansion * 5, n_classes)
        self.softmax = nn.Softmax(dim=1)
        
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
        if stride != 1 or self.in_planes != planes * block.expansion:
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

    def _process_modality(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        if not self.no_max_pool:
            x = self.maxpool(x)

        modality_results = []
        for _ in range(5):
            modality_results.append(x)

        # 定义模态融合权重（这里简单示例为均等权重，可根据实验调整）
        weights = [1.0 / 4] * 5
        for i in range(5):
            # 对每个模态，与其他模态进行耦合，传入当前模态索引
            coupled_result = couple_modalities(modality_results, weights, i)
            if i == 0:
                final_coupled_result = coupled_result
            else:
                final_coupled_result += coupled_result

        final_coupled_result /= 5  # 平均融合后的结果

        final_coupled_result = self.layer1(final_coupled_result)

        modality_results = []
        for _ in range(5):
            modality_results.append(final_coupled_result)

        # 再次对每个模态与其他模态进行耦合，传入当前模态索引
        for i in range(5):
            coupled_result = couple_modalities(modality_results, weights, i)
            if i == 0:
                final_coupled_result = coupled_result
            else:
                final_coupled_result += coupled_result

        final_coupled_result /= 5  # 平均融合后的结果

        final_coupled_result = self.layer2(final_coupled_result)

        modality_results = []
        for _ in range(5):
            modality_results.append(final_coupled_result)

        # 继续对每个模态与其他模态进行耦合，传入当前模态索引
        for i in range(5):
            coupled_result = couple_modalities(modality_results, weights, i)
            if i == 0:
                final_coupled_result = coupled_result
            else:
                final_coupled_result += coupled_result

        final_coupled_result /= 5  # 平均融合后的结果

        final_coupled_result = self.layer3(final_coupled_result)

        modality_results = []
        for _ in range(5):
            modality_results.append(final_coupled_result)

        # 最后一次对每个模态与其他模态进行耦合，传入当前模态索引
        for i in range(5):
            coupled_result = couple_modalities(modality_results, weights, i)
            if i == 0:
                final_coupled_result = coupled_result
            else:
                final_coupled_result += coupled_result

        final_coupled_result /= 5  # 平均融合后的结果

        final_coupled_result = self.layer4(final_coupled_result)

        #final_coupled_result = self.avgpool(final_coupled_result)
        #final_coupled_result = final_coupled_result.view(final_coupled_result.size(0), -1)
        #final_coupled_result = self.dropout(final_coupled_result)

        return final_coupled_result

    

    def forward(self, adc_x, dwi_x, t2fs_x, ct_x, pet_x):
        outs = []
        adc_out = self._process_modality(adc_x)
        outs.append(adc_out)
        dwi_out = self._process_modality(dwi_x)
        outs.append(dwi_out)
        t2fs_out = self._process_modality(t2fs_x)
        outs.append(t2fs_out)
        ct_out = self._process_modality(ct_x)
        outs.append(ct_out)
        pet_out = self._process_modality(pet_x)
        outs.append(pet_out)
        
        '''
        distance_loss = 0
        for i in range(4):
            for j in range(i + 1, 5):
                modal_i_features = outs[i].squeeze(1)
                modal_j_features = outs[j].squeeze(1)

                # 归一化处理
                modal_i_features = F.normalize(modal_i_features, p=2, dim=1)
                modal_j_features = F.normalize(modal_j_features, p=2, dim=1)

                # 计算欧氏距离
                diff = modal_i_features - modal_j_features
                euc_distance = torch.sqrt(torch.sum(diff ** 2))
                distance_loss += euc_distance
                print(distance_loss)
        # 将 distance_loss 转换为标量，这里取平均值
        #distance_loss = distance_loss.mean()
        #print(distance_loss)
        '''

        final_output = torch.cat(outs, dim=1)

        final_output = self.avgpool(final_output)
        final_output = final_output.view(final_output.size(0), -1)
        final_output = self.dropout(final_output)

        final_output = self.fc(final_output)

        final_output = self.softmax(final_output)

        return final_output


def resnet10(input_channels=1, num_classes=2):
    return ResNet(BasicBlock, [1, 1, 1, 1],  get_inplanes(), n_input_channels=input_channels, n_classes=num_classes)

def resnet18(input_channels=1, num_classes=2):
    return ResNet(BasicBlock, [2, 2, 2, 2],  get_inplanes(), n_input_channels=input_channels, n_classes=num_classes)

def resnet34(input_channels=1, num_classes=2):
    return ResNet(BasicBlock, [3, 4, 6, 3], get_inplanes(), n_input_channels=input_channels, n_classes=num_classes)


def net50(input_channels=1, num_classes=2):
    return ResNet(Bottleneck, [3, 4, 6, 3],  get_inplanes(), n_input_channels=input_channels, n_classes=num_classes)

def resnet101(input_channels=1, num_classes=2):
    return ResNet(Bottleneck, [3, 4, 23, 3],  get_inplanes(), n_input_channels=input_channels, n_classes=num_classes)


