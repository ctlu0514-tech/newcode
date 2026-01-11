import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import sklearn.metrics as metrics

# 定义图同构网络（GIN）模块
class GIN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GIN, self).__init__()
        self.linear1 = nn.Linear(in_channels, hidden_channels)
        self.linear2 = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, adjacency_matrix):
        # x: [num_rois, in_channels]
        # adjacency_matrix: [num_rois, num_rois]
        x = self.linear1(x)
        x = torch.matmul(adjacency_matrix, x)
        x = F.relu(x)
        x = self.linear2(x)
        return x

# 定义挤压激励（SE）模块
class SE(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(SE, self).__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_channels, in_channels // reduction_ratio)
        self.fc2 = nn.Linear(in_channels // reduction_ratio, in_channels)

    def forward(self, x):
        # x: [batch_size, num_rois, in_channels]
        batch_size, num_rois, in_channels = x.size()
        x = self.avgpool(x.view(batch_size * num_rois, in_channels)).view(batch_size, num_rois, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = torch.sigmoid(x)
        x = x.view(batch_size, num_rois, in_channels)
        return x * x

# 定义3D卷积神经网络（用于sMRI特征提取）
class ConvNet3D(nn.Module):
    def __init__(self):
        super(ConvNet3D, self).__init__()
        self.block1 = self._make_block(1, 32)
        self.block2 = self._make_block(32, 64)
        self.block3 = self._make_block(64, 128)
        self.block4 = self._make_block(128, 256)
        self.mlp = nn.Sequential(
            nn.Linear(256 * 2 * 2 * 2, 512),
            nn.ReLU(),
            nn.Linear(512, 64)
        )

    def _make_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2),
            nn.BatchNorm3d(out_channels)
        )

    def forward(self, x):
        # x: [batch_size, 1, depth, height, width]
        # 检查输入数据维度
        assert len(x.shape) == 5, "Input data should have 5 dimensions: [batch_size, channels, depth, height, width]"
        batch_size, channels, depth, height, width = x.shape

        # 处理可能的维度不一致情况（例如深度为1的图像，将其扩展为3D）
        if depth == 1:
            x = x.unsqueeze(2)  # 在深度维度上增加一个维度

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = x.view(x.size(0), -1)
        x = self.mlp(x)
        return x

# 定义Transformer编码器层（用于fMRI特征提取）
class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        # src: [src_seq_len, batch_size, d_model]
        src2 = self.self_attn(src, src, src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(F.relu(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

# 定义ASFF模型
class ASFF(nn.Module):
    def __init__(self, num_classes):
        super(ASFF, self).__init__()
        # 结构MRI特征提取
        self.smri_convnet = ConvNet3D()
        self.smri_mlp = nn.Linear(64 + 4858, 64)

        # 功能MRI特征提取
        self.gin = GIN(1, 64, 64)
        self.se = SE(64)
        self.transformer_encoder_layer = TransformerEncoderLayer(64, 8)
        self.fc_fmri = nn.Linear(64, 64)

        # 互交叉注意力融合模块
        self.W_QS = nn.Linear(64, 64)
        self.W_KS = nn.Linear(64, 64)
        self.W_VS = nn.Linear(64, 64)
        self.W_QF = nn.Linear(64, 64)
        self.W_KF = nn.Linear(64, 64)
        self.W_VF = nn.Linear(64, 64)
        self.mlp_fusion = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

        # 语义跨模态约束相关
        self.similarity_matrix = nn.Parameter(torch.randn(64, 64), requires_grad=True)

        # 模态特定损失相关
        self.smri_classifier = nn.Linear(64, num_classes)
        self.fmri_classifier = nn.Linear(64, num_classes)

    def forward(self, smri_data, fmri_data, adjacency_matrix):
        # 结构MRI特征提取
        smri_features_convnet = self.smri_convnet(smri_data)
        smri_handcrafted_features = self._extract_smri_handcrafted_features(smri_data)  # 假设这是提取手工特征的函数
        smri_features = torch.cat([smri_features_convnet, smri_handcrafted_features], dim=1)
        smri_features = self.smri_mlp(smri_features)

        # 功能MRI特征提取
        fmri_features_gin = self.gin(fmri_data, adjacency_matrix)
        fmri_features_se = self.se(fmri_features_gin)
        fmri_features_transformer = self.transformer_encoder_layer(fmri_features_se.permute(1, 0, 2))
        fmri_features = self.fc_fmri(fmri_features_transformer.mean(dim=0))

        # 互交叉注意力融合
        QS = self.W_QS(smri_features)
        KS = self.W_KS(smri_features)
        VS = self.W_VS(smri_features)
        QF = self.W_QF(fmri_features)
        KF = self.W_KF(fmri_features)
        VF = self.W_VF(fmri_features)

        attention_scores_smri = F.softmax(torch.matmul(QF, KS.transpose(-1, -2)) / 8, dim=-1)
        attention_scores_fmri = F.softmax(torch.matmul(QS, KF.transpose(-1, -2)) / 8, dim=-1)

        attended_smri_features = torch.matmul(attention_scores_smri, VS)
        attended_fmri_features = torch.matmul(attention_scores_fmri, VF)

        fused_features = torch.cat([attended_smri_features, attended_fmri_features], dim=1)
        fused_features = self.mlp_fusion(fused_features)

        # 计算语义跨模态约束损失
        similarity = torch.matmul(smri_features, self.similarity_matrix)
        similarity = torch.matmul(similarity, fmri_features.transpose(-1, -2))
        diagonal_entries = torch.diagonal(similarity, dim1=1, dim2=2)
        off_diagonal_entries = similarity - torch.diag_embed(diagonal_entries)
        loss_semantic_constraint = -torch.mean(torch.log(diagonal_entries + 1e-8)) + torch.mean(torch.log(off_diagonal_entries + 1e-8))

        # 计算模态特定损失
        smri_prediction = self.smri_classifier(smri_features)
        fmri_prediction = self.fmri_classifier(fmri_features)
        loss_modality_specific = F.cross_entropy(smri_prediction, target) + F.cross_entropy(fmri_prediction, target)

        # 最终预测
        final_prediction = fused_features

        return final_prediction, loss_semantic_constraint, loss_modality_specific

# 假设这是提取手工制作的sMRI特征的函数（需要根据实际情况实现）
def _extract_smri_handcrafted_features(smri_data):
    # 这里应该实现从sMRI数据中提取手工特征的逻辑，例如表面积、灰质体积等
    # 返回形状为[batch_size, 4858]的张量
    raise NotImplementedError

# 定义数据集类
class ASFFDataset(Dataset):
    def __init__(self, smri_data, fmri_data, adjacency_matrices, labels):
        self.smri_data = smri_data
        self.fmri_data = fmri_data
        self.adjacency_matrices = adjacency_matrices
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.smri_data[index], self.fmri_data[index], self.adjacency_matrices[index], self.labels[index]

# 生成随机的sMRI数据（示例，实际应根据真实数据分布生成或加载真实数据）
def generate_random_smri_data(num_samples, depth, height, width):
    # 生成随机的sMRI数据，确保数据在合理范围内
    smri_data = torch.randn(num_samples, 1, depth, height, width)
    # 对数据进行归一化处理，模拟真实数据的分布
    smri_data = (smri_data - smri_data.min()) / (smri_data.max() - smri_data.min())
    return smri_data

# 生成随机的fMRI数据（示例，实际应根据真实数据分布生成或加载真实数据）
def generate_random_fmri_data(num_samples, num_rois, time_points):
    # 生成随机的fMRI数据，确保数据在合理范围内
    fmri_data = torch.randn(num_samples, num_rois, time_points)
    # 对数据进行归一化处理，模拟真实数据的分布
    fmri_data = (fmri_data - fmri_data.min()) / (fmri_data.max() - fmri_data.min())
    return fmri_data

# 生成随机的邻接矩阵（示例，实际应根据真实数据分布生成或加载真实数据）
def generate_random_adjacency_matrix(num_samples, num_rois):
    # 生成随机的邻接矩阵，确保数据在合理范围内
    adjacency_matrix = torch.randn(num_samples, num_rois, num_rois)
    # 将邻接矩阵的值限制在0到1之间，模拟真实数据的连接情况
    adjacency_matrix = torch.sigmoid(adjacency_matrix)
    return adjacency_matrix

# 生成随机标签（示例，实际应根据真实标签生成或加载真实标签）
def generate_random_labels(num_samples):
    # 生成随机标签，这里简单地使用0或1
    labels = torch.randint(0, 2, (num_samples,))
    return labels

# 训练函数
def train_model(model, train_loader, optimizer, num_epochs, device):
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        for smri, fmri, adjacency, label in train_loader:
            smri, fmri, adjacency, label = smri.to(device), fmri.to(device), adjacency.to(device), label.to(device)
            optimizer.zero_grad()
            output, loss_semantic, loss_modality = model(smri, fmri, adjacency)
            loss = F.cross_entropy(output, label) + loss_semantic + loss_modality
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {total_loss / len(train_loader)}")

def evaluate_model(model, test_loader, device):
    model.eval()
    y_true = []
    y_pred_proba = []
    with torch.no_grad():
        for smri, fmri, adjacency, label in test_loader:
            smri, fmri, adjacency, label = smri.to(device), fmri.to(device), adjacency.to(device), label.to(device)
            output, _, _ = model(smri, fmri, adjacency)
            y_pred_proba.extend(output[:, 1].cpu().numpy())  # 假设是二分类问题，获取正类的预测概率
            y_true.extend(label.cpu().numpy())

    # 计算准确率
    y_pred = [1 if p >= 0.5 else 0 for p in y_pred_proba]  # 根据阈值0.5将概率转换为预测类别
    accuracy = metrics.accuracy_score(y_true, y_pred)

    # 计算AUC
    auc = metrics.roc_auc_score(y_true, y_pred_proba)

    print(f"Accuracy: {accuracy}")
    print(f"AUC: {auc}")

if __name__ == "__main__":
    # 假设已经加载了sMRI数据、fMRI数据、邻接矩阵和标签
    # 这里的数据形状和类型仅为示例，需要根据实际情况进行调整

    # 生成随机数据（示例，实际应根据真实数据分布生成或加载真实数据）
    num_samples = 100
    smri_depth = 256
    smri_height = 256
    smri_width = 256
    fmri_num_rois = 116
    fmri_time_points = 100

    smri_data = generate_random_smri_data(num_samples, smri_depth, smri_height, smri_width)
    fmri_data = generate_random_fmri_data(num_samples, fmri_num_rois, fmri_time_points)
    adjacency_matrices = generate_random_adjacency_matrix(num_samples, fmri_num_rois)
    labels = generate_random_labels(num_samples)

    # 划分训练集和测试集
    smri_train, smri_test, fmri_train, fmri_test, adjacency_train, adjacency_test, labels_train, labels_test = train_test_split(
        smri_data, fmri_data, adjacency_matrices, labels, test_size=0.2, random_state=42)

    # 创建数据集和数据加载器
    train_dataset = ASFFDataset(smri_train, fmri_train, adjacency_train, labels_train)
    test_dataset = ASFFDataset(smri_test, fmri_test, adjacency_test, labels_test)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

    # 创建模型并将其移动到设备上（GPU或CPU）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ASFF(num_classes=2).to(device)

    # 定义优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

    # 训练模型
    train_model(model, train_loader, optimizer, num_epochs=150, device=device)

    # 评估模型
    evaluate_model(model, test_loader, device=device)