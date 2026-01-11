# -*- coding: utf-8 -*-
import os
import pathlib
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from tqdm import tqdm
import argparse
import csv
import pandas as pd
from sklearn import metrics as mts
import SimpleITK as sitk
from monai.transforms import Compose, ToTensor
from data_utils_EPE import resize_image  # 复用你现有的数据工具函数

# -------------------------- 1. 复用已有数据预处理函数 --------------------------
def normalize(image):
    """Basic min max scaler (复用你代码中的逻辑)"""
    min_ = np.min(image)
    max_ = np.max(image)
    scale = max_ - min_
    image = (image - min_) / scale
    return image

def choosezero(image):
    """Preprocess image by handling zero values (复用你代码中的逻辑)"""
    image[image == 0] = 0.001
    return image

def irm_min_max_preprocess(img, low_perc=1, high_perc=99):
    """Main pre-processing function (复用你代码中的逻辑)"""
    image = choosezero(img)
    non_zeros = image > 0
    low, high = np.percentile(image[non_zeros], [low_perc, high_perc])
    image = np.clip(image, low, high)
    image = normalize(image)
    return image

def extract_file_names(serial, folder_path):
    """提取对应模态的文件名 (复用你代码中的逻辑)"""
    for file_name in os.listdir(folder_path):
        if serial in file_name and "img.nii.gz" in file_name:
            return file_name

# -------------------------- 2. 外部验证数据集类 --------------------------
class External_Dataset(data.Dataset):
    """外部验证数据集类，完全适配你训练时的数据格式"""
    def __init__(self, external_image_root, external_csv_path, transforms=None):
        self.root = external_image_root  # 外部数据的图像根目录
        self.datas = []
        self.transforms = transforms
        self.Serial = ['ADC', 'DWI', 'T2FS', 'CT', 'PET']  # 和训练时一致的5个模态
        self.label_col = 'Label_2'  # 和训练时一致的标签列名（需确认外部CSV的标签列名是否相同）

        # 读取外部数据的CSV文件
        with open(external_csv_path, encoding="utf-8-sig", mode="r") as f:
            csv_reader = csv.DictReader(f)
            for row in csv_reader:
                patient_id = row['id']  # 和训练时一致的患者ID列名
                patient_label = row[self.label_col]  # 外部数据的标签

                # 读取5个模态的图像
                images = []
                image_folder = os.path.join(self.root, patient_id)  # 外部数据的患者图像文件夹
                for serial in self.Serial:
                    niiname = extract_file_names(serial, image_folder)
                    if niiname is None:
                        print(f"警告：患者{patient_id}的{serial}模态文件未找到，路径：{image_folder}")
                    image_path = os.path.join(image_folder, niiname)
                    image = sitk.GetArrayFromImage(sitk.ReadImage(str(image_path)))
                    images.append(image)

                # 存储患者信息（和训练时的dict结构一致）
                patient = dict(
                    id=patient_id,
                    images=images,
                    label=float(patient_label)  # 标签转float，和训练时一致
                )
                self.datas.append(patient)

    def __getitem__(self, index):
        _patient = self.datas[index]
        images1 = _patient["images"]
        label = _patient["label"]

        # 图像预处理（和训练时的val阶段逻辑一致）
        iamges_ = [np.float32(item) for item in images1]
        images = []
        if self.transforms is not None:
            for item in iamges_:
                image = self.transforms(item)
                images.append(image)
        else:
            for item in iamges_:
                image = torch.tensor(item)
                images.append(image)

        # 图像 resize（和训练时一致的(8,64,64)尺寸）
        img = resize_image(images, (8, 64, 64))
        img = np.array(img).astype(np.float32)
        img_normalize = irm_min_max_preprocess(img)  # 和训练时一致的归一化

        return dict(
            patient_id=_patient["id"],
            all=img_normalize,  # 和训练时一致的"all"键（模型输入用）
            label=label
        )

    def __len__(self):
        return len(self.datas)

# -------------------------- 3. 外部数据加载器 --------------------------
def get_external_loader(external_image_root, external_csv_path, args):
    """构建外部验证的数据加载器（和训练时的val_loader逻辑一致）"""
    # 外部验证的transform（仅ToTensor，和训练时的val_transform一致）
    external_transforms = Compose([ToTensor()])

    # 初始化外部数据集
    external_dataset = External_Dataset(
        external_image_root=external_image_root,
        external_csv_path=external_csv_path,
        transforms=external_transforms
    )

    # 构建DataLoader（batch_size=1便于排查问题，shuffle=False和训练时val一致）
    external_loader = torch.utils.data.DataLoader(
        external_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,  # 和训练时一致的线程数
        pin_memory=False
    )
    print(f"外部验证数据加载完成：共{len(external_dataset)}个样本")
    return external_loader

# -------------------------- 4. 模型加载与测试 --------------------------
def load_model(args, model_path):
    """加载训练好的模型（和训练时的模型结构完全一致）"""
    from models_EPE.get_model import get_arch  # 复用训练时的模型获取函数

    # 构建和训练时完全一致的模型结构
    model = get_arch(
        model_name=args.model,  # 和训练时一致的模型名称（如resnext50）
        attention=args.attention,  # 和训练时一致的注意力机制（如false）
        input_channels=args.input_channels  # 和训练时一致的5通道输入
    )

    # 多卡并行（和训练时一致）
    model = nn.DataParallel(model).cuda()

    # 加载预训练参数（训练时保存的best_model.pth）
    checkpoint = torch.load(model_path, map_location='cuda')  # 加载到GPU
    model.load_state_dict(checkpoint)  # 赋值模型参数
    model.eval()  # 切换到测试模式（关闭Dropout等）
    print(f"模型加载完成：{model_path}")
    return model

def test_external(model, external_loader, save_folder):
    """在外部数据上执行测试，计算评估指标"""
    # 存储预测结果和真实标签
    all_patient_ids = []  # 患者ID（用于后续结果追溯）
    all_labels = []       # 真实标签
    all_preds = []        # 预测类别（0/1）
    all_outputs = []      # 预测概率（正类的概率，用于PR曲线）

    # 无梯度预测（测试阶段不更新参数）
    with torch.no_grad():
        for batch in tqdm(external_loader, desc="外部验证进度"):
            inputs = batch['all'].cuda()  # 和训练时一致的输入键"all"
            labels = batch['label'].cuda()
            patient_ids = batch['patient_id']

            # 模型预测（和训练时的前向传播一致）
            outputs = model(inputs)  # 模型输出（logits）
            preds = torch.max(outputs, dim=1)[1]  # 取概率最大的类别（0/1）

            # 结果保存（转CPU为numpy格式）
            all_patient_ids.extend(patient_ids)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_outputs.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())  # 正类概率（softmax后）

    # 保存原始预测结果（便于后续分析）
    result_df = pd.DataFrame({
        'patient_id': all_patient_ids,
        'true_label': all_labels,
        'pred_label': all_preds,
        'positive_prob': all_outputs
    })
    result_df.to_csv(os.path.join(save_folder, "external_raw_results.csv"), index=False, encoding='utf-8-sig')
    print(f"原始预测结果已保存：{os.path.join(save_folder, 'external_raw_results.csv')}")

    # 计算评估指标（和训练时的measure函数逻辑一致）
    return calculate_metrics(all_labels, all_preds, all_outputs, save_folder)

# -------------------------- 5. 评估指标计算 --------------------------
def calculate_metrics(labels, preds, outputs, save_folder):
    """计算和训练时一致的评估指标，保存结果"""
    # 混淆矩阵
    cmatrix = mts.confusion_matrix(labels, preds)
    TP = cmatrix[1][1] if cmatrix.shape[0] > 1 else 0
    TN = cmatrix[0][0] if cmatrix.shape[0] > 1 else 0
    FP = cmatrix[0][1] if cmatrix.shape[0] > 1 else 0
    FN = cmatrix[1][0] if cmatrix.shape[0] > 1 else 0

    # 核心指标（和训练时的measure函数一致）
    acc = mts.accuracy_score(labels, preds)
    recall = mts.recall_score(labels, preds, average='macro')
    f1_score = mts.f1_score(labels, preds, average='macro')
    kappa_score = mts.cohen_kappa_score(labels, preds)
    sensitivity = TP / (TP + FN + 1e-6)  # 灵敏度（召回率正类）
    specificity = TN / (TN + FP + 1e-6)  # 特异度
    PPV = TP / (TP + FP + 1e-6)  # 阳性预测值
    NPV = TN / (TN + FN + 1e-6)  # 阴性预测值
    auc = mts.roc_auc_score(labels, outputs) if len(set(labels)) > 1 else 0.0  # AUC

    # 整理指标字典
    metrics_dict = dict(
        accuracy=round(acc, 4),
        recall=round(recall, 4),
        f1_score=round(f1_score, 4),
        kappa_score=round(kappa_score, 4),
        sensitivity=round(sensitivity, 4),
        specificity=round(specificity, 4),
        PPV_score=round(PPV, 4),
        NPV_score=round(NPV, 4),
        auc=round(auc, 4)
    )

    # 打印指标
    print("\n" + "="*50)
    print("外部验证核心指标：")
    for key, val in metrics_dict.items():
        print(f"{key}: {val}")
    print("="*50 + "\n")

    # 保存指标到CSV
    metrics_csv = os.path.join(save_folder, "external_metrics.csv")
    with open(metrics_csv, mode='w', encoding='utf-8', newline='') as f:
        csv_writer = csv.DictWriter(f, fieldnames=metrics_dict.keys())
        csv_writer.writeheader()
        csv_writer.writerow(metrics_dict)
    print(f"评估指标已保存：{metrics_csv}")

    # 保存混淆矩阵
    confusion_csv = os.path.join(save_folder, "external_confusion_matrix.csv")
    with open(confusion_csv, mode='w', encoding='utf-8', newline='') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(['', '预测0', '预测1'])
        csv_writer.writerow(['真实0', TN, FP])
        csv_writer.writerow(['真实1', FN, TP])
    print(f"混淆矩阵已保存：{confusion_csv}")

    return metrics_dict

# -------------------------- 6. 主函数（入口） --------------------------
def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="模型外部验证")
    # 1. 外部数据相关参数（必须修改为你的实际路径）
    parser.add_argument('--external_image_root', type=str,
                        default='/nfs/zjq/prostate_ISUP/dataset/test_data_1/Dataset_crop_gamma',
                        help='外部验证数据的图像根目录（每个患者一个子文件夹）')
    parser.add_argument('--external_csv_path', type=str,
                        default='/nfs/zjq/prostate_ISUP/dataset/test_data_1/external_Train_ISUP.csv',
                        help='外部验证数据的CSV文件路径（包含id和Label_2列）')
    # 2. 预训练模型相关参数（必须修改为你的实际路径）
    parser.add_argument('--pretrained_model_path', type=str,
                        default='/nfs/zjq/prostate_ISUP/new_result/Dataset_crop_gamma/RandAffine_123/20241129_021319_fold9_resnest50_batch16_lr0.0001_epochs300/best_model.pth',
                        help='训练好的best_model.pth路径')
    # 3. 模型结构参数（必须和训练时完全一致）
    parser.add_argument('--model', type=str, default='resnest50',
                        help='和训练时一致的模型名称（如resnext50、resnet50等）')
    parser.add_argument('--attention', type=str, default='false',
                        help='和训练时一致的注意力机制（如se、cbam、false）')
    parser.add_argument('--input_channels', type=int, default=5,
                        help='和训练时一致的输入通道数（固定为5）')
    # 4. 其他参数（和训练时一致）
    parser.add_argument('--workers', type=int, default=8, help='数据加载线程数（和训练时一致）')
    parser.add_argument('--devices', type=str, default='1', help='使用的GPU编号（和训练时一致）')
    # 5. 结果保存参数
    parser.add_argument('--save_folder', type=str,
                        default='/nfs/zjq/prostate_ISUP/external_result/resnest50_fold9',
                        help='外部验证结果的保存目录')

    args = parser.parse_args()

    # 初始化GPU环境
    os.environ['CUDA_VISIBLE_DEVICES'] = args.devices
    if not torch.cuda.is_available():
        raise ValueError("未检测到GPU，请检查CUDA环境或修改--devices参数")

    # 创建结果保存目录
    args.save_folder = pathlib.Path(args.save_folder)
    args.save_folder.mkdir(parents=True, exist_ok=True)
    print(f"结果将保存到：{args.save_folder}")

    # 步骤1：加载外部验证数据
    external_loader = get_external_loader(
        external_image_root=args.external_image_root,
        external_csv_path=args.external_csv_path,
        args=args
    )

    # 步骤2：加载预训练模型
    model = load_model(args, args.pretrained_model_path)

    # 步骤3：执行外部验证并保存结果
    test_external(model, external_loader, args.save_folder)

    print("\n外部验证全部完成！所有结果已保存到指定目录。")

if __name__ == '__main__':
    main()