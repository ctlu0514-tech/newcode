#!/usr/bin/env python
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
from sklearn.model_selection import StratifiedKFold
import SimpleITK as sitk
from monai.transforms import Compose, RandAffine, RandGaussianNoise, ToTensor
from data_utils_EPE import resize_image
from dataloader_3dEPE import get_ord_balanced_loader

# -------------------------- 1. 数据预处理函数 --------------------------
def normalize(image):
    min_ = np.min(image)
    max_ = np.max(image)
    scale = max_ - min_ if max_ != min_ else 1
    image = (image - min_) / scale
    return image

def choosezero(image):
    image[image == 0] = 0.001
    return image

def irm_min_max_preprocess1(img, low_perc=1, high_perc=99):
    image = choosezero(img)
    non_zeros = image > 0
    if np.sum(non_zeros) == 0:
        return image
    low, high = np.percentile(image[non_zeros], [low_perc, high_perc])
    image = np.clip(image, low, high)
    image = normalize(image)
    return image

def irm_min_max_preprocess(img,modal):
    image = choosezero(img)
    non_zeros = image > 0
    if np.sum(non_zeros) == 0:
        return image
    # 使用原训练数据的分位数（从CSV中获取）
    original_p1 = {
        'ADC': 0.0010,   # 替换为实际值
        'DWI': 0.1683,    # 替换为实际值
        'T2FS': 0.1000,  # 替换为实际值
        'CT': 0.0010,    # 替换为实际值
        'PET': 0.0578    # 替换为实际值
    }
    original_p99 = {
        'ADC': 0.8572,   # 替换为实际值
        'DWI': 0.8276,   # 替换为实际值
        'T2FS': 0.8038,  # 替换为实际值
        'CT': 0.4665,    # 替换为实际值
        'PET': 0.7407    # 替换为实际值
    }
    # 对齐到原训练数据的分位数范围
    image = np.clip(image, original_p1[modal], original_p99[modal])
    image = normalize(image)
    return image

def extract_file_names(serial, folder_path):
    for file_name in os.listdir(folder_path):
        if serial in file_name and "img.nii.gz" in file_name:
            return file_name

# -------------------------- 2. 外部数据集类（支持按索引筛选） --------------------------
class ExternalDataset1(data.Dataset):
    def __init__(self, data_root, csv_data, is_train=False):
        self.data_root = data_root
        self.is_train = is_train
        self.Serial = ['ADC', 'DWI', 'T2FS', 'CT', 'PET']
        self.datas = csv_data  # 直接传入筛选后的DataFrame数据
        
        # 数据增强设置
        if self.is_train:
            self.transforms = Compose([
                RandAffine(prob=0.5, translate_range=(4, 10, 10), padding_mode="border"),
                ToTensor()
            ])
        else:
            self.transforms = Compose([ToTensor()])

    def __getitem__(self, index):
        patient = self.datas.iloc[index]
        patient_id = patient['id']
        label = patient['Label_2']
        
        # 读取并预处理图像
        images = []
        patient_folder = os.path.join(self.data_root, patient_id)
        for serial in self.Serial:
            niiname = extract_file_names(serial, patient_folder)
            img_path = os.path.join(patient_folder, niiname)
            image = sitk.GetArrayFromImage(sitk.ReadImage(img_path))
            images.append(np.float32(image))
        
        # 数据增强
        transformed = []
        for img in images:
            if self.transforms:
                transformed_img = self.transforms(img).squeeze(0).numpy()
                transformed.append(transformed_img)
            else:
                transformed.append(img)
        
        # 统一尺寸并预处理
        resized = resize_image(transformed, (8, 64, 64))
        img_stack = np.stack(resized, axis=0).astype(np.float32)
        processed = irm_min_max_preprocess(img_stack)
        
        return dict(
            patient_id=patient_id,
            all=processed,
            label=label
        )

    def __len__(self):
        return len(self.datas)

class ExternalDataset(data.Dataset):
    def __init__(self, data_root, csv_data, is_train=False):
        self.data_root = data_root
        self.is_train = is_train
        self.Serial = ['ADC', 'DWI', 'T2FS', 'CT', 'PET']
        self.datas = csv_data  # 直接传入筛选后的DataFrame数据
        self.dr = csv_data['Label_2'].values  # 存储所有样本的标签数组
        
        # 数据增强设置
        if self.is_train:
            self.transforms = Compose([
                RandAffine(prob=0.5, translate_range=(4, 10, 10), padding_mode="border"),
                #RandGaussianNoise(prob=0.2, mean=0, std=0.1),  # 新增高斯噪声
                ToTensor()
            ])
        else:
            self.transforms = Compose([ToTensor()])

    def __getitem__(self, index):
        patient = self.datas.iloc[index]
        patient_id = patient['id']
        label = patient['Label_2']
        
        images = []
        patient_folder = os.path.join(self.data_root, patient_id)
        
        # 遍历每个模态，明确传入模态名称
        for modal in self.Serial:  # modal变量在这里定义（如'ADC'、'DWI'等）
            niiname = extract_file_names(modal, patient_folder)
            if not niiname:
                raise FileNotFoundError(f"患者{patient_id}的{modal}模态缺失")
            
            img_path = os.path.join(patient_folder, niiname)
            image = sitk.GetArrayFromImage(sitk.ReadImage(img_path))
            image = np.float32(image)
            
            # 数据增强（如果需要）
            if self.transforms:
                image = self.transforms(image).squeeze(0).numpy()
            
            # 关键修复：传入当前模态名称到预处理函数
            processed_image = irm_min_max_preprocess(image, modal=modal)
            images.append(processed_image)
        
        # 统一尺寸并堆叠
        resized = resize_image(images, (8, 64, 64))  # 复用你的resize函数
        img_stack = np.stack(resized, axis=0).astype(np.float32)
        
        return dict(
            patient_id=patient_id,
            all=img_stack,
            label=label
        )

    def __len__(self):
        return len(self.datas)

# -------------------------- 3. 数据加载器（按索引划分折） --------------------------
def get_fold_loader(data_root, full_csv, indices, is_train=False, batch_size=4, workers=8):
    """根据索引获取指定折的加载器（确保只加载对应的数据）"""
    # 关键修复：根据索引筛选数据
    fold_data = full_csv.iloc[indices].reset_index(drop=True)
    dataset = ExternalDataset(data_root, fold_data, is_train)
    loader = data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=workers,
        pin_memory=True,
        drop_last=False
    )
    print(f"数据加载完成：{len(dataset)}例，{'微调' if is_train else '验证'}模式")
    return loader, dataset

# -------------------------- 4. 模型加载与微调 --------------------------
def load_model(args):
    from models_EPE.get_model import get_arch
    
    model = get_arch(
        model_name=args.model,
        attention=args.attention,
        input_channels=args.input_channels
    )
    model = nn.DataParallel(model).cuda()
    
    if not os.path.exists(args.pretrained_model_path):
        raise FileNotFoundError(f"预训练模型不存在：{args.pretrained_model_path}")
    checkpoint = torch.load(args.pretrained_model_path, map_location='cuda')
    if "module." in next(iter(checkpoint.keys())) and not isinstance(model, nn.DataParallel):
        checkpoint = {k.replace("module.", ""): v for k, v in checkpoint.items()}
    model.load_state_dict(checkpoint)
    print(f"模型加载完成：{args.pretrained_model_path}")
    return model

def freeze_layers(model):
    for name, param in model.named_parameters():
        if "layer4" not in name and "fc" not in name:
            param.requires_grad = False  # 冻结底层
        else:
            param.requires_grad = True   # 仅微调顶层
    return model

def finetune1(model, train_loader, args):
    """修复渐进式微调的梯度错误，确保只在有可训练参数时执行反向传播"""
    criterion = nn.CrossEntropyLoss().cuda()
    
    # 阶段1：自适应数据分布（不更新参数，仅前向传播）
    print("阶段1：自适应数据分布（无参数更新）...")
    model.train()
    # 仅执行前向传播，不进行反向传播（因为所有参数都冻结）
    for batch in tqdm(train_loader, desc="适应数据分布"):
        inputs = batch['all'].cuda()
        labels = batch['label'].long().cuda()
        
        # 仅前向传播，不计算梯度
        with torch.no_grad():  # 关键：关闭梯度计算
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        
        # 不执行反向传播和优化步骤（避免梯度错误）
    
    # 阶段2：解冻顶层，正常微调
    print("阶段2：解冻顶层微调...")
    model = freeze_layers(model)  # 解冻需要训练的层
    
    # 只优化需要梯度的参数
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(
        trainable_params,
        lr=args.finetune_lr,
        weight_decay=args.weight_decay
    )
    
    # 正常微调（带反向传播）
    for epoch in range(args.finetune_epochs):
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for batch in tqdm(train_loader, desc=f"微调Epoch {epoch+1}/{args.finetune_epochs}"):
            inputs = batch['all'].cuda()
            labels = batch['label'].long().cuda()
            
            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # 反向传播（仅当有可训练参数时）
            if trainable_params:  # 关键：检查是否有可训练参数
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            # 统计指标
            total_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(outputs, dim=1)
            total_correct += torch.sum(preds == labels).item()
            total_samples += labels.size(0)
        
        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        print(f"微调Epoch {epoch+1}：损失={avg_loss:.4f}，准确率={avg_acc:.4f}")
    
    return model

def finetune(model, train_loader, args):
    criterion = nn.CrossEntropyLoss().cuda()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.finetune_lr,
        weight_decay=args.weight_decay
    )
    
    model.train()
    for epoch in range(args.finetune_epochs):
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for batch in tqdm(train_loader, desc=f"微调Epoch {epoch+1}/{args.finetune_epochs}"):
            inputs = batch['all'].cuda()
            labels = batch['label'].long().cuda()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(outputs, dim=1)
            total_correct += torch.sum(preds == labels).item()
            total_samples += labels.size(0)
        
        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        print(f"微调Epoch {epoch+1}：损失={avg_loss:.4f}，准确率={avg_acc:.4f}")
    
    return model

def finetune2(model, train_loader, args, train_csv):
    # 步骤1：统计训练集中的类别分布（0类和1类的样本数）
    # train_csv是当前折的训练数据CSV（含Label_2列）
    class_0_count = sum(train_csv['Label_2'] == 0)  # 少数类（0类）数量
    class_1_count = sum(train_csv['Label_2'] == 1)  # 多数类（1类）数量
    total_count = len(train_csv)
    
    # 步骤2：计算类别权重（公式：总样本数/(类别数×该类样本数)）
    # 权重需放在GPU上，与损失函数兼容
    class_weights = torch.tensor([
        total_count / (2 * class_0_count),  # 0类权重（更高）
        total_count / (2 * class_1_count)   # 1类权重（更低）
    ], dtype=torch.float32).cuda()
    
    print(f"训练集类别分布：0类{class_0_count}例，1类{class_1_count}例")
    print(f"类别权重：0类{class_weights[0]:.2f}，1类{class_weights[1]:.2f}")
    
    # 步骤3：使用加权损失函数（关键：传入class_weights）
    criterion = nn.CrossEntropyLoss(weight=class_weights)  # 加权交叉熵
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.finetune_lr,
        weight_decay=args.weight_decay
    )
    
    # 后续训练逻辑不变（损失计算会自动应用权重）
    model.train()
    for epoch in range(args.finetune_epochs):
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for batch in tqdm(train_loader, desc=f"微调Epoch {epoch+1}/{args.finetune_epochs}"):
            inputs = batch['all'].cuda()
            labels = batch['label'].long().cuda()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)  # 自动按类别权重计算损失
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 统计指标（建议同时统计每类的准确率）
            preds = torch.argmax(outputs, dim=1)
            total_correct += torch.sum(preds == labels).item()
            # 统计少数类（0类）的准确率
            class_0_correct = torch.sum((preds == labels) & (labels == 0)).item()
            class_0_total = torch.sum(labels == 0).item()
            class_0_acc = class_0_correct / (class_0_total + 1e-6)
            
            total_loss += loss.item() * inputs.size(0)
            total_samples += labels.size(0)
        
        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        print(f"Epoch {epoch+1}：总损失={avg_loss:.4f}，总准确率={avg_acc:.4f}，0类准确率={class_0_acc:.4f}")
    
    return model

# -------------------------- 5. 评估函数 --------------------------
def evaluate_external(model, loader, save_path, fold=None, is_baseline=False):
    model.eval()
    results = {
        'patient_id': [],
        'true_label': [],
        'pred_label': [],
        'positive_prob': [],
        'fold': []
    }
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="评估外部数据"):
            inputs = batch['all'].cuda()
            labels = batch['label'].cpu().numpy()
            patient_ids = batch['patient_id']
            batch_size = len(patient_ids)
            
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            
            # 扩展fold列表（与样本数一致）
            if is_baseline:
                results['fold'].extend(['baseline'] * batch_size)
            else:
                results['fold'].extend([fold] * batch_size)
            
            results['patient_id'].extend(patient_ids)
            results['true_label'].extend(labels)
            results['pred_label'].extend(preds)
            results['positive_prob'].extend(probs[:, 1])
    
    # 保存结果
    result_df = pd.DataFrame(results)
    if is_baseline:
        filename = "baseline_external_probabilities.csv"
    else:
        filename = f"fold{fold}_external_probabilities.csv"
    result_df.to_csv(os.path.join(save_path, filename), index=False, encoding='utf-8-sig')
    print(f"预测概率已保存：{os.path.join(save_path, filename)}")
    
    # 计算指标
    cmatrix = mts.confusion_matrix(results['true_label'], results['pred_label'])
    if cmatrix.shape[0] == 1:
        TP = cmatrix[0][0] if results['true_label'][0] == 1 else 0
        TN = cmatrix[0][0] if results['true_label'][0] == 0 else 0
        FP, FN = 0, 0
    else:
        TP, TN = cmatrix[1][1], cmatrix[0][0]
        FP, FN = cmatrix[0][1], cmatrix[1][0]
    
    metrics = {
        "accuracy": round(mts.accuracy_score(results['true_label'], results['pred_label']), 4),
        "f1_score": round(mts.f1_score(results['true_label'], results['pred_label'], average='macro'), 4),
        "sensitivity": round(TP / (TP + FN + 1e-6), 4),
        "specificity": round(TN / (TN + FP + 1e-6), 4),
        "auc": round(mts.roc_auc_score(results['true_label'], results['positive_prob']) if len(set(results['true_label'])) > 1 else 0.0, 4)
    }
    
    return metrics, result_df

# -------------------------- 6. 主函数（正确划分24例微调+12例验证） --------------------------
def main(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.devices
    if not torch.cuda.is_available():
        raise ValueError("未检测到GPU，请检查CUDA环境")
    
    save_folder = pathlib.Path(args.save_folder)
    save_folder.mkdir(parents=True, exist_ok=True)
    print(f"结果保存目录：{save_folder}")
    
    # 加载外部数据（36例）
    print("\n" + "="*30 + " 加载外部数据 " + "="*30)
    full_csv = pd.read_csv(args.external_csv, encoding="utf-8-sig")
    total_cases = len(full_csv)
    assert total_cases == 36, f"外部数据应为36例，实际为{total_cases}例"
    print(f"加载外部数据成功：共{total_cases}例")
    
    # 3折分层划分（严格按24:12划分）
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    folds = list(skf.split(full_csv, full_csv['Label_2']))
    print(f"3折划分完成，每折微调{24}例，验证{12}例")
    
    # 加载全量数据用于基线评估
    full_loader, _ = get_fold_loader(
        args.external_data_root,
        full_csv,
        indices=range(total_cases),  # 全量36例
        is_train=False,
        batch_size=args.batch_size
    )
    
    # 1. 微调前基线评估
    print("\n" + "="*30 + " 微调前基线评估 " + "="*30)
    base_model = load_model(args)
    baseline_metrics, _ = evaluate_external(
        base_model, full_loader, save_folder,
        is_baseline=True
    )
    print("微调前基线指标：")
    for k, v in baseline_metrics.items():
        print(f"  {k}: {v}")
    
    # 2. 3折微调与验证（每折严格24例微调，12例验证）
    print("\n" + "="*30 + " 3折微调开始 " + "="*30)
    fold_results = []
    for fold, (train_idx, val_idx) in enumerate(folds, 1):
        print(f"\n{'='*20} 第{fold}/3折 {'='*20}")
        print(f"当前折划分：微调{len(train_idx)}例，验证{len(val_idx)}例")
        assert len(train_idx) == 24 and len(val_idx) == 12, \
            f"折数划分错误！期望24:12，实际{len(train_idx)}:{len(val_idx)}"
        
        # 获取当前折的训练数据CSV（用于统计类别分布）
        #train_csv = full_csv.iloc[train_idx].reset_index(drop=True)
        # 创建当前折的微调/验证加载器（关键：使用索引筛选数据）
        train_loader, _ = get_fold_loader(
            args.external_data_root,
            full_csv,
            indices=train_idx,  # 仅使用训练索引
            is_train=True,
            batch_size=args.batch_size
        )
        val_loader, _ = get_fold_loader(
            args.external_data_root,
            full_csv,
            indices=val_idx,  # 仅使用验证索引
            is_train=False,
            batch_size=args.batch_size
        )
        
        # 加载模型并微调
        model = load_model(args)
        model = freeze_layers(model)
        
        ord_balanced_loader = get_ord_balanced_loader(train_loader, base_sampling='instance')
        train_loader = ord_balanced_loader

        finetuned_model = finetune(model, train_loader, args)
        # 微调时传入train_csv（用于计算类别权重）
        #finetuned_model = finetune(model, train_loader, args, train_csv)
        
        # 评估当前折验证集
        print(f"\n评估第{fold}折验证集...")
        fold_metrics, _ = evaluate_external(
            finetuned_model, val_loader, save_folder,
            fold=fold, is_baseline=False
        )
        fold_results.append(fold_metrics)
        print(f"第{fold}折验证指标：")
        for k, v in fold_metrics.items():
            print(f"  {k}: {v}")
        
        # 保存当前折模型
        torch.save(
            finetuned_model.state_dict(),
            os.path.join(save_folder, f"finetuned_model_fold{fold}.pth")
        )
    
    # 3. 汇总微调前后对比
    print("\n" + "="*30 + " 微调前后对比 " + "="*30)
    avg_finetune_metrics = {
        k: round(np.mean([m[k] for m in fold_results]), 4)
        for k in fold_results[0].keys()
    }
    
    # 对比表格
    comparison = pd.DataFrame({
        "指标": list(baseline_metrics.keys()),
        "微调前（全量36例）": list(baseline_metrics.values()),
        "微调后（3折平均）": list(avg_finetune_metrics.values()),
        "变化量": [round(avg_finetune_metrics[k] - baseline_metrics[k], 4) 
                  for k in baseline_metrics.keys()]
    })
    print("\n微调前后指标对比：")
    print(comparison.to_string(index=False))
    
    # 保存结果
    comparison.to_csv(
        os.path.join(save_folder, "finetune_comparison.csv"),
        index=False, encoding='utf-8-sig'
    )
    print(f"\n对比结果已保存至：{os.path.join(save_folder, 'finetune_comparison.csv')}")
    
    # 汇总所有预测概率
    all_probs = [pd.read_csv(os.path.join(save_folder, "baseline_external_probabilities.csv"))]
    for fold in range(1, 4):
        all_probs.append(pd.read_csv(os.path.join(save_folder, f"fold{fold}_external_probabilities.csv")))
    pd.concat(all_probs).to_csv(
        os.path.join(save_folder, "all_external_probabilities.csv"),
        index=False, encoding='utf-8-sig'
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="36例外部数据3折微调验证")
    
    # 数据路径参数
    parser.add_argument("--external_data_root", type=str,
                        default='/nfs/zjq/prostate_ISUP/dataset/test_data_1/Dataset_crop_gamma',
                        help="外部数据根目录")
    parser.add_argument("--external_csv", type=str,
                        default='/nfs/zjq/prostate_ISUP/dataset/test_data_1/external_Train_ISUP.csv',
                        help="外部数据CSV文件路径")
    
    # 模型参数
    parser.add_argument("--pretrained_model_path", type=str,
                        default='/nfs/zjq/prostate_ISUP/new_result/Dataset_crop_gamma/RandAffine_133/20241130_154147_fold9_resnet50_batch16_lr0.0001_epochs300/best_model.pth',
                        help="原任务预训练模型路径")
    parser.add_argument("--model", type=str, default="resnet50",
                        help="模型名称(与原任务一致)")
    parser.add_argument("--attention", type=str, default="false",
                        help="注意力机制(与原任务一致)")
    parser.add_argument("--input_channels", type=int, default=5,
                        help="输入模态数(与原任务一致)")
    
    # 微调参数
    parser.add_argument("--batch_size", type=int, default=4,
                        help="微调批次大小")
    parser.add_argument("--finetune_lr", type=float, default=1e-5,
                        help="微调学习率")
    parser.add_argument("--finetune_epochs", type=int, default=1,
                        help="微调轮次")
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                        help="权重衰减")
    parser.add_argument("--workers", type=int, default=8,
                        help="数据加载线程数")
    
    # 环境参数
    parser.add_argument('--devices', type=str, default='0',
                        help='使用的GPU编号（如"0,1"）')
    
    # 结果保存
    parser.add_argument("--save_folder", type=str, default="/nfs/zjq/prostate_ISUP/finetune_results/resnet50_fold9",
                        help="结果保存目录")
    
    args = parser.parse_args()
    main(args)
    