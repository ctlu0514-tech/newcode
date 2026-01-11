import os
import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm
import argparse
import csv

# 复用你的预处理函数（保持与训练时一致）
def choosezero(image):
    image[image == 0] = 0.001
    return image

def extract_file_names(serial, folder_path):
    for file_name in os.listdir(folder_path):
        if serial in file_name and "img.nii.gz" in file_name:
            return file_name

def collect_modal_percentiles(data_root, csv_path, modalities=['ADC', 'DWI', 'T2FS', 'CT', 'PET']):
    """
    收集所有训练样本各模态的1%和99%分位数
    返回：每个模态的分位数列表（用于后续计算全局分位数）
    """
    # 存储每个模态的分位数
    modal_percentiles = {modal: {'p1': [], 'p99': []} for modal in modalities}
    
    # 读取训练数据CSV
    with open(csv_path, encoding="utf-8-sig", mode="r") as f:
        csv_reader = csv.DictReader(f)
        total_patients = sum(1 for _ in csv_reader)  # 总样本数
        f.seek(0)  # 重置文件指针
        next(csv_reader)  # 跳过表头
        
        for row in tqdm(csv_reader, total=total_patients, desc="计算分位数"):
            patient_id = row['id']
            patient_folder = os.path.join(data_root, patient_id)
            
            # 跳过不存在的文件夹
            if not os.path.isdir(patient_folder):
                print(f"警告：患者{patient_id}文件夹不存在，已跳过")
                continue
            
            # 处理每个模态
            for modal in modalities:
                niiname = extract_file_names(modal, patient_folder)
                if not niiname:
                    print(f"警告：患者{patient_id}的{modal}模态缺失，已跳过")
                    continue
                
                # 读取图像并预处理
                img_path = os.path.join(patient_folder, niiname)
                image = sitk.GetArrayFromImage(sitk.ReadImage(img_path))
                image = choosezero(image)  # 处理零值（与训练时一致）
                
                # 提取非零区域（排除背景）
                non_zero = image[image > 0]
                if len(non_zero) == 0:
                    print(f"警告：患者{patient_id}的{modal}模态全为背景，已跳过")
                    continue
                
                # 计算当前样本的1%和99%分位数
                p1 = np.percentile(non_zero, 1)
                p99 = np.percentile(non_zero, 99)
                
                # 存储分位数
                modal_percentiles[modal]['p1'].append(p1)
                modal_percentiles[modal]['p99'].append(p99)
    
    return modal_percentiles

def calculate_global_percentiles(modal_percentiles):
    """
    计算全局分位数（所有样本的分位数的统计值）
    推荐使用所有样本分位数的中位数或95%分位数作为参考值
    """
    global_stats = {}
    for modal in modal_percentiles:
        p1_list = modal_percentiles[modal]['p1']
        p99_list = modal_percentiles[modal]['p99']
        
        if not p1_list or not p99_list:
            print(f"警告：{modal}模态无有效数据，跳过计算")
            continue
        
        # 计算分位数的统计值（多种参考方案）
        global_stats[modal] = {
            '样本数': len(p1_list),
            'p1_median': np.median(p1_list),  # 推荐使用中位数
            'p1_mean': np.mean(p1_list),
            'p1_95percentile': np.percentile(p1_list, 95),  # 排除极端小值
            'p99_median': np.median(p99_list),  # 推荐使用中位数
            'p99_mean': np.mean(p99_list),
            'p99_5percentile': np.percentile(p99_list, 5)   # 排除极端大值
        }
    
    return global_stats

def main(args):
    # 1. 收集所有训练样本的分位数
    modal_percentiles = collect_modal_percentiles(
        data_root=args.train_data_root,
        csv_path=args.train_csv,
        modalities=['ADC', 'DWI', 'T2FS', 'CT', 'PET']
    )
    
    # 2. 计算全局分位数（用于外部数据对齐）
    global_stats = calculate_global_percentiles(modal_percentiles)
    
    # 3. 打印结果（推荐使用中位数作为对齐参考）
    print("\n" + "="*50)
    print("原训练数据各模态分位数统计（推荐用于外部数据对齐）：")
    for modal in global_stats:
        stats = global_stats[modal]
        print(f"\n{modal}模态：")
        print(f"  有效样本数：{stats['样本数']}")
        print(f"  1%分位数（中位数）：{stats['p1_median']:.4f}")  # 推荐值
        print(f"  99%分位数（中位数）：{stats['p99_median']:.4f}")  # 推荐值
    
    # 4. 保存结果到CSV（便于后续参考）
    result_df = pd.DataFrame()
    for modal in global_stats:
        stats = global_stats[modal]
        row = {
            '模态': modal,
            '样本数': stats['样本数'],
            '推荐1%分位数': stats['p1_median'],
            '推荐99%分位数': stats['p99_median'],
            '1%分位数均值': stats['p1_mean'],
            '99%分位数均值': stats['p99_mean']
        }
        result_df = pd.concat([result_df, pd.DataFrame([row])], ignore_index=True)
    
    result_df.to_csv(args.save_path, index=False, encoding='utf-8-sig')
    print(f"\n结果已保存至：{args.save_path}")
    print("="*50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="计算原训练数据的分位数范围")
    parser.add_argument('--train_data_root', type=str, 
                        default='/nfs/zjq/prostate_ISUP/dataset/data_8/Dataset_crop_gamma',
                        help='原训练数据根目录（每个患者一个子文件夹）')
    parser.add_argument('--train_csv', type=str,
                        default='/nfs/zjq/prostate_ISUP/dataset/data_8/new_Train_ISUP.csv',
                        help='原训练数据的CSV文件路径（含id列）')
    parser.add_argument('--save_path', type=str, default='/nfs/zjq/prostate_ISUP/dataset/data_8/train_data_percentiles.csv',
                        help='分位数结果保存路径（CSV文件）')
    
    args = parser.parse_args()
    main(args)