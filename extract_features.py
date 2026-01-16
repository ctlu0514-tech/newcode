import sys
from unittest.mock import MagicMock
from collections import OrderedDict # 用于修复权重键名

# ================== 0. 【环境修复】欺骗 Python 跳过缺失的库 ==================
sys.modules['torch_geometric'] = MagicMock()
sys.modules['torch_geometric.nn'] = MagicMock()
sys.modules['mamba_ssm'] = MagicMock()         
sys.modules['models.MutiCoupleMamba'] = MagicMock() 

import os
import glob
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import zoom
from tqdm import tqdm

# ================== 1. 路径与配置 ==================

# 结果文件夹根目录
RESULT_ROOT = '/data/qh_20T_share_file/lct/CT67/dl_work/new_code/results/RandAffine_three_1/'

# 图像数据根目录
DATA_ROOT = '/data/qh_20T_share_file/lct/CT67/dl_work/new_code/Dataset_crop_gamma'

# 最终特征保存路径
SAVE_PATH = '/data/qh_20T_share_file/lct/CT67/dl_work/new_code/features_output/features_cv_clean_10folds.csv'

# 指定要读取的模态 (严格对应训练时的顺序)
SERIAL_LIST = ['ADC', 'DWI', 'T2FS']

MODEL_NAME = 'resnet50'
INPUT_CHANNELS = 3
N_FOLDS = 10
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 引入模型定义
try:
    from models_EPE.get_model import get_arch
except ImportError:
    sys.path.append(os.getcwd())
    from models_EPE.get_model import get_arch

# ================== 2. 辅助函数 ==================

def extract_file_name(serial, folder_path):
    if not os.path.exists(folder_path):
        return None
    for file_name in os.listdir(folder_path):
        if serial in file_name and "img.nii.gz" in file_name:
            return file_name
    return None

def resize_volume(img, target_size=(8, 64, 64)):
    current_shape = img.shape
    zoom_factor = (target_size[0] / current_shape[0], 
                   target_size[1] / current_shape[1], 
                   target_size[2] / current_shape[2])
    img_resized = zoom(img, zoom_factor, order=1)
    return img_resized

def irm_min_max_preprocess(image):
    image[image == 0] = 0.001
    min_ = np.min(image)
    max_ = np.max(image)
    scale = max_ - min_
    if scale == 0:
        return image
    image = (image - min_) / scale
    return image

# Hook
features_blob = {}
def hook_fn(module, input, output):
    features_blob['feat'] = output

# ================== 3. 主程序 ==================

def main():
    print(f"开始执行特征提取 (10折 CV, 去除Fold列, 修复权重加载)...")
    
    all_results = []
    
    for fold_idx in range(N_FOLDS):
        print(f"\n{'='*20} Processing Fold {fold_idx} / {N_FOLDS-1} {'='*20}")
        
        # --- A. 寻找 Fold 目录 ---
        search_pattern = os.path.join(RESULT_ROOT, f"*fold{fold_idx}*")
        fold_dirs = glob.glob(search_pattern)
        if not fold_dirs:
            print(f"跳过 Fold {fold_idx} (未找到目录)")
            continue
        target_dir = fold_dirs[0]
        
        # --- B. 读取验证集名单 ---
        csv_path = os.path.join(target_dir, f"patients_result_fold{fold_idx}.csv")
        if not os.path.exists(csv_path):
            print(f"跳过 Fold {fold_idx} (无名单 csv)")
            continue
        
        df_val = pd.read_csv(csv_path)
        if 'patient_id' not in df_val.columns:
            print("CSV 缺少 patient_id 列，跳过")
            continue

        val_patient_ids = df_val['patient_id'].astype(str).tolist()
        print(f"  > 验证集人数: {len(val_patient_ids)}")
        
        # --- C. 加载模型 (已修复 module. 前缀问题) ---
        weight_path = os.path.join(target_dir, "best_model.pth")
        
        model = get_arch(MODEL_NAME, input_channels=INPUT_CHANNELS)
        model.to(DEVICE)
        
        try:
            checkpoint = torch.load(weight_path, map_location=DEVICE)
            
            # 获取 state_dict
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # 【修复关键】去除 'module.' 前缀
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                name = k[7:] if k.startswith('module.') else k 
                new_state_dict[name] = v
            
            model.load_state_dict(new_state_dict)
            
        except Exception as e:
            print(f"  模型加载失败: {e}")
            continue

        model.eval()
        
        # 注册 Hook
        try:
            handle = model.avgpool.register_forward_hook(hook_fn)
        except AttributeError:
            try:
                handle = model.module.avgpool.register_forward_hook(hook_fn)
            except AttributeError:
                print("无法挂载 Hook，跳过此 Fold")
                continue
        
        # --- D. 提取特征 ---
        success_count = 0
        for pid in tqdm(val_patient_ids, desc=f"Fold {fold_idx}"):
            
            patient_folder = os.path.join(DATA_ROOT, pid)
            modality_imgs = []
            missing_modality = False
            
            for serial in SERIAL_LIST:
                fname = extract_file_name(serial, patient_folder)
                if fname is None:
                    missing_modality = True
                    break
                
                img_path = os.path.join(patient_folder, fname)
                try:
                    itk_img = sitk.ReadImage(img_path)
                    arr = sitk.GetArrayFromImage(itk_img)
                    arr_resized = resize_volume(arr, target_size=(8, 64, 64))
                    modality_imgs.append(arr_resized)
                except Exception as e:
                    print(f"读取错误 {pid}: {e}")
                    missing_modality = True
                    break
            
            if missing_modality:
                continue
            
            try:
                img_stacked = np.stack(modality_imgs, axis=0).astype(np.float32)
                img_normalized = irm_min_max_preprocess(img_stacked)
                
                input_tensor = torch.from_numpy(img_normalized).unsqueeze(0).float().to(DEVICE)
                
                with torch.no_grad():
                    _ = model(input_tensor)
                
                feat_vec = features_blob['feat'].cpu().numpy().flatten()
                
                label_val = df_val[df_val['patient_id'].astype(str)==str(pid)]['label'].values[0]
                
                # 【修改】这里不再加入 fold 列
                record = {'patient_id': pid, 'label': label_val}
                for i, val in enumerate(feat_vec):
                    record[f'feat_{i}'] = val
                
                all_results.append(record)
                success_count += 1
                
            except Exception as e:
                print(f"推理错误 {pid}: {e}")
        
        handle.remove()
        features_blob.clear()

    # ================== 4. 保存 ==================
    if all_results:
        df_out = pd.DataFrame(all_results)
        
        # 只保留 patient_id, label 和 特征列
        base_cols = ['patient_id', 'label']
        feat_cols = sorted([c for c in df_out.columns if c.startswith('feat_')], key=lambda x: int(x.split('_')[1]))
        
        final_cols = base_cols + feat_cols
        df_out = df_out[final_cols]
        
        os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
        df_out.to_csv(SAVE_PATH, index=False)
        print(f"✅ 完成！干净的特征表(无Fold列)已保存至: {SAVE_PATH}")
    else:
        print("❌ 未提取到任何数据。")

if __name__ == '__main__':
    main()