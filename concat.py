import os
import pandas as pd

# 指定需要遍历的文件夹路径
folder_path = '/nfs/zjq/prostate_ISUP/new_result/Dataset_crop_gamma/RandAffine_133'

# 获取文件夹下所有子文件夹的名称
subfolders = [f.path for f in os.scandir(folder_path) if f.is_dir()]

# 用于存储所有同名 CSV 文件的数据
all_data = []

# 遍历每个子文件夹
for subfolder in subfolders:
    # 构建同名 CSV 文件的路径
    file_paths = [
        os.path.join(subfolder, f'patients_result_fold{i}.csv') for i in range(10)
    ]
    # 检查文件是否存在
    existing_files = [file_path for file_path in file_paths if os.path.exists(file_path)]
    
    if len(existing_files) > 0:
        # 读取 CSV 文件并提取指定的两列
        data_frames = [pd.read_csv(file_path) for file_path in existing_files]
        selected_columns = [df[['patient_id', 'outputs']] for df in data_frames] 
        
        # 将所有数据拼接起来
        concatenated_data = pd.concat(selected_columns)
        all_data.append(concatenated_data)
    else:
        print(f'No CSV files found in {subfolder}')

# 将所有数据拼接起来
result = pd.concat(all_data)

# 打印拼接后的结果
print(result)

result.to_excel("/nfs/zjq/prostate_ISUP/new_result/RandAffine_133_resnet50.xlsx", index=False)