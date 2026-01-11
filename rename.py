# -*- coding: utf-8 -*-
"""
Created on Tue Oct  8 16:47:32 2024

@author: kiki
"""

import os
import shutil

def rename_folders(root_folder):
    subfolders = [f for f in os.listdir(root_folder) if os.path.isdir(os.path.join(root_folder, f))]
    print(f"总共有 {len(subfolders)} 个子文件夹")

    folders_with_3_or_more_files = []
    files_not_rename = []
    sum = 0
    not_rename = False
    

    for pre_folder_name in subfolders:
        pre_folder_path = os.path.join(root_folder, pre_folder_name)
        for f  in os.listdir(pre_folder_path):
            if os.path.isdir(os.path.join(pre_folder_path, f)):
                folder_name = f
                folder_path = os.path.join(pre_folder_path, folder_name)
                subitems = os.listdir(folder_path)
                file_count = len(subitems)  # 直接统计最后一层的项
        
                print(f"{folder_name}有{file_count}个子文件夹/文件，分别叫{', '.join(subitems)}")
                if file_count >= 3:
                    folders_with_3_or_more_files.append(folder_name)
                    
                for subitem in subitems:
                    # 检查每个子项是否需要重命名
                    if 'Diagnosis' in subitem or '003' in subitem or '005' in subitem:
                        os.rename(os.path.join(folder_path, subitem), os.path.join(folder_path, 'CT'))
                        print(f'Renamed {subitem} to CT in folder {folder_name}')
                    elif 'WB_CTACBody' in subitem:
                        os.rename(os.path.join(folder_path, subitem), os.path.join(folder_path, 'PET'))
                        print(f'Renamed {subitem} to PET in folder {folder_name}')
                    else:
                        if not(not_rename):
                            not_rename = True
                            files_not_rename.append(folder_name)
                            if folder_name[0] in '123':
                                sum += 1
        not_rename = False
    print("包含3个及以上子文件夹的上一级文件夹有：", folders_with_3_or_more_files)
    print("没有改名的上一级文件夹有：", files_not_rename, ", 其中第一批数据有", sum, "个。")

def delete_folders(root_folder):
    subfolders = [f for f in os.listdir(root_folder) if os.path.isdir(os.path.join(root_folder, f))]
    required_folders = ['PET', 'CT']
    for pre_folder_name in subfolders:
        pre_folder_path = os.path.join(root_folder, pre_folder_name)
        for f  in os.listdir(pre_folder_path):
            if os.path.isdir(os.path.join(pre_folder_path, f)):
                folder_name = f
                folder_path = os.path.join(pre_folder_path, folder_name)
                subitems = os.listdir(folder_path)
                file_count = len(subitems)  # 直接统计最后一层的项
                if all(folder in subitems for folder in required_folders):
                    if file_count >= 3:
                        for folder in subitems:
                            if folder not in required_folders:
                                folder_path_full = os.path.join(folder_path, folder)
                                ct_path = os.path.join(folder_path, 'CT')
                                if os.path.exists(folder_path_full) and os.path.isdir(folder_path_full) and len(os.listdir(folder_path_full)) < len(os.listdir(ct_path)):
                                    # 删除文件夹及其所有内容
                                    shutil.rmtree(folder_path_full)
                                    print(f"Folder {folder_path_full} has been deleted successfully.")
                                else:
                                    print(f"Folder {folder_path_full} 有误请检查.")
                else:
                    print(f"{folder_path} pet/ct文件检查有误")

                

# 指定要遍历的根文件夹路径
root_folder = '/nfs/zjq/prostate_ISUP/dataset/prostate_dataset/PETCT'
rename_folders(root_folder)
delete_folders(root_folder)