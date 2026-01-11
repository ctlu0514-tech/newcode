import os
import nibabel as nib
import SimpleITK as sitk
import numpy as np

def process_nii_file(input_image_path,input_mask_path, output_path):
    # 处理nii文件的代码
    for filename in os.listdir(input_image_path):
        if filename.endswith('.nii'):
            image_file = os.path.join(input_image_path, filename)
            mask_file = os.path.join(input_mask_path, filename)
            target_file = os.path.join(output_path, filename)
            img_itk = sitk.ReadImage(image_file)
            label_itk = sitk.ReadImage(mask_file)

            img_arr = sitk.GetArrayFromImage(img_itk)
            label_arr = sitk.GetArrayFromImage(label_itk)
            temp = img_arr.copy()
            temp[label_arr != 1] = 0

            spacing = img_itk.GetSpacing()
            direction = img_itk.GetDirection()
            origin = img_itk.GetOrigin()

            init_itk = sitk.GetImageFromArray(temp)
            init_itk.SetOrigin(origin)
            init_itk.SetSpacing(spacing)
            init_itk.SetDirection(direction)
            sitk.WriteImage(init_itk, target_file)



# 源文件夹路径
input_image_path = '/nfs/wzy/data/XHL/fuyi/CT_BET-master/image_folder_MIP'
input_mask_path = '/nfs/wzy/data/XHL/fuyi/CT_BET-master/results_folderMIP/unet_CT_SS_2023126_022/predictions'
# 目标文件夹路径
target_folder = '/nfs/wzy/CODE/MCE/process/moveskullMIP'

# 确保目标文件夹存在
if not os.path.exists(target_folder):
    os.makedirs(target_folder)

process_nii_file(input_image_path,input_mask_path, target_folder)
