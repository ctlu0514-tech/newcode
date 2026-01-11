import os
import csv
import SimpleITK as sitk
import numpy as np
import torch
import cv2

from image_utils import irm_min_max_preprocess, zscore_normalise, remove_unwanted_background, pad_or_crop_image, resize_image, pad_to_square,remove_no_label_slice


def preprocess(image_root, csv_file, pad_rate, normalisation, save_path):
    for row in csv_file:
        
        clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(6,6))
        patient_id = row['id']
        print(patient_id)

        image_path = os.path.join(image_root, 'image', f'{patient_id}.nii')
        image = sitk.ReadImage(str(image_path))
        image = sitk.GetArrayFromImage(image)
        print(image.shape)
        new_image = []
        for z in range(image.shape[0]):
            new_image.append(clahe.apply(image[z,:,:]))
        image = sitk.GetArrayFromImage(new_image)
        
        image_crop_path = os.path.join(image_root, 'image_crop', f'{patient_id}.nii')
        image_crop = sitk.ReadImage(str(image_crop_path))
        image_crop = sitk.GetArrayFromImage(image_crop)
        
        image = sitk.GetImageFromArray(image)
        sitk.WriteImage(image, save_path + 'image/'+ str(patient_id) + '.nii')
        
        image_crop = sitk.GetImageFromArray(image_crop)
        sitk.WriteImage(image_crop, save_path + 'image_crop/'+ str(patient_id) + '.nii')
        
data_root = '/nfs/wzy/CODE/pse/data/process/'
fuyi_save_path = '/nfs/wzy/CODE/pse/data/equalization/Fuyi/'
tongji_save_path = '/nfs/wzy/CODE/pse/data/equalization/Tongji/'

image_path = os.path.join(data_root, 'Fuyi')
csv_path = os.path.join(data_root, 'Fuyi/fuyi.csv')

test_image_path = os.path.join(data_root, 'Tongji')
test_csv_path = os.path.join(data_root, 'Tongji/tongji.csv')

csv_file = []
with open(csv_path, encoding="utf-8", mode="r") as f:
    csv_reader = csv.DictReader(f)
    for row in csv_reader:
        csv_file.append(row)

test_csv_file = []
with open(test_csv_path, encoding="utf-8", mode="r") as f:
    test_csv_reader = csv.DictReader(f)
    for row in test_csv_reader:
        test_csv_file.append(row)
        

preprocess(image_path, csv_file, pad_rate=1.2, normalisation='minmax', save_path = fuyi_save_path)
preprocess(test_image_path, test_csv_file, pad_rate=1.2, normalisation='minmax', save_path = tongji_save_path)