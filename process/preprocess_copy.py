import os
import csv
import SimpleITK as sitk
import numpy as np
import torch
import cv2 as cv

from image_utils import irm_min_max_preprocess, zscore_normalise, remove_unwanted_background, pad_or_crop_image, resize_image, pad_to_square,remove_no_label_slice


def preprocess(image_root, csv_file, pad_rate, normalisation, save_path):
    for row in csv_file:
        
        patient_id = row['id']
        print(patient_id)

        image_path = os.path.join(image_root, 'image', f'{patient_id}.nii')
        mask_path = os.path.join(image_root, 'label', f'{patient_id}Merge.nii')

        image = sitk.GetArrayFromImage(sitk.ReadImage(str(image_path)))
        mask = sitk.GetArrayFromImage(sitk.ReadImage(str(mask_path)))

        #按照标签的大小裁处ROI
        image_crop = remove_unwanted_background(image, mask, rate = pad_rate)
        shape = image_crop.shape[0]
        image_crop = np.transpose(image_crop,(1,2,0))
        image_crop = cv.resize(image_crop,(128,128),interpolation=cv.INTER_CUBIC)
        if shape == 1:
            image_crop = np.expand_dims(image_crop,axis=2)
        image_crop = np.transpose(image_crop,(2,0,1))
        # image_crop = resize_image(image_crop, resample_size=[64, 64, 8])
        
        
        # # Remove maximum extent of the zero-background to make future crop more useful
        # z_indexes, y_indexes, x_indexes = np.nonzero(image != 0)
        # # Add 1 pixel in each side
        # zmin, ymin, xmin = [max(0, int(np.min(arr) - 1)) for arr in (z_indexes, y_indexes, x_indexes)]
        # zmax, ymax, xmax = [int(np.max(arr) + 1) for arr in (z_indexes, y_indexes, x_indexes)]
        # image = image[zmin:zmax, ymin:ymax, xmin:xmax]
        # make the image shape consistent

        #完整图像，去掉无标签的切片
        # image,_ = remove_no_label_slice(image,mask)
        # image = pad_to_square(image)
        # image = resize_image(image, resample_size=[256, 256, 8])



        # shape = image.shape[0]
        # image = np.transpose(image,(1,2,0))
        # image = cv.resize(image,(128,128),interpolation=cv.INTER_CUBIC)
        # if shape == 1:
        #     image = np.expand_dims(image,axis=2)
        # image = np.transpose(image,(2,0,1))
        
        
        if normalisation == "minmax":
            # image = irm_min_max_preprocess(image, high_perc=99)
            image_crop = irm_min_max_preprocess(image_crop)
        elif normalisation == "zscore":
            image = zscore_normalise(image)
            # image_crop = zscore_normalise(image_crop)

        # image_bleed, image_bleed_label = remove_no_label_slice(image,mask)
            
        # image_bleed = sitk.GetImageFromArray(image_bleed)
        # sitk.WriteImage(image_bleed, save_path + 'image_bleed/'+ str(patient_id) + '.nii')
        
        # image_bleed_label = sitk.GetImageFromArray(image_bleed_label)
        # sitk.WriteImage(image_bleed_label, save_path + 'label/'+ str(patient_id) + '.nii')
        
        # image = sitk.GetImageFromArray(image)
        # sitk.WriteImage(image, save_path + 'image_re/'+ str(patient_id) + '.nii')
        
        image_crop = sitk.GetImageFromArray(image_crop)
        sitk.WriteImage(image_crop, save_path + 'image_crop/'+ str(patient_id) + '.nii')
        
data_root = '/nfs/qgc/data/PSE/Data/'
fuyi_save_path = '/nfs/qgc/pse/dataset/fuyi/'
tongji_save_path = '/nfs/qgc/pse/dataset/tongji/'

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
        

# preprocess(image_path, csv_file, pad_rate=1, normalisation='minmax', save_path = fuyi_save_path)
preprocess(test_image_path, test_csv_file, pad_rate=1, normalisation='minmax', save_path = tongji_save_path)