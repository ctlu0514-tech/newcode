import os
import csv
import SimpleITK as sitk
import numpy as np
import torch
import glob

from image_utils import irm_min_max_preprocess, zscore_normalise, remove_unwanted_background, pad_or_crop_image, resize_image, pad_to_square,remove_no_label_slice


def preprocess(image_root, csv_file, pad_rate, normalisation, save_path):
    for row in csv_file:

        patient_id = row['ResearchId']
        print(patient_id)
        image_path = os.path.join(image_root, f'{patient_id}','CT_PERFUSION','MIP_F2E','MIP_F2E.nii.gz')
        print(image_path)
        # mask_path = os.path.join(image_root, 'label', f'{patient_id}Merge.nii')

        image = sitk.GetArrayFromImage(sitk.ReadImage(str(image_path)))
        # mask = sitk.GetArrayFromImage(sitk.ReadImage(str(mask_path)))

        # image_crop = remove_unwanted_background(image, mask, rate = pad_rate)
        # image_crop = resize_image(image_crop, resample_size=[64, 64, 8])

        # Remove maximum extent of the zero-background to make future crop more useful
        # z_indexes, y_indexes, x_indexes = np.nonzero(image != 0)
        # Add 1 pixel in each side
        # zmin, ymin, xmin = [max(0, int(np.min(arr) - 1)) for arr in (z_indexes, y_indexes, x_indexes)]
        # zmax, ymax, xmax = [int(np.max(arr) + 1) for arr in (z_indexes, y_indexes, x_indexes)]
        # image = image[zmin:zmax, ymin:ymax, xmin:xmax]
        # make the image shape consistent
        # image = pad_to_square(image)
        # image = resize_image(image, resample_size=[256, 256, 14])
        #
        # if normalisation == "minmax":
        #     image = irm_min_max_preprocess(image, high_perc=98)
        #     # image_crop = irm_min_max_preprocess(image_crop)
        # elif normalisation == "zscore":
        #     image = zscore_normalise(image)
            # image_crop = zscore_normalise(image_crop)

        # image_bleed, image_bleed_label = remove_no_label_slice(image,mask)

        # image_bleed = sitk.GetImageFromArray(image_bleed)
        # sitk.WriteImage(image_bleed, save_path + 'image_bleed/'+ str(patient_id) + '.nii')

        # image_bleed_label = sitk.GetImageFromArray(image_bleed_label)
        # sitk.WriteImage(image_bleed_label, save_path + 'label/'+ str(patient_id) + '.nii')

        image = sitk.GetImageFromArray(image)
        sitk.WriteImage(image, save_path +  str(patient_id) + '.nii')

        # image_crop = sitk.GetImageFromArray(image_crop)
        # sitk.WriteImage(image_crop, save_path + 'image_crop/'+ str(patient_id) + '.nii')


data_root = '/nfs/wzy/CODE/MCE/data'
# fuyi_save_path = '/nfs/qgc/data/PSE/process/Fuyi/'
# tongji_save_path = '/nfs/qgc/data/PSE/process/Tongji/'
save_path = '/nfs/wzy/data/XHL/fuyi/CT_BET-master/image_folder_MIP/'

# image_path = os.path.join(data_root, '/*/CT_PERFUSION/CTP_T/CTP_T.nii.gz')
csv_path = '/nfs/wzy/CODE/MCE/data/MCE.csv'

# test_image_path = os.path.join(data_root, 'Tongji')
# test_csv_path = os.path.join(data_root, 'Tongji/tongji.csv')

csv_file = []

with open(csv_path, encoding="utf-8", mode="r") as f:
    csv_reader = csv.DictReader(f)
    for row in csv_reader:
        csv_file.append(row)


# test_csv_file = []
# with open(test_csv_path, encoding="utf-8", mode="r") as f:
#     test_csv_reader = csv.DictReader(f)
#     for row in test_csv_reader:
#         test_csv_file.append(row)


preprocess(data_root, csv_file, pad_rate=1.2, normalisation='minmax', save_path=save_path)
# preprocess(test_image_path, test_csv_file, pad_rate=1.2, normalisation='minmax', save_path = tongji_save_path)
