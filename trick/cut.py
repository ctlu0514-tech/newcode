import nibabel as nib
import matplotlib.pyplot as plt
import cv2
import numpy as np
import pydicom
import os
from PIL import Image
import SimpleITK as sitk
import re
from skimage import measure
import time

# 加载nii
def load_nii(path):
    img = nib.load(path)
    img_nii = img.get_fdata()
    img_nii = img_nii.transpose(2,1,0)  # nibabel导致x,y对换，图片旋转90°
    return img_nii

# 标签中出血帧
def find_label(merge_slices):
    lst=[]
    for i in range(merge_slices.shape[0]):
        tst = merge_slices[i,:,:]
        if tst.any():
            lst.append(i)
    return lst

# 重采样函数     
def resampleSize(sitkImage, resample_size):
    
    euler3d = sitk.Euler3DTransform()
    xsize, ysize, zsize = sitkImage.GetSize()
    xspacing, yspacing, zspacing = sitkImage.GetSpacing()
    
    length = resample_size[0]
    width = resample_size[1]
    depth = resample_size[2]
    
    new_spacing_x = xspacing/(length/float(xsize))
    new_spacing_y = yspacing/(width/float(ysize))
    new_spacing_z = zspacing/(depth/float(zsize))
    
    origin = sitkImage.GetOrigin()
    direction = sitkImage.GetDirection()
    #根据新的spacing 计算新的size
    newsize = (int(xsize*xspacing/new_spacing_x),int(ysize*yspacing/new_spacing_y),int(zsize*zspacing/new_spacing_z))
    newspace = (new_spacing_x, new_spacing_y, new_spacing_z)
    sitkImage = sitk.Resample(sitkImage,newsize,euler3d,sitk.sitkNearestNeighbor,origin,newspace,direction)
    region_resample = sitk.GetArrayFromImage(sitkImage)
    return region_resample


def bleed_area_range(image = None, rate = None, name = None, merge_path = None, resample_size=None):
    merge_name = name.replace('.nii', 'Merge.nii') # 统一顺序
    merge_slices = load_nii(merge_path + merge_name)
    lst = find_label(merge_slices)
    # 同病人切片大小一致
    max, max_w, max_h = 0, 0, 0
    max_area_1, max_area = [], []
    for i in lst:
        tst = merge_slices[i,:,:]
        _, tst_binary = cv2.threshold(tst, 0, 255, cv2.THRESH_BINARY) # 将灰度图转变为二值图
        tst_binary_8bit = np.uint8(tst_binary*255) # 将图片中的值缩放到范围[0.0,255.0]
        contours, _ = cv2.findContours(tst_binary_8bit, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        # 找出分离开的最大出血部位
        for j in range(len(contours)): 
            if max < len(contours[j]):
                max_area_1 = contours[j]
                max = len(contours[j])
        x, y, w, h = cv2.boundingRect(max_area_1)
        if max_w < w:
            max_w = w
        if max_h < h:
            max_h = h
    max_side = 0
    region_all = []
    # 按最大出血位置裁剪该病人所有切片
    for i in lst:
        tst = merge_slices[i,:,:]
        _, tst_binary = cv2.threshold(tst, 0, 255, cv2.THRESH_BINARY) # 将灰度图转变为二值图
        tst_binary_8bit = np.uint8(tst_binary*255) # 将图片中的值缩放到范围[0.0,255.0]
        contours,_ = cv2.findContours(tst_binary_8bit, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        # 找出分离开的最大出血部位
        max = 0
        for j in range(len(contours)):
            if max < len(contours[j]):
                max_area = contours[j]
                max = len(contours[j])
        x, y, w, h = cv2.boundingRect(max_area)
        
        # 正方形裁剪
        if max_w >= max_h:
            max_side = int(max_w * rate)
            y = int(y - (max_side-h) / 2)
            x = int(x - (max_side-w) / 2)
        elif max_w < max_h:
            max_side = int(max_h * rate)
            x = int(x - (max_side-w) / 2)
            y = int(y - (max_side-h) / 2)

        img = image[i,:,:]
        region_single = img[y : y + max_side, x : x + max_side]
        region_all.append(region_single)
        region = np.array(region_all)
        
    sitk_img = sitk.GetImageFromArray(region)
    region_resample = resampleSize(sitk_img, resample_size)
    
    # 查看数据
    # region_resample = sitk.GetImageFromArray(region_resample)
    # sitk.WriteImage(region_resample,r'C:\\Users\\windows\\Desktop\\code\\1.nii')
    return region_resample


image = load_nii(r'C:\Users\windows\Desktop\code\1-an_gen_liang_.nii')
region = bleed_area_range(image = image, rate = 1.2, name='1-an_gen_liang_.nii', merge_path = r'C:\\Users\\windows\\Desktop\\code\\', resample_size=(64, 64, 8))
print(type(region))