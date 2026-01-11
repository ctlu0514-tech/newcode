import os
import shutil
import numpy as np
import pydicom
from scipy.ndimage import zoom
import SimpleITK as sitk
import pickle
import glob
import cv2
import slicer
import random
import nibabel as nib
try:
  import pydicom as dicom
except:
  # Slicer-4.10 backward compatibility
  import dicom
import matplotlib.pyplot as plt 
import argparse
import os
import re
import xlrd
import time
from tqdm import tqdm
import skimage
from scipy.ndimage import zoom

parser = argparse.ArgumentParser(description='Data Preprogress')
parser.add_argument('--nii', default = False)
parser.add_argument('--crop', default = False)
parser.add_argument('--bfc', default = False)
parser.add_argument('--enhancement', default = False)
parser.add_argument('--hist', default = False)
parser.add_argument('--denoi', default = False)
parser.add_argument('--gray', default = True)


FilesPath = '/nfs/zjq/prostate_ISUP/dataset/prostate_dataset'
#ExcelPath = r'/nfs2/whj/mutil-modal/Dataset/roi3.xlsx'
WritePath = '/nfs/zjq/prostate_ISUP/dataset/data_7'
def resize_image(ori_img, output_shape = [8,64,64]):
    
    output_img = np.zeros((len(ori_img),output_shape[0],output_shape[1],output_shape[2]))

    for i in range(len(ori_img)):
        img = np.array(ori_img[i])
        size = img.shape
        output_img[i] = zoom(img, (output_shape[0]/size[0], output_shape[1]/size[1], output_shape[2]/size[2]))

    return output_img

def resize_img(ori_img , output_shape):
    ori_img_size = ori_img.shape
    out_img = zoom(ori_img, (output_shape[0]/ori_img_size[0], output_shape[1]/ori_img_size[1], output_shape[2]/ori_img_size[2]))
    return out_img

def create_folder(folder_path):
    if os.path.exists(folder_path):
        #print(f"Folder {folder_path} already exists. Skipping creation.")
        return
    os.makedirs(folder_path)
    #print(f"Folder {folder_path} created successfully.")


def rename_folders(directory):
    for folder_name in os.listdir(directory):
        if os.path.isdir(os.path.join(directory, folder_name)):
            new_name = folder_name[:4]
            os.rename(os.path.join(directory, folder_name), os.path.join(directory, new_name))

def copy_folders_and_files(input_directory, output_directory):
    for folder_name in os.listdir(input_directory):
        if os.path.isdir(os.path.join(input_directory, folder_name)):
            new_folder_path = os.path.join(output_directory, folder_name)
            os.makedirs(new_folder_path, exist_ok=True)
            for file_name in os.listdir(os.path.join(input_directory, folder_name)):
                if file_name.endswith(".nii"):
                    file_path = os.path.join(input_directory, folder_name, file_name)
                    shutil.copy(file_path, new_folder_path)

def rename_files(directory):
    for folder_name in os.listdir(directory):
        if os.path.isdir(os.path.join(directory, folder_name)):
            for file_name in os.listdir(os.path.join(directory, folder_name)):
                print(file_name)
                if "ADC" in file_name:
                    if "img" in file_name:
                        new_file_name = folder_name + "ADC_img.nii.gz"
                        os.rename(os.path.join(directory, folder_name, file_name),os.path.join(directory, folder_name, new_file_name))
                    else:
                        new_file_name = folder_name + "ADC.nii.gz"
                        os.rename(os.path.join(directory, folder_name, file_name),os.path.join(directory, folder_name, new_file_name))

                elif "DWI" in file_name:
                    if "img" in file_name:
                        new_file_name = folder_name + "DWI_img.nii.gz"
                        os.rename(os.path.join(directory, folder_name, file_name),os.path.join(directory, folder_name, new_file_name))
                    else:
                        new_file_name = folder_name + "DWI.nii.gz"
                        os.rename(os.path.join(directory, folder_name, file_name),os.path.join(directory, folder_name, new_file_name))
                elif "T2" in file_name:
                    if "img" in file_name:
                        new_file_name = folder_name + "T2FS_img.nii.gz"
                        os.rename(os.path.join(directory, folder_name, file_name),os.path.join(directory, folder_name, new_file_name))
                    else:
                        new_file_name = folder_name + "T2FS.nii.gz"
                        os.rename(os.path.join(directory, folder_name, file_name),os.path.join(directory, folder_name, new_file_name))

def write(WritePath, img, origin, direction, space,filename):
    #保存nii文件
    
    niftiwritePath = os.path.join(WritePath, filename + '.nii.gz')
    savedImg = sitk.GetImageFromArray(img)
    savedImg.SetOrigin(origin)
    savedImg.SetDirection(direction)
    savedImg.SetSpacing(space)
    sitk.WriteImage(savedImg, niftiwritePath)

def dcm_to_nii(inname,outname,filename):
    img,origin, direction, space= read_dicom_series(inname)
    print(filename)
    print(img.shape)
    write(outname, img, origin, direction, space,filename)

def dcm_to_nii_CT(inname,outname,filename):
    img,origin, direction, space= read_dicom_series(inname)
    print(img.shape)
    write(outname, img, origin, direction, space,filename)
    return img.shape,origin,direction,space

def dcm_to_nii_PET(inname,outname,filename,shape,origin1,direction1,space1):
    img,origin, direction, space= read_dicom_series(inname)
    img = resize_img(img,shape)
    write(outname, img, origin1, direction1, space1,filename)




def nii_to_gz(inname,outname,filename):
    img, origin, direction, space = read_nii(inname)
    print(filename)
    print(img.shape)
    write(outname, img, origin, direction, space, filename)

def read_dicom_series(folder_path):
    reader = sitk.ImageSeriesReader()
    dicomFiles = reader.GetGDCMSeriesFileNames(folder_path)
    reader.SetFileNames(dicomFiles)
    dicom = reader.Execute()
    image = sitk.GetArrayFromImage(dicom)
    origin =dicom.GetOrigin()
    direction = dicom.GetDirection()
    space = dicom.GetSpacing()
    if(image.ndim == 4):
        image = image[0,:,:,:]
        #print(image.shape)

    return image, origin, direction, space

def read_nii(imagePath):
    image = sitk.ReadImage(str(imagePath))
    image_arr = sitk.GetArrayFromImage(image)
    origin =image.GetOrigin()
    direction = image.GetDirection()
    space = image.GetSpacing()
    return image_arr, origin, direction, space

def process_folders(inpath, outpath):
    fileList = os.listdir(inpath)
    num = len(fileList)
    for i in range(0, num):
        try:
            inpath2 = os.path.join(inpath,fileList[i])
            outpath2 = os.path.join(outpath,fileList[i])
            create_folder(outpath2)
            fileList2 = os.listdir(inpath2)
            num2 = len(fileList2)
            for j in range(0,num2):
                inpath3 = os.path.join(inpath2,fileList2[j])
                print(inpath3)
                if 'nii' in fileList2[j]:
                    nii_to_gz(inpath3,outpath2,fileList2[j])
                else:
                    dcm_to_nii(inpath3,outpath2,fileList2[j] + '_img')
        except:
            print("Here is error " + fileList[i])

def process_folders_CT_PET(inpath, outpath):
    fileList = os.listdir(inpath)
    num = len(fileList)
    for i in range(0, num):
        try:
            print(fileList[i] + " image start")
            inpath2 = os.path.join(inpath,fileList[i])
            outpath2 = os.path.join(outpath,fileList[i])
            fileList2 = os.listdir(inpath2)
            num2 = len(fileList2)
            for j in range(0,num2):
                if 'nii' not in fileList2[j]:
                    inpath3 = os.path.join(inpath2,fileList2[j])
            inpath3CT = os.path.join(inpath3,'CT')
            inpath3PET = os.path.join(inpath3,'PET')
            outnameCT = fileList[i]+'CT_img'
            outnamePET = fileList[i]+'PET_img'
            create_folder(os.path.join(outpath,fileList[i]))
            shape,origin,direction,space = dcm_to_nii_CT(inpath3CT,outpath2,outnameCT)
            dcm_to_nii_PET(inpath3PET,outpath2,outnamePET,shape,origin,direction,space)
        except:
            print("Here is error " + fileList[i])

def process_folders_CT_PET_seg(inpath, outpath):
    fileList = os.listdir(inpath)
    num = len(fileList)
    for i in range(0, num):
        try:
            print(fileList[i] + " ROI start")
            name = fileList[i]
            outname = os.path.join(outpath,name)
            inpath2 = os.path.join(inpath,fileList[i])
            fileList2 = os.listdir(inpath2)
            num2 = len(fileList2)
            for j in range(0,num2):
                if 'nii' in fileList2[j]:
                    inname = os.path.join(inpath2,fileList2[j])
                    shutil.copy(inname, os.path.join(outname, name+'_PETCT.nii.gz'))
        except:
            print("Here is error " + fileList[i])

def hist_equalization(input_image):
    '''
    直方图均衡（适用于灰度图）
    :param input_image: 原图像
    :return: 均衡后的图像
    '''
    input_img = input_image * 1023 / np.max(input_image)
    input_img = input_img.astype(int)
    output_imgae = np.copy(input_img) # 输出图像，初始化为输入
    input_image_cp = np.copy(input_img) # 输入图像的副本
    z, y, x = input_image_cp.shape # 输入图像的尺寸（行、列）
    pixels_total_num = z * y * x # 输入图像的像素点总数
    input_image_grayscale_P = [] # 输入图像中各灰度级出现的概率，亦即输入图像直方图
    # 求输入图像中各灰度级出现的概率，亦即输入图像直方图

    max_pix = int(input_image.max())
    for i in range(1024):
        # min = input_image_cp >= i
        # max = input_image_cp < i+1
        # num = np.sum(1. * min * max)
        # input_image_grayscale_P.append(num / pixels_total_num)
        input_image_grayscale_P.append(np.sum(input_image_cp == i) / pixels_total_num)
    # 求解输出图像
    t = 0        # 输入图像的灰度级分布函数F
    for i in range(1024):
        t = t + input_image_grayscale_P[i]
        # min = input_image_cp >= i
        # max = input_image_cp < i+1
        # output_imgae[np.where(1. * min * max)] = (max_pix - 1) * t
        output_imgae[np.where(input_image_cp == i)] = 1023 * t

    output_imgae = output_imgae.astype(float)
    return output_imgae

def N4BiasFieldCorrection(input_image):
    z_indexes, y_indexes, x_indexes = np.nonzero(input_image != 0)
    # Add 1 pixel in each side
    zmin, ymin, xmin = [max(0, int(np.min(arr) - 1)) for arr in (z_indexes, y_indexes, x_indexes)]
    zmax, ymax, xmax = [int(np.max(arr) + 1) for arr in (z_indexes, y_indexes, x_indexes)]
    output_image = np.zeros(input_image.shape)

    crop_image = input_image[zmin:zmax, ymin:ymax, xmin:xmax]
    print(input_image.shape, crop_image.shape)
    img = sitk.GetImageFromArray(crop_image)
    mask_image = sitk.OtsuThreshold(img, 0, 1, 200)
    img = sitk.Cast(img, sitk.sitkFloat32)
    # vol = sitk.N4BiasFieldCorrection(img, mask_image)  #N4
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    vol = corrector.Execute(img, mask_image)
    # output_image = sitk.Cast(output_image, sitk.sitkInt16)
    vol = sitk.GetArrayFromImage(vol)
    output_image[zmin:zmax, ymin:ymax, xmin:xmax] = vol
    return output_image

def gamma_transformation(image,gamma):
    image = image / np.max(image)
    New = np.power(image, gamma)
    print("gamma增强进行中.....")
    return New

def denoising(img):
    noise = np.random.normal(0, 50, size=img.size).reshape(img.shape[0], img.shape[1], img.shape[2])
    img = img + noise
    img = np.clip(img, 0, 255)
    img = img / 255

    # 算术平均滤波
    img1 = np.transpose(img, (2, 0, 1))  # 转换成[channel,H,W]形式
    m = 3  # 定义滤波核大小
    n = 3
    rec_img = np.zeros((img1.shape[0], img1.shape[1] - m + 1, img1.shape[2] - n + 1))
    for channel in range(rec_img.shape[0]):
        for i in range(rec_img[channel].shape[0]):
            for j in range(rec_img[channel].shape[1]):
                rec_img[channel][i, j] = img1[channel][i:i + m, j:j + n].sum() / (m * n)
    rec_img = np.transpose(rec_img, (1, 2, 0))
    return rec_img
def folderdenoise():
    FilesPath = r"D:\Dataset\Dataset_N4"
    fileList = os.listdir(FilesPath)
    outpath = os.path.join(WritePath, 'Dataset_denoise')
    num = len(fileList)
    Serial = ['ADC', 'DWI', 'T2FS']
    for i in range(0, num):
        inpath2 = os.path.join(FilesPath, fileList[i])
        outpath2 = os.path.join(outpath, fileList[i])
        create_folder(outpath2)
        for imgNo in range(3):
            try:
                ts = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} reading')
                imgname = fileList[i] + Serial[imgNo] + '_img.nii.gz'
                imgfile = os.path.join(inpath2, imgname)
                img, origin, direction, space = read_nii(imgfile)
                te1 = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} read in {te1 - ts} s')
                mbimgimg = denoising(img)
                write(outpath2, mbimgimg, origin, direction, space, fileList[i] + Serial[imgNo] + '_img')
                te2 = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} done in {te2 - ts} s,')
            except:
                print(f'{fileList[i]} {Serial[imgNo]} have some Error!!!!!!!')
def ImageEnhancement():
    FilesPath = "/nfs/zjq/prostate_ISUP/dataset/data_7/Dataset_five_N4"
    fileList = os.listdir(FilesPath)
    outpath = os.path.join(WritePath, 'Dataset_five_N4_gamma')
    num = len(fileList)
    Serial = ['ADC', 'DWI', 'T2FS','CT','PET']
    for i in range(0, num):
        inpath2 = os.path.join(FilesPath, fileList[i])
        outpath2 = os.path.join(outpath, fileList[i])
        create_folder(outpath2)
        for imgNo in range(5):
            try:
                ts = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} reading')
                imgname = fileList[i] + Serial[imgNo] + '_img.nii.gz'
                imgfile = os.path.join(inpath2, imgname)
                img, origin, direction, space = read_nii(imgfile)
                te1 = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} read in {te1 - ts} s')
                mbimgimg = gamma_transformation(img, 0.8)
                write(outpath2, mbimgimg, origin, direction, space, fileList[i] + Serial[imgNo] + '_img')
                te2 = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} done in {te2 - ts} s,')
            except:
                print(f'{fileList[i]} {Serial[imgNo]} have some Error!!!!!!!')

def BiasFieldCorrection():
    #FilesPath = "/data/qh_20T_share_file/yyp/EPE/Dataset/Dataset_crop"
    FilesPath = "/nfs/zjq/prostate_ISUP/dataset/data_7/Dataset_crop"
    fileList = os.listdir(FilesPath)
    outpath = os.path.join(WritePath,'Dataset_five_N4')
    num = len(fileList)
    Serial = ['ADC','DWI','T2FS','CT','PET']
    #Serial = ['CT','PET']
    for i in range(0,num):
        inpath2 = os.path.join(FilesPath,fileList[i])
        outpath2 = os.path.join(outpath,fileList[i])
        create_folder(outpath2)
        for imgNo in range(5):
            try:
                ts = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} reading')
                imgname =  fileList[i]+Serial[imgNo]+'_img.nii.gz'
                #laname = fileList[i]+Serial[imgNo]+'.nii.gz'
                imgfile = os.path.join(inpath2,imgname)
                #lafile = os.path.join(inpath2,laname)
                img, origin, direction, space = read_nii(imgfile)
                #label, origin, direction, space = read_nii(lafile)
                te1 = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} read in {te1 - ts} s')
                mbimgimg = N4BiasFieldCorrection(img)
                #mblaimg = gamma_transformation(label,0.8)
                write(outpath2, mbimgimg, origin, direction, space,fileList[i]+Serial[imgNo]+'_img')
                #write(outpath2, mblaimg, origin, direction, space,fileList[i]+Serial[imgNo])
                te2 = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} done in {te2 - ts} s,')
            except:
                print(f'{fileList[i]} {Serial[imgNo]} have some Error!!!!!!!')


def folder_hist():
    FilesPath = "/nfs/zjq/prostate_ISUP/dataset/data_7/Dataset_crop"
    fileList = os.listdir(FilesPath)
    outpath = os.path.join(WritePath, 'Dataset_crop_hist')
    num = len(fileList)
    Serial = ['ADC','DWI','T2FS','CT','PET']
    for i in range(0, num):
        inpath2 = os.path.join(FilesPath, fileList[i])
        outpath2 = os.path.join(outpath, fileList[i])
        create_folder(outpath2)
        for imgNo in range(5):
            try:
                ts = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} reading')
                imgname = fileList[i] + Serial[imgNo] + '_img.nii.gz'
                # laname = fileList[i]+Serial[imgNo]+'.nii.gz'
                imgfile = os.path.join(inpath2, imgname)
                # lafile = os.path.join(inpath2,laname)
                img, origin, direction, space = read_nii(imgfile)
                # label, origin, direction, space = read_nii(lafile)
                te1 = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} read in {te1 - ts} s')
                mbimgimg = hist_equalization(img)
                # mblaimg = gamma_transformation(label,0.8)
                write(outpath2, mbimgimg, origin, direction, space, fileList[i] + Serial[imgNo] + '_img')
                # write(outpath2, mblaimg, origin, direction, space,fileList[i]+Serial[imgNo])
                te2 = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} done in {te2 - ts} s,')
            except:
                print(f'{fileList[i]} {Serial[imgNo]} have some Error!!!!!!!')

def linear_gray_transform(img, a, b, c, d):
    """
    对图像进行线性灰度变换

    :param img: 输入的图像数据（numpy数组）
    :param a: 原始图像灰度范围的下限
    :param b: 原始图像灰度范围的上限
    :param c: 目标图像灰度范围的下限
    :param d: 目标图像灰度范围的上限
    :return: 线性灰度变换后的图像数据
    """
    height, width, depth = img.shape
    for i in range(height):
        for j in range(width):
            for k in range(depth):
                x = img[i, j, k]
                img[i, j, k] = ((d - c) * (x - a) / (b - a)) + c
    return img


def folder_linear_gray():
    """
    对指定文件夹下的医学图像进行线性灰度变换并保存结果
    """
    FilesPath = "/nfs/zjq/prostate_ISUP/dataset/data_7/Dataset_crop"
    fileList = os.listdir(FilesPath)
    outpath = os.path.join(WritePath, 'Dataset_crop_linear_gray')
    num = len(fileList)
    Serial = ['ADC', 'DWI', 'T2FS', 'CT', 'PET']

    for i in range(0, num):
        inpath2 = os.path.join(FilesPath, fileList[i])
        outpath2 = os.path.join(outpath, fileList[i])
        create_folder(outpath2)

        for imgNo in range(5):
            try:
                ts = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} reading')
                imgname = fileList[i] + Serial[imgNo] + '_img.nii.gz'
                imgfile = os.path.join(inpath2, imgname)
                img, origin, direction, space = read_nii(imgfile)
                te1 = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} read in {te1 - ts} s')

                # 进行线性灰度变换
                mbimgimg = linear_gray_transform(img, a=0, b=255, c=50, d=200)

                write(outpath2, mbimgimg, origin, direction, space, fileList[i] + Serial[imgNo] + '_img')
                te2 = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} done in {te2 - ts} s')
            except:
                print(f'{fileList[i]} {Serial[imgNo]} have some Error!!!!!!!')

def remove_unwanted_background(image, label, rate=1., threshold=1e-5):
    """Use to crop zero_value pixel from image.
    """
    non_zero_idx = np.nonzero(label > threshold)
    min_idx = [np.min(idx) for idx in non_zero_idx]
    # +1 because slicing is like range: not inclusive!!
    max_idx = [np.max(idx) + 1 for idx in non_zero_idx]
    
    y = max_idx[1] - min_idx[1]
    x = max_idx[2] - min_idx[2]
    length = int(max(y, x) * rate / 2)
    oy = int((max_idx[1] + min_idx[1]) / 2)
    ox = int((max_idx[2] + min_idx[2]) / 2)
    
    min_idx = [min_idx[0], oy - length, ox - length]
    max_idx = [max_idx[0], oy + length, ox + length]
    # min_idx = [0, oy - length, ox - length]
    # max_idx = [32, oy + length, ox + length]

    bbox = tuple(slice(_min, _max) for _min, _max in zip(min_idx, max_idx))
    return image[bbox]

def remove_no_label_slice(image, label):
    """Use to remove slices with no label.
    """
    non_zero_idx = np.nonzero(label)
    min_idx = np.min(non_zero_idx[0])
    max_idx = np.max(non_zero_idx[0])
    
    return image[min_idx:max_idx+1],label[min_idx:max_idx+1]

def pad_or_crop_image(image, seg=None, target_size=(128, 144, 144)):
    z, y, x = image.shape
    z_slice, y_slice, x_slice = [get_crop_slice(target, dim) for target, dim in zip(target_size, (z, y, x))]
    image = image[z_slice, y_slice, x_slice]
    if seg is not None:
        seg = seg[z_slice, y_slice, x_slice]
    todos = [get_left_right_idx_should_pad(size, dim) for size, dim in zip(target_size, [z, y, x])]
    padlist = []  # channel dim
    for to_pad in todos:
        if to_pad[0]:
            print(to_pad[1])
            print(to_pad[2])
            padlist.append((to_pad[1], to_pad[2]))
        else:
            padlist.append((0,0))
    print(padlist)        
    image = np.pad(image, padlist)
    if seg is not None:
        seg = np.pad(seg, padlist)
        return image, seg
    return image


def get_left_right_idx_should_pad(target_size, dim):
    if dim >= target_size:
        return [False]
    elif dim < target_size:
        pad_extent = target_size - dim
        # left = random.randint(0, pad_extent)
        left = int(pad_extent / 2)
        right = pad_extent - left
        return True, left, right


def get_crop_slice(target_size, dim):
    if dim > target_size:
        crop_extent = dim - target_size
        # left = random.randint(0, crop_extent)
        left = int(crop_extent / 2)
        right = crop_extent - left
        return slice(left, dim - right)
    elif dim <= target_size:
        return slice(0, dim)
    
def get_segmented_slices(image, segmentation):
    segmented_slices = []
    for z in range(image.shape[0]):
        if np.any(segmentation[z] == 0):
            segmented_slices.append(image[z])
            print(z)
    return segmented_slices

def read_label(label):
    #for z in range(label.shape[0]):
        for x in range(label.shape[1]):
            for y in range(label.shape[2]):
                print(label[0][x][y])


def calculate_min_square_size(array):
    # Calculate the center point of the array
    center = np.array(array.shape) // 2

    # Find the indices of all the 1s in the array
    indices = np.argwhere(array == 1)

    # Calculate the maximum distance from the center to any 1
    max_distance = np.max(np.linalg.norm(indices - center, axis=1))

    # Calculate the minimum square size that can encompass all the 1s
    min_square_size = int(np.ceil(2 * max_distance))

    return min_square_size

'''
def calculate_min_square_size(array):
    # Find the indices of all the 1s in the array
    indices = np.argwhere(array == 1)
    
    # Calculate the bounding box that encompasses all the 1s
    min_z, min_y, min_x = np.min(indices, axis=0)
    max_z, max_y, max_x = np.max(indices, axis=0)
    
    # Calculate the size of the bounding box
    z_size = max_z - min_z + 1
    y_size = max_y - min_y + 1
    x_size = max_x - min_x + 1
    
    # Return the size of the bounding box
    return z_size, y_size, x_size, min_z, min_y, min_x

def crop_image_based_on_label(image, label):
    # Calculate the bounding box size and starting point
    z_size, y_size, x_size, min_z, min_y, min_x = calculate_min_square_size(label)
    
    # Crop the image based on the bounding box
    cropped_image = image[min_z:min_z+z_size, min_y:min_y+y_size, min_x:min_x+x_size]
    cropped_label = label[min_z:min_z+z_size, min_y:min_y+y_size, min_x:min_x+x_size]
    
    return cropped_image, cropped_label
'''

def calculate_min_square_size(array):
    # Find the indices of all the 1s in the array
    indices = np.argwhere(array == 1)

    # Calculate the bounding box that encompasses all the 1s
    min_z, min_y, min_x = np.min(indices, axis=0)
    max_z, max_y, max_x = np.max(indices, axis=0)

    # Calculate the size of the bounding box
    z_size = max_z - min_z + 1
    y_size = max_y - min_y + 1
    x_size = max_x - min_x + 1

    # 找到三条边中的最大长度作为正方形边长
    square_size = max(z_size, y_size, x_size)

    return square_size, min_z, max_z, z_size, min_y, max_y, y_size, min_x, max_x, x_size


def crop_image_based_on_label(image, label):
    # Calculate the bounding box size and starting point for square
    square_size, min_z, max_z, z_size, min_y, max_y, y_size, min_x, max_x, x_size = calculate_min_square_size(label)
    center_z = (square_size - z_size) // 2
    center_y = (square_size - y_size) // 2
    center_x = (square_size - x_size) // 2

    margin_z = (square_size - z_size) % 2
    margin_y = (square_size - y_size) % 2
    margin_x = (square_size - x_size) % 2

    # Crop the image based on the square bounding box
    cropped_image = image[min_z - center_z:max_z + center_z + margin_z, min_y - center_y:max_y + center_y + margin_y, min_x - center_x:max_x + center_x + margin_x]
    cropped_label = label[min_z - center_z:max_z + center_z + margin_z, min_y - center_y:max_y + center_y + margin_y, min_x - center_x:max_x + center_x + margin_x]

    return cropped_image, cropped_label

def crop():
    FilesPath = '/nfs/zjq/prostate_ISUP/dataset/data_7/Dataset_nolabel'
    labelPath = '/nfs/zjq/prostate_ISUP/dataset/data_7/Dataset_nolabel'
    fileList = os.listdir(FilesPath)
    outpath = os.path.join(WritePath, 'Dataset_crop')
    num = len(fileList)
    Serial = ['ADC', 'DWI', 'T2FS', 'CT', 'PET']
    
    for i in range(0, num):
        inpath2 = os.path.join(FilesPath, fileList[i])
        outpath2 = os.path.join(outpath, fileList[i])
        labelPath2 = os.path.join(labelPath, fileList[i])
        os.makedirs(outpath2, exist_ok=True)  # Ensure the output directory exists
        for imgNo in range(5):
            try:
                ts = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} reading')
                imgname = fileList[i] + Serial[imgNo] + '_img.nii.gz'
                laname = fileList[i] + Serial[imgNo] + '.nii.gz'
                imgfile = os.path.join(inpath2, imgname)
                lafile = os.path.join(labelPath2, laname)
                img, origin, direction, space = read_nii(imgfile)  # Ensure read_nii is defined
                label, _, _, _ = read_nii(lafile)  # Reuse origin, direction, space from img if needed
                
                # Crop image based on label
                cropped_img, cropped_label = crop_image_based_on_label(img, label)
                
                # Optionally pad or crop to a target size
                target_size = (img.shape[0], cropped_img.shape[1], cropped_img.shape[2])  # Adjust as needed
                final_img, final_label = pad_or_crop_image(cropped_img, cropped_label, target_size)
                
                print(Serial[imgNo] + "......." + str(cropped_img.shape))
                write(outpath2, final_img, origin, direction, space, fileList[i] + Serial[imgNo] + '_img')  # Ensure write is defined
                write(outpath2, final_label, origin, direction, space, fileList[i] + Serial[imgNo])
                
                te2 = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} done in {te2 - ts} s,')
            except Exception as e:
                print(f'{fileList[i]} {Serial[imgNo]} 发生错误: {str(e)}')

def no_label():
    FilesPath = '/nfs/zjq/prostate_ISUP/dataset/data_7/dataset_nii'
    labelPath = '/nfs/zjq/prostate_ISUP/dataset/data_7/dataset_nii'
    fileList = os.listdir(FilesPath)
    outpath = os.path.join(WritePath, 'Dataset_nolabel')
    #outpath = '/data/qh_20T_share_file/yyp/EPE/Dataset/Dataset_nolabel'
    num = len(fileList)
    Serial = ['ADC', 'DWI', 'T2FS','CT','PET']
    for i in range(0, num):
        inpath2 = os.path.join(FilesPath, fileList[i])
        outpath2 = os.path.join(outpath, fileList[i])
        labelPath2 = os.path.join(labelPath, fileList[i])
        create_folder(outpath2)
        for imgNo in range(5):
            try:
                ts = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]} reading')
                imgname = fileList[i] + Serial[imgNo] + '_img.nii.gz'
                if(Serial[imgNo] == 'PET' or Serial[imgNo] == 'CT'):
                    laname = fileList[i] +  '_PETCT.nii.gz'
                else:
                    laname = fileList[i] + Serial[imgNo] + '.nii.gz'
                
                imgfile = os.path.join(inpath2, imgname)
                lafile = os.path.join(labelPath2, laname)
                img, origin, direction, space = read_nii(imgfile)
                label, origin, direction, space = read_nii(lafile)
                te1 = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]}read in {te1 - ts} s')
                mbimgimg, mblaimg = remove_no_label_slice(img,label)
                write(outpath2, mbimgimg, origin, direction, space, fileList[i] + Serial[imgNo] + '_img')
                write(outpath2, mblaimg, origin, direction, space, fileList[i] + Serial[imgNo])
                te2 = time.perf_counter()
                print(f'{fileList[i]} {Serial[imgNo]}done in {te2 - ts} s,')
            except:
                print(f'{fileList[i]} {Serial[imgNo]} have some Error!!!!!!!')

def copy_folder_with_path(src, dst):  
   if not os.path.exists(dst):  
       os.makedirs(dst)
   for item in os.listdir(src):  
       s = os.path.join(src, item)  
       d = os.path.join(dst, item)
       if os.path.isfile(s):  
           shutil.copy2(s, d)  
       elif os.path.isdir(s):  
           copy_folder_with_path(s, d)  
       else:  
           print(f"未知类型：{s}")

def fixerror():
    inpath = '/data/qh_20T_share_file/yyp/EPE/Dataset/Dataset_five_N4'
    dcmpath = '/data/qh_20T_share_file/yyp/EPE/Dataset/Data_PETCT/imag'
    outpath = '/data/qh_20T_share_file/yyp/EPE/Dataset/1/test'
    fileList = os.listdir(inpath)
    num = len(fileList)
    Serial = ['ADC', 'DWI', 'T2FS','CT','PET']
    
    for i in range(0, num):
         for imgNo in range(5):
            inpath2 = os.path.join(inpath,fileList[i])
            filename = os.path.join(inpath2,fileList[i] + Serial[imgNo]+'_img.nii.gz')
            if not (os.path.exists(filename)):
                print(filename)
                dcmpath2 = os.path.join(dcmpath,fileList[i])
                outpath2 = os.path.join(outpath,fileList[i])
                create_folder(outpath2)
                copy_folder_with_path(dcmpath2,outpath2)
            


def main(argv):
    if argv.nii:
        print("开始进行nii转换................")
        process_folders('/nfs/zjq/prostate_ISUP/dataset/prostate_dataset/mpMRI','/nfs/zjq/prostate_ISUP/dataset/data_7/dataset_nii')
        rename_files('/nfs/zjq/prostate_ISUP/dataset/data_7/dataset_nii')
        process_folders_CT_PET('/nfs/zjq/prostate_ISUP/dataset/prostate_dataset/PETCT','/nfs/zjq/prostate_ISUP/dataset/data_7/dataset_nii')
        process_folders_CT_PET_seg('/nfs/zjq/prostate_ISUP/dataset/prostate_dataset/PETCT','/nfs/zjq/prostate_ISUP/dataset/data_7/dataset_nii')

    if argv.crop:
        print("开始剪裁................")
        no_label()
        crop()
        print("结束剪裁................")

    if argv.bfc:
        print("开始N4校正................")
        BiasFieldCorrection()
        '''for i in range(10):
            try:
                BiasFieldCorrection()
            except:
                print(f"Restart loop {i} times")
                continue'''
        print("结束N4校正................")

    if argv.enhancement:
        print("开始gamma增强................")
        ImageEnhancement()
        print("结束gamma增强................")

    if argv.hist:
        print("开始直方图增强................")
        folder_hist()
        print("结束直方图增强................")

    if argv.denoi:
        print("开始去噪................")
        folderdenoise()
        print("结束去噪................")
    
    if argv.gray:
        print("开始线性灰度变换................")
        folder_linear_gray()
        print("结束线性灰度变换................")   

if __name__ == "__main__":
    arguments = parser.parse_args()
    main(arguments)
    # sys.exit(main())
