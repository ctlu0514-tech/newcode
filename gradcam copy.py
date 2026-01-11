# -!- coding: utf-8 -!-
import os
from PIL import Image
import torch
import os
import argparse
import numpy as np
from pytorch_grad_cam import GradCAM, ScoreCAM, GradCAMPlusPlus, AblationCAM, XGradCAM, EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, \
                                         deprocess_image, \
                                         preprocess_image
from torchvision.models import resnet50, resnet34
import cv2
from torchvision import transforms
import SimpleITK as sitk
from models.get_model import get_arch
import torch.nn as nn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import imageio
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from torchvision import models

import numpy as np
from scipy.ndimage import zoom
from monai.visualize.class_activation_maps import GradCAM
import matplotlib.pyplot as plt


def resize_image(ori_img, output_shape = [8,64,64]):
    
    output_img = np.zeros((len(ori_img),output_shape[0],output_shape[1],output_shape[2]))

    for i in range(len(ori_img)):
        img = np.array(ori_img[i])
        size = img.shape
        output_img[i] = zoom(img, (output_shape[0]/size[0], output_shape[1]/size[1], output_shape[2]/size[2]))

    return output_img

def resize_image2(ori_img, output_shape = [8,64,64]):
    
    output_img = np.zeros((len(ori_img),output_shape[0],output_shape[1],output_shape[2]))


    img = np.array(ori_img)
    size = img.shape
    output_img = zoom(img, (output_shape[0]/size[0], output_shape[1]/size[1], output_shape[2]/size[2]))

    return output_img

def getgradcamjpg(model):

    
    image_path_0 = '/nfs/wzy/CODE/pse/data/process/Fuyi/cam/1-an_gen_liang_/0.png'

    src_0 = Image.open(image_path_0).convert('RGB') 

    data_transform = transforms.Compose([transforms.ToTensor()])
    DWI0 = data_transform(src_0)

    
    src_tensor = np.stack([DWI0])
    print(src_tensor.shape)
    src_tensor = src_tensor[:, 0, :, :]
    # src_tensor = resize_image(src_tensor, (8, 64, 64))
    src_tensor = torch.tensor(src_tensor)
    src_tensor = torch.unsqueeze(src_tensor, dim=0)
    src_tensor = torch.unsqueeze(src_tensor, dim=0)
    src_tensor = src_tensor.float()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src_tensor = src_tensor.to(device)
    target_layers = [model.layer4]
    cam_DWI = GradCAM(nn_module=model, target_layers="layer4")
    # cam_DWI = GradCAM(model=model, target_layers=target_layers, use_cuda=False)
    
    print(src_tensor.shape)
    # grayscale_cam = cam_DWI(input_tensor=src_tensor)
    grayscale_cam = cam_DWI(x=src_tensor)
    print(grayscale_cam.shape)
    grayscale_cam = grayscale_cam[0, :]
    rgb_img_DWI = np.float32(src_0) / 255
    print(rgb_img_DWI.shape)
    # grayscale_cam = np.concatenate(grayscale_cam)
    s_itk_image = sitk.GetImageFromArray(grayscale_cam[0, :].cpu())
    # s_itk_image.CopyInformation(img_sitk)
    sitk.WriteImage(s_itk_image, r'C:\Users\34604\Desktop\pre\Dataset_five_N4_gamma\1002\1002DWI_img.nii.gz')
    grayscale_cam = np.resize(grayscale_cam.cpu(), (64, 64, 3))
    print(grayscale_cam.shape)
    visualization = show_cam_on_image(rgb_img_DWI, grayscale_cam)
    cv2.imwrite(r'C:\Users\34604\Desktop\camtest\grad.png', visualization)

parser = argparse.ArgumentParser()
parser.add_argument('--devices', default='0', type=str,help='Set the CUDA_VISIBLE_DEVICES env var from this string')
arguments = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = arguments.devices
device = torch.device('cuda')
torch.manual_seed(42)
model = get_arch(model_name='resnet50')
# model = resnet50()
# Path = '/nfs/wyr/multimodal-Rectal/result/rocplot/mutil-modal/20221209_161757_all_fold1_batch16_lr0.01_epochs500/best_model.pth'
#Path = '/nfs/wzy/CODE/pse/result/good/fuyi/result/crop/resnet34--772/20230623_124634_fold4_resnet34_batch16_lr1e-05_epochs200/best_model.pth'
Path = r"C:\Users\34604\Desktop\code\new_result\RandAffine_74\20241125_091614_fold3_resnet50_batch16_lr0.0001_epochs300\best_model.pth"

pretrained_dict = torch.load(Path, map_location=torch.device('cuda'))
model_dict = model.state_dict()
pretrained_dict = {k: v for k, v in pretrained_dict.items() if (k in model_dict and 'fc' not in k)}
# pretrained_dict = {k: v for k, v in pretrained_dict.items() if (k in model_dict and 'conv1' not in k)}
# 更新权重
model_dict.update(pretrained_dict)
model.load_state_dict(model_dict)
model.to(device)
model.cuda()
#getgradcamjpg(model)
for name, _ in model.named_modules(): print(name)

images = []

#Save_path = r'C:\Users\34604\Desktop\camtest\grad.nii'
#img_path1 = r'C:\Users\34604\Desktop\pre\Dataset_five_N4_gamma\1002\1002ADC_img.nii.gz'
#img_path2 = r'C:\Users\34604\Desktop\pre\Dataset_five_N4_gamma\1002\1002DWI_img.nii.gz'
#img_path3 = r'C:\Users\34604\Desktop\pre\Dataset_five_N4_gamma\1002\1002T2FS_img.nii.gz'
#img_path4 = r'C:\Users\34604\Desktop\pre\Dataset_five_N4_gamma\1002\1002CT_img.nii.gz'
#img_path5 = r'C:\Users\34604\Desktop\pre\Dataset_five_N4_gamma\1002\1002PET_img.nii.gz'


#img_path1 = r"C:\Users\34604\Desktop\data_test\Dataset_five_N4_gamma\5026\5026ADC_img.nii.gz"
#img_path2 = r"C:\Users\34604\Desktop\data_test\Dataset_five_N4_gamma\5026\5026DWI_img.nii.gz"
#img_path3 = r"C:\Users\34604\Desktop\data_test\Dataset_five_N4_gamma\5026\5026T2FS_img.nii.gz"
#img_path4 = r"C:\Users\34604\Desktop\data_test\Dataset_five_N4_gamma\5026\5026CT_img.nii.gz"
#img_path5 = r"C:\Users\34604\Desktop\data_test\Dataset_five_N4_gamma\5026\5026PET_img.nii.gz"

img_path1 = r"C:\Users\34604\Desktop\data_test\Dataset_crop\5026\5026ADC_img.nii.gz"
img_path2 = r"C:\Users\34604\Desktop\data_test\Dataset_crop\5026\5026DWI_img.nii.gz"
img_path3 = r"C:\Users\34604\Desktop\data_test\Dataset_crop\5026\5026T2FS_img.nii.gz"
img_path4 = r"C:\Users\34604\Desktop\data_test\Dataset_crop\5026\5026CT_img.nii.gz"
img_path5 = r"C:\Users\34604\Desktop\data_test\Dataset_crop\5026\5026PET_img.nii.gz"

img_sitk1 = sitk.ReadImage(img_path1, sitk.sitkFloat32)
img_sitk2 = sitk.ReadImage(img_path2, sitk.sitkFloat32)
img_sitk3 = sitk.ReadImage(img_path3, sitk.sitkFloat32)
img_sitk4 = sitk.ReadImage(img_path4, sitk.sitkFloat32)
img_sitk5 = sitk.ReadImage(img_path5, sitk.sitkFloat32)
image1= sitk.GetArrayFromImage(img_sitk1)
images.append(image1)
image2= sitk.GetArrayFromImage(img_sitk2)
images.append(image2)
image3= sitk.GetArrayFromImage(img_sitk3)
images.append(image3)
image4= sitk.GetArrayFromImage(img_sitk4)
images.append(image4)
image5= sitk.GetArrayFromImage(img_sitk5)
images.append(image5)

inputs = []
for i in range(5):
    ct_io = torch.tensor(images[i])
    ct_io = resize_image2(ct_io, (8, 64, 64))
    ct_io = torch.tensor(ct_io).to(device)
    input_ct_io = torch.unsqueeze(ct_io, dim=0)
    input_ct_io = torch.unsqueeze(input_ct_io, dim=0)
    inputs.append(input_ct_io)

combined_input = torch.cat(inputs, dim=1)

cam = GradCAM(nn_module=model, target_layers="layer4")


result = cam(x = combined_input)
print(result.shape)


weight = 0.7
# 创建一个新的图形对象，设置图形大小（可根据需要调整）
fig, axs = plt.subplots(2, 4, figsize=(15, 8))

for i in range(8):
    row = i // 4
    col = i % 4

    image_one = combined_input[0, 1, i, :, :].cpu()
    cam_one = result[0, 0, i, :, :]
    cam_ = cam_one[:, ::].cpu()
    image_ = image_one[:, ::]

    cam_image = cam_ * (1 - weight) + image_ * weight
    #cam_image = cam_ * image_
    cam_image_np = cam_image.detach().cpu().numpy()

    # 然后使用NumPy的np.max函数计算最大值
    cam_image_max = np.max(cam_image_np)
    cam_image = cam_image_np / cam_image_max
    #cam_image = cam_image / np.max(cam_image)
    #jet_image = plt.cm.jet_r(cam_image)

    # 在对应的子图位置绘制图像
    im = axs[row, col].imshow(cam_image, cmap='jet', interpolation='bilinear')
    axs[row, col].axis('off')  # 关闭坐标轴显示，使图像更整洁

# 调整子图之间的间距，可根据需要调整参数
plt.subplots_adjust(wspace=0.1, hspace=0.1)

# 创建一个颜色条，使用所有子图的图像数据来确定颜色范围
cbar_ax = fig.add_axes([0.92, 0.1, 0.02, 0.8])
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label('Value Range')

# 显示整个图形
plt.show()
'''
for i in range(8):
    # plt.subplot(2, 4, sub+1)

    image_one = combined_input[0, 0, i, :, :].cpu()
    cam_one = result[0, 0, i, :, :]
    cam_ = cam_one[:, ::].cpu()
    image_ = image_one[:, ::]

    cam_image = cam_ * (1-weight)+ image_* weight
    print(cam_image.shape)
    cam_image_np = cam_image.detach().cpu().numpy()

    # 然后使用NumPy的np.max函数计算最大值
    cam_image_max = np.max(cam_image_np)
    cam_image = cam_image_np / cam_image_max
    cam_image = cam_image / np.max(cam_image)
    print(cam_image.shape)
    plt.imshow(cam_image, cmap='jet', interpolation='None')
    plt.show()
'''

#for i in range(9):
    #print(i)
    #heatmap = result[0, 0, i, :, :].cpu().numpy()
    #silce = (heatmap * 255).astype(np.uint8)
    #image = Image.fromarray(silce, 'RGB')
    #imageio.imwrite(os.path.join(r'C:\Users\34604\Desktop\camtest', '{}.png'.format(i)), image)

#s_itk_image = sitk.GetImageFromArray(result.cpu())
# s_itk_image.CopyInformation(img_sitk)
#sitk.WriteImage(s_itk_image, Save_path)



