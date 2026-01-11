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



def resize_image(ori_img, output_shape = [8,64,64]):
    
    output_img = np.zeros((len(ori_img),output_shape[0],output_shape[1],output_shape[2]))

    for i in range(len(ori_img)):
        img = np.array(ori_img[i])
        size = img.shape
        output_img[i] = zoom(img, (output_shape[0]/size[0], output_shape[1]/size[1], output_shape[2]/size[2]))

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
    sitk.WriteImage(s_itk_image, '/nfs/wzy/CODE/pse/result/50/test/1.nii')
    grayscale_cam = np.resize(grayscale_cam.cpu(), (64, 64, 3))
    print(grayscale_cam.shape)
    visualization = show_cam_on_image(rgb_img_DWI, grayscale_cam)
    cv2.imwrite('/nfs/wzy/CODE/pse/result/50/test/grad.png', visualization)

parser = argparse.ArgumentParser()
parser.add_argument('--devices', default='7', type=str,help='Set the CUDA_VISIBLE_DEVICES env var from this string')
arguments = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = arguments.devices
device = torch.device('cuda')

model = get_arch(model_name='resnet34')
# model = resnet50()
# Path = '/nfs/wyr/multimodal-Rectal/result/rocplot/mutil-modal/20221209_161757_all_fold1_batch16_lr0.01_epochs500/best_model.pth'
Path = '/nfs/wzy/CODE/pse/result/good/fuyi/result/crop/resnet34--772/20230623_124634_fold4_resnet34_batch16_lr1e-05_epochs200/best_model.pth'

pretrained_dict = torch.load(Path, map_location=torch.device('cuda'))
model_dict = model.state_dict()
pretrained_dict = {k: v for k, v in pretrained_dict.items() if (k in model_dict and 'fc' not in k)}
# pretrained_dict = {k: v for k, v in pretrained_dict.items() if (k in model_dict and 'conv1' not in k)}
# 更新权重
model_dict.update(pretrained_dict)
model.load_state_dict(model_dict)
model.to(device)
model.cuda()
getgradcamjpg(model)
for name, _ in model.named_modules(): print(name)

Save_path = "/nfs/wzy/CODE/pse/result/50/test/ML_Guided_GradCaN.nii"
img_path = "/nfs/wzy/CODE/pse/data/process/Fuyi/image_crop/1-an_gen_liang_.nii"
img_sitk = sitk.ReadImage(img_path, sitk.sitkFloat32)
image= sitk.GetArrayFromImage(img_sitk)
ct_io = torch.tensor(image).to('cuda')
input_ct_io = torch.unsqueeze(ct_io, dim=0)
input_ct_io = torch.unsqueeze(input_ct_io, dim=0)
cam = GradCAM(nn_module=model, target_layers="layer4")


result = cam(x = input_ct_io)
print(result.shape)
# for i in range(8):
#     heatmap = result[0, 0, i, :, :].cpu().numpy()
#     silce = (heatmap * 255).astype(np.uint8)
#     image = Image.fromarray(silce, 'RGB')
#     imageio.imwrite(os.path.join('/nfs/wzy/CODE/pse/result/50/test/', '{}.png'.format(i)), image)
s_itk_image = sitk.GetImageFromArray(result.cpu())
# s_itk_image.CopyInformation(img_sitk)
sitk.WriteImage(s_itk_image, Save_path)



