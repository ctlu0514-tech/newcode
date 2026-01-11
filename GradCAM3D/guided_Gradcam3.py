## Import Libararies
from __future__ import absolute_import, division, print_function, unicode_literals
import os
import datetime
import numpy as np
import pandas as pd
import SimpleITK as sitk
import math
import cv2
from deploy_config import*
from loss_funnction_And_matrics import*
from Resnet_3D import resnet34
from matplotlib import pyplot as plt
from skimage.transform import resize
from Guided_GradCAM_3D_config import*
import torch.nn as nn
import imageio
from PIL import Image

# Function to get the image chunk fot guided GradCAM
def Get_image_array_Array_and_give_chunk(image_array,patch_slice_slice):

    Devide_integer=image_array.shape[0] // patch_slice_slice
    Reminder= image_array.shape[0] % patch_slice_slice
    print('CT Volume_Shape={}'.format(image_array.shape))
    print('Devide_integer={}'.format(Devide_integer))
    print('Reminder={}'.format(Reminder))
    print('Total of {} + {} ={} Should ={}'.format(patch_slice_slice*Devide_integer,Reminder,patch_slice_slice*Devide_integer+Reminder,image_array.shape[0]))

    lastpatch_starts_from= (image_array.shape[0])-patch_slice_slice
    print(lastpatch_starts_from)

    patch_list=[]
    patch_start=0
    patch_end=patch_slice_slice
    for i in range(Devide_integer):
        #print(patch_start)
        #print(patch_end)
        ct_volume=image_array[patch_start:patch_end,:,:]
        #print(ct_volume.shape)
        patch_list.append(ct_volume)
        patch_start+=patch_slice_slice
        patch_end+=patch_slice_slice

    last_slice_number_would_be=image_array.shape[0]
    print(last_slice_number_would_be)
    last_patch_When_making_nifty=(patch_slice_slice)-Reminder
    print(last_patch_When_making_nifty)
    Slice_will_start_from_here=last_slice_number_would_be-patch_slice_slice
    print(Slice_will_start_from_here)
    last_patch=image_array[Slice_will_start_from_here:,:,:]
    last_patch.shape
    patch_list.append(last_patch)

    return patch_list,last_patch_When_making_nifty

class CustomModel(nn.Module):
    def __init__(self, base_model):
        super(CustomModel, self).__init__()
        self.base_model = base_model
        print(len(self.base_model.layer4))
        self.layer_output = torch.nn.Sequential(*list(self.base_model.children())[:8])

    def forward(self, x):
        with torch.no_grad():
            output, _ = self.base_model(x)
            layer_output = self.layer_output(x)
        return layer_output, output


def Get_Build_model(Input_patch_size, Model_weight):
    Model_3D = resnet34()
    Model_3D.load_state_dict(torch.load(Model_weight))
    print('Loading The Model from this path--{}'.format(Model_weight))
    print(Model_3D)
    
    feature_map = []     # 建立列表容器，用于盛放输出特征图
    def forward_hook(module, inp, outp):     # 定义hook
        feature_map.append(outp)    # 把输出装入字典feature_map
    Model_3D.layer4.register_forward_hook(forward_hook)    # 对net.layer4这一层注册前向传播
    
    grad = []     # 建立列表容器，用于盛放特征图的梯度
    def backward_hook(module, inp, outp):    # 定义hook 
        grad.append(outp)    # 把输出装入列表grad
    Model_3D.layer4.register_full_backward_hook(backward_hook)    # 对net.features这一层注册反向传播
    
    # 获取最后一个线性层的输出
    # Build_model = CustomModel(Model_3D)
    Build_model = Model_3D
    Build_model.cuda()
    
    # Build_model.eval()

    return Build_model, feature_map, grad


def Guided_GradCAM_3D(Grad_model,ct_io,Class_index):

    # Create a graph that outputs target convolution and output
    grad_model, feature_map, grad = Grad_model
    ct_io = torch.tensor(ct_io).to('cuda')
    input_ct_io = torch.unsqueeze(ct_io, dim=0)
    input_ct_io = torch.unsqueeze(input_ct_io, dim=0)
    
    # Extract filters and gradients
    predictions = grad_model(input_ct_io)
    cls_idx = torch.argmax(predictions[0]).item()
    loss = predictions[0][:, cls_idx].sum()
    grad_model.zero_grad() 
    # loss.requires_grad = True
    loss.backward(retain_graph=True)
    ##--Guided Gradient Part
    output = feature_map[0]
    grads = grad[0][0]
    gate_f = torch.gt(output, 0).float()
    gate_r = torch.gt(grads, 0).float()
    guided_grads = gate_f * gate_r * grads

    # Average gradients spatially
    weights = torch.mean(guided_grads.squeeze(0), dim=(1,2))
    # Build a ponderated map of filters according to gradients importance
    cam = torch.ones(output.shape[:1]+ output.shape[2:], dtype=torch.float32).to('cuda')
    # cam = torch.ones(output.shape[1:4], dtype=torch.float32).to('cuda')
    for index, w in enumerate(weights):
        cam += w * output[:, index]

    capi = resize(cam.detach().cpu().numpy(), ct_io.shape)
    capi = np.maximum(capi, 0)
    heatmap = (capi - capi.min()) / (capi.max() - capi.min())
    print(capi.shape)

    return heatmap

def generate_guided_grad_cam(Nifti_path,Model_weight,Class_index,Input_patch_size_slice_number,Layer_name,Save_path):
    # Reading the CT
    img_path=Nifti_path
    Class_index=Class_index
    Model_weight=Model_weight
    Layer_name=Layer_name
    img_sitk = sitk.ReadImage(img_path, sitk.sitkFloat32)
    image= sitk.GetArrayFromImage(img_sitk)
    Input_patch_size=[1,Input_patch_size_slice_number,image.shape[1],image.shape[2]]

    get_grad_model=Get_Build_model(Input_patch_size,Model_weight)
    ct_patch_chunk_List,last_patch_number=Get_image_array_Array_and_give_chunk(image_array=image,patch_slice_slice=Input_patch_size_slice_number)
    first_heatmap=Guided_GradCAM_3D(get_grad_model,ct_patch_chunk_List[0],Class_index=Class_index)
    heatmap_concat=first_heatmap
    for i in range(1,(len(ct_patch_chunk_List)-1)):
        from Resnet_3D import resnet34
        get_heatmap=Guided_GradCAM_3D(get_grad_model,ct_patch_chunk_List[i],Class_index=Class_index)
        heatmap_concat=np.concatenate((heatmap_concat, get_heatmap), axis=0)
    last_heatmap=Guided_GradCAM_3D(get_grad_model,ct_patch_chunk_List[-1],Class_index=Class_index)
    heatmap_concat=np.concatenate((heatmap_concat, last_heatmap[last_patch_number:,:,:]), axis=0)
    s_itk_image = sitk.GetImageFromArray(heatmap_concat)
    s_itk_image.CopyInformation(img_sitk)
    sitk.WriteImage(s_itk_image, Save_path)
    
    for i in range(8):
    # 选择哪个方向的切片都可以
        silce = heatmap_concat[i, :, :, 1]
        # 保存图像
        silce = (silce * 255).astype(np.uint8)
        image = Image.fromarray(silce, 'RGB')
        imageio.imwrite(os.path.join('/nfs/wzy/CODE/pse/result/50/test/', '{}.png'.format(i)), silce)
        
    return

if __name__ == '__main__':

    img_path=NIFTI_PATH
    Model_weight=MODEL_WEIGHT
    Class_index=CLASS_INDEX
    Input_patch_size_slice_number=INPUT_PATCH_SIZE_SLICE_NUMBER
    Layer_name=LAYER_NAME
    Save_path=SAVE_PATH
    generate_guided_grad_cam(img_path,Model_weight,Class_index,Input_patch_size_slice_number,Layer_name,Save_path)
