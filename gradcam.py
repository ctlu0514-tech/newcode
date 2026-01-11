import os
import torch
from torch.utils.data import ConcatDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import cv2
from tqdm import trange

from monai.visualize.class_activation_maps import CAM, GradCAM
from monai.transforms import *

from models.get_model import get_arch
from dataloader_3d import get_dataset

data_root = '/nfs/wzy/CODE/pse/data/process/'
cv_data_source = 'fuyi'
train_mode = 'Cross_Validation'
best_model = '/nfs/wzy/CODE/pse/result/good/fuyi/result/crop/resnet34--772/20230623_124634_fold4_resnet34_batch16_lr1e-05_epochs200/best_model.pth'

# load model
device = torch.device("cpu")
model = get_arch(model_name='resnet34').to(device)
model_path = os.path.join(best_model)
model.load_state_dict(torch.load(model_path, map_location='cpu' ), False)
model.eval()

train_dataset, val_dataset = get_dataset(data_root, cv_data_source, train_mode)
combined_dataset = ConcatDataset([train_dataset, val_dataset])

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1, num_workers=1)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, num_workers=1)
combined_loader = torch.utils.data.DataLoader(combined_dataset, batch_size=1, num_workers=1)

gradcam = GradCAM(nn_module=model, target_layers="layer4")

# get cam
cams = []
names = []
images = []
with trange(len(combined_loader)) as t:
    for i, batch in enumerate(combined_loader):
        names.append(batch['patient_id'])
        image = batch["image_crop"].numpy().squeeze()
        images.append(image)
        
        input = batch["image_crop"].to(device)
        cam_ =gradcam(input)
        cam_ = cam_.numpy().squeeze()
        cams.append(cam_)
        t.update()

import imageio
from PIL import Image
#show cam on image
cam = cams[0]
im = images[0]
print(names[0])

weight = 0.7
# plt.figure(figsize=(16,8))
for cam,im,name in zip(cams,images,names):
    for sub in range(8):
        # plt.subplot(2, 4, sub+1)

        image_one = im[sub, ...]
        cam_one = cam[sub, ...]
        cam_ = cam_one[:, ::]
        image_ = image_one[:, ::]

        cam_image = cam_ * (1-weight)+ image_* weight
        cam_image = cam_image / np.max(cam_image)
        plt.imshow(cam_image, cmap='jet', interpolation='None')
        # silce = (image_ * 255).astype(np.uint8)
        # file_path = f'/nfs/wzy/CODE/pse/result/50/test/{name}_slice{sub}.png'
        # imageio.imwrite(os.path.join(file_path), silce)
        # cv2.imwrite(f'/nfs/wzy/CODE/pse/result/50/heatmap/{cv_data_source}/772/{name}_slice{sub}.png', cam_image * 255)
        
    #     plt.axis('off')
    # plt.colorbar()
    # plt.show()