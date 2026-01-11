import torch
import numpy as np
import torch.nn.functional as F
import pandas as pd
import SimpleITK as sitk
from torch.utils.data.dataset import Dataset
from torch.utils.data import DataLoader
import os.path as osp

class ClassDataset():
    def __init__(self, csv_path, data_path=None, transforms=None, mean=None, std=None, test=False):
        self.csv_path=csv_path
        df = pd.read_csv(self.csv_path)
        self.data_path = data_path
        self.im_list = df.id
        # self.dr = df[df.columns[1]].values

    def __getitem__(self, index):
        # load image and labels
        img = sitk.GetArrayFromImage(sitk.ReadImage(osp.join(self.data_path, self.im_list[index])))

        # dr = self.dr[index]
            
        return img

    def __len__(self):
        return len(self.im_list)

def mean_std():
    csv_path = '/nfs/wzy/CODE/pse/data/fuyi_image.csv'
    data_path = '/nfs/wzy/CODE/pse/data/fuyi_image'
    train_data = ClassDataset(csv_path=csv_path, data_path=data_path)
    plies_size = train_data[0].shape[0]
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=1, shuffle=False, num_workers=0,pin_memory=True)
    mean = torch.zeros(plies_size)
    std = torch.zeros(plies_size)
    for i_batch, batch in enumerate(train_loader):
        for i in range(plies_size):
            mean[i] = batch[0][i].float().mean()
            std[i] += batch[0][i].float().std()
    mean.div_(len(train_data))
    std.div_(len(train_data))
    return list(mean.numpy()), list(std.numpy())

# print(mean_std()[0])

# def mean_std():
#     # 16x图像
#     mean = [0.020673111, 0.026093163, 0.02755996, 0.032825563, 0.03700786, 0.03818427, 0.031303257, 0.041634846, 0.046214156, 0.045234732, 0.032257847, 0.027352674, 0.023640124, 0.01425826, 0.009839681, 0.0053003533]
#     std = [9.712161, 21.305023, 32.59894, 38.26892, 45.00288, 51.35633, 55.508324, 58.09446, 59.52488, 59.75724, 59.126816, 57.61641, 53.002895, 44.452854, 28.70845, 8.1227865]
#     return mean, std


