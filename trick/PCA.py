
import os
import pprint

import torch
import yaml
import csv
import numpy as np
# from torch.cuda.amp import autocast
from sklearn import metrics as mts
import matplotlib.pyplot as plt
from itertools import cycle
from sklearn import svm, datasets
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import roc_curve, auc
from sklearn import metrics
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
#from sklearn.datasets.samples_generator import make_blobs
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
PCA_feature = []
namelist = []
with open('/data/qh_20T_share_file/wzy/code/fusion/data/new/fypc.csv', encoding='utf-8-sig') as f:
    for row in csv.reader(f, skipinitialspace=True):
        print(row[0])
        namelist.append([row[1],row[0]])
        row.pop(0)
        row.pop(0)
        PCA_feature.append(row)
    feature = np.array(PCA_feature)
    print(feature.shape)
    pca1 = PCA(n_components=15)
    pca1.fit(feature)
    #返回所保留的n个成分各自的方差百分比
    print(pca1.explained_variance_ratio_)
    print(pca1.explained_variance_)
    feature = pca1.transform(feature) #降维后的feature
    print(feature.shape)
    print("成功输出五折的PCA")
    finallist = []
    num = len(namelist)
    for i in range(0,num):
        a = feature[i]
        a = np.insert(a,0,namelist[i][0])
        a = np.insert(a,0,namelist[i][1])
        finallist.append(a)
    
    print(finallist[0])
    np.savetxt('/data/qh_20T_share_file/wzy/code/fusion/data/new/fypc_pca.csv',finallist,delimiter=', ', fmt='%f')