import os
import pprint

import torch
import yaml
import csv
import numpy as np
from torch.cuda.amp import autocast
from sklearn import metrics as mts
import matplotlib.pyplot as plt
from itertools import cycle
from sklearn import svm, datasets
from sklearn.metrics import roc_curve, auc,precision_recall_curve,average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.multiclass import OneVsRestClassifier


def save_args(args):
    """Save parsed arguments to config file.
    """
    config = vars(args).copy()
    del config['save_folder']
    # del config['seg_folder']
    pprint.pprint(config)
    config_file = args.save_folder / (args.exp_name + ".yaml")
    with config_file.open("w") as file:
        yaml.dump(config, file)


def generate_result(data_loader, model, args):
    metrics_list = ([])
    acc = 0.
    clovar = ['Proliferative','Differentiated','Immunoreactive','Mesenchymal']
    cmatrix = np.zeros(shape=(4,4),dtype=int)
    labels = ([])
    results = ([])
    # outputs_all=([[]])
    m=0
    for i, batch in enumerate(data_loader):
        m+=1;
    # print(m)
    outputs_all=np.zeros((m,4))
    n=0
    for i, batch in enumerate(data_loader):
        # measure data loading time
        images = batch['image'].cuda()
        patient_id = batch["patient_id"]
        label = batch["label"]
        meta = batch['metadata']
        
        with autocast():
            with torch.no_grad():
                outputs = model(images, meta)
                predict = torch.max(outputs, dim=1)[1]
        predict = predict.cpu()
        # print(outputs)
        # print(outputs.cpu().numpy())
        label = label.numpy()
        predict = predict.numpy()
        # print(predict,label)
        metrics = dict(
            patient_id = patient_id[0], 
            label = label[0], predict = predict[0],
        )
        
        labels.append(label[0])
        results.append(predict[0])
        metrics_list.append(metrics)
        # if n <m:
        #     outputs_all[n,:]=outputs.cpu().numpy()
        #     n+=1


        # outputs_all=np.append(outputs_all,outputs[0])

   ###########################################2D
    # labels=np.array(labels)
    # results=np.array(results)
    # print(len(labels))

    # y = label_binarize(labels, classes=[0, 1, 2, 3])
    # # print(y)
    # print(y.shape,outputs_all.shape)

    # n_classes = y.shape[1]
    # fpr = dict()
    # tpr = dict()
    # roc_auc = dict()
    # for i in range(n_classes):
    #     fpr[i], tpr[i], _ = roc_curve(y[:, i], outputs_all[:, i])
    #     roc_auc[i] = auc(fpr[i], tpr[i])

    # all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    # mean_tpr = np.zeros_like(all_fpr)
    # for i in range(n_classes):
    #     mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    # mean_tpr /= n_classes
    # fpr["macro"] = all_fpr
    # tpr["macro"] = mean_tpr
    # roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
    # lw=2
    # plt.figure()
    # plt.plot(fpr["macro"], tpr["macro"],
    #         label='macro-average ROC curve (area = {0:0.2f})'
    #             ''.format(roc_auc["macro"]),
    #         color='navy', linestyle=':', linewidth=4)

    # colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
    # for i, color in zip(range(n_classes), colors):
    #     plt.plot(fpr[i], tpr[i], color=color, lw=lw,
    #             label='ROC curve of class {0} (area = {1:0.2f})'
    #             ''.format(i, roc_auc[i]))

    # plt.plot([0, 1], [0, 1], 'k--', lw=lw)
    # plt.xlim([0.0, 1.0])
    # plt.ylim([0.0, 1.05])
    # plt.xlabel('False Positive Rate')
    # plt.ylabel('True Positive Rate')
    # plt.title('Some extension of Receiver operating characteristic to multi-class')
    # plt.legend(loc="lower right")
    # plt.show()
    # plt.savefig('/data/qh_20T_share_file/sjl/2.png')

##################################3D



    acc = mts.precision_score(labels, results, average='micro')
    recall = mts.recall_score(labels, results, average='micro')
    f1_score = mts.f1_score(labels, results, average='micro') 
    kappa_score = mts.cohen_kappa_score(labels, results)
    # auc = mts.roc_auc_score(labels, results)
    cmatrix = mts.confusion_matrix(labels, results)
    sensitivity = sensitivityCalc(labels, results, average='micro')
    specificity = specificityCalc(labels, results, average='micro')

    fin_result = dict(
        accuracy = acc, recall = recall, f1_score = f1_score, kappa_score = kappa_score, 
        sensitivity = sensitivity, specificity = specificity,
    )
    print('accuracy: %.3f  recall: %.3f  f1_score: %.3f kappa_score: %.3f sensitivity: %.3f specificity: %.3f' %
              (acc, recall, f1_score, kappa_score, sensitivity, specificity))
    
    save_confusion_matrix(cmatrix, clovar, args.save_folder, args.fold)
    save_result(metrics_list, fin_result, args.save_folder, args.fold)
    

def save_confusion_matrix(confusion_matrix, classes, save_path, fold):
    
    plt.figure()
    plt.imshow(confusion_matrix, cmap=plt.cm.Blues)
    plt.colorbar()
    
    for i in range(len(confusion_matrix)):
        for j in range(len(confusion_matrix)):
            plt.annotate(confusion_matrix[j, i], xy=(i, j), horizontalalignment='center', verticalalignment='center')

    indices = range(len(confusion_matrix))
    plt.xticks(indices, classes)
    plt.yticks(indices, classes)
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.title('confusion matrix')
    
    save_png = os.path.join(save_path, f"confusion_matrix_fold{fold}.png")
    save_npy = os.path.join(save_path, f"confusion_matrix_fold{fold}.csv")
    
    plt.savefig(save_png)
    np.savetxt(save_npy, confusion_matrix)


def save_result(metrics_list, fin_result, save_path, fold):
    
    save_csv = os.path.join(save_path, f"patients_result_fold{fold}.csv")
    f = open(save_csv, mode='a',encoding='utf-8',newline='')

    csv_writer= csv.DictWriter(f,fieldnames=['patient_id','label','predict'])#列名
    csv_writer.writeheader() 

    for item in range(len(metrics_list)):
        csv_writer.writerow(metrics_list[item])

    save_csv = os.path.join(save_path, f"result_fold{fold}.csv")
    f = open(save_csv, mode='a',encoding='utf-8',newline='')

    csv_writer= csv.DictWriter(f,fieldnames=['accuracy','recall','f1_score','kappa_score','sensitivity','specificity'])
    csv_writer.writeheader() 
    csv_writer.writerow(fin_result)


def sensitivityCalc(Labels, Predictions, average='micro'):
    MCM = mts.multilabel_confusion_matrix(Labels, Predictions,
                                      sample_weight=None,
                                      labels=None, samplewise=None)
    # MCM此处是 5 * 2 * 2的混淆矩阵（ndarray格式），5表示的是5分类

    # 切片操作，获取每一个类别各自的 tn, fp, tp, fn
    tn_sum = MCM[:, 0, 0] # True Negative
    fp_sum = MCM[:, 0, 1] # False Positive

    tp_sum = MCM[:, 1, 1] # True Positive
    fn_sum = MCM[:, 1, 0] # False Negative

    # 这里加1e-6，防止 0/0的情况计算得到nan，即tp_sum和fn_sum同时为0的情况
    Condition_negative = tp_sum + fn_sum + 1e-6

    sensitivity = tp_sum / Condition_negative
    macro_sensitivity = np.average(sensitivity, weights=None)

    micro_sensitivity = np.sum(tp_sum) / np.sum(tp_sum+fn_sum)

    if average == 'micro':
        return micro_sensitivity
    else:
        return macro_sensitivity


def specificityCalc(Labels, Predictions, average='micro'):
    MCM = mts.multilabel_confusion_matrix(Labels, Predictions,
                                      sample_weight=None,
                                      labels=None, samplewise=None)
    tn_sum = MCM[:, 0, 0]
    fp_sum = MCM[:, 0, 1]

    tp_sum = MCM[:, 1, 1]
    fn_sum = MCM[:, 1, 0]

    Condition_negative = tn_sum + fp_sum + 1e-6

    Specificity = tn_sum / Condition_negative
    macro_specificity = np.average(Specificity, weights=None)

    micro_specificity = np.sum(tn_sum) / np.sum(tn_sum+fp_sum)

    if average == 'micro':
        return micro_specificity
    else:
        return macro_specificity