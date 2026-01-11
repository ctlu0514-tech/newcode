import os
import argparse

import numpy as np
from sklearn.metrics import roc_curve, auc
import csv
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import scipy.stats as stats


parser = argparse.ArgumentParser()

parser.add_argument('--data_root', type=str, default='/nfs/wzy/CODE/pse/result/good/tongji/result/crop/New Folder', help='path to train dataset')
parser.add_argument('--devices', type=str,default='0', help='Set the CUDA_VISIBLE_DEVICES env var from this string')
# parser.add_argument('--output_path', type=str, default='Set the CUDA_VISIBLE_DEVICES env var from this string')



def main(args, on):
    i = 0
    x, y = [], []
    for folder_name in os.listdir(args.data_root):
        folder_path = os.path.join(args.data_root, folder_name)

        if not os.path.isdir(folder_path):
            continue
        floder_root = os.path.join(args.data_root, folder_name, on + str(i) + '.csv')
        label = []
        output = []
        # predict = []
        i = i + 1
        
        with open(floder_root, encoding="utf8", mode="r") as f:
            csv_reader = csv.DictReader(f)
            for row in csv_reader:
                label.append(float(row['label']))
                output.append(float(row['outputs']))
                # predict.append(float(row['predict']))
        label = np.array(label)

        x.append(output)
        y.append(label)


    ##### ROC曲线 #####
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    n_fold = len(y)
    for i in range(n_fold):
        fpr[i], tpr[i], _ = roc_curve(y[i], x[i])
        roc_auc[i] = auc(fpr[i], tpr[i])


    mean_fpr = np.linspace(0, 1, 100)
    # mean_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_fold)]))
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_fold)]))
    all_tpr = np.zeros_like(mean_fpr)

    for i in range(n_fold):
        all_tpr += np.interp(mean_fpr, fpr[i], tpr[i])
    mean_tpr = all_tpr / n_fold
    mean_tpr[0] = 0.

    fpr["macro"] = mean_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    
    
    std_tpr = np.std(all_fpr)
    tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
    tprs_lower = np.maximum(mean_tpr - std_tpr, 0)

    plt.figure()
    
    for i in range(n_fold):
        plt.plot(fpr[i], tpr[i], lw=1, alpha=0.3,
                label='ROC curve of fold {0} (area = {1:0.3f})'
                ''.format(i, roc_auc[i]))
    
    plt.plot(fpr["macro"], tpr["macro"],
            label='macro-average ROC curve (area = {0:0.3f})'
                ''.format(roc_auc["macro"]),
            color='b', linewidth=2)

    
    plt.fill_between(mean_fpr, tprs_lower, tprs_upper, color='grey', alpha=.2,
                 label=r'$\pm$ 1 std. dev.')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Some extension of Receiver operating characteristic to binary-class')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(args.data_root, f'AUC_{on}.png'))
    
    # average metric
    j=0
    columns_to_average = ['accuracy', 'recall', 'f1_score', 'kappa_score', 'sensitivity', 'specificity', 'PPV_score', 'NPV_score','AUC']
    all_df = pd.DataFrame()
    for folder_name in os.listdir(args.data_root):
        folder_path = os.path.join(args.data_root, folder_name)
        if not os.path.isdir(folder_path):
            continue
        floder_root = os.path.join(args.data_root, folder_name, 'result_fold' + str(j) + '.csv')
        df = pd.read_csv(floder_root)
        print(df)
        all_df = all_df.append(df,ignore_index=True)
        j = j + 1
        
    averages = all_df[columns_to_average].mean()
    all_df.loc['average'] = averages
    output_path = os.path.join(args.data_root, 'average_result.csv')
    all_df.to_csv(output_path, index=columns_to_average)
    ##########


    # 设置bootstrapping参数
    num_samples = 1000
    alpha = 0.05
    confidence_intervals = {}
    for column in columns_to_average:
        data = all_df[column].values
    
    # 通过bootstrapping方法生成重新抽样数据集
        bootstrapped_means = []
        for _ in range(num_samples):
            bootstrap_sample = np.random.choice(data, size=len(data), replace=True)
            bootstrapped_mean = np.mean(bootstrap_sample)
            bootstrapped_means.append(bootstrapped_mean)
    
    # 使用统计函数计算置信区间
        interval = stats.mstats.mquantiles(bootstrapped_means, [alpha/2, 1-alpha/2])
        confidence_intervals[column] = interval

# 将置信区间添加到结果数据框中
    for column, interval in confidence_intervals.items():
        all_df.loc['95% CI', column] = f'{interval[0]:.4f} - {interval[1]:.4f}'

# 输出结果到文件
    output_path = os.path.join(args.data_root, 'average_result_with_ci.csv')
    all_df.to_csv(output_path, index=columns_to_average+['95% CI'])


if __name__ == '__main__':
    arguments = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = arguments.devices
    # main(arguments, 'test')
    main(arguments, 'patients_result_fold')
