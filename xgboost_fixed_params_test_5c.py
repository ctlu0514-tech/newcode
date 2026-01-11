# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import csv
import argparse
import xgboost as xgb
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, f1_score, cohen_kappa_score, roc_auc_score

def calculate_metrics(labels, preds, outputs, save_folder):
    """与之前保持一致的指标计算函数"""
    # 混淆矩阵
    cmatrix = confusion_matrix(labels, preds)
    if cmatrix.shape[0] == 1:
        if np.sum(labels) == 0:
            TP, TN, FP, FN = 0, cmatrix[0][0], 0, 0
        else:
            TP, TN, FP, FN = cmatrix[0][0], 0, 0, 0
    else:
        TP = cmatrix[1][1]
        TN = cmatrix[0][0]
        FP = cmatrix[0][1]
        FN = cmatrix[1][0]

    # 计算指标
    metrics_dict = {
        'accuracy': round(accuracy_score(labels, preds), 4),
        'recall': round(recall_score(labels, preds, average='macro'), 4),
        'f1_score': round(f1_score(labels, preds, average='macro'), 4),
        'kappa_score': round(cohen_kappa_score(labels, preds), 4),
        'sensitivity': round(TP / (TP + FN + 1e-6), 4),
        'specificity': round(TN / (TN + FP + 1e-6), 4),
        'PPV_score': round(TP / (TP + FP + 1e-6), 4),
        'NPV_score': round(TN / (TN + FN + 1e-6), 4),
        'auc': round(roc_auc_score(labels, outputs) if len(set(labels)) > 1 else 0.0, 4)
    }

    # 打印指标
    print("\n" + "="*50)
    print("XGBoost测试评估指标：")
    for key, val in metrics_dict.items():
        print(f"{key}: {val}")
    print("="*50 + "\n")

    # 保存指标
    metrics_csv = os.path.join(save_folder, "xgboost_test_metrics.csv")
    with open(metrics_csv, mode='w', encoding='utf-8', newline='') as f:
        csv_writer = csv.DictWriter(f, fieldnames=metrics_dict.keys())
        csv_writer.writeheader()
        csv_writer.writerow(metrics_dict)

    # 保存混淆矩阵
    confusion_csv = os.path.join(save_folder, "xgboost_test_confusion_matrix.csv")
    with open(confusion_csv, mode='w', encoding='utf-8', newline='') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(['', '预测0', '预测1'])
        csv_writer.writerow(['真实0', TN, FP])
        csv_writer.writerow(['真实1', FN, TP])

    return metrics_dict

def load_test_data(file_path):
    """加载测试数据（包含4个网络的输出概率）"""
    df = pd.read_excel(file_path)
    required_cols = ['id', 'Label_2', 
                    'resnet50', 'botnet50', 'resnext50', 'resnest50']
    if not set(required_cols).issubset(df.columns):
        raise ValueError(f"测试数据必须包含列：{required_cols}")
    return df

def main():
    parser = argparse.ArgumentParser(description="使用固定参数的XGBoost直接测试")
    parser.add_argument('--test_data_path', type=str, default='/nfs/zjq/prostate_ISUP/finetune_results/finetune_output_5c.xlsx',
                        help='测试数据CSV路径，需包含4个网络的概率')
    parser.add_argument('--save_folder', type=str, default='/nfs/zjq/prostate_ISUP/xgboost_test_results/5c/1',
                        help='测试结果保存目录')
    args = parser.parse_args()

    # 创建保存目录
    os.makedirs(args.save_folder, exist_ok=True)
    print(f"测试结果将保存到：{args.save_folder}")

    # 步骤1：加载测试数据
    print("加载测试数据...")
    test_df = load_test_data(args.test_data_path)
    
    # 准备输入特征和标签
    X_test = test_df[['resnet50', 'botnet50', 'resnext50', 'resnest50','age','tPSA','f/tPSA','PIRADS']].values
    y_test = test_df['Label_2'].values
    patient_ids = test_df['id'].values

    # 步骤2：使用固定参数构建XGBoost模型
    print("使用固定参数构建XGBoost模型...")
    fixed_params = {
        'colsample_bytree': 0.6,
        'gamma': 0.3,
        'learning_rate': 0.2,
        'max_depth': 12,
        'min_child_weight': 1,
        'n_estimators': 627,
        'random_state': 42,
        'reg_alpha': 0,
        'reg_lambda': 0.5,
        'subsample': 1.0,
        'objective': 'binary:logistic',  # 二分类问题
        'eval_metric': 'logloss'
    }
    
    # 初始化模型（无需训练，直接使用结构进行预测）
    model = xgb.XGBClassifier(**fixed_params)

    # 关键：训练模型（使用当前数据作为训练集）
    df_5c=pd.read_excel('/nfs/zjq/prostate_ISUP/external_result/outputs_5c.xlsx')
    X_col=['resnet50','botnet50','resnext50','resnest50','age','tPSA','f/tPSA','PIRADS']
    X_5c=df_5c[X_col]
    y_5c=df_5c['Label']
    model.fit(X_5c, y_5c)

    # 步骤3：执行预测
    print("执行预测...")
    y_pred_proba = model.predict_proba(X_test)[:, 1]  # 正类概率
    y_pred = model.predict(X_test)  # 预测类别

    # 步骤4：计算并保存指标
    calculate_metrics(y_test, y_pred, y_pred_proba, args.save_folder)

    # 保存详细预测结果
    results_df = pd.DataFrame({
        'patient_id': patient_ids,
        'true_label': y_test,
        'pred_label': y_pred,
        'positive_prob': y_pred_proba,
        'net1_prob': X_test[:, 0],
        'net2_prob': X_test[:, 1],
        'net3_prob': X_test[:, 2],
        'net4_prob': X_test[:, 3]
    })
    results_df.to_csv(os.path.join(args.save_folder, "xgboost_test_details.csv"),
                     index=False, encoding='utf-8-sig')
    print(f"详细预测结果已保存：{os.path.join(args.save_folder, 'xgboost_test_details.csv')}")

if __name__ == '__main__':
    main()
