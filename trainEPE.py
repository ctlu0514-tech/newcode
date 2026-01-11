# -*- coding: utf-8 -*-
import os
import pathlib
from datetime import datetime
from tqdm import tqdm
from tqdm import trange
import argparse
import numpy as np
import torch
from torch.optim import lr_scheduler
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import csv
import torch.nn as nn
from dataloader_3dEPE import get_dataset, get_ord_balanced_loader
from utilsEPE import save_args, generate_result, loss_curve, save_confusion_matrix, save_result, sensitivityCalc, specificityCalc, writeROC, PR_curve
# from fusion import FeatureFusion, LearnedFeatureFusion, ProbabilityFusion
from models_EPE.get_model import get_arch
from sklearn import metrics as mts

from unbalanced_loss.focal_loss import FocalLoss
from unbalanced_loss.label_smoothing import LSR
from unbalanced_loss.unbalanced_loss import BinaryFocalLoss, GHMC_Loss, WBCEWithLogitLoss

parser = argparse.ArgumentParser()
parser.add_argument('--epoch', type=int, default=300, help='epoch number')
parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
parser.add_argument('--batch_size', type=int, default=16, help='training batch size')
parser.add_argument('--data_root', type=str,
                    default='/nfs/zjq/prostate_ISUP/dataset/data_8', help='path to train dataset')
parser.add_argument('--train_save', type=str, default='TransFuse_S')
parser.add_argument('--devices', default='1', type=str,
                    help='Set the CUDA_VISIBLE_DEVICES env var from this string') # 输入空的GPU的编号0-7 --device 0-7
parser.add_argument('-j', '--workers', default=8, type=int, metavar='N',
                    help='number of data loading workers (default: 2).')
parser.add_argument('--seed', default=42, help="seed for train/val split")
parser.add_argument('--fold', default=0, type=int, help="Split number (0 to 4)")
parser.add_argument('--weights', type=str, default='best_model50.pth',
                        help='initial weights path')

parser.add_argument('--sampling', type=str, default='instance', help='sampling mode (instance, class, sqrt, progmultiprocessing)')
parser.add_argument('--loss', choices=['BinaryFocalLoss', 'GHMC_Loss', 'WBCEWithLogitLoss','CrossEntropyLoss','WCrossEntropyLoss','LabelSmoothing'], default='CrossEntropyLoss')
parser.add_argument('--model', choices=['MobileNet', 'MobileNetV3_Small', 'MobileNetV3_Large', 'ShuffleNet', 'DenseNet', 'resnet10', 'resnet18', 'resnet34','resnet50','resnet101','C3D', 'CNN_3D','Att_CNN_3D','LeNet', 'AlexNet','vit','resnext50','botnet50','Resnext50','cotnet50','resnext101','vgg','SwinTransformer','Densenet36_fgpn','Mynetwork','MyNetworkWithSeparateInputs','MyNetworkWithSeparateInputs2','resnet50_with_5_modals','ResNet50WithCrossTransformer','ResNetWithCrossTransformerAndLoss','rest50','coupleMamba','Mamba','MutiCoupleMamba','net50','seresnet50','resnest50'], default='resnext50')
parser.add_argument('--model_cla', choices=['MobileNet', 'resnet10', 'resnet18', 'resnet34','resnet50','resnet101','C3D', 'CNN_3D','Att_CNN_3D','LeNet', 'AlexNet','vit'], default='vit')
# parser.add_argument('--fusion_type', choices=['FeatureFusion', 'LearnedFeatureFusion', 'ProbabilityFusion', 'resnet_3d'], default='resnet_3d')
parser.add_argument('--attention', choices=['se','cbam', 'nam','AFF','false'], default='false')
parser.add_argument('--input_channels', default=5, type=int, help="input_channels (2,3,5)")

parser.add_argument('--invol', action='store_true')
parser.add_argument('--fusion_meta', action='store_true')
parser.add_argument('--cv_data_source', choices=['fuyi', 'tongji'], default='fuyi')
parser.add_argument('--train_mode', choices=['Cross_Validation', 'tr_val','7_3'], default='Cross_Validation')

def main(args):
    current_experiment_time = datetime.now().strftime('%Y%m%d_%T').replace(":", "")
    args.exp_name = f"{current_experiment_time}" \
                    f"_fold{args.fold if args.train_mode == 'Cross_Validation' else 'tr_fuyi&val_tongji'}" \
                    f"_{args.model}{'&invol' if args.invol else ''}{'&fusion_meta' if args.fusion_meta else ''}" \
                    f"_batch{args.batch_size}" \
                    f"_lr{args.lr}_epochs{args.epoch}"
    
    # args.save_folder = pathlib.Path(f"/nfs/wzy/CODE/pse/result/good/fuyi/8.18/resnet34/{args.exp_name}") # 存结果
    args.save_folder = pathlib.Path(f"/nfs/zjq/prostate_ISUP/new_result/Dataset_crop_gamma/RandAffine_135"
                                    f"/{args.exp_name}")
    args.save_folder.mkdir(parents=True, exist_ok=True)
    save_args(args)
    
    train_dataset, val_dataset = get_dataset(args.data_root, args.cv_data_source, args.train_mode, args.seed, args.fold)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=False, drop_last=False)
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,    batch_size=2, shuffle=True,
        num_workers=args.workers, pin_memory=False,drop_last=True)
    '''
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=1, shuffle=True, num_workers=args.workers, pin_memory=False)
    '''
    batch_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=1, num_workers=args.workers, pin_memory=False)
    
    train_num = len(train_dataset)
    val_num = len(val_dataset)
    
    def ret_class_count(loader):
    #0和1的个数
        class_count = np.unique(loader.dataset.dr, return_counts=True)[1]
        return class_count
    train_class_count = ret_class_count(train_loader)
    #计算每个类别的权重
    train_class_weights = 1. / torch.tensor(train_class_count, dtype=torch.float)
    print("train_class_weights: ", train_class_weights)

    print("using {} images for training, {} images for validation.".format(train_num, val_num))

    # if args.fusion_type == 'FeatureFusion':
    #     model = FeatureFusion(meta_features = 4, model_name = args.model)
    # elif args.fusion_type == 'LearnedFeatureFusion':
    #     model = LearnedFeatureFusion(meta_features = 4, model_name = args.model)
    # elif args.fusion_type == 'ProbabilityFusion':
    #     model = ProbabilityFusion(meta_features = 4, model_name = args.model)
    # elif args.fusion_type == 'resnet_3d':
    
    model = get_arch(model_name=args.model, attention=args.attention, input_channels=args.input_channels)
    model = nn.DataParallel(model)
    model_cla = get_arch(model_name=args.model_cla, attention=args.attention)
    
    #seed=42
    #torch.manual_seed(seed)
    #torch.cuda.manual_seed(seed)
    
    if args.loss == 'BinaryFocalLoss': loss_function = BinaryFocalLoss()
    elif args.loss == 'GHMC_Loss': loss_function = GHMC_Loss(alpha = 0.25, bins = 25)
    elif args.loss == 'WBCEWithLogitLoss': loss_function = WBCEWithLogitLoss() 
    elif args.loss == 'CrossEntropyLoss':loss_function = torch.nn.CrossEntropyLoss()
    elif args.loss == 'WCrossEntropyLoss':
        loss_function = torch.nn.CrossEntropyLoss(weight=train_class_weights.cuda())
    elif args.loss == 'LabelSmoothing':
        loss_function = LSR()
        
    # # load pretrain weights
    # model_weight_path = "/nfs/wzy/CODE/pse/50/pre-training/best_model50.pth"
    # assert os.path.exists(model_weight_path), "file {} does not exist.".format(model_weight_path)
    # pretrained_dict = torch.load(model_weight_path,map_location='cpu')
    # model_dict=model.state_dict()
    # pretrained_dict = {k: v for k, v in pretrained_dict.items() if (k in model_dict and 'fc' not in k)}
    # pretrained_dict = {k: v for k, v in pretrained_dict.items() if (k in model_dict and 'conv1' not in k)}
    # model_dict.update(pretrained_dict)
    # model.load_state_dict(model_dict,strict=False)
    
    model.cuda()
    if args.invol:
        model_cla = model_cla
        model_cla.cuda()
    else:
        model_cla = None
        
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0, eps=1e-4)
    #scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min')
    #scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-8, last_epoch=-1)
    scheduler = None
    if model_cla is not None:
        optimizer_cla = torch.optim.Adam(model_cla.parameters(), lr=args.lr, weight_decay=0.1, eps=1e-4)
        #scheduler_cla = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_cla, 'min')
        scheduler_cla = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-8, last_epoch=-1)
        #scheduler_cla = None
    print(f"000000model_cla is: {model_cla}")
    print(f"000000invol is: {args.invol}")
    print(f"000000fusion_meta is: {args.fusion_meta}")
    best_loss = np.inf
    best_acc_loss = np.inf
    best_acc = 0.0
    best_epoch = 1
    save_path = os.path.join(args.save_folder, 'best_model.pth')
    train_steps = len(train_loader) + 1
    train_loss_curve, val_loss_curve = [], []
    
    ord_balanced_loader = get_ord_balanced_loader(train_loader, base_sampling=args.sampling)
    train_loader = ord_balanced_loader
    
    for epoch in range(args.epoch):
        
        if model_cla is not None:
            model_cla.train()
            _, _, _, _, _  = step(args, train_loader, model_cla, loss_function, optimizer_cla, epoch, args.batch_size,
                                                 train_steps, scheduler_cla, image_type='image', task='invol',
                                                 fusion_meta = False)
            
        model.train()
        train_loss, train_acc, labels_list, results_list, outputs_list  = step(args, train_loader, model, loss_function, optimizer, epoch, args.batch_size, train_steps, 
                                   scheduler, image_type='all', task='label', model_cla=model_cla,
                                  save_folder=args.save_folder, fusion_meta = args.fusion_meta)

        # validate
        val_steps = len(val_loader)
        model.eval()
        val_loss, val_acc, _, _, _ = step(args, val_loader, model, loss_function, optimizer, epoch, 2, val_steps,
                          model_cla=model_cla, fusion_meta = args.fusion_meta)
        
        
        print('[epoch %d] train_loss: %.3f   var_loss: %.3f  train_accuracy: %.3f  val_accuracy: %.3f' % 
              (epoch + 1, train_loss,val_loss, train_acc, val_acc))
        
        with open(f"{args.save_folder}/val.txt", mode="a") as f:
                print(f"[epoch {epoch + 1}] train_loss: {train_loss} val_loss: {val_loss}  train_accuracy: {train_acc} val_accuracy: {val_acc} ",
                    file=f)
              
        if val_acc > best_acc:
            best_acc = val_acc
            best_acc_loss = val_loss
            torch.save(model.state_dict(), save_path)
            best_epoch = epoch + 1
            #print(f'目前最好的epoch是Epoch {best_epoch}')
        elif val_acc == best_acc:
            if val_loss <= best_acc_loss:
                best_acc = val_acc
                best_acc_loss = val_loss
                torch.save(model.state_dict(), save_path)
                best_epoch = epoch + 1
        print(f'目前最好的epoch是Epoch {best_epoch}')
        '''
        if val_loss <= best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), save_path)
        '''
        '''
        # 学习率预热参数
        warmup_epochs = 30
        warmup_factor = 0.1  # 预热期间的学习率倍数
        initial_lr = 0.01
        if epoch < warmup_epochs:
            # 计算预热学习率
            warmup_lr = initial_lr * warmup_factor * (epoch + 1) / warmup_epochs
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr
        else:
            # 使用CosineAnnealingLR调整学习率
            scheduler.step()
        '''
        #scheduler.step(val_loss) # 动态学习率
        #scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch + 1}: 当前学习率 {current_lr}")
        train_loss_curve.append(train_loss)
        val_loss_curve.append(val_loss)
    
    measure(labels_list, results_list, outputs_list, args)
    loss_curve(train_loss_curve, val_loss_curve, args.save_folder, args.epoch)
    print('Finished Training')

    try:
        checkpoint = torch.load(save_path)
        model.load_state_dict(checkpoint)
        global fin_result
        result = generate_result(batch_loader, model, args)
        if arguments.fold == 0:
            fin_result = result
        else:
            for key, value in result.items():
                fin_result[key] += value
            if arguments.fold == 9:
                average_dict = {key: value / 10 for key, value in fin_result.items()}
                save_average_csv = os.path.join(args.save_folder, "average_result.csv")
                f = open(save_average_csv, mode='a', encoding='utf-8', newline='')

                csv_writer = csv.DictWriter(f,
                                            fieldnames=['accuracy', 'recall', 'f1_score', 'kappa_score', 'sensitivity',
                                                        'specificity', 'PPV_score', 'NPV_score', 'auc'])
                csv_writer.writeheader()
                csv_writer.writerow(average_dict)

    except KeyboardInterrupt:
        print("Stopping right now!")


l1_lambda=0.01
def l1_regularization(model, lambda_):
    l1_loss = 0
    for param in model.parameters():
        l1_loss += torch.sum(torch.abs(param))
    return lambda_ * l1_loss


def step(args, data_loader, model, loss_function, optimizer, epoch, batchsize, steps,
         scheduler=None, image_type='all',task="label", model_cla=None, save_folder=None, fusion_meta=False ):
    _loss = 0.0
    _acc = 0.0
    labels_list, outputs_list, results_list = [], [], []
    num_samples_1, num_samples_0 = 0, 0
    
    mode = "train" if model.training else "val"
    with trange(len(data_loader)) as t:
        for i, batch in enumerate(data_loader):
            
            inputs = batch[image_type].cuda()
            
            #inputs1 = batch['ADC'].cuda()
            #inputs2 = batch['DWI'].cuda()
            #inputs3 = batch['T2FS'].cuda()
            #inputs4 = batch['CT'].cuda()
            #inputs5 = batch['PET'].cuda()
            

            labels = batch[task].cuda()
            #age = batch['age'].cuda()
            #height = batch['height'].cuda()
            #weight = batch['weight'].cuda()
            #tpsa1 = batch['tpsa1'].cuda()
            #tpsa2 = batch['tpsa2'].cuda()
            #meta = torch.cat((age.unsqueeze(1), height.unsqueeze(1), weight.unsqueeze(1), tpsa1.unsqueeze(1), tpsa2.unsqueeze(1)), dim=1)
            
            
            #if fusion_meta:
            #    outputs, _ = model(inputs, meta=meta)
            #else:
            #   outputs, _ = model(inputs)
            
            # meta = batch['metadata'].cuda()
            #
            # if model_cla is not None:
            #     if fusion_meta:
            #         _, feature = model_cla(inputs)
            #         outputs, _ = model(inputs, feature=feature, meta=meta)
            #     else:
            #         _, feature = model_cla(inputs)
            #         outputs, _ = model(inputs, feature=feature)
            # else:
            #     if fusion_meta:
            #         outputs, _ = model(inputs, meta=meta)
            #     else:
            #         outputs, _ = model(inputs)

            #outputs, _ = model(inputs)
            outputs= model(inputs)
            #outputs= model(inputs1,inputs2,inputs3,inputs4,inputs5)
            #outputs, loss_constraint = model(inputs1,inputs2,inputs3,inputs4,inputs5)
            predict = torch.max(outputs, dim=1)[1]
            _acc += torch.eq(predict, labels).sum().item()
            loss = loss_function(outputs, labels.long())
            #loss = loss + 0.1 * loss_constraint
            #l1_loss = l1_regularization(model, l1_lambda)
            #loss = loss + l1_loss

            # compute gradient
            if model.training:
                optimizer.zero_grad()
                loss = loss.requires_grad_(True)
                loss.backward()
                optimizer.step()

            if scheduler is not None:
                scheduler.step(loss)
                #scheduler.step()

            _loss += loss.item()
            labels_list.append(labels.cpu().numpy()[0])
            results_list.append(predict.cpu().numpy()[0])
            outputs_list.append(outputs[0][1].item())
            num_samples_1 += torch.sum(labels == 1).item()
            num_samples_0 += torch.sum(labels == 0).item()
            t.update()

        _acc = _acc / (steps * batchsize)
        _loss = _loss / steps
        t.set_postfix(loss=_loss)
        tqdm.write(f"num_samples_1 = {num_samples_1}, num_samples_0 = {num_samples_0}")
        return _loss, _acc, labels_list, results_list, outputs_list


def measure(labels, results, outputs , args):
    train_folder = args.save_folder / "train"
    train_folder.mkdir(parents=True, exist_ok=True)
    cmatrix = mts.confusion_matrix(labels, results)
    FP = cmatrix[0][1]
    FN = cmatrix[1][0]
    TP = cmatrix[1][1]
    TN = cmatrix[0][0]

    acc = mts.accuracy_score(labels, results)
    recall = mts.recall_score(labels, results, average='macro')
    PPV = TP/(TP+FP+1e-6)
    NPV = TN/(TN+FN+1e-6)
    
    f1_score = mts.f1_score(labels, results, average='macro')
    kappa_score = mts.cohen_kappa_score(labels, results)
    
    sensitivity = sensitivityCalc(labels, results)
    specificity = specificityCalc(labels, results)

    fin_result = dict(
        accuracy=acc, recall=recall, f1_score=f1_score, kappa_score=kappa_score,
        sensitivity=sensitivity, specificity=specificity, PPV_score = PPV, NPV_score = NPV
    )
    save_csv = os.path.join(train_folder, f"result_fold{args.fold}.csv")
    f = open(save_csv, mode='a', encoding='utf-8', newline='')

    csv_writer = csv.DictWriter(f, fieldnames=['accuracy', 'recall', 'f1_score', 'kappa_score', 'sensitivity',
                                               'specificity','PPV_score','NPV_score'])
    csv_writer.writeheader()
    csv_writer.writerow(fin_result)
    print('accuracy: %.3f  recall: %.3f  f1_score: %.3f kappa_score: %.3f sensitivity: %.3f specificity: %.3f PPV: %.3f NPV: %.3f' %
          (acc, recall, f1_score, kappa_score, sensitivity, specificity,PPV,NPV))
    
    save_confusion_matrix(cmatrix, ['0 ','1'], f'{train_folder}', args.fold)
    
    #writeROC(outputs, labels, f'{args.save_folder}', args.fold)
    PR_curve(outputs,labels,f'{train_folder}', args.fold)

if __name__ == '__main__':
    arguments = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = arguments.devices
    fin_result = {}
    if arguments.train_mode == 'Cross_Validation':
        for i in range(10):
            arguments.fold = i
            main(arguments)
    else:
        main(arguments)
        
        

