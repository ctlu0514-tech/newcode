# -*- coding: utf-8 -*-
import os
import pathlib
from datetime import datetime
from tqdm import trange
import argparse
import numpy as np
import torch
from torch.optim import lr_scheduler
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn import metrics as mts
import SimpleITK as sitk

from dataloader_3d import get_dataset, get_combo_loader
from utils import save_args, generate_result,loss_curve
from fusion import FeatureFusion, LearnedFeatureFusion, ProbabilityFusion, ShallowFFNN
from models.get_model import get_arch

from augmentations import mixup, cutmix
from unbalanced_loss.focal_loss import FocalLoss
from unbalanced_loss.unbalanced_loss import BinaryFocalLoss, GHMC_Loss, WBCEWithLogitLoss

parser = argparse.ArgumentParser()
parser.add_argument('--epoch', type=int, default=2, help='epoch number')
parser.add_argument('--lr', type=float, default=0.00001, help='learning rate')
parser.add_argument('--batch_size', type=int, default=16, help='training batch size')
parser.add_argument('--data_root', type=str,
                    default='/nfs/qgc/data/PSE/process/', help='path to train dataset')
parser.add_argument('--train_save', type=str, default='TransFuse_S')
parser.add_argument('--devices', default='2', type=str,
                    help='Set the CUDA_VISIBLE_DEVICES env var from this string')#输入空的GPU的编号0-7 --device 0-7
parser.add_argument('-j', '--workers', default=2, type=int, metavar='N',
                    help='number of data loading workers (default: 2).')
parser.add_argument('--seed', default=42, help="seed for train/val split")
parser.add_argument('--fold', default=0, type=int, help="Split number (0 to 4)")
parser.add_argument('--weights', type=str, default='r3d18_K_200ep.pth',
                        help='initial weights path')

parser.add_argument('--sampling', type=str, default='instance', help='sampling mode (instance, class, sqrt, progmultiprocessing)')
parser.add_argument('--alpha', type=float, default=0.2)
parser.add_argument('--n_classes', type=int, default=2, help='binary disease detection (1) or multi-class (5)')

parser.add_argument('--loss', choices=['BinaryFocalLoss', 'GHMC_Loss', 'WBCEWithLogitLoss','CrossEntropyLoss'], default='CrossEntropyLoss')
parser.add_argument('--model', choices=['MobileNet', 'resnet10', 'resnet18', 'resnet34','C3D', 'CNN_3D','Att_CNN_3D','LeNet', 'AlexNet'], default='resnet34')
parser.add_argument('--fusion', choices=['image-only', 'non-image-only', 'FeatureFusion', 'LearnedFeatureFusion', 'ProbabilityFusion'], default='image-only')

parser.add_argument('--attention', choices=['cbam', 'nam','MAC','false'], default='false')

def cross_entropy_loss(input: torch.Tensor,
                             target: torch.Tensor
                             ) -> torch.Tensor:
    return -(input.log_softmax(dim=-1) * target).sum(dim=-1).mean()

def main(args):
    
    current_experiment_time = datetime.now().strftime('%Y%m%d_%T').replace(":", "")
    args.exp_name = f"{current_experiment_time}" \
                    f"_fold{args.fold }" \
                    f"_batch{args.batch_size}" \
                    f"_lr{args.lr}_epochs{args.epoch}" 
                    
    args.save_folder = pathlib.Path(f"/nfs/wzy/CODE/pse/result/50/mixup+ce/resnet34/{args.exp_name}")#存结果
    args.save_folder.mkdir(parents=True, exist_ok=True)
    save_args(args)
    
    train_dataset,val_dataset = get_dataset(args.data_root,args.seed,args.fold)#读数据，得到训练和验证集
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=False, drop_last=True)
        
    val_loader = torch.utils.data.DataLoader(
        val_dataset,    batch_size=1, shuffle=True,
        num_workers=args.workers, pin_memory=False,drop_last=True)
    
    batch_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=1, num_workers=args.workers, pin_memory=False)
    
    train_num = len(train_dataset)
    val_num = len(val_dataset)
    # print(val_num)
    
    print("using {} images for training, {} images for validation.".format(train_num, val_num))
    
    if args.fusion == 'image-only':
        model = get_arch(args.model)
        fusion, meta_only = False, False
        
    elif args.fusion == 'non-image-only':
        model = ShallowFFNN(4)
        fusion, meta_only = False, True
    
    elif args.fusion == 'FeatureFusion':
        model = FeatureFusion(4, model_name = args.model)
        fusion, meta_only = True, False
        
    elif args.fusion == 'LearnedFeatureFusion':
        model = LearnedFeatureFusion(5, model_name = args.model)
        fusion, meta_only = True, False
        
    elif args.fusion == 'ProbabilityFusion':
        model = ProbabilityFusion(4, model_name = args.model)    
        fusion, meta_only = True, False
    
    # load pretrain weights
    #  download url: https://download.pytorch.org/models/r2p1d34_K_200ep.pth
    # model_weight_path = "/nfs/wzy/CODE/pse/50/r3d18_K_200ep.pth"
    # assert os.path.exists(model_weight_path), "file {} does not exist.".format(model_weight_path)
    # pretrained_dict = torch.load(model_weight_path,map_location='cpu')
    # model_dict=model.state_dict()
    # pretrained_dict = {k: v for k, v in pretrained_dict.items() if (k in model_dict and 'fc' not in k)}
    # pretrained_dict = {k: v for k, v in pretrained_dict.items() if (k in model_dict and 'conv1' not in k)}
    # model_dict.update(pretrained_dict)
    # model.load_state_dict(model_dict,strict=False)
    model.cuda()
    if args.loss == 'BinaryFocalLoss': loss_function = BinaryFocalLoss()
    elif args.loss == 'GHMC_Loss': loss_function = GHMC_Loss(alpha = 0.25, bins = 25)
    elif args.loss == 'WBCEWithLogitLoss': loss_function = WBCEWithLogitLoss() 
    elif args.loss == 'CrossEntropyLoss':loss_function = cross_entropy_loss
    # loss_function = torch.nn.BCELoss(weight=None, size_average=None, reduce=None, reduction='mean') 
    # loss_function = nn.CrossEntropyLoss().cuda()
    # loss_function=torch.nn.BCEWithLogitsLoss()
    # loss_function = pytorch_toolbelt.losses.FocalLoss()
    # loss_of_mse=torch.nn.L1Loss()
    # loss_function2=nn.MSELoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0, eps=1e-4)
    # optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=0.01, momentum=0.9, nesterov=True)#no
    # optimizer = torch.optim.Adagrad(model.parameters(), lr=args.lr)#no
    # optimizer = torch.optim.Adadelta(model.parameters(), lr=args.lr)
    # optimizer = torch.optim.RMSprop(model.parameters(), lr=args.lr, alpha=0.9)
    # optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    # optimizer = torch.optim.Adamax(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    # optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    # optimizer = torch.optim.LBFGS(model.parameters(), lr=args.lr, max_iter=10, max_eval=10)


    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min') # 动态学习率
    # loss_function = nn.MSELoss( reduction= 'mean').cuda()
    # params = [p for p in model.parameters() if p.requires_grad]
    # optimizer = torch.optim.Adam(params, lr=0.0001)
    best_loss = np.inf
    best_acc = 0.0
    save_path = os.path.join(args.save_folder, 'best_model.pth')
    train_steps = len(train_loader)
    train_loss_curve, val_loss_curve = [], []

    for epoch in range(args.epoch):
        combo_loader = get_combo_loader(train_loader, base_sampling=args.sampling)
        
        model.train()
        train_loss = 0.0
        train_acc = 0.0  # accumulate accurate number / epoch
        labels = ([])
        results = ([])
        device='cuda' if next(model.parameters()).is_cuda else 'cpu'
        num_0, num_1 = 0, 0
        
        with trange(len(combo_loader)) as t:
            for i, batch in enumerate(combo_loader):
                inputs, mixed_labels, labels, meta = mixup(batch, args.alpha, args.n_classes, device)
                # for i in range(args.batch_size):
                #         img = sitk.GetImageFromArray(inputs[i][0].cpu().numpy())
                #         sitk.WriteImage(img,'/nfs/wzy/CODE/classification/all/code/test{}.nii'.format(i))
                if fusion:
                    outputs = model(inputs, meta)  
                elif meta_only:
                    outputs = model(meta)
                else:
                    outputs, _ = model(inputs)

                predict = torch.max(outputs, dim=1)[1]
                labels = torch.max(mixed_labels, dim=1)[1]
                
                for i in range(args.batch_size):# 正负样本比例
                    if labels[i] == 1:
                        num_1 = num_1 + 1
                    else:
                        num_0 = num_0 + 1

                train_acc += torch.eq(predict, labels).sum().item()
                loss = loss_function(outputs, mixed_labels.long())
                # loss=weighted_focal_l1_loss(predict,label)
                # loss = torch.zeros(1, requires_grad=True)
                # loss=weighted_mse_loss(predict,label)
                # loss=bmc_loss(predict,label)
                # loss=loss_of_mse(predict,label)
                # loss=CELoss(outputs,label)
                optimizer.zero_grad()
                loss = loss.requires_grad_(True)
                loss.backward()
                optimizer.step()
                # print statistics
                train_loss += loss.item()
                t.update()
            print(num_0)
            print(num_1)
            train_acc = train_acc / (train_steps * args.batch_size)
            train_loss = train_loss / train_steps
            # train_acc = mts.precision_score(labels, results, average='macro')

        # validate
        val_steps = len(val_loader)
        # print(val_steps)
        val_loss=0.0
        
        model.eval()
        val_acc = 0.0  # accumulate accurate number / epoch
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                images = batch['image'].cuda()
                label = batch["label"].cuda(non_blocking=True) 
                meta = batch['metadata'].cuda()
                
                optimizer.zero_grad()
                if fusion:
                    outputs = model(images, meta)  # feed forward
                elif meta_only:
                    outputs = model(meta)
                else:
                    outputs, _ = model(images)
                
                predict = torch.max(outputs, dim=1)[1]
                loss1 = loss_function(outputs, label.long())
                # loss_fuction_val = FocalLoss()
                # loss1 = loss_fuction_val(outputs, label.long())


                val_loss += loss1.item()
                val_acc += torch.eq(predict, label).sum().item()
                
        val_loss = val_loss / val_steps
        val_acc = val_acc / val_num
        
        print('[epoch %d] train_loss: %.3f   var_loss: %.3f  train_accuracy: %.3f  val_accuracy: %.3f' % 
              (epoch + 1, train_loss,val_loss, train_acc, val_acc))
        with open(f"{args.save_folder}/val.txt", mode="a") as f:
                print(f"[epoch {epoch + 1}] train_loss: {train_loss} var_loss: {val_loss}  train_accuracy: {train_acc} val_accuracy: {val_acc} ",
                    file=f)
                
        if val_acc > best_acc:
            best_acc = val_acc
            
            torch.save(model.state_dict(), save_path)
        
        # scheduler.step(val_loss) # 动态学习率
        train_loss_curve.append(train_loss)
        val_loss_curve.append(val_loss)
    loss_curve(train_loss_curve, val_loss_curve, args.save_folder, args.epoch)
    print('Finished Training')

    try:
        checkpoint = torch.load(save_path)
        model.load_state_dict(checkpoint)
        generate_result(batch_loader, model, args, fusion=fusion, meta_only=meta_only )

    
    except KeyboardInterrupt:
        print("Stopping right now!")


if __name__ == '__main__':
    arguments = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = arguments.devices
    for i in range (5):
        arguments.fold = i
        main(arguments)
