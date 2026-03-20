import torch
import torchvision
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms, utils
import torch.optim as optim
import torchvision.transforms as standard_transforms

import numpy as np
import glob


from data_loader import RescaleT
from data_loader import RandomCrop
from data_loader import ToTensorLab

from data_loader import SalObjDataset


from model import U2NET
from model import U2NETP
from model import NestedUNet,Unet
from model import resnet34_unet as ResUnet


from model import SegNet
from model import CE_Net_ as cenet
from model import R2U_Net as r2unet
from model import UNetpp_res as unetpp_res
from model import Unet_res as unet_res
from model import FAZ_Unet
from model import S_Unet
from datetime import datetime



import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'         # "OMP: Error #15: Initializing libiomp5md.dll"
os.environ['CUDNN_BENCHMARK'] = '1'
os.environ['CUDNN_FASTEST_MATH'] = '1'
# torch.backends.cudnn.enabled = False
########################################################################################################
import time

#计算准确度和精确度
def Metrics_for_any(pred_batch,label_batch,batch_size):

    total_accuracy = 0
    total_precision = 0
    total_recall = 0
    total_iou = 0
    total_f1score = 0
    for pred,label in zip(pred_batch,label_batch):

        pred = pred.cpu().data.numpy().squeeze()
        label = label.cpu().data.numpy().squeeze()

        Judge_matrix = np.zeros_like(label)

        if np.array_equal(Judge_matrix,label) or np.array_equal(Judge_matrix,pred):
            continue

        pred[pred>=0.03]=1
        pred[pred!=1]=0

        TP = np.sum(np.logical_and(pred == 1, label == 1))
        TN = np.sum(np.logical_and(pred == 0, label == 0))
        FP = np.sum(np.logical_and(pred == 1, label == 0))
        FN = np.sum(np.logical_and(pred == 0, label == 1))

        accuracy = (TP + TN) / (TP + TN + FP + FN)

        if TP + FP != 0:
            precision=TP / (TP + FP)
        else:
            continue

        recall = TP / (TP + FN)
        iou = TP / (TP + FN + FP)
        f1_score = 2 * (precision * recall) / (precision + recall)

        total_accuracy += accuracy
        total_precision += precision
        total_recall +=recall
        total_f1score +=f1_score
        total_iou +=iou

    return total_precision/batch_size, total_accuracy/batch_size, total_recall/batch_size, total_iou/batch_size, total_f1score/batch_size


def muti_bce_loss_fusion(d0, d1, d2, d3, d4, d5, d6, labels_v):
    """损失函数,选择模型不同时，需要设置不同数量的参数"""
    #u2net有七个输出
    #unet++有四个输出
    #unet有一个输出

    bce_loss = nn.BCELoss(size_average=True)
    loss0 = bce_loss(d0, labels_v)
    loss1 = bce_loss(d1, labels_v)
    loss2 = bce_loss(d2, labels_v)
    loss3 = bce_loss(d3, labels_v)
    loss4 = bce_loss(d4, labels_v)
    loss5 = bce_loss(d5, labels_v)
    loss6 = bce_loss(d6, labels_v)


    loss = (loss0 + loss1 + loss2 + loss3+ loss4 + loss5 + loss6)/7
    print("l0: %3f, l1: %3f, l2: %3f, l3: %3f,l4: %3f, l5: %3f, l6: %3f\n"
          %(loss0.data.item(), loss1.data.item(), loss2.data.item(), loss3.data.item(),
            loss4.data.item(), loss5.data.item(), loss6.data.item()
            ))
    return  loss

def fuseLoss(preds, predsEdge, labels, labelsEdge, beta):
    bceLoss = nn.BCELoss()
    lossPred = bceLoss(preds, labels)
    lossEdge = bceLoss(predsEdge, labelsEdge)

    return (1 - beta) * lossPred + beta * lossEdge

Bce_loss = nn.BCELoss(reduction ='mean')
CE_loss = nn.CrossEntropyLoss(reduction = 'mean')


#########################################################################################################################
#  (0)前期准备，选择模型，选择epoch和batch，选择当前的试验方案
model_name = 'S_unet'
method = 'None'#选择实验方案
choice = 'deep'#选择是训练深层图像还是浅层图像
remark = 'no_CBAM'
creat_logs = False
save_model = False
epoch_num = 150
batch_size = 4

if __name__ == '__main__':


    # 获取当前时间，将log文件以日期命名
    if creat_logs is True:
        current_time = datetime.now()
        formatted_datetime = current_time.strftime("%Y-%m-%d_%H-%M-%S_{}".format(method))
    ########################################################################################################
    # （1）导入训练集
    data_dir = os.path.join(os.getcwd(), "data" + os.sep)  # 数据路径（train_data：存放图像+标签的文件夹）
    tra_image_dir = os.path.join("train/train_data_{}".format(choice) + os.sep)  # 训练图像（train_img：存放图像的文件夹）
    tra_label_dir = os.path.join("train/train_labels_{}".format(choice) + os.sep)  # 训练标签（train_label：存放标签的文件夹）
    tra_boundary_dir = os.path.join("train/train_boundary_{}".format(choice) + os.sep)
    eval_image_dir = os.path.join("eval/eval_data_{}".format(choice) + os.sep)  # 验证图像
    eval_label_dir = os.path.join("eval/eval_labels_{}".format(choice) + os.sep)  # 验证标签
    eval_boundary_dir = os.path.join("eval/eval_boundary_{}".format(choice) + os.sep)
    model_dir = os.path.join(os.getcwd(), "saved_models" + os.sep)  # 预训练模型（saved_models：存放预训练模型的文件夹）。os.sep不可删除

    if creat_logs == True:
        writer = SummaryWriter(
            "logs/{}/{}/method_{}/{}/'{}'".format(model_name, choice, method, remark, formatted_datetime))
    image_ext = '.tif'
    label_ext = '.png'

    # 获取训练数据和训练标签的文件列表
    tra_img_name_list = glob.glob(data_dir + tra_image_dir + '*' + image_ext)
    tra_lbl_name_list = []
    tra_bdr_name_list = []
    for img_path in tra_img_name_list:
        img_name = img_path.split(os.sep)[-1]
        aaa = img_name.split(".")
        bbb = aaa[0:-1]
        img_idx = bbb[0]
        for i in range(1, len(bbb)):
            img_idx = img_idx + "." + bbb[i]
        tra_lbl_name_list.append(data_dir + tra_label_dir + img_idx + label_ext)  # 获取图像对应的标签
        tra_bdr_name_list.append(data_dir + tra_boundary_dir + img_idx + label_ext)
    print("train images: ", len(tra_img_name_list))
    print("train labels: ", len(tra_lbl_name_list))
    print("train boundary: ", len(tra_bdr_name_list))

    # 获取测试数据和测试标签的文件列表
    eval_img_name_list = glob.glob(data_dir + eval_image_dir + '*' + image_ext)
    eval_lbl_name_list = []
    eval_bdr_name_list = []
    for img_path in eval_img_name_list:
        img_name = img_path.split(os.sep)[-1]
        aaa = img_name.split(".")
        bbb = aaa[0:-1]
        img_idx = bbb[0]
        for i in range(1, len(bbb)):
            img_idx = img_idx + "." + bbb[i]
        eval_lbl_name_list.append(data_dir + eval_label_dir + img_idx + label_ext)  # 获取图像对应的标签
        eval_bdr_name_list.append(data_dir + eval_boundary_dir + img_idx + label_ext)
    print("eval images: ", len(eval_img_name_list))
    print("eval labels: ", len(eval_lbl_name_list))
    print("eval boundary: ", len(eval_bdr_name_list))




    ########################################################################################################
    # （2）超参数设置 ———— 图像增强 + 数据分配器
    salobj_dataset = SalObjDataset(img_name_list=tra_img_name_list, lbl_name_list=tra_lbl_name_list,bdr_name_list=tra_bdr_name_list,
                                   transform=transforms.Compose([RescaleT(320), RandomCrop(288),ToTensorLab(flag=0)]))
    salobj_dataloader = DataLoader(salobj_dataset, batch_size=batch_size, shuffle=True, num_workers=1,drop_last=True)

    eval_dataset = SalObjDataset(img_name_list=eval_img_name_list, lbl_name_list=eval_lbl_name_list,bdr_name_list=eval_bdr_name_list,
                                  transform=transforms.Compose([RescaleT(320), RandomCrop(288), ToTensorLab(flag=0)]))
    eval_dataloader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=True, num_workers=1, drop_last=True)

    ########################################################################################################
    # （3）模型选择
    if model_name == 'u2net':
        net = U2NET(3, 1)
    elif model_name == 'u2netp':
        net = U2NETP(3, 1)
    elif model_name == 'unetpp':
        net = NestedUNet(True,3,1)
    elif model_name =='unet':
        net = Unet(3,1)
    elif model_name == 'resunet':
        net = ResUnet(1,pretrained=False)
    elif model_name == 'segnet':
        net = SegNet(3,1)
    elif model_name == 'cenet':
        net = cenet(1,3)
    elif model_name == 'r2unet':
        net = r2unet(3,1)
    elif model_name == 'unetpp_res':
        net = unetpp_res(True,3,1)
    elif model_name == 'unet_res':
        net = unet_res(3,1)
    elif model_name == 'FAZ_unet':
        net = FAZ_Unet(3,1)
    elif model_name == 'S_unet':
        net = S_Unet(3,1)

    print("loading {}".format(model_name))

    if torch.cuda.is_available():
        net.cuda()

    optimizer1 = optim.AdamW(net.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0)
    optimizer2 = optim.RMSprop(net.parameters(),lr=0.001, eps=1e-08, weight_decay=0,momentum=0.9)
    Multi_StepLR = torch.optim.lr_scheduler.MultiStepLR(optimizer1,milestones=[10,60,120],gamma=0.1)

    loss_sum=[]
    ########################################################################################################
    # （4）开始训练
    print("start training", "..." * 25)
    train_num = len(tra_img_name_list)  # 训练图像的总数



    time_start = time.time()

    for epoch in range(0, epoch_num):

        net.train()  # 模型训练
        ite_num4val = 0
        running_loss = 0.0  # 训练损失（总）
        Accuracy_train = 0.0
        Precision_train = 0.0
        Recall_train = 0.0
        Iou_train = 0.0
        F1_train = 0.0

        for i, data in enumerate(salobj_dataloader):

            ite_num4val = ite_num4val + 1
            inputs, labels, labels_Edge = data['image'], data['label'], data['boundary']
            inputs = inputs.type(torch.FloatTensor)
            labels = labels.type(torch.FloatTensor)
            labels_Edge = labels_Edge.type(torch.FloatTensor)


            beta = labels_Edge.sum() / labels.sum()  # loss分配权重
            if torch.cuda.is_available():
                inputs_v, labels_v, labels_Edge_v = Variable(inputs.cuda(), requires_grad=False), Variable(labels.cuda(),
                                                    requires_grad=False),Variable(labels_Edge.cuda(),requires_grad=False)
            else:
                inputs_v, labels_v, labels_Edge_v = Variable(inputs, requires_grad=False), Variable(labels, requires_grad=False), Variable(labels_Edge, requires_grad=False)


            optimizer1.zero_grad()  # 梯度清零

            if model_name == 'u2net':
                d0, d1, d2, d3, d4, d5, d6 = net(inputs_v)  # 前向传播
                loss = muti_bce_loss_fusion(d0, d1, d2, d3, d4, d5, d6, labels_v)  # 损失函数
            elif model_name =='unetpp':
                outs = net(inputs_v)
                loss = Bce_loss(outs[3],labels_v)
            elif model_name =='FAZ_unet' or model_name == 'unet':
                d0= net(inputs_v)
                loss = Bce_loss(d0,labels_v)
            elif model_name == 'S_unet':
                d1,d0 = net(inputs_v)#d1是mask,d0是edge
                loss = fuseLoss(preds=d1, predsEdge=d0, labels=labels_v, labelsEdge=labels_Edge_v, beta=beta)

            loss.backward()  # 反向传播
            optimizer1.step()  # 梯度更新
            running_loss = running_loss+ loss.data.item()  # 累加损失值（总）

            # 计算模型准确度和精确度,由于是在320*320尺度下计算，故精确度和准确度都会偏大很多很多！！！
            Precision, Accuracy, Recall, Iou, F1 = Metrics_for_any(d0, labels_v, batch_size)
            Precision_train += Precision
            Accuracy_train += Accuracy
            Recall_train += Recall
            Iou_train += Iou
            F1_train += F1


            if model_name =='u2net':
                del d0, d1, d2, d3, d4, d5, d6, loss  # 删除临时变量
            elif model_name =='unetpp':
                del outs,loss
            elif model_name =='unet' or model_name == 'FAZ_unet' :
                del d0,loss
            elif model_name =='S_unet':
                del d1,d0,loss



            print("[epoch: %3d/%3d, batch: %5d/%5d, ite: %d] train loss: %3f  accuracy :%3f precision:%3f]"
                  % (epoch + 1, epoch_num, (i + 1) * batch_size, train_num, ite_num4val,
                     running_loss / ite_num4val, Accuracy_train / ite_num4val, Precision_train / ite_num4val))


            # 每十轮保存模型
        if save_model == True:
            if (epoch + 1) % 10 == 0:
                # 模型保存路径
                save_path = os.path.join(
                    model_dir + os.sep + model_name + os.sep + choice + os.sep + method + os.sep + remark + os.sep)

                if not os.path.exists(save_path):
                    os.makedirs(save_path, exist_ok=True)

                torch.save(net.state_dict(), save_path + "_epoch_%d_loss_%3f_.pth"
                           % (epoch + 1, running_loss / ite_num4val))
        if creat_logs == True:
        # 添加训练过程中的损失、准确度、精确度
            writer.add_scalar(tag='train_loss', scalar_value=running_loss / ite_num4val,
                              global_step=epoch + 1)
            writer.add_scalar(tag='train_accuracy', scalar_value=Accuracy_train / ite_num4val,
                              global_step=epoch + 1)
            writer.add_scalar(tag='train_precision', scalar_value=Precision_train / ite_num4val,
                              global_step=epoch + 1)
            writer.add_scalar(tag='train_recall', scalar_value=Recall_train / ite_num4val,
                              global_step=epoch + 1)
            writer.add_scalar(tag='train_Iou', scalar_value=Iou_train / ite_num4val,
                              global_step=epoch + 1)
            writer.add_scalar(tag='train_F1', scalar_value=F1_train / ite_num4val,
                              global_step=epoch + 1)

        net.eval()  # 调整为测试模式
        eval_loss = 0
        ite_val = 0
        Accuracy_eval = 0
        Precision_eval = 0
        Recall_eval = 0
        Iou_eval = 0
        F1_eval = 0
        with torch.no_grad():
            for i, data in enumerate(eval_dataloader):
                ite_val = ite_val + 1
                inputs, labels, labels_Edge = data['image'], data['label'], data['boundary']
                inputs = inputs.type(torch.FloatTensor)
                labels = labels.type(torch.FloatTensor)
                labels_Edge = labels_Edge.type(torch.FloatTensor)

                beta = labels_Edge.sum() / labels.sum()  # loss分配权重
                if torch.cuda.is_available():
                    inputs_v, labels_v, labels_Edge_v = Variable(inputs.cuda(), requires_grad=False), Variable(
                        labels.cuda(),requires_grad=False), Variable(labels_Edge.cuda(), requires_grad=False)
                else:
                    inputs_v, labels_v, labels_Edge_v = Variable(inputs, requires_grad=False), Variable(labels,
                        requires_grad=False), Variable(labels_Edge, requires_grad=False)

                if model_name == 'u2net':
                    d0, d1, d2, d3, d4, d5, d6 = net(inputs_v)  # 前向传播
                    loss = muti_bce_loss_fusion(d0, d1, d2, d3, d4, d5, d6, labels_v)  # 损失函数
                elif model_name == 'unetpp':
                    outs = net(inputs_v)
                    loss = Bce_loss(outs[3], labels_v)
                elif model_name == 'FAZ_unet' or model_name == 'unet':
                    d0 = net(inputs_v)
                    loss = Bce_loss(d0, labels_v)
                elif model_name == 'S_unet':
                    d1,d0 = net(inputs_v)
                    loss = fuseLoss(preds=d1, predsEdge=d0, labels=labels_v, labelsEdge=labels_Edge_v, beta=beta)


                eval_loss += loss.data.item()

                #计算模型在测试集上的准确度和精确度
                Precision, Accuracy, Recall, Iou, F1 = Metrics_for_any(d0, labels_v, batch_size)
                Accuracy_eval += Accuracy
                Precision_eval += Precision
                Recall_eval += Recall
                Iou_eval += Iou
                F1_eval += F1

                print("[eval_loss:%3f  accuracy:%3f  precision:%3f]"
                      % (eval_loss / ite_val, Accuracy_eval / ite_val, Precision_eval / ite_val))

                if model_name == 'u2net':
                    del d0, d1, d2, d3, d4, d5, d6, loss  # 删除临时变量
                elif model_name == 'unetpp':
                    del outs, loss
                elif model_name == 'unet' or model_name == 'FAZ_unet':
                    del d0, loss
                elif model_name == 'S_unet':
                    del d1,d0,loss

            if creat_logs == True:
                writer.add_scalar(tag='eval_loss', global_step=epoch + 1, scalar_value=eval_loss / ite_val)
                writer.add_scalar(tag='eval_accuracy', global_step=epoch + 1, scalar_value=Accuracy_eval / ite_val)
                writer.add_scalar(tag='eval_precision',global_step=epoch+1,scalar_value=Precision_eval/ite_val)
                writer.add_scalar(tag='eval_recall', global_step=epoch + 1, scalar_value=Recall_eval / ite_val)
                writer.add_scalar(tag='eval_iou', global_step=epoch + 1, scalar_value=Iou_eval / ite_val)
                writer.add_scalar(tag='eval_F1', global_step=epoch + 1, scalar_value=F1_eval / ite_val)

        # Multi_StepLR.step()#调整学习率
    print(25*'*'+"Train Finish!"+25*'*')
    writer.close()