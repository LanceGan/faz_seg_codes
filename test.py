import os
from skimage import io, transform
import torch
import torchvision
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
# import torch.optim as optim

import numpy as np
from PIL import Image
import glob

from data_loader import RescaleT
from data_loader import ToTensor
from data_loader import ToTensorLab
from data_loader import SalObjDataset

from model import U2NET         # full size version 173.6 MB
from model import U2NETP        # small version u2net 4.7 MB
from model import NestedUNet
from model import Unet
from model import resnet34_unet as ResUnet
from model import CE_Net_ as ceunet
from model import R2U_Net as r2unet
from model import UNetpp_res as unetpp_res
from model import FAZ_Unet
from model import S_Unet


os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"
os.environ['CUDA_VISIBLE_DEVICE']='2,3'

def normPRED(d):
    # normalize the predicted SOD probability map
    ma = torch.max(d)
    mi = torch.min(d)
    dn = (d-mi)/(ma-mi)
    return dn

# 设置二值化阈值
# threshold_value = 0.1

def save_output(image_name, pred, d_dir):
    predict = pred

    #去除维度中大小为1的维度，例如 batch 大小，这里将其去除以简化后续处理。
    predict = predict.squeeze()

    predict_np = predict.cpu().data.numpy()


    #二值化
    predict_np=255* predict_np
    im = Image.fromarray(predict_np).convert('L')

    img_name = image_name.split(os.sep)[-1]
    image = io.imread(image_name)
    imo = im.resize((image.shape[1], image.shape[0]), resample=Image.BILINEAR)

    pb_np = np.array(imo)

    aaa = img_name.split(".")
    bbb = aaa[0:-1]
    img_idx = bbb[0]
    for i in range(1, len(bbb)):
        img_idx = img_idx + "." + bbb[i]

    save_path = os.path.join(d_dir, img_idx + '.png')
    imo.save(save_path)

def main():
    ########################################################################################################

    # （1）导入测试集
    model_name = 'unet'                                                    # 定义了两种模型：u2net、轻量级u2netp
    pre_model_name = 'unet_best_model.pth'          # 预训练模型
    choice = 'deep'
    method_test = 'None'
    remark_test = 'Baseline'
    save_dir = 'Results/{}/{}/{}/{}'.format(model_name,choice,method_test,remark_test)
    data_dir = 'data//test'                                                # 存放测试图像的文件夹

    image_dir = os.path.join(os.getcwd(), data_dir, 'test_data_{}'.format(choice))
    prediction_dir = os.path.join(os.getcwd(), save_dir)     # 结果存放地址（若无，则自动新建文件夹）
    label_dir = os.path.join(os.getcwd(),'Results//GT_{}'.format(choice))
    boundary_dir = 'Results/{}/{}/{}/{}/boundary'.format(model_name, choice, method_test, remark_test)
    model_dir = os.path.join(os.getcwd(), 'saved_models', model_name+os.sep+choice+os.sep+method_test+os.sep+remark_test+os.sep+pre_model_name)                       # 预训练模型地址（saved_models存放预训练模型的文件夹）



    img_name_list = glob.glob(image_dir + os.sep + '*'+'.tif') # 获取图像
    lbl_name_list = []

    for img_path in img_name_list:
        img_name = img_path.split(os.sep)[-1]
        aaa = img_name.split(".")
        bbb = aaa[0:-1]
        img_idx = bbb[0]
        for i in range(1, len(bbb)):
            img_idx = img_idx + "." + bbb[i]
        lbl_name_list.append(label_dir + os.sep+ img_idx +'.png')  # 获取图像对应的标签


    print(img_name_list)

    ########################################################################################################
    # （2）超参数设置 ———— 图像增强 + 数据分配器
    test_salobj_dataset = SalObjDataset(img_name_list=img_name_list, lbl_name_list=lbl_name_list,bdr_name_list=[],
                                        transform=transforms.Compose([RescaleT(320), ToTensorLab(flag=0)]))
    test_salobj_dataloader = DataLoader(test_salobj_dataset, batch_size=1, shuffle=False, num_workers=1)

    ########################################################################################################
    # （3）模型选择
    if model_name == 'u2net':
        print("load U2NET ")
        net = U2NET(3, 1)
    elif model_name == 'u2netp':
        print("load U2NEP ")
        net = U2NETP(3, 1)
    elif model_name == 'unetpp':
        print("load Unet++")
        net = NestedUNet(True,3,1)
    elif model_name == 'unet':
        print("load Unet")
        net = Unet(3,1)
    elif model_name == 'resunet':
        print("load ResUnet")
        net = ResUnet(1,3)
    elif model_name == 'ceunet':
        print("load ceunet")
        net = ceunet(1,3)
    elif model_name =="r2unet":
        print("load r2unet")
        net = r2unet(3,1)
    elif model_name == 'unetpp_res':
        net = unetpp_res(True,3,1)
    elif model_name == 'FAZ_unet':
        net = FAZ_Unet(3,1)
    elif model_name == 'S_unet':
        net = S_Unet(3, 1)

    print("loading {}".format(model_name))

    if torch.cuda.is_available():
        net.load_state_dict(torch.load(model_dir))
        net.cuda()
    else:
        net.load_state_dict(torch.load(model_dir, map_location='cpu'))
    ########################################################################################################
    # （4）开始训练
    print("start testing", "..."*25)
    net.eval()      # 测试模型
    auc_value = 0
    for i_test, data_test in enumerate(test_salobj_dataloader):
        torch.cuda.empty_cache()
        print("Extracting image:", img_name_list[i_test].split(os.sep)[-1])      # 提取图像（逐张）
        inputs_test,labels_test = data_test['image'],data_test['label']
        inputs_test = inputs_test.type(torch.FloatTensor)
        labels_test = labels_test.type(torch.FloatTensor)
        # 判断可用设备类型，并进行图像格式转换
        if torch.cuda.is_available():
            inputs_test = Variable(inputs_test.cuda())
            labels_test = Variable(labels_test.cuda())
        else:
            inputs_test = Variable(inputs_test)
            labels_test = Variable(labels_test)

        if model_name == 'u2net':
            d0, d1, d2, d3, d4, d5, d6 = net(inputs_test)  # 前向传播
        elif model_name == 'unetpp':
            outs = net(inputs_test)
            d0 = outs[3]
        elif model_name == 'FAZ_unet' or model_name == 'unet' :
            d0 = net(inputs_test)
        elif model_name == 'S_unet':
            d0,d1 = net(inputs_test)#d0是mask，d1是edge
            Boundary = normPRED(d1)
            # save_output(img_name_list[i_test], Boundary, boundary_dir)
        pred = d0[:, 0, :, :]

        # 判断文件夹是否存在，若不存在则新建
        if not os.path.exists(prediction_dir):
            os.makedirs(prediction_dir, exist_ok=True)
        if not os.path.exists(boundary_dir):
            os.makedirs(boundary_dir, exist_ok=True)
        # auc_value+=AUC_cal(pred,labels_test,img_name_list[i_test])


        pred = normPRED(pred)                                       # 归一化
        save_output(img_name_list[i_test], pred, prediction_dir)        # 保存预测图像

        if model_name == 'u2net':
            del d0, d1, d2, d3, d4, d5, d6  # 删除临时变量
        elif model_name == 'unetpp':
            del outs
        elif model_name == 'unet' or model_name ==  'FAZ_unet':
            del d0
        elif model_name == 'S_unet':
            del d1,d0

    # print("{}‘AUC:".format(model_name),auc_value/len(img_name_list))
if __name__ == "__main__":
    main()
