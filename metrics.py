import numpy as np
import glob as gb
from PIL import Image
from data_loader import SalObjDataset
import torch,torchvision
from torch.utils.data import DataLoader
import os
import matplotlib.pyplot as plt
import pandas as pd
from train import remark,method,epoch_num
from sklearn import metrics
from scipy.ndimage import zoom
from skimage import io


data_dir=os.path.join(os.getcwd(), "Results" + os.sep)
model="unet"
remark_metirc = 'Baseline'#备注
method_metirc = 'None'              #有时候不是在自己电脑上训练，method和remark不是和train文件一样，故区分一下

choice = 'deep' #选择写入的表格，deep为深层图像，shallow为浅层图像
# pred_image_dir = os.path.join(model + os.sep+choice+os.sep+method+os.sep+remark+os.sep)#注意remark是否对应！！！
pred_image_dir = os.path.join(model + os.sep+choice+os.sep+method_metirc+os.sep+remark_metirc+os.sep)#区分一下，防止有时候是在老师电脑上跑的数据，remark和method可能不一样
ground_truth_dir = os.path.join("GT_{}".format(choice) + os.sep)
pd_ext='.gif'
gt_ext='.png'

pd_image_list=gb.glob(data_dir + pred_image_dir + '*' + pd_ext)
gt_image_list=gb.glob(data_dir + ground_truth_dir + '*' + gt_ext)


Metrics_Dataset=SalObjDataset(img_name_list=pd_image_list,lbl_name_list=gt_image_list,bdr_name_list=None,
                              transform=None)
Metrics_Dataloader=DataLoader(dataset=Metrics_Dataset,batch_size=1,
                              shuffle=False,num_workers=1,drop_last=False)


def get_metrics(prediction,groundtruth):
    #先二值化
    prediction[prediction>0.5]=1
    prediction[prediction!=1]=0
    groundtruth[groundtruth>0]=1

    TP = np.sum(np.logical_and(prediction == 1, groundtruth == 1))
    TN = np.sum(np.logical_and(prediction == 0, groundtruth == 0))
    FP = np.sum(np.logical_and(prediction == 1, groundtruth == 0))
    FN = np.sum(np.logical_and(prediction == 0, groundtruth == 1))

    precision = TP / (TP + FP)
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    #recall = TP / (TP + FN)  # 计算召回率
    # f1 = 2 * (precision * recall) / (precision + recall)
    # dice = 2*TP/(2*TP+FN+FP)
    # iiou = TP/(TP+FN+FP)

    return precision,accuracy

#计算精确度和准确度
def Metrics_for_any(pred_batch,label_batch,batch_size):

    total_accuracy = 0
    total_precision = 0
    for pred,label in zip(pred_batch,label_batch):

        pred = pred.cpu().data.numpy().squeeze()
        label = label.cpu().data.numpy().squeeze()

        Judge_matrix = np.zeros_like(label)

        if np.array_equal(Judge_matrix,label) or np.array_equal(Judge_matrix,pred):
            continue

        #对于二分类来说，阈值取0.5是正确的(正样本为前景，负样本为背景)
        pred[pred>=0.5]=1
        pred[pred!=1]=0
        label[label>0]=1

        TP = np.sum(np.logical_and(pred == 1, label == 1))
        TN = np.sum(np.logical_and(pred == 0, label == 0))
        FP = np.sum(np.logical_and(pred == 1, label == 0))
        FN = np.sum(np.logical_and(pred == 0, label == 1))

        accuracy = (TP + TN) / (TP + TN + FP + FN)

        if TP + FP != 0:
            precision=TP / (TP + FP)
        else:
            continue

        total_accuracy += accuracy
        total_precision += precision

    return total_precision/batch_size , total_accuracy/batch_size

#双线性插值变换
def billinear_array(input_array, output_shape):
    # 计算尺寸变换比例
    zoom_factors = [o/i for o, i in zip(output_shape, input_array.shape)]

    # 使用双线性插值进行调整大小
    resized_array = zoom(input_array, zoom_factors, order=1, mode='nearest')

    return resized_array

#计算AUC
def AUC_cal(prediction,groundtruth,img_name):

    new_shape = io.imread(img_name).shape

    pred = prediction.cpu().data.numpy()
    pred_np = pred.squeeze()
    # pred_np = billinear_array(pred_np,(new_shape[0],new_shape[1]))

    gt = groundtruth.cpu().data.numpy()
    gt_np = gt.squeeze()
    # gt_np = billinear_array(gt_np, (new_shape[0], new_shape[1]))


    # 真值需要为整型数据

    FP,TP,Thresholds = metrics.roc_curve(gt_np.ravel().astype(int),(pred_np.ravel() > 0.5).astype(int),pos_label=1)
    auc_value = metrics.auc(FP,TP)

    #绘制AUC图片
    plt.plot(FP, TP, 'k--', label='ROC (area = {0:.2f})'.format(auc_value), lw=2)
    
    plt.xlim([-0.05, 1.05])  # 设置x、y轴的上下限，以免和边缘重合，更好的观察图像的整体
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')  # 可以使用中文，但需要导入一些库即字体
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.show()

    return auc_value

#-----------------------------------混淆矩阵-----------------------------------

#                  实际正例    实际负例
#预测为正例            TP         FP
#预测为负例            FN         TN


#开始计算评价指标
if __name__ =='__main__':

    dice_list=[]
    iou_list=[]
    precision_list=[]
    accuracy_list=[]
    recall_list=[]
    f1_list=[]
    for data in Metrics_Dataloader:
        predtion_image,ground_truth_image=data['image'],data['label']

        #直接读出来的是tensor数据类型，先将其转换为numpy数组,再去除第一维度batch

        predtion_image=predtion_image.numpy().squeeze()
        # predtion_image=predtion_image.numpy().squeeze()[:,:]#LJ_FAZ test
        ground_truth_image=ground_truth_image.numpy().squeeze()
        # predtion_image = billinear_array(predtion_image,(ground_truth_image.shape[0],ground_truth_image.shape[1]))

        #进行二值化-->这里进行二值化前提是得到预测图像后做了阈值图像处理，即将概率图中大于阈值的像素点赋值为255
        #但是现在我们是直接将概率图乘以255，再像下面这样计算是有一定错误的

        predtion_image[predtion_image>3]=1
        ground_truth_image[ground_truth_image>0]=1

        predtion_image = predtion_image.flatten()
        ground_truth_image = ground_truth_image.flatten()
#-----------------------------------------计算混淆矩阵-------------------------------------#
        # TP = np.sum(np.logical_and(predtion_image == 1, ground_truth_image == 1))
        # TN = np.sum(np.logical_and(predtion_image == 0, ground_truth_image == 0))
        # FP = np.sum(np.logical_and(predtion_image == 1, ground_truth_image == 0))
        # FN = np.sum(np.logical_and(predtion_image == 0, ground_truth_image == 1))

        cm = metrics.confusion_matrix(ground_truth_image,predtion_image)
        TP = cm[1, 1]
        TN = cm[0, 0]
        FP = cm[0, 1]
        FN = cm[1, 0]

        precision_score=TP / (TP + FP)# 计算精确度(Precision)
        accuracy_score=(TP + TN) / (TP + TN + FP + FN)# 计算准确度(Accuracy)
        recall_score=TP / (TP + FN)# 计算召回率
        f1_score=2*(precision_score*recall_score)/(precision_score+recall_score)

#------------------------------------------计算Dice和iou-----------------------------------#
        # 计算交集和并集
        intersection = np.logical_and(predtion_image, ground_truth_image)
        union = np.logical_or(predtion_image, ground_truth_image)

        # 计算交集和并集中的像素数
        intersection_count = np.sum(intersection)
        union_count = np.sum(union)

        # 计算Dice系数,像素法计算
        # dice_coefficient = (2.0 * intersection_count) / (np.sum(predtion_image) + np.sum(ground_truth_image))
        dice_coefficient=2*TP/(2*TP+FN+FP)# 混淆矩阵计算

        # 计算IoU,像素法计算
        # iou = intersection_count / union_count
        iou=TP/(TP+FN+FP) #混淆矩阵计算

        #系数累加
        dice_list.append(dice_coefficient)
        iou_list.append(iou)
        precision_list.append(precision_score)
        accuracy_list.append(accuracy_score)
        recall_list.append(recall_score)
        f1_list.append(f1_score)

    num = len(pd_image_list)
    dice_sum = sum(dice_list)/num
    iou_sum = sum(iou_list)/num
    precision_sum = sum(precision_list)/num
    accuracy_sum = sum(accuracy_list)/num
    recall_sum = sum(recall_list)/num
    f1_sum = sum(f1_list)/num

    print("Dice系数:{}".format(dice_sum))
    print("IoU:{}".format(iou_sum) )
    print("平均精确度:{}".format(precision_sum))
    print("平均召回率:{}".format(recall_sum))
    print("平均准确度:{}".format(accuracy_sum))
    print("F1_Score:{}".format(f1_sum))

    #将如数据写入excel表格中
    print("正在写入数据")
    record = {
        'Model': [model],
        'Dice': [dice_sum],
        'Iou': [iou_sum],
        'Accuracy':[accuracy_sum],
        'Precision': [precision_sum],
        'Recall': [recall_sum],
        'F1': [f1_sum],
        'Epoch': [epoch_num],
        'Method': [method_metirc],
        'Remark': [remark_metirc]
    }

    exist_excel = pd.read_excel('./Results/Comparison_{}.xlsx'.format(choice))
    rd = pd.DataFrame(record)
    combined_excel = pd.concat([exist_excel,rd],ignore_index=True)
    combined_excel.to_excel('./Results/Comparison_{}.xlsx'.format(choice),index=False)

    print("写入excel成功！")


    x=range(0,num)
    y1=dice_list
    y2=iou_list
    y3=accuracy_list
    y4=recall_list
    y5=precision_list
    y6=f1_list

    plt.figure(figsize=(800/100,1000/100),dpi=100)
    plt.suptitle(model,fontsize=16)
    ####绘制dice
    plt.subplot(3,2,1)
    plt.plot(x,y1,color='green')
    plt.title('Dice_coefficient')
    plt.xticks(x)
    plt.scatter(x, y1, marker='o', color='red')
    # for i in range(len(x)):
    #     plt.text(x[i], y1[i], f'({x[i]}, {y1[i]:.3f})', ha='center', va='bottom')

    ####绘制iou
    plt.subplot(3, 2, 2)
    plt.plot(x, y2, color='blue')
    plt.title('Iou')
    plt.xticks(x)
    plt.scatter(x, y2, marker='o', color='red')

    ####绘制准确度
    plt.subplot(3, 2, 3)
    plt.plot(x, y3, color='gold')
    plt.title('Accuracy')
    plt.xticks(x)
    plt.scatter(x, y3, marker='o', color='red')

    ####绘制召回率
    plt.subplot(3, 2, 4)
    plt.plot(x, y4, color='olive')
    plt.title('Recall')
    plt.xticks(x)
    plt.scatter(x, y4, marker='o', color='red')

    ##绘制精确度
    plt.subplot(3, 2, 5)
    plt.plot(x, y5, color='blueviolet')
    plt.title('Precision')
    plt.xticks(x)
    plt.scatter(x, y5, marker='o', color='red')

    ##绘制F1——score
    plt.subplot(3, 2, 6)
    plt.plot(x, y6, color='black')
    plt.title('F1_Score')
    plt.xticks(x)
    plt.scatter(x, y6, marker='o', color='red')


    plt.tight_layout()
    plt.show()

    del dice_sum, iou_sum, precision_sum, accuracy_sum, recall_sum