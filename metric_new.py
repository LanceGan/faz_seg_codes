import numpy as np
from PIL import Image
import glob as gb
import os
import pandas as pd
from sklearn import metrics
from Hausduff_distance import calculate_hausdorff_distance as cal_HD95
from scipy.ndimage import zoom



data_dir=os.path.join(os.getcwd(), "Results" + os.sep)
model="unet"
remark_metirc = 'Baseline'#备注
method_metirc = 'None'              #有时候不是在自己电脑上训练，method和remark不是和train文件一样，故区分一下

choice = 'deep' #选择写入的表格，deep为深层图像，shallow为浅层图像
# pred_image_dir = os.path.join(model + os.sep+choice+os.sep+method+os.sep+remark+os.sep)#注意remark是否对应！！！
pred_image_dir = os.path.join(model + os.sep+choice+os.sep+method_metirc+os.sep+remark_metirc+os.sep)#区分一下，防止有时候是在老师电脑上跑的数据，remark和method可能不一样
ground_truth_dir = os.path.join("GT_{}".format(choice) + os.sep)
pd_ext='.png' #LJ_FAZ : TIFF
gt_ext='.png'

pd_image_list=gb.glob(data_dir + pred_image_dir + '*' + pd_ext)
gt_image_list=gb.glob(data_dir + ground_truth_dir + '*' + gt_ext)

#双线性插值
def billinear_array(input_array, output_shape):
    # 计算尺寸变换比例
    zoom_factors = [o/i for o, i in zip(output_shape, input_array.shape)]
    # 使用双线性插值进行调整大小
    resized_array = zoom(input_array, zoom_factors, order=1, mode='nearest')
    return resized_array

def calculate_metrics(prediction, ground_truth):
    if model == 'LJ_FAZ':
        prediction = billinear_array(prediction,(ground_truth.shape[0],ground_truth.shape[1]))
    HD95 = cal_HD95(prediction,ground_truth)

    # Flatten the 2D arrays to 1D arrays
    prediction_flat = prediction.flatten()
    ground_truth_flat = ground_truth.flatten()

    # Calculate True Positive, True Negative, False Positive, False Negative
    TP = np.sum(np.logical_and(prediction_flat == 1, ground_truth_flat == 1))
    TN = np.sum(np.logical_and(prediction_flat == 0, ground_truth_flat == 0))
    FP = np.sum(np.logical_and(prediction_flat == 1, ground_truth_flat == 0))
    FN = np.sum(np.logical_and(prediction_flat == 0, ground_truth_flat == 1))

    # Calculate metrics
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    dice_coefficient = (2 * TP) / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0
    iou = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0


    FP, TP, Thresholds = metrics.roc_curve(ground_truth_flat,prediction_flat, pos_label=1)
    auc = metrics.auc(FP,TP)
    return accuracy, precision, recall, dice_coefficient, iou, auc, HD95

# Example usage:
# Assuming prediction and ground_truth are numpy arrays with 0s and 1s representing background and foreground
if __name__ == '__main__':

    i = 0
    Accuracy = 0
    Precision = 0
    Recall = 0
    Iou = 0
    Dice = 0
    AUC = 0
    HD_95 = 0
    for pred_file in pd_image_list:

        gt_file = gt_image_list[i]

        prediction = Image.open(pred_file)
        prediction = np.array(prediction)
        prediction[prediction<3] = 0
        prediction[prediction>=3] = 1

        ground_truth = Image.open(gt_file)
        ground_truth = np.array(ground_truth)
        ground_truth[ground_truth>0] = 1

        acc, prec, rec, dice, iou, auc, hd_95 = calculate_metrics(prediction, ground_truth)

        Accuracy +=acc
        Precision +=prec
        Recall += rec
        Dice += dice
        Iou += iou
        AUC += auc
        HD_95 +=hd_95

        i = i+1

    print(f"Accuracy: {Accuracy/(i+1):.4f}")
    print(f"Precision: {Precision/(i+1):.4f}")
    print(f"Recall: {Recall/(i+1):.4f}")
    print(f"Dice Coefficient: {Dice/(i+1):.4f}")
    print(f"IoU: {Iou/(i+1):.4f}")
    print(f"AUC: {AUC/(i + 1):.4f}")
    print(f"HD95: {HD_95 / (i + 1):.4f}")


    print("正在写入数据")
    record = {
        'Model': [model],
        'Dice': [Dice/(i+1)],
        'Iou': [Iou/(i+1)],
        'Accuracy': [Accuracy/(i+1)],
        'Precision': [Precision/(i+1)],
        'Recall': [Recall/(i+1)],
        'AUC':[AUC/(i+1)],
        'HD95':[HD_95/(i+1)],
        'Method': [method_metirc],
        'Remark': [remark_metirc]
    }

    exist_excel = pd.read_excel('./Results/Comparison_{}.xlsx'.format(choice))
    rd = pd.DataFrame(record)
    combined_excel = pd.concat([exist_excel, rd], ignore_index=True)
    combined_excel.to_excel('./Results/Comparison_{}.xlsx'.format(choice), index=False)

    print("写入excel成功！")