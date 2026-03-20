import cv2
import numpy as np
from PIL import Image
import glob as gb
import os
import matplotlib.pyplot as plt
from metric_new import billinear_array

data_dir = os.path.join(os.getcwd(), "Results" + os.sep)
model = "unet"
remark_metirc = "Baseline"  # 备注
method_metirc = "None"  # 有时候不是在自己电脑上训练，method和remark不是和train文件一样，故区分一下

choice = "deep"  # 选择写入的表格，deep为深层图像，shallow为浅层图像
# pred_image_dir = os.path.join(model + os.sep+choice+os.sep+method+os.sep+remark+os.sep)#注意remark是否对应！！！
pred_image_dir = os.path.join(
    model + os.sep + choice + os.sep + method_metirc + os.sep + remark_metirc + os.sep
)  # 区分一下，防止有时候是在老师电脑上跑的数据，remark和method可能不一样
ground_truth_dir = os.path.join("GT_{}".format(choice) + os.sep)
original_image_dir = os.path.join(
    "F:\\Codes\\Python\\FAZ_seg_final\\data\\test\\test_data_deep\\"
)

output_dir = os.path.join("Results/Merge/{}".format(model))

pd_ext = ".png"
gt_ext = ".png"
og_ext = ".tif"

pd_image_list = gb.glob(data_dir + pred_image_dir + "*" + pd_ext)
gt_image_list = gb.glob(data_dir + ground_truth_dir + "*" + gt_ext)
og_image_list = gb.glob(original_image_dir + "*" + og_ext)



if __name__ == "__main__":
    i = 0
    for image_file in og_image_list:
        # 读取原图和掩膜
        image = Image.open(image_file).convert("L")
        mask_pred = Image.open(pd_image_list[i]).convert("L")
        mask_gt = Image.open(gt_image_list[i]).convert("L")

        image = np.array(image)
        mask_pred = np.array(mask_pred)
        mask_gt = np.array(mask_gt)

        if model == 'LJ_FAZ':
            mask_pred = billinear_array(mask_pred,(mask_gt.shape[0],mask_gt.shape[1]))

        # 将概率图二值化
        threshold = 50
        mask_pred[mask_pred < threshold] = 0
        mask_pred[mask_pred >= threshold] = 1

        # 创建一个彩色图像
        colored_image = np.stack([image, image, image], axis=-1)

        # 将彩色图像中的红色通道设置为255
        colored_image[mask_gt > 0, 0] = 255

        # 将彩色图像中的绿色通道设置为255
        colored_image[mask_pred > 0, 1] = 255

        # 显示图像


        plt.imshow(colored_image)
        plt.axis('off')
        plt.margins(0, 0)  # 设置边距为零
        plt.savefig(os.path.join(output_dir, f"output_image_{i}.png"))
        plt.show()

        i = i + 1


