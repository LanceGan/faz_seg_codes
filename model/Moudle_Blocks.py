import torch.nn as nn
import torch
from torch import autograd
from functools import partial
import torch.nn.functional as F
from torchvision import models
import math
#基本的卷积构成模块
def basic_conv(in_channels, out_channels, kernel_size, stride, padding, bias=False, dilation=1):
    result = nn.Sequential()
    result.add_module('conv', nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                                        stride=stride, padding=padding, bias=bias, dilation=dilation))
    result.add_module('bn', nn.BatchNorm2d(num_features=out_channels))
    return result


#基本的卷积模块(要保证输入通道和输出通道数相同)
class ResidualBasicBlock(nn.Module):

    def __init__(self, in_channel, out_channel, stride=1):
        super(ResidualBasicBlock, self).__init__()
        self.relu = nn.ReLU(inplace=True)

        self.stride = stride

        self.conv_bn_1 = basic_conv(in_channels=in_channel, out_channels=out_channel, kernel_size=3, stride=stride,
                                 padding=1)
        self.conv_bn_2 = basic_conv(in_channels=out_channel, out_channels=out_channel, kernel_size=3, stride=stride,
                                 padding=1)

        for m in self.modules():  # 参数初始化
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        residual = x

        out = self.conv_bn_1(x)
        out = self.relu(out)
        out = self.conv_bn_2(out)
        out += residual
        out = self.relu(out)

        return out

# ECA通道注意力模块
class Channel_Attention_Module_Conv(nn.Module):
    def __init__(self, channels, gamma=2, b=1):
        super(Channel_Attention_Module_Conv, self).__init__()
        kernel_size = int(abs((math.log(channels, 2) + b) / gamma))
        kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1
        self.avg_pooling = nn.AdaptiveAvgPool2d(1)
        self.max_pooling = nn.AdaptiveMaxPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_x = self.avg_pooling(x)
        max_x = self.max_pooling(x)
        avg_out = self.conv(avg_x.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        max_out = self.conv(max_x.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        v = self.sigmoid(avg_out + max_out)
        return x * v

# 空间注意力模块
class Spatial_Attention_Module(nn.Module):
    def __init__(self, k: int):
        super(Spatial_Attention_Module, self).__init__()
        self.avg_pooling = torch.mean
        self.max_pooling = torch.max
        # In order to keep the size of the front and rear images consistent
        # with calculate, k = 1 + 2p, k denote kernel_size, and p denote padding number
        # so, when p = 1 -> k = 3; p = 2 -> k = 5; p = 3 -> k = 7, it works. when p = 4 -> k = 9, it is too big to use in network
        assert k in [3, 5, 7], "kernel size = 1 + 2 * padding, so kernel size must be 3, 5, 7"
        self.conv = nn.Conv2d(2, 1, kernel_size=(k, k), stride=(1, 1), padding=((k - 1) // 2, (k - 1) // 2),
                              bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # compress the C channel to 1 and keep the dimensions
        avg_x = self.avg_pooling(x, dim=1, keepdim=True)
        max_x, _ = self.max_pooling(x, dim=1, keepdim=True)
        v = self.conv(torch.cat((max_x, avg_x), dim=1))
        v = self.sigmoid(v)
        return x * v

#
class CBAMBlock(nn.Module):
    def __init__(self, spatial_attention_kernel_size: int, input_channels: int = None,
                 ratio: int = None, gamma: int = None, b: int = None):
        super(CBAMBlock, self).__init__()
        self.channel_attention_block = Channel_Attention_Module_Conv(channels=input_channels, gamma=gamma, b=b)
        self.spatial_attention_block = Spatial_Attention_Module(k=spatial_attention_kernel_size)

    def forward(self, x):
        x = self.channel_attention_block(x)
        x = self.spatial_attention_block(x)

        # reversed attention
        # x = self.spatial_attention_block(x)
        # x = self.channel_attention_block(x)
        return x

# 基本连续残差卷积模块
class ContinusParalleConv(nn.Module):
    # 一个连续的卷积模块，包含BatchNorm 在前 和 在后 两种模式
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,dilated=1, groups=1,
                drop_prob=0.3,Turn_CBAM = False):

        super(ContinusParalleConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.groups = groups
        self.isCBAM = Turn_CBAM

        self.nonlinearity = nn.LeakyReLU()

        self.post_drop = nn.Dropout(drop_prob)

        if self.isCBAM == True:

            self.post_attention = CBAMBlock(spatial_attention_kernel_size=5, input_channels=out_channels, gamma=2, b=1)



        # 第一个卷积

        self.rbr_dense = basic_conv(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                                 stride=stride, padding=1*dilated,dilation=1*dilated)
        self.rbr_1x1 = basic_conv(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=stride,
                               padding=0,dilation=1)

        # 第二个卷积

        self._rbr_dense = basic_conv(in_channels=out_channels, out_channels=out_channels, kernel_size=kernel_size,
                                  stride=stride, padding=1*dilated,dilation=1*dilated)
        self._rbr_1x1 = basic_conv(in_channels=out_channels, out_channels=out_channels, kernel_size=1, stride=stride,
                                padding=0,dilation=1)

        for m in self.modules():  # 参数初始化
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):

        out = self.rbr_dense(x) + self.rbr_1x1(x)
        out = self.nonlinearity(out)

        out = self._rbr_dense(out) + self._rbr_1x1(out)
        out = self.post_drop(out)

        if (self.isCBAM == True):
            out = self.post_attention(self.nonlinearity(out))
        else:
            out = self.nonlinearity(out)

        return out

class upsample(nn.Module):

    def __init__(self, in_channel):
        super(upsample, self).__init__()
        self.Up = nn.Conv2d(in_channel, in_channel // 2, 1, 1)

    def forward(self, src, tar):
        # 使用邻近插值进行上采样
        src = F.upsample(src,size=tar.shape[2:],mode='bilinear')
        src = self.Up(src)
        return torch.cat((src, tar), 1)

class downsample(nn.Module):
    def __init__(self, in_channel):
        super(downsample, self).__init__()
        self.Down = nn.MaxPool2d(2,stride=2,ceil_mode=True)
    def forward(self, x):
        return self.Down(x)




