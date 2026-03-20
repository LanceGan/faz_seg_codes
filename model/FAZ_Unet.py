import torch.nn as nn
import torch
from torch import autograd
from functools import partial
import torch.nn.functional as F
from torchvision import models
from .Moudle_Blocks import *

class FAZ_Unet(nn.Module):

    def __init__(self, in_ch, out_ch):
        super(FAZ_Unet, self).__init__()
        fliters = [32,64,128,256,512,1024]

        self.En_1 = ContinusParalleConv(in_ch, fliters[0])
        self.Down_1 = downsample(fliters[0])
        self.En_2 = ContinusParalleConv(fliters[0], fliters[1])
        self.Down_2 = downsample(fliters[1])
        self.En_3 = ContinusParalleConv(fliters[1], fliters[2])
        self.Down_3 = downsample(fliters[2])
        self.En_4 = ContinusParalleConv(fliters[2], fliters[3])
        self.Down_4 = downsample(fliters[3])
        self.En_5 = ContinusParalleConv(fliters[3], fliters[4])
        self.Down_5 = downsample(fliters[4])
        self.En_6 = ContinusParalleConv(fliters[4], fliters[5])

        self.Up_5 = upsample(fliters[5])
        self.De_5 = ContinusParalleConv(fliters[5], fliters[4])
        self.Up_4 = upsample(fliters[4])
        self.De_4 = ContinusParalleConv(fliters[4], fliters[3])
        self.Up_3 = upsample(fliters[3])
        self.De_3 = ContinusParalleConv(fliters[3], fliters[2])
        self.Up_2 = upsample(fliters[2])
        self.De_2 = ContinusParalleConv(fliters[2], fliters[1])
        self.Up_1 = upsample(fliters[1])

        self.final = nn.Sequential(
            ContinusParalleConv(fliters[1], out_ch),
            nn.Sigmoid()
        )

    def forward(self,x):

        c1 = self.En_1(x)
        p1 = self.Down_1(c1)

        c2 = self.En_2(p1)
        p2 = self.Down_2(c2)

        c3 = self.En_3(p2)
        p3 = self.Down_3(c3)

        c4 = self.En_4(p3)
        p4 = self.Down_4(c4)

        c5 = self.En_5(p4)
        p5 = self.Down_5(c5)

        c6 = self.En_6(p5)

        u5 = self.Up_5(c6,c5)
        d5 = self.De_5(u5)

        u4 = self.Up_4(d5,c4)
        d4 = self.De_4(u4)

        u3 = self.Up_3(d4,c3)
        d3 = self.De_3(u3)

        u2 = self.Up_2(d3, c2)
        d2 = self.De_2(u2)

        u1 = self.Up_1(d2,c1)
        out = self.final(u1)

        return out











