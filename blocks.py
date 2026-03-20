import torch
import torch.nn.functional as F
import torch.nn as nn
import math
################################在U2net添加的模块###############################################


#CBAM中的通道注意力模块
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1) #SE模块中并没有最大池化这一操作，其他模块均与SE模块相同
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False),

        )

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x).view(x.size(0), -1)).unsqueeze(2).unsqueeze(3)
        max_out = self.fc(self.max_pool(x).view(x.size(0), -1)).unsqueeze(2).unsqueeze(3)
        out = avg_out + max_out
        out = torch.sigmoid(out)
        return out



 #这个空间注意力是这样的吗？------->是这样的
class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined_out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(combined_out)
        out = torch.sigmoid(out)
        return out



#CBAM block
class CBAM(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):

        channel_attention = self.channel_attention(x)
        x = x * channel_attention
        spatial_attention = self.spatial_attention(x)
        x = x * spatial_attention
        return x

class res_CBAM(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(res_CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        input = x
        channel_attention = self.channel_attention(x)
        input = input * channel_attention
        spatial_attention = self.spatial_attention(x)
        input = input * spatial_attention
        return x+input


#Squeeze and Excitation block
class SEModule(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()

        )

    def forward(self, x):
        # b = batch, c = channel
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class ECA_Module(nn.Module):
    """Constructs a ECA module.
       Args:
           channel: Number of channels of the input feature map
           k_size: Adaptive selection of kernel size
       """

    def __init__(self, in_channels, gamma=2, b=1):
        super(ECA_Module, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.k_size = self.calculate_kernel_size(in_channels,b,gamma)
        self.conv = nn.Conv1d(1, 1, kernel_size=self.k_size, padding=(self.k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: input features with shape [b, c, h, w]
        b, c, h, w = x.size()

        # feature descriptor on the global spatial information
        y = self.avg_pool(x)

        # Two different branches of ECA module
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)

        # Multi-scale information fusion
        y = self.sigmoid(y)

        return x * y.expand_as(x)

    def calculate_kernel_size(self, in_channels, b, gamma):
        return int(abs((math.log(in_channels, 2) + b) / gamma))


class res_SEModule(nn.Module):
    def __init__(self, channels, reduction=16):
        super(res_SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()

        )

    def forward(self, x):
        input = x
        # b = batch, c = channel
        b, c, _, _ = input.size()
        y = self.avg_pool(input).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return input * y + x

#SelfAttention

class SelfAttentionModule(nn.Module):
    def __init__(self, in_channels):
        super(SelfAttentionModule, self).__init__()

        # Query, Key, and Value linear transformations
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        # Attention scaling factor
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # Compute queries, keys, and values
        proj_query = self.query_conv(x)
        proj_key = self.key_conv(x)
        proj_value = self.value_conv(x)

        # Reshape for matrix multiplication
        batch_size, channels, height, width = x.size()
        proj_query = proj_query.view(batch_size, -1, height * width).permute(0, 2, 1)
        proj_key = proj_key.view(batch_size, -1, height * width)

        # Compute attention scores
        energy = torch.bmm(proj_query, proj_key)
        attention = torch.nn.functional.softmax(energy, dim=-1)

        # Apply attention to values
        proj_value = proj_value.view(batch_size, -1, height * width)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, channels, height, width)

        # Apply scaling factor and add to input (residual connection)
        out = self.gamma * out + x

        return out

#双线性插值上采样
def _upsample_like(src,tar):
    src = F.upsample(src,size=tar.shape[2:],mode='bilinear')
    return src

#金字塔池化模块
class Pyramid_Pooling_Moudle(nn.Module):

    def __init__(self,in_channles):
        super(Pyramid_Pooling_Moudle,self).__init__()
        self.outconv = nn.Conv2d(in_channles, 1, kernel_size=1)
        self.pool1 = nn.AdaptiveAvgPool2d((1,1))
        self.pool2 = nn.AdaptiveAvgPool2d((2,2))
        self.pool3 = nn.AdaptiveAvgPool2d((3,3))
        self.pool4 = nn.AdaptiveAvgPool2d((6,6))


    def forward(self,x):
        p1 = self.outconv(self.pool1(x))
        p2 = self.outconv(self.pool2(x))
        p3 = self.outconv(self.pool3(x))
        p4 = self.outconv(self.pool4(x))
        p1 = _upsample_like(p1,x)
        p2 = _upsample_like(p2, x)
        p3 = _upsample_like(p3, x)
        p4 = _upsample_like(p4, x)
        out = torch.cat((x,p1,p2,p3,p4),dim=1)

        return out

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, dilation=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, dilation=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, input):
        return self.conv(input)

class ResConv(nn.Module):
    def __init__(self, in_ch=3, out_ch=3):
        super(ResConv, self).__init__()

        self.conv_s1 = nn.Conv2d(in_ch, out_ch, 3, padding=1 , dilation=1 )
        self.bn_s1 = nn.BatchNorm2d(out_ch)
        self.relu_s1 = nn.ReLU(inplace=True)

    def forward(self, x):
        hx = x
        xout = self.relu_s1(self.bn_s1(self.conv_s1(hx)))
        return xout + x

# class FusionConv(nn.Module):
#     def __init__(self, in_ch=3, out_ch=3):
#         super(FusionConv,self).__init__()
#         self.conv_s1 = nn.Conv2d(in_ch, out_ch, kernel_size=1)
#         self.bn_s1 = nn.BatchNorm2d(out_ch)
#         self.relu_s1 = nn.ReLU(inplace=True)
#     def forward(self,x):
#         hx = x
#         xout = self.relu_s1(self.bn_s1(self.conv_s1(hx)))
#         return xout

#边界对齐模块，受Gated Convolution启发，不过不通过1*1conv来抑制主流信息，而是通过空间注意力的方式来进行抑制
class Boundary_Align_Moudle(nn.Module):

    def __init__(self):
        super(Boundary_Align_Moudle,self).__init__()
        self.convout = nn.Conv2d(2,1,kernel_size=1)

    def forward(self,Boundary,Regular):
        Boundary_in_channel = Boundary.size(dim=1)
        St_in = nn.Conv2d(Boundary_in_channel,1,kernel_size=1).cuda()(Boundary) #将输入进来的形状流(B,C,H,W)融合为(B,1,H,W)
        Rt_in = Regular

        x = torch.cat((St_in,Rt_in),dim=1)
        ave_out = torch.mean(x,dim=1,keepdim=True)
        max_out,_ = torch.max(x,dim=1,keepdim=True)
        weight = self.convout(torch.cat((ave_out,max_out),dim=1))
        weight = torch.sigmoid(weight)

        out = St_in*weight + St_in
        return out

class Boundary_seg(nn.Module):
    def __init__(self):
        super(Boundary_seg,self).__init__()
        self.Fconv1 = nn.Conv2d(64,1,1)
        self.Fconv2 = nn.Conv2d(128,1,1)
        self.Fconv3 = nn.Conv2d(256,1,1)
        self.Fconv4 = nn.Conv2d(512,1,1)
        self.Fconv5 = nn.Conv2d(512,1,1)

        #边界对齐模块
        self.BAM = Boundary_Align_Moudle()

        #未使用边界对齐模块时的ResConv和OutConv
        '''
        self.conv1 = ResConv(1, 1)
        self.conv2 = ResConv(2, 2)
        self.conv3 = ResConv(3, 3)
        self.conv4 = ResConv(4, 4)
        self.conv5 = ResConv(5, 5)
        self.outconv = nn.Conv2d(5, 1, kernel_size=1)
        '''

        # 使用边界对齐模块时的ResConv和OutConv
        self.conv1 = ResConv(1, 1)
        self.conv2 = ResConv(2, 2)
        self.conv3 = ResConv(3, 3)
        self.conv4 = ResConv(4, 4)
        self.conv5 = ResConv(5, 5)
        self.outconv = nn.Conv2d(5, 1, kernel_size=1)
    #可以试着在这里应用denseblock，因为边界信息难以提取，需要丰富的上下文信息
    def forward(self,d1,d2,d3,d4,d5):
        #method3:采用简单的卷积和残差连接操作
        '''
        d1 = self.Fconv1(d1)
        d1 = self.conv1(d1)+d1

        d2 = self.Fconv2(d2)
        d2 = _upsample_like(d2,d1)
        d2 = torch.cat((d1,d2),dim=1)
        d2 = self.conv2(d2)+d2

        d3 = self.Fconv3(d3)
        d3 = _upsample_like(d3, d1)
        d3 = torch.cat((d2, d3), dim=1)
        d3 = self.conv3(d3)+d3

        d4 = self.Fconv4(d4)
        d4 = _upsample_like(d4,d1)
        d4 = torch.cat((d3,d4),dim=1)
        d4 = self.conv4(d4)+d4

        d5 = self.Fconv5(d5)
        d5 = _upsample_like(d5,d1)
        d5 = torch.cat((d4,d5),dim=1)
        d5 = self.conv5(d5)+d5

        out = self.outconv(d5)

        return out
        '''

        #method4:引入边界对齐模块
        d1 = self.conv1(self.Fconv1(d1))#1*1conv+ 3*3resconv

        d2 = self.Fconv2(d2)
        d2 = _upsample_like(d2,d1)
        d2 = self.BAM(d1,d2)
        d2 = torch.cat((d1,d2),dim=1)
        d2 = self.conv2(d2)

        d3 = self.Fconv3(d3)
        d3 = _upsample_like(d3, d1)
        d3 = self.BAM(d2,d3)
        d3 = torch.cat((d2, d3), dim=1)
        d3 = self.conv3(d3)

        d4 = self.Fconv4(d4)
        d4 = _upsample_like(d4, d1)
        d4 = self.BAM(d3, d4)
        d4 = torch.cat((d3, d4), dim=1)
        d4= self.conv4(d4)

        d5 = self.Fconv5(d5)
        d5 = _upsample_like(d5, d1)
        d5 = self.BAM(d4, d5)
        d5 = torch.cat((d4, d5), dim=1)
        d5 = self.conv5(d5)

        out = self.outconv(d5)

        return out

#用这个loss时，反向传导几轮后会导致梯度爆炸！------->并不是loss的问题，而是GT没有归一化！！！！！！
class BoundaryLoss(nn.Module):
    def __init__(self, beta=2):
        super(BoundaryLoss, self).__init__()
        self.beta = beta
        self.init_sobel_kernels()

    def forward(self, pred_mask, true_mask):
        assert pred_mask.size() == true_mask.size(), "Size of prediction and ground truth masks must be the same."

        # 将参数移到GPU上
        self.to_device()

        # 计算掩码的边缘
        pred_edge = self.compute_edge(pred_mask)
        true_edge = self.compute_edge(true_mask)

        # 计算二元交叉熵损失
        bce_loss = F.binary_cross_entropy_with_logits(pred_mask, true_mask, reduction='mean')

        # 计算边界损失
        boundary_loss = F.binary_cross_entropy_with_logits(pred_edge, true_edge, reduction='mean')

        # 最终损失为二元交叉熵损失加上边界损失
        total_loss = bce_loss + self.beta * boundary_loss

        return total_loss

    def compute_edge(self, mask):
        # 使用Sobel滤波器计算梯度
        gradient_x = F.conv2d(mask, self.sobel_kernel_x, padding=1)
        gradient_y = F.conv2d(mask, self.sobel_kernel_y, padding=1)

        # 计算梯度幅值
        gradient_magnitude = torch.sqrt(gradient_x ** 2 + gradient_y ** 2)

        # 将梯度幅值映射到0-1范围
        edge = torch.sigmoid(gradient_magnitude)

        return edge

    def init_sobel_kernels(self):
        sobel_x = torch.FloatTensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]])
        sobel_y = torch.FloatTensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])

        # 扩展为4维张量
        sobel_x = sobel_x.unsqueeze(0).unsqueeze(0)
        sobel_y = sobel_y.unsqueeze(0).unsqueeze(0)

        # 转为可训练参数
        self.sobel_kernel_x = nn.Parameter(data=sobel_x.to(self.device), requires_grad=False)
        self.sobel_kernel_y = nn.Parameter(data=sobel_y.to(self.device), requires_grad=False)

    def to_device(self):
        # 将模型参数移到GPU上
        self.sobel_kernel_x = self.sobel_kernel_x.to(self.device)
        self.sobel_kernel_y = self.sobel_kernel_y.to(self.device)

    @property
    def device(self):
        # 获取模型所在的设备
        return torch.cuda.current_device()

def dice_loss(predicted, target, smooth=1e-5):
    intersection = torch.sum(predicted * target)
    union = torch.sum(predicted) + torch.sum(target) + smooth
    dice_coefficient = (2.0 * intersection + smooth) / union
    dice_loss = 1.0 - dice_coefficient
    return dice_loss