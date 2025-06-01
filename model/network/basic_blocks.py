import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F

class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, **kwargs):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=False, **kwargs)

    def forward(self, x):
        x = self.conv(x)
        return F.leaky_relu(x, inplace=True)


class SetBlock(nn.Module):
    def __init__(self, forward_block, pooling=False):
        super(SetBlock, self).__init__()
        self.forward_block = forward_block
        self.pooling = pooling
        if pooling:
            self.pool2d = nn.MaxPool2d(2)
    def forward(self, x):
        n, s, c, h, w = x.size()
        x = self.forward_block(x.view(-1,c,h,w))
        if self.pooling:
            x = self.pool2d(x)
        _, c, h, w = x.size()
        return x.view(n, s, c, h ,w)

class BasicConv2d2(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, **kwargs) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001)
    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        x = self.bn(x)
        return F.relu(x, inplace=True)

class SpfInceptionV2(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.branch1 = nn.Conv2d(in_channels, out_channels//4, kernel_size=1)
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels//4, kernel_size=1),
            # nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels//4, out_channels//4, kernel_size=3, padding=1),
            # nn.LeakyReLU(inplace=True)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels//4, kernel_size=1),
            # nn.LeakyReLU(inplace=True),
            # nn.Conv2d(out_channels//4, out_channels//4, kernel_size=3, padding=1, dilation=1),# 空洞卷积 
            nn.Conv2d(out_channels//4, out_channels//4, kernel_size=3, padding=1),
            # nn.LeakyReLU(inplace=True),
            # nn.Conv2d(out_channels//4, out_channels//4, kernel_size=3, padding=2, dilation=2),# 空洞卷积
            nn.Conv2d(out_channels//4, out_channels//4, kernel_size=3, padding=1)
            # nn.LeakyReLU(inplace=True)
        )
        self.branch4 = nn.Conv2d(in_channels, out_channels//4, kernel_size=1)

    def forward(self, x):
        x=torch.cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], dim=1)
        return F.leaky_relu(x, inplace=True)

class AsymmetricConv2d(nn.Module): # 不对称卷积。这有助于CL准确率的提升
    def __init__(self, in_channels, out_channels, ks):
        super().__init__()
        self.conv_h = nn.Conv2d(in_channels, out_channels, kernel_size=(1, ks), padding=(0, 1))# 水平卷积
        self.conv_v = nn.Conv2d(in_channels, out_channels, kernel_size=(ks, 1), padding=(1, 0))# 垂直卷积
    
    def forward(self, x):
        x_h = self.conv_h(x)  # 水平特征
        x_v = self.conv_v(x)  # 垂直特征
        return F.leaky_relu(x_h + x_v, inplace=True)