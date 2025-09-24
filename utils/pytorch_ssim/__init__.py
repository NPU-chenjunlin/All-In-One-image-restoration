import torch
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
from math import exp


# ======================================
# 1. 创建高斯滤波器
# ======================================

# 生成 1D 高斯核 (Matlab风格)
def gaussian(window_size, sigma):    
    # 根据高斯公式计算 1D kernel
    gauss = torch.Tensor([exp(-(x - window_size//2)**2 / float(2*sigma**2)) for x in range(window_size)])
    # 归一化，使权重和为 1
    return gauss / gauss.sum()


# 生成 2D 高斯窗口 (Matlab风格)
def create_window(window_size, channel):
    # 先生成 1D 高斯核，并扩展成列向量 (window_size x 1)
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    # 通过矩阵乘法得到 2D 高斯核 (window_size x window_size)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    # 扩展到指定的通道数，每个通道都用相同的 2D kernel
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


# ======================================
# 2. SSIM 计算核心函数
# ======================================

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    # 用高斯窗口卷积计算局部均值 μ1, μ2
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)

    # 均值平方 μ^2
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    # μ1 * μ2
    mu1_mu2 = mu1 * mu2

    # 方差 σ^2 = E[x^2] - μ^2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size//2, groups=channel) - mu2_sq
    # 协方差 σ12 = E[x1*x2] - μ1*μ2
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size//2, groups=channel) - mu1_mu2

    # SSIM 中的稳定常数，避免分母为零
    C1 = 0.01**2
    C2 = 0.03**2

    # SSIM 公式 (逐像素)
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    # 返回平均 SSIM 或逐通道结果
    if size_average:
        return ssim_map.mean()  # 所有像素取平均，得到一个标量
    else:
        # 分别对 C/H/W 求平均，得到 N 个样本的均值 (N,)
        return ssim_map.mean(1).mean(1).mean(1)


# ======================================
# 3. 面向对象封装 (可当作 loss 使用)
# ======================================

class SSIM(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True):
        super(SSIM, self).__init__()
        self.window_size = window_size      # 高斯窗口大小
        self.size_average = size_average    # 是否对结果取平均
        self.channel = 1                    # 默认单通道
        # 初始化一个 1 通道的高斯窗口
        self.window = create_window(window_size, self.channel)

    def forward(self, img1, img2):
        # 获取输入图像的通道数
        (_, channel, _, _) = img1.size()

        # 如果缓存的窗口能直接复用（通道数 & 数据类型一致）
        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            # 否则重新生成适配当前通道数的高斯窗口
            window = create_window(self.window_size, channel)
            
            # 如果输入在 GPU 上，把窗口也放到对应的 GPU
            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)  # 保证数据类型一致
            
            # 更新缓存
            self.window = window
            self.channel = channel

        # 调用 _ssim 计算最终 SSIM
        return _ssim(img1, img2, window, self.window_size, channel, self.size_average)


# ======================================
# 4. 函数接口 (非 OOP 用法)
# ======================================

def ssim(img1, img2, window_size=11, size_average=True):
    (_, channel, _, _) = img1.size()
    # 生成对应通道的高斯窗口
    window = create_window(window_size, channel)
    
    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)
    
    # 调用核心函数计算 SSIM
    return _ssim(img1, img2, window, window_size, channel, size_average)