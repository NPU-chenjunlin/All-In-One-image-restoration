import math

import torch
import torch.nn as nn
from torch.nn.modules.utils import _pair

# 从 mmcv 引入 DCNv2 的 CUDA 实现
from mmcv.ops import modulated_deform_conv2d


class DCN_layer(nn.Module):
    """
    定义一个 Modulated Deformable Convolution (DCN v2) 模块，
    在标准卷积的基础上增加了 offset 和 modulation mask，
    使得卷积采样位置可以根据输入特征和退化信息自适应调整。
    """

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1,
                 groups=1, deformable_groups=1, bias=True, extra_offset_mask=True):
        """
        参数说明:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小 (int 或 tuple)
            stride: 步长
            padding: 填充
            dilation: 膨胀卷积参数
            groups: 分组卷积参数
            deformable_groups: DCN 的分组数，用于划分 offset
            bias: 是否使用偏置
            extra_offset_mask: 是否额外预测 offset + mask (DCNv2 默认 True)
        """
        super(DCN_layer, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)   # 确保 kernel_size 是 (kH, kW) 形式
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.deformable_groups = deformable_groups
        self.with_bias = bias

        # 卷积核权重参数 (标准卷积核, 用于 DCN 卷积)
        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels // groups, *self.kernel_size)
        )

        # 是否使用 offset+mask 卷积预测模块
        self.extra_offset_mask = extra_offset_mask

        # offset + mask 预测卷积
        # 输入: 拼接的 [input_feat, inter] 特征 (通道数为 2*in_channels)
        # 输出: deformable_groups * 3 * kH * kW
        #   - 前 1/3: offset_x
        #   - 中间 1/3: offset_y
        #   - 后 1/3: modulation mask
        self.conv_offset_mask = nn.Conv2d(
            self.in_channels * 2,
            self.deformable_groups * 3 * self.kernel_size[0] * self.kernel_size[1],
            kernel_size=self.kernel_size,
            stride=_pair(self.stride),
            padding=_pair(self.padding),
            bias=True
        )

        # 偏置参数 (如果需要)
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        # 初始化 offset 卷积 (权重=0, 偏置=0)
        self.init_offset()
        # 初始化权重
        self.reset_parameters()

    def reset_parameters(self):
        """
        使用均匀分布初始化卷积核参数，
        偏置初始化为 0。
        """
        n = self.in_channels
        for k in self.kernel_size:
            n *= k
        stdv = 1. / math.sqrt(n)

        self.weight.data.uniform_(-stdv, stdv)   # 卷积核权重初始化
        if self.bias is not None:
            self.bias.data.zero_()

    def init_offset(self):
        """
        初始化 offset 卷积层的参数为 0，
        这样最开始 offset=0, mask=0.5，相当于普通卷积。
        """
        self.conv_offset_mask.weight.data.zero_()
        self.conv_offset_mask.bias.data.zero_()

    def forward(self, input_feat, inter):
        """
        前向传播

        参数:
            input_feat: 输入特征图 (B, C, H, W)
            inter: 退化特征图 (B, C, H, W)，和 input_feat 拼接生成 offset 和 mask

        返回:
            output: DCNv2 卷积后的特征图
        """

        # 拼接输入特征和退化特征 -> (B, 2*C, H, W)
        feat_degradation = torch.cat([input_feat, inter], dim=1)

        # 通过卷积预测 offset 和 mask
        out = self.conv_offset_mask(feat_degradation)

        # 按通道切分为 offset_x, offset_y, mask 三部分
        o1, o2, mask = torch.chunk(out, 3, dim=1)

        # 拼接 offset (B, 2*kH*kW*dg, H, W)
        offset = torch.cat((o1, o2), dim=1)

        # mask 经过 sigmoid 压缩到 (0,1) 区间
        mask = torch.sigmoid(mask)

        # 执行 DCNv2 卷积
        return modulated_deform_conv2d(
            input_feat.contiguous(),  # 输入特征
            offset,                   # 预测的偏移量
            mask,                     # 预测的调制系数
            self.weight,              # 卷积核权重
            self.bias,                # 偏置
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
            self.deformable_groups
        )