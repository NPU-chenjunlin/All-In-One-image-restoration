import torch.nn as nn
from .deform_conv import DCN_layer   # 导入可变形卷积层（Deformable Convolution），用于建模空间自适应的卷积操作


# ====== 基础卷积封装 ======
def default_conv(in_channels, out_channels, kernel_size, bias=True):
    # 定义一个普通卷积，padding 自动设置成 "same"
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=(kernel_size // 2), bias=bias)


# ====== Degradation Guided Module (退化引导模块) ======
class DGM(nn.Module):
    def __init__(self, channels_in, channels_out, kernel_size):
        super(DGM, self).__init__()
        self.channels_out = channels_out
        self.channels_in = channels_in
        self.kernel_size = kernel_size

        # DCN：可变形卷积，能够根据退化特征调整卷积采样位置
        self.dcn = DCN_layer(self.channels_in, self.channels_out, kernel_size,
                             padding=(kernel_size - 1) // 2, bias=False)
        # SFT：Spatial Feature Transform，基于退化特征生成自适应缩放 gamma 和偏移 beta
        self.sft = SFT_layer(self.channels_in, self.channels_out)

        self.relu = nn.LeakyReLU(0.1, True)

    def forward(self, x, inter):
        '''
        :param x: feature map（恢复特征）: [B, C, H, W]
        :param inter: degradation map（退化特征图）: [B, C, H, W]
        '''
        dcn_out = self.dcn(x, inter)   # 使用 DCN 融合退化信息
        sft_out = self.sft(x, inter)   # 使用 SFT 融合退化信息
        out = dcn_out + sft_out        # 两种方式结合
        out = x + out                  # 残差连接，稳定训练

        return out


# ====== Spatial Feature Transform (SFT 层) ======
class SFT_layer(nn.Module):
    def __init__(self, channels_in, channels_out):
        super(SFT_layer, self).__init__()
        # 用退化特征生成 gamma (缩放因子)
        self.conv_gamma = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 1, 1, 0, bias=False),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(channels_out, channels_out, 1, 1, 0, bias=False),
        )
        # 用退化特征生成 beta (偏移量)
        self.conv_beta = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 1, 1, 0, bias=False),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(channels_out, channels_out, 1, 1, 0, bias=False),
        )

    def forward(self, x, inter):
        '''
        :param x: 当前输入特征 (恢复分支): [B, C, H, W]
        :param inter: 退化特征 (来自 Encoder): [B, C, H, W]
        '''
        gamma = self.conv_gamma(inter)   # 缩放系数
        beta = self.conv_beta(inter)     # 偏移量

        return x * gamma + beta          # SFT: 特征调制


# ====== Degradation Guided Block (退化引导块) ======
class DGB(nn.Module):
    def __init__(self, conv, n_feat, kernel_size):
        super(DGB, self).__init__()
        # 两个退化引导模块（DGM）
        self.dgm1 = DGM(n_feat, n_feat, kernel_size)
        self.dgm2 = DGM(n_feat, n_feat, kernel_size)
        # 两个普通卷积
        self.conv1 = conv(n_feat, n_feat, kernel_size)
        self.conv2 = conv(n_feat, n_feat, kernel_size)

        self.relu = nn.LeakyReLU(0.1, True)

    def forward(self, x, inter):
        '''
        :param x: feature map（恢复特征）: [B, C, H, W]
        :param inter: degradation representation（退化特征图）: [B, C, H, W]
        '''
        out = self.relu(self.dgm1(x, inter))     # 融合退化特征
        out = self.relu(self.conv1(out))         # 普通卷积处理
        out = self.relu(self.dgm2(out, inter))   # 再次融合退化特征
        out = self.conv2(out) + x                # 残差连接

        return out


# ====== Degradation Guided Group (退化引导组) ======
class DGG(nn.Module):
    def __init__(self, conv, n_feat, kernel_size, n_blocks):
        super(DGG, self).__init__()
        self.n_blocks = n_blocks
        # 一组退化引导块 (多个 DGB 级联)
        modules_body = [
            DGB(conv, n_feat, kernel_size) for _ in range(n_blocks)
        ]
        # 最后再加一个卷积
        modules_body.append(conv(n_feat, n_feat, kernel_size))

        self.body = nn.Sequential(*modules_body)

    def forward(self, x, inter):
        '''
        :param x: feature map: [B, C, H, W]
        :param inter: degradation representation: [B, C, H, W]
        '''
        res = x
        # 逐个 DGB 处理，传入退化特征
        for i in range(self.n_blocks):
            res = self.body[i](res, inter)
        res = self.body[-1](res)   # 最后一个卷积
        res = res + x              # 残差连接

        return res


# ====== DGRN: Degradation-Guided Restoration Network ======
class DGRN(nn.Module):
    def __init__(self, opt, conv=default_conv):
        super(DGRN, self).__init__()

        self.n_groups = 5    # DGG 组的个数
        n_blocks = 5         # 每个组内 DGB 数量
        n_feats = 64         # 特征通道数
        kernel_size = 3      # 卷积核大小

        # head 模块：输入 RGB 图像 (3 通道) → 特征 (64 通道)
        modules_head = [conv(3, n_feats, kernel_size)]
        self.head = nn.Sequential(*modules_head)

        # body 模块：多个 DGG 堆叠
        modules_body = [
            DGG(default_conv, n_feats, kernel_size, n_blocks) for _ in range(self.n_groups)
        ]
        # body 末尾再接一个卷积
        modules_body.append(conv(n_feats, n_feats, kernel_size))
        self.body = nn.Sequential(*modules_body)

        # tail 模块：特征 (64 通道) → 输出 RGB 图像 (3 通道)
        modules_tail = [conv(n_feats, 3, kernel_size)]
        self.tail = nn.Sequential(*modules_tail)

    def forward(self, x, inter):
        # head: 提取初始特征
        x = self.head(x)

        # body: 融合退化特征，逐组处理
        res = x
        for i in range(self.n_groups):
            res = self.body[i](res, inter)   # 每组 DGG 需要传入 inter
        res = self.body[-1](res)             # 最后一个卷积
        res = res + x                        # 残差连接

        # tail: 输出恢复后的 RGB 图像
        x = self.tail(res)

        return x