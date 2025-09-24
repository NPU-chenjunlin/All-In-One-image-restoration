from torch import nn
from net.moco import MoCo

# -------------------------
# 基本残差块（用于 ResEncoder 的骨干）
# -------------------------
class ResBlock(nn.Module):
    def __init__(self, in_feat, out_feat, stride=1):
        super(ResBlock, self).__init__()
        # backbone 主分支：Conv -> BN -> LeakyReLU -> Conv -> BN
        # 作用：提取特征并做非线性变换
        self.backbone = nn.Sequential(
            # 3x3 卷积，可能下采样（stride），padding=1 保持感受野中心对齐
            nn.Conv2d(in_feat, out_feat, kernel_size=3, stride=stride, padding=1, bias=False),
            # 批标准化，稳定训练
            nn.BatchNorm2d(out_feat),
            # 激活：LeakyReLU，负斜率 0.1
            nn.LeakyReLU(0.1, True),
            # 第二个 3x3 卷积，保持通道数 out_feat
            nn.Conv2d(out_feat, out_feat, kernel_size=3, padding=1, bias=False),
            # 批标准化
            nn.BatchNorm2d(out_feat),
        )
        # shortcut 分支：1x1 卷积（用于匹配通道数/下采样），再接 BN
        # 作用：残差连接，保证主分支和 shortcut 可以相加（shape 对齐）
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_feat, out_feat, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_feat)
        )

    def forward(self, x):
        # forward：主分支输出 + shortcut 输出，再过一次 LeakyReLU
        # 如果 stride>1，shortcut 的 1x1 conv 会下采样以对齐 spatial 大小
        # 输入 x shape: (B, in_feat, H, W)
        # backbone(x) shape: (B, out_feat, H_out, W_out)
        # shortcut(x) shape: (B, out_feat, H_out, W_out)
        return nn.LeakyReLU(0.1, True)(self.backbone(x) + self.shortcut(x))


# -------------------------
# ResEncoder：退化表征的 backbone
# -------------------------
class ResEncoder(nn.Module):
    def __init__(self):
        super(ResEncoder, self).__init__()

        # E_pre：初始卷积模块，输入 RGB 图像 (B,3,H,W)
        # 输出 inter：一个带有空间维度的特征图 (B,64,H,W)
        # 作用：保留局部/空间信息，该 inter 将被送入恢复网络（DGRN）作为退化引导
        self.E_pre = ResBlock(in_feat=3, out_feat=64, stride=1)

        # E：进一步下采样并提取全局特征
        # 两个 ResBlock，每个 stride=2 会把空间尺寸减半
        # 最后 AdaptiveAvgPool2d(1) 将 (B,256,H',W') -> (B,256,1,1)
        # 通过 squeeze 得到向量 fea: (B,256)
        self.E = nn.Sequential(
            ResBlock(in_feat=64, out_feat=128, stride=2),  # 下采样 1 次
            ResBlock(in_feat=128, out_feat=256, stride=2), # 下采样 2 次（总体缩小 4 倍）
            nn.AdaptiveAvgPool2d(1)                        # 池化到 1x1 空间 -> 全局特征
        )

        # mlp：投影头（projection head），把全局特征映射到对比学习使用的 embedding 空间
        # 输入 fea (B,256) -> Linear -> LeakyReLU -> Linear -> out (B,256)
        # 这个 out 通常被当作 MoCo 中用于计算相似度的向量 q/k（再被 normalize）
        self.mlp = nn.Sequential(
            nn.Linear(256, 256),
            nn.LeakyReLU(0.1, True),
            nn.Linear(256, 256),
        )

    def forward(self, x):
        """
        前向流程：
        - x: 输入退化图像，shape (B, 3, H, W)
        返回：
        - fea: 全局特征向量，shape (B, 256) （来自 AdaptiveAvgPool2d）
        - out: mlp 投影后用于对比学习的 embedding，shape (B, 256)
        - inter: 中间特征图（带空间信息），shape (B, 64, H, W) -> 用于 DGRN 引导
        """
        # inter: 经过 E_pre（保留空间结构），shape (B,64,H,W)
        inter = self.E_pre(x)

        # fea: 进一步经过 E（包含下采样与全局池化），先得到 (B,256,1,1)
        # squeeze(-1).squeeze(-1) 将最后两个空间维去掉 -> (B,256)
        fea = self.E(inter).squeeze(-1).squeeze(-1)

        # out: 将全局特征 fea 映射到对比学习的 embedding 空间（projection head）
        # out shape: (B,256)
        out = self.mlp(fea)

        # 返回三项：全局特征 fea（可作监控）、投影 out（对比学习用），以及 inter（恢复用）
        return fea, out, inter


# -------------------------
# CBDE：Contrastive-Based Degradation Encoder（对比学习封装）
# -------------------------
class CBDE(nn.Module):
    def __init__(self, opt):
        super(CBDE, self).__init__()

        # dim：embedding 的维度（与 ResEncoder.mlp 的输出维度一致）
        dim = 256

        # 用 MoCo 封装 ResEncoder 使其支持对比学习（query/key encoder + 队列）
        # base_encoder=ResEncoder: 每个 encoder 返回 (fea, out, inter)
        # dim=dim: 表示投影空间维度
        # K=opt.batch_size * dim: 队列长度（负样本数量），这里设置为 batch_size * dim
        #    注意：MoCo 的 _dequeue_and_enqueue 有 assert self.K % batch_size == 0
        #    因此 K 设置为 batch_size * dim 一般能被 batch_size 整除（但会生成比较大的队列）
        self.E = MoCo(base_encoder=ResEncoder, dim=dim, K=opt.batch_size * dim)

    def forward(self, x_query, x_key):
        """
        CBDE 的前向：
        - 训练时（self.training == True）:
            调用 MoCo.forward(x_query, x_key)，其返回：
            embedding, logits, labels, inter
            其中 embedding 对应 ResEncoder 返回的 fea (B,256)
                  logits 是 MoCo 中用于 InfoNCE 的 logits (B, 1+K)
                  labels 是对应的标签 (B,)（正样本索引为 0）
                  inter 是 ResEncoder 返回的中间特征图 (B,64,H,W)
            返回 fea, logits, labels, inter 以供训练使用
        - 推理时（self.training == False）:
            调用 MoCo.forward(x_query, x_query)（这里只做特征提取，不做队列更新等训练操作）
            MoCo 的非训练分支返回 embedding, inter（两项）
            这里返回 fea, inter 供恢复网络使用
        """
        if self.training:
            # degradation-aware representation learning（训练分支）
            fea, logits, labels, inter = self.E(x_query, x_key)
            # 返回四项供训练脚本计算两个 loss（重建 loss + 对比 loss）
            return fea, logits, labels, inter
        else:
            # 非训练分支（推理/评估）：只需要特征和中间特征图
            fea, inter = self.E(x_query, x_query)
            return fea, inter