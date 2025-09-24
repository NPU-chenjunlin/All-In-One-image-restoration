from torch import nn

from net.encoder import CBDE   # 导入编码器模块（Contrastive-based Degradation Encoder）
from net.DGRN import DGRN     # 导入图像恢复模块（Degradation-Guided Restoration Network）


class AirNet(nn.Module):       # 定义 AirNet 主体网络，继承 nn.Module
    def __init__(self, opt):
        super(AirNet, self).__init__()

        # Restorer：图像恢复网络，用来根据退化特征恢复清晰图像
        self.R = DGRN(opt)

        # Encoder：编码器，用于学习退化表示（结合 MoCo 对比学习）
        self.E = CBDE(opt)

    def forward(self, x_query, x_key):   # 前向传播函数，输入 query 图像和 key 图像
        if self.training:                # 如果处于训练模式
            # E 编码器输出：
            # fea = 图像特征 embedding
            # logits = 对比学习用的预测结果
            # labels = 对比学习用的标签（正样本=0）
            # inter = 中间特征（用于恢复网络 R）
            fea, logits, labels, inter = self.E(x_query, x_key)

            # 恢复网络：输入原始图像 x_query 和退化特征 inter，得到恢复图像
            restored = self.R(x_query, inter)

            # 返回恢复结果 + 对比学习需要的 (logits, labels)
            return restored, logits, labels
        else:                            # 如果处于推理模式（eval）
            # E 编码器：此时不需要 key，只用 x_query 生成退化特征
            fea, inter = self.E(x_query, x_query)

            # 恢复网络：同样用 inter 辅助恢复
            restored = self.R(x_query, inter)

            # 推理只需要输出恢复后的图像
            return restored