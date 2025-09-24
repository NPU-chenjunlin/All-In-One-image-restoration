# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import torch
import torch.nn as nn


class MoCo(nn.Module):
    """
    MoCo (Momentum Contrast) 模型：
    包含一个 query encoder、一个 key encoder，以及一个动态队列 (queue) 用来存储负样本。
    论文: https://arxiv.org/abs/1911.05722
    """
    def __init__(self, base_encoder, dim=256, K=3*256, m=0.999, T=0.07, mlp=False):
        """
        参数说明:
        dim: 特征维度 (默认 128，这里设为 256)
        K: 队列大小 = 存储的负样本数量 (默认 65536，这里是 3*256)
        m: 动量更新系数 (key encoder 参数 = m*旧参数 + (1-m)*新参数)
        T: Softmax 温度 (影响对比学习的 sharpness)
        mlp: 是否在 encoder 后接一个 MLP projector (可选)
        """
        super(MoCo, self).__init__()

        self.K = K  # 队列长度
        self.m = m  # 动量系数
        self.T = T  # 温度系数

        # -------------------------------
        # 构建 encoders (query 和 key)
        # -------------------------------
        # encoder_q 和 encoder_k 的结构相同 (base_encoder 通常是 ResNet 或者这里的 ResEncoder)
        self.encoder_q = base_encoder()
        self.encoder_k = base_encoder()

        # 初始化: 将 encoder_k 的参数复制自 encoder_q，并且不参与梯度更新
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)  # 权重初始化
            param_k.requires_grad = False     # key encoder 只通过动量更新，而不是反向传播更新

        # -------------------------------
        # 队列: 保存一组负样本特征 (keys)
        # -------------------------------
        self.register_buffer("queue", torch.randn(dim, K))  # 随机初始化队列，大小 (dim, K)
        self.queue = nn.functional.normalize(self.queue, dim=0)  # 对每个 key 特征做归一化

        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))  # 指针，记录队列更新位置

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """
        动量更新 key encoder 的参数。
        encoder_k = m * encoder_k + (1-m) * encoder_q
        """
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        """
        队列更新: 用当前 batch 的 key 特征替换队列中的旧样本
        """
        batch_size = keys.shape[0]  # 当前 batch 大小
        ptr = int(self.queue_ptr)   # 当前指针位置
        assert self.K % batch_size == 0  # 为了简化，要求能整除

        # 将本 batch 的 keys 存到队列中 (覆盖旧值)
        self.queue[:, ptr:ptr + batch_size] = keys.transpose(0, 1)
        # 更新指针
        ptr = (ptr + batch_size) % self.K

        self.queue_ptr[0] = ptr  # 保存新指针

    @torch.no_grad()
    def _batch_shuffle_ddp(self, x):
        """
        在 DDP (多 GPU 分布式训练) 下的 batch shuffle。
        作用：打乱样本顺序，以保证 BatchNorm 计算正确。
        """
        batch_size_this = x.shape[0]
        x_gather = concat_all_gather(x)  # 收集所有 GPU 上的 batch
        batch_size_all = x_gather.shape[0]

        num_gpus = batch_size_all // batch_size_this

        # 在所有 GPU 上生成相同的随机打乱顺序
        idx_shuffle = torch.randperm(batch_size_all).cuda()
        torch.distributed.broadcast(idx_shuffle, src=0)  # 广播到所有 GPU

        # 保存反打乱的 index
        idx_unshuffle = torch.argsort(idx_shuffle)

        # 当前 GPU 的 index
        gpu_idx = torch.distributed.get_rank()
        idx_this = idx_shuffle.view(num_gpus, -1)[gpu_idx]

        return x_gather[idx_this], idx_unshuffle

    @torch.no_grad()
    def _batch_unshuffle_ddp(self, x, idx_unshuffle):
        """
        恢复 batch shuffle 前的顺序。
        """
        batch_size_this = x.shape[0]
        x_gather = concat_all_gather(x)
        batch_size_all = x_gather.shape[0]

        num_gpus = batch_size_all // batch_size_this

        gpu_idx = torch.distributed.get_rank()
        idx_this = idx_unshuffle.view(num_gpus, -1)[gpu_idx]

        return x_gather[idx_this]

    def forward(self, im_q, im_k):
        """
        MoCo 前向传播
        输入:
            im_q: query 图像 batch
            im_k: key 图像 batch
        输出:
            embedding: query encoder 输出的 embedding (非归一化)
            logits: [正样本对 + 负样本对] 的相似度
            labels: 正样本标签 (0 表示第一个位置是正样本)
            inter: 中间特征 (后续给 Restorer 用)
        """
        if self.training:
            # -------------------------------
            # 1. 计算 query 特征
            # -------------------------------
            embedding, q, inter = self.encoder_q(im_q)  # 返回 embedding 向量、projected 特征、以及中间层特征
            q = nn.functional.normalize(q, dim=1)       # L2 归一化 (batch_size, dim)

            # -------------------------------
            # 2. 计算 key 特征 (不参与梯度)
            # -------------------------------
            with torch.no_grad():
                self._momentum_update_key_encoder()  # 更新 key encoder 参数
                _, k, _ = self.encoder_k(im_k)       # 提取 key 特征
                k = nn.functional.normalize(k, dim=1)

            # -------------------------------
            # 3. 对比学习: 正负样本对
            # -------------------------------
            # 正样本相似度 (query 和对应的 key，点积) → (N, 1)
            l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
            # 负样本相似度 (query 和队列中的 keys，矩阵乘法) → (N, K)
            l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])

            # 拼接 (正样本 + 负样本) → (N, 1+K)
            logits = torch.cat([l_pos, l_neg], dim=1)

            # 温度缩放
            logits /= self.T

            # 标签: 正样本在第 0 个位置
            labels = torch.zeros(logits.shape[0], dtype=torch.long).cuda()

            # 更新队列
            self._dequeue_and_enqueue(k)

            return embedding, logits, labels, inter
        else:
            # 测试/推理时: 只用 query encoder
            embedding, _, inter = self.encoder_q(im_q)
            return embedding, inter


# -------------------------------
# 工具函数: all_gather
# -------------------------------
@torch.no_grad()
def concat_all_gather(tensor):
    """
    在分布式训练中，从所有 GPU 收集 tensor，并拼接。
    注意: all_gather 没有梯度。
    """
    tensors_gather = [torch.ones_like(tensor)
        for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output