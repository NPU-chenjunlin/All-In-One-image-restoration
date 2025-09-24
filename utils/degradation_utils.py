import torch
from torchvision.transforms import ToPILImage, Compose, RandomCrop, ToTensor, Grayscale

from PIL import Image
import random
import numpy as np

from utils.image_utils import crop_img


class Degradation(object):
    def __init__(self, args):
        super(Degradation, self).__init__()
        self.args = args
        self.toTensor = ToTensor()  # 将 numpy/PIL 图像转为 Tensor 的工具
        self.crop_transform = Compose([  # 定义裁剪操作
            ToPILImage(),                # 转为 PIL 图像
            RandomCrop(args.patch_size), # 随机裁剪 patch
        ])

    def _add_gaussian_noise(self, clean_patch, sigma):
        """
        给干净图像 patch 添加高斯噪声
        参数:
            clean_patch: numpy array 格式的干净图像 (H, W, C)，像素范围 [0,255]
            sigma: 高斯噪声的标准差
        返回:
            noisy_patch: 加噪后的图像
            clean_patch: 原始干净图像 (未修改)
        """
        # 生成与 clean_patch 同形状的随机高斯噪声
        noise = np.random.randn(*clean_patch.shape)

        # 将噪声加到干净图像上，并截断到 [0,255]，保证是有效像素值
        noisy_patch = np.clip(clean_patch + noise * sigma, 0, 255).astype(np.uint8)

        return noisy_patch, clean_patch

    def _degrade_by_type(self, clean_patch, degrade_type):
        """
        根据 degrade_type 确定退化方式（这里是不同强度的高斯噪声）
        degrade_type:
            0 -> sigma=15
            1 -> sigma=25
            2 -> sigma=50
        """
        if degrade_type == 0:
            degraded_patch, clean_patch = self._add_gaussian_noise(clean_patch, sigma=15)
        elif degrade_type == 1:
            degraded_patch, clean_patch = self._add_gaussian_noise(clean_patch, sigma=25)
        elif degrade_type == 2:
            degraded_patch, clean_patch = self._add_gaussian_noise(clean_patch, sigma=50)

        return degraded_patch, clean_patch

    def degrade(self, clean_patch_1, clean_patch_2, degrade_type=None):
        """
        对两个干净 patch 进行退化（添加噪声）
        参数:
            clean_patch_1, clean_patch_2: numpy 格式的干净图像
            degrade_type: 退化方式，如果为 None，则随机选择
        返回:
            degrad_patch_1, degrad_patch_2: 加噪后的图像
        """
        if degrade_type == None:  # 如果没指定退化方式，则随机选一个
            degrade_type = random.randint(0, 3)
        else:
            degrade_type = degrade_type

        degrad_patch_1, _ = self._degrade_by_type(clean_patch_1, degrade_type)
        degrad_patch_2, _ = self._degrade_by_type(clean_patch_2, degrade_type)

        return degrad_patch_1, degrad_patch_2