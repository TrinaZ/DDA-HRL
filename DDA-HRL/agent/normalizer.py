import numpy as np
import torch


class Normalizer:
    """状态归一化器"""

    def __init__(self, size, eps=1e-8, clip_range=5.0):
        self.size = size
        self.eps = eps
        self.clip_range = clip_range

        # 运行统计量
        self.total = np.zeros(self.size, np.float32)
        self.total_sq = np.zeros(self.size, np.float32)
        self.count = eps

        self.mean = np.zeros(self.size, np.float32)
        self.std = np.ones(self.size, np.float32)

    def update(self, x):
        """更新统计量"""
        if isinstance(x, torch.Tensor):
            x = x.cpu().numpy()

        if len(x.shape) == 1:
            x = x.reshape(1, -1)

        batch_size = x.shape[0]
        self.total += np.sum(x, axis=0)
        self.total_sq += np.sum(np.square(x), axis=0)
        self.count += batch_size

        self.mean = self.total / self.count
        self.std = np.sqrt(np.maximum(
            self.total_sq / self.count - self.mean ** 2,
            self.eps
        ))

    def normalize(self, x):
        """归一化状态"""
        if isinstance(x, torch.Tensor):
            x_np = x.cpu().numpy()
            normalized = (x_np - self.mean) / self.std
            normalized = np.clip(normalized, -self.clip_range, self.clip_range)
            return torch.from_numpy(normalized).float().to(x.device)
        else:
            normalized = (x - self.mean) / self.std
            return np.clip(normalized, -self.clip_range, self.clip_range)

    def denormalize(self, x):
        """反归一化"""
        if isinstance(x, torch.Tensor):
            x_np = x.cpu().numpy()
            denormalized = x_np * self.std + self.mean
            return torch.from_numpy(denormalized).float().to(x.device)
        else:
            return x * self.std + self.mean


class GoalNormalizer(Normalizer):
    """目标归一化器"""

    def __init__(self, size, eps=1e-8, clip_range=5.0):
        super().__init__(size, eps, clip_range)


class ActionNormalizer(Normalizer):
    """动作归一化器"""

    def __init__(self, size, action_max, eps=1e-8, clip_range=5.0):
        super().__init__(size, eps, clip_range)
        self.action_max = action_max

    def normalize(self, x):
        """归一化动作到[-1, 1]范围"""
        normalized = super().normalize(x)
        return normalized / self.action_max

    def denormalize(self, x):
        """反归一化动作到原始范围"""
        denormalized = x * self.action_max
        return super().denormalize(denormalized)