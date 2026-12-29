"""Focal loss đa lớp có trọng số lớp. Tham khảo Lin et al. (2017)."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class WeightedFocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma phải hữu hạn và không âm")
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits, target):
        # Dùng log-softmax float32 để ổn định với mixed precision.
        log_pt = F.log_softmax(logits.float(), dim=1).gather(1, target[:, None]).squeeze(1)
        pt = log_pt.exp()
        weights = torch.ones_like(log_pt) if self.weight is None else self.weight[target]
        loss = -weights * (1 - pt).pow(self.gamma) * log_pt
        return loss.sum() / weights.sum().clamp_min(1e-12)


class BinaryFocalLoss(nn.Module):
    """BCE độc lập từng nhãn, giảm ảnh hưởng tương đối của dự đoán dễ."""
    def __init__(self, pos_weight=None, gamma=2.0):
        super().__init__()
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma phải hữu hạn và không âm")
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, logits, target):
        x, y = logits.float(), target.float()
        bce = F.binary_cross_entropy_with_logits(x, y, pos_weight=self.pos_weight, reduction="none")
        # Xác suất đúng với cả nhãn có mặt và nhãn vắng mặt.
        pt = torch.sigmoid(x * (2*y - 1))
        return (bce * (1-pt).pow(self.gamma)).mean()
