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
