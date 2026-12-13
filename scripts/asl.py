"""Asymmetric Loss for multi-label classification (Ridnik et al., 2021)."""

from __future__ import annotations

import torch
from torch import nn


class AsymmetricLoss(nn.Module):
    """ASL on raw logits. Summed over classes, averaged over the batch."""

    def __init__(
        self, gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05, eps: float = 1e-8
    ) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        targets = targets.float()
        p = torch.sigmoid(logits)
        p_neg = (p - self.clip).clamp(min=0) if self.clip > 0 else p  # probability shifting
        loss = targets * torch.log(p.clamp(min=self.eps)) + (1 - targets) * torch.log(
            (1 - p_neg).clamp(min=self.eps)
        )
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt = p * targets + (1 - p_neg) * (1 - targets)
            gamma = self.gamma_pos * targets + self.gamma_neg * (1 - targets)
            loss = loss * torch.pow(1 - pt, gamma)
        return -loss.sum(1).mean()
