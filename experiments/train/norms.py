"""Normalization utilities including MiniMax M4 zero-centered RMSNorm."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm parameterized as y = rms_norm(x) * (1 + weight), weight init 0.

    MiniMax M4 / Qwen3 style zero-centered gamma lets standard AdamW weight decay
    pull gains back toward 1.0 instead of shrinking activations toward 0.0.
    """

    def __init__(self, d_model: int, eps: float = 1e-6, allow_wd: bool = True):
        super().__init__()
        self.d = int(d_model)
        self.normalized_shape = (self.d,)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(self.d))
        if allow_wd:
            self.weight._allow_weight_decay = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = F.rms_norm(x.float(), (self.d,), eps=self.eps).to(x.dtype)
        return normed * (1.0 + self.weight.to(x.dtype))


def make_rmsnorm(
    d_model: int,
    zero_centered: bool = False,
    allow_wd: bool = False,
    eps: float = 1e-6,
) -> nn.Module:
    """Construct standard nn.RMSNorm or ZeroCenteredRMSNorm."""
    if zero_centered:
        return ZeroCenteredRMSNorm(d_model, eps=eps, allow_wd=allow_wd)
    norm = nn.RMSNorm(d_model, eps=eps)
    if allow_wd:
        norm.weight._allow_weight_decay = True
    return norm
