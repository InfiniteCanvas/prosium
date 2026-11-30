"""RMSNorm with flash_attn's fused-residual signature.

flash-attn's Triton RMSNorm accepts a `residual` argument and returns
(normalised(x + residual), x + residual). torch.nn.RMSNorm does not, and the
reference H-Net's blocks call it that way. This is the same maths.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))

    def forward(self, x, residual=None, prenorm=False, residual_out=None,
                residual_in_fp32=False, **kwargs):
        if residual is not None:
            x = residual + x
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        out = (xf.to(dtype) * self.weight).to(dtype)
        if prenorm:
            # flash_attn returns (normalised, residual) in the prenorm case
            return out, x
        return out
