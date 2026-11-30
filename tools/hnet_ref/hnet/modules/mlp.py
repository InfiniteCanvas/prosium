# Base code imported from
# https://github.com/state-spaces/mamba
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # PATCHED (prosium): flash-attn does not build on aarch64 + CUDA 13 + sm_121a.
    from flash_attn.ops.activations import swiglu
except ImportError:
    def swiglu(gate, x):
        # flash_attn's swiglu(gate, x) == x * silu(gate)
        return x * torch.nn.functional.silu(gate)


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model,
        d_intermediate=None,
        bias=False,
        multiple_of=128,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        d_intermediate = (
            d_intermediate if d_intermediate is not None else int(8 * d_model / 3)
        )
        d_intermediate = (d_intermediate + multiple_of - 1) // multiple_of * multiple_of
        self.fc1 = nn.Linear(d_model, 2 * d_intermediate, bias=bias, **factory_kwargs)
        self.fc2 = nn.Linear(d_intermediate, d_model, bias=bias, **factory_kwargs)

    def forward(self, x):
        y = self.fc1(x)
        y, gate = y.chunk(2, dim=-1)
        y = swiglu(gate, y)
        y = self.fc2(y)
        return y
