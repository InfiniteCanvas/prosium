"""Linear-attention mixers for the hybrid H-NeNeNet stacks.

The reference H-Net interleaves mixer types (e.g. `m4 [T1 m4 [T26] m4 T1] m4`, where `m`
is Mamba-2 and `T` is full attention). With `mamba_ssm` absent, fla's Mamba-2 falls back to
a naive PyTorch loop (~100x slower), but fla's own kernels for GLA and GatedDeltaNet are
fast on this GPU. These wrappers expose the same tiny interface as WindowedAttention:

    y = mixer(x, cache=None, shared=None)

so they can be dropped into `RMSBlock` in a pattern such as "GGGA" (three linear layers
per full-attention layer) without touching the rest of the model.

Measured fwd+bwd on this box, B=32: GDN 19.3/8.4/3.8 ms at (T,d) = (1024,256)/(224,448)/
(28,768); GLA 14.8/7.6/~4 ms; our windowed attention 13.7/5.6/3.6 ms (w=256/4/global).
GDN is ~1.4x the attention cost at these sizes but has better associative recall than GLA;
which one earns its compute is an experiment, so both are exposed.

Decoding: fla layers expose `past_key_values`/`use_cache` and a fused-recurrent step mode,
so a cached decoder can be written for them (constant recurrent state, no growing KV).
`incremental_v5` currently supports attention-only models; hybrid decoding is a follow-up
(see `HNetV5ByteLM.supports_incremental`).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _FLAMixer(nn.Module):
    """Wrap an fla layer that returns `(o, attn, cache)`."""

    def __init__(self):
        super().__init__()

    def _run(self, x, cache=None):
        if cache is not None:
            from fla.models.utils import Cache
            fla_cache = cache.get("fla_cache")
            if fla_cache is None:
                fla_cache = Cache()
                cache["fla_cache"] = fla_cache
            out = self.mixer(x, past_key_values=fla_cache, use_cache=True)
        else:
            out = self.mixer(x)
        return out[0] if isinstance(out, tuple) else out

    def forward(self, x, cache=None, shared=None, window_override=None, return_kv: bool = False):
        if shared is not None or return_kv:
            raise NotImplementedError(
                "hybrid linear mixers do not support cross-pass/shared KV decoding")
        return self._run(x, cache=cache)


class GatedDeltaNetMixer(_FLAMixer):
    """Gated DeltaNet (delta-rule linear attention), fla kernels.

    S_t = a_t (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T,  o_t = q_t^T S_t
    Constant-size recurrent state; better in-context recall than GLA at the same state.
    """

    def __init__(self, d_model: int, layer_idx: int | None = None):
        super().__init__()
        from fla.layers import GatedDeltaNet
        self.mixer = GatedDeltaNet(
            hidden_size=d_model, head_dim=64, num_heads=max(1, d_model // 64),
            expand_v=2, layer_idx=layer_idx)


class GLAMixer(_FLAMixer):
    """Gated Linear Attention, fla kernels.

    S_t = diag(a_t) S_{t-1} + k_t v_t^T,  o_t = q_t^T S_t
    Cheaper than GDN; weaker exact recall, so it is paired with a full-attention layer.
    """

    def __init__(self, d_model: int, layer_idx: int | None = None):
        super().__init__()
        from fla.layers import GatedLinearAttention
        self.mixer = GatedLinearAttention(
            hidden_size=d_model, num_heads=max(1, d_model // 64),
            expand_k=0.5, expand_v=1.0, use_short_conv=True, layer_idx=layer_idx)


class Mamba2Mixer(_FLAMixer):
    """Mamba-2 SSD linear mixer (requires mamba_ssm CUDA/Triton SSD kernels)."""

    def __init__(self, d_model: int, layer_idx: int | None = None):
        super().__init__()
        from fla.layers import mamba2 as _m2
        if not (
            _m2.is_fast_path_available
            and _m2.mamba_chunk_scan_combined is not None
            and _m2.mamba_split_conv1d_scan_combined is not None
            and _m2.causal_conv1d_fn is not None
        ):
            raise RuntimeError(
                "Mamba2 fast-path CUDA/Triton SSD kernel unavailable "
                "(mamba_ssm or causal_conv1d missing); refusing naive PyTorch fallback"
            )
        self.mixer = _m2.Mamba2(
            hidden_size=d_model, head_dim=64, expand=2, state_size=64,
            n_groups=1, conv_kernel=4, chunk_size=64, rmsnorm=True,
            layer_idx=layer_idx, backend="cuda",
        )


def make_linear_mixer(kind: str, d_model: int, layer_idx: int | None = None):
    if kind == "gdn":
        return GatedDeltaNetMixer(d_model, layer_idx)
    if kind == "gla":
        return GLAMixer(d_model, layer_idx)
    if kind == "mamba2":
        return Mamba2Mixer(d_model, layer_idx)
    raise ValueError(f"unknown linear mixer {kind!r}")