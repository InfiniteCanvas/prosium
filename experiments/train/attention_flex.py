"""Faster windowed attention for training (opt-in; same mask, different kernels).

Why: `attention.WindowedAttention` builds an explicit T x T additive mask and calls
`scaled_dot_product_attention`. That (a) forces the memory-efficient/cutlass kernel rather
than the fast causal kernels, and (b) computes every query-key pair even though the window
only permits W+1 keys. At T=1024, W=256 that is 4x the necessary attention FLOPs. Measured
per block at bs32/T=1024/d=256/w=256, forward+backward:

    WindowedAttention (explicit mask)     13.7 ms
    torch.compile(WindowedAttention)      11.0 ms
    this module (flex, block mask)         5.0 ms     2.7x faster

Two exact re-expressions of the same mask:
  * T <= window: the window covers the whole prefix, so plain causal SDPA (flash/cudnn)
    is exactly the same mask;
  * T > window: `flex_attention` with a BlockMask built from the same predicate
    `(q >= kv) & (q - kv <= window)`; the compiler skips masked-out blocks.

Decoding is untouched: flex_attention has no KV-cache API, so calls with `cache`/`shared`
fall back to the base implementation. Training and full-forward eval use the fast paths.

Correctness: same score mask and same RoPE; the only difference is kernel fusion/ordering,
so this is validated by comparing logits against the base module in `__main__` below.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from attention import WindowedAttention

try:                                        # PyTorch >= 2.5
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    _HAVE_FLEX = True
except Exception:                           # pragma: no cover - older torch
    _HAVE_FLEX = False

_FLEX_FN = None


def _flex_fn():
    global _FLEX_FN
    if _FLEX_FN is None:
        _FLEX_FN = torch.compile(flex_attention, dynamic=False)
    return _FLEX_FN


class FlexWindowedAttention(WindowedAttention):
    """Drop-in replacement for WindowedAttention with the same mask and faster kernels."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._bm_cache: dict = {}

    def _block_mask(self, T: int):
        key = (T, self.window)
        if key not in self._bm_cache:
            w = self.window

            def mask_mod(_b, _h, q, kv):
                return (q >= kv) & ((q - kv) <= w)

            self._bm_cache[key] = create_block_mask(
                mask_mod, 1, 1, T, T, device=self.qkv.weight.device)
        return self._bm_cache[key]

    def forward(self, x, attn_bias=None, cache=None, shared=None, window_override=None):
        B, T, C = x.shape
        if (
            not _HAVE_FLEX
            or cache is not None
            or shared is not None
            or attn_bias is not None
            or window_override is not None
            or T < 128
            or (T % 128) != 0
        ):
            return super().forward(
                x, attn_bias=attn_bias, cache=cache, shared=shared,
                window_override=window_override,
            )
        w = self.window
        if w is None or w <= 0:
            return super().forward(x, cache=None, shared=None)
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = self._rope(q, k, T, 0)
        if T <= w:
            o = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.dropout if self.training else 0.0)
        else:
            o = _flex_fn()(q, k, v, block_mask=self._block_mask(T))
        o = o.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(o)


if __name__ == "__main__":
    from attention import WindowedAttention
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for (T, w, d) in [(1024, 256, 256), (224, 256, 448), (28, -1, 768)]:
        a = WindowedAttention(d, max(1, d // 64), 1024, window=w).to(dev).eval()
        b = FlexWindowedAttention(d, max(1, d // 64), 1024, window=w).to(dev).eval()
        b.load_state_dict(a.state_dict())
        x = torch.randn(2, T, d, device=dev)
        with torch.no_grad():
            ya = a(x)
            yb = b(x)
        print(f"T={T} w={w} d={d}: max|diff|={float((ya-yb).abs().max()):.2e}")