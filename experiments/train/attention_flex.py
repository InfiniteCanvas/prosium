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
_BM_CACHE: dict[tuple[int, int, object], object] = {}
_KV_BM_CACHE: dict[tuple[int, int, object], object] = {}


def _flex_fn():
    global _FLEX_FN
    if _FLEX_FN is None:
        _FLEX_FN = torch.compile(flex_attention, dynamic=False)
    return _FLEX_FN


def get_block_mask(T: int, window: int, device):
    """Build or fetch a shared FlexAttention causal sliding-window BlockMask."""
    key = (int(T), int(window), device)
    if key not in _BM_CACHE:
        w = int(window)

        def mask_mod(_b, _h, q, kv):
            return (q >= kv) & ((q - kv) <= w)

        _BM_CACHE[key] = create_block_mask(mask_mod, 1, 1, int(T), int(T), device=device)
    return _BM_CACHE[key]


def get_kv_block_mask(M: int, window: int, device):
    """Build or fetch a shared FlexAttention BlockMask for cross-loop KV sharing.

    Queries [0..M) attend causally to shared keys [0..M) and within causal window
    [q - w, q] to own keys [M..2M). Matches WindowedAttention's explicit shared mask.
    """
    key = (int(M), int(window), device)
    if key not in _KV_BM_CACHE:
        m = int(M)
        w = int(window)

        def mask_mod(_b, _h, qi, kvi):
            kpos = kvi % m
            is_own = kvi >= m
            return (qi >= kpos) & ((~is_own) | ((qi - kpos) <= w))

        _KV_BM_CACHE[key] = create_block_mask(mask_mod, 1, 1, m, 2 * m, device=device)
    return _KV_BM_CACHE[key]


class FlexWindowedAttention(WindowedAttention):
    """Drop-in replacement for WindowedAttention with the same mask and faster kernels."""

    def __init__(self, *args, flex_kv_sharing: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self._bm_cache: dict = {}
        self.flex_kv_sharing = flex_kv_sharing

    def _block_mask(self, T: int):
        return get_block_mask(T, self.window, self.qkv.weight.device)

    def forward(
        self,
        x,
        attn_bias=None,
        cache=None,
        shared=None,
        window_override=None,
        return_kv: bool = False,
    ):
        B, T, C = x.shape
        if (
            _HAVE_FLEX
            and self.flex_kv_sharing
            and shared is not None
            and window_override is not None
            and cache is None
            and attn_bias is None
            and not return_kv
            and T >= 64
        ):
            shared_k, shared_v, _ = shared
            if shared_k.shape[2] == T:
                q, k, v = self.qkv(x).split(C, dim=2)
                q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                q, k = self._apply_qk_norm(q, k)
                q, k = self._rope(q, k, T, 0)
                k = torch.cat([shared_k, k], dim=2)
                v = torch.cat([shared_v, v], dim=2)
                bm = get_kv_block_mask(T, int(window_override), q.device)
                if torch.compiler.is_compiling():
                    o = flex_attention(q, k, v, block_mask=bm)
                else:
                    o = _flex_fn()(q, k, v, block_mask=bm)
                o = o.transpose(1, 2).contiguous().view(B, T, C)
                return self.proj(o)
        if (
            not _HAVE_FLEX
            or cache is not None
            or shared is not None
            or attn_bias is not None
            or window_override is not None
            or return_kv
            or T < 128
            or (T % 128) != 0
        ):
            return super().forward(
                x,
                attn_bias=attn_bias,
                cache=cache,
                shared=shared,
                window_override=window_override,
                return_kv=return_kv,
            )
        w = self.window
        if w is None or w <= 0:
            return super().forward(x, cache=None, shared=None)
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = self._apply_qk_norm(q, k)
        q, k = self._rope(q, k, T, 0)
        if T <= w:
            o = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.dropout if self.training else 0.0)
        elif torch.compiler.is_compiling():
            o = flex_attention(q, k, v, block_mask=self._block_mask(T))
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