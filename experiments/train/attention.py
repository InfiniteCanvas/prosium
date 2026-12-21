"""Causal sliding-window, FlexAttention, Shared-KV MQA, 2D patch, and MSA2 block-sparse attention."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnet_ops import make_rmsnorm

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    _HAVE_FLEX = True
except Exception:  # pragma: no cover
    flex_attention = None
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
    key = (int(T), int(window), device)
    if key not in _BM_CACHE:
        w = int(window)
        _BM_CACHE[key] = create_block_mask(
            lambda _b, _h, q, kv: (q >= kv) & ((q - kv) <= w), 1, 1, int(T), int(T), device=device
        )
    return _BM_CACHE[key]


def get_kv_block_mask(M: int, window: int, device):
    key = (int(M), int(window), device)
    if key not in _KV_BM_CACHE:
        m, w = int(M), int(window)
        def mask_mod(_b, _h, qi, kvi):
            kpos = kvi % m
            return (qi >= kpos) & ((kvi < m) | ((qi - kpos) <= w))
        _KV_BM_CACHE[key] = create_block_mask(mask_mod, 1, 1, m, 2 * m, device=device)
    return _KV_BM_CACHE[key]


class _CausalAttnBase(nn.Module):
    """Shared RoPE table, QK-Norm, KV-cache update, and masked SDPA helpers."""

    def _init_rope_and_norm(
        self, rope_dim: int, norm_dim: int, init_len: int,
        qk_norm: bool, zero_centered_norm: bool, qk_norm_wd: bool,
    ):
        self.qk_norm = bool(qk_norm)
        if self.qk_norm:
            self.q_norm = make_rmsnorm(norm_dim, zero_centered=zero_centered_norm, allow_wd=qk_norm_wd)
            self.k_norm = make_rmsnorm(norm_dim, zero_centered=zero_centered_norm, allow_wd=qk_norm_wd)
        else:
            self.q_norm = self.k_norm = None
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache_len = 0
        self._build_rope(init_len)

    def _build_rope(self, seq_len: int):
        t = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("_cos", emb.cos(), persistent=False)
        self.register_buffer("_sin", emb.sin(), persistent=False)
        self._cache_len = seq_len

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def _apply_rope_dims(self, q: torch.Tensor, k: torch.Tensor, T: int, pos_offset: int, rope_dim: int):
        need = pos_offset + T
        if need > self._cache_len:
            if self.max_positions is not None and need > self.max_positions:
                raise ValueError(f"sequence {need} exceeds max_positions={self.max_positions}")
            self._build_rope(max(need, self._cache_len * 2, 1024))
        cos = self._cos[pos_offset:need].to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
        sin = self._sin[pos_offset:need].to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
        if rope_dim == q.shape[-1]:
            return q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin
        qr = q[..., :rope_dim] * cos + self._rotate_half(q[..., :rope_dim]) * sin
        kr = k[..., :rope_dim] * cos + self._rotate_half(k[..., :rope_dim]) * sin
        return torch.cat([qr, q[..., rope_dim:]], dim=-1), torch.cat([kr, k[..., rope_dim:]], dim=-1)

    def _apply_qk_norm(self, q: torch.Tensor, k: torch.Tensor):
        return (self.q_norm(q), self.k_norm(k)) if self.q_norm is not None else (q, k)

    def _update_cache_and_merge(self, own_k, own_v, pos_offset: int, T: int, w, cache, shared):
        own_pos = torch.arange(pos_offset, pos_offset + T, device=own_k.device)
        if cache is not None:
            ck, cv = cache["k"], cache["v"]
            if ck is not None:
                own_k = torch.cat([ck, own_k], dim=2)
                own_v = torch.cat([cv, own_v], dim=2)
                own_pos = torch.cat([cache["pos"].to(own_pos.device), own_pos])
            keep = (w + 1) if (w is not None and w > 0) else None
            if cache.get("max_len"):
                keep = min(keep, cache["max_len"]) if keep else cache["max_len"]
            if self.max_positions is not None:
                keep = min(keep, self.max_positions) if keep else self.max_positions
            if keep is not None and own_k.shape[2] > keep:
                cache["k"], cache["v"], cache["pos"] = own_k[:, :, -keep:], own_v[:, :, -keep:], own_pos[-keep:]
            else:
                cache["k"], cache["v"], cache["pos"] = own_k, own_v, own_pos
            cache["n"] = pos_offset + T
        if shared is not None:
            sk, sv, sp = shared
            n_shared = sk.shape[2]
            k = torch.cat([sk, own_k], dim=2)
            v = torch.cat([sv, own_v], dim=2)
            key_pos = torch.cat([sp.to(own_pos.device), own_pos])
        else:
            n_shared, k, v, key_pos = 0, own_k, own_v, own_pos
        return own_k, own_v, own_pos, k, v, key_pos, n_shared

    def _run_sdpa(self, q, k, v, key_pos, pos_offset: int, T: int, w, n_shared: int, attn_bias, drop_p: float, enable_gqa: bool):
        Tk = k.shape[2]
        if (w is None or w <= 0) and n_shared == 0 and Tk == T and pos_offset == 0 and attn_bias is None:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True, enable_gqa=enable_gqa)
        qpos = torch.arange(pos_offset, pos_offset + T, device=q.device)
        allowed = qpos[:, None] >= key_pos[None, :]
        if w is not None and w > 0:
            win_ok = (qpos[:, None] - key_pos[None, :]) <= w
            if n_shared:
                win_ok = win_ok | ~(torch.arange(Tk, device=q.device)[None, :] >= n_shared)
            allowed = allowed & win_ok
        mask = torch.zeros(T, Tk, device=q.device, dtype=q.dtype).masked_fill_(~allowed, float("-inf"))
        if attn_bias is not None:
            mask = mask + attn_bias
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop_p, enable_gqa=enable_gqa)


class WindowedAttention(_CausalAttnBase):
    """Causal self-attention with RoPE and an optional left-only sliding window (`window=-1` = global)."""

    def __init__(self, d_model: int, n_heads: int, block_size: int, window: int = -1,
                 dropout: float = 0.0, qk_norm: bool = False,
                 zero_centered_norm: bool = False, qk_norm_wd: bool = False):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        self.max_positions = None if (window is not None and window > 0) else block_size
        self.window, self.dropout = window, dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self._init_rope_and_norm(self.head_dim, self.head_dim, block_size, qk_norm, zero_centered_norm, qk_norm_wd)

    def _rope(self, q, k, T, pos_offset=0):
        return self._apply_rope_dims(q, k, T, pos_offset, self.head_dim)

    def _proj_qkv(self, x, pos_offset: int = 0):
        B, T, C = x.shape
        q, k, v = [t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) for t in self.qkv(x).split(C, dim=2)]
        q, k = self._apply_qk_norm(q, k)
        q, k = self._rope(q, k, T, pos_offset)
        return q, k, v

    def forward(self, x, attn_bias=None, cache=None, shared=None, window_override=None, return_kv: bool = False):
        B, T, C = x.shape
        w = self.window if window_override is None else window_override
        pos_offset = cache["n"] if cache is not None else 0
        q, own_k, own_v = self._proj_qkv(x, pos_offset)
        own_k, own_v, own_pos, k, v, key_pos, n_shared = self._update_cache_and_merge(
            own_k, own_v, pos_offset, T, w, cache, shared
        )
        y = self._run_sdpa(
            q, k, v, key_pos, pos_offset, T, w, n_shared, attn_bias,
            self.dropout if self.training else 0.0, False,
        )
        kv_cap = None
        if return_kv:
            kv_cap = (own_k, own_v, own_pos)
        elif getattr(self, "_capture", None) is not None:
            self._capture["k"], self._capture["v"], self._capture["pos"] = own_k, own_v, own_pos
        out = self.proj(y.transpose(1, 2).contiguous().view(B, T, C))
        return (out, kv_cap) if return_kv else out


class FlexWindowedAttention(WindowedAttention):
    """Drop-in replacement for WindowedAttention using FlexAttention block masks."""

    def __init__(self, *args, flex_kv_sharing: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.flex_kv_sharing = flex_kv_sharing

    def _block_mask(self, T: int):
        return get_block_mask(T, self.window, self.qkv.weight.device)

    def forward(self, x, attn_bias=None, cache=None, shared=None, window_override=None, return_kv: bool = False):
        B, T, C = x.shape
        if (
            _HAVE_FLEX and self.flex_kv_sharing and shared is not None and window_override is not None
            and cache is None and attn_bias is None and not return_kv and T >= 64
        ):
            shared_k, shared_v, _ = shared
            if shared_k.shape[2] == T:
                q, k, v = self._proj_qkv(x, 0)
                k, v = torch.cat([shared_k, k], dim=2), torch.cat([shared_v, v], dim=2)
                bm = get_kv_block_mask(T, int(window_override), q.device)
                fn = flex_attention if torch.compiler.is_compiling() else _flex_fn()
                o = fn(q, k, v, block_mask=bm)
                return self.proj(o.transpose(1, 2).contiguous().view(B, T, C))
        if (
            not _HAVE_FLEX or cache is not None or shared is not None or attn_bias is not None
            or window_override is not None or return_kv or T < 128 or (T % 128) != 0
            or self.window is None or self.window <= 0
        ):
            return super().forward(
                x, attn_bias=attn_bias, cache=cache, shared=shared,
                window_override=window_override, return_kv=return_kv,
            )
        q, k, v = self._proj_qkv(x, 0)
        if T <= self.window:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        else:
            fn = flex_attention if torch.compiler.is_compiling() else _flex_fn()
            o = fn(q, k, v, block_mask=self._block_mask(T))
        return self.proj(o.transpose(1, 2).contiguous().view(B, T, C))


class SharedKVMQAAttention(_CausalAttnBase):
    """Causal Shared-KV Multi-Query Attention with partial RoPE and QK-Norm."""

    def __init__(
        self, d_model: int, n_heads: int, block_size: int, kv_heads: int = 1,
        kv_rope_dim: int = 32, kv_nope_dim: int = 96, window: int = -1,
        dropout: float = 0.0, qk_norm: bool = False, zero_centered_norm: bool = False,
        qk_norm_wd: bool = False, flex_kv_sharing: bool = False,
    ):
        super().__init__()
        if n_heads % max(1, kv_heads):
            raise ValueError(f"n_heads ({n_heads}) must divide by kv_heads ({kv_heads})")
        if kv_rope_dim <= 0 or (kv_rope_dim % 2) != 0 or kv_nope_dim <= 0:
            raise ValueError(f"invalid kv dims rope={kv_rope_dim} nope={kv_nope_dim}")
        self.d_model, self.n_heads, self.kv_heads = int(d_model), int(n_heads), int(kv_heads)
        self.kv_rope_dim, self.kv_nope_dim = int(kv_rope_dim), int(kv_nope_dim)
        self.d_qk = self.kv_rope_dim + self.kv_nope_dim
        self.d_v = self.kv_nope_dim
        self.head_dim = self.d_qk
        self.window, self.dropout = window, float(dropout)
        self.flex_kv_sharing = bool(flex_kv_sharing)
        self.max_positions = None if (window is not None and window > 0) else max(int(block_size), 2048)

        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.d_qk, bias=False)
        self.kv_proj = nn.Linear(self.d_model, self.kv_heads * self.d_qk, bias=False)
        self.proj = nn.Linear(self.n_heads * self.d_v, self.d_model, bias=False)
        self._init_rope_and_norm(
            self.kv_rope_dim, self.d_qk, max(int(block_size), 2048),
            qk_norm, zero_centered_norm, qk_norm_wd,
        )

    def _project_qkv(self, x: torch.Tensor, pos_offset: int = 0):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_qk).transpose(1, 2)
        kv = self.kv_proj(x).view(B, T, self.kv_heads, self.d_qk).transpose(1, 2)
        q, kv = self._apply_qk_norm(q, kv)
        q, k = self._apply_rope_dims(q, kv, T, pos_offset, self.kv_rope_dim)
        return q, k, k[..., self.kv_rope_dim :]

    def forward(self, x: torch.Tensor, attn_bias=None, cache=None, shared=None, window_override=None, return_kv: bool = False):
        B, T, _ = x.shape
        w = self.window if window_override is None else window_override
        enable_gqa = self.kv_heads != self.n_heads
        pos_offset = cache["n"] if cache is not None else 0
        q, own_k, own_v = self._project_qkv(x, pos_offset=pos_offset)
        if (
            _HAVE_FLEX and self.flex_kv_sharing and shared is not None and window_override is not None
            and cache is None and attn_bias is None and not return_kv and T >= 64
        ):
            shared_k, shared_v, _ = shared
            if shared_k.shape[2] == T:
                k, v = torch.cat([shared_k, own_k], dim=2), torch.cat([shared_v, own_v], dim=2)
                bm = get_kv_block_mask(T, int(window_override), q.device)
                fn = flex_attention if torch.compiler.is_compiling() else _flex_fn()
                o = fn(q, k, v, block_mask=bm, enable_gqa=enable_gqa)
                return self.proj(o.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v))
        own_k, own_v, own_pos, k, v, key_pos, n_shared = self._update_cache_and_merge(
            own_k, own_v, pos_offset, T, w, cache, shared
        )
        y = self._run_sdpa(
            q, k, v, key_pos, pos_offset, T, w, n_shared, attn_bias,
            self.dropout if self.training else 0.0, enable_gqa,
        )
        kv_cap = None
        if return_kv:
            kv_cap = (own_k, own_v, own_pos)
        elif getattr(self, "_capture", None) is not None:
            self._capture["k"], self._capture["v"], self._capture["pos"] = own_k, own_v, own_pos
        out = self.proj(y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v))
        return (out, kv_cap) if return_kv else out


class WindowedAttention2D(nn.Module):
    """Non-causal `(2W+1)^2` 2D grid attention with factorised `(row, col)` RoPE (`window=-1` = global)."""

    def __init__(self, d_model: int, n_heads: int, grid: int, window: int = -1, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads or (d_model // n_heads) % 4:
            raise ValueError("d_model % n_heads == 0 and head_dim % 4 == 0 required")
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.grid, self.window, self.dropout = grid, window, dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        half = self.head_dim // 2
        inv = 1.0 / (10000 ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
        self.register_buffer("inv_freq", inv, persistent=False)
        self._build(grid)

    def _build(self, grid: int):
        pos = torch.arange(grid, dtype=torch.float32, device=self.inv_freq.device)
        f = torch.outer(pos, self.inv_freq)
        emb = torch.cat((f, f), dim=-1)
        ang = torch.cat((emb, emb), dim=-1)
        self._cos, self._sin, self._cache_grid = ang.cos(), ang.sin(), grid

    def _rope2d(self, x, device, dtype):
        g = int(x.shape[2] ** 0.5)
        if g != getattr(self, "_cache_grid", None):
            self._build(g)
        hd, half = self.head_dim, self.head_dim // 2
        idx = torch.arange(g * g, device=device)
        r, c = idx // g, idx % g
        cos, sin = self._cos.to(device=device, dtype=dtype), self._sin.to(device=device, dtype=dtype)
        cp = torch.cat((cos[r][:, :half], cos[c][:, half:]), dim=-1).view(1, 1, g * g, hd)
        sp = torch.cat((sin[r][:, :half], sin[c][:, half:]), dim=-1).view(1, 1, g * g, hd)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        c1, s1 = cp[..., 0::2], sp[..., 0::2]
        return torch.stack((x1 * c1 - x2 * s1, x2 * c1 + x1 * s1), dim=-1).flatten(-2)

    def forward(self, x):
        B, N, C = x.shape
        g = int(N ** 0.5)
        q, k, v = [t.view(B, N, self.n_heads, self.head_dim).transpose(1, 2) for t in self.qkv(x).split(C, dim=2)]
        q, k = self._rope2d(q, x.device, q.dtype), self._rope2d(k, x.device, k.dtype)
        mask = None
        if self.window is not None and self.window > 0:
            idx = torch.arange(N, device=x.device)
            r, c = idx // g, idx % g
            allowed = ((r[:, None] - r[None, :]).abs() <= self.window) & ((c[:, None] - c[None, :]).abs() <= self.window)
            mask = torch.zeros(N, N, device=x.device, dtype=q.dtype).masked_fill_(~allowed, float("-inf"))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).contiguous().view(B, N, C))


class MSA2BlockSparseAttention(_CausalAttnBase):
    """MSA2 Exp-Free Block-Sparse Attention supporting MHA and Shared-KV MQA backends."""

    def __init__(
        self, d_model: int, n_heads: int, block_size: int, window: int = -1,
        dropout: float = 0.0, qk_norm: bool = False, zero_centered_norm: bool = False,
        qk_norm_wd: bool = False, shared_kv_mqa: bool = False, kv_heads: int = 1,
        kv_rope_dim: int = 32, kv_nope_dim: int = 96, block_len: int = 16,
        pool_factor: int = 4, idx_heads: int = 4, idx_dim: int = 32,
        local_blocks: int = 2, top_k_blocks: int = 16, idx_loss_weight: float = 0.05,
    ):
        super().__init__()
        self.d_model, self.n_heads = int(d_model), int(n_heads)
        self.window, self.dropout = window, float(dropout)
        self.shared_kv_mqa = bool(shared_kv_mqa)
        self.max_positions = None if (window is not None and window > 0) else max(int(block_size), 8192)
        if self.shared_kv_mqa:
            if n_heads % max(1, kv_heads):
                raise ValueError(f"n_heads ({n_heads}) must divide by kv_heads ({kv_heads})")
            self.kv_heads, self.kv_rope_dim, self.kv_nope_dim = int(kv_heads), int(kv_rope_dim), int(kv_nope_dim)
            self.d_qk, self.d_v = self.kv_rope_dim + self.kv_nope_dim, self.kv_nope_dim
            self.q_proj = nn.Linear(self.d_model, self.n_heads * self.d_qk, bias=False)
            self.kv_proj = nn.Linear(self.d_model, self.kv_heads * self.d_qk, bias=False)
            self.qkv = None
            self.proj = nn.Linear(self.n_heads * self.d_v, self.d_model, bias=False)
        else:
            if d_model % n_heads:
                raise ValueError("d_model must divide by n_heads")
            self.kv_heads = self.n_heads
            self.d_qk = self.d_v = self.kv_rope_dim = d_model // n_heads
            self.kv_nope_dim = 0
            self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
            self.q_proj = self.kv_proj = None
            self.proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.head_dim = self.d_qk
        self._init_rope_and_norm(
            self.kv_rope_dim, self.d_qk, max(int(block_size), 8192),
            qk_norm, zero_centered_norm, qk_norm_wd,
        )
        assert block_len % pool_factor == 0
        self.block_len, self.pool_factor = int(block_len), int(pool_factor)
        self.keys_per_block = self.block_len // self.pool_factor
        self.idx_heads, self.idx_dim = int(idx_heads), int(idx_dim)
        self.local_blocks, self.top_k_blocks = int(local_blocks), int(top_k_blocks)
        self.idx_loss_weight = float(idx_loss_weight)
        self.idx_q_proj = nn.Linear(self.d_model, self.idx_heads * self.idx_dim, bias=False)
        self.idx_k_proj = nn.Linear(self.d_model, self.idx_dim, bias=False)
        self.pool_gate = nn.Linear(self.idx_dim, 1, bias=False)
        self.last_aux_loss: torch.Tensor | None = None

    def _project_qkv(self, x: torch.Tensor, pos_offset: int = 0):
        B, T, _ = x.shape
        if self.shared_kv_mqa:
            q = self.q_proj(x).view(B, T, self.n_heads, self.d_qk).transpose(1, 2)
            kv = self.kv_proj(x).view(B, T, self.kv_heads, self.d_qk).transpose(1, 2)
            q, kv = self._apply_qk_norm(q, kv)
            q, k = self._apply_rope_dims(q, kv, T, pos_offset, self.kv_rope_dim)
            return q, k, k[..., self.kv_rope_dim :]
        q, k, v = [t.view(B, T, self.n_heads, self.d_qk).transpose(1, 2) for t in self.qkv(x).split(self.d_model, dim=2)]
        q, k = self._apply_qk_norm(q, k)
        q, k = self._apply_rope_dims(q, k, T, pos_offset, self.kv_rope_dim)
        return q, k, v

    def score_and_select_blocks(self, x: torch.Tensor):
        B, M, _ = x.shape
        blen = self.block_len
        n_blocks = (M + blen - 1) // blen
        qi = self.idx_q_proj(x).view(B, M, self.idx_heads, self.idx_dim).transpose(1, 2)
        ki = self.idx_k_proj(x)
        if n_blocks * blen > M:
            ki = F.pad(ki, (0, 0, 0, n_blocks * blen - M))
        ki_grp = ki.view(B, n_blocks, self.keys_per_block, self.pool_factor, self.idx_dim)
        w = F.softmax(self.pool_gate(ki_grp).float(), dim=-2).to(ki.dtype)
        k_pool = (w * ki_grp).sum(dim=-2).view(B, n_blocks * self.keys_per_block, self.idx_dim)
        raw = torch.matmul(qi.float(), k_pool.float().unsqueeze(1).transpose(-2, -1)) * (self.idx_dim ** -0.5)
        block_scores = raw.view(B, self.idx_heads, M, n_blocks, self.keys_per_block).max(dim=4).values.max(dim=1).values
        q_blk = torch.arange(M, device=x.device) // blen
        b_ids = torch.arange(n_blocks, device=x.device)
        loc_blk = (q_blk.unsqueeze(1) + torch.arange(-self.local_blocks, 1, device=x.device).unsqueeze(0)).unsqueeze(0).expand(B, -1, -1)
        is_hist = b_ids.unsqueeze(0) < (q_blk.unsqueeze(1) - self.local_blocks)
        k_sel = min(self.top_k_blocks, n_blocks)
        if k_sel > 0:
            top_vals, top_idx = block_scores.masked_fill(~is_hist.unsqueeze(0), -1e9).topk(k_sel, dim=-1)
            top_idx = torch.where(top_vals > -1e8, top_idx, torch.full_like(top_idx, -1))
            selected_blocks = torch.cat([top_idx, loc_blk], dim=-1)
        else:
            selected_blocks = loc_blk
        return block_scores, selected_blocks, (b_ids.unsqueeze(0) <= q_blk.unsqueeze(1))

    def _compute_idx_aux_loss(self, q, k, block_scores, causal_blk_mask) -> torch.Tensor:
        B, Hq, M, _ = q.shape
        Hkv, blen, n_blocks = k.shape[1], self.block_len, block_scores.shape[-1]
        n_probe = min(32, M)
        probe_pos = torch.linspace(0, M - 1, steps=n_probe, device=q.device, dtype=torch.long)
        with torch.no_grad():
            qp = q[:, :, probe_pos, :].detach()
            kd = k.detach().repeat_interleave(Hq // Hkv, dim=1) if Hkv != Hq else k.detach()
            att_logits = torch.matmul(qp.float(), kd.float().transpose(-2, -1)) * (self.d_qk ** -0.5)
            c_mask = torch.arange(M, device=q.device).unsqueeze(0) <= probe_pos.unsqueeze(1)
            probs = F.softmax(att_logits.masked_fill(~c_mask.unsqueeze(0).unsqueeze(0), float("-inf")), dim=-1).mean(dim=1)
            if n_blocks * blen > M:
                probs = F.pad(probs, (0, n_blocks * blen - M))
            target_blk = probs.view(B, n_probe, n_blocks, blen).sum(dim=-1).clamp_min(1e-8)
            target_blk = target_blk / target_blk.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pred = block_scores[:, probe_pos, :].float()
        cm = causal_blk_mask[probe_pos, :].unsqueeze(0)
        cm_f = cm.float()
        log_pred = F.log_softmax(torch.where(cm, pred, pred.new_full((), -1e4)), dim=-1)
        tc = target_blk * cm_f
        tc = tc / tc.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return ((tc * tc.clamp_min(1e-8).log() - tc * log_pred) * cm_f).sum(dim=-1).mean()

    def _gathered_sparse_attn(self, q, k, v, selected_blocks, q_chunk: int = 512) -> torch.Tensor:
        B, Hq, M, Dqk = q.shape
        Hkv, blen, S_blk = k.shape[1], self.block_len, selected_blocks.shape[-1]
        S_keys, scale = S_blk * blen, Dqk ** -0.5
        k_exp = k.repeat_interleave(Hq // Hkv, dim=1) if Hkv != Hq else k
        v_exp = v.repeat_interleave(Hq // Hkv, dim=1) if Hkv != Hq else v
        key_pos_raw = selected_blocks.clamp(min=0).unsqueeze(-1) * blen + torch.arange(blen, device=q.device).view(1, 1, 1, blen)
        tok_ok_flat = ((selected_blocks >= 0).unsqueeze(-1) & (key_pos_raw < M)).view(B, M, S_keys)
        key_pos_flat = key_pos_raw.clamp(max=M - 1).view(B, M, S_keys)
        k_perm, v_perm = k_exp.permute(0, 2, 1, 3), v_exp.permute(0, 2, 1, 3)
        b_ar = torch.arange(B, device=q.device)[:, None, None]
        outs = []
        for start in range(0, M, q_chunk):
            end = min(start + q_chunk, M)
            qc = q[:, :, start:end, :]
            qpos = torch.arange(start, end, device=q.device).view(1, end - start, 1)
            k_idx_c = key_pos_flat[:, start:end, :]
            valid_c = tok_ok_flat[:, start:end, :] & (k_idx_c <= qpos)
            kg = k_perm[b_ar, k_idx_c].permute(0, 3, 1, 2, 4)
            vg = v_perm[b_ar, k_idx_c].permute(0, 3, 1, 2, 4)
            scores = (torch.matmul(qc.unsqueeze(-2), kg.transpose(-2, -1)).squeeze(-2) * scale).masked_fill(~valid_c.unsqueeze(1), float("-inf"))
            outs.append(torch.matmul(F.softmax(scores.float(), dim=-1).to(qc.dtype).unsqueeze(-2), vg).squeeze(-2))
        return torch.cat(outs, dim=2)

    def forward(self, x: torch.Tensor, attn_bias=None, cache=None, shared=None, window_override=None,
                return_kv: bool = False, block_indices_override=None, return_block_indices: bool = False, lookahead_x=None):
        B, T, _ = x.shape
        if cache is not None or attn_bias is not None:
            pos_offset = cache["n"] if cache is not None else 0
            q, own_k, own_v = self._project_qkv(x, pos_offset=pos_offset)
            own_k, own_v, own_pos, k, v, kpos, _ = self._update_cache_and_merge(
                own_k, own_v, pos_offset, T, None, cache, shared
            )
            qpos = torch.arange(pos_offset, pos_offset + T, device=x.device)
            mask = torch.zeros(T, k.shape[2], device=x.device, dtype=q.dtype).masked_fill_(~(qpos[:, None] >= kpos[None, :]), float("-inf"))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=(self.kv_heads != self.n_heads))
            out = self.proj(y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v))
            kv_cap = (own_k, own_v, own_pos) if return_kv else None
            if return_block_indices:
                return (out, kv_cap, None) if return_kv else (out, None)
            return (out, kv_cap) if return_kv else out

        q, k, v = self._project_qkv(x, pos_offset=0)
        if block_indices_override is not None:
            selected_blocks, block_scores, causal_blk_mask = block_indices_override, None, None
        else:
            block_scores, selected_blocks, causal_blk_mask = self.score_and_select_blocks(lookahead_x if lookahead_x is not None else x)
        if self.training and block_scores is not None and self.idx_loss_weight > 0.0:
            idx_term = self.idx_loss_weight * self._compute_idx_aux_loss(q, k, block_scores, causal_blk_mask)
            self.last_aux_loss = idx_term if self.last_aux_loss is None else (self.last_aux_loss + idx_term)
        elif not self.training:
            self.last_aux_loss = None
        y = self._gathered_sparse_attn(q, k, v, selected_blocks)
        out = self.proj(y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v))
        kv_cap = (k, v, torch.arange(T, device=x.device)) if return_kv else None
        if return_block_indices:
            return (out, kv_cap, selected_blocks) if return_kv else (out, selected_blocks)
        return (out, kv_cap) if return_kv else out


def collect_msa2_aux_loss(model: nn.Module) -> torch.Tensor | None:
    tot = None
    for m in model.modules():
        if isinstance(m, MSA2BlockSparseAttention) and m.last_aux_loss is not None:
            tot = m.last_aux_loss if tot is None else (tot + m.last_aux_loss)
            m.last_aux_loss = None
    return tot


def _self_test():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for (T, w, d) in [(1024, 256, 256), (224, 256, 448), (28, -1, 768)]:
        a = WindowedAttention(d, max(1, d // 64), 1024, window=w).to(dev).eval()
        b = FlexWindowedAttention(d, max(1, d // 64), 1024, window=w).to(dev).eval()
        b.load_state_dict(a.state_dict())
        x = torch.randn(2, T, d, device=dev)
        with torch.no_grad():
            assert float((a(x) - b(x)).abs().max()) < 2e-4
    print("FlexWindowedAttention parity PASS")
    for d_dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        dtype = torch.bfloat16 if d_dev == "cuda" else torch.float32
        attn = SharedKVMQAAttention(
            d_model=384, n_heads=6, block_size=256, kv_heads=1, kv_rope_dim=32, kv_nope_dim=96,
            qk_norm=True, zero_centered_norm=True, qk_norm_wd=True, flex_kv_sharing=(d_dev == "cuda"),
        ).to(device=d_dev, dtype=dtype).eval()
        x = torch.randn(2, 64, 384, device=d_dev, dtype=dtype)
        with torch.no_grad():
            yf = attn(x)
            assert float((yf[:, :48] - attn(x[:, :48])).abs().max()) <= (0.0 if dtype == torch.float32 else 4e-3)
            if d_dev == "cuda":
                af32 = SharedKVMQAAttention(384, 6, 256, kv_heads=1, kv_rope_dim=32, kv_nope_dim=96, qk_norm=True, zero_centered_norm=True).to(d_dev).eval()
                assert float((af32(x.float())[:, :48] - af32(x[:, :48].float())).abs().max()) == 0.0
            cache = {"k": None, "v": None, "n": 0, "pos": None}
            ys = [attn(x[:1, :24], cache=cache)] + [attn(x[:1, t : t + 1], cache=cache) for t in range(24, 64)]
            assert float((yf[:1] - torch.cat(ys, dim=1)).abs().max()) < (2e-2 if dtype == torch.bfloat16 else 1e-5)
        if d_dev == "cuda":
            with torch.no_grad():
                x2 = torch.randn(2, 128, 384, device=d_dev, dtype=dtype)
                _, cap = attn(x2, return_kv=True)
                yf_s = attn(x2, shared=cap, window_override=8)
                attn.flex_kv_sharing = False
                yr_s = attn(x2, shared=cap, window_override=8)
                attn.flex_kv_sharing = True
                assert float((yf_s - yr_s).abs().max()) < 2e-2
        print(f"SharedKVMQAAttention {d_dev} ({dtype}) PASS")
        for use_mqa in (False, True):
            ma = MSA2BlockSparseAttention(
                256, 4, 256, shared_kv_mqa=use_mqa, kv_heads=1, kv_rope_dim=32, kv_nope_dim=96,
                block_len=16, pool_factor=4, idx_heads=4, idx_dim=32, local_blocks=2, top_k_blocks=16,
                qk_norm=True, zero_centered_norm=True,
            ).to(d_dev).eval()
            xm = torch.randn(2, 96, 256, device=d_dev)
            with torch.no_grad():
                assert float((ma(xm)[:, :64] - ma(xm[:, :64])).abs().max()) < 1e-5
            ma_all = MSA2BlockSparseAttention(
                256, 4, 256, shared_kv_mqa=use_mqa, kv_heads=1, kv_rope_dim=32, kv_nope_dim=96,
                block_len=16, pool_factor=4, idx_heads=4, idx_dim=32, local_blocks=2, top_k_blocks=32,
                qk_norm=True, zero_centered_norm=True,
            ).to(d_dev).eval()
            ma_all.load_state_dict(ma.state_dict())
            with torch.no_grad():
                q, k, v = ma_all._project_qkv(xm, 0)
                yd = ma_all.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(ma_all.kv_heads != ma_all.n_heads)).transpose(1, 2).contiguous().view(2, 96, -1))
                assert float((ma_all(xm) - yd).abs().max()) < 1e-5
            ma.train()
            xt = torch.randn(2, 96, 256, device=d_dev, requires_grad=True)
            xl = torch.randn(2, 96, 256, device=d_dev, requires_grad=True)
            ma.last_aux_loss = None
            ma(xt, return_block_indices=True)
            y2 = ma(xt, lookahead_x=xl)
            (y2.pow(2).mean() + collect_msa2_aux_loss(ma)).backward()
            assert all(torch.isfinite(getattr(ma, p).weight.grad).all() for p in ("idx_q_proj", "idx_k_proj", "pool_gate"))
            assert xl.grad is not None and torch.isfinite(xl.grad).all()
        print(f"MSA2BlockSparseAttention {d_dev} PASS")


if __name__ == "__main__":
    _self_test()
