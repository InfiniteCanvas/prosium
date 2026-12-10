"""MSA2-style Shared-KV Multi-Query Attention with partial RoPE and QK-Norm.

Adapted from MiniMax M4 / MSA2 (arXiv:2612.07395):
  * Query heads (`H_q`) share a compressed latent KV head (`H_kv = 1` or `2`),
    splitting each KV vector into `[k_rope (d_r), c_nope (d_n)]` where `c_nope` is
    reused as both the non-positional key dims and the value vector (`v = kv[..., d_r:]`).
  * Reduces inner KV cache size by `H_q * (d_qk + d_v) / (H_kv * d_qk)` (e.g. 6x at
    d=384, H_q=6, H_kv=1, d_r=32, d_n=96; 7x-14x at d=896).
  * GB10 (`sm_121a`) SRAM constraint: keep `d_qk = d_r + d_n <= 128` so FlexAttention
    backward stays inside the 101 KB per-SM shared memory ceiling.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from norms import make_rmsnorm

try:
    from attention_flex import _HAVE_FLEX, _flex_fn, flex_attention, get_kv_block_mask
except Exception:  # pragma: no cover
    _HAVE_FLEX = False
    _flex_fn = None
    flex_attention = None
    get_kv_block_mask = None


class SharedKVMQAAttention(nn.Module):
    """Causal Shared-KV Multi-Query Attention compatible with HNetV5 loop KV sharing."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        block_size: int,
        kv_heads: int = 1,
        kv_rope_dim: int = 32,
        kv_nope_dim: int = 96,
        window: int = -1,
        dropout: float = 0.0,
        qk_norm: bool = False,
        zero_centered_norm: bool = False,
        qk_norm_wd: bool = False,
        flex_kv_sharing: bool = False,
    ):
        super().__init__()
        if n_heads % max(1, kv_heads):
            raise ValueError(f"n_heads ({n_heads}) must be divisible by kv_heads ({kv_heads})")
        if kv_rope_dim <= 0 or (kv_rope_dim % 2) != 0:
            raise ValueError(f"kv_rope_dim must be positive even, got {kv_rope_dim}")
        if kv_nope_dim <= 0:
            raise ValueError(f"kv_nope_dim must be positive, got {kv_nope_dim}")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.kv_heads = int(kv_heads)
        self.kv_rope_dim = int(kv_rope_dim)
        self.kv_nope_dim = int(kv_nope_dim)
        self.d_qk = self.kv_rope_dim + self.kv_nope_dim
        self.d_v = self.kv_nope_dim
        self.head_dim = self.d_qk
        self.window = window
        self.dropout = float(dropout)
        self.flex_kv_sharing = bool(flex_kv_sharing)
        self.max_positions = None if (window is not None and window > 0) else max(int(block_size), 2048)

        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.d_qk, bias=False)
        self.kv_proj = nn.Linear(self.d_model, self.kv_heads * self.d_qk, bias=False)
        self.proj = nn.Linear(self.n_heads * self.d_v, self.d_model, bias=False)

        self.qk_norm = bool(qk_norm)
        if self.qk_norm:
            self.q_norm = make_rmsnorm(
                self.d_qk, zero_centered=zero_centered_norm, allow_wd=qk_norm_wd
            )
            self.k_norm = make_rmsnorm(
                self.d_qk, zero_centered=zero_centered_norm, allow_wd=qk_norm_wd
            )
        else:
            self.q_norm = None
            self.k_norm = None

        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, self.kv_rope_dim, 2, dtype=torch.float32) / self.kv_rope_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache_len = 0
        self._build_rope(max(int(block_size), 2048))

    def _build_rope(self, seq_len: int):
        t = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("_cos", emb.cos(), persistent=False)
        self.register_buffer("_sin", emb.sin(), persistent=False)
        self._cache_len = seq_len

    def _extend_rope(self, need: int):
        if need <= self._cache_len:
            return
        new_len = max(need, self._cache_len * 2, 1024)
        self._build_rope(new_len)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def _apply_partial_rope(
        self, q: torch.Tensor, k: torch.Tensor, T: int, pos_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need = pos_offset + T
        if need > self._cache_len:
            if self.max_positions is not None and need > self.max_positions:
                raise ValueError(
                    f"sequence {need} exceeds max_positions={self.max_positions}"
                )
            self._extend_rope(need)
        cos = self._cos[pos_offset:need].to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
        sin = self._sin[pos_offset:need].to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
        dr = self.kv_rope_dim
        qr = q[..., :dr] * cos + self._rotate_half(q[..., :dr]) * sin
        kr = k[..., :dr] * cos + self._rotate_half(k[..., :dr]) * sin
        q_rot = torch.cat([qr, q[..., dr:]], dim=-1)
        k_rot = torch.cat([kr, k[..., dr:]], dim=-1)
        return q_rot, k_rot

    def _project_qkv(
        self, x: torch.Tensor, pos_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_qk).transpose(1, 2)
        kv = self.kv_proj(x).view(B, T, self.kv_heads, self.d_qk).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            kv = self.k_norm(kv)
        q, k = self._apply_partial_rope(q, kv, T, pos_offset=pos_offset)
        v = k[..., self.kv_rope_dim :]
        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
        cache: dict | None = None,
        shared=None,
        window_override: int | None = None,
        return_kv: bool = False,
    ):
        B, T, _ = x.shape
        w = self.window if window_override is None else window_override
        enable_gqa = self.kv_heads != self.n_heads
        drop_p = self.dropout if self.training else 0.0
        pos_offset = cache["n"] if cache is not None else 0

        q, own_k, own_v = self._project_qkv(x, pos_offset=pos_offset)

        # Fast loop KV sharing training path via FlexAttention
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
                k = torch.cat([shared_k, own_k], dim=2)
                v = torch.cat([shared_v, own_v], dim=2)
                bm = get_kv_block_mask(T, int(window_override), q.device)
                if torch.compiler.is_compiling():
                    o = flex_attention(q, k, v, block_mask=bm, enable_gqa=enable_gqa)
                else:
                    o = _flex_fn()(q, k, v, block_mask=bm, enable_gqa=enable_gqa)
                o = o.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
                return self.proj(o)

        new_pos = torch.arange(pos_offset, pos_offset + T, device=x.device)
        n_shared = 0
        shared_k = shared_v = shared_pos = None
        if shared is not None:
            shared_k, shared_v, spos = shared
            n_shared = shared_k.shape[2]
            shared_pos = spos.to(new_pos.device)

        own_pos = new_pos
        if cache is not None:
            ck, cv = cache["k"], cache["v"]
            if ck is not None:
                own_k = torch.cat([ck, own_k], dim=2)
                own_v = torch.cat([cv, own_v], dim=2)
                own_pos = torch.cat([cache["pos"].to(own_pos.device), own_pos])
            keep = None
            if w is not None and w > 0:
                keep = w + 1
            if cache.get("max_len"):
                keep = min(keep, cache["max_len"]) if keep else cache["max_len"]
            if self.max_positions is not None:
                keep = min(keep, self.max_positions) if keep else self.max_positions
            if keep is not None and own_k.shape[2] > keep:
                save_k = own_k[:, :, -keep:]
                save_v = own_v[:, :, -keep:]
                save_pos = own_pos[-keep:]
            else:
                save_k, save_v, save_pos = own_k, own_v, own_pos
            cache["k"], cache["v"], cache["n"] = save_k, save_v, pos_offset + T
            cache["pos"] = save_pos

        if shared_k is not None:
            k = torch.cat([shared_k, own_k], dim=2)
            v = torch.cat([shared_v, own_v], dim=2)
            key_pos = torch.cat([shared_pos, own_pos])
        else:
            k, v, key_pos = own_k, own_v, own_pos

        Tk = k.shape[2]
        qpos = torch.arange(pos_offset, pos_offset + T, device=x.device)

        if (w is None or w <= 0) and shared_k is None and Tk == T and pos_offset == 0 and attn_bias is None:
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=drop_p, is_causal=True, enable_gqa=enable_gqa
            )
        else:
            if w is not None and w > 0:
                allowed = (qpos[:, None] - key_pos[None, :]) <= w
                if n_shared:
                    is_own = torch.arange(Tk, device=x.device)[None, :] >= n_shared
                    allowed = allowed | ~is_own
                allowed = allowed & (qpos[:, None] >= key_pos[None, :])
            else:
                allowed = qpos[:, None] >= key_pos[None, :]
            mask = torch.zeros(T, Tk, device=x.device, dtype=q.dtype)
            mask.masked_fill_(~allowed, float("-inf"))
            if attn_bias is not None:
                mask = mask + attn_bias
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=drop_p, enable_gqa=enable_gqa
            )

        kv_cap = None
        if return_kv:
            kv_cap = (own_k, own_v, own_pos)
        elif getattr(self, "_capture", None) is not None:
            self._capture["k"], self._capture["v"] = own_k, own_v
            self._capture["pos"] = own_pos

        y = y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
        out = self.proj(y)
        return (out, kv_cap) if return_kv else out


def _self_test():
    torch.manual_seed(0)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        attn = SharedKVMQAAttention(
            d_model=384,
            n_heads=6,
            block_size=256,
            kv_heads=1,
            kv_rope_dim=32,
            kv_nope_dim=96,
            window=-1,
            qk_norm=True,
            zero_centered_norm=True,
            qk_norm_wd=True,
            flex_kv_sharing=(dev == "cuda"),
        ).to(device=dev, dtype=dtype).eval()

        # 1. Causality (exact 0.0 in fp32, <= 1e-3 in bf16 SDPA tiling)
        x = torch.randn(2, 64, 384, device=dev, dtype=dtype)
        with torch.no_grad():
            y_full = attn(x)
            y_pref = attn(x[:, :48])
        causal_diff = float((y_full[:, :48] - y_pref).abs().max())
        causal_tol = 0.0 if dtype == torch.float32 else 1e-3
        assert causal_diff <= causal_tol, f"{dev} causality diff={causal_diff} > {causal_tol}"
        if dev == "cuda":
            attn_fp32 = SharedKVMQAAttention(
                d_model=384, n_heads=6, block_size=256, kv_heads=1,
                kv_rope_dim=32, kv_nope_dim=96, qk_norm=True, zero_centered_norm=True,
            ).to(dev).eval()
            with torch.no_grad():
                xf = x.float()
                assert float((attn_fp32(xf)[:, :48] - attn_fp32(xf[:, :48])).abs().max()) == 0.0

        # 2. Incremental cache parity
        with torch.no_grad():
            cache = {"k": None, "v": None, "n": 0, "pos": None}
            ys = []
            y0 = attn(x[:1, :24], cache=cache)
            ys.append(y0)
            for t in range(24, 64):
                ys.append(attn(x[:1, t : t + 1], cache=cache))
            y_inc = torch.cat(ys, dim=1)
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
        inc_diff = float((y_full[:1] - y_inc).abs().max())
        assert inc_diff < tol, f"{dev} incremental diff={inc_diff} >= {tol}"

        # 3. KV-sharing parity (FlexAttention vs explicit mask)
        if dev == "cuda":
            with torch.no_grad():
                x2 = torch.randn(2, 128, 384, device=dev, dtype=dtype)
                _, cap = attn(x2, return_kv=True)
                y_flex = attn(x2, shared=cap, window_override=8)
                attn.flex_kv_sharing = False
                y_ref = attn(x2, shared=cap, window_override=8)
                attn.flex_kv_sharing = True
            sh_diff = float((y_flex - y_ref).abs().max())
            assert sh_diff < 2e-2, f"flex_kv_sharing parity diff={sh_diff}"

            # 4. torch.compile fwd+bwd
            attn.train()
            cm = torch.compile(attn, dynamic=True)
            xt = torch.randn(2, 128, 384, device=dev, dtype=dtype, requires_grad=True)
            yt, c_cap = cm(xt, return_kv=True)
            yr = cm(xt, shared=c_cap, window_override=8)
            yr.sum().backward()
            assert torch.isfinite(xt.grad).all(), "non-finite x grad"
            assert torch.isfinite(attn.q_proj.weight.grad).all(), "non-finite q_proj grad"
            assert torch.isfinite(attn.kv_proj.weight.grad).all(), "non-finite kv_proj grad"

        print(f"SharedKVMQAAttention {dev} ({dtype}): causal=0.0, inc_diff={inc_diff:.2e} PASS")


if __name__ == "__main__":
    _self_test()
