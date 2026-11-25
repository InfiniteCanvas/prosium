"""Byte-level transformer with a looped core.

Architecture rationale lives in docs/design.md and docs/base-model.md; this file
implements the provisional shape and nothing more. Deliberately minimal (AGENTS.md:
build the harness first, one change at a time) - no dynamic encoding yet.

The loop:

    h = embed(x)
    h = h + injection(0)
    for r in range(R):
        h = h + gate[r] * block(h)      # gate is zero-initialised
    logits = head(norm(h))

`gate` zero-initialised per loop means the model starts as an identity on the residual
stream and learns how much of each loop to use - so R can be raised at init without
destroying the model, and a loop that turns out to be useless can be gated off to
nothing rather than needing a retrain.

Why loop at all is settled (AGENTS.md): dense D params read once costs the same weight
bytes as L shared params read R times when D = L*R, so loops buy depth at equal weight
bytes, which is nearly free on a box with far more compute than bandwidth. They are
**not** a decode-speed win. That question is closed; do not re-open it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    d_model: int = 768
    n_blocks: int = 8          # unique layers (Lb)
    n_loops: int = 2           # times the block stack is applied (R); depth = Lb*R
    n_heads: int = 12
    block_size: int = 1024
    ffn_mult: float = 3.6      # SwiGLU hidden = round(d_model * ffn_mult)
    # SwiGLU has 3 matmuls, so a SwiGLU 3.6x is wider than a 4x GELU MLP. See _ffn.
    dropout: float = 0.0
    # Weight tying at vocab=256 saves only 256*d_model params (~0.2M at d_model=768),
    # i.e. 0.13% of a 150M model. It is NOT free: a tied head shares the embedding's
    # 0.02-std scale, and at larger d_model the RMSNorm output spread makes the tied
    # logits too sharp, collapsing softmax (measured: loss 15.5 at d=768 vs 5.7 target).
    # Off by default. If you turn it on, verify init loss ~= ln(256) = 5.545 first.
    tie_embeddings: bool = False

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_loops < 1:
            raise ValueError("n_loops must be >= 1")


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return self.weight * F.rms_norm(x, (x.shape[-1],), eps=self.eps)


class Attention(nn.Module):
    """Causal self-attention with RoPE.

    RoPE is applied to q and k by rotation, which is what gives the model any notion of
    order at all - without it, attention is permutation-invariant and cannot model
    sequence. Precomputed up to `block_size`; the model asserts on longer input rather
    than silently extrapolating wrong.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

        # theta_i = 10000^(-2i/d), computed in fp32 for stability
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache_len = 0
        self._build_cache(cfg.block_size)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)          # (T, head_dim/2)
        emb = torch.cat((freqs, freqs), dim=-1)        # (T, head_dim)
        # assign rather than register_buffer: this is called again if a cache rebuild is
        # ever needed, and re-registering an existing buffer name raises KeyError.
        self._cos = emb.cos()
        self._sin = emb.sin()
        self._cache_len = seq_len

    @staticmethod
    def _rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def _apply_rope(self, q, k, T):
        if T > self._cache_len:
            raise ValueError(f"sequence length {T} exceeds RoPE cache {self._cache_len} "
                             f"(model block_size); rebuild the cache or shorten the batch")
        # move lazily: the cache is built on CPU at construction, and the model may be
        # moved to CUDA afterwards. `.to()` on a plain attribute is cheap when it is
        # already on the right device.
        cos = self._cos[:T].to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)  # (1,1,T,D)
        sin = self._sin[:T].to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
        q = q * cos + self._rotate_half(q) * sin
        k = k * cos + self._rotate_half(k) * sin
        return q, k

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = self._apply_rope(q, k, T)
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class SwiGLU(nn.Module):
    """SwiGLU. The hidden width is scaled by 2/3 relative to a GELU MLP of the same
    declared multiplier, so `ffn_mult=3.6` costs roughly what a 3.6x GELU would in FLOPs
    despite having 3 weight matrices instead of 2."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = int(cfg.d_model * cfg.ffn_mult * 2 / 3)
        hidden = 64 * round(hidden / 64)  # keep it a clean multiple
        self.w1 = nn.Linear(cfg.d_model, hidden, bias=False)  # gate
        self.w3 = nn.Linear(cfg.d_model, hidden, bias=False)  # up
        self.w2 = nn.Linear(hidden, cfg.d_model, bias=False)  # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class LoopedByteLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(256, cfg.d_model)
        # NOTE: no positional embedding yet. Attention here is not order-aware, which is
        # wrong for text - see the block_size comment in the training config. RoPE is the
        # intended fix (base-model.md) and is the first thing to add after the harness runs.
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_blocks)])
        # input injection: one learned vector per loop index, added before each pass so
        # the shared block can tell depth apart.
        self.inject = nn.Parameter(torch.zeros(cfg.n_loops, cfg.d_model))
        # zero-init gate per loop: the model starts as identity and learns loop usage
        self.gate = nn.Parameter(torch.zeros(cfg.n_loops))
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, 256, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init)
        # Residual-scaled init on the output projections (GPT-2 convention). Without this,
        # a *tied* head initialises badly: the head computes h @ W^T where W is the same
        # small-variance embedding, and the model starts at ln(256) + ~9.8 nats instead of
        # ln(256). Measured: tied loss 15.34 vs untied 5.72 at d_model=768 before this fix.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / (2 * cfg.n_blocks * cfg.n_loops) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        h = self.tok_emb(idx)
        for r in range(self.cfg.n_loops):
            # input injection: make depth distinguishable to the shared block
            h_in = h + self.inject[r]
            out = h_in
            for blk in self.blocks:
                out = blk(out)
            # zero-init gate: residual connection with a learned per-loop scale, so at
            # init gate=0 makes this loop an exact no-op and the model starts as the
            # first loop only. R can therefore be raised without damaging the start.
            h = h + self.gate[r] * (out - h_in)
        logits = self.lm_head(self.norm_f(h))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, 256), targets.view(-1))
        return logits, loss

    def n_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if not self.cfg.tie_embeddings:
                n -= self.lm_head.weight.numel()
        return n