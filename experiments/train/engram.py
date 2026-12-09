"""Qwen4-inspired hashed byte n-gram Engram memory for H-Net v5 (Stage 3a).

Implements O(1) multi-head prime-modulo n-gram lookup tables (`ByteEngram`) and
chunk-start hash gathering (`gather_chunk_hash_ids`) so the Engram can be placed
either at Stage-0 exit / early mixer (`E1`: `engram_mode="stage0"`) or at the
chunked inner entry (`E2`: `engram_mode="inner"`).

All operations are strictly causal in byte position `t`: position `t` hashes
only bytes in `[max(0, t - n + 1), t]`, using left padding with sentinel `256`
for boundary prefixes.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Odd 63-bit-safe SplitMix64-derived multipliers so all int64 arithmetic stays
# well-defined in signed torch.int64 on CPU and CUDA without literal overflow.
_HEAD_SEEDS = (
    0x517CC1B727220A95,
    0x2545F4914F6CDD1D,
    0x4CF5AD432745937F,
    0x369DEA0F31A53F85,
    0x6A09E667F3BCC909,
    0x3C6EF372FE94F82B,
    0x510E527FADE682D1,
    0x1F83D9ABFB41BD6B,
)
_STEP_MULTS = (
    0x27D4EB2F165667C5,
    0x165667B19E3779F9,
    0x61C8864680B583EB,
    0x3243F6A8885A308D,
    0x4B72E682A54FF53A,
    0x13198A2E03707344,
    0x243F6A8885A308D3,
    0x5BE0CD19137E2179,
)
_FINAL_MIX = 0x369DEA0F31A53F85


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def select_head_primes(total_target: int, n_heads: int) -> list[int]:
    """Deterministically pick `n_heads` distinct primes summing near `total_target`."""
    assert n_heads >= 1
    per_head = max(17, total_target // n_heads)
    cand = per_head if (per_head % 2 == 1) else (per_head + 1)
    primes: list[int] = []
    while len(primes) < n_heads:
        if _is_prime(cand):
            primes.append(cand)
        cand += 2
    return primes


def gather_chunk_hash_ids(
    hash_ids: torch.Tensor,
    b: torch.Tensor,
    bucket: int = 1,
    tmax: int | None = None,
) -> torch.Tensor:
    """Gather boundary-byte n-gram hashes `[B, T, H]` -> chunk sequence `[B, tmax, H]`.

    Matches `chunk_fast(x, b, bucket)` index placement exactly so chunk `m` at
    boundary byte `t_m` receives `hash_ids[:, t_m, :]`. Trailing unused chunk
    slots receive zero indices.
    """
    keep = b.bool()
    B, T, H = hash_ids.shape
    if tmax is None:
        tmax = int(keep.sum(1).clamp_min(1).max().item())
        if bucket > 1:
            tmax = min(T, ((tmax + bucket - 1) // bucket) * bucket)
    rank = torch.cumsum(keep.long(), dim=1) - 1
    dst = torch.where(keep & (rank >= 0) & (rank < tmax), rank, tmax)
    out = hash_ids.new_zeros(B, tmax + 1, H)
    return out.scatter(1, dst.unsqueeze(-1).expand(-1, -1, H), hash_ids)[:, :tmax, :]


class ByteEngram(nn.Module):
    """Hashed suffix byte n-gram lookup + Q/K RMSNorm sigmoid gate + causal Conv1d.

    Mirrors Qwen4 `ple` (key_proj, value_proj, norm_query, norm_key, conv1d, norm_conv)
    adapted for byte-level suffix n-grams without fixed token vocabularies.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size_target: int = 262144,
        head_dim: int = 32,
        heads_per_ngram: int = 2,
        orders: tuple[int, ...] = (2, 3, 4, 6),
        conv_kernel: int = 4,
    ):
        super().__init__()
        assert d_model > 0 and head_dim > 0 and heads_per_ngram >= 1
        assert len(orders) >= 1 and all(o >= 1 for o in orders)
        self.d_model = d_model
        self.head_dim = head_dim
        self.heads_per_ngram = heads_per_ngram
        self.orders = tuple(int(o) for o in orders)
        self.max_order = max(self.orders)
        self.conv_kernel = int(conv_kernel)
        self.n_heads = len(self.orders) * self.heads_per_ngram

        primes = select_head_primes(vocab_size_target, self.n_heads)
        self.primes_list = list(primes)
        offsets: list[int] = []
        acc = 0
        for p in primes:
            offsets.append(acc)
            acc += p
        self.total_vocab = acc

        self.register_buffer("primes", torch.tensor(primes, dtype=torch.int64))
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.int64))

        head_orders: list[int] = []
        head_seeds: list[int] = []
        head_mults: list[int] = []
        for idx_o, order in enumerate(self.orders):
            for idx_k in range(self.heads_per_ngram):
                h_i = idx_o * self.heads_per_ngram + idx_k
                head_orders.append(order)
                s = (_HEAD_SEEDS[h_i % len(_HEAD_SEEDS)] + 0x9E3779B97F4A7C * (h_i // len(_HEAD_SEEDS))) & 0x7FFFFFFFFFFFFFFF
                m = (_STEP_MULTS[h_i % len(_STEP_MULTS)] | 1) & 0x7FFFFFFFFFFFFFFF
                head_seeds.append(s)
                head_mults.append(m)
        self.head_orders = head_orders
        self.head_seeds = head_seeds
        self.head_mults = head_mults

        self.table = nn.Embedding(self.total_vocab, head_dim)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)
        self.table.weight._no_weight_decay = True

        in_dim = self.n_heads * head_dim
        self.key_proj = nn.Linear(in_dim, d_model, bias=False)
        self.value_proj = nn.Linear(in_dim, d_model, bias=False)
        self.norm_query = nn.RMSNorm(d_model)
        self.norm_key = nn.RMSNorm(d_model)
        self.norm_conv = nn.RMSNorm(d_model)
        if self.conv_kernel > 0:
            self.conv1d = nn.Conv1d(
                d_model, d_model, kernel_size=self.conv_kernel, groups=d_model, bias=False
            )
            nn.init.zeros_(self.conv1d.weight)
        else:
            self.conv1d = None
        self.inv_sqrt_d = 1.0 / math.sqrt(d_model)

    @torch.no_grad()
    def hash_bytes(self, byte_idx: torch.Tensor) -> torch.Tensor:
        """Compute strictly causal per-position local prime-modulo hashes `[B, T, H]`."""
        B, T = byte_idx.shape
        pad_len = self.max_order - 1
        padded = F.pad(byte_idx.to(torch.int64), (pad_len, 0), value=256)
        # Pre-slice windows shifted by d in [0, max_order): window[d][:, t] = byte[t - d]
        shifted = [
            padded[:, pad_len - d : pad_len - d + T] + 1
            for d in range(self.max_order)
        ]

        cols: list[torch.Tensor] = []
        primes_list = self.primes_list
        for h_i, (order, seed, mult, p) in enumerate(
            zip(self.head_orders, self.head_seeds, self.head_mults, primes_list)
        ):
            acc = torch.full((B, T), seed, dtype=torch.int64, device=byte_idx.device)
            tok_mult = self.head_mults[(h_i * 3 + 1) % len(self.head_mults)]
            # Iterate oldest -> newest byte so prefixes match intuitively
            for d in range(order - 1, -1, -1):
                acc = (acc * mult) ^ (shifted[d] * tok_mult)
                acc = acc ^ ((acc >> 29) & 0x3FFFFFFFF)
            acc = ((acc ^ ((acc >> 30) & 0x3FFFFFFFF)) * _FINAL_MIX) & 0x7FFFFFFFFFFFFFFF
            cols.append(acc % p)
        return torch.stack(cols, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        local_hash_ids: torch.Tensor,
        cache: dict | None = None,
    ) -> torch.Tensor:
        """Return Engram residual update `gv + silu(conv1d(norm_conv(gv)))` matching `x.shape`."""
        B, L, _ = x.shape
        global_ids = local_hash_ids + self.offsets.view(1, 1, self.n_heads)
        emb = self.table(global_ids).reshape(B, L, self.n_heads * self.head_dim)
        if emb.dtype != x.dtype:
            emb = emb.to(x.dtype)

        k = self.key_proj(emb)
        v = self.value_proj(emb)
        qn = self.norm_query(x)
        kn = self.norm_key(k)
        gate_logit = (qn.float() * kn.float()).sum(dim=-1, keepdim=True) * self.inv_sqrt_d
        alpha = torch.sigmoid(gate_logit).to(v.dtype)
        gv = alpha * v

        if self.conv1d is not None:
            c_in = self.norm_conv(gv).transpose(1, 2)
            if cache is not None and self.conv_kernel > 1:
                need = self.conv_kernel - 1
                prev = cache.get("conv_state")
                if prev is None:
                    prev = torch.zeros(
                        B, self.d_model, need, device=c_in.device, dtype=c_in.dtype
                    )
                c_win = torch.cat([prev, c_in], dim=2)
                cache["conv_state"] = c_win[:, :, -need:].detach()
                c_in = c_win
            elif self.conv_kernel > 1:
                c_in = F.pad(c_in, (self.conv_kernel - 1, 0))
            c_out = F.silu(self.conv1d(c_in)).transpose(1, 2)
            return gv + c_out
        return gv
