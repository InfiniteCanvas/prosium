"""Core H-NeNeNet building blocks: norms, dynamic chunking router/EMA, mixers, Engram, and mHC."""
from __future__ import annotations

import math
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAVE_TRITON = False


# ---- Norms & SwiGLU FFN ------------------------------------------------------

class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm parameterized as y = rms_norm(x) * (1 + weight), weight init 0."""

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
    d_model: int, zero_centered: bool = False, allow_wd: bool = False, eps: float = 1e-6
) -> nn.Module:
    if zero_centered:
        return ZeroCenteredRMSNorm(d_model, eps=eps, allow_wd=allow_wd)
    norm = nn.RMSNorm(d_model, eps=eps)
    if allow_wd:
        norm.weight._allow_weight_decay = True
    return norm


def _heads(d: int) -> int:
    h = max(1, d // 64)
    while d % h:
        h -= 1
    return h


class FFN(nn.Module):
    def __init__(self, d_model: int, mult: float = 3.6, align: int = 0, hidden_dim: int = 0):
        super().__init__()
        if hidden_dim > 0:
            hidden = int(hidden_dim)
        else:
            hidden = int(d_model * mult * 2 / 3)
            a = int(align) if align and align > 0 else 64
            hidden = a * max(1, round(hidden / a))
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x, pass_idx: int = 0):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# ---- Dynamic Chunking Router & Losses (Eqs. 4-10) ----------------------------

class Router(nn.Module):
    """Causal boundary router matching `goombalab/hnet`:
    `p_t = 0.5 * (1 - cos(q_t, k_{t-1}))`, `p_1 = 1`, `b_t = 1[p_t >= 0.5]`.
    """

    def __init__(self, d_model: int, tie: bool = False):
        super().__init__()
        self.d_model = d_model
        self.tie = tie
        if tie:
            self.proj = nn.Linear(d_model, d_model, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.eye(d_model))
        else:
            self.q = nn.Linear(d_model, d_model, bias=False)
            self.k = nn.Linear(d_model, d_model, bias=False)
            with torch.no_grad():
                self.q.weight.copy_(torch.eye(d_model))
                self.k.weight.copy_(torch.eye(d_model))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        if T < 2:
            p = torch.ones(B, T, device=x.device, dtype=x.dtype)
            return p, p
        ctx = torch.autocast("cuda", enabled=False) if x.is_cuda else nullcontext()
        with ctx:
            if self.tie:
                z = self.proj(x.float())
                cos = F.cosine_similarity(z[:, :-1], z[:, 1:], dim=-1)
            else:
                cos = F.cosine_similarity(
                    self.q(x[:, 1:].float()), self.k(x[:, :-1].float()), dim=-1
                )
        p = ((1 - cos) / 2).clamp(0.0, 1.0)
        p = F.pad(p.to(x.dtype), (1, 0), value=1.0)
        b = (p >= 0.5).to(x.dtype)
        return p, b


def load_balancing_loss(p: torch.Tensor, b: torch.Tensor, downsample_factor: float) -> torch.Tensor:
    """H-Net Eq. (10) ratio loss."""
    if p.shape[1] < 2:
        return p.new_zeros(())
    f_true = b.float().mean()
    g_prob = p.float().mean()
    n = float(downsample_factor)
    if n <= 1:
        raise ValueError("downsample_factor must be > 1")
    return ((1 - f_true) * (1 - g_prob) + f_true * g_prob * (n - 1)) * n / (n - 1)


def chunk_rate_loss(keep_rate: torch.Tensor, target_keep: float) -> torch.Tensor:
    return (keep_rate - target_keep).pow(2)


ratio_loss = lambda p, b: load_balancing_loss(p, b, 4.57)  # noqa: E731


def chunk(x: torch.Tensor, b: torch.Tensor):
    """Select boundary positions -> `(chunk_seq, index_map, n_chunks)`."""
    keep = b.bool()
    tmax = max(int(keep.sum(1).max().item()), 1)
    B, T, D = x.shape
    out = x.new_zeros(B, tmax, D)
    idx = torch.zeros(B, T, dtype=torch.long, device=x.device)
    for i in range(B):
        sel = keep[i].nonzero(as_tuple=True)[0]
        m = sel.numel()
        out[i, :m] = x[i, sel]
        idx[i] = (torch.cumsum(keep[i].long(), 0) - 1).clamp(min=0)
    return out, idx, tmax


def chunk_start_positions(b: torch.Tensor) -> torch.Tensor:
    pos = torch.arange(b.shape[1], device=b.device).unsqueeze(0).expand_as(b)
    return torch.where(b.bool(), pos, torch.full_like(pos, -1)).cummax(dim=1).values


def dechunk_weight(p_sel):
    return p_sel


def dechunk_weight_is_one() -> bool:
    return False


# ---- EMA Chunk Smoothing (Triton + exact Python reference) -------------------

def smooth_chunks_ref(x: torch.Tensor, p_starts: torch.Tensor) -> torch.Tensor:
    x_f, p_f = x.float(), p_starts.float()
    B, M, D = x_f.shape
    prev = x_f.new_zeros(B, D)
    outs = []
    for m in range(M):
        pm = p_f[:, m : m + 1]
        prev = pm * x_f[:, m] + (1.0 - pm) * prev
        outs.append(prev)
    return torch.stack(outs, dim=1) if M > 0 else x_f.new_zeros(B, 0, D)


def smooth_chunks_bwd_ref(
    x: torch.Tensor, p_starts: torch.Tensor, z: torch.Tensor, gz: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    x_f, p_f, z_f, gz_f = x.float(), p_starts.float(), z.float(), gz.float()
    B, M, D = x_f.shape
    gx, gp = torch.zeros_like(x_f), torch.zeros_like(p_f)
    g_next = x_f.new_zeros(B, D)
    for m in range(M - 1, -1, -1):
        pm = p_f[:, m : m + 1]
        g_tot = gz_f[:, m] + g_next
        gx[:, m] = pm * g_tot
        z_prev = z_f[:, m - 1] if m > 0 else x_f.new_zeros(B, D)
        gp[:, m] = (g_tot * (x_f[:, m] - z_prev)).sum(dim=-1)
        g_next = (1.0 - pm) * g_tot
    return gx.to(x.dtype), gp.to(p_starts.dtype)


if _HAVE_TRITON:

    @triton.jit
    def _smooth_fwd_kernel(
        x_ptr, p_ptr, z_ptr, M, D, stride_xb, stride_xm, stride_pb, stride_pm, BLOCK_D: tl.constexpr
    ):
        b, d_blk = tl.program_id(0), tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        x_base, z_base = x_ptr + b * stride_xb + offs_d, z_ptr + b * stride_xb + offs_d
        p_base = p_ptr + b * stride_pb
        prev = tl.zeros([BLOCK_D], dtype=tl.float32)
        for m in range(M):
            pm = tl.load(p_base + m * stride_pm).to(tl.float32)
            xm = tl.load(x_base + m * stride_xm, mask=mask_d, other=0.0).to(tl.float32)
            prev = pm * xm + (1.0 - pm) * prev
            tl.store(z_base + m * stride_xm, prev, mask=mask_d)

    @triton.jit
    def _smooth_bwd_kernel(
        x_ptr, p_ptr, z_ptr, gz_ptr, gx_ptr, gp_part_ptr, M, D,
        stride_xb, stride_xm, stride_pb, stride_pm, stride_gpb, stride_gpk, BLOCK_D: tl.constexpr,
    ):
        b, d_blk = tl.program_id(0), tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        x_base, z_base = x_ptr + b * stride_xb + offs_d, z_ptr + b * stride_xb + offs_d
        gz_base, gx_base = gz_ptr + b * stride_xb + offs_d, gx_ptr + b * stride_xb + offs_d
        p_base = p_ptr + b * stride_pb
        gp_base = gp_part_ptr + b * stride_gpb + d_blk * stride_gpk
        g_next = tl.zeros([BLOCK_D], dtype=tl.float32)
        for step in range(M):
            m = M - 1 - step
            pm = tl.load(p_base + m * stride_pm).to(tl.float32)
            gzm = tl.load(gz_base + m * stride_xm, mask=mask_d, other=0.0).to(tl.float32)
            xm = tl.load(x_base + m * stride_xm, mask=mask_d, other=0.0).to(tl.float32)
            g_tot = gzm + g_next
            tl.store(gx_base + m * stride_xm, pm * g_tot, mask=mask_d)
            z_prev = tl.load(z_base + (m - 1) * stride_xm, mask=mask_d, other=0.0).to(tl.float32) if m > 0 else tl.zeros([BLOCK_D], dtype=tl.float32)
            tl.store(gp_base + m, tl.sum(tl.where(mask_d, g_tot * (xm - z_prev), 0.0), axis=0))
            g_next = (1.0 - pm) * g_tot

    @torch.library.triton_op("prosium::smooth_chunks", mutates_args={})
    def smooth_chunks_op(x: torch.Tensor, p_starts: torch.Tensor) -> torch.Tensor:
        x_f, p_f = x.float().contiguous(), p_starts.float().contiguous()
        B, M, D = x_f.shape
        z = torch.empty_like(x_f)
        if M > 0:
            grid = lambda meta: (B, triton.cdiv(D, meta["BLOCK_D"]))
            torch.library.wrap_triton(_smooth_fwd_kernel)[grid](
                x_f, p_f, z, M, D, x_f.stride(0), x_f.stride(1), p_f.stride(0), p_f.stride(1), BLOCK_D=256
            )
        return z

    @smooth_chunks_op.register_kernel("cpu")
    def _smooth_chunks_cpu(x: torch.Tensor, p_starts: torch.Tensor) -> torch.Tensor:
        return smooth_chunks_ref(x, p_starts)

    @torch.library.triton_op("prosium::smooth_chunks_bwd", mutates_args={})
    def smooth_chunks_bwd_op(
        x: torch.Tensor, p_starts: torch.Tensor, z: torch.Tensor, gz: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_f, p_f, z_f, gz_f = x.float().contiguous(), p_starts.float().contiguous(), z.float().contiguous(), gz.float().contiguous()
        B, M, D = x_f.shape
        gx = torch.zeros_like(x_f)
        BLOCK_D = 256
        n_d_blocks = (D + BLOCK_D - 1) // BLOCK_D
        gp_part = torch.zeros((B, n_d_blocks, M), device=x_f.device, dtype=torch.float32)
        if M > 0:
            grid = lambda meta: (B, triton.cdiv(D, meta["BLOCK_D"]))
            torch.library.wrap_triton(_smooth_bwd_kernel)[grid](
                x_f, p_f, z_f, gz_f, gx, gp_part, M, D,
                x_f.stride(0), x_f.stride(1), p_f.stride(0), p_f.stride(1),
                gp_part.stride(0), gp_part.stride(1), BLOCK_D=BLOCK_D,
            )
        return gx.to(x.dtype), gp_part.sum(dim=1).to(p_starts.dtype)

    @smooth_chunks_bwd_op.register_kernel("cpu")
    def _smooth_chunks_bwd_cpu(x, p_starts, z, gz):
        return smooth_chunks_bwd_ref(x, p_starts, z, gz)

    def _smooth_setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0], inputs[1], output)

    def _smooth_backward(ctx, gz: torch.Tensor):
        return smooth_chunks_bwd_op(*ctx.saved_tensors, gz)

    smooth_chunks_op.register_autograd(_smooth_backward, setup_context=_smooth_setup_context)


def smooth_chunks_fast(x: torch.Tensor, p_starts: torch.Tensor) -> torch.Tensor:
    return smooth_chunks_op(x, p_starts) if _HAVE_TRITON else smooth_chunks_ref(x, p_starts)


# ---- Linear-Attention Mixers (fla) -------------------------------------------

class _FLAMixer(nn.Module):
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
            raise NotImplementedError("hybrid linear mixers do not support cross-pass/shared KV decoding")
        return self._run(x, cache=cache)


class GatedDeltaNetMixer(_FLAMixer):
    def __init__(self, d_model: int, layer_idx: int | None = None):
        super().__init__()
        from fla.layers import GatedDeltaNet
        self.mixer = GatedDeltaNet(
            hidden_size=d_model, head_dim=64, num_heads=max(1, d_model // 64),
            expand_v=2, layer_idx=layer_idx,
        )


class GLAMixer(_FLAMixer):
    def __init__(self, d_model: int, layer_idx: int | None = None):
        super().__init__()
        from fla.layers import GatedLinearAttention
        self.mixer = GatedLinearAttention(
            hidden_size=d_model, num_heads=max(1, d_model // 64),
            expand_k=0.5, expand_v=1.0, use_short_conv=True, layer_idx=layer_idx,
        )


class Mamba2Mixer(_FLAMixer):
    def __init__(self, d_model: int, layer_idx: int | None = None):
        super().__init__()
        from fla.layers import mamba2 as _m2
        if not (
            _m2.is_fast_path_available
            and _m2.mamba_chunk_scan_combined is not None
            and _m2.mamba_split_conv1d_scan_combined is not None
            and _m2.causal_conv1d_fn is not None
        ):
            raise RuntimeError("Mamba2 fast-path CUDA/Triton SSD kernel unavailable; refusing naive fallback")
        self.mixer = _m2.Mamba2(
            hidden_size=d_model, head_dim=64, expand=2, state_size=64,
            n_groups=1, conv_kernel=4, chunk_size=64, rmsnorm=True,
            layer_idx=layer_idx, backend="cuda",
        )


def make_linear_mixer(kind: str, d_model: int, layer_idx: int | None = None):
    cls = {"gdn": GatedDeltaNetMixer, "gla": GLAMixer, "mamba2": Mamba2Mixer}.get(kind)
    if cls is None:
        raise ValueError(f"unknown linear mixer {kind!r}")
    return cls(d_model, layer_idx)


# ---- ByteEngram (causal suffix n-gram memory) --------------------------------

_HEAD_SEEDS = (
    0x517CC1B727220A95, 0x2545F4914F6CDD1D, 0x4CF5AD432745937F, 0x369DEA0F31A53F85,
    0x6A09E667F3BCC909, 0x3C6EF372FE94F82B, 0x510E527FADE682D1, 0x1F83D9ABFB41BD6B,
)
_STEP_MULTS = (
    0x27D4EB2F165667C5, 0x165667B19E3779F9, 0x61C8864680B583EB, 0x3243F6A8885A308D,
    0x4B72E682A54FF53A, 0x13198A2E03707344, 0x243F6A8885A308D3, 0x5BE0CD19137E2179,
)
_FINAL_MIX = 0x369DEA0F31A53F85


def _is_prime(n: int) -> bool:
    if n < 2 or (n % 2 == 0 and n != 2):
        return False
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def select_head_primes(total_target: int, n_heads: int) -> list[int]:
    assert n_heads >= 1
    cand = max(17, total_target // n_heads) | 1
    primes: list[int] = []
    while len(primes) < n_heads:
        if _is_prime(cand):
            primes.append(cand)
        cand += 2
    return primes


def gather_chunk_hash_ids(
    hash_ids: torch.Tensor, b: torch.Tensor, bucket: int = 1, tmax: int | None = None
) -> torch.Tensor:
    keep = b.bool()
    B, T, H = hash_ids.shape
    if tmax is None:
        tmax = int(keep.sum(1).clamp_min(1).max().item())
        if bucket > 1:
            tmax = min(T, ((tmax + bucket - 1) // bucket) * bucket)
    rank = torch.cumsum(keep.long(), dim=1) - 1
    dst = torch.where(keep & (rank >= 0) & (rank < tmax), rank, tmax)
    return hash_ids.new_zeros(B, tmax + 1, H).scatter(
        1, dst.unsqueeze(-1).expand(-1, -1, H), hash_ids
    )[:, :tmax, :]


class ByteEngram(nn.Module):
    """Hashed suffix byte n-gram lookup + Q/K RMSNorm sigmoid gate + causal Conv1d."""

    def __init__(
        self, d_model: int, vocab_size_target: int = 262144, head_dim: int = 32,
        heads_per_ngram: int = 2, orders: tuple[int, ...] = (2, 3, 4, 6), conv_kernel: int = 4,
    ):
        super().__init__()
        assert d_model > 0 and head_dim > 0 and heads_per_ngram >= 1 and orders and all(o >= 1 for o in orders)
        self.d_model, self.head_dim = d_model, head_dim
        self.heads_per_ngram = heads_per_ngram
        self.orders = tuple(int(o) for o in orders)
        self.max_order = max(self.orders)
        self.conv_kernel = int(conv_kernel)
        self.n_heads = len(self.orders) * self.heads_per_ngram

        primes = select_head_primes(vocab_size_target, self.n_heads)
        self.primes_list = list(primes)
        offsets, acc = [], 0
        for p in primes:
            offsets.append(acc)
            acc += p
        self.total_vocab = acc
        self.register_buffer("primes", torch.tensor(primes, dtype=torch.int64))
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.int64))

        self.head_orders, self.head_seeds, self.head_mults = [], [], []
        for idx_o, order in enumerate(self.orders):
            for idx_k in range(self.heads_per_ngram):
                h_i = idx_o * self.heads_per_ngram + idx_k
                self.head_orders.append(order)
                self.head_seeds.append(
                    (_HEAD_SEEDS[h_i % len(_HEAD_SEEDS)] + 0x9E3779B97F4A7C * (h_i // len(_HEAD_SEEDS)))
                    & 0x7FFFFFFFFFFFFFFF
                )
                self.head_mults.append((_STEP_MULTS[h_i % len(_STEP_MULTS)] | 1) & 0x7FFFFFFFFFFFFFFF)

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
            self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=self.conv_kernel, groups=d_model, bias=False)
            nn.init.zeros_(self.conv1d.weight)
        else:
            self.conv1d = None
        self.inv_sqrt_d = 1.0 / math.sqrt(d_model)

    @torch.no_grad()
    def hash_bytes(self, byte_idx: torch.Tensor) -> torch.Tensor:
        B, T = byte_idx.shape
        pad_len = self.max_order - 1
        padded = F.pad(byte_idx.to(torch.int64), (pad_len, 0), value=256)
        shifted = [padded[:, pad_len - d : pad_len - d + T] + 1 for d in range(self.max_order)]
        cols = []
        for h_i, (order, seed, mult, p) in enumerate(
            zip(self.head_orders, self.head_seeds, self.head_mults, self.primes_list)
        ):
            acc = torch.full((B, T), seed, dtype=torch.int64, device=byte_idx.device)
            tok_mult = self.head_mults[(h_i * 3 + 1) % len(self.head_mults)]
            for d in range(order - 1, -1, -1):
                acc = (acc * mult) ^ (shifted[d] * tok_mult)
                acc = acc ^ ((acc >> 29) & 0x3FFFFFFFF)
            acc = ((acc ^ ((acc >> 30) & 0x3FFFFFFFF)) * _FINAL_MIX) & 0x7FFFFFFFFFFFFFFF
            cols.append(acc % p)
        return torch.stack(cols, dim=-1)

    def forward(self, x: torch.Tensor, local_hash_ids: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        B, L, _ = x.shape
        emb = self.table(local_hash_ids + self.offsets.view(1, 1, self.n_heads)).reshape(
            B, L, self.n_heads * self.head_dim
        ).to(x.dtype)
        k, v = self.key_proj(emb), self.value_proj(emb)
        gate_logit = (self.norm_query(x).float() * self.norm_key(k).float()).sum(dim=-1, keepdim=True) * self.inv_sqrt_d
        gv = torch.sigmoid(gate_logit).to(v.dtype) * v
        if self.conv1d is None:
            return gv
        c_in = self.norm_conv(gv).transpose(1, 2)
        if cache is not None and self.conv_kernel > 1:
            need = self.conv_kernel - 1
            prev = cache.get("conv_state")
            if prev is None:
                prev = torch.zeros(B, self.d_model, need, device=c_in.device, dtype=c_in.dtype)
            c_win = torch.cat([prev, c_in], dim=2)
            cache["conv_state"] = c_win[:, :, -need:].detach()
            c_in = c_win
        elif self.conv_kernel > 1:
            c_in = F.pad(c_in, (self.conv_kernel - 1, 0))
        return gv + F.silu(self.conv1d(c_in)).transpose(1, 2)


# ---- Manifold-Constrained Hyper-Connections (mHC) ----------------------------

def sinkhorn_knopp(logits: torch.Tensor, iters: int = 10) -> torch.Tensor:
    log_m = logits.float()
    for _ in range(iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


class InnerHyperConnection(nn.Module):
    def __init__(self, d_model: int, n_passes: int, hc_count: int = 4, lowrank: int = 32, sinkhorn_iters: int = 10):
        super().__init__()
        assert d_model > 0 and n_passes >= 1 and hc_count > 1 and lowrank > 0 and sinkhorn_iters >= 1
        self.d_model, self.n_passes = int(d_model), int(n_passes)
        self.hc_count, self.lowrank, self.sinkhorn_iters = int(hc_count), int(lowrank), int(sinkhorn_iters)
        self.norm = nn.RMSNorm(self.d_model)
        out_dim = self.hc_count * self.hc_count + 2 * self.hc_count
        self.down = nn.ModuleList([nn.Linear(self.d_model, self.lowrank, bias=False) for _ in range(self.n_passes)])
        self.up = nn.ModuleList([nn.Linear(self.hc_count * self.lowrank, out_dim, bias=False) for _ in range(self.n_passes)])
        for m in list(self.down) + list(self.up):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        self.alpha_pre = nn.Parameter(torch.full((self.n_passes,), 0.05))
        self.alpha_post = nn.Parameter(torch.full((self.n_passes,), 0.05))
        self.alpha_res = nn.Parameter(torch.full((self.n_passes,), 0.05))
        b_pre = torch.zeros(self.n_passes, self.hc_count)
        b_post = torch.full((self.n_passes, self.hc_count), -0.5)
        for r in range(self.n_passes):
            b_pre[r, r % self.hc_count] = 1.5
            b_post[r, r % self.hc_count] = 1.5
        self.b_pre = nn.Parameter(b_pre)
        self.b_post = nn.Parameter(b_post)
        self.b_res = nn.Parameter(4.0 * torch.eye(self.hc_count).unsqueeze(0).repeat(self.n_passes, 1, 1))
        self.exit_logits = nn.Parameter(torch.zeros(self.hc_count))
        for p in (self.alpha_pre, self.alpha_post, self.alpha_res, self.b_pre, self.b_post, self.b_res, self.exit_logits):
            p._no_weight_decay = True

    def expand(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(2).expand(-1, -1, self.hc_count, -1)

    def routing(self, H: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M, C, _ = H.shape
        u = self.down[r](self.norm(H)).reshape(B, M, C * self.lowrank)
        d_pre, d_post, d_res = self.up[r](u).float().split((C, C, C * C), dim=-1)
        H_pre = F.softmax(self.alpha_pre[r].float() * d_pre + self.b_pre[r].float(), dim=-1)
        H_post = 2.0 * torch.sigmoid(self.alpha_post[r].float() * d_post + self.b_post[r].float())
        H_res = sinkhorn_knopp(self.alpha_res[r].float() * d_res.view(B, M, C, C) + self.b_res[r].float(), iters=self.sinkhorn_iters)
        return H_pre, H_post, H_res

    def read(self, H: torch.Tensor, H_pre: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bmc,bmcd->bmd", H_pre.to(H.dtype), H)

    def write(self, H: torch.Tensor, step: torch.Tensor, H_post: torch.Tensor, H_res: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        H_mixed = torch.einsum("bmij,bmjd->bmid", H_res.to(H.dtype), H)
        delta_h = (H_mixed - H) + H_post.to(H.dtype).unsqueeze(-1) * step.unsqueeze(2)
        return H + active * delta_h

    def collapse(self, H: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.exit_logits.float(), dim=0).to(H.dtype)
        return torch.einsum("c,bmcd->bmd", w, H)
