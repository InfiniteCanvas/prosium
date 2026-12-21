"""H-NeNeNet (`HNetV5ByteLM`) — 1-stage and 2-stage dynamic chunking + looped inner network."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from attention import (
    FlexWindowedAttention,
    MSA2BlockSparseAttention,
    SharedKVMQAAttention,
    WindowedAttention,
    get_kv_block_mask,
)
from common import amp_ctx as _amp_ctx, no_amp_ctx as _no_amp_ctx
from hnet_ops import (
    ByteEngram,
    FFN,
    InnerHyperConnection,
    Router,
    _heads,
    chunk,
    gather_chunk_hash_ids,
    load_balancing_loss,
    make_linear_mixer,
    make_rmsnorm,
    smooth_chunks_fast,
)
from moe import FineGrainedMoEFFN


@dataclass
class HNetV5Config:
    n_stages: int = 2
    d_outer: int = 512
    d_middle: int = 768
    d_inner: int = 1536
    outer_layers: int = 8
    middle_layers: int = 12
    inner_layers: int = 12
    decoder_layers: int = 8
    inner_loops: int = 2
    window: int = 256
    window_stage1: int = 32
    layer_scale_init: float = 0.0
    center_stage1: bool = True
    center_inner: bool = False
    mixer_kind: str = "attn"          # "attn" | "gdn" | "gla" | "mamba2"
    mixer_pattern: str = "A"
    inner_pattern: str = "A"
    loop_kv_sharing: bool = False
    loop_local_window: int = 8
    block_size: int = 1024
    stage0_downsample_factor: float = 4.57
    stage1_downsample_factor: float = 8.0
    ratio_loss_weight: float = 0.03
    router_tie_outer: bool = False
    router_tie_middle: bool = False
    inner_gate_init: float = 0.0
    inner_act: bool = False
    inner_act_min: int = 1
    inner_act_cond: bool = False
    act_price_min: float = 0.002
    act_price_max: float = 0.05
    inner_stop_scalar: bool = False
    inner_lookback: int = 0
    chunk_recon: bool = False
    chunk_recon_weight: float = 0.5
    chunk_recon_max_offset: int = 64
    inner_stop_global: bool = False
    inner_stop_weighted: bool = False
    inner_stop_argmax: bool = False
    act_min_final: int = 1
    inner_stop_correctness: bool = False
    inner_stop_convergence: bool = False
    conv_tau: float = 0.15
    act_poll_temp: float = 1.0
    act_ponder_weight: float = 0.0
    inner_latent_init: str = "input"
    inner_input_each_pass: bool = False
    inner_input_mix: bool = False
    inner_orthogonal_write: bool = False
    inner_write_norm: bool = False
    inner_proj: bool = False
    inner_state_norm: bool = False
    middle_residual_rank: int = 0
    middle_residual_off: bool = False
    inner_pre_blocks: int = 0
    inner_post_blocks: int = 0
    inner_frame_pattern: str = "GGGA"
    residual_fp32: bool = True
    ffn_mult: float = 3.6
    ffn_align: int = 0
    chunk_bucket: int = 1
    flex_kv_sharing: bool = False
    loop_pos_std: float = 0.10
    lr_multipliers: tuple = (3.0, 1.7, 0.9)
    flex_attention: bool = False
    stage0_pattern: str = ""
    stage0_window: int = -1
    stage0_encoder_layers: int = -1
    stage0_decoder_layers: int = -1
    next_chunk_head: bool = False
    next_chunk_bytes: int = 8
    next_chunk_weight: float = 0.2
    engram_mode: str = "none"
    engram_vocab_size: int = 262144
    engram_head_dim: int = 32
    engram_heads_per_ngram: int = 2
    engram_orders: tuple[int, ...] = (2, 3, 4, 6)
    engram_conv_kernel: int = 4
    hc_count: int = 1
    hc_lowrank: int = 32
    hc_sinkhorn_iters: int = 10
    zero_centered_norm: bool = False
    qk_norm: bool = False
    qk_norm_wd: bool = False
    shared_kv_mqa: bool = False
    kv_heads: int = 1
    kv_rope_dim: int = 32
    kv_nope_dim: int = 96
    moe_experts: int = 0
    moe_top_k: int = 2
    moe_shared_experts: int = 1
    moe_expert_hidden: int = 384
    moe_router_mode: str = "shared"
    moe_bias_lr: float = 1e-3
    moe_z_loss_weight: float = 1e-4
    msa2_sparse: bool = False
    msa2_block_len: int = 16
    msa2_pool_factor: int = 4
    msa2_idx_heads: int = 4
    msa2_idx_dim: int = 32
    msa2_local_blocks: int = 2
    msa2_top_k_blocks: int = 16
    msa2_lookahead: int = 1
    msa2_idx_loss_weight: float = 0.05

    @classmethod
    def small(cls) -> "HNetV5Config":
        return cls(
            d_outer=256, d_middle=448, d_inner=768,
            outer_layers=4, middle_layers=6, inner_layers=10, decoder_layers=4,
            inner_loops=4, window=256, block_size=1024,
            stage0_downsample_factor=4.57, stage1_downsample_factor=8.0,
            ratio_loss_weight=0.03, residual_fp32=True,
            ffn_mult=3.6, loop_pos_std=0.10, lr_multipliers=(3.0, 1.7, 0.9),
        )


def chunk_fast(x, b, bucket: int = 1):
    """Vectorised equivalent of `chunk` using trash-slot scatter (no `nonzero` sync)."""
    keep = b.bool()
    B, T, D = x.shape
    tmax = keep.sum(1).clamp_min(1).max().item()
    if bucket > 1:
        tmax = min(T, ((tmax + bucket - 1) // bucket) * bucket)
    torch._check(tmax >= 1)
    torch._check(tmax <= T)
    rank = torch.cumsum(keep.long(), dim=1) - 1
    idx = rank.clamp(min=0)
    dst = torch.where(keep & (rank >= 0) & (rank < tmax), rank, tmax)
    out = x.new_zeros(B, tmax + 1, D).scatter(1, dst.unsqueeze(-1).expand(-1, -1, D), x)[:, :tmax, :]
    return out, idx, tmax


def chunk_start_probs(p, b, n_chunks):
    keep = b.bool()
    rank = torch.cumsum(keep.long(), dim=1) - 1
    dst = torch.where(keep & (rank >= 0) & (rank < n_chunks), rank, n_chunks)
    return p.new_ones((p.shape[0], n_chunks + 1)).scatter(1, dst, p)[:, :n_chunks]


def smooth_chunks(x, p_starts):
    return smooth_chunks_fast(x, p_starts)


def ste_weight(p_sel):
    return p_sel + (1.0 - p_sel).detach()


def dechunk(x, idx, p, b):
    x, p64 = x.float(), p.float()
    zbar = smooth_chunks(x, chunk_start_probs(p64, b, x.shape[1]))
    gathered = zbar.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    c = torch.where(b > 0.5, p64, 1.0 - p64)
    return ste_weight(c).unsqueeze(-1) * gathered


class RMSBlock(nn.Module):
    """Pre-norm mixer + SwiGLU/MoE FFN block."""

    def __init__(self, d_model: int, block_size: int, window: int, mult: float = 3.6,
                 flex: bool = False, ls_init: float = 0.0, mixer: str = "attn",
                 layer_idx: int | None = None, residual_fp32: bool = False,
                 ffn_align: int = 0, flex_kv_sharing: bool = False,
                 zero_centered_norm: bool = False, qk_norm: bool = False,
                 qk_norm_wd: bool = False, shared_kv_mqa: bool = False,
                 kv_heads: int = 1, kv_rope_dim: int = 32, kv_nope_dim: int = 96,
                 moe_experts: int = 0, moe_top_k: int = 2, moe_shared_experts: int = 1,
                 moe_expert_hidden: int = 384, moe_n_passes: int = 1,
                 moe_router_mode: str = "shared", moe_bias_lr: float = 1e-3,
                 moe_z_loss_weight: float = 1e-4, msa2_sparse: bool = False,
                 msa2_block_len: int = 16, msa2_pool_factor: int = 4,
                 msa2_idx_heads: int = 4, msa2_idx_dim: int = 32,
                 msa2_local_blocks: int = 2, msa2_top_k_blocks: int = 16,
                 msa2_idx_loss_weight: float = 0.05):
        super().__init__()
        self.residual_fp32, self.mixer_kind = residual_fp32, mixer
        self.norm1 = make_rmsnorm(d_model, zero_centered=zero_centered_norm, allow_wd=zero_centered_norm)
        if mixer != "attn":
            self.attn = make_linear_mixer(mixer, d_model, layer_idx=layer_idx)
        elif msa2_sparse and window < 0:
            self.attn = MSA2BlockSparseAttention(
                d_model, _heads(d_model), max(block_size, 8192), window=window,
                qk_norm=qk_norm, zero_centered_norm=zero_centered_norm, qk_norm_wd=qk_norm_wd,
                shared_kv_mqa=shared_kv_mqa, kv_heads=kv_heads, kv_rope_dim=kv_rope_dim,
                kv_nope_dim=kv_nope_dim, block_len=msa2_block_len, pool_factor=msa2_pool_factor,
                idx_heads=msa2_idx_heads, idx_dim=msa2_idx_dim, local_blocks=msa2_local_blocks,
                top_k_blocks=msa2_top_k_blocks, idx_loss_weight=msa2_idx_loss_weight,
            )
        elif shared_kv_mqa and window < 0:
            self.attn = SharedKVMQAAttention(
                d_model, _heads(d_model), max(block_size, 2048),
                kv_heads=kv_heads, kv_rope_dim=kv_rope_dim, kv_nope_dim=kv_nope_dim,
                window=window, qk_norm=qk_norm, zero_centered_norm=zero_centered_norm,
                qk_norm_wd=qk_norm_wd, flex_kv_sharing=flex_kv_sharing,
            )
        else:
            use_flex = flex and (window >= 16 or flex_kv_sharing)
            cls = FlexWindowedAttention if use_flex else WindowedAttention
            attn_block = block_size if window > 0 else max(block_size, 2048)
            kw = dict(window=window, qk_norm=qk_norm, zero_centered_norm=zero_centered_norm, qk_norm_wd=qk_norm_wd)
            if use_flex and flex_kv_sharing and window < 0:
                kw["flex_kv_sharing"] = True
            self.attn = cls(d_model, _heads(d_model), attn_block, **kw)
        self.norm2 = make_rmsnorm(d_model, zero_centered=zero_centered_norm, allow_wd=zero_centered_norm)
        if moe_experts > 0:
            self.ffn = FineGrainedMoEFFN(
                d_model, num_experts=moe_experts, top_k=moe_top_k, shared_experts=moe_shared_experts,
                expert_hidden=moe_expert_hidden, n_passes=moe_n_passes, router_mode=moe_router_mode,
                bias_lr=moe_bias_lr, z_loss_weight=moe_z_loss_weight, align=ffn_align,
            )
        else:
            self.ffn = FFN(d_model, mult, align=ffn_align)
        self.ls1 = nn.Parameter(torch.full((d_model,), float(ls_init))) if ls_init > 0 else None
        self.ls2 = nn.Parameter(torch.full((d_model,), float(ls_init))) if ls_init > 0 else None

    def forward(self, x, cache=None, shared=None, window_override=None,
                return_kv: bool = False, pass_idx: int = 0, lookahead_x=None):
        _la = {"lookahead_x": lookahead_x} if isinstance(self.attn, MSA2BlockSparseAttention) else {}
        res = x.float() if self.residual_fp32 else x
        attn_out = self.attn(self.norm1(res), cache=cache, shared=shared,
                             window_override=window_override, return_kv=return_kv, **_la)
        a, kv_cap = attn_out if return_kv else (attn_out, None)
        if self.residual_fp32:
            a = a.float()
        res = res + (a * self.ls1 if self.ls1 is not None else a)
        f = self.ffn(self.norm2(res), pass_idx=pass_idx)
        if self.residual_fp32:
            f = f.float()
        out = res + (f * self.ls2 if self.ls2 is not None else f)
        return (out, kv_cap) if return_kv else out


class PadTo(nn.Module):
    def __init__(self, d_from: int, d_to: int):
        super().__init__()
        if d_to < d_from:
            raise ValueError(f"cannot pad down: {d_from} -> {d_to}")
        self.delta = d_to - d_from
        self.pad = nn.Parameter(torch.zeros(self.delta)) if self.delta else None

    def forward(self, x):
        if self.pad is None:
            return x
        return torch.cat([x, self.pad.to(x.dtype).expand(*x.shape[:-1], self.delta)], dim=-1)


def inner_block_kinds(pattern: str, linear_kind: str, n: int) -> list[str]:
    pattern = pattern or "A"
    return ["attn" if pattern[i % len(pattern)].upper() == "A" else linear_kind for i in range(n)]


def _act_stats(t: torch.Tensor, act_min: int, n_passes: int) -> dict:
    flat = t.flatten()
    return {
        "mean": float(flat.mean()),
        "std": float(flat.std()) if flat.numel() > 1 else 0.0,
        "p10": float(flat.quantile(0.1)), "p50": float(flat.quantile(0.5)), "p90": float(flat.quantile(0.9)),
        "frac_at_min": float((flat <= act_min + 1e-3).float().mean()),
        "frac_at_max": float((flat >= n_passes - 1e-3).float().mean()),
    }


class InnerLoopedNet(nn.Module):
    """Innermost stage: shared blocks applied R times, gated, then RMSNorm + truncation."""

    def __init__(self, cfg: HNetV5Config, d_parent: int):
        super().__init__()
        self.d_parent, self.d = d_parent, cfg.d_inner
        self.residual_fp32 = bool(cfg.residual_fp32)
        self.kv_sharing, self.local_window = cfg.loop_kv_sharing, cfg.loop_local_window
        self.use_proj = bool(cfg.inner_proj)
        self.state_norm = bool(cfg.inner_state_norm)
        if self.use_proj:
            self.pad = None
            self.proj_in = nn.Linear(d_parent, self.d, bias=False)
            self.in_norm = make_rmsnorm(self.d, zero_centered=cfg.zero_centered_norm, allow_wd=cfg.zero_centered_norm)
            self.proj_out = nn.Linear(self.d, d_parent, bias=False)
        else:
            self.pad = PadTo(d_parent, self.d)
            self.proj_in = self.in_norm = self.proj_out = None

        pattern = cfg.inner_pattern or "A"
        kinds = inner_block_kinds(pattern, cfg.mixer_kind, cfg.inner_layers)
        self.is_attn = [k == "attn" for k in kinds]
        self.has_msa2 = bool(cfg.msa2_sparse)
        self.msa2_lookahead = int(cfg.msa2_lookahead)
        shared_kw = dict(
            flex=cfg.flex_attention, ls_init=cfg.layer_scale_init,
            residual_fp32=cfg.residual_fp32, ffn_align=cfg.ffn_align,
            zero_centered_norm=cfg.zero_centered_norm, qk_norm=cfg.qk_norm, qk_norm_wd=cfg.qk_norm_wd,
            shared_kv_mqa=cfg.shared_kv_mqa, kv_heads=cfg.kv_heads, kv_rope_dim=cfg.kv_rope_dim,
            kv_nope_dim=cfg.kv_nope_dim,
        )
        self.blocks = nn.ModuleList([
            RMSBlock(
                self.d, cfg.block_size, -1, cfg.ffn_mult, mixer=k, layer_idx=i,
                flex_kv_sharing=bool(cfg.flex_kv_sharing and cfg.loop_kv_sharing),
                moe_experts=cfg.moe_experts, moe_top_k=cfg.moe_top_k,
                moe_shared_experts=cfg.moe_shared_experts, moe_expert_hidden=cfg.moe_expert_hidden,
                moe_n_passes=cfg.inner_loops, moe_router_mode=cfg.moe_router_mode,
                moe_bias_lr=cfg.moe_bias_lr, moe_z_loss_weight=cfg.moe_z_loss_weight,
                msa2_sparse=self.has_msa2, msa2_block_len=cfg.msa2_block_len,
                msa2_pool_factor=cfg.msa2_pool_factor, msa2_idx_heads=cfg.msa2_idx_heads,
                msa2_idx_dim=cfg.msa2_idx_dim, msa2_local_blocks=cfg.msa2_local_blocks,
                msa2_top_k_blocks=cfg.msa2_top_k_blocks,
                msa2_idx_loss_weight=float(cfg.msa2_idx_loss_weight) / max(1, int(cfg.inner_loops)),
                **shared_kw,
            )
            for i, k in enumerate(kinds)
        ])
        frame_kinds = inner_block_kinds(cfg.inner_frame_pattern or "A", cfg.mixer_kind, max(cfg.inner_pre_blocks, cfg.inner_post_blocks))
        self.pre_blocks = nn.ModuleList([RMSBlock(self.d, cfg.block_size, -1, cfg.ffn_mult, mixer=frame_kinds[i % len(frame_kinds)], layer_idx=100 + i, **shared_kw) for i in range(cfg.inner_pre_blocks)])
        self.post_blocks = nn.ModuleList([RMSBlock(self.d, cfg.block_size, -1, cfg.ffn_mult, mixer=frame_kinds[i % len(frame_kinds)], layer_idx=100 + i, **shared_kw) for i in range(cfg.inner_post_blocks)])
        self.inner_pattern = pattern
        self.loop_norm = make_rmsnorm(self.d, zero_centered=cfg.zero_centered_norm, allow_wd=cfg.zero_centered_norm)
        gen = torch.Generator().manual_seed(20261127)
        self.register_buffer("loop_pos", torch.randn(cfg.inner_loops, self.d, generator=gen) * cfg.loop_pos_std)

        self.latent_init = str(cfg.inner_latent_init)
        self.input_each_pass, self.input_mix = bool(cfg.inner_input_each_pass), bool(cfg.inner_input_mix)
        if self.latent_init == "zero" and not self.input_each_pass:
            raise ValueError("inner_latent_init='zero' needs inner_input_each_pass=True")
        self.input_proj = nn.Linear(self.d, self.d, bias=False) if self.input_each_pass else None
        self.input_mix_logit = nn.Parameter(torch.tensor(-2.0)) if self.input_mix else None
        self.orthogonal_write, self.write_norm = bool(cfg.inner_orthogonal_write), bool(cfg.inner_write_norm)
        self._passes_override = None
        self.gate = nn.Parameter(torch.full((cfg.inner_loops, self.d), float(cfg.inner_gate_init)))

        self.act = bool(cfg.inner_act)
        self.act_min = int(cfg.inner_act_min)
        self.act_min_final = int(cfg.act_min_final)
        self.act_min_now = self.act_min
        self.last_act = None
        self.stop_scalar = bool(cfg.inner_stop_scalar)
        self.stop_global, self.stop_weighted, self.stop_argmax = bool(cfg.inner_stop_global), bool(cfg.inner_stop_weighted), bool(cfg.inner_stop_argmax)
        self.poll_temp, self.stop_conv, self.stop_corr = float(cfg.act_poll_temp), bool(cfg.inner_stop_convergence), bool(cfg.inner_stop_correctness)
        self.conv_tau, self.last_conv = float(cfg.conv_tau), None
        if self.stop_scalar:
            if self.stop_conv or self.stop_corr:
                self.conv_head = nn.Linear(self.d, 1)
                nn.init.zeros_(self.conv_head.bias)
            if self.stop_weighted or self.stop_argmax:
                self.poll_head = nn.Linear(self.d, 1)
            self.stop_head = nn.Linear(self.d, 1)
            nn.init.zeros_(self.stop_head.weight)
            self.stop_bias = nn.Parameter(torch.full((cfg.inner_loops,), -2.0))
            self.stop_proj = nn.Linear(1, self.d)
            nn.init.normal_(self.stop_proj.weight, std=0.02)
            nn.init.zeros_(self.stop_proj.bias)
        if self.act:
            self.act_cond = bool(cfg.inner_act_cond)
            self.price_min, self.price_max = float(cfg.act_price_min), float(cfg.act_price_max)
            self.act_price = self.act_price_override = self.last_price = None
            if self.act_cond:
                self.price_proj = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 16))
                self.halt_head = nn.Sequential(nn.Linear(self.d + 16, 64), nn.SiLU(), nn.Linear(64, 1))
                nn.init.zeros_(self.halt_head[-1].weight)
                nn.init.zeros_(self.halt_head[-1].bias)
            else:
                self.halt_head = nn.Linear(self.d, 1)
                nn.init.zeros_(self.halt_head.weight)
                nn.init.zeros_(self.halt_head.bias)
            self.halt_bias = nn.Parameter(torch.zeros(cfg.inner_loops))

        self.out_norm = make_rmsnorm(self.d, zero_centered=cfg.zero_centered_norm, allow_wd=cfg.zero_centered_norm)
        self.hc_count = int(cfg.hc_count)
        if self.hc_count > 1:
            assert not self.act and not self.stop_scalar and not self.input_mix, "hc_count > 1 requires fixed-R mode"
            self.hc = InnerHyperConnection(self.d, cfg.inner_loops, self.hc_count, cfg.hc_lowrank, cfg.hc_sinkhorn_iters)
        else:
            self.hc = None
        if cfg.center_inner:
            self.register_buffer("out_center", torch.zeros(self.d))
        else:
            self.out_center = None

    def _exit_proj(self, state):
        out_vec = self.out_norm(state)
        return self.proj_out(out_vec) if self.use_proj else out_vec[..., : self.d_parent]

    def forward(self, z):
        x = (self.in_norm(self.proj_in(z)).to(z.dtype if not self.residual_fp32 else None)) if self.use_proj else self.pad(z)
        for blk in self.pre_blocks:
            x = blk(x)
        m = torch.zeros_like(x) if self.latent_init == "zero" else (F.rms_norm(x.float(), (self.d,)).to(x.dtype) if self.state_norm else x)
        x_read = self.input_proj(x) if self.input_proj is not None else None
        sharing, local_w, captured = self.kv_sharing and any(self.is_attn), self.local_window, None
        n_passes = self._passes_override or self.gate.shape[0]
        if self.stop_scalar:
            stop = torch.zeros(m.shape[0], 1 if self.stop_global else m.shape[1], 1, device=m.device, dtype=m.dtype)
            hist, incs = [], []
            acc_s, done, passes_s = torch.zeros_like(m), torch.zeros_like(stop), torch.zeros_like(stop)
        if self.act:
            remaining = torch.ones(m.shape[0], m.shape[1], 1, device=m.device, dtype=m.dtype)
            cum, acc, passes_used = torch.zeros_like(remaining), torch.zeros_like(m), torch.zeros_like(remaining)
        for blk in self.blocks:
            if isinstance(blk.ffn, FineGrainedMoEFFN):
                blk.ffn.last_aux_loss = None
            if isinstance(blk.attn, MSA2BlockSparseAttention):
                blk.attn.last_aux_loss = None
        h_hist: list[torch.Tensor] = []
        H = self.hc.expand(m) if self.hc is not None else None

        for r in range(n_passes):
            if H is not None:
                H_pre, H_post, H_res = self.hc.routing(H, r)
                m_in = self.hc.read(H, H_pre)
            elif self.input_mix and r > 0:
                alpha = torch.sigmoid(self.input_mix_logit).to(m.dtype)
                m_in = (1.0 - alpha) * m + alpha * x
            else:
                m_in = m
            h_in = self.loop_norm(m_in) + self.loop_pos[r]
            if not self.residual_fp32:
                h_in = h_in.to(m.dtype)
            if self.stop_scalar:
                h_in = h_in + self.stop_proj(stop)
            if x_read is not None:
                h_in = h_in + x_read
            la_x = h_hist[r - self.msa2_lookahead] if (self.has_msa2 and self.msa2_lookahead > 0 and r >= self.msa2_lookahead) else None
            out = h_in
            if r == 0 and sharing:
                caps = []
                for i, blk in enumerate(self.blocks):
                    if self.is_attn[i]:
                        out, kv_cap = blk(out, return_kv=True, pass_idx=r, lookahead_x=la_x)
                        caps.append(kv_cap)
                    else:
                        out = blk(out, pass_idx=r)
                        caps.append(None)
                captured = caps
            else:
                for i, blk in enumerate(self.blocks):
                    is_a = self.is_attn[i]
                    out = blk(
                        out,
                        shared=(captured[i] if (r > 0 and captured is not None and is_a) else None),
                        window_override=(None if (r == 0 or not sharing or not is_a) else local_w),
                        pass_idx=r, lookahead_x=la_x,
                    )
            if self.has_msa2:
                h_hist.append(h_in.detach())
            delta = out - h_in
            if self.orthogonal_write:
                hh = h_in / h_in.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                delta = delta - (delta * hh).sum(-1, keepdim=True) * hh
            if self.write_norm:
                delta = F.rms_norm(delta, (delta.shape[-1],))
            if not self.residual_fp32:
                delta = delta.to(m.dtype)

            if self.stop_scalar and not self.act:
                m = m + self.gate[r].to(m.dtype).unsqueeze(0).unsqueeze(0) * delta
                if r < self.act_min_now:
                    inc = torch.zeros_like(stop)
                else:
                    if self.stop_weighted or self.stop_argmax:
                        soft = torch.softmax(self.poll_head(out) / max(self.poll_temp, 1e-3), dim=1)
                        if self.stop_argmax:
                            hot = torch.zeros_like(soft).scatter_(1, soft.argmax(dim=1, keepdim=True), 1.0)
                            w = hot + soft - soft.detach()
                        else:
                            w = soft
                        src = (w * out).sum(dim=1, keepdim=True)
                        self.last_stop_weights = soft.detach()
                    else:
                        src = out.mean(dim=1, keepdim=True) if self.stop_global else out
                    inc = torch.sigmoid(self.conv_head(src)) if (self.stop_conv or self.stop_corr) else torch.sigmoid(self.stop_head(src) + self.stop_bias[r])
                hist.append(m)
                incs.append(inc)
                self.last_incs = incs
                new_stop = (stop + inc).clamp(max=1.0)
                just = ((new_stop >= 1.0) & (done < 0.5)).to(m.dtype)
                acc_s = acc_s + just * m
                done = torch.maximum(done, just)
                passes_s = passes_s + (1.0 - stop)
                stop = new_stop
            elif self.act:
                if self.act_cond:
                    if self.act_price_override is not None:
                        price = float(self.act_price_override)
                    elif self.act_price is not None:
                        price = float(self.act_price)
                    elif self.training:
                        price = math.exp(random.uniform(math.log(self.price_min), math.log(self.price_max)))
                    else:
                        price = self.price_max
                    self.last_price = price
                    pv = torch.tensor([[[price]]], device=out.device, dtype=out.dtype)
                    halt_in = torch.cat([out, self.price_proj(pv).expand(out.shape[0], out.shape[1], -1)], dim=-1)
                else:
                    halt_in = out
                p_halt = torch.sigmoid(self.halt_head(halt_in).squeeze(-1).unsqueeze(-1) + self.halt_bias[r])
                if r < self.act_min_now:
                    p_halt = torch.zeros_like(p_halt)
                if r == n_passes - 1:
                    p_halt = torch.ones_like(p_halt)
                halt_now = p_halt * remaining
                m_next = m + self.gate[r].unsqueeze(0).unsqueeze(0) * delta
                acc = acc + halt_now * m_next
                cum = cum + halt_now
                remaining = (1.0 - cum).clamp_min(0.0)
                passes_used = passes_used + remaining
                m = m + self.gate[r].unsqueeze(0).unsqueeze(0) * delta * (remaining > 1e-3).to(m.dtype)
            elif H is not None:
                step = self.gate[r].to(H.dtype).unsqueeze(0).unsqueeze(0) * delta
                H = self.hc.write(H, step, H_post, H_res, (self.gate[r].detach().abs().amax() > 0).to(H.dtype))
            else:
                m = m + self.gate[r].to(m.dtype).unsqueeze(0).unsqueeze(0) * delta
                if self.state_norm:
                    m = F.rms_norm(m.float(), (self.d,)).to(m.dtype)

        if H is not None:
            m = self.hc.collapse(H)
        if self.out_center is not None:
            if self.training:
                with torch.no_grad():
                    self.out_center.mul_(0.9).add_(m.detach().float().reshape(-1, m.shape[-1]).mean(0), alpha=0.1)
            m = m - self.out_center.to(m.dtype)
        for blk in self.post_blocks:
            m = blk(m)
        if self.stop_scalar and not self.act:
            if self.stop_conv and len(hist) > 1:
                tg, lo, rel_dbg = [], [], []
                d0 = (hist[1] - hist[0]).norm(dim=-1) + 1e-6
                for r in range(len(hist) - 1):
                    rel = (hist[r + 1] - hist[r]).norm(dim=-1) / d0
                    rel_dbg.append(rel.detach())
                    conv = (rel < self.conv_tau).to(m.dtype)
                    conv = conv.amin(dim=1, keepdim=True).unsqueeze(-1) if (self.stop_global or self.stop_weighted or self.stop_argmax) else conv.unsqueeze(-1)
                    tg.append(conv)
                    lo.append(incs[r])
                self.last_conv, self.last_conv_rel = (lo, tg), rel_dbg
            else:
                self.last_conv = None
            acc_s = acc_s + (1.0 - done) * m
            self.last_ponder = passes_s.mean()
            with torch.no_grad():
                self.last_act = _act_stats(passes_s, self.act_min, n_passes)
            return self._exit_proj(acc_s)
        if self.act:
            self.last_ponder = passes_used.mean()
            with torch.no_grad():
                self.last_act = _act_stats(passes_used, self.act_min, n_passes)
            return self._exit_proj(acc)
        return self._exit_proj(m)


class Stage(nn.Module):
    """One H-Net stage: enc -> enc_norm -> router -> chunk -> child -> dechunk+residual -> dec -> dec_norm."""

    def __init__(self, cfg: HNetV5Config, d_parent: int, d_stage: int, n_enc: int, n_dec: int,
                 child: nn.Module, window: int, center: bool = False, router_tie: bool = False,
                 stage_is_middle: bool = False, stage_pattern: str = ""):
        super().__init__()
        self.d_parent, self.d = d_parent, d_stage
        self.residual_fp32 = bool(cfg.residual_fp32)
        self.chunk_bucket = int(cfg.chunk_bucket or 1)
        self.need_diag_tensors = bool(cfg.chunk_recon or cfg.next_chunk_head or cfg.inner_lookback > 0)
        self.pad = PadTo(d_parent, d_stage)
        pattern = stage_pattern or cfg.mixer_pattern or "A"

        def make_blocks(n: int, base: int) -> list:
            return [
                RMSBlock(
                    d_stage, cfg.block_size, window, cfg.ffn_mult, flex=cfg.flex_attention,
                    ls_init=cfg.layer_scale_init,
                    mixer=("attn" if pattern[(base + i) % len(pattern)].upper() == "A" else cfg.mixer_kind),
                    layer_idx=base + i, residual_fp32=cfg.residual_fp32, ffn_align=cfg.ffn_align,
                    zero_centered_norm=cfg.zero_centered_norm, qk_norm=cfg.qk_norm, qk_norm_wd=cfg.qk_norm_wd,
                )
                for i in range(n)
            ]

        self.enc = nn.ModuleList(make_blocks(n_enc, 0))
        self.enc_norm = make_rmsnorm(d_stage, zero_centered=cfg.zero_centered_norm, allow_wd=cfg.zero_centered_norm)
        self.router = Router(d_stage, tie=router_tie)
        if center:
            self.register_buffer("enc_center", torch.zeros(d_stage))
        else:
            self.enc_center = None
        self.child = child
        self.residual_proj = self.residual_down = self.residual_up = None
        rank = cfg.middle_residual_rank if stage_is_middle else 0
        off = cfg.middle_residual_off if stage_is_middle else False
        if not off:
            if rank:
                self.residual_down = nn.Linear(d_stage, rank, bias=False)
                self.residual_up = nn.Linear(rank, d_stage, bias=False)
                nn.init.zeros_(self.residual_up.weight)
            else:
                self.residual_proj = nn.Linear(d_stage, d_stage, bias=False)
                nn.init.zeros_(self.residual_proj.weight)
        self.dec = nn.ModuleList(make_blocks(n_dec, n_enc))
        self.dec_norm = make_rmsnorm(d_stage, zero_centered=cfg.zero_centered_norm, allow_wd=cfg.zero_centered_norm)
        self.engram_mode = str(cfg.engram_mode)
        assert self.engram_mode in ("none", "stage0", "inner")
        self.engram = (
            ByteEngram(
                d_stage, vocab_size_target=cfg.engram_vocab_size, head_dim=cfg.engram_head_dim,
                heads_per_ngram=cfg.engram_heads_per_ngram, orders=tuple(cfg.engram_orders),
                conv_kernel=cfg.engram_conv_kernel,
            )
            if (not stage_is_middle and self.engram_mode != "none") else None
        )
        self._last_ios = None

    def residual_of(self, h):
        if self.residual_proj is None and self.residual_up is None:
            return None
        with _no_amp_ctx():
            return self.residual_proj(h.float()) if self.residual_proj is not None else self.residual_up(self.residual_down(h.float()))

    def _run_enc(self, x, byte_hashes=None):
        h = x
        for i_blk, blk in enumerate(self.enc):
            h = blk(h)
            if i_blk == 0 and self.engram is not None and self.engram_mode == "stage0" and byte_hashes is not None:
                h = h + self.engram(h, byte_hashes)
        if self.enc_center is not None:
            if self.training:
                with torch.no_grad():
                    self.enc_center.mul_(0.9).add_(h.detach().float().reshape(-1, h.shape[-1]).mean(0), alpha=0.1)
            h = h - self.enc_center.to(h.dtype)
        return self.enc_norm(h)

    def forward(self, x, collect_ios: list | None = None, byte_idx: torch.Tensor | None = None):
        if self.residual_fp32:
            x = self.pad(x.float())
        else:
            x = self.pad(x)
            if x.is_cuda and torch.is_autocast_enabled("cuda"):
                x = x.to(torch.get_autocast_dtype("cuda"))
        byte_hashes = self.engram.hash_bytes(byte_idx) if (self.engram is not None and byte_idx is not None) else None
        h = self._run_enc(x, byte_hashes)
        p, b = self.router(h)
        ios = (p, b)
        if collect_ios is not None:
            collect_ios.append(ios)
        if not torch.compiler.is_compiling():
            self._last_ios = ios
        residual = self.residual_of(h)
        h_chunk = h if (self.residual_fp32 or not (h.is_cuda and torch.is_autocast_enabled("cuda"))) else h.to(torch.get_autocast_dtype("cuda"))
        z, idx, _ = chunk_fast(h_chunk, b, bucket=self.chunk_bucket)
        if self.engram is not None and self.engram_mode == "inner" and byte_hashes is not None:
            z = z + self.engram(z, gather_chunk_hash_ids(byte_hashes, b, bucket=self.chunk_bucket, tmax=z.shape[1]))
        if self.need_diag_tensors or not torch.compiler.is_compiling():
            self._last_idx, self._last_z = idx, z
        out = self.child(z, collect_ios=collect_ios) if (collect_ios is not None and isinstance(self.child, Stage)) else self.child(z)
        if self.need_diag_tensors or not torch.compiler.is_compiling():
            self._last_child_out = out
        y = dechunk(out, idx, p, b)
        if residual is not None:
            y = y + residual
        if not self.residual_fp32 and y.is_cuda and torch.is_autocast_enabled("cuda"):
            y = y.to(torch.get_autocast_dtype("cuda"))
        for blk in self.dec:
            y = blk(y)
        return self.dec_norm(y)[..., : self.d_parent]


class HNetV5ByteLM(nn.Module):
    """Byte-level H-NeNeNet LM (1-stage or 2-stage dynamic chunking + looped inner net)."""

    def __init__(self, cfg: HNetV5Config):
        super().__init__()
        assert cfg.n_stages in (1, 2)
        if cfg.n_stages == 1:
            assert not cfg.chunk_recon and cfg.inner_lookback == 0
        self.cfg = cfg
        s0_enc = cfg.stage0_encoder_layers if cfg.stage0_encoder_layers > 0 else cfg.outer_layers
        s0_dec = cfg.stage0_decoder_layers if cfg.stage0_decoder_layers > 0 else cfg.decoder_layers
        s0_win = cfg.stage0_window if cfg.stage0_window > 0 else cfg.window
        s0_pat = cfg.stage0_pattern or cfg.mixer_pattern
        if cfg.n_stages == 1:
            inner = InnerLoopedNet(cfg, d_parent=cfg.d_outer)
            child0 = inner
        else:
            inner = InnerLoopedNet(cfg, d_parent=cfg.d_middle)
            child0 = Stage(cfg, d_parent=cfg.d_outer, d_stage=cfg.d_middle,
                           n_enc=cfg.middle_layers, n_dec=cfg.decoder_layers, child=inner,
                           window=cfg.window_stage1, center=cfg.center_stage1,
                           router_tie=cfg.router_tie_middle, stage_is_middle=True)
        stage0 = Stage(cfg, d_parent=cfg.d_outer, d_stage=cfg.d_outer,
                       n_enc=s0_enc, n_dec=s0_dec, child=child0,
                       window=s0_win, center=False,
                       router_tie=cfg.router_tie_outer, stage_pattern=s0_pat)
        self.tok_emb = nn.Embedding(256, cfg.d_outer)
        if cfg.chunk_recon:
            self.recon_head = nn.Linear(cfg.d_middle, 256)
            self.recon_pos = nn.Embedding(cfg.chunk_recon_max_offset, cfg.d_middle)
        self.last_recon = self.last_lm = self.last_next = self._last_emb = None
        self.stage0 = stage0
        self.head = nn.Linear(cfg.d_outer, 256, bias=False)
        if cfg.next_chunk_head:
            self.next_head = nn.Linear(cfg.d_outer, 256)
            self.next_pos = nn.Embedding(cfg.next_chunk_bytes, cfg.d_outer)
        self.router_ios = []
        pattern = cfg.stage0_pattern or cfg.mixer_pattern or "A"
        self.supports_incremental = (
            cfg.mixer_kind in ("attn", "gdn", "gla")
            and all(ch.upper() in ("A", "G") for ch in pattern)
            and (cfg.n_stages == 1 or all(ch.upper() == "A" for ch in (cfg.mixer_pattern or "A")))
            and all(ch.upper() == "A" for ch in (cfg.inner_pattern or "A"))
            and cfg.hc_count <= 1 and not cfg.inner_act and not cfg.inner_stop_scalar
            and cfg.inner_pre_blocks == 0 and cfg.inner_post_blocks == 0
            and str(cfg.engram_mode) in ("none", "stage0")
        )
        if cfg.inner_lookback > 0:
            W = int(cfg.inner_lookback)
            self.lookback_dw = nn.Conv1d(cfg.d_outer, cfg.d_outer, kernel_size=W, groups=cfg.d_outer)
            self.lookback_pw = nn.Linear(cfg.d_outer, cfg.d_middle)
            inner.register_forward_pre_hook(self._lookback_hook)
        self._init_weights(cfg)

    @property
    def inner(self) -> InnerLoopedNet:
        return self.stage0.child if self.cfg.n_stages == 1 else self.stage0.child.child

    @staticmethod
    def _scale_out(block: RMSBlock, n_residuals: int):
        std = 0.02 / math.sqrt(max(n_residuals, 1))
        if hasattr(block.attn, "proj"):
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=std)
        elif hasattr(block.attn, "mixer"):
            mx = block.attn.mixer
            proj = getattr(mx, "o_proj", getattr(mx, "out_proj", None))
            if proj is not None:
                nn.init.normal_(proj.weight, mean=0.0, std=std)
        if hasattr(block.ffn, "w2"):
            w2 = block.ffn.w2
            nn.init.normal_(w2.weight if hasattr(w2, "weight") else w2, mean=0.0, std=std)
        if getattr(block.ffn, "shared_ffn", None) is not None:
            nn.init.normal_(block.ffn.shared_ffn.w2.weight, mean=0.0, std=std)

    def _init_weights(self, cfg: HNetV5Config):
        for name, m in self.named_modules():
            if any(tok in name for tok in (".attn.mixer", ".engram.table", ".engram.conv1d", ".hc.")):
                continue
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        stages = (self.stage0,) if cfg.n_stages == 1 else (self.stage0, self.stage0.child)
        for st in stages:
            if st.residual_proj is not None:
                nn.init.zeros_(st.residual_proj.weight)
            if st.residual_up is not None:
                nn.init.zeros_(st.residual_up.weight)
        if cfg.inner_lookback > 0:
            nn.init.zeros_(self.lookback_pw.weight)
            nn.init.zeros_(self.lookback_pw.bias)
        s0_enc = cfg.stage0_encoder_layers if cfg.stage0_encoder_layers > 0 else cfg.outer_layers
        s0_dec = cfg.stage0_decoder_layers if cfg.stage0_decoder_layers > 0 else cfg.decoder_layers
        n0 = 2 * (s0_enc + s0_dec)
        for blk in list(self.stage0.enc) + list(self.stage0.dec):
            self._scale_out(blk, n0)
        if getattr(self.stage0, "engram", None) is not None:
            nn.init.normal_(self.stage0.engram.value_proj.weight, mean=0.0, std=0.02 / math.sqrt(max(n0, 1)))
        if cfg.n_stages == 1:
            n2 = n0 + 2 * (cfg.inner_layers * max(1, cfg.inner_loops) + cfg.inner_pre_blocks + cfg.inner_post_blocks)
        else:
            n1 = n0 + 2 * (cfg.middle_layers + cfg.decoder_layers)
            n2 = n1 + 2 * (cfg.inner_layers * max(1, cfg.inner_loops) + cfg.inner_pre_blocks + cfg.inner_post_blocks)
            for blk in list(self.stage0.child.enc) + list(self.stage0.child.dec):
                self._scale_out(blk, n1)
        for blk in list(self.inner.blocks) + list(self.inner.pre_blocks) + list(self.inner.post_blocks):
            self._scale_out(blk, n2)
        for st in stages:
            with torch.no_grad():
                if st.router.tie:
                    st.router.proj.weight.copy_(torch.eye(st.d))
                else:
                    st.router.q.weight.copy_(torch.eye(st.d))
                    st.router.k.weight.copy_(torch.eye(st.d))
        nn.init.zeros_(self.head.weight)

    def prebuild_flex_masks(self, T: int):
        bucket = max(1, int(self.cfg.chunk_bucket or 1))
        for m in self.modules():
            if isinstance(m, FlexWindowedAttention):
                w = m.window
                if w is not None and w > 0 and T > w and T >= 128 and (T % 128) == 0:
                    m._block_mask(T)
                if m.flex_kv_sharing and self.cfg.loop_kv_sharing and bucket >= 64:
                    for mb in range(bucket, T + 1, bucket):
                        get_kv_block_mask(mb, self.cfg.loop_local_window, m.qkv.weight.device)
            elif isinstance(m, SharedKVMQAAttention):
                if m.flex_kv_sharing and self.cfg.loop_kv_sharing and bucket >= 64:
                    for mb in range(bucket, T + 1, bucket):
                        get_kv_block_mask(mb, self.cfg.loop_local_window, m.q_proj.weight.device)

    def forward(self, idx, targets=None, return_router_ios: bool = False):
        x = self.tok_emb(idx)
        if self.cfg.inner_lookback > 0 or not torch.compiler.is_compiling():
            self._last_emb = x
        ios = [] if return_router_ios else None
        h = self.stage0(x, collect_ios=ios, byte_idx=idx)
        logits = self.head(h)
        loss = F.cross_entropy(logits.view(-1, 256), targets.view(-1)) if targets is not None else None
        if self.cfg.chunk_recon and self.training:
            loss = self._chunk_recon_loss(idx, loss)
        if self.cfg.next_chunk_head and self.training:
            loss = self._next_chunk_loss(idx, loss)
        if return_router_ios:
            return logits, loss, ios
        if not torch.compiler.is_compiling():
            self.router_ios = [self.stage0._last_ios] if self.cfg.n_stages == 1 else [self.stage0._last_ios, self.stage0.child._last_ios]
        return logits, loss

    def _lookback_hook(self, _module, args):
        z, emb = args[0], self._last_emb
        if emb is None or emb.shape[0] != z.shape[0]:
            return None
        idx0, idx1 = self.stage0._last_idx, self.stage0.child._last_idx
        B, T1, _ = z.shape
        T, D, W = emb.shape[1], emb.shape[-1], int(self.cfg.inner_lookback)
        c1 = idx1.gather(1, idx0.clamp(max=idx1.shape[1] - 1))
        ar = torch.arange(T, device=z.device).unsqueeze(0).expand(B, T)
        start = torch.full((B, T1), T, device=z.device, dtype=torch.long).scatter_reduce(1, c1, ar, reduce="amin", include_self=True)
        pos = start.unsqueeze(-1) - W + torch.arange(W, device=z.device)
        win = emb.gather(1, pos.clamp(min=0).reshape(B, T1 * W).unsqueeze(-1).expand(-1, -1, D))
        win = (win.reshape(B, T1, W, D) * (pos >= 0).unsqueeze(-1).to(win.dtype)).permute(0, 1, 3, 2).reshape(B * T1, D, W)
        return (z + self.lookback_pw(self.lookback_dw(win).squeeze(-1).reshape(B, T1, D)).to(z.dtype),)

    def _next_chunk_loss(self, idx, loss):
        if loss is None:
            return loss
        out, idx0 = self.stage0._last_child_out, self.stage0._last_idx
        B, T = idx.shape
        T0, J = out.shape[1], self.cfg.next_chunk_bytes
        if T0 < 2:
            return loss
        ar = torch.arange(T, device=idx.device).unsqueeze(0).expand(B, T)
        start = torch.full((B, T0), T, device=idx.device, dtype=torch.long).scatter_reduce(1, idx0, ar, reduce="amin", include_self=True)
        valid_c, tot, n = start < T, out.new_zeros(()), 0
        for j in range(J):
            pos = start + 1 + j
            ok = valid_c & (pos < T)
            if not bool(ok.any()):
                continue
            ce = F.cross_entropy(self.next_head(out + self.next_pos.weight[j]).reshape(-1, 256), idx.gather(1, pos.clamp(max=T - 1)).reshape(-1), reduction="none").view(B, T0)
            tot = tot + (ce * ok).sum() / ok.sum().clamp(min=1)
            n += 1
        if n == 0:
            return loss
        aux = tot / n
        self.last_next = aux.detach()
        return loss + self.cfg.next_chunk_weight * aux

    def _chunk_recon_loss(self, idx, loss):
        z1 = self.stage0.child._last_z
        idx0, idx1 = self.stage0._last_idx, self.stage0.child._last_idx
        B, T = idx.shape
        c1 = idx1.gather(1, idx0.clamp(max=idx1.shape[1] - 1))
        T1 = z1.shape[1]
        ar = torch.arange(T, device=idx.device).unsqueeze(0).expand(B, T)
        start = torch.full((B, T1), T, device=idx.device, dtype=torch.long).scatter_reduce(1, c1, ar, reduce="amin", include_self=True)
        nxt = (c1 + 1).clamp(max=T1 - 1)
        valid = (c1 < (T1 - 1)) & (idx >= 0x30) & (idx <= 0x39)
        back = (start.gather(1, nxt) - ar).clamp(0, self.cfg.chunk_recon_max_offset - 1)
        state = z1.gather(1, nxt.unsqueeze(-1).expand(-1, -1, z1.shape[-1])) + self.recon_pos(back)
        rec = (F.cross_entropy(self.recon_head(state).view(-1, 256), idx.reshape(-1), reduction="none") * valid.reshape(-1).float()).sum() / valid.sum().clamp(min=1)
        self.last_recon = rec.detach()
        self.last_lm = loss.detach() if loss is not None else None
        return rec * self.cfg.chunk_recon_weight + (loss if loss is not None else 0.0)

    @staticmethod
    def _run_dec(stage: Stage, x):
        for blk in stage.dec:
            x = blk(x)
        return x

    def _trace_inner(self, z):
        rms = lambda t: round(t.float().pow(2).mean().sqrt().item(), 5)  # noqa: E731
        inner = self.inner
        m = inner.in_norm(inner.proj_in(z)) if inner.use_proj else inner.pad(z)
        if inner.state_norm:
            m = F.rms_norm(m.float(), (inner.d,)).to(m.dtype)
        m_in = m
        for r in range(inner.gate.shape[0]):
            h_in = inner.loop_norm(m) + inner.loop_pos[r]
            o = h_in
            for blk in inner.blocks:
                o = blk(o, pass_idx=r)
            m = m + inner.gate[r].unsqueeze(0).unsqueeze(0) * (o - h_in)
            if inner.state_norm:
                m = F.rms_norm(m.float(), (inner.d,)).to(m.dtype)
        mi = m_in.float() / m_in.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        mf = m.float() / m.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return m, {
            "inner_in": rms(m_in), "inner_out": rms(inner.out_norm(m)),
            "inner_cos": float((mi * mf).sum(-1).mean()),
            "inner_delta_rel": float((m.float() - m_in.float()).norm() / m_in.float().norm().clamp_min(1e-6)),
        }

    @torch.no_grad()
    def scale_trace(self, idx):
        rms = lambda t: round(t.float().pow(2).mean().sqrt().item(), 5)  # noqa: E731
        out = {"_matches_trained_forward": not (
            self.inner.pre_blocks or self.inner.post_blocks or self.inner.orthogonal_write
            or self.inner.write_norm or self.inner.hc is not None
        )}
        x = self.tok_emb(idx)
        out["emb"] = rms(x)
        s0 = self.stage0
        byte_hashes = s0.engram.hash_bytes(idx) if s0.engram is not None else None
        h = s0._run_enc(s0.pad(x), byte_hashes)
        out["s0_enc"] = rms(h)
        _r0 = s0.residual_of(h)
        out["s0_res"] = rms(h if _r0 is None else _r0)
        p0, b0 = s0.router(h)
        z, idx0, _ = chunk_fast(h, b0)
        if s0.engram is not None and s0.engram_mode == "inner" and byte_hashes is not None:
            z = z + s0.engram(z, gather_chunk_hash_ids(byte_hashes, b0, bucket=s0.chunk_bucket, tmax=z.shape[1]))
        out["s0_chunk"] = rms(z)
        if self.cfg.n_stages == 1:
            m, im = self._trace_inner(z)
            out.update(im)
            d0 = dechunk(self.inner._exit_proj(m), idx0, p0, b0)
            y0 = s0.dec_norm(self._run_dec(s0, d0 if _r0 is None else d0 + _r0))[..., : s0.d_parent]
            out["s0_out"] = rms(y0)
            return out
        s1 = s0.child
        h1 = s1._run_enc(s1.pad(z))
        out["s1_enc"] = rms(h1)
        p1, b1 = s1.router(h1)
        z1, idx1, _ = chunk(h1, b1)
        out["s1_chunk"] = rms(z1)
        m, im = self._trace_inner(z1)
        out.update(im)
        di = dechunk(self.inner._exit_proj(m), idx1, p1, b1)
        r1 = s1.residual_of(h1)
        y1 = s1.dec_norm(self._run_dec(s1, di if r1 is None else di + r1))[..., : s1.d_parent]
        out["s1_out"] = rms(y1)
        d0 = dechunk(y1, idx0, p0, b0)
        y0 = s0.dec_norm(self._run_dec(s0, d0 if _r0 is None else d0 + _r0))[..., : s0.d_parent]
        out["s0_out"] = rms(y0)
        return out

    @torch.no_grad()
    def chunk_boundaries(self, idx):
        was_training = self.training
        self.eval()
        try:
            with _amp_ctx():
                self(idx)
        finally:
            self.train(was_training)
        b0 = self.stage0._last_ios[1]
        if self.cfg.n_stages == 1:
            return b0, torch.zeros_like(b0)
        idx0, b1 = self.stage0._last_idx, self.stage0.child._last_ios[1]
        b1_bytes = torch.zeros_like(b0)
        for i in range(idx.shape[0]):
            sel = idx0[i]
            nchunks = int(sel.max().item()) + 1
            first = torch.full((nchunks,), -1, dtype=torch.long, device=idx.device)
            for pos in range(sel.numel() - 1, -1, -1):
                first[sel[pos]] = pos
            bids = b1[i].nonzero(as_tuple=True)[0]
            fb = first[bids[bids < nchunks]]
            b1_bytes[i, fb[fb >= 0]] = 1
        return b0, b1_bytes

    def param_stage(self, name: str) -> int:
        if name.startswith("tok_emb"):
            return 0
        if not name.startswith("stage0"):
            return 2
        depth = name.count(".child.")
        return (2 if depth >= 1 else 0) if self.cfg.n_stages == 1 else min(depth, 2)

    def lr_multiplier_for(self, name: str) -> float:
        return self.cfg.lr_multipliers[self.param_stage(name)]

    def param_groups(self, base_lr: float, weight_decay: float):
        groups = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            allow_wd = bool(getattr(p, "_allow_weight_decay", False))
            no_decay = (not allow_wd) and (
                name.endswith(".bias") or "norm" in name or "gate" in name
                or ".pad" in name or "loop_pos" in name or getattr(p, "_no_weight_decay", False)
            )
            wd = 0.0 if no_decay else weight_decay
            key = (round(base_lr * self.lr_multiplier_for(name), 12), wd)
            groups.setdefault(key, []).append(p)
        return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def representation_stats(self, x) -> dict:
        was_training = self.training
        self.eval()
        with _amp_ctx():
            h_emb = self.tok_emb(x)
            bh = self.stage0.engram.hash_bytes(x) if (self.stage0.engram is not None and self.stage0.engram_mode == "stage0") else None
            h = self.stage0._run_enc(self.stage0.pad(h_emb), bh)
        c0 = F.cosine_similarity(h[:, :-1].float(), h[:, 1:].float(), dim=-1).flatten()
        with _amp_ctx():
            p0, b0 = self.stage0.router(h)
            z, _, _ = chunk(h, b0)
            p0f = p0.float().flatten()
            out = {
                "stage0_cos_mean": float(c0.mean()), "stage0_cos_std": float(c0.std()),
                "stage1_tokens": int(z.shape[1]),
                "p0_mean": float(p0f.mean()), "p0_std": float(p0f.std()),
                "p0_frac_thr": float(((p0f > 0.45) & (p0f < 0.55)).float().mean()),
                "stage1_cos_mean": float("nan"), "stage1_cos_std": float("nan"), "stage1_sv_ratio": float("nan"),
                "p1_mean": float("nan"), "p1_std": float("nan"), "p1_frac_thr": float("nan"),
            }
            if self.cfg.n_stages == 1:
                self.train(was_training)
                return out
            s1 = self.stage0.child
            h1 = s1._run_enc(s1.pad(z))
        out["stage1_tokens"] = int(h1.shape[1])
        if h1.shape[1] > 2:
            c1 = F.cosine_similarity(h1[:, :-1].float(), h1[:, 1:].float(), dim=-1).flatten()
            sv = torch.linalg.svdvals(h1[0].float())
            p1, _ = s1.router(h1)
            p1f = p1.float().flatten()
            out.update(
                stage1_cos_mean=float(c1.mean()), stage1_cos_std=float(c1.std()), stage1_sv_ratio=float(sv[0] / sv[1]),
                p1_mean=float(p1f.mean()), p1_std=float(p1f.std()), p1_frac_thr=float(((p1f > 0.45) & (p1f < 0.55)).float().mean()),
            )
        self.train(was_training)
        return out

    @torch.no_grad()
    def loop_instrument(self) -> dict:
        inner = self.inner
        gates = inner.gate.float()
        def corr(a, b):
            a, b = a - a.mean(), b - b.mean()
            return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))
        out = {
            "gate_means": [round(v, 6) for v in gates.abs().mean(-1).tolist()],
            "gate_corr_vs_0": [round(corr(gates[0], gates[r]), 4) for r in range(1, gates.shape[0])],
            "loop_pos_rms": round(float(inner.loop_pos.float().pow(2).mean().sqrt()), 5),
        }
        if inner.input_mix_logit is not None:
            out["input_mix_alpha"] = round(float(torch.sigmoid(inner.input_mix_logit)), 5)
        return out


HNeNeNet = HNetV5ByteLM


def _roundtrip_check(m: HNetV5ByteLM, cfg: HNetV5Config):
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    m2 = HNetV5ByteLM(cfg)
    m2.load_state_dict(sd)
    for k, v in m.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), k


def _self_test():
    torch.manual_seed(0)
    idx = torch.randint(0, 256, (2, 64))
    cfg = HNetV5Config(
        d_outer=64, d_middle=96, d_inner=128, outer_layers=2, middle_layers=2,
        inner_layers=2, decoder_layers=2, inner_loops=2, window=32, window_stage1=8,
        block_size=64, ffn_mult=2.0, stage0_downsample_factor=4.57, stage1_downsample_factor=8.0,
    )
    m = HNetV5ByteLM(cfg).eval()
    logits, loss = m(idx, idx)
    assert logits.shape == (2, 64, 256) and abs(loss.item() - math.log(256)) < 1e-4
    assert torch.allclose(m.stage0.router.q.weight, torch.eye(64)) and torch.allclose(m.stage0.router.k.weight, torch.eye(64))
    p = torch.tensor([0.2, 0.8], requires_grad=True)
    w = ste_weight(p)
    assert torch.allclose(w, torch.ones_like(w))
    w.sum().backward()
    assert torch.allclose(p.grad, torch.ones_like(p))
    assert m.stage0.pad.delta == 0 and m.stage0.child.pad.delta == 32 and m.stage0.child.child.pad.delta == 32
    b_full, _ = m.chunk_boundaries(idx)
    assert torch.equal(b_full[:, :48], m.chunk_boundaries(idx[:, :48])[0])
    sc = m.scale_trace(idx[:1])
    for k in ("emb", "s0_enc", "s0_chunk", "s1_enc", "s1_chunk", "inner_in", "inner_out", "s1_out", "s0_out"):
        assert k in sc and (k not in ("s0_enc", "s1_enc", "inner_out", "s0_out") or sc[k] > 1e-3)
    _roundtrip_check(m, cfg)
    pp, bb = m.stage0.router(torch.randn(2, 7, 64))
    assert float(pp[:, 0].min()) == 1.0 and torch.allclose(bb, (pp > 0.5).float()) and 0.0 <= float(pp.min()) <= float(pp.max()) <= 1.0

    xs = torch.tensor([[[1.0, 0.0], [3.0, 0.0], [5.0, 0.0]]])
    ps = torch.tensor([[0.5, 0.25, 1.0]])
    manual = torch.zeros_like(xs)
    prev = torch.zeros(1, 2)
    for i in range(3):
        prev = ps[:, i:i + 1] * xs[:, i] + (1 - ps[:, i:i + 1]) * prev
        manual[:, i] = prev
    assert torch.allclose(smooth_chunks(xs, ps), manual, atol=1e-5, rtol=1e-4)
    assert abs(float(load_balancing_loss(torch.full((1, 100), 1.0 / 4.57), (torch.arange(100)[None, :] % 4 == 0).float(), 4.57)) - 1.0) < 0.1
    assert float(load_balancing_loss(torch.ones(1, 100), torch.ones(1, 100), 4.57)) > 2.0
    assert inner_block_kinds("GGGGGGGA", "gdn", 16) == ["gdn"] * 7 + ["attn"] + ["gdn"] * 7 + ["attn"]
    assert 90e6 < HNetV5ByteLM(HNetV5Config.small()).n_params() < 100e6

    for tie_outer in (False, True):
        cfg1 = HNetV5Config(
            n_stages=1, d_outer=64, d_inner=128, stage0_encoder_layers=2, stage0_decoder_layers=2,
            stage0_pattern="A", stage0_window=16, router_tie_outer=tie_outer, inner_layers=2,
            inner_pattern="A", inner_loops=3, inner_gate_init=1.0, block_size=64, ffn_mult=2.0,
        )
        m1 = HNetV5ByteLM(cfg1).eval()
        lg1, ls1 = m1(idx, idx)
        assert lg1.shape == (2, 64, 256) and abs(ls1.item() - math.log(256)) < 1e-4 and len(m1.router_ios) == 1
        assert torch.allclose(m1.stage0.router.proj.weight, torch.eye(64)) if tie_outer else (torch.allclose(m1.stage0.router.q.weight, torch.eye(64)) and torch.allclose(m1.stage0.router.k.weight, torch.eye(64)))
        b1_full, b1_s1 = m1.chunk_boundaries(idx)
        assert torch.equal(b1_full[:, :48], m1.chunk_boundaries(idx[:, :48])[0]) and torch.all(b1_s1 == 0)
        sc1 = m1.scale_trace(idx[:1])
        assert all(sc1[k] > 1e-3 for k in ("emb", "s0_enc", "s0_chunk", "inner_in", "inner_out", "s0_out"))
        rp1 = m1.representation_stats(idx[:1])
        assert not math.isnan(rp1["p0_std"]) and math.isnan(rp1["p1_std"]) and len(m1.loop_instrument()["gate_means"]) == 3
        assert m1.param_stage("tok_emb.weight") == 0 and m1.param_stage("stage0.child.blocks.0.attn.qkv.weight") == 2
        _roundtrip_check(m1, cfg1)

    cfg1p = HNetV5Config(
        n_stages=1, d_outer=64, d_inner=128, stage0_encoder_layers=2, stage0_decoder_layers=2,
        stage0_pattern="A", stage0_window=16, inner_layers=2, inner_loops=6, inner_gate_init=1.0,
        inner_proj=True, inner_state_norm=True, block_size=64, ffn_mult=2.0,
    )
    m1p = HNetV5ByteLM(cfg1p).eval()
    assert abs(m1p.scale_trace(idx[:1])["inner_in"] - 1.0) < 1e-2
    with torch.no_grad():
        saved_g = m1p.inner.gate.detach().clone()
        m1p.inner.gate[2:].zero_()
        lg_full, _ = m1p(idx)
        m1p.inner._passes_override = 2
        lg_two, _ = m1p(idx)
        m1p.inner._passes_override = None
        m1p.inner.gate.copy_(saved_g)
        assert (lg_full - lg_two).abs().max().item() < 1e-5

    m1m = HNetV5ByteLM(HNetV5Config(
        n_stages=1, d_outer=64, d_inner=128, stage0_encoder_layers=2, stage0_decoder_layers=2,
        stage0_pattern="A", stage0_window=16, inner_layers=2, inner_loops=3, inner_gate_init=1.0,
        inner_input_mix=True, block_size=64, ffn_mult=2.0,
    ))
    m1m.head.weight.data.normal_(0, 0.02)
    m1m(idx, idx)[1].backward()
    assert m1m.inner.input_mix_logit.grad is not None and "input_mix_alpha" in m1m.loop_instrument()
    print("HNetV5 self-test PASS")


if __name__ == "__main__":
    _self_test()
