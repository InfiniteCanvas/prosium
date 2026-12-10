"""Train v5 from scratch: 2-stage dynamic chunking + looped inner net, entity-aware.

Confirmed run (user decisions 2026-11-27):
  * config F = HNetV5Config.small(): 96.0M params (256/448/768, 4/6/10/4, R=4);
  * stage-0 keep 0.219 (4.57 B/chunk), stage-1 keep 0.125 (~37 B/token, coarse);
  * reference STE dechunk weight (forward 1, backward dp) — v2's regime, not w=p;
  * FineWeb-Edu + Gutenberg, 50/50 by batch, both normalised;
  * budget: `--target-bytes` (default 16.3 GB ≈ 3 days at the estimated 63 KB/s). Steps are
    computed from bytes/step so the WSD schedule always anneals over the whole budget.

    python experiments/train/train_v5.py --out runs/v5-small

One memory-resident job on the GPU. Checkpoints: every N steps, tmp+rename (atomic), and
the newest is verified before older ones are pruned (last `--ckpt-keep` + milestones).
SIGINT and SIGTERM checkpoint and exit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from data_v5 import MixedCorpus                     # noqa: E402
from hnet import chunk_rate_loss, load_balancing_loss  # noqa: E402
from hnet_v5 import HNetV5ByteLM, HNetV5Config  # noqa: E402
from moe import collect_moe_aux_loss, update_moe_biases  # noqa: E402
from sparse_msa2 import collect_msa2_aux_loss  # noqa: E402
from probes_v5 import name_split, recall_probe       # noqa: E402
from incremental_v5 import generate_bytes, exactness_test  # noqa: E402
from sample_panel import sample_full_forward         # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _host_ram_used_gib() -> float:
    """Return host RAM currently used (MemTotal - MemAvailable) in GiB from /proc/meminfo."""
    try:
        tot = avail = 0
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    tot = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1])
                if tot and avail:
                    break
        return (tot - avail) / 1048576.0 if tot > 0 else 0.0
    except Exception:
        return 0.0


def lr_at(step: int, total: int, warmup: int, decay_frac: float) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    decay_start = int(total * (1 - decay_frac))
    if step < decay_start:
        return 1.0
    return max(0.0, (total - step) / max(total - decay_start, 1))


def build_config(args) -> HNetV5Config:
    _engram_orders = tuple(int(x) for x in args.engram_orders.split(",") if x.strip())
    if args.arch == "tiny":
        cfg = HNetV5Config(n_stages=args.n_stages,
                           d_outer=64, d_middle=96, d_inner=128,
                           outer_layers=2, middle_layers=2,
                           decoder_layers=2, inner_loops=args.inner_loops,
                           window=32, window_stage1=16, block_size=args.block_size,
                           ffn_mult=2.0, ffn_align=args.ffn_align,
                           layer_scale_init=args.layer_scale_init,
                           flex_attention=args.flex_attention,
                           stage0_downsample_factor=args.stage0_downsample,
                           stage1_downsample_factor=args.stage1_downsample,
                           ratio_loss_weight=args.ratio_loss_weight,
                           residual_fp32=args.residual_fp32,
                           router_tie_middle=args.router_tie,
                           router_tie_outer=args.router_tie_outer,
                           inner_gate_init=args.inner_gate_init,
                           inner_act=args.inner_act, inner_act_min=args.inner_act_min,
                           inner_stop_scalar=args.inner_stop_scalar,
                           chunk_recon=args.chunk_recon,
                           inner_lookback=args.inner_lookback,
                           chunk_recon_weight=args.chunk_recon_weight,
                           inner_stop_global=args.inner_stop_global,
                           inner_stop_weighted=args.inner_stop_weighted,
                           inner_stop_argmax=args.inner_stop_argmax,
                           inner_stop_convergence=args.inner_stop_convergence,
                           inner_stop_correctness=args.inner_stop_correctness,
                           conv_tau=args.conv_tau,
                           act_min_final=args.act_min_final,
                           act_poll_temp=args.act_poll_temp,
                           inner_act_cond=args.inner_act_cond,
                           act_ponder_weight=args.act_ponder_weight,
                           inner_pre_blocks=args.inner_pre_blocks,
                           inner_post_blocks=args.inner_post_blocks,
                           inner_frame_pattern=args.inner_frame_pattern,
                           inner_pattern=args.inner_pattern,
                           inner_layers=args.inner_layers or 2,
                           middle_residual_rank=args.middle_residual_rank,
                           middle_residual_off=args.middle_residual_off,
                           inner_orthogonal_write=args.inner_orthogonal_write,
                           inner_latent_init=args.inner_latent_init,
                           inner_input_each_pass=args.inner_input_each_pass,
                           inner_input_mix=args.inner_input_mix,
                           inner_write_norm=args.inner_write_norm,
                           inner_proj=args.inner_proj,
                           inner_state_norm=args.inner_state_norm,
                           engram_mode=args.engram_mode,
                           engram_vocab_size=args.engram_vocab_size,
                           engram_head_dim=args.engram_head_dim,
                           engram_heads_per_ngram=args.engram_heads_per_ngram,
                           engram_orders=_engram_orders,
                           engram_conv_kernel=args.engram_conv_kernel,
                           hc_count=args.hc_count,
                           hc_lowrank=args.hc_lowrank,
                           hc_sinkhorn_iters=args.hc_sinkhorn_iters,
                           lr_multipliers=tuple(float(x) for x in args.lr_mults.split(",")))
    else:
        cfg = HNetV5Config.small()
        cfg = replace(cfg, n_stages=args.n_stages, inner_loops=args.inner_loops,
                      block_size=args.block_size,
                      ffn_align=args.ffn_align,
                      chunk_bucket=args.chunk_bucket,
                      flex_kv_sharing=args.flex_kv_sharing,
                      window_stage1=args.window_stage1,
                      layer_scale_init=args.layer_scale_init,
                      flex_attention=args.flex_attention,
                      mixer_kind=args.mixer_kind, mixer_pattern=args.mixer_pattern,
                      inner_pattern=args.inner_pattern,
                      **(dict(inner_layers=args.inner_layers) if args.inner_layers else {}),
                      loop_kv_sharing=args.loop_kv_sharing,
                      loop_local_window=args.loop_local_window,
                      stage0_downsample_factor=args.stage0_downsample,
                      stage1_downsample_factor=args.stage1_downsample,
                      ratio_loss_weight=args.ratio_loss_weight,
                      residual_fp32=args.residual_fp32,
                      router_tie_middle=args.router_tie,
                      inner_gate_init=args.inner_gate_init,
                      inner_stop_scalar=args.inner_stop_scalar,
                      chunk_recon=args.chunk_recon,
                      inner_lookback=args.inner_lookback,
                      chunk_recon_weight=args.chunk_recon_weight,
                      inner_stop_global=args.inner_stop_global,
                      inner_stop_weighted=args.inner_stop_weighted,
                      inner_stop_argmax=args.inner_stop_argmax,
                      inner_stop_convergence=args.inner_stop_convergence,
                      inner_stop_correctness=args.inner_stop_correctness,
                      conv_tau=args.conv_tau,
                      act_min_final=args.act_min_final,
                      act_poll_temp=args.act_poll_temp,
                      inner_act=args.inner_act, inner_act_min=args.inner_act_min,
                      inner_act_cond=args.inner_act_cond,
                      act_ponder_weight=args.act_ponder_weight,
                      inner_pre_blocks=args.inner_pre_blocks,
                      inner_post_blocks=args.inner_post_blocks,
                      inner_frame_pattern=args.inner_frame_pattern,
                      router_tie_outer=args.router_tie_outer,
                      middle_residual_rank=args.middle_residual_rank,
                      middle_residual_off=args.middle_residual_off,
                      inner_orthogonal_write=args.inner_orthogonal_write,
                      inner_latent_init=args.inner_latent_init,
                      inner_input_each_pass=args.inner_input_each_pass,
                      inner_input_mix=args.inner_input_mix,
                      inner_write_norm=args.inner_write_norm,
                      inner_proj=args.inner_proj,
                      inner_state_norm=args.inner_state_norm,
                      stage0_pattern=args.stage0_pattern,
                      stage0_window=args.stage0_window,
                      stage0_encoder_layers=args.stage0_encoder_layers,
                      stage0_decoder_layers=args.stage0_decoder_layers,
                      next_chunk_head=args.next_chunk_head,
                      next_chunk_bytes=args.next_chunk_bytes,
                      next_chunk_weight=args.next_chunk_weight,
                      engram_mode=args.engram_mode,
                      engram_vocab_size=args.engram_vocab_size,
                      engram_head_dim=args.engram_head_dim,
                      engram_heads_per_ngram=args.engram_heads_per_ngram,
                      engram_orders=_engram_orders,
                      engram_conv_kernel=args.engram_conv_kernel,
                      hc_count=args.hc_count,
                      hc_lowrank=args.hc_lowrank,
                      hc_sinkhorn_iters=args.hc_sinkhorn_iters,
                      zero_centered_norm=args.zero_centered_norm,
                      qk_norm=args.qk_norm,
                      qk_norm_wd=args.qk_norm_wd,
                      shared_kv_mqa=args.shared_kv_mqa,
                      kv_heads=args.kv_heads,
                      kv_rope_dim=args.kv_rope_dim,
                      kv_nope_dim=args.kv_nope_dim,
                      moe_experts=args.moe_experts,
                      moe_top_k=args.moe_top_k,
                      moe_shared_experts=args.moe_shared_experts,
                      moe_expert_hidden=args.moe_expert_hidden,
                      moe_router_mode=args.moe_router_mode,
                      moe_bias_lr=args.moe_bias_lr,
                      moe_z_loss_weight=args.moe_z_loss_weight,
                      msa2_sparse=args.msa2_sparse,
                      msa2_block_len=args.msa2_block_len,
                      msa2_pool_factor=args.msa2_pool_factor,
                      msa2_idx_heads=args.msa2_idx_heads,
                      msa2_idx_dim=args.msa2_idx_dim,
                      msa2_local_blocks=args.msa2_local_blocks,
                      msa2_top_k_blocks=args.msa2_top_k_blocks,
                      msa2_lookahead=args.msa2_lookahead,
                      msa2_idx_loss_weight=args.msa2_idx_loss_weight,
                      lr_multipliers=tuple(float(x) for x in args.lr_mults.split(",")))
    # scaled-down search overrides
    over = {k: getattr(args, k) for k in
            ("d_outer", "d_middle", "d_inner", "outer_layers", "middle_layers",
             "decoder_layers")}
    over = {k: v for k, v in over.items() if v}
    if over:
        cfg = replace(cfg, **over)
    return cfg



class _ZeroOut(torch.nn.Module):
    """Replaces the inner net's output norm so the inner contribution is zero."""

    def forward(self, t):  # noqa: D102
        return torch.zeros_like(t)


@torch.no_grad()
def inner_pass_curve(model, x) -> dict:
    """Loss (nats) as a function of how many loop passes run, first n gates kept.

    `x` is one [B, T] tensor or a LIST of them (the fixed 64 KB buffer); the loss is averaged
    over the windows. This is an ABLATION-style curve (gates after n are zeroed), not a
    count of passes used. Keeping pass 0 and dropping later passes keeps a real
    representation and asks whether iterating improves the model.

    Returns {"n1": loss, ..., "nR": loss}. Flat means extra passes buy nothing.
    """
    batches = list(x) if isinstance(x, (list, tuple)) else [x]
    inner = model.inner
    was_training = model.training
    model.eval()
    saved = inner.gate.detach().clone()
    n_passes = saved.shape[0]
    curves = {}
    try:
        for n in range(1, n_passes + 1):
            with torch.no_grad():
                inner.gate.zero_()
                inner.gate[:n].copy_(saved[:n])
            tot = 0.0
            for xb_ in batches:
                logits, _ = model(xb_)
                tot += float(torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, 256).float(), xb_[:, 1:].reshape(-1)))
            curves[f"n{n}"] = tot / len(batches)
    finally:
        with torch.no_grad():
            inner.gate.copy_(saved)
        if was_training:
            model.train()
    return curves


def inner_grad_share(model, x):
    """The inner net's gradient norm against stage 0's, in one step.

    The ablation says whether the decoder depends on the loop's output; this says whether
    the loop's *parameters* do any work. v1 had a large ablation and a 0.1-0.2% share, which
    means the decoder depended on the output shape while the blocks barely mattered. Any
    version claiming a useful loop has to move this number, so it is logged at every eval
    rather than computed by hand.

    Returns (inner_norm, stage0_norm, share_percent) or (nan, nan, nan) on failure.
    """
    inner = model.inner
    was_training = model.training
    try:
        model.train()
        model.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1))
        loss.backward()
        def norm_of(mod):
            tot = 0.0
            for p in mod.parameters():
                if p.grad is not None:
                    tot += float(p.grad.detach().float().pow(2).sum())
            return tot ** 0.5
        gi, go = norm_of(inner), norm_of(model.stage0)
        model.zero_grad(set_to_none=True)
        share = gi / max(gi + go, 1e-12) * 100.0
        return gi, go, share
    except Exception as e:
        # A bare `except` here hid a real TypeError for a whole 5,000-step run: the aux head
        # made model(x) raise when called without targets, and every eval logged gshare=nan
        # with no traceback. Name the exception instead of swallowing it silently.
        import sys as _sys
        print(f"  !! inner_grad_share failed: {type(e).__name__}: {e}", file=_sys.stderr)
        return float("nan"), float("nan"), float("nan")
    finally:
        collect_moe_aux_loss(model)
        collect_msa2_aux_loss(model)
        model.zero_grad(set_to_none=True)
        if not was_training:
            model.eval()


@torch.no_grad()
def build_abl_buffer(corpus, nbytes: int, block: int, device):
    """A fixed held-out buffer for the ablations: drawn once, reused by every eval."""
    src = "fineweb" if "fineweb" in corpus.eval_bufs and len(corpus.eval_bufs["fineweb"]) > 0 \
        else next(k for k, v in corpus.eval_bufs.items() if len(v) > 0)
    buf = corpus.eval_bufs[src]
    have = min(int(nbytes), len(buf))
    n_win = have // block
    assert n_win >= 1, f"abl buffer too small: {len(buf)} bytes"
    sel = np.asarray(buf[: n_win * block], dtype=np.int64)
    return [torch.from_numpy(sel[i * block:(i + 1) * block]).unsqueeze(0).to(device)
            for i in range(n_win)]


def abl_on_buffer(model, batches, fn) -> float:
    """Average one of the ablation deltas over the fixed buffer (negative = path helps)."""
    was = model.training
    model.eval()
    with torch.no_grad():
        vals = [fn(model, x.to(next(model.parameters()).device)) for x in batches]
    model.train(was)
    return float(np.mean(vals))


def inner_gate_zero_delta(model, x) -> float:
    """Loss with the loop's per-pass gates zeroed, minus the loss as trained.

    The clean ablation, and the one to trust. With the gates at zero, `m` never leaves
    `pad(z)`, so the twelve blocks x four passes contribute nothing - but the output still
    goes through the same out_norm at the same width and scale, so the stage decoder sees
    an input of the shape it was trained on. The two cruder ablations (zero the output,
    replace the output with its input) hand the decoder something out of distribution, and
    with the middle residual off that breaks it rather than removing computation: on the
    long run at step 999 `inner_compute_delta` reports 6.31 nats when uniform over 256
    bytes is 5.55, which cannot be "the loop is worth 6.3 nats".

    Negative means the loop helps.
    """
    inner = model.inner
    was_training = model.training
    model.eval()

    def _loss():
        logits, _ = model(x)
        return float(torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1)))

    saved = inner.gate.detach().clone()
    try:
        full = _loss()
        inner.gate.zero_()
        gated = _loss()
    finally:
        with torch.no_grad():
            inner.gate.copy_(saved)
        if was_training:
            model.train()
    return full - gated


@torch.no_grad()
def inner_compute_delta(model, x) -> float:
    """Loss with the loop replaced by its own input, minus the loss with the loop.

    This is the instrument that separates the two things `inner_ablation_delta` conflates.
    Zeroing the inner net's output removes the *path*, so with the middle residual switched
    off it necessarily costs a lot - the outer decoder loses every route for stage-1
    information. That says the path is connected, not that the loop computes anything.

    Replacing the inner net's output with its own input keeps the path and removes only the
    12 blocks x 4 passes, so a delta near zero here means the loop is a passthrough and its
    parameters are decorative. Measured 2026-11-30 on the 600-step arms: f6-pre1-noresid
    scores -0.284 on the zeroed ablation but only -0.0007 here; the loop had learned a
    scalar gain (its output was 193x its input and parallel to it, cos 0.9956, which the
    closing RMSNorm cancels). Negative means the loop computes something useful.
    """
    inner = model.inner
    was_training = model.training
    model.eval()

    def _loss():
        logits, _ = model(x)
        return float(torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1)))

    try:
        full = _loss()
        hook = inner.register_forward_hook(lambda _m, inp, _o: inp[0])
        try:
            replaced = _loss()
        finally:
            hook.remove()
    finally:
        if was_training:
            model.train()
    return full - replaced


def inner_ablation_delta(model, x) -> float:
    """Loss with the inner stack minus loss without it, in NATS (a difference of
    F.cross_entropy; divide by ln 2 for bits per byte). The logged key still says "bpb".

    SIGN: negative means the inner stack HELPS. Removing it (zeroing out_norm) raises the
    loss, so `full - abl` is negative for a useful second stage. This docstring said the
    opposite until 2026-11-30, which inverted every reading of the metric - the full-scale
    arms were recorded as "ablation +0.0021" and read as healthy when they meant the inner
    stack was costing 0.0021 nats. Cartesia's 1.75B reference measures -0.141 on the same
    construction, i.e. its second stage is worth 0.141 nats.
    """
    inner = model.inner
    orig = inner.out_norm
    was_training = model.training
    model.eval()

    def _loss():
        logits, _ = model(x)
        return float(torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1)))

    try:
        full = _loss()
        inner.out_norm = _ZeroOut()
        abl = _loss()
    finally:
        inner.out_norm = orig
        if was_training:
            model.train()
    return full - abl


def ratio_loss(model, cfg: HNetV5Config, weight: float, chunk_rate_weight: float = 0.0,
               chunk_rate_stages: tuple[int, ...] = (1,)):
    """Reference H-Net ratio loss (paper Eq. 10) plus an optional rate anchor.

    L = N/(N-1) * ((N-1)FG + (1-F)(1-G)), F = mean hard boundary, G = mean soft prob.

    The ratio loss alone cannot hold a chunk rate, and the reason is mechanical, not
    a guess: `b = (p > 0.5).to(dtype)` has no gradient path to `p`, so F is detached.
    The loss can only reach the router through G, the mean soft probability. When the
    router is unconfident (p clustered just under 0.5, as the stage-1 router was by
    step 65k), F is a step function of G: push the mean a little and the whole
    sequence crosses the threshold at once. Measured on the 4 KB run: keep1 sat at
    0.107 for 55k steps, then flipped to 0.002 (n1 = 1.5) on ~33% of steps, with the
    ratio loss *lower* in the collapsed mode (aux 0.047 vs 0.056).

    `chunk_rate_loss` pins the ACHIEVED HARD rate to 1/N. Applied to b.mean() it has
    no gradient either (b is detached), so it is applied to an STE hard rate:
    `b_ste = b.detach() + p - p.detach()` - forward value is the hard rate, backward
    is dp. Gradient w.r.t. p is then 2*(b_bar - target)/M per position, which is a
    direct restoring force on the rate rather than on a proxy for it.

    Stage 1 is the default target: its rate collapsed. Stage 0 sat at 0.219 against
    a 1/4.57 = 0.2188 target, i.e. already on it, so anchoring it would change
    nothing and would muddy the attribution.
    """
    total = 0.0
    keeps = []
    anchors = []
    targets = (cfg.stage0_downsample_factor,) if cfg.n_stages == 1 else (
        cfg.stage0_downsample_factor, cfg.stage1_downsample_factor)
    for i, ((p, b), n) in enumerate(zip(model.router_ios, targets)):
        total = total + weight * load_balancing_loss(p, b, n)
        anchor = 0.0
        if chunk_rate_weight and i in chunk_rate_stages:
            b_ste = b.detach() + p - p.detach()      # forward = hard rate, backward = dp
            anchor = chunk_rate_loss(b_ste.mean(), 1.0 / n)
            total = total + chunk_rate_weight * anchor
        keeps.append(float(b.float().mean().detach()))
        anchors.append(float(anchor.detach()) if torch.is_tensor(anchor) else float(anchor))
    return total, keeps, anchors


@torch.no_grad()
def eval_bpb(model, corpus: MixedCorpus, source: str, device, batches=20, bs=8,
             block=1024):
    model.eval()
    tot = n = 0
    for i, (x, y) in enumerate(corpus.iter_sequential(source, bs, block, device)):
        _, loss = model(x, y)
        tot += loss.item() * y.numel()
        n += y.numel()
        if i + 1 >= batches:
            break
    model.train()
    return tot / max(n, 1)


def save_ckpt(model, opt, out: Path, step: int, cfg: HNetV5Config, args,
              data_rng=None, pass_rng=None):
    cu = out / f"ckpt_{step:07d}.pt"
    tmp = out / f".ckpt_{step:07d}.pt.tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "hcfg": asdict(cfg), "arch": "hnet_v8", "args": vars(args),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "py_rng": random.getstate(),
                "np_rng": np.random.get_state(),
                # review 4: the python RNGs that draw the batches and the pass count were
                # not saved, so a resume replayed the first batches from step 0
                "data_rng": data_rng.getstate() if data_rng is not None else None,
                "pass_rng": pass_rng.getstate() if pass_rng is not None else None}, tmp)
    os.replace(tmp, cu)                      # atomic on POSIX: never a half-written ckpt
    return cu


def rotate_ckpts(out: Path, keep_last: int, milestone_every: int):
    ckpts = sorted(out.glob("ckpt_*.pt"))
    if len(ckpts) <= keep_last:
        return
    newest = ckpts[-1]
    ck = torch.load(newest, map_location="cpu", mmap=True, weights_only=False)  # verify
    _ = ck["step"]
    del ck
    protected = set(ckpts[-keep_last:])
    if milestone_every:
        for c in ckpts:
            try:
                s = int(c.stem.split("_")[1])
            except Exception:
                continue
            if s % milestone_every == 0:
                protected.add(c)
    for c in ckpts:
        if c not in protected:
            c.unlink()


def main():
    # v10 / review A1: a FIXED held-out buffer for the loop ablations. The in-training
    # ablations used to run on a single 2 x 2048 batch, where the noise is +/-0.003 nats
    # - larger than the -0.002 bar they were read against. Drawn once, reused every eval.
    _abl_batches = None
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/v5-small")
    ap.add_argument("--target-bytes", type=float, default=16.3e9,
                    help="data budget; steps = target-bytes / bytes-per-step")
    ap.add_argument("--steps", type=int, default=0, help="override the computed step count")
    ap.add_argument("--stop-step", type=int, default=0,
                    help="checkpoint and exit after completing this step (keeps total --steps WSD schedule intact)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-mults", default="3.0,1.7,0.9")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--decay-frac", type=float, default=0.20)
    ap.add_argument("--n-stages", type=int, default=2, choices=[1, 2],
                    help="dynamic-chunking stages (1 = stage0 -> inner; 2 = stage0 -> stage1 -> inner)")
    ap.add_argument("--inner-loops", type=int, default=4)
    ap.add_argument("--window-stage1", type=int, default=32)
    ap.add_argument("--mixer-kind", choices=["attn", "gdn", "gla", "mamba2"], default="attn",
                    help="linear mixer for the hybrid pattern (needs CUDA kernels)")
    ap.add_argument("--loop-kv-sharing", action="store_true",
                    help="GLM-5.4 cross-loop KV: pass 0 full K/V, later passes share it "
                         "plus their own sliding window (loop-local-window)")
    ap.add_argument("--loop-local-window", type=int, default=8)
    ap.add_argument("--mixer-pattern", default="A",
                    help="per-stack mixer cycle: A=full attention, G=linear mixer. "
                         "e.g. GGGA for 3 linear : 1 full")
    ap.add_argument("--layer-scale-init", type=float, default=0.0)
    ap.add_argument("--inner-pattern", default="A",
                    help="inner-loop mixer cycle; GGGGGGGA = 7 linear : 1 full attention. "
                         "Use an inner depth that is a multiple of 8 for exact 7:1")
    ap.add_argument("--inner-layers", type=int, default=None,
                    help="override the inner-loop depth (default: config, 10)")
    ap.add_argument("--flex-attention", action="store_true",
                    help="use flex_attention block masks for windowed attention (must be "
                         "enabled from initialisation: it changes kernel numerics)")
    ap.add_argument("--compile", action="store_true",
                    help="enable torch.compile optimization")
    ap.add_argument("--compile-scope", choices=["inner", "full"], default="inner",
                    help="compile scope when --compile is set (inner=model.inner only; full=full model)")
    ap.add_argument("--compile-mode",
                    choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune"],
                    default="default",
                    help="torch.compile mode")
    ap.add_argument("--ffn-align", type=int, default=0,
                    help="round SwiGLU FFN hidden dim to this multiple (0=legacy 64; 128=Tensor Core align)")
    ap.add_argument("--chunk-bucket", type=int, default=1,
                    help="round chunk_fast padded sequence length up to this multiple (1=exact)")
    ap.add_argument("--flex-kv-sharing", action="store_true",
                    help="use FlexAttention BlockMask for cross-loop kv_sharing passes r>=1")
    ap.add_argument("--ratio-loss-weight", type=float, default=0.03,
                    help="Cartesia H-Net ratio-loss weight (paper uses 0.03)")
    ap.add_argument("--router-tie", action="store_true",
                    help="tie the MIDDLE (stage-1) router's q and k projections so p is "
                         "read off the input's own adjacent cosine. Without it the "
                         "projections converge to mutual orthogonality and p flattens to "
                         "a constant (measured std 0.0028 vs 0.3191 tied), which turns "
                         "the hard boundary decision into a coin flip.")
    ap.add_argument("--inner-pre-blocks", type=int, default=0,
                    help="blocks at the inner resolution applied once BEFORE the loop. "
                         "Inkling-2-Mini frames its loop the same way (24 layers, loop "
                         "core 6..18, 3 passes). Outside the loop they are not "
                         "multiplied by the gate, so they keep a full gradient.")
    ap.add_argument("--inner-post-blocks", type=int, default=0,
                    help="blocks at the inner resolution applied once AFTER the loop")
    ap.add_argument("--inner-frame-pattern", default="GGGA",
                    help="mixer cycle for the pre/post groups. NOTE: --inner-pre-blocks N "
                         "builds N blocks, taking the pattern's first N kinds, so N=1 with "
                         "GGGA is ONE GDN layer, not a GGGA cycle (use N=4 for a cycle)")
    ap.add_argument("--inner-gate-init", type=float, default=0.0,
                    help="initial value of the inner loop's per-dimension gate. 0 keeps "
                         "the loop an exact identity at start, which also scales the inner "
                         "blocks' gradient down (measured: the gate settled at 0.02, the "
                         "inner blocks trained 31%% against the outer stack's 72%%, and "
                         "zeroing the inner stack moved held-out bpb by 0.04%%).")
    ap.add_argument("--router-tie-outer", action="store_true",
                    help="also tie the outer (stage-0) router. Off by default: stage 0's "
                         "learned router is healthy (keep0 0.219 = 1/4.57) and tying it "
                         "would change the stage-0 compression ratio.")
    ap.add_argument("--chunk-rate-weight", type=float, default=0.0,
                    help="weight on the hard-rate anchor (chunk_rate_loss, target 1/N). "
                         "0 disables it. The ratio loss alone cannot hold a chunk rate: "
                         "the hard mask is detached from p, so the loss only reaches the "
                         "router through the mean soft probability, and an unconfident "
                         "router turns the rate into a step function of that mean.")
    ap.add_argument("--chunk-rate-stages", default="1",
                    help="comma-separated stage indices the anchor applies to. Default 1 "
                         "(stage 1 is the one that collapsed; stage 0 sits on its target "
                         "already, so anchoring it would muddy attribution)")
    ap.add_argument("--no-residual-fp32", dest="residual_fp32", action="store_false",
                    help="run the residual stream in bf16 instead of the reference fp32")

    ap.add_argument("--inner-act", action="store_true",
                    help="v5: adaptive computation time - each position halts itself inside "
                         "[--inner-act-min, --inner-loops]")
    ap.add_argument("--inner-act-min", type=int, default=1)
    ap.add_argument("--act-ponder-weight", type=float, default=0.0,
                    help="fixed price in nats per loop pass used. Scale-dependent: the LM "
                         "loss falls 5.5 -> 0.3 during training, so the same price becomes "
                         "relatively more expensive and the halting head flips regime. "
                         "Prefer --act-ponder-lambda.")
    ap.add_argument("--synth-force-direct", action="store_true",
                    help="strip the token escape hatch: only bare answers, no worked "
                         "chains, so the inner loop is the only serial resource")
    ap.add_argument("--curriculum-stage", type=int, default=-1,
                    help="train one rung of the mastery ladder (see curriculum.py); "
                         "replaces the synthetic source with that stage plus rehearsal")
    ap.add_argument("--curriculum-rehearsal", type=float, default=0.15)
    ap.add_argument("--prog-task", action="store_true",
                    help="replace the synthetic source with the v9 program task: every document "
                         "states its own function, prime modulus, seed and depth, drawn fresh "
                         "(synth_prog.py). Mixed distribution, no rungs, no held-out split")
    ap.add_argument("--prog-form", default="direct", choices=["direct", "chain"])
    ap.add_argument("--prog-max-depth", type=int, default=8)
    ap.add_argument("--gate-at-end", action="store_true",
                    help="run the stage gate on the final checkpoint and log pass/fail")
    ap.add_argument("--inner-lookback", type=int, default=0,
                    help="window W: add a learned summary of the W bytes before each chunk "
                         "boundary to the loop input, so the loop reads what the chunk says")
    ap.add_argument("--chunk-recon", action="store_true",
                    help="every byte decodable from its stage-1 chunk state + offset, so the "
                         "chunk the loop reads carries its bytes (eighth finding)")
    ap.add_argument("--chunk-recon-weight", type=float, default=0.5)
    ap.add_argument("--inner-stop-correctness", action="store_true",
                    help="halt on predicted correctness: trained on whether the window is "
                         "answered right, predicted from the state at deployment")
    ap.add_argument("--corr-tau", type=float, default=0.9)
    ap.add_argument("--inner-stop-convergence", action="store_true",
                    help="train the halt signal against state convergence instead of a ponder cost - convergence is measurable at inference, loss is not")
    ap.add_argument("--conv-tau", type=float, default=0.15)
    ap.add_argument("--conv-weight", type=float, default=1.0)
    ap.add_argument("--act-ramp-frac", type=float, default=0.5,
                    help="decay the forced pass floor from inner_loops to act_min_final "
                         "over this fraction of training, so the loop runs while it learns "
                         "to be worth running before skipping is allowed")
    ap.add_argument("--act-min-final", type=int, default=1)
    ap.add_argument("--inner-stop-argmax", action="store_true",
                    help="straight-through argmax vote: the highest-poll position decides, "
                         "with the softmax gradient kept so the selector still learns")
    ap.add_argument("--act-poll-temp", type=float, default=1.0)
    ap.add_argument("--inner-stop-weighted", action="store_true",
                    help="window counter is a learned softmax-weighted mean over positions")
    ap.add_argument("--inner-stop-global", action="store_true",
                    help="one stop counter per window (mean-pooled) instead of one per "
                         "position - the version that actually saves compute")
    ap.add_argument("--inner-stop-scalar", action="store_true",
                    help="scalar stop counter that enters the loop at 0 and halts at 1, "
                         "riding with the loop instead of a free halting head")
    ap.add_argument("--inner-act-cond", action="store_true",
                    help="condition the halting head on the price, sampled per batch. The "
                         "model then learns a family of policies and the price becomes an "
                         "inference-time dial for how much compute to spend")
    ap.add_argument("--act-price-min", type=float, default=0.002)
    ap.add_argument("--act-price-max", type=float, default=0.05)
    ap.add_argument("--act-ponder-lambda", type=float, default=0.05,
                    help="dimensionless price: using the whole loop budget may cost up to "
                         "this fraction of the LM loss. lambda=1 means the full budget is "
                         "allowed to cost as much as the prediction itself")
    ap.add_argument("--inner-latent-init", choices=["input", "zero"], default="input",
                    help="v2: 'zero' starts the loop's state empty so the blocks must build "
                         "the representation instead of inheriting the input")
    ap.add_argument("--inner-input-each-pass", action="store_true",
                    help="project the inner net's input into every pass's read")
    ap.add_argument("--inner-input-mix", action="store_true",
                    help="Closing-the-Loop scalar input mix (1-a)*m + a*x into loop_norm on passes r >= 1")
    ap.add_argument("--inner-orthogonal-write", action="store_true",
                    help="remove the component of the loop's write along its own input, so "
                         "the loop cannot express itself as a scalar gain (measured: it did, "
                         "193x and parallel, which RMSNorm cancels)")
    ap.add_argument("--inner-write-norm", action="store_true",
                    help="normalise the loop's increment to unit RMS")
    ap.add_argument("--inner-proj", action="store_true",
                    help="replace PadTo/[:d_parent] in InnerLoopedNet with Linear+RMSNorm in and Linear out")
    ap.add_argument("--inner-state-norm", action="store_true",
                    help="apply parameter-free RMSNorm to m after each loop residual update")
    ap.add_argument("--middle-residual-rank", type=int, default=0,
                    help="bottleneck the middle stage's residual projection to this rank "
                         "(0 = full rank). The residual is what lets the inner net stay "
                         "decorative: measured cos(inner, residual) 0.78 at stage 1 and an "
                         "inner gradient 0.03%% of stage0's.")
    # ---- v10 (external review §4C): give the chunked path a consumer ----
    ap.add_argument("--stage0-pattern", default="",
                    help="mixer pattern for stage 0 only ('' = inherit --mixer-pattern)")
    ap.add_argument("--stage0-window", type=int, default=-1,
                    help="attention window for stage 0 only (-1 = inherit --window)")
    ap.add_argument("--stage0-encoder-layers", type=int, default=-1)
    ap.add_argument("--stage0-decoder-layers", type=int, default=-1)
    ap.add_argument("--next-chunk-head", action="store_true",
                    help="v10-b: forward next-J-bytes head on the stage-1 output")
    ap.add_argument("--next-chunk-bytes", type=int, default=8)
    ap.add_argument("--next-chunk-weight", type=float, default=0.2)
    # ---- Stage 3a (Qwen4-inspired hashed n-gram Engram memory) ----
    ap.add_argument("--engram-mode", default="none", choices=["none", "stage0", "inner"],
                    help="Stage 3a ByteEngram placement: none | stage0 (E1) | inner (E2)")
    ap.add_argument("--engram-vocab-size", type=int, default=262144)
    ap.add_argument("--engram-head-dim", type=int, default=32)
    ap.add_argument("--engram-heads-per-ngram", type=int, default=2)
    ap.add_argument("--engram-orders", default="2,3,4,6")
    ap.add_argument("--engram-conv-kernel", type=int, default=4)
    # ---- Stage 3b (mHC 4-branch Hyper-Connections inside InnerLoopedNet) ----
    ap.add_argument("--hc-count", type=int, default=1)
    ap.add_argument("--hc-lowrank", type=int, default=32)
    ap.add_argument("--hc-sinkhorn-iters", type=int, default=10)
    # ---- v17 Stage 1 (MiniMax M4 / MSA2 norms + Shared-KV MQA) ----
    ap.add_argument("--zero-centered-norm", action="store_true")
    ap.add_argument("--qk-norm", action="store_true")
    ap.add_argument("--qk-norm-wd", action="store_true")
    ap.add_argument("--shared-kv-mqa", action="store_true")
    ap.add_argument("--kv-heads", type=int, default=1)
    ap.add_argument("--kv-rope-dim", type=int, default=32)
    ap.add_argument("--kv-nope-dim", type=int, default=96)
    # ---- v17 Stage 2 (Looped Fine-Grained MoE Inner) ----
    ap.add_argument("--moe-experts", type=int, default=0)
    ap.add_argument("--moe-top-k", type=int, default=2)
    ap.add_argument("--moe-shared-experts", type=int, default=1)
    ap.add_argument("--moe-expert-hidden", type=int, default=384)
    ap.add_argument("--moe-router-mode", default="shared", choices=["shared", "per_pass"])
    ap.add_argument("--moe-bias-lr", type=float, default=1e-3)
    ap.add_argument("--moe-z-loss-weight", type=float, default=1e-4)
    # ---- v17 Stage 3 (MSA2 Exp-Free Block-Sparse Indexer + Lookahead) ----
    ap.add_argument("--msa2-sparse", action="store_true")
    ap.add_argument("--msa2-block-len", type=int, default=16)
    ap.add_argument("--msa2-pool-factor", type=int, default=4)
    ap.add_argument("--msa2-idx-heads", type=int, default=4)
    ap.add_argument("--msa2-idx-dim", type=int, default=32)
    ap.add_argument("--msa2-local-blocks", type=int, default=2)
    ap.add_argument("--msa2-top-k-blocks", type=int, default=16)
    ap.add_argument("--msa2-lookahead", type=int, default=1)
    ap.add_argument("--msa2-idx-loss-weight", type=float, default=0.05)
    ap.add_argument("--random-passes", default="",
                    help="v11: draw the pass count uniformly from LO,HI per step, so the pass "
                         "curve is in-distribution (e.g. '1,3'). Empty = always use every gate.")
    ap.add_argument("--abl-bytes", type=int, default=65536,
                    help="fixed held-out buffer for the loop ablations (review A1: >= 64 KB)")

    ap.add_argument("--middle-residual-off", action="store_true",
                    help="drop the middle stage's residual entirely, so the inner path is "
                         "the only route for stage-1 information to reach the outer decoder")
    ap.add_argument("--d-outer", type=int, default=0,
                    help="override the outer width (scaled-down search)")
    ap.add_argument("--d-middle", type=int, default=0)
    ap.add_argument("--d-inner", type=int, default=0)
    ap.add_argument("--outer-layers", type=int, default=0)
    ap.add_argument("--middle-layers", type=int, default=0)
    ap.add_argument("--decoder-layers", type=int, default=0)
    ap.add_argument("--stage0-downsample", type=float, default=4.57)
    ap.add_argument("--stage1-downsample", type=float, default=8.0)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--entity-every", type=int, default=20000)
    ap.add_argument("--samples-every", type=int, default=50000)
    ap.add_argument("--sample-prompts", default="The |She said, \"|Vaelthorn the ")
    ap.add_argument("--recall-distances", default="200,500,1000")
    ap.add_argument("--log-every", type=int, default=25)

    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--ckpt-keep", type=int, default=2)
    ap.add_argument("--milestone-every", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-from", default=None,
                    help="warm-start weights (strict=False) at step 0 with fresh optimizer/schedule")
    ap.add_argument("--fineweb-bytes", type=int, default=11_500_000_000)
    ap.add_argument("--gutenberg-bytes", type=int, default=11_500_000_000)
    ap.add_argument("--synth-bytes", type=float, default=0,
                    help="synthetic mathematics, generated on the fly (curriculum stage 1)")
    ap.add_argument("--code-bytes", type=float, default=0,
                    help="bytes of code in the mix (0 = prose only, the v1/v2 behaviour)")
    ap.add_argument("--math-bytes", type=float, default=0,
                    help="bytes of mathematics in the mix")
    ap.add_argument("--code-path", default=str(ROOT / "data/processed/code.jsonl"))
    ap.add_argument("--math-path", default=str(ROOT / "data/processed/math.jsonl"))
    ap.add_argument("--epub-npy", default=None,
                    help="packed uint8 .npy training buffer for EPUB/LN prose")
    ap.add_argument("--epub-eval-npy", default=None,
                    help="packed uint8 .npy held-out eval buffer for EPUB/LN prose")
    ap.add_argument("--epub-frac", type=float, default=0.0,
                    help="fraction of training sequences drawn from --epub-npy (0.0=disabled)")
    ap.add_argument("--source-weights", default="",
                    help="optional explicit per-source sampling weights, e.g. 'fineweb=0.45,epub=0.20,code=0.20,math=0.15' (normalized to 1.0)")
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--arch", choices=["small", "tiny"], default="small")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny model + 20 MB corpora + probes every few steps (CPU check only)")
    ap.add_argument("--allow-small-corpus", action="store_true")
    args = ap.parse_args()
    _rand_passes = None
    if args.random_passes:
        _lo, _hi = (int(v) for v in args.random_passes.split(","))
        _rand_passes = (_lo, _hi)
        print(f"pass count drawn uniformly from {_lo}..{_hi} per micro-batch", flush=True)
    if args.synth_force_direct:
        import synth_math as _sm
        _sm.FORCE_DIRECT = True
    chunk_rate_stages = tuple(int(x) for x in str(args.chunk_rate_stages).split(",")
                              if str(x).strip() != "")
    if args.smoke:
        args.arch = "tiny"
        args.steps = args.steps or 20
        args.batch_size = 2
        args.grad_accum = 1
        args.block_size = 128
        args.eval_every = 10
        args.entity_every = 10
        args.ckpt_every = 10
        args.log_every = 2
        args.fineweb_bytes = 20_000_000
        args.gutenberg_bytes = 20_000_000
        args.cache_dir = None
        args.device = "cpu"
        args.target_bytes = 0
        args.mixer_kind = "attn"      # fla kernels are CUDA-only
        args.mixer_pattern = "A"
        args.lr = 2e-5                 # the smoke test checks code paths, not convergence
        args.recall_distances = "20,40"  # tiny model's global attention is capped at 128
        args.samples_every = 10

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    if device == "cuda":
        torch.set_float32_matmul_precision("high")

    bytes_per_step = args.batch_size * args.grad_accum * args.block_size
    steps = args.steps or int(args.target_bytes // bytes_per_step)
    total_bytes = steps * bytes_per_step

    print(f"v5-small | device={device} | bytes/step={bytes_per_step} | steps={steps:,} "
          f"| data={total_bytes/1e9:.2f} GB | target {args.target_bytes/1e9:.2f} GB",
          flush=True)

    source_weights = None
    if args.source_weights:
        source_weights = {}
        for item in args.source_weights.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                sys.exit(f"invalid --source-weights entry {item!r}; expected key=val")
            k, v = item.split("=", 1)
            k = k.strip()
            try:
                source_weights[k] = float(v.strip())
            except ValueError:
                sys.exit(f"invalid weight in --source-weights {item!r}")
        if not source_weights:
            sys.exit("--source-weights was given but parsed empty")

    # a synthetic source is unbounded - every batch is freshly generated - so its quota
    # counts as corpus for this guard. A prose-only smoke run still has to clear 300 MB.
    want_epub = args.epub_frac > 0 or (
        source_weights is not None and source_weights.get("epub", 0.0) > 0.0
    )
    epub_corpus_bytes = (
        Path(args.epub_npy).stat().st_size
        if (args.epub_npy and want_epub and Path(args.epub_npy).exists())
        else 0
    )
    total_corpus_bytes = (args.fineweb_bytes + args.gutenberg_bytes +
                          args.code_bytes + args.math_bytes + args.synth_bytes +
                          epub_corpus_bytes)
    if total_corpus_bytes < 300_000_000 and not (args.allow_small_corpus or args.smoke):
        sys.exit("refusing <300 MB of corpus (AGENTS.md 'Smoke tests'); pass "
                 "--allow-small-corpus or --smoke and do not use the result as evidence")
    if args.prog_task:
        # The v9 program task: one distribution, drawn fresh per document. No rungs and no
        # held-out split - the support is ~10^9, so a fresh draw is novel by construction.
        from prog_curriculum import ProgSource
        from synth_prog import DEFAULT_MODULI
        print(f"program task: form={args.prog_form} moduli={DEFAULT_MODULI} "
              f"max_depth={args.prog_max_depth} (mixed distribution, no rungs)", flush=True)
        corpus = ProgSource(form=args.prog_form, moduli=DEFAULT_MODULI,
                            max_depth=args.prog_max_depth, seed=args.seed)
        corpus.eval_buf = None
    elif args.curriculum_stage >= 0:
        # The mastery ladder replaces the synthetic source entirely: one rung at a fixed depth
        # and form, from a held-out seed split, plus rehearsal of every earlier rung so a later
        # stage cannot erase an earlier one.
        from curriculum import CurriculumSource, STAGES
        _st = STAGES[args.curriculum_stage]
        print(f"curriculum stage {_st.idx} {_st.name}: depths={_st.depths} form={_st.form} "
              f"rehearsal={args.curriculum_rehearsal}", flush=True)
        corpus = CurriculumSource(args.curriculum_stage,
                                  rehearsal=args.curriculum_rehearsal,
                                  seed=args.seed)
        corpus.eval_buf = None
    else:
        corpus = MixedCorpus(
            str(ROOT / "data/processed/fineweb_edu.jsonl"),
            str(ROOT / "data/processed/gutenberg_norm.jsonl"),
            str(ROOT / "data/processed/splits/gutenberg_split.json"),
            fineweb_bytes=args.fineweb_bytes, gutenberg_bytes=args.gutenberg_bytes,
            code_path=args.code_path, math_path=args.math_path,
            code_bytes=int(args.code_bytes), math_bytes=int(args.math_bytes),
            synth_bytes=int(args.synth_bytes),
            epub_npy=args.epub_npy, epub_eval_npy=args.epub_eval_npy,
            epub_frac=args.epub_frac,
            source_weights=source_weights,
            cache_dir=args.cache_dir)
    cfg = build_config(args)
    model = HNetV5ByteLM(cfg).to(device)
    rng = random.Random(args.seed)
    # review 4: the pass count used to be drawn from the DATA rng, so a run with random passes
    # saw a different batch stream from its R=1 control. Own stream now.
    pass_rng = random.Random(args.seed + 100003)
    print(f"stability recipe: fixed cos<0 routing, smoothing dechunk, "
          f"ratio loss {cfg.ratio_loss_weight}, residual_fp32={cfg.residual_fp32}",
          f"chunk-rate anchor: weight={args.chunk_rate_weight} stages={chunk_rate_stages}",
          flush=True)
    n_params = model.n_params()
    print(f"params={n_params/1e6:.1f}M | stage0 keep 1/{cfg.stage0_downsample_factor} "
          f"stage1 keep 1/{cfg.stage1_downsample_factor} | R={cfg.inner_loops}", flush=True)

    groups = model.param_groups(args.lr, args.weight_decay)
    for g in groups:
        g["_mult"] = g["lr"] / args.lr
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=(device == "cuda"))

    start = 0
    if args.init_from and not args.resume:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        incompat = model.load_state_dict(ck["model"], strict=False)
        print(
            f"warm-started from {args.init_from} (strict=False): "
            f"missing={len(incompat.missing_keys)} unexpected={len(incompat.unexpected_keys)}",
            flush=True,
        )
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        saved_mults = [g["_mult"] for g in opt.param_groups]
        try:
            opt.load_state_dict(ck["opt"])
            for g, mult in zip(opt.param_groups, saved_mults):
                g["_mult"] = mult
            print(f"restored optimizer state from {args.resume}", flush=True)
        except (KeyError, RuntimeError) as e:
            # Surgery checkpoints (e.g. a replaced router) change the parameter set, so
            # the saved moments no longer apply. Start the optimizer fresh; the LR
            # schedule still continues from ck["step"].
            print(f"optimizer state not reusable ({type(e).__name__}); starting fresh",
                  flush=True)
        # save_ckpt writes `step + 1` after finishing index `step` (e.g. 100 after steps 0..99),
        # so resume continues at `ck["step"]` without skipping a step or LR index.
        start = int(ck["step"])
        if ck.get("rng") is not None:
            torch.set_rng_state(ck["rng"].cpu())
            print(f"restored RNG state from {args.resume}", flush=True)
        if ck.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([t.cpu() for t in ck["cuda_rng"]])
            print("restored CUDA RNG state", flush=True)
        if ck.get("py_rng") is not None:
            random.setstate(ck["py_rng"])
        if ck.get("np_rng") is not None:
            np.random.set_state(ck["np_rng"])
        if ck.get("data_rng") is not None:
            rng.setstate(ck["data_rng"])
            print("restored data RNG state", flush=True)
        if ck.get("pass_rng") is not None:
            pass_rng.setstate(ck["pass_rng"])
        print(f"resumed {args.resume} at step {start}", flush=True)

    train_model = model
    if args.compile and device == "cuda":
        if args.compile_scope == "full":
            model.prebuild_flex_masks(args.block_size)
            if args.flex_kv_sharing:
                torch._dynamo.config.capture_scalar_outputs = False
                torch._dynamo.config.cache_size_limit = max(
                    torch._dynamo.config.cache_size_limit, 16
                )
                train_model = torch.compile(model, mode=args.compile_mode, fullgraph=False)
                print(
                    f"torch.compile enabled (full, fullgraph=False+flex_kv, mode={args.compile_mode})",
                    flush=True,
                )
            else:
                torch._dynamo.config.capture_scalar_outputs = True
                train_model = torch.compile(model, mode=args.compile_mode, fullgraph=True)
                print(
                    f"torch.compile enabled (full, fullgraph=True, mode={args.compile_mode})",
                    flush=True,
                )
        else:
            model.prebuild_flex_masks(args.block_size)
            torch._dynamo.config.cache_size_limit = max(
                torch._dynamo.config.cache_size_limit, 64
            )
            model.inner.compile(dynamic=True, mode=args.compile_mode)
            print(
                f"torch.compile enabled (dynamic inner, mode={args.compile_mode}, "
                f"cache_limit={torch._dynamo.config.cache_size_limit})",
                flush=True,
            )

    try:
        import subprocess
        _commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                          stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        _commit = None
    _group_lrs = [{"lr": g["lr"], "mult": g["_mult"], "wd": g["weight_decay"],
                   "n_params": sum(p.numel() for p in g["params"])} for g in groups]
    (out / "config.json").write_text(json.dumps(
        {"args": vars(args), "model": asdict(cfg), "git_commit": _commit,
         "n_params": n_params, "param_group_lrs": _group_lrs}, indent=1))
    # review 4: append only when resuming; a fresh launch into an old directory used to
    # append to the previous launch's log (v10-b carries two launches in one file)
    log_f = open(out / "log.jsonl", "a" if args.resume else "w", encoding="utf-8")

    stop = {"flag": False}

    def _sig(*_):
        stop["flag"] = True
        print("\nSIGNAL: checkpoint at the end of this step", flush=True)

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    warmup = int(steps * args.warmup_frac)    # review 4: 0 means no warmup (true constant LR)
    ratio_w = cfg.ratio_loss_weight
    use_amp = device == "cuda"
    use_incremental = (
        getattr(model, "supports_incremental", True)
        and cfg.n_stages == 2
        and not cfg.inner_write_norm
        and not cfg.inner_proj
        and not cfg.inner_input_mix
        and not cfg.inner_input_each_pass
        and not cfg.inner_orthogonal_write
        and cfg.inner_pre_blocks == 0
        and cfg.inner_post_blocks == 0
        and not cfg.inner_act
        and not cfg.inner_stop_scalar
        and not cfg.inner_state_norm
    )
    if not use_incremental and args.samples_every:
        print("samples: using full-forward decoder (1-stage / write_norm / hybrid mixer compatible)",
              flush=True)
    model.train()
    t0 = last = time.time()
    acc = acc_aux = acc_gnorm = acc_anchor = acc_lm = 0.0
    keeps: list[list[float]] = [[], []]
    probe_prose = b" ".join(corpus.probe_docs)[:200_000]

    for step in range(start, steps):
        lr = args.lr * lr_at(step, steps, warmup, args.decay_frac)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("_mult", 1.0)

        if args.inner_stop_scalar and args.act_ramp_frac > 0:
            # ramped floor: the loop is forced to run while it is still learning to be useful,
            # then skipping is progressively allowed. Without this the counter collapses to one
            # pass within ~200 steps, because early on the loop's random increments add noise
            # and halting immediately lowers the loss.
            ramp = max(int(steps * args.act_ramp_frac), 1)
            frac = min(1.0, step / ramp)
            lo = cfg.inner_loops - (cfg.inner_loops - args.act_min_final) * frac
            model.inner.act_min_now = int(round(lo))
        opt.zero_grad(set_to_none=True)
        acc = acc_aux = acc_gnorm = acc_anchor = acc_ponder = acc_conv = acc_recon = acc_lm = 0.0
        acc_src_fracs: dict[str, float] = {k: 0.0 for k in corpus.weights}
        keeps = [[], []]
        for _ in range(args.grad_accum):
            x, y = corpus.get_batch(args.batch_size, args.block_size, rng, device)
            _bf = getattr(corpus, "last_batch_fracs", None) or {}
            for _sk in corpus.weights:
                acc_src_fracs[_sk] = acc_src_fracs.get(_sk, 0.0) + float(_bf.get(_sk, 0.0)) / args.grad_accum
            if _rand_passes is not None:
                # v11: draw the pass count per micro-batch, so the pass curve is measured in
                # distribution. Reset to None so eval/diagnostics still use every gate.
                model.inner._passes_override = pass_rng.randint(*_rand_passes)
            with torch.autocast("cuda" if use_amp else "cpu",
                                dtype=torch.bfloat16 if use_amp else torch.float32,
                                enabled=use_amp):
                if train_model is not model:
                    logits, loss, _router_ios = train_model(x, y, return_router_ios=True)
                    model.router_ios = _router_ios
                else:
                    logits, loss = model(x, y)
            model.inner._passes_override = None
            al, keepl, anchors = ratio_loss(model, cfg, ratio_w,
                                            chunk_rate_weight=args.chunk_rate_weight,
                                            chunk_rate_stages=chunk_rate_stages)
            total = loss + al
            _moe_aux = collect_moe_aux_loss(model)
            if _moe_aux is not None:
                total = total + _moe_aux
            _msa2_aux = collect_msa2_aux_loss(model)
            if _msa2_aux is not None:
                total = total + _msa2_aux
            if args.inner_stop_correctness:
                # target: was this window answered correctly at full depth? Free in training,
                # unavailable at deployment - the head learns to predict it from the state.
                with torch.no_grad():
                    acc_t = (logits.argmax(-1) == y).float().mean(dim=1, keepdim=True)
                    tgt = (acc_t >= args.corr_tau).float().unsqueeze(-1)
                _incs = getattr(model.inner, "last_incs", None)
                if _incs:
                    cl = sum(torch.nn.functional.binary_cross_entropy(
                        p.float().clamp(1e-6, 1 - 1e-6),
                        tgt.expand_as(p)) for p in _incs) / len(_incs)
                    acc_conv += float(cl) / args.grad_accum
                    total = total + args.conv_weight * cl
            _conv = getattr(model.inner, "last_conv", None)
            if args.inner_stop_convergence and _conv is not None:
                # supervised: the halt signal predicts whether the state has converged, which
                # is computable at deployment from the loop alone - unlike the loss
                lo, tg = _conv
                cl = sum(torch.nn.functional.binary_cross_entropy(
                    p.float().clamp(1e-6, 1 - 1e-6), t.float()) for p, t in zip(lo, tg))
                cl = cl / max(len(lo), 1)
                acc_conv += float(cl) / args.grad_accum
                total = total + args.conv_weight * cl
            if args.inner_act or args.inner_stop_scalar:
                # v5: charge for the loop passes actually used. Without this the halting head
                # never halts; with a fixed nats price the charge is scale-dependent, which
                # is why weight 0.02 and 0.1 both collapsed to one pass - by the time the LM
                # loss is 0.3 nats, 0.02*11 = 0.22 for the extra passes dwarfs the 0.06 nats
                # they buy. Expressing the price as a fraction of the current loss keeps the
                # trade dimensionless and constant across training.
                ponder = model.inner.last_ponder
                if args.inner_act_cond:
                    # charge at the price the halting head was actually conditioned on, so
                    # the policy and the cost it was trained against agree
                    price = float(getattr(model.inner, "last_price",
                                          args.act_ponder_lambda))
                elif args.act_ponder_lambda > 0:
                    price = args.act_ponder_lambda * float(loss.detach()) / cfg.inner_loops
                else:
                    price = args.act_ponder_weight
                total = total + price * ponder
                acc_ponder += float(ponder.detach()) / args.grad_accum
            (total / args.grad_accum).backward()
            acc += loss.item() / args.grad_accum
            acc_aux += float(al) / args.grad_accum
            if model.last_recon is not None:
                acc_recon += float(model.last_recon) / args.grad_accum
                acc_lm += float(model.last_lm) / args.grad_accum
            acc_anchor += float(sum(anchors)) / args.grad_accum
            for i, v in enumerate(keepl):
                keeps[i].append(v)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        acc_gnorm += float(gn)
        opt.step()
        update_moe_biases(model)
        if step % args.log_every == 0:
            dt = max(time.time() - last, 1e-9)
            last = time.time()
            km = [float(np.mean(k)) if k else float("nan") for k in keeps]
            n1 = float(model.router_ios[-1][1].float().sum(1).mean())
            # `acc` accumulates the model's LM cross-entropy only: the ratio, anchor, ponder
            # and recon terms all go to their own accumulators. So acc/ln2 IS the LM bpb and
            # always matches the console print. It previously read `acc_lm`, which is only
            # accumulated when --chunk-recon is on, so every other run logged bpb=0.0 while
            # printing the right number — the structured log and the console disagreed.
            rec = {"step": step, "loss": acc, "bpb": acc / math.log(2), "lr": lr,
                   "recon": acc_recon,
                   "aux": acc_aux, "anchor": acc_anchor,
                   "grad_norm": acc_gnorm / args.grad_accum,
                   "keep0": round(km[0], 3), "keep1": round(km[1], 3),
                   "inner_tokens": round(n1, 1),
                   "act_passes": round(acc_ponder, 3) if (args.inner_act or args.inner_stop_scalar) else None,
                   "bytes_per_s": round(bytes_per_step * args.log_every / dt),
                   "mem_alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 1)
                   if use_amp else 0.0,
                   "mem_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)
                   if use_amp else 0.0,
                   "host_ram_gib": round(_host_ram_used_gib(), 2)}
            if args.epub_frac > 0 or source_weights:
                for _sk, _fv in acc_src_fracs.items():
                    rec[f"{_sk}_frac"] = round(_fv, 4)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            _mix_str = ""
            if source_weights:
                _mix_str = "mix=" + "/".join(
                    f"{k[:2]}:{acc_src_fracs.get(k, 0.0):.2f}" for k in corpus.weights
                ) + " "
            elif args.epub_frac > 0:
                _mix_str = f"epub={acc_src_fracs.get('epub', 0.0):.2f} "
            print(f"step {step:7d}/{steps} loss={acc:.4f} bpb={acc/math.log(2):.4f} "
                  f"lr={lr:.2e} keep={km[0]:.2f}/{km[1]:.2f} n1={n1:.0f} "
                  + _mix_str
                  + (f"passes={acc_ponder:.2f} "
                     if (args.inner_act or args.inner_stop_scalar) else "")
                  + (f"recon={rec['recon']:.3f} " if rec.get("recon") is not None else "")
                  + f"{rec['bytes_per_s']/1e3:.1f} KB/s mem={rec['mem_alloc_gb']:.1f}G ram={rec['host_ram_gib']:.1f}G",
                  flush=True)
            pass

        if (step + 1) % args.eval_every == 0 or stop["flag"]:
            model.eval()
            rec = {"step": step}
            amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp \
                else __import__("contextlib").nullcontext()
            with amp_ctx:
                # skip a source that is not in the mix: an empty buffer evaluates to 0.0,
                # which reads as a perfect score in the log
                if args.fineweb_bytes > 0:
                    rec["heldout_fineweb"] = eval_bpb(
                        model, corpus, "fineweb", device, args.eval_batches,
                        args.batch_size, args.block_size)
                    rec["heldout_fineweb_bpb"] = rec["heldout_fineweb"] / math.log(2)
                if args.gutenberg_bytes > 0:
                    rec["heldout_gutenberg"] = eval_bpb(
                        model, corpus, "gutenberg", device, args.eval_batches,
                        args.batch_size, args.block_size)
                    rec["heldout_gutenberg_bpb"] = rec["heldout_gutenberg"] / math.log(2)
                for extra in ("code", "math", "synth", "epub"):
                    if extra in corpus.eval_bufs and len(corpus.eval_bufs[extra]) > args.block_size + 1:
                        rec[f"heldout_{extra}"] = eval_bpb(
                            model, corpus, extra, device, args.eval_batches,
                            args.batch_size, args.block_size)
                        rec[f"heldout_{extra}_bpb"] = rec[f"heldout_{extra}"] / math.log(2)
                model.eval()   # eval_bpb toggles train() at its end; keep probes in eval
                rec["loop"] = model.loop_instrument()
                xb, _ = corpus.get_batch(2, args.block_size, random.Random(step + 7), device)
                if _abl_batches is None:
                    _abl_batches = build_abl_buffer(corpus, args.abl_bytes, args.block_size, device)
                    print(f"  ablations run on a fixed {sum(x.numel() for x in _abl_batches):,}"
                          f"-byte buffer ({len(_abl_batches)} batches)", flush=True)
                rec["scale"] = model.scale_trace(xb)
                rec["rep"] = model.representation_stats(xb)
                # Is the inner stack load-bearing? Ablate it on one held-out batch and
                # compare. Measured on the 4 KB run: -0.04% at step 60,000 (n1=110) and
                # -0.10% at step 69,570 (n1=1) - i.e. the second stage was never carrying
                # the loss, which is what let the stage-1 collapse go unnoticed.
                rec["inner_ablation_bpb_delta"] = abl_on_buffer(model, _abl_batches,
                                                                inner_ablation_delta)
                # the key above says bpb but the value is NATS (a difference of F.cross_entropy);
                # kept so old logs and tools still parse. This is the honest name.
                rec["inner_ablation_delta_nats"] = rec["inner_ablation_bpb_delta"]
                rec["inner_compute_delta"] = abl_on_buffer(model, _abl_batches,
                                                           inner_compute_delta)
                rec["inner_gate_zero_delta"] = abl_on_buffer(model, _abl_batches,
                                                             inner_gate_zero_delta)
                if model.last_next is not None:
                    rec["next_chunk_nats"] = float(model.last_next)
                    model.last_next = None
                rec["inner_pass_curve"] = inner_pass_curve(model, _abl_batches)   # fixed 64 KB buffer
                if args.inner_act or args.inner_stop_scalar:
                    with torch.no_grad():
                        model(xb)      # one forward to fill last_act
                    rec["act"] = dict(model.inner.last_act)
                gi, go, gshare = inner_grad_share(model, xb)
                rec["inner_grad_share_pct"] = gshare
                rec["inner_grad_norm"] = gi
                rec["stage0_grad_norm"] = go
                rec["recall"] = recall_probe(
                    model, probe_prose, device,
                    distances=tuple(int(d) for d in args.recall_distances.split(",")))
                if args.entity_every > 0 and (step + 1) % args.entity_every == 0:
                    rec["entity"] = name_split(model, corpus.probe_docs, device)
            samples = None
            if args.samples_every and ((step + 1) % args.samples_every == 0 or (step + 1) == steps):
                model.eval()
                samples = []
                for i, pr in enumerate([p.encode() for p in args.sample_prompts.split("|")]):
                    if use_incremental:
                        g = generate_bytes(model, pr, 120, temperature=0.8, top_k=0, seed=i)
                    else:
                        g = sample_full_forward(
                            model, pr, 120, temperature=0.8, top_p=0.92, seed=i, device=device
                        )
                    samples.append({"prompt": pr.decode("utf-8", "replace"),
                                    "text": g.decode("utf-8", "replace")})
                rec["samples"] = samples
                model.train()
            gate = rec["loop"]["gate_means"]
            rc = rec["recall"].get("500", {})
            rp = rec["rep"]
            extra_str = "".join(
                f" {k[8:-4]}={rec[k]:.4f}"
                for k in ("heldout_code_bpb", "heldout_math_bpb", "heldout_synth_bpb", "heldout_epub_bpb")
                if k in rec)
            prose = "".join(
                f" {k}={rec[k]:.4f}" for k in ("heldout_fineweb_bpb",
                                               "heldout_gutenberg_bpb") if k in rec)
            print(f"  EVAL step {step} bpb{prose}{extra_str} "
                  f"gates={gate} corr={rec['loop']['gate_corr_vs_0']} "
                  f"recall500={rc.get('margin', float('nan')):.3f} | "
                  f"rep s0cos={rp['stage0_cos_mean']:.2f} "
                  f"s1cos={rp['stage1_cos_mean']:.3f}±{rp['stage1_cos_std']:.3f} "
                  f"svratio={rp['stage1_sv_ratio']:.1f} n1={rp['stage1_tokens']} | "
                  f"router p0={rp['p0_mean']:.3f}±{rp['p0_std']:.3f} "
                  f"p1={rp['p1_mean']:.3f}±{rp['p1_std']:.3f} "
                  f"p1_at_thr={rp['p1_frac_thr']:.3f} | "
                  f"inner cos={rec['scale'].get('inner_cos', float('nan')):.4f} "
                  f"delta={rec['scale'].get('inner_delta_rel', float('nan')):.4f} | "
                  f"[nats, neg=helps] "
                  f"abl={rec.get('inner_ablation_bpb_delta', float('nan')):+.4f} "
                  f"compute={rec.get('inner_compute_delta', float('nan')):+.4f} "
                  f"loop(gate0)={rec.get('inner_gate_zero_delta', float('nan')):+.4f} "
                  f"gshare={rec.get('inner_grad_share_pct', float('nan')):.3f}% "
                  f"passes=" + ",".join(
                      f"{k}:{v:.3f}" for k, v in rec.get("inner_pass_curve", {}).items()),
                flush=True)
            if samples:
                for smp in samples:
                    print(f"    SAMPLE {smp['prompt']!r} -> {smp['text']!r}", flush=True)
            # ---- failure alarms, not metrics -------------------------------------
            # A flat router probability means the hard boundary decision is noise: the
            # keep rate becomes a coin flip on a ~0.003 bias. It also means the stage-1
            # chunks are arbitrary, so the inner stack gets nothing to work with. The
            # first real 4 KB run carried s1cos=0.99 for ~50,000 steps and this was read
            # as a metric rather than as an alarm; make it loud.
            alarms = []
            if rp["p1_std"] < 0.05:
                alarms.append(f"stage-1 router p is flat (std {rp['p1_std']:.4f} < 0.05): "
                              f"the hard boundary decision is noise")
            if rp["p1_frac_thr"] > 0.5:
                alarms.append(f"stage-1 router p has {rp['p1_frac_thr']:.0%} of positions "
                              f"within +/-0.05 of the cut")
            if rp["stage0_cos_mean"] > 0.9:
                alarms.append(f"stage-0 representation collapsed (adj cos "
                              f"{rp['stage0_cos_mean']:.3f})")
            if rp["stage1_cos_mean"] > 0.9:
                alarms.append(f"stage-1 representation collapsed (adj cos "
                              f"{rp['stage1_cos_mean']:.3f})")
            abl = rec.get("inner_ablation_bpb_delta")
            # |delta| small means decorative either way; sign is not the trigger
            if abl is not None and abl > -0.002:
                alarms.append(f"inner stack contributes nothing (ablation delta "
                              f"{abl:+.4f} nats)")
            cmp_delta = rec.get("inner_compute_delta")
            if cmp_delta is not None and cmp_delta > -0.002:
                alarms.append(f"inner loop is a passthrough (compute delta "
                              f"{cmp_delta:+.4f} nats - replacing the loop with its own "
                              f"input costs nothing)")
            for a in alarms:
                print(f"  !! ALARM step {step}: {a}", flush=True)
            rec["alarms"] = alarms
            if "entity" in rec:
                e = rec["entity"]
                print(f"  ENTITY n={e['n']} split s0 word={e['word_stage0']:.2f} "
                      f"name={e['name_stage0']:.2f} | s1 word={e['word_stage1']:.2f} "
                      f"name={e['name_stage1']:.2f}", flush=True)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            if samples:
                for sm in samples:
                    print(f"  SAMPLE {sm['prompt']!r} -> {sm['text']!r}", flush=True)
            model.train()

        if args.stop_step and (step + 1) >= args.stop_step:
            stop["flag"] = True
        if (step + 1) % args.ckpt_every == 0 or stop["flag"] or step == steps - 1:
            cu = save_ckpt(model, opt, out, step + 1, cfg, args, data_rng=rng, pass_rng=pass_rng)
            rotate_ckpts(out, args.ckpt_keep, args.milestone_every)
            print(f"  saved {cu}", flush=True)
            if stop["flag"]:
                break

    log_f.close()
    print(f"done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()