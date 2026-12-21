"""Train HNetV5ByteLM from scratch or `--init-from` checkpoint (`WSD`, `--compile-scope`, ablations)."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from attention import collect_msa2_aux_loss  # noqa: E402
from common import ROOT, amp_ctx, git_commit, host_ram_used_gib as _host_ram_used_gib, wsd_lr as lr_at  # noqa: E402
from data_v5 import MixedCorpus  # noqa: E402
from hnet_ops import chunk_rate_loss, load_balancing_loss  # noqa: E402
from hnet_v5 import HNetV5ByteLM, HNetV5Config  # noqa: E402
from incremental import generate_bytes  # noqa: E402
from moe import collect_moe_aux_loss, update_moe_biases  # noqa: E402
from probes import name_split, recall_probe  # noqa: E402
from eval_suite import sample_full_forward  # noqa: E402

_CFG_TINY = dict(
    d_outer=64, d_middle=96, d_inner=128, outer_layers=2, middle_layers=2,
    decoder_layers=2, window=32, window_stage1=16, ffn_mult=2.0, inner_layers=2,
)
_ARG_TO_CFG = {
    "stage0_downsample": "stage0_downsample_factor",
    "stage1_downsample": "stage1_downsample_factor",
    "router_tie": "router_tie_middle",
}


def build_config(args) -> HNetV5Config:
    cfg = HNetV5Config(**_CFG_TINY) if args.arch == "tiny" else HNetV5Config.small()
    valid = {f.name for f in fields(HNetV5Config)}
    updates: dict = {}
    for k, v in vars(args).items():
        ck = _ARG_TO_CFG.get(k, k)
        if ck not in valid or v is None:
            continue
        if ck in ("d_outer", "d_middle", "d_inner", "outer_layers", "middle_layers", "decoder_layers", "inner_layers") and not v:
            continue
        updates[ck] = v
    updates["engram_orders"] = tuple(int(x) for x in args.engram_orders.split(",") if x.strip())
    updates["lr_multipliers"] = tuple(float(x) for x in args.lr_mults.split(","))
    return replace(cfg, **updates)


class _ZeroOut(torch.nn.Module):
    def forward(self, t):
        return torch.zeros_like(t)


def _ce_nats(model, x) -> float:
    logits, _ = model(x)
    return float(F.cross_entropy(logits[:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1)))


@torch.no_grad()
def inner_pass_curve(model, x) -> dict:
    batches = list(x) if isinstance(x, (list, tuple)) else [x]
    inner, was_training = model.inner, model.training
    model.eval()
    saved = inner.gate.detach().clone()
    curves = {}
    try:
        for n in range(1, saved.shape[0] + 1):
            inner.gate.zero_()
            inner.gate[:n].copy_(saved[:n])
            curves[f"n{n}"] = sum(_ce_nats(model, xb) for xb in batches) / len(batches)
    finally:
        inner.gate.copy_(saved)
        model.train(was_training)
    return curves


def inner_grad_share(model, x):
    inner, was_training = model.inner, model.training
    try:
        model.train()
        model.zero_grad(set_to_none=True)
        _loss = F.cross_entropy(model(x)[0][:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1))
        _loss.backward()
        def norm_of(mod):
            return sum(float(p.grad.detach().float().pow(2).sum()) for p in mod.parameters() if p.grad is not None) ** 0.5
        gi, go = norm_of(inner), norm_of(model.stage0)
        model.zero_grad(set_to_none=True)
        return gi, go, gi / max(gi + go, 1e-12) * 100.0
    except Exception as e:
        print(f"  !! inner_grad_share failed: {type(e).__name__}: {e}", file=sys.stderr)
        return float("nan"), float("nan"), float("nan")
    finally:
        collect_moe_aux_loss(model)
        collect_msa2_aux_loss(model)
        model.zero_grad(set_to_none=True)
        model.train(was_training)


@torch.no_grad()
def build_abl_buffer(corpus, nbytes: int, block: int, device):
    src = "fineweb" if "fineweb" in corpus.eval_bufs and len(corpus.eval_bufs["fineweb"]) > 0 \
        else next(k for k, v in corpus.eval_bufs.items() if len(v) > 0)
    buf = corpus.eval_bufs[src]
    n_win = min(int(nbytes), len(buf)) // block
    assert n_win >= 1, f"abl buffer too small: {len(buf)} bytes"
    sel = np.asarray(buf[: n_win * block], dtype=np.int64)
    return [torch.from_numpy(sel[i * block:(i + 1) * block]).unsqueeze(0).to(device) for i in range(n_win)]


def abl_on_buffer(model, batches, fn) -> float:
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        vals = [fn(model, x.to(dev)) for x in batches]
    model.train(was)
    return float(np.mean(vals))


def inner_gate_zero_delta(model, x) -> float:
    inner, was_training = model.inner, model.training
    model.eval()
    saved = inner.gate.detach().clone()
    try:
        full = _ce_nats(model, x)
        inner.gate.zero_()
        return full - _ce_nats(model, x)
    finally:
        with torch.no_grad():
            inner.gate.copy_(saved)
        model.train(was_training)


@torch.no_grad()
def inner_compute_delta(model, x) -> float:
    was_training = model.training
    model.eval()
    try:
        full = _ce_nats(model, x)
        hook = model.inner.register_forward_hook(lambda _m, inp, _o: inp[0])
        try:
            return full - _ce_nats(model, x)
        finally:
            hook.remove()
    finally:
        model.train(was_training)


def inner_ablation_delta(model, x) -> float:
    inner, orig, was_training = model.inner, model.inner.out_norm, model.training
    model.eval()
    try:
        full = _ce_nats(model, x)
        inner.out_norm = _ZeroOut()
        return full - _ce_nats(model, x)
    finally:
        inner.out_norm = orig
        model.train(was_training)


def ratio_loss(model, cfg: HNetV5Config, weight: float, chunk_rate_weight: float = 0.0,
               chunk_rate_stages: tuple[int, ...] = (1,)):
    total, keeps, anchors = 0.0, [], []
    targets = (cfg.stage0_downsample_factor,) if cfg.n_stages == 1 else (
        cfg.stage0_downsample_factor, cfg.stage1_downsample_factor)
    for i, ((p, b), n) in enumerate(zip(model.router_ios, targets)):
        total = total + weight * load_balancing_loss(p, b, n)
        anchor = 0.0
        if chunk_rate_weight and i in chunk_rate_stages:
            b_ste = b.detach() + p - p.detach()
            anchor = chunk_rate_loss(b_ste.mean(), 1.0 / n)
            total = total + chunk_rate_weight * anchor
        keeps.append(float(b.float().mean().detach()))
        anchors.append(float(anchor.detach()) if torch.is_tensor(anchor) else float(anchor))
    return total, keeps, anchors


@torch.no_grad()
def eval_bpb(model, corpus: MixedCorpus, source: str, device, batches=20, bs=8, block=1024):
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


def save_ckpt(model, opt, out: Path, step: int, cfg: HNetV5Config, args, data_rng=None, pass_rng=None):
    cu = out / f"ckpt_{step:07d}.pt"
    tmp = out / f".ckpt_{step:07d}.pt.tmp"
    torch.save({
        "model": model.state_dict(), "opt": opt.state_dict(), "step": step,
        "hcfg": asdict(cfg), "arch": "hnet_v8", "args": vars(args),
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "py_rng": random.getstate(), "np_rng": np.random.get_state(),
        "data_rng": data_rng.getstate() if data_rng is not None else None,
        "pass_rng": pass_rng.getstate() if pass_rng is not None else None,
    }, tmp)
    os.replace(tmp, cu)
    return cu


def rotate_ckpts(out: Path, keep_last: int, milestone_every: int):
    ckpts = sorted(out.glob("ckpt_*.pt"))
    if len(ckpts) <= keep_last:
        return
    _ = torch.load(ckpts[-1], map_location="cpu", mmap=True, weights_only=False)["step"]
    protected = set(ckpts[-keep_last:])
    if milestone_every:
        for c in ckpts:
            try:
                if int(c.stem.split("_")[1]) % milestone_every == 0:
                    protected.add(c)
            except Exception:
                continue
    for c in ckpts:
        if c not in protected:
            c.unlink()


def print_run_status(run_arg: str) -> int:
    if run_arg == "NEWEST":
        cands = [p for p in (ROOT / "runs").iterdir() if p.is_dir() and (p / "log.jsonl").exists()]
        run = max(cands, key=lambda p: (p / "log.jsonl").stat().st_mtime)
    else:
        run = Path(run_arg) if Path(run_arg).is_absolute() else (ROOT / run_arg)
    log = run / "log.jsonl"
    if not log.exists():
        print(f"no log.jsonl in {run}")
        return 1
    rows = [json.loads(line) for line in log.open() if line.strip()]
    args = json.loads((run / "config.json").read_text()).get("args", {})
    per_step = (args.get("batch_size") or 1) * (args.get("grad_accum") or 1) * (args.get("block_size") or 1)
    total = args.get("steps") or (int(args["target_bytes"] // per_step) if args.get("target_bytes") else None)
    last = rows[-1]
    bps, done = last.get("bytes_per_s") or 0.0, last["step"] + 1
    eta = f"{(total - done) * per_step / bps / 3600:.1f} h ({(total - done) * per_step / bps / 86400:.1f} d)" if (total and bps) else "?"
    active = subprocess.run(["systemctl", "--user", "is-active", "prosium-v5-fixed.service"], capture_output=True, text=True).stdout.strip()
    print(f"run      {run.relative_to(ROOT) if run.is_relative_to(ROOT) else run}\nunit     {active}")
    print(f"progress {done:,} / {total:,} steps ({done / max(total, 1) * 100:.1f}%)" if total else f"progress {done:,} steps")
    print(f"rate     {bps / 1000:.1f} KB/s      ETA {eta}")
    print(f"batch    {args.get('batch_size')}x{args.get('grad_accum')}x{args.get('block_size')} bytes per step")
    evals = [r for r in rows if "inner_ablation_bpb_delta" in r]
    if evals:
        print(f"\n{'step':>7} {'bpb_fw':>8} {'bpb_gu':>8} {'abl':>9} {'compute':>9} {'loop':>9} {'s1cos':>7} {'p1std':>6} {'recall1k':>9} alarms")
        f = lambda v, w=8, d=4: f"{v:{w}.{d}f}" if isinstance(v, (int, float)) else " " * (w - 1) + "-"  # noqa: E731
        for r in evals:
            rep = r.get("rep") or {}
            rec1k = ((r.get("recall") or {}).get("1000") or {}).get("margin")
            print(f"{r['step']:>7} {f(r.get('heldout_fineweb_bpb'))} {f(r.get('heldout_gutenberg_bpb'))} "
                  f"{f(r.get('inner_ablation_bpb_delta'), 9)} {f(r.get('inner_compute_delta'), 9)} "
                  f"{f(r.get('inner_gate_zero_delta'), 9)} {f(rep.get('stage1_cos_mean'), 7, 3)} "
                  f"{f(rep.get('p1_std'), 6, 3)} {f(rec1k, 9, 3)} {len(r.get('alarms') or [])}")
        alarms = list(dict.fromkeys(a for r in evals for a in (r.get("alarms") or [])))
        if alarms:
            print()
            for a in alarms:
                print(f"  ALARM  {a}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", nargs="?", const="NEWEST", default=None, help="print status for a run dir (default: newest)")
    ap.add_argument("--out", default="runs/v5-small")
    ap.add_argument("--target-bytes", type=float, default=16.3e9)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--stop-step", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-mults", default="3.0,1.7,0.9")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--decay-frac", type=float, default=0.20)
    ap.add_argument("--n-stages", type=int, default=2, choices=[1, 2])
    ap.add_argument("--inner-loops", type=int, default=4)
    ap.add_argument("--window-stage1", type=int, default=32)
    ap.add_argument("--mixer-kind", choices=["attn", "gdn", "gla", "mamba2"], default="attn")
    ap.add_argument("--loop-kv-sharing", action="store_true")
    ap.add_argument("--loop-local-window", type=int, default=8)
    ap.add_argument("--mixer-pattern", default="A")
    ap.add_argument("--layer-scale-init", type=float, default=0.0)
    ap.add_argument("--inner-pattern", default="A")
    ap.add_argument("--inner-layers", type=int, default=None)
    ap.add_argument("--flex-attention", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-scope", choices=["inner", "full"], default="inner")
    ap.add_argument("--compile-mode", choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune"], default="default")
    ap.add_argument("--ffn-align", type=int, default=0)
    ap.add_argument("--chunk-bucket", type=int, default=1)
    ap.add_argument("--flex-kv-sharing", action="store_true")
    ap.add_argument("--ratio-loss-weight", type=float, default=0.03)
    ap.add_argument("--router-tie", action="store_true")
    ap.add_argument("--inner-pre-blocks", type=int, default=0)
    ap.add_argument("--inner-post-blocks", type=int, default=0)
    ap.add_argument("--inner-frame-pattern", default="GGGA")
    ap.add_argument("--inner-gate-init", type=float, default=0.0)
    ap.add_argument("--router-tie-outer", action="store_true")
    ap.add_argument("--chunk-rate-weight", type=float, default=0.0)
    ap.add_argument("--chunk-rate-stages", default="1")
    ap.add_argument("--no-residual-fp32", dest="residual_fp32", action="store_false")
    ap.add_argument("--inner-act", action="store_true")
    ap.add_argument("--inner-act-min", type=int, default=1)
    ap.add_argument("--act-ponder-weight", type=float, default=0.0)
    ap.add_argument("--synth-force-direct", action="store_true")
    ap.add_argument("--curriculum-stage", type=int, default=-1)
    ap.add_argument("--curriculum-rehearsal", type=float, default=0.15)
    ap.add_argument("--prog-task", action="store_true")
    ap.add_argument("--prog-form", default="direct", choices=["direct", "chain"])
    ap.add_argument("--prog-max-depth", type=int, default=8)
    ap.add_argument("--gate-at-end", action="store_true")
    ap.add_argument("--inner-lookback", type=int, default=0)
    ap.add_argument("--chunk-recon", action="store_true")
    ap.add_argument("--chunk-recon-weight", type=float, default=0.5)
    ap.add_argument("--inner-stop-correctness", action="store_true")
    ap.add_argument("--corr-tau", type=float, default=0.9)
    ap.add_argument("--inner-stop-convergence", action="store_true")
    ap.add_argument("--conv-tau", type=float, default=0.15)
    ap.add_argument("--conv-weight", type=float, default=1.0)
    ap.add_argument("--act-ramp-frac", type=float, default=0.5)
    ap.add_argument("--act-min-final", type=int, default=1)
    ap.add_argument("--inner-stop-argmax", action="store_true")
    ap.add_argument("--act-poll-temp", type=float, default=1.0)
    ap.add_argument("--inner-stop-weighted", action="store_true")
    ap.add_argument("--inner-stop-global", action="store_true")
    ap.add_argument("--inner-stop-scalar", action="store_true")
    ap.add_argument("--inner-act-cond", action="store_true")
    ap.add_argument("--act-price-min", type=float, default=0.002)
    ap.add_argument("--act-price-max", type=float, default=0.05)
    ap.add_argument("--act-ponder-lambda", type=float, default=0.05)
    ap.add_argument("--inner-latent-init", choices=["input", "zero"], default="input")
    ap.add_argument("--inner-input-each-pass", action="store_true")
    ap.add_argument("--inner-input-mix", action="store_true")
    ap.add_argument("--inner-orthogonal-write", action="store_true")
    ap.add_argument("--inner-write-norm", action="store_true")
    ap.add_argument("--inner-proj", action="store_true")
    ap.add_argument("--inner-state-norm", action="store_true")
    ap.add_argument("--middle-residual-rank", type=int, default=0)
    ap.add_argument("--stage0-pattern", default="")
    ap.add_argument("--stage0-window", type=int, default=-1)
    ap.add_argument("--stage0-encoder-layers", type=int, default=-1)
    ap.add_argument("--stage0-decoder-layers", type=int, default=-1)
    ap.add_argument("--next-chunk-head", action="store_true")
    ap.add_argument("--next-chunk-bytes", type=int, default=8)
    ap.add_argument("--next-chunk-weight", type=float, default=0.2)
    ap.add_argument("--engram-mode", default="none", choices=["none", "stage0", "inner"])
    ap.add_argument("--engram-vocab-size", type=int, default=262144)
    ap.add_argument("--engram-head-dim", type=int, default=32)
    ap.add_argument("--engram-heads-per-ngram", type=int, default=2)
    ap.add_argument("--engram-orders", default="2,3,4,6")
    ap.add_argument("--engram-conv-kernel", type=int, default=4)
    ap.add_argument("--hc-count", type=int, default=1)
    ap.add_argument("--hc-lowrank", type=int, default=32)
    ap.add_argument("--hc-sinkhorn-iters", type=int, default=10)
    ap.add_argument("--zero-centered-norm", action="store_true")
    ap.add_argument("--qk-norm", action="store_true")
    ap.add_argument("--qk-norm-wd", action="store_true")
    ap.add_argument("--shared-kv-mqa", action="store_true")
    ap.add_argument("--kv-heads", type=int, default=1)
    ap.add_argument("--kv-rope-dim", type=int, default=32)
    ap.add_argument("--kv-nope-dim", type=int, default=96)
    ap.add_argument("--moe-experts", type=int, default=0)
    ap.add_argument("--moe-top-k", type=int, default=2)
    ap.add_argument("--moe-shared-experts", type=int, default=1)
    ap.add_argument("--moe-expert-hidden", type=int, default=384)
    ap.add_argument("--moe-router-mode", default="shared", choices=["shared", "per_pass"])
    ap.add_argument("--moe-bias-lr", type=float, default=1e-3)
    ap.add_argument("--moe-z-loss-weight", type=float, default=1e-4)
    ap.add_argument("--msa2-sparse", action="store_true")
    ap.add_argument("--msa2-block-len", type=int, default=16)
    ap.add_argument("--msa2-pool-factor", type=int, default=4)
    ap.add_argument("--msa2-idx-heads", type=int, default=4)
    ap.add_argument("--msa2-idx-dim", type=int, default=32)
    ap.add_argument("--msa2-local-blocks", type=int, default=2)
    ap.add_argument("--msa2-top-k-blocks", type=int, default=16)
    ap.add_argument("--msa2-lookahead", type=int, default=1)
    ap.add_argument("--msa2-idx-loss-weight", type=float, default=0.05)
    ap.add_argument("--random-passes", default="")
    ap.add_argument("--abl-bytes", type=int, default=65536)
    ap.add_argument("--middle-residual-off", action="store_true")
    ap.add_argument("--d-outer", type=int, default=0)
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
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--fineweb-bytes", type=int, default=11_500_000_000)
    ap.add_argument("--gutenberg-bytes", type=int, default=11_500_000_000)
    ap.add_argument("--synth-bytes", type=float, default=0)
    ap.add_argument("--code-bytes", type=float, default=0)
    ap.add_argument("--math-bytes", type=float, default=0)
    ap.add_argument("--code-path", default=str(ROOT / "data/processed/code.jsonl"))
    ap.add_argument("--math-path", default=str(ROOT / "data/processed/math.jsonl"))
    ap.add_argument("--epub-npy", default=None)
    ap.add_argument("--epub-eval-npy", default=None)
    ap.add_argument("--epub-frac", type=float, default=0.0)
    ap.add_argument("--source-weights", default="")
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--arch", choices=["small", "tiny"], default="small")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-small-corpus", action="store_true")
    return ap


def main():
    args = _build_parser().parse_args()
    if args.status is not None:
        raise SystemExit(print_run_status(args.status))
    _abl_batches = None
    _rand_passes = tuple(int(v) for v in args.random_passes.split(",")) if args.random_passes else None
    if _rand_passes:
        print(f"pass count drawn uniformly from {_rand_passes[0]}..{_rand_passes[1]} per micro-batch", flush=True)
    if args.synth_force_direct:
        import synth_tasks as _sm
        _sm.FORCE_DIRECT = True
    chunk_rate_stages = tuple(int(x) for x in str(args.chunk_rate_stages).split(",") if str(x).strip() != "")
    if args.smoke:
        args.arch, args.steps, args.batch_size, args.grad_accum, args.block_size = "tiny", args.steps or 20, 2, 1, 128
        args.eval_every, args.entity_every, args.ckpt_every, args.log_every, args.samples_every = 10, 10, 10, 2, 10
        args.fineweb_bytes, args.gutenberg_bytes, args.cache_dir, args.device, args.target_bytes = 20_000_000, 20_000_000, None, "cpu", 0
        args.mixer_kind, args.mixer_pattern, args.lr, args.recall_distances = "attn", "A", 2e-5, "20,40"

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
    print(f"v5-small | device={device} | bytes/step={bytes_per_step} | steps={steps:,} | data={steps*bytes_per_step/1e9:.2f} GB | target {args.target_bytes/1e9:.2f} GB", flush=True)

    source_weights = None
    if args.source_weights:
        source_weights = {}
        for item in [s.strip() for s in args.source_weights.split(",") if s.strip()]:
            if "=" not in item:
                sys.exit(f"invalid --source-weights entry {item!r}")
            k, v = item.split("=", 1)
            source_weights[k.strip()] = float(v.strip())
        if not source_weights:
            sys.exit("--source-weights parsed empty")

    want_epub = args.epub_frac > 0 or (source_weights is not None and source_weights.get("epub", 0.0) > 0.0)
    epub_bytes = Path(args.epub_npy).stat().st_size if (args.epub_npy and want_epub and Path(args.epub_npy).exists()) else 0
    if (args.fineweb_bytes + args.gutenberg_bytes + args.code_bytes + args.math_bytes + args.synth_bytes + epub_bytes) < 300_000_000 and not (args.allow_small_corpus or args.smoke):
        sys.exit("refusing <300 MB of corpus (AGENTS.md); pass --allow-small-corpus or --smoke")

    if args.prog_task:
        from synth_tasks import DEFAULT_MODULI, ProgSource
        corpus = ProgSource(form=args.prog_form, moduli=DEFAULT_MODULI, max_depth=args.prog_max_depth, seed=args.seed)
        corpus.eval_buf = None
    elif args.curriculum_stage >= 0:
        from synth_tasks import CurriculumSource, STAGES
        _st = STAGES[args.curriculum_stage]
        print(f"curriculum stage {_st.idx} {_st.name}: depths={_st.depths} form={_st.form} rehearsal={args.curriculum_rehearsal}", flush=True)
        corpus = CurriculumSource(args.curriculum_stage, rehearsal=args.curriculum_rehearsal, seed=args.seed)
        corpus.eval_buf = None
    else:
        corpus = MixedCorpus(
            str(ROOT / "data/processed/fineweb_edu.jsonl"), str(ROOT / "data/processed/gutenberg_norm.jsonl"),
            str(ROOT / "data/processed/splits/gutenberg_split.json"),
            fineweb_bytes=args.fineweb_bytes, gutenberg_bytes=args.gutenberg_bytes,
            code_path=args.code_path, math_path=args.math_path,
            code_bytes=int(args.code_bytes), math_bytes=int(args.math_bytes), synth_bytes=int(args.synth_bytes),
            epub_npy=args.epub_npy, epub_eval_npy=args.epub_eval_npy, epub_frac=args.epub_frac,
            source_weights=source_weights, cache_dir=args.cache_dir,
        )

    cfg = build_config(args)
    model = HNetV5ByteLM(cfg).to(device)
    rng, pass_rng = random.Random(args.seed), random.Random(args.seed + 100003)
    n_params = model.n_params()
    print(f"params={n_params/1e6:.1f}M | stage0 keep 1/{cfg.stage0_downsample_factor} stage1 keep 1/{cfg.stage1_downsample_factor} | R={cfg.inner_loops}", flush=True)

    groups = model.param_groups(args.lr, args.weight_decay)
    for g in groups:
        g["_mult"] = g["lr"] / args.lr
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=(device == "cuda"))

    start = 0
    if args.init_from and not args.resume:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        incompat = model.load_state_dict(ck["model"], strict=False)
        print(f"warm-started from {args.init_from}: missing={len(incompat.missing_keys)} unexpected={len(incompat.unexpected_keys)}", flush=True)
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        saved_mults = [g["_mult"] for g in opt.param_groups]
        try:
            opt.load_state_dict(ck["opt"])
            for g, mult in zip(opt.param_groups, saved_mults):
                g["_mult"] = mult
        except (KeyError, RuntimeError) as e:
            print(f"optimizer state not reusable ({type(e).__name__}); starting fresh", flush=True)
        start = int(ck["step"])
        if ck.get("rng") is not None:
            torch.set_rng_state(ck["rng"].cpu())
        if ck.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([t.cpu() for t in ck["cuda_rng"]])
        if ck.get("py_rng") is not None:
            random.setstate(ck["py_rng"])
        if ck.get("np_rng") is not None:
            np.random.set_state(ck["np_rng"])
        if ck.get("data_rng") is not None:
            rng.setstate(ck["data_rng"])
        if ck.get("pass_rng") is not None:
            pass_rng.setstate(ck["pass_rng"])
        print(f"resumed {args.resume} at step {start}", flush=True)

    train_model = model
    if args.compile and device == "cuda":
        model.prebuild_flex_masks(args.block_size)
        if args.compile_scope == "full":
            torch._dynamo.config.capture_scalar_outputs = not args.flex_kv_sharing
            if args.flex_kv_sharing:
                torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 16)
            train_model = torch.compile(model, mode=args.compile_mode, fullgraph=not args.flex_kv_sharing)
        else:
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            model.inner.compile(dynamic=True, mode=args.compile_mode)
        print(f"torch.compile enabled (scope={args.compile_scope}, mode={args.compile_mode})", flush=True)

    _group_lrs = [{"lr": g["lr"], "mult": g["_mult"], "wd": g["weight_decay"], "n_params": sum(p.numel() for p in g["params"])} for g in groups]
    (out / "config.json").write_text(json.dumps(
        {"args": vars(args), "model": asdict(cfg), "git_commit": git_commit(), "n_params": n_params, "param_group_lrs": _group_lrs}, indent=1
    ))
    log_f = open(out / "log.jsonl", "a" if args.resume else "w", encoding="utf-8")
    stop = {"flag": False}
    def _sig(*_):
        stop["flag"] = True
        print("\nSIGNAL: checkpoint at the end of this step", flush=True)
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    warmup, ratio_w, use_amp = int(steps * args.warmup_frac), cfg.ratio_loss_weight, (device == "cuda")
    use_incremental = (
        getattr(model, "supports_incremental", True) and cfg.n_stages == 2
        and not any([cfg.inner_write_norm, cfg.inner_proj, cfg.inner_input_mix, cfg.inner_input_each_pass,
                     cfg.inner_orthogonal_write, cfg.inner_act, cfg.inner_stop_scalar, cfg.inner_state_norm])
        and cfg.inner_pre_blocks == 0 and cfg.inner_post_blocks == 0
    )
    model.train()
    t0 = last = time.time()
    probe_prose = b" ".join(corpus.probe_docs)[:200_000]

    for step in range(start, steps):
        lr = args.lr * lr_at(step, steps, warmup, args.decay_frac)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("_mult", 1.0)
        if args.inner_stop_scalar and args.act_ramp_frac > 0:
            frac = min(1.0, step / max(int(steps * args.act_ramp_frac), 1))
            model.inner.act_min_now = int(round(cfg.inner_loops - (cfg.inner_loops - args.act_min_final) * frac))
        opt.zero_grad(set_to_none=True)
        acc = acc_aux = acc_gnorm = acc_anchor = acc_ponder = acc_conv = acc_recon = acc_lm = 0.0
        acc_src_fracs: dict[str, float] = {k: 0.0 for k in corpus.weights}
        keeps: list[list[float]] = [[], []]

        for _ in range(args.grad_accum):
            x, y = corpus.get_batch(args.batch_size, args.block_size, rng, device)
            _bf = getattr(corpus, "last_batch_fracs", None) or {}
            for _sk in corpus.weights:
                acc_src_fracs[_sk] = acc_src_fracs.get(_sk, 0.0) + float(_bf.get(_sk, 0.0)) / args.grad_accum
            if _rand_passes is not None:
                model.inner._passes_override = pass_rng.randint(*_rand_passes)
            with amp_ctx(device):
                if train_model is not model:
                    logits, loss, _rios = train_model(x, y, return_router_ios=True)
                    model.router_ios = _rios
                else:
                    logits, loss = model(x, y)
            model.inner._passes_override = None
            al, keepl, anchors = ratio_loss(model, cfg, ratio_w, args.chunk_rate_weight, chunk_rate_stages)
            total = loss + al
            for aux in (collect_moe_aux_loss(model), collect_msa2_aux_loss(model)):
                if aux is not None:
                    total = total + aux
            if args.inner_stop_correctness and getattr(model.inner, "last_incs", None):
                with torch.no_grad():
                    tgt = ((logits.argmax(-1) == y).float().mean(dim=1, keepdim=True) >= args.corr_tau).float().unsqueeze(-1)
                incs = model.inner.last_incs
                cl = sum(F.binary_cross_entropy(p.float().clamp(1e-6, 1 - 1e-6), tgt.expand_as(p)) for p in incs) / len(incs)
                acc_conv += float(cl) / args.grad_accum
                total = total + args.conv_weight * cl
            _conv = getattr(model.inner, "last_conv", None)
            if args.inner_stop_convergence and _conv is not None:
                lo, tg = _conv
                cl = sum(F.binary_cross_entropy(p.float().clamp(1e-6, 1 - 1e-6), t.float()) for p, t in zip(lo, tg)) / max(len(lo), 1)
                acc_conv += float(cl) / args.grad_accum
                total = total + args.conv_weight * cl
            if args.inner_act or args.inner_stop_scalar:
                ponder = model.inner.last_ponder
                price = (float(getattr(model.inner, "last_price", args.act_ponder_lambda)) if args.inner_act_cond
                         else (args.act_ponder_lambda * float(loss.detach()) / cfg.inner_loops if args.act_ponder_lambda > 0 else args.act_ponder_weight))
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

        acc_gnorm += float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        update_moe_biases(model)

        if step % args.log_every == 0:
            dt = max(time.time() - last, 1e-9)
            last = time.time()
            km = [float(np.mean(k)) if k else float("nan") for k in keeps]
            n1 = float(model.router_ios[-1][1].float().sum(1).mean())
            rec = {
                "step": step, "loss": acc, "bpb": acc / math.log(2), "lr": lr, "recon": acc_recon,
                "aux": acc_aux, "anchor": acc_anchor, "grad_norm": acc_gnorm / args.grad_accum,
                "keep0": round(km[0], 3), "keep1": round(km[1], 3), "inner_tokens": round(n1, 1),
                "act_passes": round(acc_ponder, 3) if (args.inner_act or args.inner_stop_scalar) else None,
                "bytes_per_s": round(bytes_per_step * args.log_every / dt),
                "mem_alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 1) if use_amp else 0.0,
                "mem_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if use_amp else 0.0,
                "host_ram_gib": round(_host_ram_used_gib(), 2),
            }
            if args.epub_frac > 0 or source_weights:
                for _sk, _fv in acc_src_fracs.items():
                    rec[f"{_sk}_frac"] = round(_fv, 4)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            mix_str = ("mix=" + "/".join(f"{k[:2]}:{acc_src_fracs.get(k, 0.0):.2f}" for k in corpus.weights) + " ") if source_weights else (f"epub={acc_src_fracs.get('epub', 0.0):.2f} " if args.epub_frac > 0 else "")
            print(f"step {step:7d}/{steps} loss={acc:.4f} bpb={acc/math.log(2):.4f} lr={lr:.2e} keep={km[0]:.2f}/{km[1]:.2f} n1={n1:.0f} "
                  + mix_str + (f"passes={acc_ponder:.2f} " if (args.inner_act or args.inner_stop_scalar) else "")
                  + f"recon={rec['recon']:.3f} {rec['bytes_per_s']/1e3:.1f} KB/s mem={rec['mem_alloc_gb']:.1f}G ram={rec['host_ram_gib']:.1f}G", flush=True)

        if (step + 1) % args.eval_every == 0 or stop["flag"]:
            model.eval()
            rec: dict = {"step": step}
            with amp_ctx(device):
                for src in [s for s, q in [("fineweb", args.fineweb_bytes), ("gutenberg", args.gutenberg_bytes)] if q > 0] + [s for s in ("code", "math", "synth", "epub") if s in corpus.eval_bufs and len(corpus.eval_bufs[s]) > args.block_size + 1]:
                    v = eval_bpb(model, corpus, src, device, args.eval_batches, args.batch_size, args.block_size)
                    rec[f"heldout_{src}"] = v
                    rec[f"heldout_{src}_bpb"] = v / math.log(2)
                model.eval()
                rec["loop"] = model.loop_instrument()
                xb, _ = corpus.get_batch(2, args.block_size, random.Random(step + 7), device)
                if _abl_batches is None:
                    _abl_batches = build_abl_buffer(corpus, args.abl_bytes, args.block_size, device)
                rec["scale"], rec["rep"] = model.scale_trace(xb), model.representation_stats(xb)
                rec["inner_ablation_bpb_delta"] = abl_on_buffer(model, _abl_batches, inner_ablation_delta)
                rec["inner_ablation_delta_nats"] = rec["inner_ablation_bpb_delta"]
                rec["inner_compute_delta"] = abl_on_buffer(model, _abl_batches, inner_compute_delta)
                rec["inner_gate_zero_delta"] = abl_on_buffer(model, _abl_batches, inner_gate_zero_delta)
                if model.last_next is not None:
                    rec["next_chunk_nats"], model.last_next = float(model.last_next), None
                rec["inner_pass_curve"] = inner_pass_curve(model, _abl_batches)
                if args.inner_act or args.inner_stop_scalar:
                    with torch.no_grad():
                        model(xb)
                    rec["act"] = dict(model.inner.last_act)
                gi, go, gshare = inner_grad_share(model, xb)
                rec["inner_grad_share_pct"], rec["inner_grad_norm"], rec["stage0_grad_norm"] = gshare, gi, go
                rec["recall"] = recall_probe(model, probe_prose, device, distances=tuple(int(d) for d in args.recall_distances.split(",")))
                if args.entity_every > 0 and (step + 1) % args.entity_every == 0:
                    rec["entity"] = name_split(model, corpus.probe_docs, device)
            samples = None
            if args.samples_every and ((step + 1) % args.samples_every == 0 or (step + 1) == steps):
                model.eval()
                samples = [
                    {"prompt": pr.decode("utf-8", "replace"),
                     "text": (generate_bytes(model, pr, 120, temperature=0.8, top_k=0, seed=i) if use_incremental
                              else sample_full_forward(model, pr, 120, temperature=0.8, top_p=0.92, seed=i, device=device)).decode("utf-8", "replace")}
                    for i, pr in enumerate([p.encode() for p in args.sample_prompts.split("|")])
                ]
                rec["samples"] = samples
            rp = rec["rep"]
            prose = "".join(f" {k}={rec[k]:.4f}" for k in ("heldout_fineweb_bpb", "heldout_gutenberg_bpb", "heldout_code_bpb", "heldout_math_bpb", "heldout_synth_bpb", "heldout_epub_bpb") if k in rec)
            print(f"  EVAL step {step} bpb{prose} gates={rec['loop']['gate_means']} recall500={rec['recall'].get('500', {}).get('margin', float('nan')):.3f} "
                  f"| s1cos={rp['stage1_cos_mean']:.3f} p1std={rp['p1_std']:.3f} abl={rec['inner_ablation_bpb_delta']:+.4f} "
                  f"loop={rec['inner_gate_zero_delta']:+.4f} gshare={gshare:.3f}%", flush=True)
            alarms = []
            if rp["p1_std"] < 0.05:
                alarms.append(f"stage-1 router p is flat (std {rp['p1_std']:.4f} < 0.05)")
            if rp["p1_frac_thr"] > 0.5:
                alarms.append(f"stage-1 router p has {rp['p1_frac_thr']:.0%} near cut")
            if rp["stage0_cos_mean"] > 0.9:
                alarms.append(f"stage-0 collapsed (cos {rp['stage0_cos_mean']:.3f})")
            if rp["stage1_cos_mean"] > 0.9:
                alarms.append(f"stage-1 collapsed (cos {rp['stage1_cos_mean']:.3f})")
            if rec["inner_ablation_bpb_delta"] > -0.002:
                alarms.append(f"inner ablation flat ({rec['inner_ablation_bpb_delta']:+.4f})")
            if rec["inner_compute_delta"] > -0.002:
                alarms.append(f"inner compute passthrough ({rec['inner_compute_delta']:+.4f})")
            for a in alarms:
                print(f"  !! ALARM step {step}: {a}", flush=True)
            rec["alarms"] = alarms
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
