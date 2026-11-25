"""Training loop for the looped byte-level LM.

Metric discipline (AGENTS.md, base-model.md): the number to report is **bpb**, never raw
loss. At byte level this is a clean conversion - one position is one byte, so
bpb = nats/byte / ln2. Comparing across configs by loss is meaningless once sequence
lengths or vocabularies differ; bpb is not.

Schedule is WSD (warmup-stable-decay), from base-model.md. WSD is used rather than cosine
because the decay tail can be entered at any point, which is what makes the anneal stage
(gutenberg -> dialogue -> novels) cheap: train stable, then decay into each stage rather
than restarting a cosine each time.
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
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from data import ByteCorpus, bpb, get_batch, iter_sequential  # noqa: E402
from model import LoopedByteLM, ModelConfig  # noqa: E402


@dataclass
class TrainConfig:
    # data
    corpus: str = "data/processed/gutenberg_norm.jsonl"
    split: str = "data/processed/splits/gutenberg_split.json"
    max_corpus_bytes: int = 3_000_000_000

    # optimisation
    batch_size: int = 8
    grad_accum: int = 4
    lr: float = 1e-3
    min_lr_frac: float = 0.05
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # schedule (in steps)
    warmup_steps: int = 200
    stable_steps: int = 6000
    decay_steps: int = 1500

    # bookkeeping
    eval_every: int = 250
    eval_batches: int = 20
    log_every: int = 10
    ckpt_every: int = 500
    out_dir: str = "runs/base1"
    seed: int = 1337
    compile: bool = True
    dtype: str = "bfloat16"

    @property
    def total_steps(self) -> int:
        return self.warmup_steps + self.stable_steps + self.decay_steps



def lr_at(step: int, cfg: TrainConfig) -> float:
    """WSD: linear warmup, flat stable, then cosine-ish decay to min_lr_frac."""
    w, s, d = cfg.warmup_steps, cfg.stable_steps, cfg.decay_steps
    if step < w:
        return cfg.lr * (step + 1) / max(w, 1)
    if step < w + s:
        return cfg.lr
    t = (step - w - s) / max(d, 1)
    t = min(t, 1.0)
    # cosine from 1 -> min_lr_frac
    cos = 0.5 * (1 + math.cos(math.pi * t))
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * cos)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    print("WARNING: no CUDA device; running on CPU (this will be very slow)", flush=True)
    return "cpu"


@torch.no_grad()
def evaluate(model, buf, cfg: TrainConfig, device: str, block_size: int, label: str = "val") -> dict:
    """Evaluate on a buffer. Pass the HELDOUT buffer for generalisation.

    Measuring this on the train buffer reports train-fit, which is not the number the
    holdout exists to produce.
    """
    model.eval()
    arr = np.frombuffer(buf, dtype=np.uint8) if not isinstance(buf, np.ndarray) else buf
    total_nats, total_bytes = 0.0, 0
    seen = 0
    for x, y in iter_sequential(arr, cfg.batch_size, block_size, device):
        _, loss = model(x, y)
        n = y.numel()
        total_nats += loss.item() * n
        total_bytes += n
        seen += 1
        if seen >= cfg.eval_batches:
            break
    model.train()
    mean_nats = total_nats / max(total_bytes, 1)
    return {f"{label}_loss": mean_nats, f"{label}_bpb": bpb(mean_nats),
            f"{label}_bytes": total_bytes}


@torch.no_grad()
def eval_both(model, corpus, cfg: TrainConfig, device: str, block_size: int) -> dict:
    """Heldout is the headline number; train-bpb is reported alongside it because the
    GAP between them is the overfitting signal (data-collection.md §3)."""
    out = {}
    if corpus.eval_buf is not None:
        out.update(evaluate(model, corpus.eval_buf, cfg, device, block_size, label="heldout"))
    out.update(evaluate(model, corpus.buf, cfg, device, block_size, label="train"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny run to prove the plumbing")
    ap.add_argument("--steps", type=int, default=0, help="override total steps")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-corpus-bytes", type=int, default=None)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--n-blocks", type=int, default=8)
    ap.add_argument("--n-loops", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--resume", default=None, help="checkpoint path to resume from")
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--stable-steps", type=int, default=None)
    ap.add_argument("--decay-steps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--eval-batches", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--ckpt-every", type=int, default=None)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    tcfg = TrainConfig()
    if args.corpus:
        tcfg.corpus = args.corpus
    if args.split:
        tcfg.split = args.split
    if args.out:
        tcfg.out_dir = args.out
    if args.max_corpus_bytes:
        tcfg.max_corpus_bytes = args.max_corpus_bytes
    if args.batch_size:
        tcfg.batch_size = args.batch_size
    if args.grad_accum:
        tcfg.grad_accum = args.grad_accum
    if args.lr:
        tcfg.lr = args.lr
    if args.no_compile:
        tcfg.compile = False
    for name in ("warmup_steps", "stable_steps", "decay_steps", "eval_every",
                 "eval_batches", "log_every", "ckpt_every"):
        v = getattr(args, name)
        if v is not None:
            setattr(tcfg, name, v)

    if args.smoke:
        tcfg.corpus = tcfg.corpus
        tcfg.max_corpus_bytes = min(tcfg.max_corpus_bytes, 40_000_000)
        tcfg.batch_size = 2
        tcfg.grad_accum = 1
        tcfg.eval_every = 10
        tcfg.eval_batches = 3
        tcfg.log_every = 1
        tcfg.ckpt_every = 999999
        tcfg.warmup_steps = 5
        tcfg.stable_steps = 25
        tcfg.decay_steps = 10
        tcfg.out_dir = args.out or "runs/smoke"
        args.d_model, args.n_blocks, args.n_loops, args.n_heads = 128, 2, 2, 4

    # Same rule as train_hnet2.py: a router's chunk rate is a batch statistic, and on a
    # tiny corpus it measures corpus composition rather than model behaviour. Refuse
    # rather than warn - see AGENTS.md, "Smoke tests: never use a tiny corpus".
    if not args.smoke and tcfg.max_corpus_bytes < 300_000_000:
        sys.exit(
            f"refusing to run with --max-corpus-bytes {tcfg.max_corpus_bytes:,}: "
            f"minimum is 300,000,000 (300 MB).\n"
            "Shorten the run with fewer steps, not with less data."
        )

    mcfg = ModelConfig(
        d_model=args.d_model,
        n_blocks=args.n_blocks,
        n_loops=args.n_loops,
        n_heads=args.n_heads,
        block_size=args.block_size,
    )

    torch.manual_seed(tcfg.seed)
    random.seed(tcfg.seed)
    device = get_device()
    out = Path(tcfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"device={device} corpus={tcfg.corpus} out={out}", flush=True)
    corpus = ByteCorpus(
        tcfg.corpus,
        split_path=tcfg.split,
        max_bytes=tcfg.max_corpus_bytes,
    )
    buf = corpus.buf

    model = LoopedByteLM(mcfg).to(device)
    n_params = model.n_params()
    tok_per_step = tcfg.batch_size * tcfg.grad_accum * mcfg.block_size
    print(
        f"params={n_params/1e6:.1f}M depth={mcfg.n_blocks*mcfg.n_loops} "
        f"block={mcfg.block_size} tokens/step={tok_per_step} "
        f"total_steps={tcfg.total_steps} bytes_seen={tok_per_step*tcfg.total_steps/1e9:.2f}GB",
        flush=True,
    )

    # bf16 master weights are NOT used: params stay fp32 for the optimiser, autocast
    # handles the compute. This matters on unified memory - see findings.md.
    model = model.to(torch.float32)

    # torch.compile is a measured 1.6x on this box for this architecture
    # (606 -> 381 ms/step at d_model=1024, depth 24). Eager training of many small
    # matmuls reaches ~7.6 TFLOP/s while the GPU sustains ~96 TFLOP/s on a large matmul:
    # the gap is per-op dispatch overhead, not arithmetic, so fusing it is the win.
    if tcfg.compile:
        print("compiling model (first step will be slow)...", flush=True)
        model = torch.compile(model)
    opt = torch.optim.AdamW(
        model.parameters(), lr=tcfg.lr, betas=(tcfg.beta1, tcfg.beta2),
        weight_decay=tcfg.weight_decay,
    )

    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        sd = ck["model"]
        # checkpoints saved from a torch.compile-wrapped module carry an `_orig_mod.`
        # prefix; strip it so compiled and uncompiled runs are interchangeable.
        sd = {k.replace("_orig_mod.", "", 1) if k.startswith("_orig_mod.") else k: v for k, v in sd.items()}
        model.load_state_dict(sd)
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"] + 1
        print(f"resumed from {args.resume} at step {start_step}", flush=True)

    rng = random.Random(tcfg.seed)
    use_amp = device == "cuda"
    scaler_dtype = torch.bfloat16 if use_amp else torch.float32

    stop = {"flag": False}
    def _sig(*_):
        stop["flag"] = True
        print("\nSIGINT: finishing step then checkpointing...", flush=True)
    signal.signal(signal.SIGINT, _sig)

    log_path = out / "log.jsonl"
    log_f = open(log_path, "a", encoding="utf-8")
    (out / "config.json").write_text(json.dumps({"train": asdict(tcfg), "model": asdict(mcfg)}, indent=1))

    t0 = time.time()
    last_t = t0
    model.train()
    for step in range(start_step, tcfg.total_steps):
        lr = lr_at(step, tcfg)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(tcfg.grad_accum):
            x, y = get_batch(buf, tcfg.batch_size, mcfg.block_size, rng, device)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=scaler_dtype, enabled=use_amp):
                _, loss = model(x, y)
            (loss / tcfg.grad_accum).backward()
            accum_loss += loss.item() / tcfg.grad_accum

        if tcfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        opt.step()

        if step % tcfg.log_every == 0:
            now = time.time()
            # instantaneous rate over this log interval, not cumulative: cumulative
            # rounds to 0.0MB/s over short runs and hides the actual speed
            step_dt = max(now - last_t, 1e-9)
            last_t = now
            bytes_per_s = tok_per_step * tcfg.log_every / step_dt
            rec = {
                "step": step, "loss": accum_loss, "bpb": bpb(accum_loss), "lr": lr,
                "bytes_seen": tok_per_step * (step + 1),
                "bytes_per_s": round(bytes_per_s),
                "sec": round(now - t0, 1),
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(
                f"step {step:6d}/{tcfg.total_steps} loss={accum_loss:.4f} bpb={bpb(accum_loss):.4f} "
                f"lr={lr:.2e} {bytes_per_s/1e3:.1f} KB/s",
                flush=True,
            )

        if (step + 1) % tcfg.eval_every == 0 or stop["flag"]:
            ev = eval_both(model, corpus, tcfg, device, mcfg.block_size)
            rec = {"step": step, **ev, "gates": (model._orig_mod if hasattr(model, "_orig_mod") else model).gate.detach().float().cpu().tolist()}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            ho = f"heldout_bpb={ev['heldout_bpb']:.4f}" if "heldout_bpb" in ev else "heldout=NONE"
            gap = (f" gap={ev['heldout_bpb'] - ev['train_bpb']:+.4f}"
                   if "heldout_bpb" in ev else "")
            print(f"  EVAL step {step} {ho} train_bpb={ev['train_bpb']:.4f}{gap} "
                  f"gates={[round(g,3) for g in rec['gates']]}", flush=True)

        if (step + 1) % tcfg.ckpt_every == 0 or stop["flag"] or step == tcfg.total_steps - 1:
            ckpt = out / f"ckpt_{step+1:07d}.pt"
            raw = model._orig_mod if hasattr(model, "_orig_mod") else model
            torch.save({"model": raw.state_dict(), "opt": opt.state_dict(),
                        "step": step, "tcfg": asdict(tcfg), "mcfg": asdict(mcfg)}, ckpt)
            print(f"  saved {ckpt}", flush=True)
            if stop["flag"]:
                break

    log_f.close()
    print(f"done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()