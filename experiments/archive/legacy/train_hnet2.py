"""Train the 2-stage H-Net with a looped innermost main network.

    uv run python experiments/train/train_hnet2.py --out runs/hnet2

Differences from train_hnet.py (1-stage), and why:
  - two routers, each with its own load-balancing + rate losses, summed. Both levels must
    hit their own compression target; letting one drift would make the "hierarchy" a
    two-level model with one effective level.
  - SIGINT-safe: writes a checkpoint before exiting. The last 1-stage run was killed by a
    Ctrl-C mid-step and lost 1000 steps of weights because this handler was missing.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from data import ByteCorpus, bpb, get_batch, iter_sequential  # noqa: E402
from hnet import chunk_rate_loss, load_balancing_loss  # noqa: E402
from hnet2 import HNet2ByteLM, HNet2Config  # noqa: E402
from train import TrainConfig, lr_at  # noqa: E402
import consolidation as C  # noqa: E402


def build(args) -> HNet2ByteLM:
    cfg = HNet2Config(
        d_outer=args.d_outer, d_middle=args.d_middle, d_inner=args.d_inner,
        outer_layers=args.outer_layers, middle_layers=args.middle_layers,
        inner_layers=args.inner_layers, decoder_layers=args.decoder_layers,
        inner_loops=args.inner_loops, window=args.window, block_size=args.block_size,
        downsample_factor=args.downsample_factor,
        aux_loss_weight=args.aux_weight, rate_loss_weight=args.rate_weight,
        lr_multipliers=tuple(float(x) for x in args.lr_mults.split(",")),
    )
    return HNet2ByteLM(cfg)


def aux_loss(model, cfg, weights):
    """Sum of load-balancing + rate losses over every router level."""
    aux_w, rate_w = weights
    total = 0.0
    keep = []
    for p, b in model.router_ios:
        total = total + aux_w * load_balancing_loss(p, b, cfg.downsample_factor)
        total = total + rate_w * chunk_rate_loss(b.float().mean(), 1.0 / cfg.downsample_factor)
        keep.append(float(b.float().mean()))
    return total, keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/hnet2")
    ap.add_argument("--corpus", default="data/processed/gutenberg_norm.jsonl")
    ap.add_argument("--split", default="data/processed/splits/gutenberg_split.json")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--decay-frac", type=float, default=0.20)
    ap.add_argument("--d-outer", type=int, default=256)
    ap.add_argument("--d-middle", type=int, default=384)
    ap.add_argument("--d-inner", type=int, default=768)
    ap.add_argument("--outer-layers", type=int, default=4)
    ap.add_argument("--middle-layers", type=int, default=5)
    ap.add_argument("--inner-layers", type=int, default=8)
    ap.add_argument("--decoder-layers", type=int, default=4)
    ap.add_argument("--inner-loops", type=int, default=2)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--downsample-factor", type=float, default=4.57)
    ap.add_argument("--aux-weight", type=float, default=0.02)
    ap.add_argument("--rate-weight", type=float, default=1.0)
    ap.add_argument("--max-corpus-bytes", type=int, default=3_000_000_000)
    ap.add_argument("--allow-small-corpus", action="store_true",
                    help="escape hatch for unit tests only; results are not evidence")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--lr-mults", default="3.0,1.7,0.9",
                    help="per-stage LR multipliers, outer first (reference example)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed)

    # Router chunk rate is a batch statistic. Below this the corpus composition dominates
    # and results are meaningless - that mistake produced two false diagnoses already
    # (see AGENTS.md "Smoke tests"). Refuse rather than warn.
    MIN_CORPUS_BYTES = 300_000_000
    if args.max_corpus_bytes < MIN_CORPUS_BYTES and not args.allow_small_corpus:
        sys.exit(
            f"refusing to run with --max-corpus-bytes {args.max_corpus_bytes:,}: "
            f"minimum is {MIN_CORPUS_BYTES:,} (300 MB).\n"
            "Chunk-rate statistics measured on a small corpus are not evidence - see "
            "AGENTS.md. Shorten the run with --steps instead.\n"
            "For a plumbing-only check pass --allow-small-corpus and do not use the result."
        )
    corpus = ByteCorpus(args.corpus, split_path=args.split, max_bytes=args.max_corpus_bytes)
    model = build(args).to(device)
    cfg = model.cfg
    raw = lambda m: m._orig_mod if hasattr(m, "_orig_mod") else m  # noqa: E731

    n_params = model.n_params()
    bytes_per_step = args.batch_size * args.grad_accum * args.block_size
    print(f"device={device} params={n_params/1e6:.1f}M steps={args.steps} "
          f"bytes/step={bytes_per_step} total={bytes_per_step*args.steps/1e9:.2f}GB "
          f"depth={cfg.outer_layers}+{cfg.middle_layers}+{cfg.inner_layers*cfg.inner_loops}"
          f"+{cfg.decoder_layers*2}", flush=True)

    if args.compile:
        model = torch.compile(model)

    # per-stage LR: the groups carry their own lr, scaled by the compounded multiplier.
    # lr_at() below only sets the base rate, so apply the multiplier again each step.
    groups = raw(model).param_groups(args.lr, 0.1)
    # stash each group's multiplier so the WSD schedule can rescale the base LR without
    # losing the per-stage ratios
    for g in groups:
        g["_mult"] = g["lr"] / args.lr
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    tcfg = TrainConfig(
        lr=args.lr,
        warmup_steps=max(10, int(args.steps * args.warmup_frac)),
        stable_steps=int(args.steps * (1 - args.warmup_frac - args.decay_frac)),
        decay_steps=int(args.steps * args.decay_frac),
    )

    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        sd = {k.replace("_orig_mod.", "", 1): v for k, v in ck["model"].items()}
        raw(model).load_state_dict(sd)
        opt.load_state_dict(ck["opt"])
        start = ck["step"] + 1
        print(f"resumed from {args.resume} at step {start}", flush=True)

    (out / "config.json").write_text(json.dumps({"args": vars(args), "model": asdict(cfg)}, indent=1))
    log_f = open(out / "log.jsonl", "a", encoding="utf-8")

    # ---- SIGINT: checkpoint then exit, never lose the run (the 1-stage lesson) ----
    stop = {"flag": False}
    def _sig(*_):
        stop["flag"] = True
        print("\nSIGINT: will checkpoint at the end of this step", flush=True)
    signal.signal(signal.SIGINT, _sig)

    rng = random.Random(args.seed)
    use_amp = device == "cuda"
    weights = (args.aux_weight, args.rate_weight)
    t0 = last = time.time()
    model.train()

    for step in range(start, args.steps):
        lr = lr_at(step, tcfg)
        for g in opt.param_groups:
            # keep each group's stage multiplier when overriding the schedule value
            g["lr"] = lr * g.get("_mult", 1.0)

        opt.zero_grad(set_to_none=True)
        acc = 0.0
        keeps = []
        for _ in range(args.grad_accum):
            x, y = get_batch(corpus.buf, args.batch_size, args.block_size, rng, device)
            with torch.autocast("cuda" if use_amp else "cpu",
                                dtype=torch.bfloat16 if use_amp else torch.float32,
                                enabled=use_amp):
                logits, loss = model(x, y)
            al, keep = aux_loss(raw(model), cfg, weights)
            total = loss + al
            (total / args.grad_accum).backward()
            acc += loss.item() / args.grad_accum
            keeps.append(keep)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.log_every == 0:
            now = time.time(); dt = max(now - last, 1e-9); last = now
            km = np.mean(np.array(keeps), axis=0).tolist()
            rec = {"step": step, "loss": acc, "bpb": bpb(acc), "lr": lr,
                   "keep0": round(km[0], 3), "keep1": round(km[1], 3),
                   "bytes_per_s": round(bytes_per_step * args.log_every / dt)}
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            print(f"step {step:5d}/{args.steps} loss={acc:.4f} bpb={bpb(acc):.4f} "
                  f"keep={rec['keep0']:.2f}/{rec['keep1']:.2f} "
                  f"{rec['bytes_per_s']/1e3:.1f} KB/s", flush=True)

        if (step + 1) % args.eval_every == 0 or stop["flag"]:
            ev = {}
            if corpus.eval_buf is not None:
                model.eval(); tot = n = 0
                with torch.no_grad():
                    for i, (ex, ey) in enumerate(iter_sequential(
                            corpus.eval_buf, args.batch_size, args.block_size, device)):
                        _, el = model(ex, ey)
                        tot += el.item() * ey.numel(); n += ey.numel()
                        if i + 1 >= args.eval_batches:
                            break
                model.train()
                ev = {"heldout_loss": tot / n, "heldout_bpb": bpb(tot / n)}
            rec = {"step": step, **ev,
                   # summarise the gates: mean per loop, not the full [loops, d] tensor
                   "gates": [round(float(v), 6) for v in
                             raw(model).inner_gate.detach().float().mean(dim=-1).cpu().tolist()]}
            # residual-stream scale at each stage boundary (findings.md §9)
            if ex is not None:
                rec["scale"] = {k: round(v, 4) for k, v in raw(model).scale_trace(ex[:1]).items()}
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            ho = f"heldout_bpb={ev['heldout_bpb']:.4f}" if ev else "heldout=NONE"
            sc = rec.get("scale", {})
            print(f"  EVAL step {step} {ho} gates={rec['gates']} "
                  f"scale[s0={sc.get('s0_enc')} inner_in={sc.get('inner_in')} "
                  f"inner_out={sc.get('inner_out')}]", flush=True)

        if (step + 1) % args.ckpt_every == 0 or stop["flag"] or step == args.steps - 1:
            ck = out / f"ckpt_{step+1:07d}.pt"
            torch.save({"model": raw(model).state_dict(), "opt": opt.state_dict(),
                        "step": step, "hcfg": asdict(cfg), "arch": "hnet2"}, ck)
            print(f"  saved {ck}", flush=True)
            if stop["flag"]:
                break

    log_f.close()
    print(f"done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()