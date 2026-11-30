#!/usr/bin/env python3
"""Does the loop's value grow with context length?

The hypothesis from the decay in docs/v5-train-plan.md 1ah: a loop that mixes across
chunks earns its keep only when the local path cannot supply the context. At 4 KB the
inner sequence is 112 tokens and the outer stage's window-256 attention already covers the
whole sequence at byte resolution, so locality is oversupplied. If that is why the loop's
ablation value decays, then `loop` should rise with sequence length.

This measures the clean gate-zero ablation at several sequence lengths on one checkpoint.
The model is trained at one length; lengths below it are in-distribution, lengths above it
are extrapolation and the numbers there should be read as a trend, not a measurement of the
trained model.

Usage:
    uv run python experiments/train/probe_loop_vs_context.py runs/v5-long-orth/ckpt_0005000.pt
    ... --lengths 1024,2048,4096,8192 --docs 4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))

from hnet_v5 import HNetV5ByteLM, HNetV5Config  # noqa: E402


def build_cfg(ck) -> HNetV5Config:
    cfg = HNetV5Config()
    for k, v in ck["hcfg"].items():
        if hasattr(cfg, k):
            if isinstance(getattr(cfg, k), tuple) and isinstance(v, list):
                v = tuple(v)
            setattr(cfg, k, v)
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--lengths", default="1024,2048,4096,8192")
    ap.add_argument("--docs", type=int, default=4, help="documents per length")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = args.device if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    inner = model.stage0.child.child

    ev = np.load(Path(args.cache_dir) / "fineweb_13750mb.eval.npy", mmap_mode="r")
    rng = np.random.default_rng(17)
    lengths = [int(x) for x in args.lengths.split(",")]

    def loss(x) -> float:
        with torch.no_grad():
            lg, _ = model(x)
        return float(F.cross_entropy(lg[:, :-1].reshape(-1, 256).float(),
                                     x[:, 1:].reshape(-1)))

    def keep1(x) -> float:
        with torch.no_grad():
            model(x)
        p, b = model.stage0.child._last_ios
        return float(b.float().mean())

    print(f"checkpoint {args.ckpt} step {ck.get('step')}")
    print(f"{'length':>7} {'bpb':>8} {'loop d':>9} {'keep1':>7} {'inner tokens':>13}")
    for L in lengths:
        if L + 1 >= len(ev):
            continue
        starts = [int(rng.integers(0, len(ev) - L - 2)) for _ in range(args.docs)]
        xs = [np.asarray(ev[s:s + L + 1], dtype=np.int64) for s in starts]
        # one batch at a time so memory scales with the largest length only
        per_doc = []
        for i in range(0, args.docs, args.batch):
            chunk = np.stack(xs[i:i + args.batch])
            x = torch.from_numpy(chunk).to(dev)
            full = loss(x)
            saved = inner.gate.detach().clone()
            with torch.no_grad():
                inner.gate.zero_()
            ablated = loss(x)
            with torch.no_grad():
                inner.gate.copy_(saved)
            k1 = keep1(x)
            n1 = float(model.stage0.child._last_ios[1].sum(1).float().mean())
            per_doc.append((full, full - ablated, k1, n1))
        full = np.mean([p[0] for p in per_doc])
        delta = np.mean([p[1] for p in per_doc])
        k1 = np.mean([p[2] for p in per_doc])
        n1 = np.mean([p[3] for p in per_doc])
        print(f"{L:>7} {full:8.4f} {delta:+9.4f} {k1:7.3f} {n1:13.0f}")
    print()
    print("loop d: loss with the per-pass gates zeroed minus the loss as trained.")
    print("        negative = the loop helps. Read the trend, not the 8 KB row:")
    print("        the model was trained at one length and longer is extrapolation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())