#!/usr/bin/env python3
"""Does the price actually work as an inference-time budget dial?

The objection this answers: if the loop's stopping rule is tied to the training loss term, how
is it adaptive at deployment, where no loss exists?

Two things are separate. The *price* (act_ponder_lambda / act_price_*) only shapes training:
it is what teaches the halting head when stopping is worth it. At inference there is no loss
and no price term - the head is frozen and emits halting probabilities from the hidden state.
That gives per-position adaptivity for free, but on its own it gives only ONE policy: the one
calibrated to whatever price the model trained under. No dial.

--inner-act-cond fixes that by making the price an *input* to the halting head, sampled from
[act_price_min, act_price_max] during training. The head then learns a family of policies,
one per price, and at inference you set the price to choose how much compute to spend.

This probe is the test. It holds the weights fixed, sweeps the price at inference, and reports
the mean and spread of passes used. A working dial shows the pass count falling monotonically
as the price rises. A broken one shows a flat line - and then the conditioning is decorative.

Usage:
    uv run python experiments/train/probe_act_budget.py runs/v5-act/cond/ckpt_0001200.pt
    ... --prices 0.001,0.005,0.02,0.1,0.5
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
    ap.add_argument("--prices", default="0.0005,0.001,0.002,0.005,0.01,0.02,0.05,0.2")
    ap.add_argument("--batches", type=int, default=6)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--block", type=int, default=4096)
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    inner = model.stage0.child.child
    if not getattr(inner, "act", False):
        print("this checkpoint has no adaptive computation time")
        return 1
    if not getattr(inner, "act_cond", False):
        print("warning: the head is NOT price-conditioned, so the price cannot act as a dial")

    # held-out synthetic maths
    sys.path.insert(0, str(ROOT / "experiments/train"))
    from synth_math import SynthMathSource
    src = SynthMathSource(seed=0, eval_bytes=4_000_000)
    buf = np.asarray(src.eval_buf[: args.batches * args.batch * args.block], dtype=np.int64)
    xs = [torch.from_numpy(buf[i * args.block:(i + 1) * args.block]).unsqueeze(0).to(dev)
          for i in range(args.batches * args.batch)]

    print(f"checkpoint {args.ckpt} step {ck.get('step')}")
    print(f"{'price':>8} {'mean':>6} {'std':>6} {'p10':>6} {'p90':>6} {'at_min':>7} {'loss':>8}")
    for price in [float(p) for p in args.prices.split(",")]:
        inner.act_price_override = price
        means, stds, p10s, p90s, atmin = [], [], [], [], []
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for x in xs:
                logits, _ = model(x)
                tot += float(F.cross_entropy(logits[:, :-1].reshape(-1, 256).float(),
                                             x[:, 1:].reshape(-1), reduction="sum"))
                cnt += x[:, 1:].numel()
                a = inner.last_act
                means.append(a["mean"]); stds.append(a["std"])
                p10s.append(a["p10"]); p90s.append(a["p90"]); atmin.append(a["frac_at_min"])
        print(f"{price:>8.4f} {np.mean(means):>6.2f} {np.mean(stds):>6.2f} "
              f"{np.mean(p10s):>6.2f} {np.mean(p90s):>6.2f} {np.mean(atmin)*100:>6.1f}% "
              f"{tot/cnt:>8.4f}")
    print()
    print("Monotone fall in mean passes as the price rises = the price is a working dial.")
    print("A flat column = the conditioning is decorative and the head ignores its input.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())