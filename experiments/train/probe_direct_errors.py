#!/usr/bin/env python3
"""Why does one-pass composition fail? Classify the errors instead of just counting them.

Depth-1 is the baseline: one rule application. If a byte model cannot learn x*2+1 in one
pass, the problem is reading the seed and rule out of the prompt, not composing depth.

A bare accuracy number cannot tell those apart. So every wrong direct answer is classified:

    right            exact match
    seed             echoed the seed (read the prompt, applied nothing)
    one_step         applied the rule once regardless of n  (reads, miscounts)
    off_by_one       applied it n-1 or n+1 times                 (reads, miscounts)
    near_miss        within +/-9 of the right answer             (arithmetic slips)
    other            none of the above                           (not reading, or lost)

Usage:
    .venv/bin/python experiments/train/probe_direct_errors.py runs/v6-scalar-stop/direct/ckpt_0002400.pt
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from probe_cot_pair import MOD, RULES, build_cfg, generate, truth  # noqa: E402
from hnet_v5 import HNetV5ByteLM  # noqa: E402


def classify(got: int, seed: int, rule: str, k: int) -> str:
    f = RULES[rule]
    if got == truth(rule, seed, k):
        return "right"
    if got == seed:
        return "seed"
    if got == f(seed):
        return "one_step"
    if k >= 2 and got == truth(rule, seed, k - 1):
        return "off_by_one"
    if k <= 11 and got == truth(rule, seed, k + 1):
        return "off_by_one"
    if abs(got - truth(rule, seed, k)) <= 9:
        return "near_miss"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--depths", default="1,2,3,4")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    print(f"checkpoint {args.ckpt} step {ck.get('step')}  n={args.n} per depth\n")

    cats = ["right", "seed", "one_step", "off_by_one", "near_miss", "other"]
    print(f"{'depth':>5} " + " ".join(f"{c:>9}" for c in cats) + "   reads?")
    for k in [int(x) for x in args.depths.split(",")]:
        rng = random.Random(args.seed + k)
        c = Counter()
        for _ in range(args.n):
            rule = rng.choice(list(RULES))
            seed = rng.randrange(MOD)
            pre = f"series {rule} seed {seed:03d} n {k:02d} ⇛ "
            import re
            txt = generate(model, pre.encode(), 8, dev)
            m = re.search(r"\d{1,4}", txt)
            c[classify(int(m.group()), seed, rule, k) if m else "other"] += 1
        reads = c["one_step"] + c["off_by_one"] + c["near_miss"] + c["right"]
        print(f"{k:>5} " + " ".join(f"{c[x]:>9}" for x in cats) + f"   {100*reads/args.n:4.0f}%")
    print("\n'reads?' = fraction of answers that show the prompt was understood at all")
    print("(right + one_step + off_by_one + near_miss). 'seed' and 'other' do not count.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())