#!/usr/bin/env python3
"""Compare direct (`⇛`) vs chain (`⇝`) accuracy on shared `answer_pair` prefixes across depths.

Usage:
    uv run --no-sync python experiments/train/probe_cot_pair.py runs/v6-scalar-stop/ramp/ckpt_0002400.pt
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from hnet_v5 import HNetV5ByteLM, HNetV5Config  # noqa: E402

MOD = 1000
RULES = {
    "x+7": lambda v: (v + 7) % MOD, "x+13": lambda v: (v + 13) % MOD,
    "x+37": lambda v: (v + 37) % MOD, "x-11": lambda v: (v - 11) % MOD,
    "x*2": lambda v: (v * 2) % MOD, "x*3": lambda v: (v * 3) % MOD,
    "x*2+1": lambda v: (v * 2 + 1) % MOD, "x*3-2": lambda v: (v * 3 - 2) % MOD,
    "x*2+3": lambda v: (v * 2 + 3) % MOD, "x*4+1": lambda v: (v * 4 + 1) % MOD,
}


def build_cfg(ck) -> HNetV5Config:
    cfg = HNetV5Config()
    for k, v in ck["hcfg"].items():
        if hasattr(cfg, k):
            if isinstance(getattr(cfg, k), tuple) and isinstance(v, list):
                v = tuple(v)
            setattr(cfg, k, v)
    return cfg


@torch.no_grad()
def generate(model, prompt: bytes, n_new: int, device):
    ids = torch.tensor([list(prompt)], dtype=torch.long, device=device)
    out = []
    for _ in range(n_new):
        logits, _ = model(ids)
        tok = int(logits[0, -1].argmax())
        out.append(tok)
        ids = torch.cat([ids, torch.tensor([[tok]], dtype=torch.long, device=device)], dim=1)
        if chr(tok) == "\n":
            break
    return bytes(out).decode("utf-8", "ignore")


def truth(rule: str, seed: int, k: int) -> int:
    f = RULES[rule]
    v = seed
    for _ in range(k):
        v = f(v)
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--depths", default="2,4,6,8")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    print(f"checkpoint {args.ckpt} step {ck.get('step')}")

    rng = random.Random(args.seed)
    print(f"\n{'depth':>6} {'direct':>8} {'chain':>8}   (exact, n={args.n})")
    td = tc = 0
    for k in [int(x) for x in args.depths.split(",")]:
        ok_d = ok_c = 0
        for _ in range(args.n):
            rule = rng.choice(list(RULES))
            seed = rng.randrange(MOD)
            want = truth(rule, seed, k)
            prefix = f"series {rule} seed {seed:03d} n {k:02d}"

            # direct: one number after the answer operator
            txt = generate(model, (prefix + " ⇛ ").encode(), 6, dev)
            m = re.search(r"\d{1,4}", txt)
            if m and int(m.group()) == want:
                ok_d += 1

            # chain: worked steps, then read the last value
            budget = (k + 1) * 6 + 8
            txt = generate(model, (prefix + " ⇝ ").encode(), budget, dev)
            nums = re.findall(r"\d{1,4}", txt)
            if nums and int(nums[-1]) == want:
                ok_c += 1

        d, c = 100 * ok_d / args.n, 100 * ok_c / args.n
        td += ok_d
        tc += ok_c
        print(f"{k:>6} {d:>7.0f}% {c:>7.0f}%")
    n = args.n * len(args.depths.split(","))
    print(f"\noverall: direct {100*td/n:.1f}%  chain {100*tc/n:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())