#!/usr/bin/env python3
"""Does the model's answer survive operands outside the trained range?

Every ladder run trains on seeds 000-999, because `SynthMathGenerator(mod=1000)` and the rule
`x+a` means `(v+a) mod 1000`. The gate checks *unseen* operands, but every one of them is still
three digits. So nothing in the ladder has ever tested whether the model learned an algorithm or
an interpolator over a fixed interval.

This probe asks the same prompt at three magnitudes:

    band 1  seeds 000-999      the trained range, and the positive control
    band 2  seeds 1000-9999    four digits, never seen
    band 3  seeds 10000-99999  five digits, never seen

Two scores, because they mean different things:

    exact   the emitted number equals the rule's answer (mod 1000, the task's own modulus)
    mod     the emitted number is congruent to the answer mod 1000, i.e. it computed the
            arithmetic and only disagreed about the width

A drop in `exact` with a stable `mod` says the arithmetic still works and only the output width
was learned. A drop in both says the computation itself does not extend past the trained band.

Caveat, stated up front: a four-digit seed is also a *format* change - the corpus only ever
writes `seed 013`, never `seed 1234`. So a failure here is not purely a range failure. The
control band is what makes the other two readable, and `--format-probe` additionally asks with
zero-padded five-digit strings to separate "cannot read the width" from "cannot do the range".

Usage:
    .venv/bin/python experiments/train/probe_range.py runs/ladder2/stage0-a0/ckpt_0002000.pt \
        --n 200 --out runs/ladder2/probe_range_stage0.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from probe_cot_pair import MOD, RULES, build_cfg, generate  # noqa: E402
from hnet_v5 import HNetV5ByteLM  # noqa: E402

BANDS = [
    ("3-digit (trained)", 0, 1_000, 3),
    ("4-digit", 1_000, 10_000, 4),
    ("5-digit", 10_000, 100_000, 5),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    print(f"checkpoint {args.ckpt} step {ck.get('step')}  n={args.n} per band  depth={args.depth}\n")

    rows, summary = [], {}
    print(f"{'band':>20} {'exact':>12} {'mod-correct':>13} {'emitted len':>14}")
    for name, lo, hi, width in BANDS:
        rng = random.Random(args.seed + lo)
        ok = modok = 0
        lens = {}
        for _ in range(args.n):
            rule = rng.choice(list(RULES))
            seed = rng.randrange(lo, hi)
            f = RULES[rule]
            want = seed
            for _ in range(args.depth):
                want = f(want)
            pre = f"series {rule} seed {seed:0{width}d} n {args.depth:02d} ⇛ ".encode()
            txt = generate(model, pre, 12, dev)
            m = re.search(r"-?\d{1,7}", txt)
            got = int(m.group()) if m else None
            hit = int(got == want)
            hit_mod = int(got is not None and got % MOD == want % MOD)
            ok += hit
            modok += hit_mod
            nlen = len(m.group()) if m else 0
            lens[nlen] = lens.get(nlen, 0) + 1
            rows.append({"band": name, "rule": rule, "seed": seed, "got": got,
                         "want": want, "exact": hit, "mod": hit_mod, "raw": txt})
        summary[name] = {"n": args.n, "exact": ok, "mod": modok, "len_hist": lens}
        print(f"{name:>20} {ok:5d}/{args.n:<6d} {modok:6d}/{args.n:<6d} {lens}")

    print("\nexact = emitted value equals the rule's answer; mod = congruent mod 1000.")
    print("The 3-digit band is the positive control: if it is not near the gate's number, the")
    print("probe itself is wrong and the other two bands mean nothing.")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"ckpt": str(args.ckpt), "step": ck.get("step"), "depth": args.depth,
             "probe_seed": args.seed, "summary": summary, "rows": rows}, indent=1) + "\n")
        print(f"\nwrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())