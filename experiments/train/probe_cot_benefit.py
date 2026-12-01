#!/usr/bin/env python3
"""Does writing the steps out help? Chain-of-thought against direct answer, at 58M.

The loop gives a few extra layers of serial compute and we have measured that it gets
compiled away. Chain of thought is a different way to buy serial compute: let the model
spend tokens instead of depth. DeepSeek-style reasoning is that mechanism plus RL against a
verifiable reward, and our synthetic mathematics is exactly such a reward - the answers are
computed, not judged.

Before any RL, the cheap question: can this model benefit from writing intermediate steps at
all? That is measurable on a checkpoint that has never been RL'd, because the training data
already contained both formats - a worked chain and a bare answer - so the model can do
either.

  direct  "rule:x*2+1 seed:13 k:05 answer:"            -> read two digits
  cot     "rule:x*2+1\nsteps:"                         -> let it generate the chain, read the
                                                          last value, compare to the truth

If CoT accuracy exceeds direct accuracy at depths the model was trained on, reasoning-as-tokens
is available at this scale and the RL stage is worth building. If the two are equal, the model
has already compressed the recurrence into a single step and neither depth nor deliberation is
buying anything - which would say the ceiling is capacity, not method.

Usage:
    uv run python experiments/train/probe_cot_benefit.py runs/v3-curriculum/stage1-synth/ckpt_0000916.pt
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
from synth_math import SynthMathGenerator  # noqa: E402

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
def generate(model, prompt: bytes, n_new: int, device, greedy=True, temperature=0.0):
    ids = torch.tensor([list(prompt)], dtype=torch.long, device=device)
    out = []
    for _ in range(n_new):
        logits, _ = model(ids)
        nxt = logits[0, -1]
        if greedy or temperature == 0:
            tok = int(nxt.argmax())
        else:
            probs = torch.softmax(nxt / temperature, dim=-1)
            tok = int(torch.multinomial(probs, 1))
        out.append(tok)
        ids = torch.cat([ids, torch.tensor([[tok]], dtype=torch.long, device=device)], dim=1)
        if len(ids[0]) > 2048:                      # keep the context bounded
            ids = ids[:, -2000:]
    return bytes(out)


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
    print(f"{'depth':>6} {'direct':>8} {'cot':>8}   (exact match, n={args.n})")
    tot_d = tot_c = tot_n = 0
    for k in [int(x) for x in args.depths.split(",")]:
        ok_d = ok_c = 0
        for _ in range(args.n):
            rule = rng.choice(list(RULES))
            seed = rng.randrange(MOD)
            want = truth(rule, seed, k)
            # --- direct: ask straight for the answer
            p_direct = f"rule:{rule} seed:{seed:02d} k:{k:02d} answer:".encode()
            got_d = generate(model, p_direct, 3, dev)
            if re.match(r"\d{2,3}", got_d.decode("utf-8", "ignore")):
                try:
                    if int(re.match(r"\d{2,3}", got_d.decode("utf-8", "ignore")).group()) == want:
                        ok_d += 1
                except ValueError:
                    pass
            # --- cot: let it write the chain, then read the last number it produced
            p_cot = f"rule:{rule}\nsteps: {seed}".encode()
            got_c = generate(model, p_cot, 24 * max(k, 2), dev, greedy=True)
            nums = [int(x) for x in re.findall(rb"-?\d+", got_c)]
            if nums and nums[-1] % MOD == want:
                ok_c += 1
        print(f"{k:>6} {ok_d/args.n*100:>7.0f}% {ok_c/args.n*100:>7.0f}%")
        tot_d += ok_d; tot_c += ok_c; tot_n += args.n
    print(f"{'all':>6} {tot_d/tot_n*100:>7.0f}% {tot_c/tot_n*100:>7.0f}%")
    print()
    print("direct asks for the answer; cot lets the model write the chain and takes the last")
    print("number. If cot is much better, deliberation pays at this scale.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())