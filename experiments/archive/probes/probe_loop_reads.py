#!/usr/bin/env python3
"""Does the prompt information reach the loop, and does the loop's output contain the answer?

The depth-2 baseline showed one-pass composition fails with unstructured errors. That leaves
two possibilities the accuracy number cannot separate:

  the loop never received the seed and rule  (a reading problem, upstream of the loop)
  the loop received them and did nothing with them  (a computation problem, in the loop)

A linear probe separates them. For each short direct-form sequence, trace the seed's byte
position through both chunkings down to the loop's chunk index, then ask:

  can a linear read of the loop INPUT at the seed recover the seed value?    info arrived?
  can a linear read of the loop INPUT at the rule recover which rule it is?
  can a linear read of the loop OUTPUT at the answer recover the answer?    computed?

Linear, deliberately: if the information is not linearly present it is not available to a
one-pass read, which is all the decoder has.

Usage:
    .venv/bin/python experiments/train/probe_loop_reads.py runs/v6-scalar-stop/direct/ckpt_0002400.pt
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from probe_cot_pair import MOD, RULES, build_cfg, truth  # noqa: E402


def ridge_fit(x, y, lam=1.0):
    """Closed-form ridge; returns a predict fn."""
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x - xm, y - ym
    w = torch.linalg.solve(xc.T @ xc + lam * torch.eye(x.shape[1], device=x.device), xc.T @ yc)
    return lambda t: (t - xm) @ w + ym


def r2(predict, x, y):
    p = predict(x)
    return 1 - ((p - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    inner = model.stage0.child.child
    print(f"checkpoint {args.ckpt} step {ck.get('step')}  n={args.n} depth={args.depth}")

    # capture the loop's input and output
    cap = {}
    h1 = inner.register_forward_pre_hook(lambda m, a: cap.__setitem__("in", a[0].detach()))
    h2 = inner.register_forward_hook(lambda m, i, o: cap.__setitem__("out", o.detach()))

    rng = random.Random(args.seed)
    rules = list(RULES)
    rows = []   # (z_in_seed, z_in_rule, z_out_ans, seed, rule_id, answer)
    for _ in range(args.n):
        rule = rng.choice(rules)
        seed = rng.randrange(MOD)
        k = args.depth
        want = truth(rule, seed, k)
        text = f"series {rule} seed {seed:03d} n {k:02d} ⇛ {want}\n"
        b = text.encode()
        ids = torch.tensor([list(b)], dtype=torch.long, device=dev)
        with torch.no_grad():
            model(ids)
        idx0 = model.stage0._last_idx[0]        # byte -> stage-0 chunk
        idx1 = model.stage0.child._last_idx[0]  # stage-0 chunk -> stage-1 chunk (the loop's)
        zin, zout = cap["in"][0], cap["out"][0]

        def loop_idx(byte_pos):
            c0 = int(idx0[byte_pos])
            return int(idx1[c0])

        seed_pos = b.find(f"{seed:03d}".encode())
        rule_pos = b.find(rule.encode())
        ans_pos = b.find(f"{want}".encode())
        c_seed, c_rule, c_ans = loop_idx(seed_pos), loop_idx(rule_pos), loop_idx(ans_pos)
        rows.append((zin[c_seed], zin[c_rule], zout[c_ans], seed, rules.index(rule), want))
    h1.remove(); h2.remove()

    zin_s = torch.stack([r[0] for r in rows]).float()
    zin_r = torch.stack([r[1] for r in rows]).float()
    zout_a = torch.stack([r[2] for r in rows]).float()
    seeds = torch.tensor([[r[3]] for r in rows], device=dev, dtype=torch.float32)
    rule_id = torch.tensor([r[4] for r in rows], device=dev)
    answers = torch.tensor([[r[5]] for r in rows], device=dev, dtype=torch.float32)

    n = args.n
    tr, te = slice(0, int(n * 0.8)), slice(int(n * 0.8), n)
    # 1. seed, linear from the loop input at the seed position
    f_seed = ridge_fit(zin_s[tr], seeds[tr])
    p_seed = f_seed(zin_s[te])
    # 2. rule, linear classifier from the loop input at the rule position
    rule_oh = torch.nn.functional.one_hot(rule_id, len(rules)).float()
    f_rule = ridge_fit(zin_r[tr], rule_oh[tr])
    acc_rule = (f_rule(zin_r[te]).argmax(1) == rule_id[te]).float().mean()
    # 3. answer, linear from the loop OUTPUT at the answer position
    f_ans = ridge_fit(zout_a[tr], answers[tr])
    p_ans = f_ans(zout_a[te])

    print(f"\nloop input @ seed  -> seed value : R^2 {r2(f_seed, zin_s[te], seeds[te]):.3f}"
          f"   (1.0 = linearly readable, 0 = not)")
    print(f"loop input @ rule  -> rule id    : {100*acc_rule:.0f}%  (chance {100/len(rules):.0f}%)")
    print(f"loop output @ ans  -> answer     : R^2 {r2(f_ans, zout_a[te], answers[te]):.3f}")
    within = ((p_ans - answers[te]).abs() <= 9).float().mean()
    print(f"                                     within +/-9 of the answer: {100*within:.0f}%"
          f"  (chance ~2%)")
    print("\nReading the table: input rows high + output row low = the loop received the prompt")
    print("and did not compute with it. Input rows low = the information never arrived.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())