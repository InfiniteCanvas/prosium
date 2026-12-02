#!/usr/bin/env python3
"""Number series with an explicit recurrence: does loop depth buy sequential computation?

The task, from the user: give the model a rule and a seed and ask for term k, where term k is
f applied k times. The answers are computed here, not approximated, so the labels are exact.

    rule:x*2+1 seed:13 k:5 answer:    ->  95        (13 -> 27 -> 55 -> 111 -> 223 -> 447, mod 97)

Why this is a better instrument than the probes before it. Arithmetic on a single expression
needs at most a few operations, and the earlier probe at 4.6M never got past 26% accuracy, so
its flat pass curve said "not yet" rather than "cannot". Here depth is the independent
variable: train on k <= K_TRAIN and test on larger k. A model with more serial computation
available should degrade more slowly as k grows, and that shows up as a separation between
R=1 and R=4 *at the same training budget* - not as an absolute accuracy that a small model may
fail to reach on any architecture.

What each outcome means:

  R=4 holds accuracy at large k where R=1 collapses  -> loop depth provides serial compute,
      and a data mix with recurrences is worth adding to pretraining.
  both collapse together                            -> loop depth is not being converted into
      sequential computation at this scale, and the answer is capacity, not data.
  both stay high at all k                           -> the task is solvable in one pass
      (attention over the prompt), so it does not separate the architectures and needs
      a harder rule set.

Usage:
    uv run python experiments/train/depth_probe_recurrence.py --steps 4000
    ... --k-train 4 --k-test 4,6,8,10,12,16
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from hnet_v5 import HNetV5ByteLM, HNetV5Config  # noqa: E402

MOD = 97

# (name, f) - all cheap, all exact, and all genuinely sequential
RULES = [
    ("x+7", lambda x: x + 7),
    ("x+13", lambda x: x + 13),
    ("x*2+1", lambda x: x * 2 + 1),
    ("x*3", lambda x: x * 3),
    ("x*3-2", lambda x: x * 3 - 2),
    ("x*2+3", lambda x: x * 2 + 3),
]


def apply_rule(f, x: int, k: int) -> int:
    for _ in range(k):
        x = f(x) % MOD
    return x


def make_prompt(rule_name: str, seed: int, k: int) -> bytes:
    return f"rule:{rule_name} seed:{seed:02d} k:{k:02d} answer:".encode()


def make_example(rng: random.Random, k: int):
    name, f = RULES[rng.randrange(len(RULES))]
    seed = rng.randrange(MOD)
    ans = apply_rule(f, seed, k)
    return make_prompt(name, seed, k), f"{ans:02d}".encode()


def batch(rng: random.Random, n: int, seq: int, k_max: int):
    xs, masks = [], []
    for _ in range(n):
        prompt, ans = make_example(rng, rng.randint(1, k_max))
        toks = list(prompt) + list(ans) + [0] * seq
        toks = toks[:seq]
        x = torch.tensor(toks[:-1], dtype=torch.long)
        y = torch.tensor(toks[1:], dtype=torch.long)
        mask = torch.zeros_like(y, dtype=torch.bool)
        start = len(prompt) - 1                     # the ':' predicts the first answer digit
        for j in range(len(ans)):
            if 0 <= start + j < len(mask):
                mask[start + j] = True
        xs.append(x); masks.append((y, mask))
    return torch.stack(xs), masks


@torch.no_grad()
def accuracy(model, k: int, n: int, seq: int, device) -> float:
    """Exact-match accuracy of the two answer digits at a fixed depth."""
    rng = random.Random(hash(("acc", k)) & 0xFFFF)
    model.eval()
    correct = 0
    for _ in range(n):
        prompt, ans = make_example(rng, k)
        toks = list(prompt) + [0] * (seq - len(prompt))
        x = torch.tensor([toks], dtype=torch.long, device=device)
        logits, _ = model(x)
        pred = logits[0, len(prompt) - 1:len(prompt) + 1].argmax(-1).tolist()
        if bytes(pred) == ans:
            correct += 1
    return correct / n


@torch.no_grad()
def pass_curve(model, k: int, n: int, seq: int, device) -> dict:
    inner = model.stage0.child.child
    saved = inner.gate.detach().clone()
    out = {}
    try:
        for p in range(1, saved.shape[0] + 1):
            inner.gate.zero_()
            inner.gate[:p].copy_(saved[:p])
            out[p] = accuracy(model, k, n, seq, device)
    finally:
        inner.gate.copy_(saved)
    return out


def build(loops: int, seq: int) -> HNetV5ByteLM:
    return HNetV5ByteLM(HNetV5Config(
        d_outer=128, d_middle=160, d_inner=256,
        outer_layers=2, middle_layers=2, decoder_layers=2, inner_layers=6,
        inner_loops=loops, mixer_kind="gdn", mixer_pattern="GGGA",
        inner_pattern="GGGAGGGAGGGA", inner_pre_blocks=1, inner_post_blocks=1,
        inner_frame_pattern="GGGA", block_size=seq, window_stage1=2,
        stage0_downsample_factor=2.0, stage1_downsample_factor=2.0,
        ratio_loss_weight=0.03, ffn_mult=2.0, layer_scale_init=0.1,
        router_tie_middle=True, router_tie_outer=True, inner_gate_init=1.0,
        middle_residual_off=True, inner_orthogonal_write=True, inner_write_norm=True,
        flex_attention=True,
    ))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seq", type=int, default=48)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--k-train", type=int, default=4, help="max depth seen in training")
    ap.add_argument("--k-test", default="2,4,6,8,10,12,16")
    ap.add_argument("--eval-n", type=int, default=120)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"
    k_tests = [int(x) for x in args.k_test.split(",")]

    for loops in (1, 4):
        torch.manual_seed(0)
        model = build(loops, args.seq).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
        rng = random.Random(0)
        t0 = time.time()
        model.train()
        for _ in range(args.steps):
            x, masks = batch(rng, args.batch, args.seq, args.k_train)
            x = x.to(dev)
            logits, _ = model(x)
            loss, n = 0.0, 0
            for i, (y, mask) in enumerate(masks):
                idx = mask.nonzero().flatten()
                if len(idx) == 0:
                    continue
                loss = loss + F.cross_entropy(logits[i, idx].float(), y[idx].to(dev))
                n += 1
            loss = loss / max(n, 1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        n_param = sum(p.numel() for p in model.parameters())
        accs = []
        for k in k_tests:
            acc = accuracy(model, k, args.eval_n, args.seq, dev)
            curve = pass_curve(model, k, args.eval_n, args.seq, dev)
            accs.append(acc)
            print(f"  R={loops} k={k:2d}  accuracy {acc*100:5.1f}%   passes " +
                  " ".join(f"{p}:{v*100:.0f}%" for p, v in curve.items()), flush=True)
        print(f"R={loops}  params {n_param/1e6:.1f}M  train loss {float(loss):.4f}  "
              f"({time.time()-t0:.0f}s)  acc by depth " +
              " ".join(f"k{k}={a*100:.0f}%" for k, a in zip(k_tests, accs)), flush=True)

    print()
    print("Trained on k <= " + str(args.k_train) + ". The question is whether R=4 degrades")
    print("more slowly than R=1 as k grows past the training range.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())