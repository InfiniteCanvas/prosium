#!/usr/bin/env python3
"""Can this loop architecture reason deeper at all? A task where depth is required.

Everything measured on FineWeb+Gutenberg says the loop contributes nothing — including on
long-range recall, which was the case most likely to need it. That leaves two explanations
that cannot be separated by watching a language model:

  (a) the task does not need iterative depth, so the loop is correctly ignored, or
  (b) the loop as built cannot do iterative computation, so it would fail even a task that
      demands it.

This separates them with a task where the number of sequential operations is known:
left-to-right arithmetic. "3+2*3=" needs three operations; a model that cannot chain
operations cannot do it, however wide it is.

Runs the same architecture at two loop depths (R=1 and R=4) and reports held-out accuracy
plus the pass-count curve. If R=4 beats R=1 and the pass curve falls with more passes, the
architecture can reason deeper and the language model simply does not need it. If R=4 is no
better than R=1 and the pass curve is flat, the loop cannot iterate usefully no matter the
task, and the architecture needs changing rather than the data.

Usage:
    uv run python experiments/train/depth_probe_synthetic.py --steps 1500
    ... --digits 10 --ops 2 --max-depth 4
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

PAD = 0        # also the pad byte the embedding already knows
DIGIT0 = 1     # digits 0..9  -> 1..10
PLUS = 11
TIMES = 12
EQ = 13
QMARK = 14
VOCAB_USED = 15


def make_example(rng: random.Random, digits: int, ops: int, depth: int) -> tuple[list[int], int]:
    """A left-to-right arithmetic string and the position of the answer byte."""
    start = rng.randrange(digits)
    value = start
    toks = [DIGIT0 + start]
    for _ in range(depth):
        op = rng.randrange(ops)
        arg = rng.randrange(1, digits)          # keep results in range often
        toks.append(PLUS if op == 0 else TIMES)
        toks.append(DIGIT0 + arg)
        value = value + arg if op == 0 else value * arg
        value %= digits                          # modular, so the answer is one digit
    toks.append(EQ)
    return toks, DIGIT0 + value


def batch(rng: random.Random, n: int, seq: int, digits: int, ops: int, depth: int):
    xs, ys = [], []
    for _ in range(n):
        toks, ans = make_example(rng, digits, ops, depth)
        seq_toks = toks + [ans] + [PAD] * (seq - len(toks) - 1)
        seq_toks = seq_toks[:seq]
        x = torch.tensor(seq_toks[:-1], dtype=torch.long)
        y = torch.tensor(seq_toks[1:], dtype=torch.long)
        # only the answer byte is scored; everything else is ignored
        mask = torch.zeros_like(y, dtype=torch.bool)
        pos = len(toks) - 1                      # the '=' predicts the answer, one before it
        if 0 <= pos < len(mask):
            mask[pos] = True
        xs.append(x); ys.append((y, mask))
    return torch.stack(xs), ys


def accuracy(model, rng, n, seq, digits, ops, depth, device) -> float:
    x, ys = batch(rng, n, seq, digits, ops, depth)
    x = x.to(device)
    with torch.no_grad():
        logits, _ = model(x)
    correct = 0
    for i, (y, mask) in enumerate(ys):
        idx = mask.nonzero().flatten()
        if len(idx) == 0:
            continue
        if int(logits[i, idx[0]].argmax()) == int(y[idx[0]]):
            correct += 1
    return correct / max(n, 1)


def pass_curve(model, rng, n, seq, digits, ops, depth, device) -> dict:
    inner = model.stage0.child.child
    saved = inner.gate.detach().clone()
    out = {}
    try:
        for p in range(1, saved.shape[0] + 1):
            with torch.no_grad():
                inner.gate.zero_()
                inner.gate[:p].copy_(saved[:p])
            out[p] = accuracy(model, rng, n, seq, digits, ops, depth, device)
    finally:
        with torch.no_grad():
            inner.gate.copy_(saved)
    return out


def build(loops: int, seq: int) -> HNetV5ByteLM:
    cfg = HNetV5Config(
        d_outer=96, d_middle=128, d_inner=192,
        outer_layers=2, middle_layers=2, decoder_layers=2, inner_layers=6,
        inner_loops=loops, mixer_kind="gdn", mixer_pattern="GGGA",
        inner_pattern="GGGAGGGAGGGA", inner_pre_blocks=1, inner_post_blocks=1,
        inner_frame_pattern="GGGA", block_size=seq, window_stage1=2,
        stage0_downsample_factor=2.0, stage1_downsample_factor=2.0,
        ratio_loss_weight=0.03, ffn_mult=2.0, layer_scale_init=0.1,
        router_tie_middle=True, router_tie_outer=True, inner_gate_init=1.0,
        middle_residual_off=True, inner_orthogonal_write=True, inner_write_norm=True,
        flex_attention=True,
    )
    return HNetV5ByteLM(cfg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--digits", type=int, default=10)
    ap.add_argument("--ops", type=int, default=2)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    for loops in (1, 4):
        torch.manual_seed(0)
        model = build(loops, args.seq).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        rng_t = random.Random(0)
        rng_e = random.Random(1)
        t0 = time.time()
        for step in range(args.steps):
            x, ys = batch(rng_t, args.batch, args.seq, args.digits, args.ops, args.depth)
            x = x.to(dev)
            logits, _ = model(x)
            loss = 0.0
            n = 0
            for i, (y, mask) in enumerate(ys):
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
        acc = accuracy(model, rng_e, 200, args.seq, args.digits, args.ops, args.depth, dev)
        curve = pass_curve(model, rng_e, 200, args.seq, args.digits, args.ops, args.depth, dev)
        n_param = sum(p.numel() for p in model.parameters())
        print(f"R={loops}  params {n_param/1e6:.1f}M  loss {float(loss):.4f}  "
              f"accuracy {acc*100:5.1f}%  passes " +
              " ".join(f"{k}:{v*100:.1f}%" for k, v in curve.items()) +
              f"  ({time.time()-t0:.0f}s)")
    print()
    print("Accuracy on left-to-right arithmetic, answer byte only. If R=4 beats R=1 and the")
    print("pass curve rises with more passes, this loop can iterate; if not, it cannot.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())