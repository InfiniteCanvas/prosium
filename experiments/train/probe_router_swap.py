#!/usr/bin/env python3
"""Review 4, T2: did the Eq. 4 index fix change the ladder2 checkpoints?

`hnet.Router` computed cos(q_{t-1}, k_t) until 2026-12-01 and now computes the paper's
cos(q_t, k_{t-1}). Under TIED projections the two are identical (cosine is symmetric, W_q = W_k),
and only the stage-1 router is tied: the stage-0 router is UNTIED in every shipped config
(`router_tie_outer: false`). For an untied router the fix swaps the roles of q and k, so a
checkpoint trained with the old order and loaded by today's code runs a different stage-0 router
than it trained with, and nothing in the loaders compensates.

For each checkpoint this runs the SAME model under both index orders and reports

  * the stage-1 gate at n = 800 (the headline instrument; seed 1234),
  * stage 0's realised keep rate on packed training-format windows,
  * the keep0 the training run logged at its last evals,

so we can see which order the checkpoint actually trained with (the one that reproduces its logged
keep0 and its gate) and how much the other one costs.

Usage:
    uv run python experiments/train/probe_router_swap.py \
        runs/ladder2/stage1-a0/ckpt_0002000.pt --stage 1 --out runs/review4-checks/swap_s1.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from curriculum import STAGES, CurriculumSource, gate  # noqa: E402
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402


def legacy_forward(self, x):
    """The pre-fix Router.forward for an UNTIED router: cos(q_{t-1}, k_t)."""
    B, T, D = x.shape
    if T < 2:
        p = torch.ones(B, T, device=x.device, dtype=x.dtype)
        return p, p
    with torch.autocast("cuda", enabled=False):
        cos = F.cosine_similarity(self.q(x[:, :-1].float()), self.k(x[:, 1:].float()), dim=-1)
    p = ((1 - cos) / 2).clamp(0.0, 1.0)
    p = F.pad(p.to(x.dtype), (1, 0), value=1.0)
    b = (p >= 0.5).to(x.dtype)        # keep today's tie rule: only the index order differs
    return p, b


@torch.no_grad()
def keep0_on_windows(model, stage_idx, dev, n_windows=16, block=2048, seed=1234):
    corpus = CurriculumSource(stage_idx, rehearsal=0.15, seed=seed)
    x, _ = corpus.get_batch(n_windows, block, random.Random(seed), dev)
    keeps = []
    model.eval()
    for w in range(n_windows):
        b0, _ = model.chunk_boundaries(x[w:w + 1])
        keeps.append(float(b0.float().mean()))
    return float(np.mean(keeps))


def logged_keep0(run_dir: Path, last: int = 5):
    rows = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines() if line]
    vals = [r["keep0"] for r in rows if "keep0" in r][-last:]
    return float(np.mean(vals)) if vals else None, vals


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = build_cfg(ck)
    model = HNetV5ByteLM(cfg).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    stage = STAGES[args.stage]
    r0 = model.stage0.router
    print(f"checkpoint {args.ckpt} step {ck.get('step')}  stage {stage.idx} {stage.name}")
    print(f"  stage-0 router tied: {r0.tie}  (router_tie_outer={cfg.router_tie_outer})")
    lk, lk_rows = logged_keep0(Path(args.ckpt).parent)
    print(f"  keep0 the training run logged (mean of its last 5 rows): {lk}\n")

    out = {"ckpt": str(args.ckpt), "step": ck.get("step"), "stage": stage.idx,
           "stage0_router_tied": bool(r0.tie), "logged_keep0_last5": lk,
           "logged_keep0_rows": lk_rows, "orders": {}}
    if r0.tie:
        print("  tied router: both orders are identical by symmetry; nothing to compare.")
    for order in ("post_fix (cos(q_t, k_{t-1}))", "legacy (cos(q_{t-1}, k_t))"):
        orig = r0.forward
        if order.startswith("legacy"):
            if r0.tie:
                continue
            r0.forward = types.MethodType(legacy_forward, r0)
        try:
            g = gate(model, stage, n=args.n, device=dev)
            k0 = keep0_on_windows(model, stage.idx, dev)
        finally:
            r0.forward = orig
        key = order.split(" ")[0]
        out["orders"][key] = {"gate_correct": g["correct"], "gate_n": g["n"],
                              "gate_acc": g["accuracy"], "keep0_packed_windows": k0}
        print(f"  {order:34} gate {g['correct']}/{g['n']} = {g['accuracy']:.4f}   "
              f"keep0 on packed windows {k0:.4f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
