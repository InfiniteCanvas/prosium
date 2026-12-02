#!/usr/bin/env python3
"""Review item A3: does a stage-1 boundary ever fall where the answer begins? (rewritten, review 4)

The inner net computes only at stage-1 boundaries, and its output at a boundary serves the
bytes *after* it. A prompt-to-immediate-answer task therefore needs a boundary in the handful of
bytes between the last operand and the first answer digit, or the loop's contribution is read
before the question is finished.

What changed since the first version (review 4, T2):
  * It used to mirror the encoders by hand and SKIPPED stage-1 centring (`enc_center`), which
    biases adjacent cosines and therefore the boundary mask. It now runs the model's REAL forward
    (`HNetV5ByteLM.chunk_boundaries`, eval mode, bf16 autocast) and reads the routers' decisions.
  * Prompts fed alone have position 0 as a boundary by `p_1 = 1`; "one stage-1 chunk, at byte
    0" in isolation is that forced boundary. `--packed` therefore ALSO measures the training
    presentation: packed 2,048-byte windows of the stage's own curriculum stream.
  * The answer window is (last operand digit, prediction position]: the slice starts at the
    byte right after the last digit (the space that opens the operator), not one further.

Reports, over the same prompts the gate uses (isolated) or over every operator in packed
training windows (`--packed`):
  * fraction with a stage-0 / stage-1 boundary inside (last operand digit, prediction position]
  * the distribution of "bytes since the last stage-1 boundary" at the prediction position
  * `--packed`: the realised keep0 / keep1 and a histogram of that offset.

Usage:
    uv run python experiments/train/probe_boundary_timing.py \
        runs/ladder2/stage2-a1/ckpt_0002000.pt --stage 2 --n 200 --out out_iso.json
    uv run python experiments/train/probe_boundary_timing.py \
        runs/ladder2/stage2-a1/ckpt_0002000.pt --stage 2 --packed --n-windows 16 --out out_packed.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from curriculum import RULE_NAMES, STAGES, CurriculumSource, gate_gen, gen_mod  # noqa: E402
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402

OPS = {"direct": " ⇛ ".encode(), "chain": " ⇝ ".encode()}


@torch.no_grad()
def masks(model, x: torch.Tensor):
    """(b0, b1) byte-level boundary masks of the REAL forward, as numpy [B, T] arrays."""
    b0, b1 = model.chunk_boundaries(x)
    return b0.float().cpu().numpy(), b1.float().cpu().numpy()


def summarise(since: list[int], hits0: int, hits1: int, n: int) -> dict:
    ok = [s for s in since if s >= 0]
    return {
        "n": n,
        "stage0_boundary_in_window": hits0, "stage0_frac": hits0 / max(n, 1),
        "stage1_boundary_in_window": hits1, "stage1_frac": hits1 / max(n, 1),
        "since_last_stage1_boundary": {
            "median": float(np.median(ok)) if ok else None,
            "mean": float(np.mean(ok)) if ok else None,
            "p90": float(np.percentile(ok, 90)) if ok else None,
            "max": int(max(ok)) if ok else None,
            "none_at_all": since.count(-1),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--packed", action="store_true",
                    help="measure on packed training-format windows instead of isolated prompts")
    ap.add_argument("--n-windows", type=int, default=16)
    ap.add_argument("--block", type=int, default=2048)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    stage = STAGES[args.stage]
    print(f"checkpoint {args.ckpt}  stage {stage.idx} {stage.name}  "
          f"mode={'packed' if args.packed else 'isolated'}\n")

    summary: dict = {"ckpt": str(args.ckpt), "stage": stage.idx, "seed": args.seed,
                     "mode": "packed" if args.packed else "isolated"}

    if not args.packed:
        rng = random.Random(args.seed)
        hit0 = hit1 = 0
        since, n_chunks1 = [], []
        op = OPS[stage.form]
        for _ in range(args.n):
            k = rng.choice(stage.gate_depths())
            name = rng.choice(RULE_NAMES)
            x = gate_gen._seed(rng)
            parts = [x]
            for _ in range(k):
                x = gen_mod._apply(name, x, gen_mod.mod)
                parts.append(x)
            prompt = (f"series {name} seed {parts[0]:03d} n {k:02d}".encode() + op)
            L = len(prompt)
            first_op = L - len(op)             # the space right after the last operand digit
            pred_pos = L - 1
            t = torch.tensor([list(prompt)], dtype=torch.long, device=dev)
            b0, b1 = masks(model, t)
            b0, b1 = b0[0], b1[0]
            hit0 += int(b0[first_op:pred_pos + 1].any())
            hit1 += int(b1[first_op:pred_pos + 1].any())
            nz = np.nonzero(b1)[0]
            prev = nz[nz <= pred_pos]
            since.append(int(pred_pos - prev[-1]) if len(prev) else -1)
            n_chunks1.append(int(b1.sum()))
        res = summarise(since, hit0, hit1, args.n)
        res["stage1_boundaries_per_prompt_median"] = float(np.median(n_chunks1))
        summary.update(res)
        print("  NOTE: an isolated prompt's byte 0 is a boundary by p_1 = 1 (hnet.py), so a\n"
              "  'single stage-1 chunk at byte 0' is that forced boundary, not a decision.\n")
        print(f"  stage-0 boundary in (last operand digit, prediction] : "
              f"{hit0:3d}/{args.n} = {100 * hit0 / args.n:.0f}%")
        print(f"  stage-1 boundary in (last operand digit, prediction] : "
              f"{hit1:3d}/{args.n} = {100 * hit1 / args.n:.0f}%")
        s = res["since_last_stage1_boundary"]
        print(f"  bytes since last stage-1 boundary at the prediction position: median "
              f"{s['median']}, mean {s['mean']:.1f}, p90 {s['p90']}, max {s['max']}; "
              f"prompts with none: {s['none_at_all']}")
        print(f"  stage-1 boundaries per prompt: median {res['stage1_boundaries_per_prompt_median']:.0f}")
    else:
        corpus = CurriculumSource(stage.idx, rehearsal=0.15, seed=args.seed)
        rng = random.Random(args.seed)
        x, _ = corpus.get_batch(args.n_windows, args.block, rng, dev)
        T = x.shape[1]
        keep0, keep1, bytes_per_chunk1 = [], [], []
        per_op: dict[str, dict] = {k: {"since": [], "h0": 0, "h1": 0, "n": 0} for k in OPS}
        offsets: Counter = Counter()
        for w in range(x.shape[0]):
            xw = x[w:w + 1]
            b0, b1 = masks(model, xw)
            b0, b1 = b0[0], b1[0]
            keep0.append(float(b0.mean()))
            n0 = int(b0.sum())
            keep1.append(float(b1.sum()) / max(n0, 1))
            bytes_per_chunk1.append(T / max(float(b1.sum()), 1.0))
            raw = bytes(xw[0].cpu().numpy().astype(np.uint8).tolist())
            nz1 = np.nonzero(b1)[0]
            for kind, op in OPS.items():
                i = raw.find(op)
                while i != -1:
                    pred_pos = i + len(op) - 1
                    if i >= 1 and pred_pos < T:
                        d = per_op[kind]
                        d["n"] += 1
                        d["h0"] += int(b0[i:pred_pos + 1].any())
                        d["h1"] += int(b1[i:pred_pos + 1].any())
                        prev = nz1[nz1 <= pred_pos]
                        s_ = int(pred_pos - prev[-1]) if len(prev) else -1
                        d["since"].append(s_)
                        if s_ >= 0:
                            offsets[s_] += 1
                    i = raw.find(op, i + 1)
        print(f"  realised keep0 {np.mean(keep0):.3f}  keep1 {np.mean(keep1):.3f} "
              f"(of stage-0 chunks)  mean bytes per stage-1 chunk {np.mean(bytes_per_chunk1):.1f}\n")
        summary.update({"n_windows": args.n_windows, "block": args.block,
                        "keep0": float(np.mean(keep0)), "keep1": float(np.mean(keep1)),
                        "bytes_per_stage1_chunk": float(np.mean(bytes_per_chunk1)),
                        "per_operator": {}})
        allsince: list[int] = []
        for kind, d in per_op.items():
            if d["n"] == 0:
                continue
            r = summarise(d["since"], d["h0"], d["h1"], d["n"])
            summary["per_operator"][kind] = r
            allsince += d["since"]
            s = r["since_last_stage1_boundary"]
            print(f"  operator {kind:6} (n={d['n']:4d}): stage-0 in window "
                  f"{100 * r['stage0_frac']:.0f}%, stage-1 in window {100 * r['stage1_frac']:.0f}%; "
                  f"bytes since last stage-1 boundary: median {s['median']}, mean {s['mean']:.1f}, "
                  f"p90 {s['p90']}, max {s['max']}, none {s['none_at_all']}")
        ok = [s for s in allsince if s >= 0]
        buckets = Counter((s // 5) * 5 for s in ok)
        summary["offset_exact_0_40"] = {str(o): int(offsets.get(o, 0)) for o in range(41)}
        summary["offset_bucket5"] = {f"{b}-{b + 4}": int(c) for b, c in sorted(buckets.items())}
        print("\n  bytes since the last stage-1 boundary at the prediction position (5-byte buckets):")
        for b, c in sorted(buckets.items()):
            print(f"    {b:4d}-{b + 4:<4d} {c:5d} {'#' * min(60, round(60 * c / max(len(ok), 1)))}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
