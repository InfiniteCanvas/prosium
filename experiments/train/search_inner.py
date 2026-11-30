#!/usr/bin/env python3
"""Search for a dynamic-encoder configuration where the inner stack actually contributes.

The 4 KB run's second stage was inert: zeroing the inner stack moved held-out bpb by
0.04% of the loss. The measured causes were the router's projections (fixed: tie q and
k) and the inner loop's gate (zero-init, so the inner blocks' gradient was ~2% of the
outer stack's). This searches the configuration space around those fixes at a reduced
scale, because each full-scale arm costs ~45 minutes and a search needs dozens.

Target metric: the inner-ablation delta (held-out bpb with the inner stack minus bpb
without it), which is the direct measure of whether the second stage carries anything.
Secondary: held-out bpb, the keep rate's stability, and the router's p spread.

Every arm is a fresh run with the same seed and the same data order, so the arms are
comparable to each other. Results append to runs/v5-search/results.jsonl.

Usage:
    uv run python experiments/train/search_inner.py --preset gate --steps 600
    uv run python experiments/train/search_inner.py --preset sweep --steps 600
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/v5-search"
RESULTS = OUT / "results.jsonl"

# The scaled-down base. GGGA everywhere: the outer and middle stacks use the mixer's
# GGGA cycle, the inner net uses its own cycle, and the framing groups are GGGA too.
BASE = [
    "--d-outer", "160", "--d-middle", "288", "--d-inner", "480",
    "--outer-layers", "4", "--middle-layers", "5", "--decoder-layers", "4",
    "--inner-layers", "8",
    "--mixer-kind", "gdn", "--mixer-pattern", "GGGA",
    "--inner-pattern", "GGGAGGGAGGGA",
    "--window-stage1", "4", "--layer-scale-init", "0.1",
    "--router-tie",
    "--batch-size", "4", "--grad-accum", "4", "--block-size", "4096", "--flex-attention",
    "--fineweb-bytes", "13750000000", "--gutenberg-bytes", "13750000000",
    "--lr", "2e-4", "--warmup-frac", "0.10", "--decay-frac", "0.0",
    "--ratio-loss-weight", "0.03",
    "--eval-every", "100", "--eval-batches", "8",
    "--entity-every", "100000", "--samples-every", "0",
    "--ckpt-every", "100000", "--ckpt-keep", "0", "--milestone-every", "100000",
    "--log-every", "50", "--seed", "1337",
]

PRESETS: dict[str, dict] = {
    # validation pair: does the reduced scale reproduce the inert inner stack?
    "base": {},
    "base-gate": {"--inner-gate-init": "0.1"},
    # the gate, swept
    "gate005": {"--inner-gate-init": "0.05"},
    "gate02": {"--inner-gate-init": "0.2"},
    "gate05": {"--inner-gate-init": "0.5"},
    "gate1": {"--inner-gate-init": "1.0"},
    # the framing groups (Inkling-2-Mini's shape: [GGGA] [loop] [GGGA])
    "frame": {"--inner-pre-blocks": "4", "--inner-post-blocks": "4"},
    "frame-gate": {"--inner-pre-blocks": "4", "--inner-post-blocks": "4",
                   "--inner-gate-init": "0.1"},
    "pre-only": {"--inner-pre-blocks": "4", "--inner-gate-init": "0.1"},
    # the loop's own ratio and depth
    "loop7to1": {"--inner-pattern": "GGGGGGGA"},
    "loop12": {"--inner-layers": "12"},
    # the chunk factors: more inner tokens for the inner net to work with
    "chunk4": {"--stage1-downsample": "4.57"},
    "chunk12": {"--stage1-downsample": "12.0"},
    # the stage-1 mixing window and the centre
    "window32": {"--window-stage1", "32"},
    # the anchor
    "anchor01": {"--chunk-rate-weight": "0.1"},
    # the untied router, for the comparison that justifies the tie
    "untied": {"--router-tie": None},
    # The arms below are measured against "gate1" (3x(3:1) at 8 layers, gate 1.0),
    # not against the base: with the gate shut the loop does nothing, so a layering
    # comparison taken with the gate shut would be measuring nothing.
    "frame-gate1": {"--inner-pre-blocks": "4", "--inner-post-blocks": "4",
                    "--inner-gate-init": "1.0"},
    "loop7to1-gate1": {"--inner-pattern": "GGGGGGGA", "--inner-gate-init": "1.0"},
    "loop12-gate1": {"--inner-layers": "12", "--inner-gate-init": "1.0"},
    "chunk4-gate1": {"--stage1-downsample": "4.57", "--inner-gate-init": "1.0"},
    "anchor01-gate1": {"--chunk-rate-weight": "0.1", "--inner-gate-init": "1.0"},
    "frame-loop12-gate1": {"--inner-pre-blocks": "4", "--inner-post-blocks": "4",
                           "--inner-layers": "12", "--inner-gate-init": "1.0"},
    # the framing depth that actually fits the 150M param budget at full scale:
    # 4+4 costs 67M at full scale (191.5M total), 1+1 costs 18M (142.2M total).
    "frame1-gate1": {"--inner-pre-blocks": "1", "--inner-post-blocks": "1",
                     "--inner-gate-init": "1.0"},
    "frame2-gate1": {"--inner-pre-blocks": "2", "--inner-post-blocks": "2",
                     "--inner-gate-init": "1.0"},
    # ---- the residual fix (docs/v5-train-plan.md 1w) -------------------------
    # The middle stage's residual is what lets the inner net stay decorative: the
    # decoder gets a linear projection of the full-resolution encoder state alongside
    # the inner path, so reproducing it is the cheap solution. Measured on the 600-step
    # full-scale checkpoint: cos(inner output, residual) = 0.78 at stage 1, the inner net
    # holds 0.03% of stage0's gradient, and both ablations move the loss by 2.5e-4 nats.
    # These arms keep the 1+1 framing the user asked for and bottleneck or drop that
    # residual, so the inner path has to carry the cross-chunk information itself.
    "pre1-gate1": {"--inner-pre-blocks": "1", "--inner-post-blocks": "1",
                   "--inner-gate-init": "1.0"},
    "pre1-rank64": {"--inner-pre-blocks": "1", "--inner-post-blocks": "1",
                    "--inner-gate-init": "1.0", "--middle-residual-rank": "64"},
    "pre1-noresid": {"--inner-pre-blocks": "1", "--inner-post-blocks": "1",
                     "--inner-gate-init": "1.0", "--middle-residual-off": None},
    "pre1-rank32": {"--inner-pre-blocks": "1", "--inner-post-blocks": "1",
                    "--inner-gate-init": "1.0", "--middle-residual-rank": "32"},
    # ---- the loop's write-back (docs/v5-train-plan.md 1aa) -------------------
    # f6-pre1-noresid made the inner PATH necessary but not the loop's COMPUTATION: the
    # blocks amplified their input 193x while staying parallel to it (cos 0.9956), which
    # the closing RMSNorm cancels, so replacing the loop with its own input cost 0.0007
    # nats. These arms make scale useless, so the loop can only matter by rotating the
    # representation.
    "orth": {"--inner-pre-blocks": "1", "--inner-post-blocks": "1",
             "--inner-gate-init": "1.0", "--middle-residual-off": None,
             "--inner-orthogonal-write": None},
    "wnorm": {"--inner-pre-blocks": "1", "--inner-post-blocks": "1",
              "--inner-gate-init": "1.0", "--middle-residual-off": None,
              "--inner-write-norm": None},
    "orth-wnorm": {"--inner-pre-blocks": "1", "--inner-post-blocks": "1",
                   "--inner-gate-init": "1.0", "--middle-residual-off": None,
                   "--inner-orthogonal-write": None, "--inner-write-norm": None},
}

SWEEP = ["base", "base-gate", "gate005", "gate02", "gate05", "gate1",
         "frame", "frame-gate", "pre-only", "loop7to1", "loop12",
         "chunk4", "chunk12", "window32", "anchor01", "untied"]


def run_arm(name: str, extra: dict, steps: int) -> dict:
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "experiments/train/train_v5.py"),
           "--out", str(out), "--steps", str(steps)] + BASE
    for k, v in extra.items():
        if v is None:                      # a flag to switch OFF
            cmd.append(k)
            continue
        cmd += [k, v]
    t0 = time.time()
    print(f"=== arm {name}: {' '.join(cmd[3:])[:300]}", flush=True)
    with (out / "train.log").open("a") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                              cwd=str(ROOT))
    mins = (time.time() - t0) / 60
    if proc.returncode != 0:
        print(f"    arm {name} FAILED (exit {proc.returncode}), see {out}/train.log",
              flush=True)
        return {"name": name, "failed": True, "minutes": round(mins, 1)}
    rows = [json.loads(line) for line in (out / "log.jsonl").open()]
    evals = [r for r in rows if "heldout_fineweb_bpb" in r]
    train = [r for r in rows if "keep0" in r]
    if not evals:
        # fewer steps than the eval interval: the arm ran, there is just nothing to
        # score. Not a failure.
        return {"name": name, "no_eval": True, "minutes": round(mins, 1)}
    last = evals[-1]
    rp = last["rep"]
    keeps = [r["keep1"] for r in train]
    row = {
        "name": name,
        "flags": {k: v for k, v in extra.items()},
        "steps": last["step"],
        "minutes": round(mins, 1),
        "bpb_fw": last["heldout_fineweb_bpb"],
        "bpb_gu": last["heldout_gutenberg_bpb"],
        "abl": last.get("inner_ablation_bpb_delta"),
        "inner_cos": last.get("scale", {}).get("inner_cos"),
        "gates": last.get("loop", {}).get("gate_means"),
        "p1_std": rp.get("p1_std"),
        "p1_at_thr": rp.get("p1_frac_thr"),
        "s1cos": rp.get("stage1_cos_mean"),
        "keep1_med": sorted(keeps)[len(keeps) // 2] if keeps else None,
        "keep1_min": min(keeps) if keeps else None,
        "keep1_max": max(keeps) if keeps else None,
        "params": json.loads((out / "config.json").read_text())["model"].get("inner_layers"),
    }
    print(f"    -> bpb {row['bpb_fw']:.4f}/{row['bpb_gu']:.4f}  abl {row['abl']:+.4f}  "
          f"gates {[round(g, 4) for g in row['gates']]}  keep1 {row['keep1_med']:.3f}  "
          f"({row['minutes']} min)", flush=True)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="sweep",
                    help="a preset name, or 'sweep' for the whole list, or 'all'")
    ap.add_argument("--steps", type=int, default=600)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if args.preset == "sweep":
        names = SWEEP
    elif args.preset == "all":
        names = list(PRESETS)
    elif "," in args.preset:
        names = [n.strip() for n in args.preset.split(",") if n.strip()]
    else:
        names = [args.preset]
    for name in names:
        if name not in PRESETS:
            print(f"unknown preset {name}", flush=True)
            continue
        row = run_arm(name, PRESETS[name], args.steps)
        with RESULTS.open("a") as f:
            f.write(json.dumps(row) + "\n")
    print(f"\nwrote {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
