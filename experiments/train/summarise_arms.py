#!/usr/bin/env python3
"""Summarise the fresh-arm runs into one table.

For each arm: the final held-out bpb, the router's probability statistics, the keep
rates, the inner-loop gate magnitudes, the inner-ablation delta, and the inner net's
own change metric (inner_cos: 1.0 means the loop is a pass-through).

Usage:
    uv run python experiments/train/summarise_arms.py runs/v5-arms
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def arm_rows(path: Path) -> dict:
    rows = [json.loads(line) for line in (path / "log.jsonl").open()]
    train = [r for r in rows if "keep0" in r]
    evals = [r for r in rows if "heldout_fineweb_bpb" in r]
    if not evals:
        return {}
    last = evals[-1]
    rp = last["rep"]
    keeps = [r["keep1"] for r in train]
    gates = last.get("loop", {}).get("gate_means", [])
    return {
        "steps": last["step"],
        "bpb_fw": last["heldout_fineweb_bpb"],
        "bpb_gu": last["heldout_gutenberg_bpb"],
        "p1_mean": rp.get("p1_mean"),
        "p1_std": rp.get("p1_std"),
        "p1_at_thr": rp.get("p1_frac_thr"),
        "s1cos": rp.get("stage1_cos_mean"),
        "keep1_med": statistics.median(keeps) if keeps else None,
        "keep1_min": min(keeps) if keeps else None,
        "keep1_max": max(keeps) if keeps else None,
        "gates": gates,
        "abl": last.get("inner_ablation_bpb_delta"),
        "inner_cos": last.get("scale", {}).get("inner_cos"),
        "inner_delta": last.get("scale", {}).get("inner_delta_rel"),
        "alarms": len(last.get("alarms", [])),
    }


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/v5-arms")
    print(f"{'arm':22} {'step':>5} {'bpb_fw':>7} {'bpb_gu':>7} {'p1_std':>7} {'at_thr':>7} "
          f"{'s1cos':>6} {'keep1 med/min/max':>18} {'abl':>8} {'inner_cos':>9} {'alarms':>6}")
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        a = arm_rows(d)
        if not a:
            print(f"{d.name:22} (no eval yet)")
            continue
        kr = f"{a['keep1_med']:.3f}/{a['keep1_min']:.3f}/{a['keep1_max']:.3f}"
        abl = f"{a['abl']:+.4f}" if a["abl"] is not None else "   n/a"
        ic = f"{a['inner_cos']:.4f}" if a["inner_cos"] is not None else "    n/a"
        print(f"{d.name:22} {a['steps']:5d} {a['bpb_fw']:7.4f} {a['bpb_gu']:7.4f} "
              f"{a['p1_std']:7.4f} {a['p1_at_thr']:7.3f} {a['s1cos']:6.3f} {kr:>18} "
              f"{abl:>8} {ic:>9} {a['alarms']:6d}")
        if a["gates"]:
            print(f"{'':22} gates: {[round(g, 5) for g in a['gates']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
