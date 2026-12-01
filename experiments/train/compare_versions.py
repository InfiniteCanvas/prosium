#!/usr/bin/env python3
"""Compare architecture versions side by side on the instruments the goal requires.

Reads every run under the given directories and prints, per version, the held-out bpb, the
clean gate-zero loop ablation, the gradient share (when a run logs it), s1cos, router p1 std
and keep1 — the same table for each so versions are directly comparable.

Usage:
    uv run python experiments/train/compare_versions.py runs/v2-ab
    uv run python experiments/train/compare_versions.py runs/v2-ab runs/v3-*
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COLS = ["step", "bpb_fw", "loop", "gshare%", "s1cos", "p1std", "recall1k", "alarms"]


def load(run: Path) -> list[dict]:
    log = run / "log.jsonl"
    if not log.exists():
        return []
    rows = [json.loads(l) for l in log.open() if l.strip()]
    out = []
    for r in rows:
        if "inner_ablation_bpb_delta" not in r and "inner_gate_zero_delta" not in r:
            continue
        rep = r.get("rep") or {}
        out.append({
            "step": r["step"],
            "bpb_fw": r.get("heldout_fineweb_bpb"),
            "loop": r.get("inner_gate_zero_delta"),
            "gshare%": r.get("inner_grad_share_pct"),
            "s1cos": rep.get("stage1_cos_mean"),
            "p1std": rep.get("p1_std"),
            "recall1k": ((r.get("recall") or {}).get("1000") or {}).get("margin"),
            "alarms": len(r.get("alarms") or []),
        })
    return out


def fmt(v, width, digits=4):
    if isinstance(v, (int, float)):
        return f"{v:{width}.{digits}f}"
    return " " * (width - 1) + "-"


def main() -> int:
    pats = sys.argv[1:] or ["runs"]
    runs: list[Path] = []
    for pat in pats:
        p = Path(pat)
        if not p.is_absolute():
            p = ROOT / pat
        if p.is_dir() and (p / "log.jsonl").exists():
            runs.append(p)
        elif p.is_dir():                      # a directory of runs, e.g. runs/v2-ab
            runs.extend(sorted(q for q in p.iterdir() if (q / "log.jsonl").exists()))
        else:
            runs.extend(sorted(q for q in ROOT.glob(pat) if (q / "log.jsonl").exists()))
    if not runs:
        print("no runs found")
        return 1

    for run in runs:
        rows = load(run)
        print(f"\n{run.relative_to(ROOT)}")
        if not rows:
            print("  no evals yet")
            continue
        print("  " + " ".join(f"{c:>9}" for c in COLS))
        for r in rows:
            print("  " + " ".join([
                f"{r['step']:>9d}",
                fmt(r["bpb_fw"], 9),
                fmt(r["loop"], 9),
                fmt(r["gshare%"], 9, 3),
                fmt(r["s1cos"], 9, 3),
                fmt(r["p1std"], 9, 3),
                fmt(r["recall1k"], 9, 3),
                f"{r['alarms']:>9d}",
            ]))
        print("  loop = clean gate-zero ablation (negative = the inner stack helps);")
        print("  gshare% = the inner net's share of the gradient against stage 0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())