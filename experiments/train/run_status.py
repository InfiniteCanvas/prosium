#!/usr/bin/env python3
"""One-screen status for a training run: progress, rate, ETA, and the alarm/instrument curve.

Usage:
    uv run python experiments/train/run_status.py runs/v5-long-orth
    uv run python experiments/train/run_status.py            # newest run under runs/
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def newest_run() -> Path:
    cands = [p for p in (ROOT / "runs").iterdir()
             if p.is_dir() and (p / "log.jsonl").exists()]
    return max(cands, key=lambda p: (p / "log.jsonl").stat().st_mtime)


def main() -> int:
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    run = (ROOT / arg) if arg else newest_run()
    log = run / "log.jsonl"
    if not log.exists():
        print(f"no log.jsonl in {run}")
        return 1

    rows = [json.loads(line) for line in log.open() if line.strip()]
    cfg = json.loads((run / "config.json").read_text())
    args = cfg.get("args", {})
    per_step = ((args.get("batch_size") or 1) * (args.get("grad_accum") or 1)
                * (args.get("block_size") or 1))
    total = args.get("steps")
    if not total and args.get("target_bytes"):
        total = int(args["target_bytes"] // per_step)

    steps = [r["step"] for r in rows]
    last = rows[-1]

    # wall clock from the log file's mtime against the first row's insertion is not
    # available, so use the trainer's own bytes_per_s on the most recent row
    bps = last.get("bytes_per_s") or 0.0
    done = last["step"] + 1
    if total and bps:
        remaining_bytes = (total - done) * per_step
        eta_h = remaining_bytes / bps / 3600
        eta = f"{eta_h:.1f} h ({eta_h / 24:.1f} d)"
    else:
        eta = "?"

    active = subprocess.run(["systemctl", "--user", "is-active", "prosium-v5-fixed.service"],
                            capture_output=True, text=True).stdout.strip()

    print(f"run      {run.relative_to(ROOT)}")
    print(f"unit     {active}")
    print(f"progress {done:,} / {total:,} steps ({done / max(total, 1) * 100:.1f}%)"
          if total else f"progress {done:,} steps")
    print(f"rate     {bps / 1000:.1f} KB/s      ETA {eta}")
    print(f"batch    {args.get('batch_size')}x{args.get('grad_accum')}x"
          f"{args.get('block_size')} bytes per step")

    evals = [r for r in rows if "inner_ablation_bpb_delta" in r]
    if evals:
        print()
        print(f"{'step':>7} {'bpb_fw':>8} {'bpb_gu':>8} {'abl':>9} {'compute':>9} "
              f"{'loop':>9} {'s1cos':>7} {'p1std':>6} {'recall1k':>9} alarms")
        for r in evals:
            rep = r.get("rep") or {}
            rec1k = ((r.get("recall") or {}).get("1000") or {}).get("margin")

            def f(v, w=8, d=4):
                return f"{v:{w}.{d}f}" if isinstance(v, (int, float)) else " " * (w - 1) + "-"

            print(f"{r['step']:>7} {f(r.get('heldout_fineweb_bpb'))} "
                  f"{f(r.get('heldout_gutenberg_bpb'))} "
                  f"{f(r.get('inner_ablation_bpb_delta'), 9)} "
                  f"{f(r.get('inner_compute_delta'), 9)} "
                  f"{f(r.get('inner_gate_zero_delta'), 9)} "
                  f"{f(rep.get('stage1_cos_mean'), 7, 3)} "
                  f"{f(rep.get('p1_std'), 6, 3)} {f(rec1k, 9, 3)} "
                  f"{len(r.get('alarms') or [])}")
        print()
        print("  abl/compute/loop: negative = the inner stack helps. loop is the clean one")
        print("  (per-pass gates zeroed, so the path keeps its shape and scale).")
        alarms = [a for r in evals for a in (r.get("alarms") or [])]
        if alarms:
            print()
            for a in dict.fromkeys(alarms):
                print(f"  ALARM  {a}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())