"""Compare two training runs at MATCHED BYTES SEEN.

The two runs in this project have different per-step sizes, so their step numbers are not
comparable: at step N the dense baseline has seen twice the data the H-Net has. Everything
here is keyed on bytes seen, which is the quantity the schedules were matched on.

    uv run python experiments/train/compare_runs.py \
        --a runs/hnet2-v2 --b runs/baseline-matched --bytes-per-step-a 32768 --bytes-per-step-b 65536

Read-only: parses the EVAL lines out of each run's log file.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

EVAL = re.compile(r"EVAL step (\d+) heldout_bpb=([0-9.]+)")


def evals(run_dir: str) -> dict[int, float]:
    """step -> heldout bpb, from the run's log file."""
    log = Path(run_dir) / "log.jsonl"
    if not log.exists():
        log = Path(run_dir).with_suffix(".log")
    out: dict[int, float] = {}
    for line in Path(log).read_text().splitlines():
        m = EVAL.search(line)
        if m:
            out[int(m.group(1))] = float(m.group(2))
    if not out:  # fall back to the jsonl if the log has no EVAL lines
        for line in log.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "heldout_bpb" in r:
                out[r["step"]] = r["heldout_bpb"]
    return out


def at_bytes(ev: dict[int, float], bps: int, target_bytes: int):
    """Closest eval point to a byte count."""
    if not ev:
        return None
    step = min(ev, key=lambda s: abs(s * bps - target_bytes))
    return step * bps, ev[step]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="run dir for model A")
    ap.add_argument("--b", required=True, help="run dir for model B")
    ap.add_argument("--bytes-per-step-a", type=int, required=True)
    ap.add_argument("--bytes-per-step-b", type=int, required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    args = ap.parse_args()

    ea, eb = evals(args.a), evals(args.b)
    print(f"{args.label_a}: {len(ea)} evals, {args.bytes_per_step_a} B/step")
    print(f"{args.label_b}: {len(eb)} evals, {args.bytes_per_step_b} B/step")
    if not ea or not eb:
        print("no evals parsed")
        return

    max_bytes = min(max(s * args.bytes_per_step_a for s in ea),
                    max(s * args.bytes_per_step_b for s in eb))
    print(f"\n{'bytes seen':>13}  {args.label_a:>10}  {args.label_b:>10}   delta")
    step = max_bytes // 16
    while step <= max_bytes:
        ra = at_bytes(ea, args.bytes_per_step_a, step)
        rb = at_bytes(eb, args.bytes_per_step_b, step)
        if ra and rb:
            d = rb[1] - ra[1]
            print(f"{step/1e9:10.3f} GB  {ra[1]:10.4f}  {rb[1]:10.4f}   {d:+.4f}")
        step += max_bytes // 16


if __name__ == "__main__":
    main()
