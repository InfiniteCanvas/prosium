#!/usr/bin/env python3
"""Run the mastery ladder: train a rung, gate it, advance only if it clears.

The gate is the whole point. A stage is "learned" when, on held-out seeds it has never seen,
the model gets >= 99% exact with the interval's lower bound above 97%, and agrees with itself
on two presentations that are equal by construction. Anything weaker is satisfiable by
memorisation, which is the failure mode this project spent a week failing to detect.

Rules baked in, each for a reason:

- **Advance only on a pass.** A failed stage is retried once with a fresh data seed, then the
  ladder stops. It does not lower the bar and it does not skip ahead; a stalled rung is the
  most informative result the ladder can produce.
- **Re-gate every earlier rung at every stage.** A later stage can erase an earlier one
  (catastrophic forgetting), and the point of a ladder is that the rungs stay climbed.
- **Rehearsal.** Each stage trains on 15% documents from earlier stages by default, which is
  the mitigation; the re-gate is the check.

Usage (launch under systemd-run so it survives the shell):
    systemd-run --user --unit=prosium-ladder --collect bash -c \
      '.venv/bin/python experiments/train/ladder.py --out runs/ladder --steps-per-stage 2000'

The driver runs each stage as a child process and gates its final checkpoint. It is expected
to take hours; it writes runs/ladder/ladder.json after every stage so a partial run is still
interpretable.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))

from curriculum import STAGES, gate, passed  # noqa: E402


def last_ckpt(run_dir: Path) -> Path | None:
    cks = sorted(run_dir.glob("ckpt_*.pt"))
    return cks[-1] if cks else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/ladder")
    ap.add_argument("--steps-per-stage", type=int, default=2000)
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--start-stage", type=int, default=0)
    ap.add_argument("--gate-n", type=int, default=800)
    ap.add_argument("--rehearsal", type=float, default=0.15)
    ap.add_argument("--d", type=int, default=160, help="d_outer")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    record = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "stages": []}
    record_path = out / "ladder.json"

    def flush():
        record_path.write_text(json.dumps(record, indent=2))

    for stage in STAGES[args.start_stage:]:
        attempt = 0
        cleared = False
        while attempt < args.max_attempts and not cleared:
            run_dir = out / f"stage{stage.idx}-a{attempt}"
            print(f"\n=== stage {stage.idx} {stage.name} (attempt {attempt}) -> {run_dir}",
                  flush=True)
            cmd = [
                str(ROOT / ".venv/bin/python"), "-u",
                str(ROOT / "experiments/train/train_v5.py"),
                "--out", str(run_dir),
                "--steps", str(args.steps_per_stage),
                "--d-outer", str(args.d),
                "--d-middle", str(int(args.d * 1.8)),
                "--d-inner", str(int(args.d * 3.0)),
                "--outer-layers", "4", "--middle-layers", "5", "--decoder-layers", "4",
                "--inner-layers", "4", "--inner-pattern", "GGGA", "--inner-loops", "12",
                "--inner-pre-blocks", "1", "--inner-post-blocks", "1",
                "--inner-frame-pattern", "GGGA", "--mixer-kind", "gdn",
                "--mixer-pattern", "GGGA", "--window-stage1", "4", "--layer-scale-init", "0.1",
                "--ratio-loss-weight", "0.03", "--inner-gate-init", "1.0", "--router-tie",
                "--middle-residual-off", "--inner-orthogonal-write", "--inner-write-norm",
                "--chunk-rate-weight", "0.1", "--chunk-rate-stages", "1",
                "--stage1-downsample", "8.0", "--batch-size", "4", "--grad-accum", "4",
                "--block-size", "2048", "--flex-attention",
                "--fineweb-bytes", "0", "--gutenberg-bytes", "0", "--code-bytes", "0",
                "--math-bytes", "0", "--synth-bytes", "2000000000", "--allow-small-corpus",
                "--curriculum-stage", str(stage.idx),
                "--curriculum-rehearsal", str(args.rehearsal),
                "--lr", "3e-4", "--warmup-frac", "0.05", "--decay-frac", "0.2",
                "--eval-every", "200", "--eval-batches", "8", "--entity-every", "0",
                "--samples-every", "0", "--ckpt-every", str(max(args.steps_per_stage // 2, 100)),
                "--ckpt-keep", "2", "--log-every", "50", "--seed", str(1337 + attempt),
            ]
            if args.dry_run:
                print(" ".join(cmd))
                return 0
            t0 = time.time()
            r = subprocess.run(cmd, cwd=ROOT)
            if r.returncode != 0:
                print(f"training failed rc={r.returncode}; stopping the ladder", flush=True)
                record["error"] = f"train rc={r.returncode} at stage {stage.idx}"
                flush()
                return 1
            print(f"trained in {time.time()-t0:.0f}s", flush=True)

            ck = last_ckpt(run_dir)
            if ck is None:
                record["error"] = f"no checkpoint at stage {stage.idx}"
                flush()
                return 1

            # gate this stage AND every earlier one, to catch forgetting
            results = _gate_all(ck, stage.idx, args)
            ok, why = passed(results[-1])
            print(f"stage {stage.idx} gate: {why}", flush=True)
            record["stages"].append({
                "stage": stage.idx, "name": stage.name, "attempt": attempt,
                "run_dir": str(run_dir), "checkpoint": str(ck),
                "gates": results, "cleared": ok, "reason": why,
            })
            flush()
            cleared = ok
            attempt += 1

        if not cleared:
            print(f"\nSTALLED at stage {stage.idx} after {args.max_attempts} attempts. "
                  f"Stopping the ladder - this is a result, not a failure.", flush=True)
            record["stalled_at"] = stage.idx
            flush()
            return 2

    print("\nladder complete: every stage cleared", flush=True)
    record["completed"] = True
    flush()
    return 0


def _gate_all(ckpt: Path, upto: int, args) -> list[dict]:
    """Gate the checkpoint on every stage from 0..upto, so forgetting is visible."""
    import torch
    from hnet_v5 import HNetV5ByteLM
    from probe_cot_pair import build_cfg

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(args.device)
    model.load_state_dict(ck["model"], strict=False)
    out = []
    for st in STAGES[: upto + 1]:
        r = gate(model, st, n=args.gate_n, device=args.device)
        r["passed"], r["reason"] = passed(r)
        out.append(r)
        inv = r["invariance_accuracy"]
        print(f"   gate stage {st.idx} {st.name:18} {r['correct']}/{r['n']} "
              f"= {r['accuracy']:.1%} (CI {r['wilson_lo']:.1%}-{r['wilson_hi']:.1%}) "
              f"inv {'n/a' if inv is None else f'{inv:.0%}'} -> {r['reason']}", flush=True)
    return out


if __name__ == "__main__":
    raise SystemExit(main())