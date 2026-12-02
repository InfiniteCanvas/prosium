#!/usr/bin/env python3
"""Review item A2: does the gate result survive deleting everything above stage 0?

The external review's central claim is that the chunked hierarchy (stage 1 + the loop) is
discarded by the stage-0 decoder, so the v8 accuracy numbers are statements about an eight-block
byte transformer rather than about the hierarchy. The loss ablation says so (`abl` ~ 0 from step
399), but a loss ablation is not an accuracy measurement.

This runs the *gate* — the same instrument that produced 99.5% / 100% / 97.1% — with the inner
net's output replaced by zeros. With `middle_residual_off`, that removes every route for
stage-1 information to reach the stage-0 decoder, so what is left is stage 0 alone.

    ours     = gate(model)
    abl      = gate(model with inner output zeroed)

If they match, the hierarchy contributed nothing to the number and the claim is confirmed in
accuracy terms. If `abl` collapses, the loss ablation was misleading.

Usage:
    .venv/bin/python experiments/train/probe_hierarchy_ablation.py \
        runs/ladder2/stage2-a1/ckpt_0002000.pt --stage 2 --n 800 \
        --out runs/ladder2/gate_stage2_no_hierarchy.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from curriculum import STAGES, gate  # noqa: E402
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--legacy-router", action="store_true",
                    help="run stage 0's untied router in the pre-2026-12-01 index order, "
                         "cos(q_{t-1}, k_t), which is what the ladder2 checkpoints trained with "
                         "(review 4: they reproduce their logged keep0 only under it)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    if args.legacy_router:
        import types
        from probe_router_swap import legacy_forward
        r0 = model.stage0.router
        assert not r0.tie, "legacy order only differs for an untied router"
        r0.forward = types.MethodType(legacy_forward, r0)
        print("  stage-0 router: LEGACY index order cos(q_{t-1}, k_t)")
    stage = STAGES[args.stage]
    print(f"checkpoint {args.ckpt} step {ck.get('step')}  gate stage {stage.idx} "
          f"{stage.name}  n={args.n}\n")

    full = gate(model, stage, n=args.n, device=dev)
    print(f"  full model      : {full['correct']:3d}/{full['n']} = {full['accuracy']:.3f} "
          f"(CI {full['wilson_lo']:.3f}-{full['wilson_hi']:.3f})")

    inner = model.stage0.child.child
    hook = inner.register_forward_hook(
        lambda _m, _inp, out: torch.zeros_like(out))
    try:
        ablated = gate(model, stage, n=args.n, device=dev)
    finally:
        hook.remove()
    print(f"  stage 0 alone   : {ablated['correct']:3d}/{ablated['n']} = "
          f"{ablated['accuracy']:.3f} (CI {ablated['wilson_lo']:.3f}-"
          f"{ablated['wilson_hi']:.3f})")

    drop = full["accuracy"] - ablated["accuracy"]
    print(f"\n  accuracy lost by deleting everything above stage 0: {drop:+.3f}")
    print("  (a loss ablation said ~0 nats; this is the same question in accuracy terms)")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"ckpt": str(args.ckpt), "stage": args.stage,
             "legacy_router": bool(args.legacy_router), "n": args.n,
             "full": {k: full[k] for k in ("correct", "n", "accuracy", "wilson_lo", "wilson_hi")},
             "stage0_only": {k: ablated[k] for k in ("correct", "n", "accuracy",
                                                     "wilson_lo", "wilson_hi")},
             "accuracy_drop": drop}, indent=1) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())