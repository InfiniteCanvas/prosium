#!/usr/bin/env python3
"""Install a tied router into a checkpoint, without retraining.

The 4 KB run's stage-1 router converged to mutually orthogonal projections (measured
cos +0.0068 +/- 0.0055 on an input whose own adjacent cosine is +0.776 +/- 0.630), so
its probability was a constant (std 0.0028) and the hard boundary decision was a coin
flip on a ~0.003 bias. This script replaces the stage-1 router's q/k with a single
projection initialised to the identity, which makes p a readable function of the input
again, and writes a checkpoint that train_v5.py can resume from with --router-tie.

The outer (stage-0) router is left alone: it is healthy (keep0 0.219 = 1/4.57) and
tying it would change the stage-0 compression ratio.

Usage:
    uv run python experiments/train/tie_router.py \
        --ckpt runs/v5-gdn-4k/ckpt_0069570.pt \
        --out runs/v5-gdn-4k-tie/ckpt_0069570_tied.pt
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "train"))

from hnet_v5 import HNetV5ByteLM, HNetV5Config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="middle", choices=["middle", "outer", "both"])
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hcfg = dict(ck["hcfg"])
    hcfg["router_tie_middle"] = args.stage in ("middle", "both")
    hcfg["router_tie_outer"] = args.stage in ("outer", "both")

    cfg = HNetV5Config(**hcfg)
    model = HNetV5ByteLM(cfg)
    state = {k: v for k, v in ck["model"].items()}
    d = cfg.d_middle
    eye = torch.eye(d)
    if hcfg["router_tie_middle"]:
        state["stage0.child.router.proj.weight"] = eye.clone()
        for k in ("stage0.child.router.q.weight", "stage0.child.router.k.weight"):
            state.pop(k, None)
    if hcfg["router_tie_outer"]:
        state["stage0.router.proj.weight"] = torch.eye(cfg.d_outer).clone()
        for k in ("stage0.router.q.weight", "stage0.router.k.weight"):
            state.pop(k, None)

    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if "router" not in m]
    unexpected = [u for u in unexpected if "router" not in u]
    if missing or unexpected:
        print(f"WARNING missing={missing} unexpected={unexpected}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "step": ck["step"], "hcfg": hcfg,
                "arch": "hnet_v8", "args": ck.get("args", {}),
                "surgery": {"tied_router": args.stage, "from": str(args.ckpt)}}, out)
    print(f"wrote {out} (step {ck['step']}, tied router: {args.stage})")
    print("resume with:  --resume {} --router-tie".format(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
