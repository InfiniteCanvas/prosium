#!/usr/bin/env python3
"""What is the stage-1 router actually doing, and does the inner stack matter?

Forward-only, no gradients. For a checkpoint (healthy regime vs collapsed regime):

  1. the router's probability distribution at each stage (mean, percentiles, how much
     of it is saturated vs clustered around the 0.5 threshold)
  2. the keep rate and inner-token count
  3. held-out bpb with the inner stack's contribution intact, and with it ablated
     (its output forced to zero, so only the residual skip carries the signal)

Usage:
    uv run python experiments/train/probe_router.py --ckpt runs/v5-gdn-4k/ckpt_0060000.pt \
        --ckpt runs/v5-gdn-4k/ckpt_0069570.pt --windows 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "train"))

from hnet_v5 import HNetV5ByteLM, HNetV5Config  # noqa: E402
from train_v5 import build_config  # noqa: E402


def load_windows(cache_dir: Path, n: int, block: int, seed: int = 0) -> torch.Tensor:
    """Random windows from the held-out buffers (not the eval loader's sequential walk)."""
    rng = np.random.default_rng(seed)
    outs = []
    for name in ("fineweb_13750mb.eval.npy", "gutenberg_13750mb.eval.npy"):
        ev = np.load(cache_dir / name, mmap_mode="r")
        for _ in range(n // 2):
            s = int(rng.integers(0, max(1, len(ev) - block - 1)))
            outs.append(np.asarray(ev[s:s + block], dtype=np.int64))
    return torch.from_numpy(np.stack(outs))


def build_model(ckpt_path: Path, device: str) -> HNetV5ByteLM:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = HNetV5Config(**ck["hcfg"])
    model = HNetV5ByteLM(cfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


def router_stats(model, x):
    """p is stored on the model as router_ios = [(p0,b0),(p1,b1)]."""
    out = {}
    with torch.no_grad():
        model(x)
    for i, (p, b) in enumerate(model.router_ios):
        pf = p.float().flatten()
        out[f"stage{i}"] = {
            "p_mean": float(pf.mean()),
            "p_std": float(pf.std()),
            "p_p01": float(pf.quantile(0.01)),
            "p_p25": float(pf.quantile(0.25)),
            "p_med": float(pf.median()),
            "p_p75": float(pf.quantile(0.75)),
            "p_p99": float(pf.quantile(0.99)),
            "frac_saturated_lo": float((pf < 0.01).float().mean()),
            "frac_saturated_hi": float((pf > 0.99).float().mean()),
            "frac_at_threshold": float(((pf > 0.45) & (pf < 0.55)).float().mean()),
            "keep": float(b.float().mean()),
        }
    return out


class _ZeroOut(torch.nn.Module):
    """Replaces the inner net's output norm so the inner contribution is zero."""

    def forward(self, t):  # noqa: D102
        return torch.zeros_like(t)


@torch.no_grad()
def bpb(model, x, ablate_inner: bool) -> float:
    inner = model.stage0.child.child
    orig = None
    if ablate_inner:
        orig = inner.out_norm
        inner.out_norm = _ZeroOut()
    try:
        logits, _ = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1))
        return float(loss)
    finally:
        if ablate_inner:
            inner.out_norm = orig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--block", type=int, default=4096)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "runs/audit/router-diag/router-diag.json"))
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    x = load_windows(Path(args.cache_dir), args.windows, args.block).to(device)

    report = {"windows": args.windows, "block": args.block, "checkpoints": {}}
    for ck_path in args.ckpt:
        ck_path = Path(ck_path)
        model = build_model(ck_path, device)
        stats = router_stats(model, x)
        full = bpb(model, x, ablate_inner=False)
        abl = bpb(model, x, ablate_inner=True)
        n1 = int(model.stage0.child._last_ios[1].float().sum(1).mean().item())
        entry = {
            "step": int(torch.load(ck_path, map_location="cpu", weights_only=False)["step"]),
            "router": stats,
            "inner_tokens": n1,
            "bpb_inner_on": full,
            "bpb_inner_ablated": abl,
            "bpb_delta": full - abl,
            "bpb_delta_pct": (full - abl) / full * 100 if full else 0.0,
        }
        report["checkpoints"][ck_path.name] = entry
        print(f"\n=== {ck_path.name} (step {entry['step']})")
        for i, s in stats.items():
            print(f"  {i}: keep={s['keep']:.4f} p_mean={s['p_mean']:.4f} p_med={s['p_med']:.4f} "
                  f"p_std={s['p_std']:.4f} sat_lo={s['frac_saturated_lo']:.3f} "
                  f"sat_hi={s['frac_saturated_hi']:.3f} at_thr={s['frac_at_threshold']:.3f}")
        print(f"  inner tokens: {n1}")
        print(f"  bpb inner ON      : {full:.4f}")
        print(f"  bpb inner ABLATED : {abl:.4f}   (delta {entry['bpb_delta']:+.4f}, "
              f"{entry['bpb_delta_pct']:+.1f}%)")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
