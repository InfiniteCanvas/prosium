#!/usr/bin/env python3
"""Where does the stage-1 router's boundary signal die?

The stage-1 router sits on the threshold: p clustered at 0.497 +/- 0.017 with 99.9%
of positions within +/-0.05 of the cut, in the healthy checkpoint as well as the
collapsed one. A router needs its input's *adjacent representations* to be more
similar than non-adjacent ones. This walks the pipeline and measures the adjacent
cosine at each stage, to find the point where that structure is lost.

    h   = stage-0 encoder output      (stage-0 router's input)
    z   = stage-0 chunks              (stage-1 encoder's input)
    h1  = stage-1 encoder output      (stage-1 router's input)
    z1  = stage-1 chunks              (inner net's input)

Usage:
    uv run python experiments/train/probe_locality.py --ckpt runs/v5-gdn-4k/ckpt_0060000.pt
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


def adj_cos(v: torch.Tensor) -> dict:
    """Cosine between adjacent positions, and between positions 8 apart."""
    x = v.float()
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    def cos_at(shift):
        a, b = x[:, :-shift], x[:, shift:]
        return (a * b).sum(-1).flatten()
    c1 = cos_at(1)
    c8 = cos_at(8)
    return {
        "adj_mean": float(c1.mean()), "adj_std": float(c1.std()),
        "adj_p05": float(c1.quantile(0.05)), "adj_p50": float(c1.median()),
        "adj_p95": float(c1.quantile(0.95)),
        "gap8_mean": float(c8.mean()), "gap8_std": float(c8.std()),
        "locality_excess": float(c1.mean() - c8.mean()),
    }


def load_windows(cache_dir: Path, n: int, block: int, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    outs = []
    for name in ("fineweb_13750mb.eval.npy", "gutenberg_13750mb.eval.npy"):
        ev = np.load(cache_dir / name, mmap_mode="r")
        for _ in range(n // 2):
            s = int(rng.integers(0, max(1, len(ev) - block - 1)))
            outs.append(np.asarray(ev[s:s + block], dtype=np.int64))
    return torch.from_numpy(np.stack(outs))


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--block", type=int, default=4096)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "runs/audit/router-diag/locality.json"))
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    x = load_windows(Path(args.cache_dir), args.windows, args.block).to(device)
    report = {}
    for ck_path in args.ckpt:
        ck_path = Path(ck_path)
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model = HNetV5ByteLM(HNetV5Config(**ck["hcfg"]))
        model.load_state_dict(ck["model"])
        model = model.to(device).eval()

        s0 = model.stage0
        s1 = s0.child
        xin = model.tok_emb(x)
        h = s0.pad(xin)
        for blk in s0.enc:
            h = blk(h)
        h = s0.enc_norm(h)
        p0, b0 = s0.router(h)
        z, idx0, _ = model_chunk(s0, h, b0)
        h1 = s1.pad(z)
        for blk in s1.enc:
            h1 = blk(h1)
        h1 = s1.enc_norm(h1)
        p1, b1 = s1.router(h1)
        z1, idx1, _ = model_chunk(s1, h1, b1)

        entry = {
            "step": int(ck["step"]),
            "s0_enc_out(h)": adj_cos(h),
            "s0_chunks(z)": adj_cos(z),
            "s1_enc_out(h1)": adj_cos(h1),
            "s1_chunks(z1)": adj_cos(z1) if z1.shape[1] > 2 else None,
            "s0_router_p": {"mean": float(p0.float().mean()), "std": float(p0.float().std())},
            "s1_router_p": {"mean": float(p1.float().mean()), "std": float(p1.float().std())},
        }
        report[ck_path.name] = entry
        print(f"\n=== {ck_path.name} (step {entry['step']})")
        for k in ("s0_enc_out(h)", "s0_chunks(z)", "s1_enc_out(h1)", "s1_chunks(z1)"):
            v = entry[k]
            if v is None:
                continue
            print(f"  {k:16} adj_cos {v['adj_mean']:+.4f} +/- {v['adj_std']:.4f}   "
                  f"gap8 {v['gap8_mean']:+.4f}   locality_excess {v['locality_excess']:+.4f}")
        print(f"  s0 router p: mean {entry['s0_router_p']['mean']:.4f} std {entry['s0_router_p']['std']:.4f}")
        print(f"  s1 router p: mean {entry['s1_router_p']['mean']:.4f} std {entry['s1_router_p']['std']:.4f}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")
    return 0


def model_chunk(stage, h, b):
    from hnet_v5 import chunk_fast
    return chunk_fast(h, b)


if __name__ == "__main__":
    raise SystemExit(main())
