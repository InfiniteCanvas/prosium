#!/usr/bin/env python3
"""How much does each loop pass actually change the residual stream?

The inner net's pass is

    h_in = loop_norm(m) + loop_pos[r]
    out  = blocks(h_in)
    m    = m + gate[r] * (out - h_in)

With layer_scale 0.1 on every block's residual branches and the depth scaling in
HNetV5ByteLM._init_weights, each block's written output is small, so `out` can sit very
close to `h_in` and the pass becomes a near-identity. If `m` barely moves, then
dechunk(m) is close to dechunk(pad(z)) - the chunk vectors themselves - and the inner
net's output ends up aligned with the encoder state it was supposed to improve on. That
is what the stage-1 dechunk showed on the f4 checkpoint: cos(inner, residual) = 0.78
with the inner net holding 0.03% of stage0's gradient.

This measures, per pass, the size of the gate term against the stream it is added to.

Usage:
    uv run python experiments/train/probe_loop_step.py runs/v5-arms/f4-loop12-gate1/ckpt_0000600.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))

from hnet_v5 import HNetV5ByteLM, HNetV5Config  # noqa: E402


def build_cfg(ck) -> HNetV5Config:
    cfg = HNetV5Config()
    for k, v in ck["hcfg"].items():
        if hasattr(cfg, k):
            if isinstance(getattr(cfg, k), tuple) and isinstance(v, list):
                v = tuple(v)
            setattr(cfg, k, v)
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--block", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = args.device if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()

    rng = np.random.default_rng(3)
    ev = np.load(Path(args.cache_dir) / "fineweb_13750mb.eval.npy", mmap_mode="r")
    starts = [int(rng.integers(0, len(ev) - args.block - 1)) for _ in range(args.batch)]
    x = torch.from_numpy(np.stack([np.asarray(ev[s:s + args.block], dtype=np.int64)
                                   for s in starts])).to(dev)

    inner = model.stage0.child.child

    # replicate InnerLoopedNet.forward with per-pass instrumentation
    with torch.no_grad():
        emb = model.tok_emb(x)
        s0, s1 = model.stage0, model.stage0.child
        h = s0.pad(emb.float())
        for blk in s0.enc:
            h = blk(h)
        h = s0.enc_norm(h)
        p, b = s0.router(h)
        from hnet_v5 import chunk_fast, dechunk
        z, idx, _ = chunk_fast(h, b)
        # stage1's encoder on the chunked input, to give the inner net its real input
        z1 = s1.pad(z.float())
        for blk in s1.enc:
            z1 = blk(z1)
        if s1.enc_center is not None:
            z1 = z1 - s1.enc_center.to(z1.dtype)
        z1 = s1.enc_norm(z1)
        p1, b1 = s1.router(z1)
        zc, idx1, _ = chunk_fast(z1, b1)

        m = inner.pad(zc)
        m0 = m.clone()
        print(f"inner input   |pad(zc)| = {m.norm(dim=-1).mean():.4f}")
        for r in range(inner.gate.shape[0]):
            h_in = inner.loop_norm(m) + inner.loop_pos[r]
            out = h_in
            for blk in inner.blocks:
                out = blk(out)
            delta = inner.gate[r].unsqueeze(0).unsqueeze(0) * (out - h_in)
            step = delta.norm(dim=-1).mean()
            print(f"  pass {r}: |gate*(out-h_in)| = {step:9.4f}   "
                  f"|m| before = {m.norm(dim=-1).mean():9.4f}   "
                  f"step/|m| = {step / m.norm(dim=-1).mean():8.5f}   "
                  f"cos(out, h_in) = {torch.nn.functional.cosine_similarity(out, h_in, dim=-1).mean():7.4f}")
            m = m + delta
        moved = (m - m0).norm(dim=-1).mean()
        print(f"\nloop moved the stream by {moved:.4f} against |m0| {m0.norm(dim=-1).mean():.4f} "
              f"({moved / m0.norm(dim=-1).mean() * 100:.1f}%)")
        print(f"gate values: {inner.gate.mean(dim=1).tolist()}")
        print(f"layer_scale (mean over blocks): "
              f"{torch.stack([blk.ls_attn.float().mean() if hasattr(blk,'ls_attn') else torch.tensor(0.) for blk in inner.blocks]).mean().item():.5f}"
              if hasattr(inner.blocks[0], "ls_attn") else "layer_scale: not a separate parameter")
        for i, blk in enumerate(inner.blocks[:3]):
            for name, mod in [("attn.out", getattr(blk.attn, "o_proj", None)),
                              ("ffn.w2", blk.ffn.w2)]:
                if mod is not None and hasattr(mod, "weight"):
                    print(f"  blk{i} {name:9} |W| = {mod.weight.float().norm():.4f}  "
                          f"std = {mod.weight.float().std():.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())