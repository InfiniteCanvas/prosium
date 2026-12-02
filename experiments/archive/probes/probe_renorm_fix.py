#!/usr/bin/env python3
"""Test the fix for the starved inner gradient: keep the loop stream's norm bounded.

Measured on the f4 checkpoint (probe_loop_step.py): the inner loop's residual stream goes
18.3 -> 1640 -> 3411 -> 5184 -> 6951 across its four passes. Nothing constrains that norm
because both norms the loop uses are RMSNorm:

    h_in     = loop_norm(m) + loop_pos[r]     # scale-invariant in m
    returned = out_norm(m)[..., :d_parent]    # scale-invariant in m

So the norm is a null direction of the forward map - and the model is free to let it drift
up, which it did. The gradient is not scale-invariant: d(out_norm(m))/dm carries a factor
1/|m|, so with |m| ~ 7000 the inner blocks' gradient is attenuated ~250x against a
unit-norm stream. Measured inner gradient 0.0003 against stage0's 0.8285.

The test: renorm `m` after every pass. Every downstream use normalises anyway, so the
forward direction - and the loss - should be unchanged to within fp error, while the
gradient reaching the inner blocks should jump by orders of magnitude.

This script reports the loss and the inner gradient norm for both variants.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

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


def renorm_forward(self, z, renorm: bool):
    """InnerLoopedNet.forward with an optional per-pass renorm of the stream."""
    m = self.pad(z)
    for blk in self.pre_blocks:
        m = blk(m)
    for r in range(self.gate.shape[0]):
        h_in = self.loop_norm(m) + self.loop_pos[r]
        out = h_in
        for i, blk in enumerate(self.blocks):
            out = blk(out)
        m = m + self.gate[r].unsqueeze(0).unsqueeze(0) * (out - h_in)
        if renorm:
            # normalise without a learned weight: the two RMSNorms downstream are
            # scale-invariant, so this leaves the forward direction untouched
            m = torch.nn.functional.rms_norm(m, (m.shape[-1],))
    for blk in self.post_blocks:
        m = blk(m)
    return self.out_norm(m)[..., : self.d_parent]


def measure(model, x, renorm: bool):
    inner = model.stage0.child.child
    def forward(self, z):
        return renorm_forward(self, z, renorm)
    orig = type(inner).forward
    type(inner).forward = forward
    try:
        model.eval()
        with torch.no_grad():
            logits, _ = model(x)
            loss = float(F.cross_entropy(logits[:, :-1].reshape(-1, 256).float(),
                                         x[:, 1:].reshape(-1)))
        model.train()
        model.zero_grad(set_to_none=True)
        logits, _ = model(x)
        l = F.cross_entropy(logits[:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1))
        l.backward()
        gi = go = 0.0
        for p in inner.parameters():
            if p.grad is not None:
                gi += float(p.grad.detach().float().pow(2).sum())
        for p in model.stage0.parameters():
            if p.grad is not None:
                go += float(p.grad.detach().float().pow(2).sum())
        model.zero_grad(set_to_none=True)
        return loss, gi ** 0.5, go ** 0.5
    finally:
        type(inner).forward = orig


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

    rng = np.random.default_rng(11)
    ev = np.load(Path(args.cache_dir) / "fineweb_13750mb.eval.npy", mmap_mode="r")
    starts = [int(rng.integers(0, len(ev) - args.block - 1)) for _ in range(args.batch)]
    x = torch.from_numpy(np.stack([np.asarray(ev[s:s + args.block], dtype=np.int64)
                                   for s in starts])).to(dev)

    for renorm in (False, True):
        loss, gi, go = measure(model, x, renorm)
        label = "renorm each pass" if renorm else "as trained       "
        print(f"{label}  loss {loss:.6f}   inner grad {gi:.5f}   stage0 grad {go:.5f}   "
              f"inner share {gi / max(gi + go, 1e-12) * 100:6.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())