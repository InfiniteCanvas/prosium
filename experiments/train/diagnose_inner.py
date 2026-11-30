#!/usr/bin/env python3
"""Why is the inner stack's ablation delta zero? Measure the two terms that meet.

Stage.forward ends with

    y = dechunk(inner_out) + residual_proj(h)      # then the decoder blocks

and the ablation delta replaces the inner term with zero. If |dechunk(inner)| is small
next to |residual_proj(h)|, then removing it cannot move the loss no matter what the
inner blocks learn - the measurement would be reporting a scale mismatch, not whether
the loop is useful.

This prints, for each stage of a checkpoint:
  - the norm of the innermost stage's dechunked output against the residual it is added to
  - the ratio, per token, and the cosine between them
  - residual_proj's weight norm (it is zero-init at the start, so how far it has moved)
  - the gradient norm reaching the inner net against the outer stacks, in one step
  - three ablations: inner output zeroed, inner output replaced by its own input (the
    loop's *computation* removed but the path kept), and the whole inner net removed

Usage:
    uv run python experiments/train/diagnose_inner.py runs/v5-arms/f4-loop12-gate1/ckpt_0000600.pt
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


def build_cfg_from_ckpt(ck) -> HNetV5Config:
    h = ck["hcfg"]
    cfg = HNetV5Config()
    for k, v in h.items():
        if hasattr(cfg, k):
            if isinstance(getattr(cfg, k), tuple) and isinstance(v, list):
                v = tuple(v)
            setattr(cfg, k, v)
    return cfg


def batch(cache: Path, n: int, block: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    ev = np.load(cache / "fineweb_13750mb.eval.npy", mmap_mode="r")
    out = []
    for _ in range(n):
        s = int(rng.integers(0, len(ev) - block - 1))
        out.append(np.asarray(ev[s:s + block], dtype=np.int64))
    return torch.from_numpy(np.stack(out))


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
    cfg = build_cfg_from_ckpt(ck)
    model = HNetV5ByteLM(cfg).to(dev)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    print(f"loaded {args.ckpt}  step {ck.get('step')}  missing={len(missing)} "
          f"unexpected={len(unexpected)}")
    model.eval()

    s0, s1 = model.stage0, model.stage0.child
    inner = s1.child
    x = batch(Path(args.cache_dir), args.batch, args.block).to(dev)

    # ---- capture the two terms at each dechunk --------------------------------
    grabbed: dict[str, dict] = {}

    def hook_stage(name: str):
        def hook(_mod, _inp, _out):
            return None
        return hook

    # re-run the two stages' maths by hand so we can see both terms
    def two_terms(stage, h_in, key):
        h = stage.pad(h_in.float())
        for blk in stage.enc:
            h = blk(h)
        if stage.enc_center is not None:
            h = h - stage.enc_center.to(h.dtype)
        h = stage.enc_norm(h)
        p, b = stage.router(h)
        residual = stage.residual_of(h)
        if residual is None:                       # residual switched off on purpose
            residual = torch.zeros(h.shape[0], h.shape[1], stage.d,
                                   device=h.device, dtype=torch.float32)
        from hnet_v5 import chunk_fast, dechunk
        z, idx, _ = chunk_fast(h, b)
        out = stage.child(z)
        d = dechunk(out, idx, p, b)
        grabbed[key] = {
            "inner": d.float().norm(dim=-1),
            "residual": residual.norm(dim=-1),
            "cos": F.cosine_similarity(d.float().flatten(0, 1),
                                       residual.flatten(0, 1), dim=-1),
            "resproj": (0.0 if stage.residual_proj is None
                        else stage.residual_proj.weight.float().norm().item()),
            "init_resproj": (0 if stage.residual_proj is None
                             else stage.residual_proj.weight.numel()),
        }
        return d + residual, h

    with torch.no_grad():
        emb = model.tok_emb(x)
        # stage1 (middle) is fed by stage 0's decoder, but its own two terms are what
        # matter here; calling it on the embedding exercises the same shapes.
        y1, h1 = two_terms(s1, emb, "stage1")
        # stage0 (outer) wraps stage1
        y0, h0 = two_terms(s0, emb, "stage0")

    for key, g in grabbed.items():
        ri = g["inner"].mean().item()
        rr = g["residual"].mean().item()
        print(f"\n=== {key} dechunk")
        print(f"  |dechunk(inner)|      {ri:9.3f}")
        print(f"  |residual_proj(h)|    {rr:9.3f}")
        print(f"  inner / residual      {ri / max(rr, 1e-9):9.4f}")
        print(f"  cos(inner, residual)  {g['cos'].mean().item():9.4f}")
        print(f"  residual_proj |W|     {g['resproj']:9.4f}  "
              f"(zero-init at step 0; {g['init_resproj']} weights)")

    # ---- gradient split: inner vs outer ---------------------------------------
    model.train()
    logits, _ = model(x)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1))
    loss.backward()

    def gnorm(mod) -> float:
        tot = 0.0
        for p in mod.parameters():
            if p.grad is not None:
                tot += float(p.grad.detach().float().pow(2).sum())
        return tot ** 0.5

    gi, go = gnorm(inner), gnorm(s0)
    gi_s1 = gnorm(s1.enc)
    print(f"\n=== gradient norms (one step, {args.batch}x{args.block})")
    print(f"  inner net          {gi:10.4f}  ({gi / max(gi + go, 1e-9) * 100:5.1f}% of inner+stage0)")
    print(f"  stage0 (all)       {go:10.4f}")
    print(f"  stage1 encoder     {gi_s1:10.4f}")
    for i, blk in enumerate(inner.blocks):
        print(f"    inner blk {i:2d}      {gnorm(blk):10.4f}")

    # ---- three ablations ------------------------------------------------------
    model.eval()

    def loss_of() -> float:
        with torch.no_grad():
            lg, _ = model(x)
        return float(F.cross_entropy(lg[:, :-1].reshape(-1, 256).float(),
                                     x[:, 1:].reshape(-1)))

    base = loss_of()

    class _Zero(torch.nn.Module):
        def forward(self, t):
            return torch.zeros_like(t)

    class _Identity(torch.nn.Module):
        """Return the inner net's input, truncated to d_parent: path kept, loop removed."""
        def __init__(self, d_parent: int):
            super().__init__()
            self.d = d_parent

        def forward(self, t):
            return t[..., : self.d]

    orig = inner.out_norm
    inner.out_norm = _Zero()
    ablated = loss_of()
    inner.out_norm = orig
    # path kept, loop removed: hand the chunked input straight to the dechunk
    hook = inner.register_forward_hook(lambda _m, inp, _o: inp[0])
    identity = loss_of()
    hook.remove()
    full = loss_of()

    print(f"\n=== ablations on {args.batch}x{args.block} held-out bytes")
    print(f"  full forward                        {full:.6f} nats")
    print(f"  inner output zeroed                 {ablated:.6f}   delta {full - ablated:+.6f}")
    print(f"  inner output := its own input       {identity:.6f}   delta {full - identity:+.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())