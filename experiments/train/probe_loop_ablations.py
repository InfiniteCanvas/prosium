#!/usr/bin/env python3
"""Three ways to ablate the loop, and which one is honest.

`inner_ablation_bpb_delta` zeroes the inner net's output. `inner_compute_delta` replaces
the inner net's output with its own input. Both feed the stage decoder an input it was
never trained on, so both conflate "the loop computes something" with "the decoder is
coupled to the loop's output distribution". On the long run at step 999 the second one
reports 6.31 nats, which is worse than uniform over 256 bytes (5.55 nats) - that cannot be
"the loop is worth 6.3 nats", it is the decoder receiving garbage.

The clean version: zero the per-pass gates. Then `m` never changes from `pad(z)`, the loop
contributes nothing, and the output still goes through the same out_norm at the same width
and scale, so the decoder sees an input of the right shape. That isolates the loop's
computation with nothing else disturbed.

This prints all three on one checkpoint.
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

UNIFORM_NATS = float(np.log(256))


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
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = args.device if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    inner = model.stage0.child.child

    rng = np.random.default_rng(5)
    ev = np.load(Path(args.cache_dir) / "fineweb_13750mb.eval.npy", mmap_mode="r")
    starts = [int(rng.integers(0, len(ev) - args.block - 1)) for _ in range(args.batch)]
    x = torch.from_numpy(np.stack([np.asarray(ev[s:s + args.block], dtype=np.int64)
                                   for s in starts])).to(dev)

    def loss() -> float:
        with torch.no_grad():
            lg, _ = model(x)
        return float(F.cross_entropy(lg[:, :-1].reshape(-1, 256).float(),
                                     x[:, 1:].reshape(-1)))

    full = loss()

    # 1. output zeroed: the path is gone
    class _Zero(torch.nn.Module):
        def forward(self, t):
            return torch.zeros_like(t)

    orig = inner.out_norm
    inner.out_norm = _Zero()
    zeroed = loss()
    inner.out_norm = orig

    # 2. output := its own input: the path stays, the loop's passes go
    hook = inner.register_forward_hook(lambda _m, inp, _o: inp[0])
    replaced = loss()
    hook.remove()

    # 3. gates zeroed: m stays at pad(z), same out_norm, same width, same scale
    saved = inner.gate.detach().clone()
    with torch.no_grad():
        inner.gate.zero_()
    gate0 = loss()
    with torch.no_grad():
        inner.gate.copy_(saved)

    # 4. gates zeroed AND each block's residual branch silenced, to be sure the loop
    #    really is inert in case 3
    print(f"checkpoint {args.ckpt} step {ck.get('step')}")
    print(f"  uniform over 256 bytes           {UNIFORM_NATS:9.4f} nats")
    print(f"  full forward                     {full:9.4f} nats")
    print(f"  inner output zeroed              {zeroed:9.4f}   delta {full - zeroed:+9.4f}")
    print(f"  inner output := its input        {replaced:9.4f}   delta {full - replaced:+9.4f}")
    print(f"  gates zeroed (clean)             {gate0:9.4f}   delta {full - gate0:+9.4f}")
    print()
    print("Negative delta = the loop helps. A delta that pushes the loss past "
          f"{UNIFORM_NATS:.2f} nats means the ablation broke the decoder rather than "
          "removed computation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())