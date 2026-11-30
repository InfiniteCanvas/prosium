#!/usr/bin/env python3
"""Where does loop depth pay? Average LM loss against a long-range recall task.

Everything measured so far says the loop's contribution to average byte-level loss decays to
zero as the model matures. That does not settle whether the depth is useful for the cases
that need it. Average LM loss is dominated by local prediction, which one pass handles; a
name mentioned 2 KB ago is not local.

This runs the pass-count ablation separately on two objectives, on the same sequences:

  lm     - the usual next-byte cross-entropy over the whole sequence
  recall - only the bytes of the fact being recalled, after a prompt that mentions it d
           bytes earlier

If depth is doing real work it should show up as a larger pass-count gain on `recall` than
on `lm`. If both are flat, the model genuinely does not use its loop depth on anything.

Usage:
    uv run python experiments/train/probe_pass_curve_task.py runs/v1-long*/ckpt_0005000.pt
    ... --distances 200,500,1000,2000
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
from probes_v5 import FACTS  # noqa: E402

UNIFORM = float(np.log(256))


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
    ap.add_argument("--distances", default="200,500,1000,2000")
    ap.add_argument("--docs", type=int, default=6)
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = args.device if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    inner = model.stage0.child.child
    n_passes = inner.gate.shape[0]
    saved = inner.gate.detach().clone()

    ev = np.load(Path(args.cache_dir) / "gutenberg_13750mb.eval.npy", mmap_mode="r")
    filler = bytes(np.asarray(ev[:8000], dtype=np.uint8).tolist())

    def losses_for(prompt: bytes, fact: bytes):
        """(whole-sequence lm loss, per-byte loss on the recalled fact)."""
        ids = torch.tensor([list(prompt)], dtype=torch.long, device=dev)
        with torch.no_grad():
            logits, _ = model(ids)
        lp = F.log_softmax(logits[0, :-1].float(), -1)
        tgt = ids[0, 1:]
        lm = float(F.nll_loss(lp, tgt))
        pos = prompt.rfind(fact)
        if pos < 0:
            return lm, float("nan")
        vals = [-lp[pos + j - 1, prompt[pos + j]].item() for j in range(1, len(fact))]
        return lm, float(np.mean(vals))

    print(f"checkpoint {args.ckpt} step {ck.get('step')}")
    print(f"{'distance':>9} {'objective':>9} " +
          " ".join(f"{'n'+str(n):>9}" for n in range(1, n_passes + 1)) + "   gain(1->R)")
    for d in [int(x) for x in args.distances.split(",")]:
        if len(filler) < d + 64:
            continue
        for objective in ("lm", "recall"):
            per_pass = []
            for n in range(1, n_passes + 1):
                with torch.no_grad():
                    inner.gate.zero_()
                    inner.gate[:n].copy_(saved[:n])
                vals = []
                for fact in FACTS[: args.docs]:
                    f = fact.encode() if isinstance(fact, str) else fact
                    fill = filler[:d]
                    prompt = (b"Remember this name: " + f + b".\n\n" + fill
                              + b"\n\nThe name was " + f)
                    lm, rec = losses_for(prompt, f)
                    vals.append(lm if objective == "lm" else rec)
                per_pass.append(float(np.mean(vals)))
            gain = per_pass[-1] - per_pass[0]
            print(f"{d:>9} {objective:>9} " +
                  " ".join(f"{v:9.4f}" for v in per_pass) + f"   {gain:+.4f}")
        with torch.no_grad():
            inner.gate.copy_(saved)
    print()
    print("Negative gain = adding passes helps. Compare the gain on `recall` against `lm`:")
    print("if depth is useful for long-range retrieval it shows there and not in the average.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())