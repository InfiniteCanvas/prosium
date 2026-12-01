#!/usr/bin/env python3
"""Does loop depth start paying on code and math, which we have never trained on?

The evidence so far: on prose the pass-count ablation is flat to within 1e-4, and it is
flat on long-range recall too. Those are both prose-shaped tasks. Code and mathematics are
where multi-step structure is dense, and the user's suggestion is that they need more
thought than prose.

The cheap version of that test needs no training at all: take the pretrained v1 checkpoint
and measure the pass curve on held-out prose, code and math. If depth is a generic
capability that prose simply fails to exercise, the curve should fall on code and math while
staying flat on prose.

Caveat, stated up front: the model has never seen code or math, so these are out of
distribution and a high loss is expected. What is being compared is the *shape* of the pass
curve, not the absolute loss. A flat curve everywhere means depth is not a generic capability
this model can call on, and adding data will need a training run to settle. A falling curve
on code or math means there is something to exploit and the data pull is worth doing.

Usage:
    uv run python experiments/train/probe_depth_by_corpus.py \
        runs/v1-long/ckpt_0009682.pt --code /tmp/c/code.json.gz --math /tmp/c/math.parquet
"""
from __future__ import annotations

import argparse
import gzip
import json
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


def text_from_code(path: Path, want: int) -> bytes:
    """Concatenate file contents until `want` bytes."""
    buf = bytearray()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="ignore") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            buf += rec.get("content", "").encode("utf-8", "ignore") + b"\n\n"
            if len(buf) >= want:
                break
    return bytes(buf[:want])


def text_from_parquet(path: Path, want: int, col: str = "text") -> bytes:
    import pyarrow.parquet as pq
    buf = bytearray()
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=256, columns=[col]):
        for txt in batch.column(0).to_pylist():
            if not txt:
                continue
            buf += txt.encode("utf-8", "ignore") + b"\n\n"
            if len(buf) >= want:
                return bytes(buf[:want])
    return bytes(buf[:want])


def text_from_npy(path: Path, want: int) -> bytes:
    arr = np.load(path, mmap_mode="r")
    return bytes(np.asarray(arr[:want], dtype=np.uint8).tolist())


def pass_curve(model, seqs, n_passes):
    inner = model.stage0.child.child
    saved = inner.gate.detach().clone()
    out = {}
    try:
        for n in range(1, n_passes + 1):
            with torch.no_grad():
                inner.gate.zero_()
                inner.gate[:n].copy_(saved[:n])
            tot, cnt = 0.0, 0
            for x in seqs:
                logits, _ = model(x)
                tot += float(F.cross_entropy(logits[:, :-1].reshape(-1, 256).float(),
                                             x[:, 1:].reshape(-1), reduction="sum"))
                cnt += x[:, 1:].numel()
            out[n] = tot / cnt
    finally:
        with torch.no_grad():
            inner.gate.copy_(saved)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--code")
    ap.add_argument("--math")
    ap.add_argument("--prose", default=str(ROOT / "data/processed/v5cache/gutenberg_13750mb.eval.npy"))
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--nseq", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    n_passes = model.stage0.child.child.gate.shape[0]
    need = args.seq * args.nseq

    sources = []
    if args.prose:
        sources.append(("prose", text_from_npy(Path(args.prose), need)))
    if args.code:
        sources.append(("code", text_from_code(Path(args.code), need)))
    if args.math:
        sources.append(("math", text_from_parquet(Path(args.math), need)))

    print(f"checkpoint {args.ckpt} step {ck.get('step')}  seq {args.seq}  x{args.nseq}")
    print(f"{'corpus':>7} " + " ".join(f"{'n'+str(n):>9}" for n in range(1, n_passes + 1)) +
          "   gain(1->R)")
    for name, buf in sources:
        b = np.frombuffer(buf, dtype=np.uint8)
        k = len(b) // args.seq
        if k < 1:
            print(f"{name:>7}  not enough bytes")
            continue
        seqs = [torch.from_numpy(np.asarray(b[i * args.seq:(i + 1) * args.seq], dtype=np.int64))
                .unsqueeze(0).to(dev) for i in range(min(k, args.nseq))]
        curve = pass_curve(model, seqs, n_passes)
        vals = [curve[n] for n in range(1, n_passes + 1)]
        print(f"{name:>7} " + " ".join(f"{v:9.4f}" for v in vals) +
              f"   {vals[-1] - vals[0]:+.4f}")
    print()
    print("Negative gain = adding passes helps. Compare the gain across corpora: a falling")
    print("curve on code/math and a flat one on prose would support adding them to training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())