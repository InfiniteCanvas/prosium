#!/usr/bin/env python3
"""Benchmark Stage-3 progressive 2K->8K context extension and MSA2 scaling crossover.

Measures:
  1. Held-out 8,192-byte FineWeb positional bpb breakdown (0..2K, 2K..4K, 4K..8K, full 8K)
     comparing Stage-2 (2K), Arm 3A (8K Dense), and Arm 3B (8K MSA2 Block-Sparse).
  2. Long-range entity recall sweep across 200..6000 bytes on FineWeb eval prose.
  3. Standalone CUDA BF16 forward, forward+backward, and peak GPU RAM crossover
     for Dense MHA vs Dense Shared-KV MQA vs MSA2 Gathered Block-Sparse across
     M = 512..16384 chunks (~2.3 KB .. 75 KB raw bytes).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))

from attention import WindowedAttention  # noqa: E402
from attention_msa2 import SharedKVMQAAttention  # noqa: E402
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402
from probes_v5 import recall_probe  # noqa: E402
from sparse_msa2 import MSA2BlockSparseAttention, collect_msa2_aux_loss  # noqa: E402

LN2 = math.log(2.0)


@torch.no_grad()
def eval_8k_positional(ckpt_path: str, buf_8k: np.ndarray, device: str, is_2k_only: bool = False) -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = HNetV5ByteLM(build_cfg(ck)).to(device).eval()
    m.load_state_dict(ck["model"], strict=True)
    n_win = buf_8k.shape[0]
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else __import__("contextlib").nullcontext()

    if is_2k_only:
        sub = buf_8k[:, :2048]
        losses = []
        with amp:
            for i in range(0, n_win, 4):
                xb = torch.from_numpy(sub[i : i + 4].astype(np.int64)).to(device)
                lg, _ = m(xb)
                ce = F.cross_entropy(lg[:, :-1].float().transpose(1, 2), xb[:, 1:], reduction="none").mean(1)
                losses.extend(ce.cpu().tolist())
        arr = np.asarray(losses) / LN2
        return {
            "0_2048": round(float(arr.mean()), 5),
            "0_2048_sem": round(float(arr.std(ddof=1) / math.sqrt(len(arr))), 5),
        }

    s0_2, s2_4, s4_8, s_all = [], [], [], []
    with amp:
        for i in range(0, n_win, 2):
            xb = torch.from_numpy(buf_8k[i : i + 2].astype(np.int64)).to(device)
            lg, _ = m(xb)
            ce = F.cross_entropy(lg[:, :-1].float().transpose(1, 2), xb[:, 1:], reduction="none")  # [B, 8191]
            s0_2.extend(ce[:, :2047].mean(1).cpu().tolist())
            s2_4.extend(ce[:, 2047:4095].mean(1).cpu().tolist())
            s4_8.extend(ce[:, 4095:].mean(1).cpu().tolist())
            s_all.extend(ce.mean(1).cpu().tolist())
    del m
    if device == "cuda":
        torch.cuda.empty_cache()

    def _stat(vals):
        arr = np.asarray(vals) / LN2
        return round(float(arr.mean()), 5), round(float(arr.std(ddof=1) / math.sqrt(len(arr))), 5)

    b0, se0 = _stat(s0_2)
    b2, se2 = _stat(s2_4)
    b4, se4 = _stat(s4_8)
    ba, sea = _stat(s_all)
    return {
        "0_2048": b0, "0_2048_sem": se0,
        "2048_4096": b2, "2048_4096_sem": se2,
        "4096_8192": b4, "4096_8192_sem": se4,
        "0_8192": ba, "0_8192_sem": sea,
    }


def eval_recall(ckpt_path: str, prose: bytes, distances: tuple[int, ...], device: str) -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = HNetV5ByteLM(build_cfg(ck)).to(device).eval()
    m.load_state_dict(ck["model"], strict=True)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else __import__("contextlib").nullcontext()
    with amp:
        res = recall_probe(m, prose, device, distances=distances)
    del m
    if device == "cuda":
        torch.cuda.empty_cache()
    return {k: {mk: round(float(mv), 4) for mk, mv in v.items()} for k, v in res.items()}


def bench_attn_crossover(lengths: tuple[int, ...], device: str = "cuda") -> list[dict]:
    """Benchmark fwd, fwd+bwd latency & peak MB across M = 512..16384 chunks."""
    rows = []
    d_model, n_heads = 384, 6
    for M in lengths:
        row = {"M_chunks": int(M), "approx_raw_kb": round(M * 4.57 / 1024.0, 1)}
        variants = [
            ("dense_mha", lambda: WindowedAttention(d_model, n_heads, max(M, 16384), window=-1, qk_norm=True, zero_centered_norm=True)),
            ("dense_skvmqa", lambda: SharedKVMQAAttention(d_model, n_heads, max(M, 16384), kv_heads=1, kv_rope_dim=32, kv_nope_dim=96, qk_norm=True, zero_centered_norm=True)),
            ("msa2_sparse", lambda: MSA2BlockSparseAttention(d_model, n_heads, max(M, 16384), shared_kv_mqa=True, kv_heads=1, kv_rope_dim=32, kv_nope_dim=96, block_len=16, pool_factor=4, idx_heads=4, idx_dim=32, local_blocks=2, top_k_blocks=16, qk_norm=True, zero_centered_norm=True, idx_loss_weight=0.05)),
        ]
        for name, factory in variants:
            try:
                mod = factory().to(device=device, dtype=torch.bfloat16)
                x = torch.randn(1, M, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
                # Warmup + fwd eval
                mod.eval()
                with torch.no_grad():
                    for _ in range(3):
                        _ = mod(x)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    for _ in range(10):
                        _ = mod(x)
                    torch.cuda.synchronize()
                    fwd_ms = (time.perf_counter() - t0) / 10.0 * 1000.0
                    fwd_mb = torch.cuda.max_memory_allocated() / 1e6

                # Train fwd + bwd
                mod.train()
                for _ in range(2):
                    mod.zero_grad(set_to_none=True)
                    x.grad = None
                    y = mod(x)
                    loss = y.float().pow(2).mean()
                    aux = collect_msa2_aux_loss(mod)
                    if aux is not None:
                        loss = loss + aux
                    loss.backward()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                for _ in range(10):
                    mod.zero_grad(set_to_none=True)
                    x.grad = None
                    y = mod(x)
                    loss = y.float().pow(2).mean()
                    aux = collect_msa2_aux_loss(mod)
                    if aux is not None:
                        loss = loss + aux
                    loss.backward()
                torch.cuda.synchronize()
                fwdbwd_ms = (time.perf_counter() - t0) / 10.0 * 1000.0
                fwdbwd_mb = torch.cuda.max_memory_allocated() / 1e6

                row[name] = {
                    "fwd_ms": round(fwd_ms, 2),
                    "fwd_mb": round(fwd_mb, 1),
                    "fwdbwd_ms": round(fwdbwd_ms, 2),
                    "fwdbwd_mb": round(fwdbwd_mb, 1),
                }
                del mod, x
                torch.cuda.empty_cache()
            except torch.OutOfMemoryError:
                row[name] = {"oom": True}
                torch.cuda.empty_cache()
        parts = []
        for n in ("dense_mha", "dense_skvmqa", "msa2_sparse"):
            v = row[n]
            s = "OOM" if v.get("oom") else f"{v['fwdbwd_ms']:.2f}ms/{v['fwdbwd_mb']:.0f}MB"
            parts.append(f"{n}: {s}")
        print(f"M={M:5d} (~{row['approx_raw_kb']:4.1f} KB) | " + " | ".join(parts), flush=True)
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-2k", default="runs/v17-s2-moe-perpass/ckpt_0015000.pt")
    ap.add_argument("--ckpt-3a", default="runs/v17-s3-ctx8k-dense/ckpt_0002000.pt")
    ap.add_argument("--ckpt-3b", default="runs/v17-s3-ctx8k-msa2/ckpt_0002000.pt")
    ap.add_argument("--eval-npy", default="data/processed/v5cache/fineweb_11500mb.eval.npy")
    ap.add_argument("--n-windows", type=int, default=32)
    ap.add_argument("--out", default="runs/v17-s3-ctx8k-msa2/bench_longctx.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = args.device if torch.cuda.is_available() else "cpu"
    ev = np.load(args.eval_npy, mmap_mode="r")
    n_win = min(int(args.n_windows), len(ev) // 8192)
    buf_8k = np.asarray(ev[: n_win * 8192], dtype=np.uint8).reshape(n_win, 8192)
    prose = bytes(np.asarray(ev[:65536], dtype=np.uint8).tolist())

    print("=== 1. 8K Positional FineWeb BPB (32 x 8192 B = 256 KB) ===", flush=True)
    pos_res = {
        "stage2_2k": eval_8k_positional(args.ckpt_2k, buf_8k, dev, is_2k_only=True),
        "3a_8k_dense": eval_8k_positional(args.ckpt_3a, buf_8k, dev, is_2k_only=False),
        "3b_8k_msa2": eval_8k_positional(args.ckpt_3b, buf_8k, dev, is_2k_only=False),
    }
    for k, v in pos_res.items():
        print(f"  {k:12s}: {v}", flush=True)

    print("\n=== 2. Long-Range Entity Recall Sweep (200..6000 B) ===", flush=True)
    rec_res = {
        "stage2_2k": eval_recall(args.ckpt_2k, prose, (200, 500, 1000), dev),
        "3a_8k_dense": eval_recall(args.ckpt_3a, prose, (200, 500, 1000, 2000, 4000, 6000), dev),
        "3b_8k_msa2": eval_recall(args.ckpt_3b, prose, (200, 500, 1000, 2000, 4000, 6000), dev),
    }
    for k, v in rec_res.items():
        print(f"  {k:12s}: " + ", ".join(f"{d}={r['margin']:+.3f}" for d, r in v.items()), flush=True)

    print("\n=== 3. Standalone Attention Crossover Benchmark (M=512..16384 chunks) ===", flush=True)
    sweep = bench_attn_crossover((512, 1024, 2048, 4096, 8192, 16384), device=dev)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "eval_npy": args.eval_npy,
                "n_windows_8k": n_win,
                "positional_bpb": pos_res,
                "long_range_recall": rec_res,
                "crossover_sweep": sweep,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nWrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
