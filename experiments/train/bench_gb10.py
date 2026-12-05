#!/usr/bin/env python3
"""Local GB10 BF16 GEMM ceiling benchmark for v15 roofline comparison."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch


def host_ram_used_gib() -> float:
    info = {}
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k.strip()] = int(v.strip().split()[0])  # KiB
    used_kib = info["MemTotal"] - info["MemAvailable"]
    return used_kib / (1024.0 * 1024.0)


def query_gpu() -> str:
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.max.sm,clocks_throttle_reasons.active",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def bench_gemm(m: int, k: int, n: int, warmup: int = 20, iters: int = 100) -> dict:
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((k, n), device="cuda", dtype=torch.bfloat16)
    for _ in range(warmup):
        _ = a @ b
    torch.cuda.synchronize()

    times_ms = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        _ = a @ b
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))

    med_ms = float(np.median(times_ms))
    p10_ms = float(np.percentile(times_ms, 10))
    tflops = (2.0 * m * k * n) / (med_ms * 1e-3) / 1e12
    del a, b
    torch.cuda.empty_cache()
    return {
        "m": m,
        "k": k,
        "n": n,
        "median_ms": round(med_ms, 4),
        "p10_ms": round(p10_ms, 4),
        "tflops": round(tflops, 2),
        "gpu_state": query_gpu(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["v15a", "v15a-wide"], default="v15a")
    ap.add_argument("--out", default="runs/v15-bench/gemm_roofline.json")
    ap.add_argument("--iters", type=int, default=80)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    if args.preset == "v15a-wide":
        shapes = [
            ("board_ref_8192", 8192, 8192, 8192),
            ("v15_wide_inner_ffn_actual", 28672, 1024, 2432),
            ("v15_wide_inner_qkv", 28672, 1024, 1024),
        ]
    else:
        shapes = [
            ("board_ref_8192", 8192, 8192, 8192),
            ("v15_inner_ffn_req", 28672, 896, 3200),
            ("v15_inner_ffn_actual", 28672, 896, 2176),
            ("v15_stage0_ffn_req", 131072, 256, 896),
            ("v15_stage0_ffn_actual", 131072, 256, 640),
        ]
    results = []
    print(f"Pre-bench GPU: {query_gpu()} | Host RAM used: {host_ram_used_gib():.2f} GiB")
    t0 = time.time()
    for label, m, k, n in shapes:
        r = bench_gemm(m, k, n, warmup=15, iters=args.iters)
        r["label"] = label
        results.append(r)
        print(
            f"  {label:22s} ({m:6d}x{k:4d}x{n:4d}): {r['median_ms']:7.3f} ms | "
            f"{r['tflops']:6.2f} TFLOP/s | {r['gpu_state']}"
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "elapsed_s": round(time.time() - t0, 2),
        "host_ram_used_gib": round(host_ram_used_gib(), 2),
        "results": results,
    }
    out.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
