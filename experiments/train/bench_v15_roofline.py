#!/usr/bin/env python3
"""Controlled 50-step steady-state roofline & ablation benchmark for v15 (48.66M)."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from data_v5 import cache_path  # noqa: E402
from hnet import chunk_rate_loss, load_balancing_loss  # noqa: E402
from hnet_v5 import HNetV5ByteLM, HNetV5Config  # noqa: E402


def host_ram_used_gib() -> float:
    info = {}
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k.strip()] = int(v.strip().split()[0])
    return (info["MemTotal"] - info["MemAvailable"]) / (1024.0 * 1024.0)


def build_v15_cfg(args) -> HNetV5Config:
    return HNetV5Config(
        n_stages=1,
        d_outer=args.d_outer,
        d_inner=args.d_inner,
        stage0_pattern="A",
        stage0_window=16,
        stage0_encoder_layers=2,
        stage0_decoder_layers=2,
        stage0_downsample_factor=4.57,
        chunk_recon=False,
        next_chunk_head=False,
        inner_pattern="A",
        inner_layers=args.inner_layers,
        inner_loops=args.inner_loops,
        inner_pre_blocks=0,
        inner_post_blocks=0,
        inner_gate_init=1.0,
        inner_write_norm=True,
        loop_kv_sharing=True,
        loop_local_window=8,
        flex_attention=True,
        block_size=args.block_size,
        ffn_align=args.ffn_align,
        chunk_bucket=args.chunk_bucket,
        flex_kv_sharing=args.flex_kv_sharing,
        residual_fp32=args.residual_fp32,
        ratio_loss_weight=0.03,
    )


def apply_fp8_to_inner(model: HNetV5ByteLM, mode: str) -> str:
    """Apply torchao FP8/MXFP8 training conversion ONLY to InnerLoopedNet linear layers."""
    if mode == "none":
        return "none"
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    def _module_filter(mod: torch.nn.Module, fqn: str) -> bool:
        return isinstance(mod, torch.nn.Linear) and fqn.startswith("stage0.child.blocks.")

    if mode == "float8":
        convert_to_float8_training(model, module_filter_fn=_module_filter)
        return "float8_tensorwise_inner"
    if mode == "mxfp8":
        cfg = Float8LinearConfig.from_recipe_name("mxfp8_cublas")
        convert_to_float8_training(model, config=cfg, module_filter_fn=_module_filter)
        return "mxfp8_cublas_inner"
    raise ValueError(f"unknown fp8 mode: {mode}")


def step_flops(cfg: HNetV5Config, model: HNetV5ByteLM, bs: int, T: int, tmax: float) -> tuple[float, float]:
    """Return (linear_only_flops, total_linear_plus_attn_flops) for one fwd+bwd step."""
    outer_lin = 0
    inner_lin = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            p = mod.in_features * mod.out_features
            if "stage0.child.blocks." in name:
                inner_lin += p
            else:
                outer_lin += p
    # 6 FLOPs per weight per token (2 fwd + 4 bwd)
    lin_flops = 6.0 * bs * (T * outer_lin + tmax * cfg.inner_loops * inner_lin)

    # Attention QK^T + AV flops (~14x Q_len * K_eff * d across fwd+bwd, matching FlopCounterMode)
    # Stage-0 windowed flex attention: effective window w+1=17 per query
    w_s0 = min(T, 17)
    s0_attn = 14.0 * 4.0 * bs * T * w_s0 * cfg.d_outer
    # Inner pass 0 (causal over tmax -> tmax/2 avg keys), passes 1..R-1 (kv_sharing: causal shared + window own)
    in_p0 = 14.0 * cfg.inner_layers * bs * tmax * (0.5 * tmax) * cfg.d_inner
    in_pr = 14.0 * cfg.inner_layers * (cfg.inner_loops - 1) * bs * tmax * (
        0.5 * tmax + min(tmax, cfg.loop_local_window + 1)
    ) * cfg.d_inner
    return lin_flops, lin_flops + s0_attn + in_p0 + in_pr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--d-outer", type=int, default=256)
    ap.add_argument("--d-inner", type=int, default=896)
    ap.add_argument("--inner-layers", type=int, default=5)
    ap.add_argument("--inner-loops", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=2048)
    ap.add_argument("--compile-scope", choices=["inner", "full"], default="full")
    ap.add_argument(
        "--compile-mode",
        choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune"],
        default="default",
    )
    ap.add_argument("--ffn-align", type=int, default=0)
    ap.add_argument("--chunk-bucket", type=int, default=1)
    ap.add_argument("--flex-kv-sharing", action="store_true")
    ap.add_argument("--residual-fp32", dest="residual_fp32", action="store_true", default=True)
    ap.add_argument("--no-residual-fp32", dest="residual_fp32", action="store_false")
    ap.add_argument("--fp8-mode", choices=["none", "float8", "mxfp8"], default="none")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--roof-json", default="runs/v15-bench/gemm_roofline.json")
    ap.add_argument("--roof-inner-label", default="v15_inner_ffn_actual")
    ap.add_argument("--out-jsonl", default="runs/v15-bench/sweep_results.jsonl")
    ap.add_argument("--max-host-ram-gib", type=float, default=88.0)
    args = ap.parse_args()

    ram_pre = host_ram_used_gib()
    if ram_pre > args.max_host_ram_gib:
        raise SystemExit(f"Host RAM already {ram_pre:.2f} GiB > limit {args.max_host_ram_gib} GiB")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")

    fw = np.load(cache_path("fineweb_11500mb.train.npy"), mmap_mode="r")
    n_max = len(fw) - args.block_size - 1
    rng = random.Random(args.seed)

    def get_batch():
        starts = [rng.randrange(n_max) for _ in range(args.batch_size)]
        x = np.stack([fw[s : s + args.block_size] for s in starts])
        y = np.stack([fw[s + 1 : s + 1 + args.block_size] for s in starts])
        return (
            torch.from_numpy(x.astype(np.int64)).cuda(),
            torch.from_numpy(y.astype(np.int64)).cuda(),
        )

    cfg = build_v15_cfg(args)
    model = HNetV5ByteLM(cfg).cuda()
    n_params = model.n_params()
    fp8_applied = apply_fp8_to_inner(model, args.fp8_mode)

    train_model = model
    if args.compile_scope == "full":
        model.prebuild_flex_masks(args.block_size)
        if args.flex_kv_sharing:
            torch._dynamo.config.capture_scalar_outputs = False
            torch._dynamo.config.cache_size_limit = max(
                torch._dynamo.config.cache_size_limit, 16
            )
            train_model = torch.compile(model, mode=args.compile_mode, fullgraph=False)
        else:
            torch._dynamo.config.capture_scalar_outputs = True
            train_model = torch.compile(model, mode=args.compile_mode, fullgraph=True)
    else:
        model.inner.compile(dynamic=True, mode=args.compile_mode)

    opt = torch.optim.AdamW(model.param_groups(2e-4, 0.1), betas=(0.9, 0.95), fused=True)
    model.train()

    def run_step(x, y):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if train_model is not model:
                _, loss, ios = train_model(x, y, return_router_ios=True)
            else:
                _, loss = model(x, y)
                ios = model.router_ios
        p0, b0 = ios[0]
        b_ste = b0.detach() + p0 - p0.detach()
        al = 0.03 * load_balancing_loss(p0, b0, cfg.stage0_downsample_factor) + 0.5 * chunk_rate_loss(
            b_ste.mean(), 1.0 / cfg.stage0_downsample_factor
        )
        (loss + al).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        keep0 = float(b0.float().mean().detach())
        tmax = int(b0.bool().sum(1).max().detach())
        return keep0, tmax

    # Warmup (lets router settle at keep0~0.219 and completes torch.compile/autotune)
    t_warm0 = time.perf_counter()
    for _ in range(args.warmup):
        x, y = get_batch()
        run_step(x, y)
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t_warm0

    torch.cuda.reset_peak_memory_stats()
    times_ms = []
    keep0s = []
    tmaxs = []
    for _ in range(args.steps):
        x, y = get_batch()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        k0, tm = run_step(x, y)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        keep0s.append(k0)
        tmaxs.append(tm)

    med_ms = float(np.median(times_ms))
    p10_ms = float(np.percentile(times_ms, 10))
    p90_ms = float(np.percentile(times_ms, 90))
    bytes_per_step = args.batch_size * args.block_size
    kb_per_s = (bytes_per_step / (med_ms * 1e-3)) / 1000.0
    mean_keep0 = float(np.mean(keep0s))
    mean_tmax = float(np.mean(tmaxs))
    lin_flops, tot_flops = step_flops(cfg, model, args.batch_size, args.block_size, mean_tmax)
    tflops_lin = (lin_flops / (med_ms * 1e-3)) / 1e12
    tflops_tot = (tot_flops / (med_ms * 1e-3)) / 1e12

    roof_board = 95.88
    roof_inner = 68.93
    rp = Path(args.roof_json)
    if rp.exists():
        rdata = json.loads(rp.read_text())
        for item in rdata.get("results", []):
            if item["label"] == "board_ref_8192":
                roof_board = float(item["tflops"])
            elif item["label"] == args.roof_inner_label:
                roof_inner = float(item["tflops"])

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    ram_post = host_ram_used_gib()
    rec = {
        "label": args.label,
        "bs": args.batch_size,
        "block_size": args.block_size,
        "d_outer": args.d_outer,
        "d_inner": args.d_inner,
        "inner_layers": args.inner_layers,
        "inner_loops": args.inner_loops,
        "n_params": n_params,
        "compile_scope": args.compile_scope,
        "compile_mode": args.compile_mode,
        "ffn_align": args.ffn_align,
        "chunk_bucket": args.chunk_bucket,
        "flex_kv_sharing": args.flex_kv_sharing,
        "residual_fp32": args.residual_fp32,
        "fp8_mode": fp8_applied,
        "warmup_s": round(warmup_s, 1),
        "median_ms": round(med_ms, 2),
        "p10_ms": round(p10_ms, 2),
        "p90_ms": round(p90_ms, 2),
        "kb_per_s": round(kb_per_s, 1),
        "mean_keep0": round(mean_keep0, 4),
        "mean_tmax": round(mean_tmax, 1),
        "tflops_linear": round(tflops_lin, 2),
        "tflops_total": round(tflops_tot, 2),
        "pct_roof_board": round(100.0 * tflops_tot / roof_board, 1),
        "pct_roof_inner": round(100.0 * tflops_tot / roof_inner, 1),
        "pytorch_peak_gb": round(peak_gb, 2),
        "host_ram_gb": round(ram_post, 2),
    }
    outp = Path(args.out_jsonl)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(
        f"[{args.label}] bs={args.batch_size} | {med_ms:.2f} ms/step (p10={p10_ms:.2f}, p90={p90_ms:.2f}) | "
        f"{kb_per_s:.1f} KB/s | keep0={mean_keep0:.3f} tmax={mean_tmax:.0f} | "
        f"{tflops_tot:.2f} TFLOP/s (lin={tflops_lin:.2f}) | "
        f"roof_board={rec['pct_roof_board']:.1f}% roof_inner={rec['pct_roof_inner']:.1f}% | "
        f"PyTorch={peak_gb:.2f} GB | HostRAM={ram_post:.2f} GiB | warmup={warmup_s:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
