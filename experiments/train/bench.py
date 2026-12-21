#!/usr/bin/env python3
"""Unified benchmark CLI: decode, gb10, msa2-longctx, roofline."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))

from attention import MSA2BlockSparseAttention, SharedKVMQAAttention, WindowedAttention, collect_msa2_aux_loss  # noqa: E402
from common import LN2, amp_ctx, host_ram_used_gib, load_ckpt_model  # noqa: E402
from data_v5 import cache_path  # noqa: E402
from eval_suite import sample_full_forward  # noqa: E402
from hnet_ops import chunk_rate_loss, load_balancing_loss  # noqa: E402
from hnet_v5 import HNetV5ByteLM, HNetV5Config  # noqa: E402
from incremental import DecodeState, StaticV16Decoder, decode_step, generate_bytes, prefill  # noqa: E402


def _sync(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


class _EagerCachedAdapter:
    def __init__(self, model: HNetV5ByteLM, dev: torch.device):
        self.model, self.dev, self.setup_s = model, dev, 0.0
        self.state, self.n_chunk0, self.last_was_boundary = DecodeState(), 0, False

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        self.state = DecodeState()
        with amp_ctx(self.dev):
            lg = prefill(self.model, prompt_ids, self.state)
        self.n_chunk0, self.last_was_boundary = self.state.n_chunk0, False
        return lg

    @torch.no_grad()
    def decode_step(self, byte_id: int) -> torch.Tensor:
        pre = self.state.n_chunk0
        with amp_ctx(self.dev):
            lg = decode_step(self.model, byte_id, self.state)
        self.n_chunk0 = self.state.n_chunk0
        self.last_was_boundary = self.n_chunk0 > pre
        return lg

    @torch.no_grad()
    def generate_bytes(self, prompt_ids: torch.Tensor, n_bytes: int, temperature: float = 0.0, top_p: float = 1.0, seed: int = 1337) -> bytes:
        return generate_bytes(self.model, bytes(prompt_ids[0].tolist()), n_bytes, temperature=temperature, top_p=top_p, seed=seed, use_prefill=True)


def _sample_next(lg: torch.Tensor, g: torch.Generator) -> int:
    pr = torch.softmax(lg.float() / 0.7, dim=-1)
    sp, si = torch.sort(pr, descending=True, dim=-1)
    keep = (torch.cumsum(sp, dim=-1) - sp) < 0.9
    keep[0] = True
    pr = torch.zeros_like(pr).scatter_(-1, si, sp * keep)
    return int(torch.multinomial(pr / pr.sum(dim=-1, keepdim=True), 1, generator=g).item())


@torch.no_grad()
def cmd_decode(args) -> int:
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, _, ck = load_ckpt_model(args.ckpt, dev)
    assert model.supports_incremental
    arr = np.load(args.eval_npy, mmap_mode="r")
    stream = torch.from_numpy(np.asarray(arr[:2048], dtype=np.int64)).unsqueeze(0).to(dev)
    prompt_lens = [int(x.strip()) for x in args.prompt_lens.split(",") if x.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    unc_greedy_32 = sample_full_forward(model, bytes(arr[:128].tolist()), 32, temperature=0.0, top_p=1.0, seed=0, device=dev)
    _ = sample_full_forward(model, bytes(arr[:256].tolist()), 16, temperature=0.7, top_p=0.9, seed=1337, device=dev)
    times_s, peak_mbs = [], []
    for r in range(2):
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        _sync(dev)
        t0 = time.perf_counter()
        sample_full_forward(model, bytes(arr[:256].tolist()), args.gen_bytes, temperature=0.7, top_p=0.9, seed=1337 + r, device=dev)
        _sync(dev)
        times_s.append(time.perf_counter() - t0)
        if dev.type == "cuda":
            peak_mbs.append(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
    med_s = statistics.median(times_s)
    uncached = {"prompt_len": 256, "gen_bytes": args.gen_bytes, "repeats": 2, "total_ms": round(med_s * 1000.0, 2),
                "bytes_per_s": round(args.gen_bytes / med_s, 2), "tok_per_s": round(args.gen_bytes / med_s / 4.5, 2),
                "ms_per_byte": round(med_s * 1000.0 / args.gen_bytes, 3), "peak_mem_mb": round(max(peak_mbs), 1) if peak_mbs else None}

    results_by_mode, eager_p256_bps = {}, None
    for mode in modes:
        try:
            dec = _EagerCachedAdapter(model, dev) if mode == "eager_cached" else StaticV16Decoder(model, mode=mode, max_bytes=2048, device=dev)
            P, D = 128, 64
            ids_p = stream[:, : P + D]
            with amp_ctx(dev):
                full_logits, _, ios = model(ids_p, return_router_ios=True)
            b_full = ios[0][1][0].long().tolist()
            inc = [dec.prefill(ids_p[:, :P]).clone()]
            b_dec = []
            for t in range(P, P + D):
                inc.append(dec.decode_step(int(ids_p[0, t].item())).clone())
                if not hasattr(dec, "state"):
                    b_dec.append(1 if dec.last_was_boundary else 0)
            if hasattr(dec, "state"):
                b_dec = list(dec.state.b0)
            inc_t, target = torch.stack(inc)[:-1].float(), full_logits[0, P - 1 : -1].float()
            diff = (inc_t - target).abs()
            b_agree = sum(int(a == b) for a, b in zip(b_full if hasattr(dec, "state") else b_full[P:], b_dec)) / max(len(b_full) if hasattr(dec, "state") else D, 1)
            cac_g = dec.generate_bytes(stream[:, :128], 32, temperature=0.0, top_p=1.0, seed=0)
            parity = {
                "prefill_128_plus_64": {"max_abs_diff": round(float(diff.max().item()), 6), "mean_abs_diff": round(float(diff.mean().item()), 6),
                                        "argmax_agreement": round(float((inc_t.argmax(-1) == target.argmax(-1)).float().mean().item()), 6), "boundary_agreement": round(b_agree, 6)},
                "greedy_32B": {"exact_byte_matches": sum(int(a == b) for a, b in zip(unc_greedy_32, cac_g)), "full_match": unc_greedy_32 == cac_g},
            }
            lg_sp = dec.prefill(stream[:, :256])
            g_sp, nb_ms, bd_ms = torch.Generator(device=dev).manual_seed(999), [], []
            for _ in range(args.gen_bytes):
                nxt = _sample_next(lg_sp, g_sp)
                _sync(dev)
                t0 = time.perf_counter()
                lg_sp = dec.decode_step(nxt)
                _sync(dev)
                (bd_ms if dec.last_was_boundary else nb_ms).append((time.perf_counter() - t0) * 1000.0)
            split = {"n_non_boundary": len(nb_ms), "n_boundary": len(bd_ms),
                     "non_boundary_median_ms": round(statistics.median(nb_ms), 3) if nb_ms else None,
                     "boundary_median_ms": round(statistics.median(bd_ms), 3) if bd_ms else None}
            rows = []
            for Pl in prompt_lens:
                def _run(seed):
                    if dev.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(dev)
                    g = torch.Generator(device=dev).manual_seed(seed)
                    _sync(dev)
                    t0 = time.perf_counter()
                    lg = dec.prefill(stream[:, :Pl])
                    _sync(dev)
                    t_pf = time.perf_counter() - t0
                    c0_b = dec.n_chunk0
                    t1 = time.perf_counter()
                    for _ in range(args.gen_bytes):
                        lg = dec.decode_step(_sample_next(lg, g))
                    _sync(dev)
                    t_dc = time.perf_counter() - t1
                    return t_pf, t_dc, (dec.n_chunk0 - c0_b) / max(args.gen_bytes, 1), (torch.cuda.max_memory_allocated(dev) / 1048576.0 if dev.type == "cuda" else 0.0)
                _run(1337)
                runs = [_run(1337 + r) for r in range(args.repeats)]
                mpf, mdc = statistics.median(x[0] for x in runs), statistics.median(x[1] for x in runs)
                dbps = args.gen_bytes / mdc
                row = {"prompt_len": Pl, "gen_bytes": args.gen_bytes, "prefill_ms": round(mpf * 1000.0, 2),
                       "decode_bytes_per_s": round(dbps, 2), "decode_tok_per_s": round(dbps / 4.5, 2),
                       "decode_keep0": round(statistics.median(x[2] for x in runs), 4),
                       "speedup_vs_uncached_decode": round(dbps / uncached["bytes_per_s"], 2),
                       "peak_mem_mb": round(max(x[3] for x in runs), 1) if dev.type == "cuda" else None}
                if mode == "eager_cached" and Pl == 256:
                    eager_p256_bps = dbps
                if eager_p256_bps is not None and Pl == 256:
                    row["speedup_vs_eager_cached_decode"] = round(dbps / eager_p256_bps, 2)
                rows.append(row)
            results_by_mode[mode] = {"status": "ok", "setup_s": round(dec.setup_s, 3), "parity": parity, "boundary_split_P256": split, "rows": rows}
            print(f"  {mode}: P=256 {next((r for r in rows if r['prompt_len']==256), rows[0])['decode_bytes_per_s']:.1f} B/s", flush=True)
            del dec
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            results_by_mode[mode] = {"status": "failed", "error": repr(exc), "traceback": traceback.format_exc(limit=4)}
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"ckpt": args.ckpt, "step": ck.get("step"), "n_params": model.n_params(), "uncached_P256": uncached, "modes": results_by_mode}, indent=2) + "\n")
    return 0


def cmd_gb10(args) -> int:
    torch.set_float32_matmul_precision("high")
    query_gpu = lambda: subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.max.sm,clocks_throttle_reasons.active", "--format=csv,noheader"], text=True).strip()  # noqa: E731
    shapes = [("board_ref_8192", 8192, 8192, 8192), ("v15_wide_inner_ffn_actual", 28672, 1024, 2432), ("v15_wide_inner_qkv", 28672, 1024, 1024)] if args.preset == "v15a-wide" else [
        ("board_ref_8192", 8192, 8192, 8192), ("v15_inner_ffn_req", 28672, 896, 3200), ("v15_inner_ffn_actual", 28672, 896, 2176),
        ("v15_stage0_ffn_req", 131072, 256, 896), ("v15_stage0_ffn_actual", 131072, 256, 640),
    ]
    results, t0 = [], time.time()
    for label, m, k, n in shapes:
        a, b = torch.randn((m, k), device="cuda", dtype=torch.bfloat16), torch.randn((k, n), device="cuda", dtype=torch.bfloat16)
        for _ in range(15):
            _ = a @ b
        torch.cuda.synchronize()
        times_ms, s, e = [], torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(args.iters):
            s.record()
            _ = a @ b
            e.record()
            torch.cuda.synchronize()
            times_ms.append(s.elapsed_time(e))
        med = float(np.median(times_ms))
        r = {"label": label, "m": m, "k": k, "n": n, "median_ms": round(med, 4), "p10_ms": round(float(np.percentile(times_ms, 10)), 4),
             "tflops": round((2.0 * m * k * n) / (med * 1e-3) / 1e12, 2), "gpu_state": query_gpu()}
        results.append(r)
        print(f"  {label:24s}: {r['median_ms']:7.3f} ms | {r['tflops']:6.2f} TFLOP/s")
        del a, b
        torch.cuda.empty_cache()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "elapsed_s": round(time.time() - t0, 2), "host_ram_used_gib": round(host_ram_used_gib(), 2), "results": results}, indent=2))
    return 0


@torch.no_grad()
def _eval_8k_positional(ckpt_path: str, buf_8k: np.ndarray, device: str, is_2k_only: bool = False) -> dict:
    m, _, _ = load_ckpt_model(ckpt_path, device)
    n_win = buf_8k.shape[0]
    amp = amp_ctx(device)
    if is_2k_only:
        sub, losses = buf_8k[:, :2048], []
        with amp:
            for i in range(0, n_win, 4):
                xb = torch.from_numpy(sub[i : i + 4].astype(np.int64)).to(device)
                losses.extend(F.cross_entropy(m(xb)[0][:, :-1].float().transpose(1, 2), xb[:, 1:], reduction="none").mean(1).cpu().tolist())
        arr = np.asarray(losses) / LN2
        return {"0_2048": round(float(arr.mean()), 5), "0_2048_sem": round(float(arr.std(ddof=1) / math.sqrt(len(arr))), 5)}
    s0_2, s2_4, s4_8, s_all = [], [], [], []
    with amp:
        for i in range(0, n_win, 2):
            xb = torch.from_numpy(buf_8k[i : i + 2].astype(np.int64)).to(device)
            ce = F.cross_entropy(m(xb)[0][:, :-1].float().transpose(1, 2), xb[:, 1:], reduction="none")
            s0_2.extend(ce[:, :2047].mean(1).cpu().tolist())
            s2_4.extend(ce[:, 2047:4095].mean(1).cpu().tolist())
            s4_8.extend(ce[:, 4095:].mean(1).cpu().tolist())
            s_all.extend(ce.mean(1).cpu().tolist())
    del m
    if device == "cuda":
        torch.cuda.empty_cache()
    stat = lambda v: (round(float((a := np.asarray(v) / LN2).mean()), 5), round(float(a.std(ddof=1) / math.sqrt(len(a))), 5))  # noqa: E731
    (b0, se0), (b2, se2), (b4, se4), (ba, sea) = stat(s0_2), stat(s2_4), stat(s4_8), stat(s_all)
    return {"0_2048": b0, "0_2048_sem": se0, "2048_4096": b2, "2048_4096_sem": se2, "4096_8192": b4, "4096_8192_sem": se4, "0_8192": ba, "0_8192_sem": sea}


def cmd_msa2_longctx(args) -> int:
    from probes import recall_probe
    dev = args.device if torch.cuda.is_available() else "cpu"
    ev = np.load(args.eval_npy, mmap_mode="r")
    n_win = min(int(args.n_windows), len(ev) // 8192)
    buf_8k = np.asarray(ev[: n_win * 8192], dtype=np.uint8).reshape(n_win, 8192)
    prose = bytes(np.asarray(ev[:65536], dtype=np.uint8).tolist())
    pos_res = {
        "stage2_2k": _eval_8k_positional(args.ckpt_2k, buf_8k, dev, True),
        "3a_8k_dense": _eval_8k_positional(args.ckpt_3a, buf_8k, dev, False),
        "3b_8k_msa2": _eval_8k_positional(args.ckpt_3b, buf_8k, dev, False),
    }
    rec_res = {}
    for k, p, ds in [("stage2_2k", args.ckpt_2k, (200, 500, 1000)), ("3a_8k_dense", args.ckpt_3a, (200, 500, 1000, 2000, 4000, 6000)), ("3b_8k_msa2", args.ckpt_3b, (200, 500, 1000, 2000, 4000, 6000))]:
        m, _, _ = load_ckpt_model(p, dev)
        with amp_ctx(dev):
            rec_res[k] = {dk: {mk: round(float(mv), 4) for mk, mv in dv.items()} for dk, dv in recall_probe(m, prose, dev, distances=ds).items()}
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()
    sweep = []
    for M in (512, 1024, 2048, 4096, 8192, 16384):
        row = {"M_chunks": M, "approx_raw_kb": round(M * 4.57 / 1024.0, 1)}
        for name, factory in [
            ("dense_mha", lambda: WindowedAttention(384, 6, max(M, 16384), window=-1, qk_norm=True, zero_centered_norm=True)),
            ("dense_skvmqa", lambda: SharedKVMQAAttention(384, 6, max(M, 16384), kv_heads=1, kv_rope_dim=32, kv_nope_dim=96, qk_norm=True, zero_centered_norm=True)),
            ("msa2_sparse", lambda: MSA2BlockSparseAttention(384, 6, max(M, 16384), shared_kv_mqa=True, kv_heads=1, kv_rope_dim=32, kv_nope_dim=96, block_len=16, pool_factor=4, idx_heads=4, idx_dim=32, local_blocks=2, top_k_blocks=16, qk_norm=True, zero_centered_norm=True)),
        ]:
            try:
                mod = factory().to(device=dev, dtype=torch.bfloat16)
                x = torch.randn(1, M, 384, device=dev, dtype=torch.bfloat16, requires_grad=True)
                mod.eval()
                with torch.no_grad():
                    for _ in range(3):
                        mod(x)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    for _ in range(10):
                        mod(x)
                    torch.cuda.synchronize()
                    fwd_ms, fwd_mb = (time.perf_counter() - t0) / 10.0 * 1000.0, torch.cuda.max_memory_allocated() / 1e6
                mod.train()
                for rep in (2, 10):
                    if rep == 10:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        t0 = time.perf_counter()
                    for _ in range(rep):
                        mod.zero_grad(set_to_none=True)
                        x.grad = None
                        loss = mod(x).float().pow(2).mean()
                        aux = collect_msa2_aux_loss(mod)
                        (loss + aux if aux is not None else loss).backward()
                torch.cuda.synchronize()
                row[name] = {"fwd_ms": round(fwd_ms, 2), "fwd_mb": round(fwd_mb, 1),
                             "fwdbwd_ms": round((time.perf_counter() - t0) / 10.0 * 1000.0, 2), "fwdbwd_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1)}
                del mod, x
                torch.cuda.empty_cache()
            except torch.OutOfMemoryError:
                row[name] = {"oom": True}
                torch.cuda.empty_cache()
        sweep.append(row)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"eval_npy": args.eval_npy, "n_windows_8k": n_win, "positional_bpb": pos_res, "long_range_recall": rec_res, "crossover_sweep": sweep}, indent=2) + "\n")
    return 0


def cmd_roofline(args) -> int:
    ram_pre = host_ram_used_gib()
    if ram_pre > args.max_host_ram_gib:
        raise SystemExit(f"Host RAM {ram_pre:.2f} GiB > limit {args.max_host_ram_gib} GiB")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    fw = np.load(cache_path("fineweb_11500mb.train.npy"), mmap_mode="r")
    n_max, rng = len(fw) - args.block_size - 1, random.Random(args.seed)
    def get_batch():
        starts = [rng.randrange(n_max) for _ in range(args.batch_size)]
        return (torch.from_numpy(np.stack([fw[s : s + args.block_size] for s in starts]).astype(np.int64)).cuda(),
                torch.from_numpy(np.stack([fw[s + 1 : s + 1 + args.block_size] for s in starts]).astype(np.int64)).cuda())
    cfg = HNetV5Config(
        n_stages=1, d_outer=args.d_outer, d_inner=args.d_inner, stage0_pattern="A", stage0_window=16,
        stage0_encoder_layers=2, stage0_decoder_layers=2, stage0_downsample_factor=4.57,
        inner_pattern="A", inner_layers=args.inner_layers, inner_loops=args.inner_loops,
        inner_gate_init=1.0, inner_write_norm=True, loop_kv_sharing=True, loop_local_window=8,
        flex_attention=True, block_size=args.block_size, ffn_align=args.ffn_align,
        chunk_bucket=args.chunk_bucket, flex_kv_sharing=args.flex_kv_sharing, residual_fp32=args.residual_fp32,
    )
    model = HNetV5ByteLM(cfg).cuda()
    if args.fp8_mode != "none":
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        flt = lambda m, n: isinstance(m, torch.nn.Linear) and n.startswith("stage0.child.blocks.")  # noqa: E731
        convert_to_float8_training(model, config=(Float8LinearConfig.from_recipe_name("mxfp8_cublas") if args.fp8_mode == "mxfp8" else None), module_filter_fn=flt)
    model.prebuild_flex_masks(args.block_size)
    if args.compile_scope == "full":
        torch._dynamo.config.capture_scalar_outputs = not args.flex_kv_sharing
        if args.flex_kv_sharing:
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 16)
        train_model = torch.compile(model, mode=args.compile_mode, fullgraph=not args.flex_kv_sharing)
    else:
        model.inner.compile(dynamic=True, mode=args.compile_mode)
        train_model = model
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
        al = 0.03 * load_balancing_loss(p0, b0, cfg.stage0_downsample_factor) + 0.5 * chunk_rate_loss((b0.detach() + p0 - p0.detach()).mean(), 1.0 / cfg.stage0_downsample_factor)
        (loss + al).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return float(b0.float().mean().detach()), int(b0.bool().sum(1).max().detach())

    t_w = time.perf_counter()
    for _ in range(args.warmup):
        run_step(*get_batch())
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t_w
    torch.cuda.reset_peak_memory_stats()
    times_ms, keep0s, tmaxs = [], [], []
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
    mean_tmax = float(np.mean(tmaxs))
    outer_lin = sum(m.in_features * m.out_features for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "stage0.child.blocks." not in n)
    inner_lin = sum(m.in_features * m.out_features for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "stage0.child.blocks." in n)
    lin_fl = 6.0 * args.batch_size * (args.block_size * outer_lin + mean_tmax * cfg.inner_loops * inner_lin)
    tot_fl = lin_fl + 14.0 * args.batch_size * (4.0 * args.block_size * min(args.block_size, 17) * cfg.d_outer + cfg.inner_layers * mean_tmax * (0.5 * mean_tmax + (cfg.inner_loops - 1) * (0.5 * mean_tmax + min(mean_tmax, cfg.loop_local_window + 1))) * cfg.d_inner)
    tflops_tot = (tot_fl / (med_ms * 1e-3)) / 1e12
    rec = {"label": args.label, "bs": args.batch_size, "block_size": args.block_size, "n_params": model.n_params(),
           "warmup_s": round(warmup_s, 1), "median_ms": round(med_ms, 2), "kb_per_s": round((args.batch_size * args.block_size / (med_ms * 1e-3)) / 1000.0, 1),
           "mean_keep0": round(float(np.mean(keep0s)), 4), "mean_tmax": round(mean_tmax, 1), "tflops_total": round(tflops_tot, 2),
           "pytorch_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "host_ram_gb": round(host_ram_used_gib(), 2)}
    outp = Path(args.out_jsonl)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(rec, flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark CLI: decode, gb10, msa2-longctx, roofline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("decode")
    d.add_argument("--ckpt", default="runs/v16-cool/ckpt_0072000.pt")
    d.add_argument("--out", default="runs/v16-decode-bench/bench_decode_v16_compiled.json")
    d.add_argument("--prompt-lens", default="64,256,512,1024")
    d.add_argument("--gen-bytes", type=int, default=128)
    d.add_argument("--repeats", type=int, default=3)
    d.add_argument("--modes", default="eager_cached,eager_static,cudagraph,compile_inner_cudagraph,compile_all_cudagraph")
    d.add_argument("--eval-npy", default="data/processed/v5cache/fineweb_11500mb.eval.npy")
    d.add_argument("--device", default="cuda")

    g = sub.add_parser("gb10")
    g.add_argument("--preset", choices=["v15a", "v15a-wide"], default="v15a")
    g.add_argument("--out", default="runs/v15-bench/gemm_roofline.json")
    g.add_argument("--iters", type=int, default=80)

    ml = sub.add_parser("msa2-longctx")
    ml.add_argument("--ckpt-2k", default="runs/v17-s2-moe-perpass/ckpt_0015000.pt")
    ml.add_argument("--ckpt-3a", default="runs/v17-s3-ctx8k-dense/ckpt_0002000.pt")
    ml.add_argument("--ckpt-3b", default="runs/v17-s3-ctx8k-msa2/ckpt_0002000.pt")
    ml.add_argument("--eval-npy", default="data/processed/v5cache/fineweb_11500mb.eval.npy")
    ml.add_argument("--n-windows", type=int, default=32)
    ml.add_argument("--out", default="runs/v17-s3-ctx8k-msa2/bench_longctx.json")
    ml.add_argument("--device", default="cuda")

    r = sub.add_parser("roofline")
    r.add_argument("--label", required=True)
    r.add_argument("--d-outer", type=int, default=256)
    r.add_argument("--d-inner", type=int, default=896)
    r.add_argument("--inner-layers", type=int, default=5)
    r.add_argument("--inner-loops", type=int, default=4)
    r.add_argument("--batch-size", type=int, default=16)
    r.add_argument("--block-size", type=int, default=2048)
    r.add_argument("--compile-scope", choices=["inner", "full"], default="full")
    r.add_argument("--compile-mode", choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune"], default="default")
    r.add_argument("--ffn-align", type=int, default=0)
    r.add_argument("--chunk-bucket", type=int, default=1)
    r.add_argument("--flex-kv-sharing", action="store_true")
    r.add_argument("--residual-fp32", dest="residual_fp32", action="store_true", default=True)
    r.add_argument("--no-residual-fp32", dest="residual_fp32", action="store_false")
    r.add_argument("--fp8-mode", choices=["none", "float8", "mxfp8"], default="none")
    r.add_argument("--warmup", type=int, default=20)
    r.add_argument("--steps", type=int, default=50)
    r.add_argument("--seed", type=int, default=1337)
    r.add_argument("--roof-json", default="runs/v15-bench/gemm_roofline.json")
    r.add_argument("--roof-inner-label", default="v15_inner_ffn_actual")
    r.add_argument("--out-jsonl", default="runs/v15-bench/sweep_results.jsonl")
    r.add_argument("--max-host-ram-gib", type=float, default=88.0)

    args = ap.parse_args()
    return {"decode": cmd_decode, "gb10": cmd_gb10, "msa2-longctx": cmd_msa2_longctx, "roofline": cmd_roofline}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
