#!/usr/bin/env python3
"""Parity verification and decode throughput benchmark for v16 cached incremental decoding.

Benchmarks:
  - uncached (`sample_full_forward`, `P=256, gen=128`)
  - `eager_cached` (`incremental_v5.prefill` + `decode_step`)
  - `eager_static` (`StaticV16Decoder`, preallocated buffers, no graph)
  - `cudagraph` (`StaticV16Decoder` with 3 static CUDA graphs)
  - `compile_inner_cudagraph` (`_inner_step` compiled `fullgraph=True` + 3 CUDA graphs)
  - `compile_all_cudagraph` (`_enc_step/_inner_step/_dec_step` compiled + 3 CUDA graphs)

Usage:
    uv run --no-sync python experiments/train/bench_decode_v16.py \
        --ckpt runs/v16-cool/ckpt_0072000.pt \
        --out runs/v16-decode-bench/bench_decode_v16_compiled.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from incremental_graph import StaticV16Decoder  # noqa: E402
from incremental_v5 import DecodeState, decode_step, generate_bytes, prefill  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402
from sample_panel import sample_full_forward  # noqa: E402


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _amp_ctx(dev: torch.device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()


@torch.no_grad()
def bench_uncached(
    model: HNetV5ByteLM, prompt: bytes, gen_bytes: int, repeats: int, dev: torch.device
) -> dict:
    """Measure uncached `sample_full_forward` wall time and throughput."""
    _ = sample_full_forward(model, prompt, 16, temperature=0.7, top_p=0.9, seed=1337, device=dev)
    _sync(dev)

    times_s = []
    peak_mbs = []
    for r in range(repeats):
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        _sync(dev)
        t0 = time.perf_counter()
        _ = sample_full_forward(
            model, prompt, gen_bytes, temperature=0.7, top_p=0.9, seed=1337 + r, device=dev
        )
        _sync(dev)
        times_s.append(time.perf_counter() - t0)
        if dev.type == "cuda":
            peak_mbs.append(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))

    med_s = statistics.median(times_s)
    bps = gen_bytes / med_s
    return {
        "prompt_len": len(prompt),
        "gen_bytes": gen_bytes,
        "repeats": repeats,
        "total_ms": round(med_s * 1000.0, 2),
        "bytes_per_s": round(bps, 2),
        "tok_per_s": round(bps / 4.5, 2),
        "ms_per_byte": round((med_s * 1000.0) / gen_bytes, 3),
        "peak_mem_mb": round(max(peak_mbs), 1) if peak_mbs else None,
    }


class _EagerCachedAdapter:
    """Uniform prefill/decode_step wrapper around `incremental_v5`."""

    def __init__(self, model: HNetV5ByteLM, dev: torch.device):
        self.model = model
        self.dev = dev
        self.setup_s = 0.0
        self.state = DecodeState()
        self.n_chunk0 = 0
        self.last_was_boundary = False

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        self.state = DecodeState()
        with _amp_ctx(self.dev):
            lg = prefill(self.model, prompt_ids, self.state)
        self.n_chunk0 = self.state.n_chunk0
        self.last_was_boundary = False
        return lg

    @torch.no_grad()
    def decode_step(self, byte_id: int) -> torch.Tensor:
        pre = self.state.n_chunk0
        with _amp_ctx(self.dev):
            lg = decode_step(self.model, byte_id, self.state)
        self.n_chunk0 = self.state.n_chunk0
        self.last_was_boundary = self.n_chunk0 > pre
        return lg

    @torch.no_grad()
    def generate_bytes(self, prompt_ids: torch.Tensor, n_bytes: int, temperature: float = 0.0, top_p: float = 1.0, seed: int = 1337) -> bytes:
        pb = bytes(prompt_ids[0].tolist())
        return generate_bytes(self.model, pb, n_bytes, temperature=temperature, top_p=top_p, seed=seed, use_prefill=True)


def _sample_next(lg: torch.Tensor, g: torch.Generator) -> int:
    pr = torch.softmax(lg.float() / 0.7, dim=-1)
    sp, si = torch.sort(pr, descending=True, dim=-1)
    cs = torch.cumsum(sp, dim=-1)
    keep = (cs - sp) < 0.9
    keep[0] = True
    pr = torch.zeros_like(pr).scatter_(-1, si, sp * keep)
    pr = pr / pr.sum(dim=-1, keepdim=True)
    return int(torch.multinomial(pr, 1, generator=g).item())


@torch.no_grad()
def verify_decoder_parity(
    model: HNetV5ByteLM, decoder, ids_full: torch.Tensor, dev: torch.device, uncached_greedy_32: bytes
) -> dict:
    """Check prefill(128)+decode(64) parity vs full forward and 32B greedy match vs uncached."""
    P, D = 128, 64
    ids_p = ids_full[:, : P + D]
    with _amp_ctx(dev):
        full_logits, _, ios = model(ids_p, return_router_ios=True)
    b_full = ios[0][1][0].long().tolist()

    lg_p = decoder.prefill(ids_p[:, :P]).clone()
    inc = [lg_p]
    b_dec = []
    for t in range(P, P + D):
        lg_t = decoder.decode_step(int(ids_p[0, t].item())).clone()
        inc.append(lg_t)
        if not hasattr(decoder, "state"):
            b_dec.append(1 if decoder.last_was_boundary else 0)
    if hasattr(decoder, "state"):
        b_dec = list(decoder.state.b0)
    inc_t = torch.stack(inc)[:-1].float()
    target = full_logits[0, P - 1 : -1].float()
    diff = (inc_t - target).abs()
    argmax_agree = float((inc_t.argmax(-1) == target.argmax(-1)).float().mean().item())
    if hasattr(decoder, "state"):
        b_agree = sum(int(a == b) for a, b in zip(b_full, b_dec)) / max(len(b_full), 1)
    else:
        b_agree = sum(int(a == b) for a, b in zip(b_full[P:], b_dec)) / max(D, 1)

    cac_greedy = decoder.generate_bytes(ids_full[:, :128], 32, temperature=0.0, top_p=1.0, seed=0)
    exact_matches = sum(int(a == b) for a, b in zip(uncached_greedy_32, cac_greedy))
    first_diff = next((i for i, (a, b) in enumerate(zip(uncached_greedy_32, cac_greedy)) if a != b), None)
    return {
        "prefill_128_plus_64": {
            "max_abs_diff": round(float(diff.max().item()), 6),
            "mean_abs_diff": round(float(diff.mean().item()), 6),
            "argmax_agreement": round(argmax_agree, 6),
            "boundary_agreement": round(b_agree, 6),
        },
        "greedy_32B": {
            "exact_prefix_match": first_diff if first_diff is not None else 32,
            "exact_byte_matches": exact_matches,
            "full_match": uncached_greedy_32 == cac_greedy,
            "cached_text": cac_greedy.decode("utf-8", "replace"),
        },
    }


@torch.no_grad()
def profile_boundary_split(decoder, prompt_ids: torch.Tensor, n_steps: int, dev: torch.device) -> dict:
    logits = decoder.prefill(prompt_ids)
    g = torch.Generator(device=dev).manual_seed(999)
    nb_ms, bd_ms = [], []
    for _ in range(n_steps):
        nxt = _sample_next(logits, g)
        _sync(dev)
        t0 = time.perf_counter()
        logits = decoder.decode_step(nxt)
        _sync(dev)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if decoder.last_was_boundary:
            bd_ms.append(dt_ms)
        else:
            nb_ms.append(dt_ms)
    return {
        "n_non_boundary": len(nb_ms),
        "n_boundary": len(bd_ms),
        "non_boundary_median_ms": round(statistics.median(nb_ms), 3) if nb_ms else None,
        "boundary_median_ms": round(statistics.median(bd_ms), 3) if bd_ms else None,
    }


@torch.no_grad()
def bench_decoder_prompt(
    decoder, prompt_ids: torch.Tensor, gen_bytes: int, repeats: int, dev: torch.device
) -> dict:
    P = int(prompt_ids.shape[1])

    def _run_once(seed: int) -> tuple[float, float, float, float]:
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        g = torch.Generator(device=dev).manual_seed(seed)
        _sync(dev)
        t0 = time.perf_counter()
        logits = decoder.prefill(prompt_ids)
        _sync(dev)
        t_pf = time.perf_counter() - t0

        c0_before = decoder.n_chunk0
        _sync(dev)
        t1 = time.perf_counter()
        for _ in range(gen_bytes):
            nxt = _sample_next(logits, g)
            logits = decoder.decode_step(nxt)
        _sync(dev)
        t_dec = time.perf_counter() - t1
        keep0 = (decoder.n_chunk0 - c0_before) / max(gen_bytes, 1)
        peak_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0) if dev.type == "cuda" else 0.0
        return t_pf, t_dec, keep0, peak_mb

    _run_once(1337)  # warmup
    pf_s, dec_s, keep0s, peak_mbs = [], [], [], []
    for r in range(repeats):
        t_pf, t_dec, k0, pmb = _run_once(1337 + r)
        pf_s.append(t_pf)
        dec_s.append(t_dec)
        keep0s.append(k0)
        peak_mbs.append(pmb)

    med_pf = statistics.median(pf_s)
    med_dec = statistics.median(dec_s)
    med_tot = med_pf + med_dec
    dec_bps = gen_bytes / med_dec
    e2e_bps = gen_bytes / med_tot
    return {
        "prompt_len": P,
        "gen_bytes": gen_bytes,
        "repeats": repeats,
        "prefill_ms": round(med_pf * 1000.0, 2),
        "prefill_kb_s": round((P / 1024.0) / med_pf, 2),
        "decode_ms": round(med_dec * 1000.0, 2),
        "decode_bytes_per_s": round(dec_bps, 2),
        "decode_tok_per_s": round(dec_bps / 4.5, 2),
        "decode_ms_per_byte": round((med_dec * 1000.0) / gen_bytes, 3),
        "decode_keep0": round(statistics.median(keep0s), 4),
        "total_ms": round(med_tot * 1000.0, 2),
        "e2e_bytes_per_s": round(e2e_bps, 2),
        "peak_mem_mb": round(max(peak_mbs), 1) if dev.type == "cuda" else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v16-cool/ckpt_0072000.pt")
    ap.add_argument("--out", default="runs/v16-decode-bench/bench_decode_v16_compiled.json")
    ap.add_argument("--prompt-lens", default="64,256,512,1024")
    ap.add_argument("--gen-bytes", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--modes", default="eager_cached,eager_static,cudagraph,compile_inner_cudagraph,compile_all_cudagraph")
    ap.add_argument("--eval-npy", default="data/processed/v5cache/fineweb_11500mb.eval.npy")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = build_cfg(ck)
    model = HNetV5ByteLM(cfg).to(dev)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    assert model.supports_incremental, f"Checkpoint does not report supports_incremental=True: {args.ckpt}"

    arr = np.load(args.eval_npy, mmap_mode="r")
    stream = torch.from_numpy(np.asarray(arr[:2048], dtype=np.int64)).unsqueeze(0).to(dev)
    prompt_lens = [int(x.strip()) for x in args.prompt_lens.split(",") if x.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    print(
        f"bench_decode_v16: ckpt={args.ckpt} (step={ck.get('step')}, params={model.n_params():,}, "
        f"device={dev}, modes={modes})",
        flush=True,
    )

    unc_greedy_32 = sample_full_forward(
        model, bytes(arr[:128].tolist()), 32, temperature=0.0, top_p=1.0, seed=0, device=dev
    )
    uncached = bench_uncached(model, bytes(arr[:256].tolist()), args.gen_bytes, repeats=2, dev=dev)
    print(
        f"Uncached P=256: {uncached['bytes_per_s']:.1f} B/s ({uncached['tok_per_s']:.1f} tok/s), "
        f"{uncached['ms_per_byte']:.2f} ms/B, peak={uncached['peak_mem_mb']} MB",
        flush=True,
    )

    results_by_mode: dict[str, dict] = {}
    eager_p256_bps = None

    for mode in modes:
        print(f"\n--- Mode: {mode} ---", flush=True)
        try:
            if mode == "eager_cached":
                dec = _EagerCachedAdapter(model, dev)
            else:
                dec = StaticV16Decoder(model, mode=mode, max_bytes=2048, device=dev)
            parity = verify_decoder_parity(model, dec, stream, dev, unc_greedy_32)
            split = profile_boundary_split(dec, stream[:, :256], args.gen_bytes, dev)
            rows = []
            for P in prompt_lens:
                row = bench_decoder_prompt(dec, stream[:, :P], args.gen_bytes, args.repeats, dev)
                row["speedup_vs_uncached_decode"] = round(row["decode_bytes_per_s"] / uncached["bytes_per_s"], 2)
                if mode == "eager_cached" and P == 256:
                    eager_p256_bps = row["decode_bytes_per_s"]
                if eager_p256_bps is not None and P == 256:
                    row["speedup_vs_eager_cached_decode"] = round(row["decode_bytes_per_s"] / eager_p256_bps, 2)
                rows.append(row)

            p256 = next((r for r in rows if r["prompt_len"] == 256), rows[0])
            print(
                f"  setup={dec.setup_s:.2f}s | parity argmax={parity['prefill_128_plus_64']['argmax_agreement']:.3f} "
                f"bd={parity['prefill_128_plus_64']['boundary_agreement']:.3f} "
                f"greedy={parity['greedy_32B']['exact_byte_matches']}/32 | "
                f"nb={split['non_boundary_median_ms']:.3f}ms bd={split['boundary_median_ms']:.3f}ms | "
                f"P=256 {p256['decode_bytes_per_s']:.1f} B/s ({p256['decode_tok_per_s']:.1f} tok/s, "
                f"{p256['speedup_vs_uncached_decode']:.2f}x vs unc)",
                flush=True,
            )
            results_by_mode[mode] = {
                "status": "ok",
                "setup_s": round(dec.setup_s, 3),
                "parity": parity,
                "boundary_split_P256": split,
                "rows": rows,
            }
            del dec
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            tb = traceback.format_exc(limit=4)
            print(f"  FAILED: {exc}\n{tb}", flush=True)
            results_by_mode[mode] = {"status": "failed", "error": repr(exc), "traceback": tb}
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    payload = {
        "ckpt": args.ckpt,
        "step": ck.get("step"),
        "n_params": model.n_params(),
        "device": str(dev),
        "uncached_greedy_32B_text": unc_greedy_32.decode("utf-8", "replace"),
        "uncached_P256": uncached,
        "modes": results_by_mode,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
