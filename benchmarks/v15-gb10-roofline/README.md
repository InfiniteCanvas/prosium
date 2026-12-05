# v15 (48.66M) GB10 Compute-Saturation & Roofline Benchmark

Measured **2026-12-04** on ASUS Ascent GX10 (`NVIDIA GB10`, `torch 2.15.0+cu132`, `sm_121a`, `121 GiB` unified RAM) on the locked `v15a` (`48,661,632` params) architecture (`n_stages=1`, `d_outer=256`, `d_inner=896`, `stage0: 2+2 enc/dec window=16`, `inner: L=5, R=4, write_norm, kv_sharing window=8, flex_attention`).

## 1. Local GB10 BF16 GEMM Roofline

Source: [`gemm_roofline.json`](./gemm_roofline.json) (`bench_gb10.py`, `2307 MHz` sustained SM clocks @ `72.7–87.6 W`, `3003 MHz` max, zero throttling).

| Shape Label | Dimensions `(M × K × N)` | Median (ms) | Sustained BF16 TFLOP/s |
| --- | --- | ---: | ---: |
| Board ceiling reference | `8192 × 8192 × 8192` | `11.468` | **`95.88`** |
| `v15` inner FFN (requested) | `28672 × 896 × 3200` | `2.344` | **`70.14`** |
| `v15` inner FFN (actual SwiGLU) | `28672 × 896 × 2176` | `1.622` | **`68.93`** |
| `v15` Stage-0 FFN (requested) | `131072 × 256 × 896` | `1.532` | **`39.26`** |
| `v15` Stage-0 FFN (actual SwiGLU) | `131072 × 256 × 640` | `1.089` | **`39.44`** |

## 2. Top-15 CUDA Kernels (`bs=32`, Pre-`flex_kv_sharing`)

Source: [`profile_top15.txt`](./profile_top15.txt) (`Self CUDA time total: 739.174 ms`):
- `aten::mm`: `282.981 ms` (`38.28%`, `372` calls — `cutlass_80` / `nvjet_sm121_tst_mma_*` GEMMs)
- `aten::_efficient_attention_backward` (`125.139 ms`, `16.93%`, `15` calls, `fmha_cutlassB_bf16_aligned_64x64_k64_sm80`) + `aten::_efficient_attention_forward` (`37.749 ms`, `5.11%`, `15` calls) = **`22.04%`** (`162.89 ms`) in explicit-mask SM80 Cutlass attention for `loop_kv_sharing` passes `r=1..3`
- Triton fused SwiGLU backward/forward (`26.128 ms` / `3.53%`, `19.819 ms` / `2.68%`)

Replacing explicit-mask Cutlass attention with opt-in `--flex-kv-sharing --chunk-bucket 128` (`attention_flex.py`) cut `kv_sharing` fwd+bwd from `8.60–11.36 ms` to `2.81–3.12 ms` (**~3.1×** faster per call) and eliminated `[M, 2M]` mask allocation.

## 3. Benchmark Ladder (`48.66M`, `block_size=2048`, `ga=1`)

Source: [`sweep_results.jsonl`](./sweep_results.jsonl) (`20`-step warmup so `keep0 ≈ 0.220` / `tmax ≈ 508–543`, `50` timed steps on `fineweb_11500mb.train.npy`). `% GEMM Roof` is `% of 68.93 TFLOP/s` inner FFN roof (`% of 95.88 TFLOP/s` board roof in parens). Speedup is vs `B0-inner` (`79.9 KB/s`).

| Stage | bs | ms/step | KB/s | ~TFLOP/s (tot / lin) | % GEMM Roof | PyTorch GB | Host RAM GiB | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0-inner` (`inner`, `fp32res`, `align=0`) | 16 | 410.32 | 79.9 | 24.44 / 23.12 | 35.5% (25.5%) | 10.22 | 45.70 | 1.00× |
| `B1-full` (`full`, `fp32res`, `align=0`) | 16 | 416.67 | 78.6 | 24.12 / 22.82 | 35.0% (25.2%) | 11.37 | 45.85 | 0.98× |
| `B2-align128` (`full`, `fp32res`, `align=128`) | 16 | 422.07 | 77.6 | 23.85 / 22.56 | 34.6% (24.9%) | 11.28 | 44.95 | 0.97× |
| `B3-bf16res` (`full`, `bf16res`, `align=128`) | 16 | 363.34 | 90.2 | 27.62 / 26.13 | 40.1% (28.8%) | 10.28 | 42.66 | 1.13× |
| `C2-bs32` (`B3` config) | 32 | 715.82 | 91.6 | 29.18 / 27.54 | 42.3% (30.4%) | 23.44 | 63.01 | 1.15× |
| `C2-bs64` (`B3` config) | 64 | 1365.90 | 96.0 | 29.96 / 28.31 | 43.5% (31.2%) | 38.52 | 81.51 | 1.20× |
| `C2-flexkv-bs32` (`+flex-kv, bucket=64`) | 32 | 593.24 | 110.5 | 35.01 / 33.06 | 50.8% (36.5%) | 23.53 | 62.17 | 1.38× |
| `C2-flexkv-bs64` (`+flex-kv, bucket=64`) | 64 | 1059.56 | 123.7 | 38.60 / 36.48 | 56.0% (40.3%) | 32.07 | 63.75 | 1.55× |
| **`C2-flexkv128-bs64` (`+flex-kv, bucket=128`)** | **64** | **1054.22** | **124.3** | **38.78 / 36.65** | **56.3% (40.4%)** | **37.23** | **65.15** | **1.56×** |
| `C2-flexkv128-bs96` (`>88 GiB` stop) | 96 | 1856.34 | 105.9 | 34.61 / 32.62 | 50.2% (36.1%) | 63.27 | **111.27** | 1.33× |
| `C3-maxauto-nocg-bs64` (`warmup 1840.6s`) | 64 | 1046.59 | 125.2 | 39.09 / 36.94 | 56.7% (40.8%) | 37.23 | 68.17 | 1.57× |
| `C3-reduceov-bs64` (`9` CG sizes warn) | 64 | 1064.66 | 123.1 | 38.38 / 36.27 | 55.7% (40.0%) | 37.23 | 63.93 | 1.54× |
| `C4-fp8-bs64` (`torchao float8` inner) | 64 | 1323.31 | 99.0 | 31.06 / 29.34 | 45.1% (32.4%) | 29.33 | 49.32 | 1.24× |

- `MXDynamicActivationMXWeightConfig` (MXFP8) raised `AssertionError: unsupported` on `sm_121a`. `torchao` was cleanly removed.
- On `d=256/896`, `ffn_align=128` matches legacy 64-rounding (`640` and `2176`, `48,661,632` params).

## 4. 500-Step Stability A/B & Triple-Combo (`L=5, R=4, write_norm, kv8`)

500 steps on `fineweb_11500mb` (`bs=64`, `seed=1337`, zero NaN/Inf). Uniform floor `5.5452` nats (`past_uniform_floor == False` everywhere).

- **`stab-fp32` (`residual_fp32=True`):**
  - Trainer eval@499 `2.2258` bpb; 64 KB `probe_abl`: **`1.4741` nats (`2.1267` bpb)** ([`stab_fp32_probe_abl_64k.json`](./stab_fp32_probe_abl_64k.json)), `gate_zero=-1.5829 ± 0.0101`, `resample=-0.0221 ± 0.0017`, `n4-n1=-0.14433 ± 0.00290` nats.
  - `probe_pass_norms` ([`stab_fp32_probe_pass_norms.json`](./stab_fp32_probe_pass_norms.json)): `step_rms=[1.0052, 1.0061, 1.0066, 1.0084]`, `m_rms=1.0366→3.9737`, `cos_prev=0.38095→0.99918`.
- **`stab-bf16` (`--no-residual-fp32`):**
  - Trainer eval@499 `2.2168` bpb (`105.3 KB/s` steady mean across steps `100..475`); 64 KB `probe_abl`: **`1.4661` nats (`2.1151` bpb, `−0.0116` better)** ([`stab_bf16_probe_abl_64k.json`](./stab_bf16_probe_abl_64k.json)), `gate_zero=-1.6271 ± 0.0142`, `resample=-0.0461 ± 0.0026`, `n4-n1=-0.20038 ± 0.00648` nats.
  - `probe_pass_norms` ([`stab_bf16_probe_pass_norms.json`](./stab_bf16_probe_pass_norms.json)): `step_rms=[1.0042, 1.0056, 1.0060, 1.0073]`, `m_rms=0.9831→3.8172`, `cos_prev=0.27766→0.99793`.

## 5. Exact `--resume` Verification & Wall-Clock Projection

- Fixed `train_v5.py` off-by-one (`start = int(ck["step"])`), preserved `_mult` across `opt.load_state_dict`, saved/restored `cuda_rng`/`py_rng`/`np_rng`, and added `--stop-step`. Forking from `ckpt_0000100.pt` matched uninterrupted training: step `100` `3.030053` (`diff=0.000e+00`), step `101` `diff=3.815e-6`, step `105` `diff=1.478e-5`, step `109` `diff=3.743e-5` (exact LR `2.00e-04`).
- **8 GB `v15a` projection locally on GB10:** `17.9 h` at pure step median (`124.3 KB/s`), or **~`22.2 h`** end-to-end at `105.3 KB/s` mean including ~`5%` eval/probe/ckpt overhead. Run `v15a` locally; save Colab A100 CUs for ~`150M` `v15b`.

## 6. Width vs Depth Check: `v15a-wide` (`256/1024, L=4, R=4, 50.02M`)

Matched comparison of **`v15a-wide`** (`--d-outer 256 --d-inner 1024 --inner-layers 4 --inner-loops 4 --ffn-align 128`, `50,021,632` params, `16` inner heads × `64`, SwiGLU hidden `2432`) against **`v15a`** (`256/896, L=5, R=4`, `48,661,632` params, `14` inner heads × `64`, SwiGLU hidden `2176`). Sources: [`wide_gemm_roofline.json`](./wide_gemm_roofline.json), [`wide_sweep_results.jsonl`](./wide_sweep_results.jsonl), [`stab_bf16_wide_probe_abl_64k.json`](./stab_bf16_wide_probe_abl_64k.json), [`stab_bf16_wide_probe_pass_norms.json`](./stab_bf16_wide_probe_pass_norms.json).

| Metric | `v15a` (`256/896, L=5, R=4`) | `v15a-wide` (`256/1024, L=4, R=4`) |
| --- | ---: | ---: |
| Inner FFN GEMM Roof (BF16) | `68.93` TFLOP/s (`28672×896×2176`) | **`76.70`** TFLOP/s (`28672×1024×2432`) |
| Roofline `bs=32` (`ms/step` / `KB/s` / `Host RAM`) | `593.24` / `110.5` / `62.17 GiB` | `619.52` / `105.8` / `43.53 GiB` |
| Roofline `bs=64` (`ms/step` / `KB/s` / `TFLOP/s`) | **`1054.22`** / **`124.3`** / **`38.78`** | `1196.73` / `109.5` (`-11.9%`) / `35.57` |
| Roofline `bs=64` (`PyTorch GB` / `Host RAM`) | **`37.23 GB`** / **`65.15 GiB`** | `39.11 GB` / `67.72 GiB` |
| Trainer steady `KB/s` (`steps >= 100`, mean / med) | `105.26` / `105.17` | `109.75` / `109.39` (`+4.27%`) |
| 8 GB projection (`+5%` trainer / pure roofline) | `22.17 h` / **`17.88 h`** | `21.26 h` / `20.29 h` |
| 500-step `eval@499` / 64 KB `full_bpb` | **`2.2168`** / **`2.1151`** (`1.4661` nats) | `2.2207` / `2.1209` (`1.4701` nats, `+0.0058`) |
| 64 KB `gate_zero` / `resample` / `n4-n1` (nats) | **`-1.6271`** / **`-0.0461`** / **`-0.20038`** | `-1.3405` / `-0.0348` / `-0.15935` |
| `probe_pass_norms` `init_rms` / `cos_prev` (p1..4) | `0.50121` / **`[0.2777, 0.9354, 0.9908, 0.9979]`** | `0.47743` / `[0.3151, 0.9532, 0.9941, 0.9986]` |

**Verdict — Keep `v15a` (`256/896, L=5, R=4`):** Although `v15a-wide`'s isolated `28672×1024×2432` GEMM gained `+11.3%`, end-to-end controlled `bs=64` roofline throughput fell `-11.9%` (`109.5` vs `124.3 KB/s`), trainer steady-state gain was only `+4.27%` (`< +5%` tiebreaker bar), and `v15a-wide` trailed on 64 KB FineWeb (`+0.0058` bpb), `eval@499` (`+0.0039` bpb), `resample` (`−0.0348` vs `−0.0461`), and `n4−n1` (`−0.15935` vs `−0.20038`). No 2,000-step tiebreaker needed.
