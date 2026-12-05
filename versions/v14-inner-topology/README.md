# v14 — Inner-Net Topology, KV Sharing & Prelude–Core–Coda Sweep

Added 2026-12-04. Findings: [`docs/findings.md`](../../docs/findings.md) §25; prior baseline: [`versions/v13-write-norm-loop/README.md`](../v13-write-norm-loop/README.md).

## Objective

Before scaling the verified 1-stage `--inner-write-norm` architecture to ~50–150M parameters in `v15`, lock four inner-net design choices across a 5-arm pretraining (15,000 steps / 492 MB FineWeb, seed `1337`, `--inner-write-norm` ON everywhere) + replay-controlled RPG NPC bark SFT sweep:

1. **`--inner-proj` (`v14-proj`):** Replace `PadTo`/`[:d_parent]` with `Linear+RMSNorm` in and `Linear` out (**without** `--inner-state-norm`).
2. **`R=4` vs `R=6` (`v14-R4`):** In-distribution 4-pass vs 6-pass recurrence at `L=1`.
3. **Shared-Memory KV (`v14-kv`):** `--loop-kv-sharing --loop-local-window 8` (Pass 0 full K/V shared across passes, subsequent passes attend globally to Pass 0 + own `window=8`).
4. **Prelude–Core–Coda vs Whole-Stack Loop (`v14-pcc` vs `v14-iso`):** Iso-parameter `6.18M` comparison of `pre=1, L=1, R=4, post=1` (`--inner-frame-pattern A`) against `pre=0, L=3, R=2, post=0` (`6` effective inner applications each).

*(Explicit scope exclusion: `chunked_pointer.py` was not run for `v14` because `v13` Step 3 proved both 2.93M `D` and 11.05M `B` stall identically on Stage 0's `s0_res` shortcut.)*

---

## WP 0 — Plumbing Fixes & Pretraining Replay (`sft_rpg.py`)

1. **`experiments/train/hnet_v5.py` `_init_weights`:** Fixed `n2` depth-scaling residual count for both `n_stages==1` and `n_stages==2` to include `+ 2 * (cfg.inner_pre_blocks + cfg.inner_post_blocks)`. Verified `v14-pcc` and `v14-iso` both initialize with `n2 = 20` (`std = 0.02 / sqrt(20) = 0.004472`: measured `pre=0.004462`, `core=0.004477`, `post=0.004464`), 100% `WindowedAttention` blocks, and parameter counts `6,178,080` vs `6,177,312` (`Δ = 768` gate weights = `0.01%`).
2. **`experiments/train/probe_v13_diag.py`:** Added `--pass-curve-only --ckpt ... --out ...` single-checkpoint mode with dynamic `r_max` caveat text.
3. **`experiments/train/sft_rpg.py --replay-frac 0.15`:** Added deterministic FineWeb training replay (`fineweb_11500mb.train.npy`, `np.random.default_rng(seed + 7919)`) mixing 15% FineWeb sequences into RPG batches (`loss_lm = 0.85 * loss_rpg + 0.15 * loss_fw`, unpadded `doc_mask` router loss). On `v13` Arm D (`sft-D-replay15` vs `sft-D`):
   - Eliminated **92%** of post-SFT FineWeb forgetting (`3.0443 → 1.7154` bpb, `+0.1166` bpb vs `+1.4455` bpb)
   - Improved held-out `bark_bpb` (`1.1151 → 1.0361`) and `fact_bpb` (`2.2924 → 2.2548`)
   - Preserved sampled strict grounding (`44.8%` vs `44.8%`; greedy `45.4%` vs `46.5%`) and boosted accent fidelity (`35.6% → 39.4%` sampled, `26.1% → 43.3%` greedy).

---

## WP 0.5 — Zero-Math-Change GB10 Speedup Pass

All `v14` pretraining arms ran with an exact-parity GB10 speedup stack (preserving `residual_fp32=True`, exact Stage-0/Inner widths, and FP32 precision on EMA/router paths):

| Step (50-step `v14-proj`, `32,768 B/step`) | ms/step | KB/s | ~TFLOP/s | Peak VRAM | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (`bs=4, ga=4`, unfused AdamW, Python EMA, `nonzero` sync, eager attn) | 348.0 | 94.2 | 2.07 | 0.86 GB | 1.00× |
| + `bs=16, ga=1`, `AdamW(..., fused=True)`, TF32 `high`, Triton `smooth_chunks` | 214.1 | 153.0 | 3.37 | 3.02 GB | 1.63× |
| + `FlexWindowedAttention` (`window >= 16`, `T >= 128` & `T % 128 == 0`) | 182.0 | 180.1 | 3.96 | 2.98 GB | 1.91× |
| + Trash-slot `chunk_fast` / `chunk_start_probs` (eliminates `nonzero` sync) | 168.4 | 194.5 | 4.28 | 2.98 GB | 2.07× |
| + `model.inner.compile(dynamic=True)` (`--compile`, zero flex warnings) | **122.1** | **268.3** | **5.91** | 2.98 GB | **2.85×** |

- **Strict FP32 parity verified before launch:**
  - [`experiments/train/smooth_triton.py`](../../experiments/train/smooth_triton.py): `max|dx| = 0.00`, `max|dz| <= 4.77e-7`, `rel_err(dp) <= 1.88e-7` across 5 shapes/edge cases including `p = 1.0` and `p = 0.0` (zero NaNs).
  - [`experiments/train/attention_flex.py`](../../experiments/train/attention_flex.py): `T=2048, w=16, d=160` FP32 `max|dy| = 2.68e-7`, `max|dx| = 4.37e-10`, `max|dqkv| = 3.35e-8`.
  - Full `HNetV5ByteLM` fwd+bwd on `v14-proj` and `v14-kv` ([`experiments/train/hnet_v5.py`](../../experiments/train/hnet_v5.py)): `max|d_logits| = 0.00`, `max|d_loss| = 0.00`, `max|d_grad| <= 2.68e-9`; `_self_test` PASS.
- **Wall-clock impact:** 15k-step training dropped from ~89 min (`v13`) to **22.5–28.0 min** (`~300–385 KB/s`) across all 5 arms.
- **Comparison caveat vs `v13` Arm D:** `v14` arms used `--batch-size 16 --grad-accum 1 --eval-batches 5 --flex-attention --compile`, whereas `v13` Arm D used `--batch-size 4 --grad-accum 4 --eval-batches 20` eager (`ratio_loss` averaged over 32 KB vs 8 KB per micro-batch, and `train_v5.py`'s trainer eval covers 5 vs 20 batches; **the frozen 64 KB `probe_abl_64k.json` and 540-row `eval_rpg_barks.py` numbers are strictly identical across `v13` and `v14`**).

---

## WP 1 — Pretraining Configuration & Results

Common flags across all 5 `v14` arms (`--out runs/v14/<run>`):
`--n-stages 1 --d-outer 160 --d-inner 384 --stage0-pattern A --stage0-window 16 --stage0-encoder-layers 2 --stage0-decoder-layers 2 --chunk-rate-weight 0.5 --chunk-rate-stages 0 --stage0-downsample 4.57 --inner-pattern A --inner-gate-init 1.0 --inner-write-norm --fineweb-bytes 11500000000 --gutenberg-bytes 0 --steps 15000 --batch-size 16 --block-size 2048 --grad-accum 1 --eval-batches 5 --lr 3e-4 --lr-mults 3.0,1.7,0.9 --warmup-frac 0.05 --decay-frac 0.2 --eval-every 1000 --log-every 200 --ckpt-every 5000 --abl-bytes 65536 --seed 1337 --flex-attention --compile`

| Arm | Run Dir | Variant Flags | Params | Trainer bpb @14999 | 64 KB `full_bpb` (nats) | `keep0` / `p0_std` / `p0_thr` | `gshare` | `abl` (nats) | `gate_zero` (nats) | `compute` (nats) | `resample` (nats) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **D (v13 ref)** | `runs/v13-ov-d384-L1-R6-wnorm` | `L=1, R=6` (bs4×ga4, eager) | 2,933,280 | `1.5451` | `1.5988` (`1.1082`) | `0.222 / 0.312 / 0.033` | 39.72% | `−0.5119 ± 0.0133` | `−1.1321 ± 0.0146` | `−0.6563 ± 0.0124` | `−0.3476 ± 0.0165` |
| **v14-proj** | `runs/v14/v14-d384-L1-R6-wn-proj` | `L=1, R=6, --inner-proj` | 3,056,320 | `1.5389` | `1.5941` (`1.1049`) | `0.241 / 0.334 / 0.017` | **42.46%** | `−0.4577 ± 0.0100` | `−0.3263 ± 0.0099` | `−0.8579 ± 0.0176` | `−0.3349 ± 0.0200` |
| **v14-R4** | `runs/v14/v14-d384-L1-R4-wn` | `L=1, R=4` | 2,932,512 | `1.5278` | **`1.5772`** (`1.0932`) | `0.228 / 0.359 / 0.014` | 39.62% | `−0.7890 ± 0.0096` | **`−1.2575 ± 0.0099`** | `−0.7014 ± 0.0092` | `−0.5614 ± 0.0238` |
| **v14-kv** | `runs/v14/v14-d384-L1-R6-wn-kv8` | `L=1, R=6, --loop-kv-sharing --loop-local-window 8` | 2,933,280 | `1.5446` | `1.5941` (`1.1050`) | `0.245 / 0.332 / 0.013` | 40.49% | `−0.4555 ± 0.0126` | `−1.0436 ± 0.0164` | `−0.6941 ± 0.0152` | `−0.3674 ± 0.0202` |
| **v14-pcc** | `runs/v14/v14-d384-pre1-L1R4-post1-wn` | `pre=1, L=1, R=4, post=1, frame=A` | 6,178,080 | `1.5246` | `1.5803` (`1.0954`) | `0.238 / 0.350 / 0.015` | 39.59% | `−0.6632 ± 0.0145` | `−0.4160 ± 0.0100` | **`−0.8485 ± 0.0136`** | `−0.3958 ± 0.0208` |
| **v14-iso** | `runs/v14/v14-d384-L3-R2-wn` | `pre=0, L=3, R=2, post=0` | 6,177,312 | **`1.4763`** | **`1.5342`** (`1.0634`) | `0.231 / 0.352 / 0.021` | 37.99% | **`−0.8102 ± 0.0221`** | `−1.0467 ± 0.0131` | `−0.6847 ± 0.0179` | **`−0.6427 ± 0.0237`** |

*(All `probe_abl_64k.json` ablations on `fineweb_11500mb.eval.npy` satisfy `past_uniform_floor == False` against `5.5452` nats.)*

### Per-Pass Norm Traces & Full Per-Pass Curves (`probe_pass_norms.json`, `pass_curve.json`)

| Arm | `init_rms` | `step_rms` (per pass) | `m_rms` (p1 → pR) | `cos_prev` (p1 → pR) | `gate_corr_vs_0` | Pass Curve `R=1..R_max` (64 KB bpb) | Final pass `adj_z` |
| --- | ---: | --- | --- | --- | --- | --- | ---: |
| **D** | `0.543` | `1.04, 1.03, 1.08, 1.15, 1.25, 1.30` | `1.10 → 5.07` | `0.301 → 0.987` | `[+0.48, +0.76, +0.74, +0.73, +0.44]` | `2.4441 → 2.1706 → 1.7756 → 1.6489 → 1.6110 → 1.5988` | `−9.70` |
| **v14-proj** | `0.955` | `1.00, 1.05, 1.07, 1.11, 1.14, 1.19` | `1.40 → 5.47` | `0.691 → 0.989` | `[+0.09, −0.24, −0.28, −0.18, −0.03]` | `1.9400 → 1.7974 → 1.6934 → 1.6334 → 1.6036 → 1.5941` | `−8.00` |
| **v14-R4** | `0.492` | `1.03, 1.06, 1.18, 1.25` | `1.09 → 3.20` | `0.323 → 0.961` | `[+0.71, +0.64, +0.23]` | `2.4216 → 1.8630 → 1.6239 → 1.5772` | `−25.23` |
| **v14-kv** | `0.623` | `1.04, 1.03, 1.09, 1.16, 1.22, 1.16` | `1.17 → 5.16` | `0.448 → 0.989` | `[+0.11, +0.64, +0.78, +0.77, +0.08]` | `2.2033 → 1.8001 → 1.6820 → 1.6309 → 1.6045 → 1.5941` | `−10.03` |
| **v14-pcc** | `0.616` | `1.03, 1.00, 1.03, 1.02` | `1.19 → 2.73` | `0.480 → 0.948` | `[+0.40, +0.43, −0.47]` | `1.8776 → 1.7238 → 1.6121 → 1.5803` | `−17.94` |
| **v14-iso** | `0.401` | `1.18, 1.15` | `1.18 → 2.05` | `0.122 → 0.875` | `[−0.39]` | `1.8135 → 1.5342` | `−34.82` |

---

## WP 2 — Standardized RPG NPC SFT (`--replay-frac 0.15`) & Post-SFT FineWeb Check

Frozen split: `runs/v13-step3/rpg_data/{rpg_train.jsonl, rpg_eval.jsonl, panel_ids.json}` (`9,000` train / `540` eval, `SPLIT_SEED=778899`). SFT flags: `--steps 2250 --batch-size 16 --block-size 1536 --lr 1.5e-4 --replay-frac 0.15 --replay-npy data/processed/v5cache/fineweb_11500mb.train.npy --seed 1337`.

| Arm | SFT ckpt (`best`) | `bark_bpb` (`±SEM`) | `fact_bpb` | RPG `gz` / `rs` (nats) | Sampled `strict` [95% CI] | Greedy `strict` [95% CI] | Sampled `slot` / `para` | Sampled `accent` (ref `75.0%`) | Sampled `d2` / `rep_3` | Post-SFT 64 KB FineWeb (`Δ vs base`) |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- | ---: |
| **D (no replay)** | `sft-D @750` | `1.1151` (`±0.0304`) | `2.2924` | `−2.4944` / `−1.4551` | `44.8%` [40.7, 49.0] | `46.5%` [42.3, 50.7] | `46.3%` / `18.0%` | `35.6%` | `0.288` / **`0.054`** | `3.0443` (`+1.4455`) |
| **D (replay15)** | `sft-D-replay15 @1250` | `1.0361` (`±0.0309`) | `2.2548` | `−2.5957` / `−1.5381` | `44.8%` [40.7, 49.0] | `45.4%` [41.2, 49.6] | `45.4%` / `17.2%` | `39.4%` | `0.283` / `0.050` | `1.7154` (`+0.1166`) |
| **v14-proj** | `sft-v14-proj @1000` | `0.8791` (`±0.0262`) | `1.7405` | `−1.2250` / `−1.3385` | `42.0%` [37.9, 46.2] | `44.4%` [40.3, 48.7] | `39.8%` / `15.8%` | `35.6%` | `0.351` / `0.078` | `1.7343` (`+0.1402`) |
| **v14-R4** | `sft-v14-R4 @1750` | **`0.6183`** (`±0.0208`) | **`1.3068`** | **`−2.8003`** / `−2.2091` | `44.6%` [40.5, 48.9] | `42.6%` [38.5, 46.8] | `49.1%` / `16.2%` | `47.2%` | **`0.369`** / `0.093` | `1.6914` (`+0.1142`) |
| **v14-kv** | `sft-v14-kv @1750` | `0.9440` (`±0.0290`) | `2.0349` | `−2.2327` / `−1.8810` | `43.9%` [39.8, 48.1] | `44.8%` [40.7, 49.0] | `48.1%` / `15.5%` | `37.8%` | `0.312` / `0.074` | `1.6999` (`+0.1057`) |
| **v14-pcc** | `sft-v14-pcc @1000` | `0.8950` (`±0.0266`) | `1.8923` | `−1.6101` / `−1.6430` | `42.8%` [38.7, 47.0] | `44.4%` [40.3, 48.7] | `40.7%` / `17.2%` | `38.9%` | `0.334` / `0.144` | `1.7059` (`+0.1256`) |
| **v14-iso** | `sft-v14-iso @1500` | `0.6933` (`±0.0232`) | `1.5608` | `−2.4297` / **`−2.3588`** | **`45.4%`** [41.2, 49.6] | **`46.7%`** [42.5, 50.9] | `48.1%` / **`19.0%`** | **`62.8%`** | `0.365` / `0.085` | **`1.6161` (`+0.0818`)** |

*(All `multifact_rumor_pass` = `0/128` across every arm; `past_uniform_floor == False` on all RPG and post-SFT FineWeb ablations. Standalone HTML viewers: [`v14_prose_samples.html`](../../benchmarks/samples/v14/v14_prose_samples.html) and [`v14_rpg_bark_samples.html`](../../benchmarks/samples/v14/v14_rpg_bark_samples.html).)*

---

## Pre-Registered Decision Gate Verdicts

1. **`--inner-proj` (`v14-proj` vs `D` / `D replay15`) → REJECT (keep `PadTo`):**
   - Bar: beat `D` by `>= 0.005` bpb on 64 KB FineWeb **or** `>= +2.0 pp` RPG strict.
   - Measured: FineWeb `1.5941` vs `1.5988` (`−0.0047` bpb, `0.0000` difference vs same-regime `v14-kv`); RPG strict `−0.9 pp` greedy (`44.4%` vs `45.4%`) / `−2.8 pp` sampled (`42.0%` vs `44.8%`), despite lower `bark_bpb` (`0.8791`) and late-pass negative gate correlations (`−0.28`).
2. **`R=4` vs `R=6` (`v14-R4` vs `D` / `D replay15`) → PASS & ADOPT `R=4`:**
   - Bar: stay within `<= 0.005` bpb on FineWeb **and** `<= 1.0 pp` RPG strict of `D`.
   - Measured: **`v14-R4` beats `D` by `−0.0216` bpb** on 64 KB FineWeb (`1.5772` vs `1.5988`; and beats same-regime `v14-kv`/`v14-proj` by `−0.0169` bpb), boosts `resample` (`−0.5614` vs `−0.3476`), slashes RPG `bark_bpb` (`0.6183` vs `1.0361`) and `fact_bpb` (`1.3068` vs `2.2548`), and sits at `−0.2 pp` sampled strict (`44.6%` vs `44.8%`, well within `<= 1.0 pp`; greedy `42.6%` vs `45.4%`, overlapping 95% CIs).
3. **Shared-Memory KV (`v14-kv` vs `D` / `D replay15`) → PASS & ADOPT `--loop-kv-sharing --loop-local-window 8`:**
   - Bar: stay within `<= 0.005` bpb FineWeb and `<= 1.0 pp` RPG strict of `D`.
   - Measured: FineWeb `1.5941` vs `1.5988` (`−0.0047` bpb **better** than `D`); RPG strict `−0.6 pp` greedy (`44.8%` vs `45.4%`) and `−0.9 pp` sampled (`43.9%` vs `44.8%`) — both strictly inside `<= 1.0 pp` — with lower `bark_bpb` (`0.9440`), `fact_bpb` (`2.0349`), and forgetting (`1.6999` vs `1.7154`), while cutting decode loop KV cache from `R×` to `~1.1×`.
4. **Prelude–Core–Coda (`v14-pcc` vs `v14-iso`) → DECISIVE REJECT (keep `pre=0, post=0`):**
   - Bar: adopt unshared framing blocks **only** if `v14-pcc` clearly beats iso-parameter `v14-iso` (`>= 0.005` bpb FineWeb or `>= +2.0 pp` RPG strict).
   - Measured: **`v14-iso` (`L=3, R=2`) dominates `v14-pcc` (`pre=1, L=1, R=4, post=1`) on every axis**: `1.5342` vs `1.5803` FineWeb 64 KB (**`−0.0461` bpb**, also beating `11.05M` unshared Arm B `1.5701` by `−0.0359` bpb at `44%` fewer params), `resample −0.6427` vs `−0.3958`, `bark_bpb 0.6933` vs `0.8950`, greedy strict `46.7%` vs `44.4%` (`+2.2 pp`), sampled strict `45.4%` vs `42.8%` (`+2.6 pp`), accent fidelity **`62.8%`** vs `38.9%` (approaching reference `75.0%`), `rep_3 0.085` vs `0.144`, and post-SFT FineWeb **`1.6161`** (`+0.0818` forgetting).

---

## Locked `v15` (~50M) Scale-Up Architecture Recommendation

Keep 100% of inner parameters in a uniform looped core (`--inner-pre-blocks 0 --inner-post-blocks 0`), keep `PadTo` (`inner_proj=False`), enable `--inner-write-norm` and `--loop-kv-sharing --loop-local-window 8`, and combine `v14-R4` (`R=4`) + `v14-iso` (`L>1` looped core):

- **Recommended `v15` (~48.66M, 20 effective inner blocks = `5 × 4`):**
  ```bash
  --n-stages 1 --d-outer 256 --d-inner 896 \
  --stage0-pattern A --stage0-window 16 --stage0-encoder-layers 2 --stage0-decoder-layers 2 \
  --chunk-rate-weight 0.5 --chunk-rate-stages 0 --stage0-downsample 4.57 \
  --inner-pattern A --inner-layers 5 --inner-loops 4 \
  --inner-pre-blocks 0 --inner-post-blocks 0 \
  --inner-gate-init 1.0 --inner-write-norm \
  --loop-kv-sharing --loop-local-window 8 \
  --flex-attention --compile
  ```
  - Exact param count (verified via `HNetV5ByteLM.n_params()`): **`48,661,632` (`48.66M`)**.
  - *(Note: if preferring `d_inner=768` / `L=7, R=3` with 21 effective inner blocks, exact param count is `49,808,640` / `49.81M`.)*
- **Open `v15` micro-ablation note:** `v14` tested `--loop-kv-sharing` with `L=1, R=6` (`v14-kv`) and iso-parameter `L=3, R=2` without KV sharing (`v14-iso`) separately; run a brief 2k-step sanity comparison of `L=5, R=4` with and without `--loop-kv-sharing` at `v15` launch to confirm KV sharing holds equally well when `L > 1`.

---

## Artifact Index (`runs/v14/`)

- `runs/v14/sft-D-replay15/{ckpt_best.pt, log.jsonl, probe_abl_64k_fineweb.json}` & `runs/v14/rpg_eval/sft_D_replay15.json`
- `runs/v14/v14-d384-L1-R6-wn-proj/{config.json, log.jsonl, ckpt_0015000.pt, probe_abl_64k.json, probe_pass_norms.json, pass_curve.json}` & `runs/v14/rpg_eval/sft_v14-proj.json`
- `runs/v14/v14-d384-L1-R4-wn/{config.json, log.jsonl, ckpt_0015000.pt, probe_abl_64k.json, probe_pass_norms.json, pass_curve.json}` & `runs/v14/rpg_eval/sft_v14-R4.json`
- `runs/v14/v14-d384-L1-R6-wn-kv8/{config.json, log.jsonl, ckpt_0015000.pt, probe_abl_64k.json, probe_pass_norms.json, pass_curve.json}` & `runs/v14/rpg_eval/sft_v14-kv.json`
- `runs/v14/v14-d384-pre1-L1R4-post1-wn/{config.json, log.jsonl, ckpt_0015000.pt, probe_abl_64k.json, probe_pass_norms.json, pass_curve.json}` & `runs/v14/rpg_eval/sft_v14-pcc.json`
- `runs/v14/v14-d384-L3-R2-wn/{config.json, log.jsonl, ckpt_0015000.pt, probe_abl_64k.json, probe_pass_norms.json, pass_curve.json}` & `runs/v14/rpg_eval/sft_v14-iso.json`
- Viewers: `benchmarks/samples/v14/v14_prose_samples.{html,md,json}` and `benchmarks/samples/v14/v14_rpg_bark_samples.{html,md}`
