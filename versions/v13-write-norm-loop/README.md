# v13 — Width-Matched 1-Stage Codec + Fixed-R `--inner-write-norm` Loop

Added 2026-12-04. Findings: [`docs/findings.md`](../../docs/findings.md) §24; goal tracker: [`docs/archive/goals/v13-depth-loop-goal.md`](../../docs/archive/goals/v13-depth-loop-goal.md).

## Hypothesis

In `v12`, `--n-stages 1` (`2+2` `window=16` attention Stage 0, untied Eq. 4 router) made the inner core decisively load-bearing (`gate_zero −1.73`, `resample −0.265` nats), **but three confounds hid multi-pass looping gains on prose:**

1. **Width-unmatched control (`2A` vs `2C`):** `v12 2A` (`L=2, d_inner=960`) was `2.5×` wider than `2C` (`L=12, d_inner=384`), so depth had no headroom to separate.
2. **`R=1` readout pressure under `random_passes=1,6`:** sampling `R=1` on `1/6` of batches forced Pass 1 (`|step|=14.67`) to act as a standalone readout while Passes 2–6 made small nudges (`|step|=1.05..1.26`).
3. **Post-update `RMSNorm` attractor (`2B-norm`):** normalizing the state directly after each addition without bounding deltas collapsed to `cos_prev = 0.99990`.

v13 tests a **width-matched** depth-starved yardstick (`L=1, R=1` vs `L=6, R=1`), drops `R=1` sampling in favor of **fixed `R=6`** (so `L=1, R=6` matches `L=6, R=1`'s `1/sqrt(20)` init scaling), and isolates two single-variable stabilizers: `--inner-write-norm` (normalize increment `delta`, keeping the residual stream unnormalized) and `--inner-input-mix` (`(1 - α)*m + α*x` scalar injection on passes `r > 0` in [`hnet_v5.py`](../../experiments/train/hnet_v5.py)).

---

## Step 1 — Initial Matched-Width Probe (`d_inner=512`, 5,000 steps — Yardstick Gate Missed)

Common config: `--n-stages 1 --d-outer 160 --d-inner 512 --stage0-pattern A --stage0-window 16 --stage0-encoder-layers 2 --stage0-decoder-layers 2 --chunk-rate-weight 0.5 --chunk-rate-stages 0 --stage0-downsample 4.57 --inner-pattern A --inner-gate-init 1.0 --inner-pre-blocks 0 --inner-post-blocks 0 --fineweb-bytes 400000000 --steps 5000 --seed 1337`. Uniform floor `5.5452` nats.

| arm | run | params | trainer bpb @4999 | 64 KB `full_bpb` | `keep0` | `gshare` | `abl` (nats) | `gate_zero` (nats) | `resample` (nats) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- | --- |
| **1A (`L=1, R=1`)** | `runs/v13-1s-d512-L1-R1` | 4,226,464 | `1.7043` | `1.7460` | `0.22` | 18.60% | `−0.3382 ± 0.0054` | `−1.0143 ± 0.0169` | `−0.0984 ± 0.0067` |
| **1B (`L=6, R=1`)** | `runs/v13-1s-d512-L6-R1` | 18,813,344 | **`1.6840`** | **`1.7252`** | `0.22` | 21.74% | `−0.4013 ± 0.0053` | `−1.2672 ± 0.0108` | `−0.1139 ± 0.0076` |

18.8M `1B` saw only `~8.7 B/param` in 5,000 steps (164 MB) and only pulled ahead of `1A` after step 3,499 (`−0.0203` bpb trainer / `−0.0208` 64 KB), short of the `≥ 0.05` bpb yardstick gate.

---

## Step 2 & Step 2b — Overnight Suite + Control (`d_inner=384`, 15,000 steps, 492 MB FineWeb)

Moves to `d_inner=384` over **15,000 steps** (`~492 MB` from cached `fineweb_11500mb`, `~45 B/param` on `L=6`), seed `1337`, `eval_every=1000`, `abl_bytes=65536`.

### Results (step 15,000, 64 KB fixed FineWeb eval buffer `fineweb_11500mb.eval.npy`, uniform floor `5.5452` nats, negative = path helps)

| arm | run dir | params | `L` / `R` / option | trainer bpb @14999 | 64 KB `full_bpb` | `keep0` / `p0_std` / `p0_thr` | `gshare` | `gate_zero` (nats) | `compute` (nats) | `resample` (nats) | `n6 − n1` (nats) |
| --- | --- | ---: | --- | ---: | ---: | --- | ---: | --- | --- | --- | --- |
| **A** | `runs/v13-ov-d384-L1-R1` | 2,931,360 | `1 / 1 / —` | `1.5959` | `1.6445` | `0.217` / `0.187` / `0.194` | 18.85% | `−1.1368 ± 0.0169` | `−0.6013 ± 0.0108` | `−0.1580 ± 0.0098` | — |
| **A-wn** | `runs/v13-ov-d384-L1-R1-wnorm` | 2,931,360 | `1 / 1 / write_norm` | `1.5873` | `1.6369` | `0.207` / `0.247` / `0.157` | 30.15% | `−0.3240 ± 0.0087` | `−0.1781 ± 0.0065` | `−0.2920 ± 0.0117` | — |
| **B** | `runs/v13-ov-d384-L6-R1` | 11,045,280 | `6 / 1 / —` | **`1.5153`** | **`1.5701`** | `0.223` / `0.313` / `0.030` | 30.81% | `−1.2656 ± 0.0155` | `−0.8078 ± 0.0158` | `−0.3288 ± 0.0171` | — |
| **C** | `runs/v13-ov-d384-L1-R6-fixed` | 2,933,280 | `1 / 6 / —` | `1.5793` | `1.6265` | `0.216` / `0.255` / `0.098` | 28.38% | `−1.3828 ± 0.0134` | `−0.9032 ± 0.0107` | `−0.1413 ± 0.0100` | `−0.9102 ± 0.0088` |
| **D** | `runs/v13-ov-d384-L1-R6-wnorm` | 2,933,280 | `1 / 6 / write_norm` | **`1.5451`** | **`1.5988`** | `0.222` / **`0.312`** / **`0.033`** | **39.72%** | **`−1.1321 ± 0.0146`** | **`−0.6563 ± 0.0124`** | **`−0.3476 ± 0.0165`** | `−0.5859 ± 0.0124` |
| **E** | `runs/v13-ov-d384-L1-R6-mix` | 2,933,281 | `1 / 6 / input_mix` | `1.5901` | `1.6408` | `0.212` / `0.241` / `0.110` | 26.89% | `−1.2147 ± 0.0158` | `−0.8115 ± 0.0138` | `−0.1281 ± 0.0100` | `−0.8182 ± 0.0129` |

*(Arm E learned `input_mix_alpha = 0.21468`.)*

### Per-Pass Norm Traces (`experiments/train/probe_pass_norms.py` on `ckpt_0015000.pt`)

| arm | `init_rms` | pass 1 `step_rms` → pass 6 `step_rms` | `m_rms` (p1 → p6) | `cos_prev` (p1..p6) | `rel_move` (p1 → p6) | `gate_corr_vs_0` |
| --- | ---: | --- | --- | --- | --- | --- |
| **C (`fixed`)** | `0.59069` | `0.98 → 0.59 → 0.66 → 0.88 → 2.56 → 4.98` | `1.11 → 8.49` | `0.62 → 0.94 → 0.80 → 0.92` | `1.66 → 1.22` | `[+0.04, −0.53, −0.69, −0.68, −0.66]` |
| **D (`wnorm`)** | `0.54334` | **`1.04 → 1.03 → 1.08 → 1.15 → 1.25 → 1.30`** | **`1.10 → 5.07`** | `0.30 → 0.65 → 0.88 → 0.96 → 0.98 → 0.99` | `1.92 → 0.33` | **`[+0.48, +0.76, +0.74, +0.73, +0.44]`** |
| **E (`mix`)** | `0.60763` | `0.80 → 0.99 → 1.02 → 1.41 → 2.79 → 5.33` | `0.94 → 9.83` | `0.55 → 0.93 → 0.82 → 0.92` | `1.31 → 1.00` | `[+0.04, −0.54, −0.69, −0.73, −0.73]` |

---

## Verdicts

1. **Both pre-registered gates PASSED, and the `R=1 + write_norm` control cleanly attributes the win to looping.**
   - **Yardstick (`A → B`):** 11.05M `L=6, R=1` beats 2.93M `L=1, R=1` by **`−0.0807` bpb** trainer (`−0.0743` bpb 64 KB), clearing `≥ 0.05` bpb.
   - **Pure `write_norm` control (`A → A-wn`):** `−0.0086` bpb trainer (`−0.0076` bpb 64 KB), accounting for ~17% of `A → D`.
   - **Pure loop gain (`A-wn → D`):** **`−0.0422` bpb** trainer (`−0.0381` bpb 64 KB) — **83% of Arm D's win**, clearing the `≥ 0.03` bpb gate and closing **58.6%** trainer (**57.1%** 64 KB) of the `A-wn → B` depth gap (`63.0%` / `61.4%` of `A → B`) with **`3.77×` fewer total parameters** (`2.93M` vs `11.05M`) and `6×` fewer inner-layer parameters (`1` vs `6` layers).
2. **Looping itself sharpens Stage-0 routing and inner sequence computation.** Moving `A-wn → D` increases `gate_zero` `3.5×` (`−0.3240 → −1.1321`), `compute` `3.7×` (`−0.1781 → −0.6563`), `resample` to **`−0.3476 ± 0.0165`** nats (exceeding 11M Arm B's `−0.3288`), `gshare` to `39.72%`, and router discrimination from `p0_std = 0.247 / p0_frac_thr = 0.157` to **`0.312 / 0.033`** (matching Arm B's `0.313 / 0.030`).
3. **Why `--inner-write-norm` succeeds where raw fixed `R=6` and `--inner-input-mix` failed:** Without bounding write magnitude, both `C` and `E` blow up Pass 5–6 update norms (`step_rms` jumps to `4.98` and `5.33`; `m_rms` to `8.49` and `9.83`) with anti-correlated late gates (`−0.53..−0.73`), closing only `20.6%` (`C`) and `7.3%` (`E`) of the gap. Normalizing only the *increment* `delta` while leaving the residual stream unnormalized keeps every pass well-scaled (`step_rms = 1.04..1.30`, positive gate correlations `+0.44..+0.76`) without triggering `v12 2B-norm`'s hypersphere fixed-point collapse.

---

## Step 3 — Downstream Baselines, Diagnostics & Frozen `v14` Harnesses (`runs/v13-step3/`)

1. **Arm D per-pass curve (`probe_v13_diag.py`, `R=1..6`, 64 KB FineWeb):** `1.69413 → 1.50452 → 1.23072 → 1.14296 → 1.11664 → 1.10820` nats (`2.4441 → 1.5988` bpb). Passes 5–6 remain statistically significant (`−0.02632 ± 0.00116`, `−0.00844 ± 0.00087` nats), with **94.1%** of cumulative `R1→R6` gain reached by `R=4`.
2. **1-stage novel entity handling (`entity_handling.json`):** Stage 0 chunks at subword granularity (`word_stage0 / name_stage0 = 0.681 / 0.846` A-wn, `0.901 / 1.000` D, `1.000 / 1.000` B, `n=91`); `recall500` margins are near zero (`+0.0035..+0.0058`), invented mention-1..5 curves stay flat (`2.596→2.530` on D), and re-emission is `0/18` across all three arms.
3. **Warm-start `chunked_pointer.py` (`fixed12`, 8k steps, `n=1000`):** All three arms (`A-wn`, `D`, `B`) stalled at the `0.430` nats/byte `start`-echo saddle (`acc = 0.190 / 0.188 / 0.191`, `s0_res = 0.975 / 0.892 / 0.840`), though `A-wn`/`D` preserved cleaner entity boundaries (`ent_split = 0.097 / 0.184`) than `B` (`0.957`). A `D` diagnostic (`prompt_weight=0.0, max_k=1`, 4k steps) collapsed to constant `'kela'` (`acc = 0.082`, `resample d_ce = +0.0001`).
4. **Frozen RPG NPC bark SFT & eval (`build_rpg_split.py`, `sft_rpg.py`, `eval_rpg_barks.py`, `n=540` disjoint eval):**
   - **Zero-shot:** `bark_bpb = 2.2202` (`A-wn`) → **`2.1788`** (`D`, closes **70.8%** of gap) → `2.1617` (`B`).
   - **Matched SFT (`ckpt_best.pt`):** `D` (`best@750`) improves `bark_bpb` to `1.1151` (`A-wn` `1.1964`, `B` `1.0169`, closing **45.3%** of gap), and **beats 11M Arm B on strict grounding (`44.8%` sampled / `46.5%` greedy vs `43.3% / 45.4%` for B and `36.3% / 37.4%` for A-wn)**, slot pass (`46.3% / 50.0%`), accent markers (`35.6%` vs `27.8%` / `16.7%`), and `distinct-2` / `rep-3` (`0.288 / 0.054` vs `0.280 / 0.193`).
   - Standalone HTML viewers: `benchmarks/samples/v13/rpg_bark_samples.html` and `benchmarks/samples/v13/v13_prose_samples.html` (`sample_panel.py`, wired into `train_v5.py`).
