# `v13` — Width-Matched 1-Stage Codec + Fixed-`R` `--inner-write-norm` Loop

Added `2026-12-04` ([`docs/findings.md`](../../docs/findings.md) §24, [`docs/archive/goals/v13-depth-loop-goal.md`](../../docs/archive/goals/v13-depth-loop-goal.md)). Fixes `v12`'s three confounds via width-matched `L=1` vs `L=6` (`1/sqrt(20)` init scaling), fixed `R=6` (no `R=1` sampling), and `--inner-write-norm` (`rms_norm(delta)` only).

## Step 1 (`d_inner=512`, `5k` steps, `400 MB` FineWeb, `164 MB` seen)

`1A` (`L=1, R=1`, `4.23M`): `1.7043` trainer / `1.7460` 64 KB bpb (`resample −0.0984`). `1B` (`L=6, R=1`, `18.81M`, `8.7 B/p`): `1.6840 / 1.7252` (`−0.0203` bpb, short of `>= 0.05` yardstick).

## Step 2 (`d_inner=384`, `15k` steps, `492 MB` FineWeb, `seed=1337`)

Common: `d_outer=160`, untied `2+2 w=16` Stage 0, `inner_pattern=A, pre=0, post=0, gate_init=1.0`, `lr=3e-4`, `lr_mults=3.0,1.7,0.9`, `64 KB fineweb_11500mb.eval.npy` (`<5.5452` floor, negative = helps):

| arm (`runs/...`) | params / `L/R/opt` | trainer bpb | `64 KB` bpb | `keep0` / `p0_std` / `thr` | `gshare` | `gate_zero` | `compute` | `resample` | `n6 − n1` |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **A** (`L1-R1`) | `2.93M` / `1/1/—` | `1.5959` | `1.6445` | `0.217/0.187/0.194` | `18.85%` | `−1.1368` | `−0.6013` | `−0.1580` | — |
| **A-wn** (`L1-R1-wnorm`) | `2.93M` / `1/1/wn` | `1.5873` | `1.6369` | `0.207/0.247/0.157` | `30.15%` | `−0.3240` | `−0.1781` | `−0.2920` | — |
| **B** (`L6-R1`) | `11.05M` / `6/1/—` | **`1.5153`** | **`1.5701`** | `0.223/0.313/0.030` | `30.81%` | `−1.2656` | `−0.8078` | `−0.3288` | — |
| **C** (`L1-R6-fixed`) | `2.93M` / `1/6/—` | `1.5793` | `1.6265` | `0.216/0.255/0.098` | `28.38%` | `−1.3828` | `−0.9032` | `−0.1413` | `−0.9102` |
| **D** (`L1-R6-wnorm`) | `2.93M` / `1/6/wn` | **`1.5451`** | **`1.5988`** | `0.222/`**`0.312/0.033`** | **`39.72%`** | `−1.1321` | `−0.6563` | **`−0.3476`** | `−0.5859` |
| **E** (`L1-R6-mix`) | `2.93M` / `1/6/mix` | `1.5901` | `1.6408` | `0.212/0.241/0.110` | `26.89%` | `−1.2147` | `−0.8115` | `−0.1281` | `−0.8182` |

*(Arm E learned `α = 0.21468`.)*

- **`probe_pass_norms.py` (`p1 → p6`):** `D` stays bounded (`step_rms = 1.04 → 1.30`, `m_rms = 1.10 → 5.07`, `cos_prev = 0.30 → 0.99`, `gate_corr_vs_0 = [+0.48..+0.76, +0.44]`). `C` & `E` explode late passes (`step_rms = 4.98 / 5.33`, `m_rms = 8.49 / 9.83`, `gate_corr = −0.53..−0.73`).

## Verdicts & Step 3 Baselines

- **First confound-free prose loop win:** Yardstick `A → B = −0.0807` trainer (`−0.0743` 64 KB); `--inner-write-norm` alone `A → A-wn = −0.0086` (`17%`); pure `R=1→6` looping `A-wn → D = −0.0422` trainer (`−0.0381` 64 KB, **`83%` of Arm D's win**), closing **`58.6%` trainer / `57.1%` 64 KB** of `A-wn → B` (`63.0% / 61.4%` of `A → B`) with `3.77×` fewer total params (`2.93M` vs `11.05M`), matching B's router sharpness and exceeding B's `resample`.
- **Step 3 (`runs/v13-step3/`):**
  - `probe_v13_diag.py` (`D`, `R=1..6`): `1.69413 → 1.50452 → 1.23072 → 1.14296 → 1.11664 → 1.10820` nats (`94.1%` by `R=4`, Passes 5–6 significant `−0.026 / −0.008` nats).
  - Entity probes: Stage-0 subword split (`0.901 / 1.000` on D), `recall500 ≈ +0.004..+0.006`, `0/18` re-emission.
  - Warm-start `chunked_pointer` (`8k` steps): stalled at `0.430` `start`-echo saddle (`acc = 0.190 / 0.188 / 0.191`), `s0_res = 0.840..0.975`.
  - Frozen RPG SFT (`n=540`, no replay): `D` closes `70.8%` zero-shot `bark_bpb` (`2.1788`), `45.3%` post-SFT (`1.1151`), and **beats 11M `B` on strict (`44.8% / 46.5%` vs `43.3% / 45.4%`)**, `slot` (`46.3%`), `accent` (`35.6%`), and `rep_3` (`0.054` vs `0.193`). Viewers: `benchmarks/samples/v13/`.
