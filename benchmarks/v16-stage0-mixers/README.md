# `v16` Stage 2 — Stage-0 Linear Mixer Ablation (`Attn` vs. `GatedDeltaNet` vs. `Mamba-2`)

Completed **2026-12-07** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `torch 2.15.0+cu132`, `fla 0.6.0`, `mamba-ssm 2.3.1` / `v2.3.2` tag Triton SSD + `causal_conv1d 1.7.0`, `--compile --compile-scope inner`, `0` NaNs, `0` alarms).

## 1. Controlled Design (`v13`-Scale Testbed, `15,000` Steps / `492 MB` FineWeb)

All five arms shared identical architecture and optimization hyperparameters, varying **only** Stage-0's `2+2` mixer (`stage0_pattern` + `mixer_kind`):

- **Shared config:** `--n-stages 1 --d-outer 256 --d-inner 384 --stage0-encoder-layers 2 --stage0-decoder-layers 2 --stage0-window 16 --inner-layers 1 --inner-loops 6 --inner-pattern A --inner-gate-init 1.0 --inner-write-norm --flex-attention --ffn-align 128 --chunk-bucket 128 --no-residual-fp32 --chunk-rate-weight 0.5 --chunk-rate-stages 0 --ratio-loss-weight 0.03 --stage0-downsample 4.57 --steps 15000 --batch-size 16 --grad-accum 1 --block-size 2048 --lr 3e-4 --lr-mults 3.0,1.7,0.9 --warmup-frac 0.05 --decay-frac 0.2 --seed 1337`.
- **Why `d_outer=256`:** Exact divisibility by `head_dim=64` (`4` heads) required cleanly by both `fla.layers.GatedDeltaNet` and `Mamba2Mixer`.
- **Kernel verification:** `Mamba2Mixer` hard-asserts `fla.layers.mamba2.is_fast_path_available == True` (`mamba_chunk_scan_combined`, `mamba_split_conv1d_scan_combined`, `causal_conv1d_fn`), refusing naive PyTorch fallback; note `uv run --no-sync` must be used while `mamba-ssm` is not in `uv.lock`.

## 2. Main Comparison Table (`ckpt_0015000.pt`, 64 KB FineWeb Eval)

All `past_uniform_floor` flags are `false` (`5.5452`-nat floor; negative deltas = inner path helps).

| Arm (`pattern / kind`) | Params | Med KB/s (`% S0-A`) | Trainer `fw_bpb` | 64 KB `full_bpb` (`Δ vs S0-A`) | `keep0` / `p0_std` / `thr` | `s0cos` | `gshare` | `abl` / `gz` / `compute` | `resample` (nats) | `n6 − n1` (nats) |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | --- | ---: | ---: |
| **`S0-A`** (`A / attn`) | `4,970,880` | `254.8` (`100%`) | `1.5228` | `1.5384` (`+0.0000`) | `0.221 / 0.280 / 0.070` | `0.170` | `38.76%` | `−0.417 / −0.472 / −0.424` | `−0.2313 ± 0.0156` | `−0.2943 ± 0.0048` |
| **`S0-GDN`** (`G / gdn`) | `6,044,576` | `175.8` (`69.0%`) | `1.4250` | `1.4256` (`−0.1128`) | `0.225 / 0.234 / 0.096` | `0.042` | `32.61%` | `−0.267 / −0.311 / −0.295` | `−0.1072 ± 0.0095` | `−0.3054 ± 0.0063` |
| **`S0-GDN-Hyb`** (`GA / gdn`) | `5,507,728` | **`209.2` (`82.1%`)** | **`1.4040`** | **`1.3970` (`−0.1414`)** | **`0.226 / 0.289 / 0.055`** | `0.112` | `36.39%` | **`−0.537 / −0.468 / −0.428`** | **`−0.2708 ± 0.0146`** | **`−0.7194 ± 0.0124`** |
| **`S0-M2`** (`G / mamba2`) | `5,649,376` | `211.5` (`83.0%`) | `1.4504` | `1.4552` (`−0.0832`) | `0.231 / 0.270 / 0.091` | `0.066` | `34.11%` | `−0.312 / −0.373 / −0.339` | `−0.1542 ± 0.0129` | `−0.3944 ± 0.0074` |
| **`S0-M2-Hyb`** (`GA / mamba2`) | `5,310,128` | `230.9` (`90.6%`) | `1.5068` | `1.5269` (`−0.0115`) | `0.227 / 0.288 / 0.046` | `0.123` | `38.79%` | `−0.225 / −0.292 / −0.253` | `−0.1886 ± 0.0144` | `−0.2429 ± 0.0074` |

## 3. Pass-Norm Trajectory (`probe_pass_norms.json`) & Entity / Recall Diagnostics (`entity_handling_fineweb.json`)

| Arm | `init_rms` | `step_rms` (Passes 1..6) | `cos_prev` (Passes 1..6) | `word0 / name0` | `recall` @ `200 / 500 / 1000 B` | Inv `m1→m5` | `re_emission` (`fam / inv / nons`) |
| --- | ---: | --- | --- | --- | --- | ---: | --- |
| **`S0-A`** | `0.772` | `1.02, 1.00, 1.03, 1.05, 1.09, 1.12` | `0.52, 0.75, 0.89, 0.95, 0.98, 0.99` | `0.901 / 0.978` | `+0.022 / +0.003 / +0.003` | `2.60 → 2.77` | `0/18` / `0/18` / `0/18` |
| **`S0-GDN`** | `0.821` | `1.06, 1.00, 1.04, 1.06, 1.11, 1.16` | `0.54, 0.84, 0.94, 0.97, 0.98, 0.99` | `0.901 / 1.000` | `+1.414 / +0.965 / +0.498` | `2.64 → 0.015` | `9/18` / `14/18` / `9/18` |
| **`S0-GDN-Hyb`** | `0.648` | `1.00, 1.01, 1.04, 1.09, 1.13, 1.15` | `0.35, 0.70, 0.91, 0.97, 0.98, 0.99` | **`0.374`** / `0.967` | **`+2.168 / +1.473 / +0.448`** | **`2.63 → 0.021`** | `12/18` / **`15/18`** (`Vaelthorn 4/6`) / `5/18` |
| **`S0-M2`** | `0.772` | `1.05, 1.01, 1.03, 1.06, 1.12, 1.15` | `0.50, 0.78, 0.90, 0.96, 0.98, 0.99` | `0.978 / 0.824` | `+0.883 / +0.577 / +0.272` | `2.61 → 0.230` | `15/18` / `5/18` / `1/18` |
| **`S0-M2-Hyb`** | `0.799` | `1.06, 1.01, 1.01, 1.04, 1.06, 1.09` | `0.51, 0.76, 0.89, 0.96, 0.98, 0.99` | `0.967 / 1.000` | `−0.001 / −0.006 / −0.010` | `2.58 → 2.62` | `0/18` / `0/18` / `0/18` |

## 4. Gate Verdict & Mechanistic Findings

**Selected Stage-0 Winner: `S0-GDN-Hyb` (`--stage0-pattern GA --stage0-window 16 --mixer-kind gdn`).**

1. **Clears every pre-registered Stage-2 gate unanimously:**
   - Quality (`>= 0.015` bpb): **`−0.1414` bpb** over `S0-A` (`1.3970` vs `1.5384`).
   - Zero Stage-0 bypass (`resample <= −0.25`, `n6−n1 <= −0.40`, `gshare >= 25%`): **`resample = −0.2708` nats**, **`n6−n1 = −0.7194` nats** (`2.44×` steeper than `S0-A` and pass-6 still significant at `z = −9.0`), **`gshare = 36.39%`**, `past_uniform_floor == False`. `S0-GDN-Hyb` is the **only** arm to clear all bypass gates.
   - Router health: `keep0 = 0.226`, `p0_std = 0.289` (`>= 0.25`), `p0_frac_thr = 0.055` (`<= 0.10`), `s0cos = 0.112`.
   - Throughput (`>= 70%` of `S0-A`): `209.2 KB/s` (**`82.1%`** of `S0-A`).
2. **Why `GA` (`GatedDeltaNet + Local Attn`) outperformed both pure `GDN` (`G`) and `Mamba-2` (`G`/`GA`):**
   - Pure `S0-GDN` (`−0.1128` bpb) and `S0-M2` (`−0.0832` bpb) improved bpb cleanly over local `S0-A` **but weakened inner-loop uniqueness (`resample = −0.1072` / `−0.1542`)**, confirming our concern that an all-recurrent Stage 0 absorbs too much medium-range prediction.
   - Interleaving `1 × GatedDeltaNet` + `1 × WindowedAttention(w=16)` (`GA`) eliminated that trade-off: GDN's delta-rule key-value state acts as an entity/lexical compressor (`word_stage0 = 0.374` — `62.6%` whole-word Stage-0 chunks!), **unlocking `+1.4725` `recall500` and `15/18` (`83.3%`, `Vaelthorn 4/6`) invented-name re-emission at just `5.51M` params in `15k` steps** (where `S0-A` and `S0-M2-Hyb` both scored `0/18`), while `window=16` attention preserved sharp chunk/residual interfaces so the 6-pass inner loop carried `n6−n1 = −0.7194` nats.
   - `S0-M2-Hyb` (`GA` with 1 `Mamba2` layer) lost `S0-M2`'s entity gains (`0/18` re-emission, `−0.0115` bpb vs `S0-A`).
   - Sample diversity (`bal_minp`, 200 B): `S0-GDN-Hyb` achieved `sampled distinct-2 = 0.879 / rep-3 = 0.167` (`greedy d2 = 0.543`, highest of all 5 arms).

Sources: [`s0_gdn_ga_probe_abl_fineweb_64k.json`](./s0_gdn_ga_probe_abl_fineweb_64k.json), [`s0_gdn_ga_pass_curve_fineweb_64k.json`](./s0_gdn_ga_pass_curve_fineweb_64k.json), [`s0_gdn_ga_probe_pass_norms.json`](./s0_gdn_ga_probe_pass_norms.json), [`entity_handling_fineweb.json`](./entity_handling_fineweb.json), [`s0_samples_bal_minp.html`](../samples/v16-stage0-mixers/s0_samples_bal_minp.html).
