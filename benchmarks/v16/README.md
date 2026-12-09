# `v16` (`49.33M` Active + `16.78M` Engram, `0 → 60k → 72k`) Full Pretraining & Post-Run Evaluation

Completed **2026-12-09** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `torch 2.15.0+cu132`, host CUDA) following [`docs/archive/specs/v16-scaleup-spec.md`](../../docs/archive/specs/v16-scaleup-spec.md) (`66,113,744` total = `49,331,344` active + `16,782,400` `_no_weight_decay` Stage-0 `ByteEngram`, `--batch-size 32 --grad-accum 2`, `131,072` B/step, `9.44 GB` total seen, `0` NaN/Inf loss rows, `0` alarms).

## 1. Training Setup & Runtime Profile

- **Architecture:** 1-stage `HNetV5ByteLM`, Stage-0 `2+2 GA` (`1×GatedDeltaNet + 1×Attn(w=16)` per encoder/decoder) + `E1` causal suffix `ByteEngram` (`(2,3,4,6)` × `2` heads, `524,450 × 32`) after `stage0.enc[0]`, inner stack `d_inner=896, L=5, R=4, hc_count=1` with `--inner-write-norm --loop-kv-sharing --loop-local-window 8 --flex-kv-sharing --chunk-bucket 128 --ffn-align 128 --no-residual-fp32`.
- **Phase 1 (`0 → 60,000`, `7.86 GB`, `45%` FineWeb / `20%` LN-EPUB / `20%` Code / `15%` Math, warmup `5%` → constant `lr=3e-4`):** `1,863.6 min` (`31.06 h`), median **`70.8 KB/s`**, `max_mem_peak_gb = 59.7 GB`, `max_host_ram_gib = 76.07 GiB` (`1` `recompile_limit (24)` warning at step `~15,350` on `M=1792`, then RAM stayed flat at `71.3–76.07 GiB`). Final trainer eval (`step 59,999`): `fw=1.1510 / epub=1.1885 / code=0.7277 / math=1.1993` bpb (`gshare=46.50%`).
- **Phase 2 Cooldown (`60,000 → 72,000`, `1.57 GB`, `45%` FineWeb / `35%` LN-EPUB / `10%` Code / `10%` Math, linear `3e-4 → 0`):** Resumed cleanly from `ckpt_0060000.pt` (model, optimizer, RNG, data RNG) with `cache_size_limit=64` (`0` `recompile_limit` warnings in Phase 2); **`361.1 min` (`6.02 h`)**, median **`73.3 KB/s`**, `max_mem_peak_gb = 48.8 GB`, `max_host_ram_gib = 67.51 GiB`. Final trainer eval (`step 71,999`): **`fw=1.0988 / epub=1.1224 / code=0.6909 / math=1.1469` bpb** (`gshare=46.84%`). Total wall time: `37.08 h` (`2,224.7 min`).

## 2. Cross-Domain 64 KB `probe_abl` Trajectory

All `past_uniform_floor` flags are `false` (uniform floor `5.5452` nats; negative deltas = path helps).

| Checkpoint / Eval Buffer | `full_bpb` | `abl` (nats) | `gate_zero` (nats) | `compute` (nats) | `resample` (nats) | `n4 − n1` (nats) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v15a-cm-72k` FineWeb | `1.1990` | `−1.2059` | `−1.9344` | `−1.1287` | `−1.0127 ± 0.0454` | `−1.03340 ± 0.02721` |
| `v16-phase1-60k` FineWeb (pre-cool) | `1.1938` | `−0.9979` | `−1.0040` | `−0.8569` | `−0.8010 ± 0.0314` | `−0.57498 ± 0.01518` |
| **`v16-72k` FineWeb (cool)** | **`1.1416`** (`−0.0574`) | `−1.0955` | `−1.1515` | `−0.9410` | **`−0.9023 ± 0.0367`** | `−0.69253 ± 0.01790` |
| `v15a-cm-72k` LN-EPUB (`35%` cool) | `1.1748` | `−1.3608` | `−2.1277` | `−1.3200` | `−1.3731 ± 0.0147` | `−1.24274 ± 0.01319` |
| `v16-phase1-60k` LN-EPUB (pre-cool) | `1.1854` | `−1.1377` | `−1.2602` | `−1.0885` | `−1.1388 ± 0.0127` | `−0.68579 ± 0.00808` |
| **`v16-72k` LN-EPUB (`35%` cool)** | **`1.1211`** (`−0.0537`) | `−1.2223` | `−1.4584` | `−1.1807` | **`−1.3312 ± 0.0171`** | **`−0.81760 ± 0.00988`** |
| `v15a-cm-72k` Code (`64 KB`) | `0.7802` | `−2.3965` | `−3.6505` | `−2.4506` | `−2.6179 ± 0.0903` | `−2.17002 ± 0.06169` |
| **`v16-72k` Code (`64 KB`)** | **`0.7020`** (`−0.0782`) | `−1.5523` | `−1.5055` | `−0.9849` | **`−1.1967 ± 0.0580`** | `−0.71826 ± 0.02018` |
| `v15a-cm-72k` Math (`64 KB`) | `1.1229` | `−2.2187` | `−3.0526` | `−2.2445` | `−2.3746 ± 0.0902` | `−1.93457 ± 0.08142` |
| **`v16-72k` Math (`64 KB`)** | **`1.0189`** (`−0.1040`) | `−1.8553` | `−1.7375` | `−1.3880` | **`−1.6661 ± 0.0555`** | **`−0.94414 ± 0.02599`** |

*(Note: `v16-72k` LN-EPUB `1.1211` also beats prose-heavy `65%`-EPUB `v15a-60k` [`1.1524`] by `−0.0313` bpb, and even pre-cooldown `v16-phase1-60k` [`1.1938`] already beat cooled `v15a-cm-72k` [`1.1990`].)*

Sources: [`phase1_probe_abl_fineweb_64k.json`](./phase1_probe_abl_fineweb_64k.json), [`phase1_probe_abl_epub_64k.json`](./phase1_probe_abl_epub_64k.json), [`cool_probe_abl_fineweb_64k.json`](./cool_probe_abl_fineweb_64k.json), [`cool_probe_abl_epub_64k.json`](./cool_probe_abl_epub_64k.json), [`cool_probe_abl_code_64k.json`](./cool_probe_abl_code_64k.json), [`cool_probe_abl_math_64k.json`](./cool_probe_abl_math_64k.json).

## 3. `R=1..4` Pass Curve & Pass Norms (`ckpt_0072000.pt`)

Sources: [`cool_pass_curve_fineweb_64k.json`](./cool_pass_curve_fineweb_64k.json), [`cool_pass_curve_epub_64k.json`](./cool_pass_curve_epub_64k.json), [`cool_probe_pass_norms_fineweb.json`](./cool_probe_pass_norms_fineweb.json), [`cool_probe_pass_norms_epub.json`](./cool_probe_pass_norms_epub.json), [`phase1_probe_pass_norms.json`](./phase1_probe_pass_norms.json).

| Pass | Gate Mean (`corr vs 0`) | FineWeb loss (bpb) | FineWeb adj Δ (nats, z) | LN-EPUB loss (bpb) | LN-EPUB adj Δ (nats, z) | FineWeb `step_rms` / `m_rms` / `cos_prev` |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **R=1** | `0.748` (`+1.000`) | `1.48382` (`2.1407`) | — | `1.59472` (`2.3007`) | — | `0.416` / `0.498` / `0.56158` |
| **R=2** | `1.054` (`+0.908`) | `1.01805` (`1.4687`) | `−0.46577 ± 0.01010` (`−46.1`) | `1.05711` (`1.5251`) | `−0.53762 ± 0.00719` (`−74.8`) | `0.755` / `0.922` / `0.51442` |
| **R=3** | `1.463` (`+0.840`) | `0.84590` (`1.2204`) | `−0.17215 ± 0.00616` (`−28.0`) | `0.83709` (`1.2077`) | `−0.22002 ± 0.00337` (`−65.3`) | `1.775` / `2.426` / `0.82465` |
| **R=4** | `0.904` (`−0.709`) | **`0.79129` (`1.1416`)** | `−0.05461 ± 0.00255` (`−21.4`) | **`0.77712` (`1.1212`)** | `−0.05997 ± 0.00142` (`−42.2`) | `1.509` / `3.504` / `0.93569` |

`init_rms = 0.26712` (FineWeb) / `0.24600` (LN-EPUB); `gshare = 46.84%`. Stronger Stage-0 `GA + E1` lowers `R=1` base loss markedly vs `v15a-cm-72k` (`1.4838` vs `1.8645` nats FineWeb; `1.5947` vs `2.0570` LN-EPUB) while `R=4` remains deep and statistically essential (`z = −21.44` / `−42.16`).

## 4. Entity Diagnostics & `bal_minp` 12-Prompt Prose Panel

Sources: [`entity_handling_fineweb.json`](./entity_handling_fineweb.json), [`entity_handling_epub.json`](./entity_handling_epub.json), [`ab_samples_bal_minp.md`](../samples/v16/ab_samples_bal_minp.md), [`ab_samples_bal_minp.html`](../samples/v16/ab_samples_bal_minp.html).

| Metric | `v15a-cm-72k` (FineWeb / LN-EPUB) | `v16-72k` (FineWeb / LN-EPUB) |
| --- | --- | --- |
| **`name_split` (`word0 / name0`)** | `1.000 / 1.000` (`n=91`) / `1.000 / 1.000` (`n=82`) | **`0.571 / 0.418`** (`n=91`) / **`0.524 / 0.439`** (`n=82`) |
| **`recall` @ `200 B` (margin, seen/ctrl)** | `+2.2411` (`74.1%`) / `+2.2421` (`74.4%`) | **`+3.0719` (`94.3%`)** / **`+2.7741` (`89.3%`)** |
| **`recall` @ `500 B` (margin, seen/ctrl)** | `+2.1915` (`72.6%`) / `+2.2611` (`74.1%`) | **`+2.8246` (`86.9%`)** / **`+2.5797` (`84.0%`)** |
| **`recall` @ `1000 B` (margin, seen/ctrl)** | **`+2.2094`** (`70.5%`) / `+2.1997` (`71.7%`) | `+1.9117` (`58.3%`) / **`+2.2364` (`74.0%`)** |
| **`mention 1 → 5` (familiar / invented / nonsense)** | `87.7×` / `4.57×` / `13.74×` (FW) | `46.7×` / **`90.3×`** (`2.688→0.030`) / **`72.3×`** (`5.308→0.073`) |
| **Exact `re_emission` (fam / inv / nons, `n=18`)** | `11/18` / `7/18` (`Vaelthorn 0/6`) / `7/18` | **`15/18` / `15/18` (`Vaelthorn 4/6`) / `11/18`** (FW); **`15/18` / `14/18` (`3/6`) / `11/18`** (EPUB) |
| **`bal_minp` Sampled `distinct-2` / `rep-3`** | **`0.838` / `0.500`** (`greedy 0.611 / 0.917`) | `0.820` / `0.917` (`greedy 0.634 / 1.000`) |

## 5. Pre-Registered Post-Run Gate Scorecard (`docs/archive/specs/v16-scaleup-spec.md` §4)

1. **Gate 1 — Cross-Domain 64 KB `probe_abl` (`PASS`):** `v16-72k` beats `v15a-cm-72k` on every domain (`FineWeb 1.1416 vs 1.1990`, `LN-EPUB 1.1211 vs 1.1748`, `Code 0.7020 vs 0.7802`, `Math 1.0189 vs 1.1229`) with `past_uniform_floor == False` everywhere.
2. **Gate 2 — Loop Utility & Pass Norms (`PARTIAL / SUBSTANTIVE PASS`):** `resample <= −0.80` passes everywhere (`−0.902` FW, `−1.331` EPUB, `−1.197` Code, `−1.666` Math), `gshare = 46.84% >= 35%`, `R=4` `z <= −10` passes (`−21.44` FW, `−42.16` EPUB), LN-EPUB `n4 − n1 = −0.818 <= −0.80`, and Math `n4 − n1 = −0.944 <= −0.80`; **borderline items:** FineWeb `n4 − n1 = −0.693` is `0.107` nats shy of `−0.80` (because Stage-0 `GA+E1` cut `n1` by `−0.381` nats relative to `v15a-cm` while `n4` still improved by `−0.040` nats), and `step_rms` spans `0.416..1.775` (slightly wider than `0.6..1.7`, cleanly bounded).
3. **Gate 3 — Entity Consolidation & Recall (`PASS`):** `name_split` dropped from `1.000/1.000` to `0.571/0.418` (FW) and `0.524/0.439` (EPUB) keeping `"Vaelthorn"` in 1 chunk; `recall500` jumped (`+2.192 → +2.825` FW, `+2.261 → +2.580` EPUB), invented `mention 1→5` dropped `90.3×` (`0.0298` nats/B at `m5`), and invented `re_emission` more than doubled (`7/18 → 15/18` FW, `7/18 → 14/18` EPUB; `Vaelthorn 0/6 → 4/6` FW, `2/3` raw continuations hitting vs `0/3`). FineWeb `recall1000` (`+1.912` vs `+2.209`) is slightly lower than `v15a-cm` while LN-EPUB `recall1000` (`+2.236` vs `+2.200`) is higher.
4. **Gate 4 — Prose Coherence (`MIXED: SEMANTICS IMPROVED, SHORT-SPAN ECHO INCREASED`):** Across the 12 sampled `bal_minp` continuations, `v16-72k` eliminated `v15a-cm-72k`'s surreal object/spelling errors (`"said the lantern"`, `"bucket of condom"`, `"box containing the sounds of clothes"`, `"software develow"`) and preserved prompt anchors (`dialogue_1`, `dialogue_2`, `description_2`, `interior_1` `"three days"`, `fineweb_tech_1`, `fineweb_hist_1`). At the same time, stronger short-range entity/lexical priming raised local motif echoing (`straps`, `reeds/smell`, `shutters`, `railway`), lifting `sampled rep-3` from `0.500 → 0.917` (`distinct-2` `0.838 → 0.820`) below DRY's `14`-byte window.
