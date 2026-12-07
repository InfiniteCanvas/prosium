# `v15a-cm` (`48.66M`, `48k → 60k → 72k`) `code + math` WSD Branch & A/B Evaluation

Completed **2026-12-07** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `torch 2.15.0+cu132`, host CUDA) branching from [`runs/v15a-phase1/ckpt_0048000.pt`](../v15a/README.md) (`48,661,632` params, `--batch-size 32 --grad-accum 2`, `131,072` B/step, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `0` NaNs, `0` alarms).

## 1. Training Setup & Runtime Profile

- **Branch hypothesis:** Mid-train + cooldown with real Python source code (`code_6000mb`) and natural-language mathematics (`math_4000mb`, skipping `synth_math` at `0%`) to test whether structured code/math data improves semantic coherence, reasoning/structural fidelity, and cross-domain bpb without eroding prose, loop utility, or emergent entity recall.
- **Why `--batch-size 32 --grad-accum 2`:** Under `bs=64`, `code` sequences have much larger Stage-0 chunk counts (`mean=763.2`, `p99=1497`, `max=1618` vs FineWeb `mean=511.6`, `max=716`), pushing padded inner-loop activations to `86.0 GB` peak (`94.5 GiB` host RAM at step `48,050`). Moving to `bs=32, grad_accum=2` held `bytes/step` identical (`131,072` B) and capped peak GPU memory at `46.4 GB` (`55.89 GiB` max host RAM):
  - **Stage 2a (`48,000 → 60,000`, constant `lr=3e-4`, `45%` FineWeb / `20%` LN-EPUB / `20%` Code / `15%` Math):** median `70.0 KB/s`, `max_ram=55.89 GiB`, final trainer eval `fw=1.2279 / epub=1.2603 / code=0.8387 / math=1.3274` bpb.
  - **Stage 2b (`60,000 → 72,000`, linear decay `3e-4 → 0`, `45%` FineWeb / `35%` LN-EPUB / `10%` Code / `10%` Math):** median `76.1 KB/s`, `max_ram=55.86 GiB`, final trainer eval `fw=1.1550 / epub=1.1752 / code=0.7676 / math=1.2400` bpb.

## 2. Cross-Domain 64 KB `probe_abl` Trajectory

All `past_uniform_floor` flags are `false` (uniform floor `5.5452` nats; negative deltas = path helps).

| Checkpoint / Eval Buffer | `full_bpb` | `abl` (nats) | `gate_zero` (nats) | `compute` (nats) | `resample` (nats) | `n4 − n1` (nats) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v15a-48k` FineWeb | `1.2432` | `−0.9944` | `−1.6162` | `−0.9856` | `−1.0117 ± 0.0417` | `−0.72685 ± 0.01866` |
| `v15a-60k` FineWeb (`35/65` prose) | `1.2083` | `−1.0454` | `−1.7855` | `−1.0373` | **`−1.0182 ± 0.0437`** | `−0.88057 ± 0.02432` |
| `v15a-cm-60k` FineWeb (mid) | `1.2736` | `−1.1085` | `−1.8080` | `−1.0751` | `−0.9618 ± 0.0390` | `−0.82979 ± 0.02386` |
| **`v15a-cm-72k` FineWeb (cool)** | **`1.1990`** | **`−1.2059`** | **`−1.9344`** | **`−1.1287`** | `−1.0127 ± 0.0454` | **`−1.03340 ± 0.02721`** |
| `v15a-60k` LN-EPUB (`65%` cool) | **`1.1524`** | `−1.2009` | `−1.9345` | `−1.1903` | **`−1.4014 ± 0.0175`** | `−1.01898 ± 0.01280` |
| `v15a-cm-60k` LN-EPUB (mid) | `1.2621` | `−1.2515` | `−2.0003` | `−1.2490` | `−1.2322 ± 0.0137` | `−0.98575 ± 0.01005` |
| **`v15a-cm-72k` LN-EPUB (`35%` cool)** | `1.1748` | **`−1.3608`** | **`−2.1277`** | **`−1.3200`** | `−1.3731 ± 0.0147` | **`−1.24274 ± 0.01319`** |
| **`v15a-cm-72k` Code (`64 KB`)** | **`0.7802`** | `−2.3965` | `−3.6505` | `−2.4506` | `−2.6179 ± 0.0903` | `−2.17002 ± 0.06169` |
| **`v15a-cm-72k` Math (`64 KB`)** | **`1.1229`** | `−2.2187` | `−3.0526` | `−2.2445` | `−2.3746 ± 0.0902` | `−1.93457 ± 0.08142` |

*(Zero-shot `v15a-48k` trainer baselines before the branch were `Code=1.6489`, `Math=1.6563`; `v15a-cm-72k` dropped them by `−0.8687` and `−0.5334` bpb respectively while also beating `v15a-60k` on FineWeb by `−0.0093` bpb.)*

Sources: [`mid_probe_abl_fineweb_64k.json`](./mid_probe_abl_fineweb_64k.json), [`mid_probe_abl_epub_64k.json`](./mid_probe_abl_epub_64k.json), [`cool_probe_abl_fineweb_64k.json`](./cool_probe_abl_fineweb_64k.json), [`cool_probe_abl_epub_64k.json`](./cool_probe_abl_epub_64k.json), [`cool_probe_abl_code_64k.json`](./cool_probe_abl_code_64k.json), [`cool_probe_abl_math_64k.json`](./cool_probe_abl_math_64k.json).

## 3. `R=1..4` Pass Curve & Pass Norms (`ckpt_0072000.pt`)

Sources: [`cool_pass_curve_fineweb_64k.json`](./cool_pass_curve_fineweb_64k.json), [`cool_pass_curve_epub_64k.json`](./cool_pass_curve_epub_64k.json), [`cool_probe_pass_norms.json`](./cool_probe_pass_norms.json).

| Pass | Gate Mean (corr vs 0) | FineWeb loss (bpb) | FineWeb adj Δ (nats, z) | LN-EPUB loss (bpb) | LN-EPUB adj Δ (nats, z) | FineWeb `step_rms` / `m_rms` / `cos_prev` |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **R=1** | `0.727` (`+1.000`) | `1.86451` (`2.6899`) | — | `2.05702` (`2.9677`) | — | `0.618` / `0.635` / `0.26709` |
| **R=2** | `0.982` (`+0.887`) | `1.15886` (`1.6719`) | `−0.70566 ± 0.01899` (`−37.2`) | `1.17113` (`1.6896`) | `−0.88589 ± 0.01056` (`−83.9`) | `0.868` / `1.287` / `0.62309` |
| **R=3** | `1.429` (`+0.908`) | `0.94365` (`1.3614`) | `−0.21521 ± 0.00775` (`−27.8`) | `0.92522` (`1.3348`) | `−0.24590 ± 0.00312` (`−79.0`) | `1.665` / `2.738` / `0.90205` |
| **R=4** | `0.916` (`−0.849`) | **`0.83111` (`1.1990`)** | `−0.11254 ± 0.00410` (`−27.5`) | **`0.81428` (`1.1748`)** | `−0.11094 ± 0.00254` (`−43.6`) | `1.637` / `3.794` / `0.91341` |

`init_rms=0.23386` (FineWeb) / `0.22655` (LN-EPUB); `gshare=46.82%`. Compared to `v15a-60k`, total loop refinement `n4−n1` steepened from `−0.88057 → −1.03340` nats on FineWeb and `−1.01898 → −1.24274` nats on LN-EPUB.

## 4. Entity Diagnostics & `bal_minp` 12-Prompt Prose Panel

Sources: [`entity_handling_fineweb.json`](./entity_handling_fineweb.json), [`entity_handling_epub.json`](./entity_handling_epub.json), [`ab_samples_bal_minp.md`](../samples/v15a-cm/ab_samples_bal_minp.md), [`ab_samples_bal_minp.html`](../samples/v15a-cm/ab_samples_bal_minp.html).

| Metric | `v15a-60k` (FineWeb / LN-EPUB) | `v15a-cm-72k` (FineWeb / LN-EPUB) |
| --- | --- | --- |
| **`name_split` (`word0 / name0`)** | `1.000 / 1.000` | `1.000 / 1.000` |
| **`recall` @ `200 B` (margin, seen/ctrl)** | `+2.5603` (`76.1%`) / `+2.5683` (`79.3%`) | `+2.2411` (`74.1%`) / `+2.2421` (`74.4%`) |
| **`recall` @ `500 B` (margin, seen/ctrl)** | **`+2.5619`** (`77.4%`) / `+2.2496` (`71.2%`) | `+2.1915` (`72.6%`) / **`+2.2611`** (`74.1%`) |
| **`recall` @ `1000 B` (margin, seen/ctrl)** | **`+2.4688`** (`74.0%`) / `+1.8775` (`61.5%`) | `+2.2094` (`70.5%`) / **`+2.1997`** (`71.7%`) |
| **`mention 1 → 5` (familiar / invented / nonsense)** | `378.4×` / `12.76×` / `5.86×` | `87.7×` / `4.57×` / **`13.74×`** |
| **Exact `re_emission` (fam / inv / nons, `n=18`)** | `6/18` / `8/18` / `1/18` | **`11/18`** / `7/18` / **`7/18`** |
| **`bal_minp` Sampled `distinct-2` / `rep-3`** | **`0.847`** / `0.667` | `0.838` / **`0.500`** (`greedy rep-3 0.917`) |

## 5. Stage 1 Gate Scorecard & Coherence Verdict

- **Passed:** No FineWeb forgetting (`1.1990 <= 1.215`, beats `v15a-60k` by `−0.0093`), LN-EPUB retention (`1.1748 <= 1.185`), strong Code/Math acquisition (`0.7802` / `1.1229` with `resample −2.62 / −2.37` nats), stronger 4-pass loop (`n4−n1 = −1.0334 / −1.2427`), LN-EPUB long-range recall gain (`+1.878 → +2.200` at `1000 B`), and invented/familiar/nonsense re-emission (`7/18`, `11/18`, `7/18`).
- **Soft miss:** FineWeb `recall500` dipped slightly below the `+2.30` gate (`+2.1915` vs `+2.5619`, still `72.6%` surprise reduction) while LN-EPUB `recall500` improved (`+2.2611`).
- **Qualitative coherence verdict:** Non-LN factual/descriptive prompts improved markedly (`fineweb_hist_1` stays on 19th-century railway grain supply instead of drifting to North Sea fish markets; `fineweb_sci_1` stays on coastal marsh surge/water chemistry; `multichar_1` and `fantasy_entity_1` show less modern LN cliché intrusion; `rep-3` dropped `0.667 → 0.500`). However, local semantic glitches remain after ~1–2 sentences (`"said the lantern"`, `"bucket of condom"`, `"software develow"`), confirming `48.66M` capacity/architecture—not just data mix—is the next bottleneck (Stages 2–3).
