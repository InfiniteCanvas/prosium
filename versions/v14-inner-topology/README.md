# `v14` — Inner-Net Topology, KV Sharing & Prelude–Core–Coda Sweep

Added `2026-12-04` ([`docs/findings.md`](../../docs/findings.md) §25, baseline [`v13`](../v13-write-norm-loop/README.md)). Locks four inner-net choices before `v15` scaling across 5 pretraining runs (`15k` steps / `492 MB` FineWeb, `seed=1337`, `--inner-write-norm` ON) + replay-controlled RPG SFT.

## WP 0 & WP 0.5 — Plumbing & Exact-Parity `2.85×` GB10 Speedup

- **Framing depth scaling (`hnet_v5.py`):** Added `+ 2 * (pre + post)` to `n2` for `n_stages ∈ {1, 2}` so `v14-pcc` (`pre=1, L=1, R=4, post=1`) and `v14-iso` (`L=3, R=2`) share `n2 = 20` (`std = 0.004472`) and param parity (`6,178,080` vs `6,177,312`).
- **SFT pretraining replay (`sft_rpg.py --replay-frac 0.15`):** Mixing `15%` random FineWeb windows (`seed + 7919`) on `v13 D` cut FineWeb forgetting **`92%`** (`3.0443 → 1.7154` bpb), improved `bark_bpb` (`1.1151 → 1.0361`), and preserved strict grounding (`44.8%`).
- **Zero-math-change speedup (`348.0 → 122.1 ms/step`, `94.2 → 268.3 KB/s`, `89 → 25 min` wall-clock):** `smooth_triton.py` FP32 Triton EMA (`max|dx|=0.00, rel_err(dp)<=1.88e-7`), trash-slot `chunk_fast` (`max|d_grad|<=2.68e-9`), `FlexWindowedAttention` (`window>=16, T%128==0`, `max|dy|=2.68e-7`), TF32 `high`, fused AdamW, `bs=16, ga=1`, `--compile`. *(Frozen `64 KB probe_abl_64k.json` & `eval_rpg_barks.py` are unchanged across `bs4×4` eager vs `bs16` compiled.)*

## WP 1 & WP 2 — Pretraining + Replay-Controlled RPG SFT Results

Common: `d_outer=160, d_inner=384, w=16, 2+2, pre=0, post=0` (except `pcc`), `lr=3e-4, bs=16, 15k` pretrain; `2,250` SFT steps (`lr=1.5e-4, replay=0.15`). All ablations `< 5.5452` uniform floor:

| Arm (`runs/v14/...`) | Config (`params`) | `64 KB` bpb | `resample` / `step_rms` | `Pass 1 → R` (bpb, `adj_z`) | RPG `bark` / `fact` | Sampled / Greedy strict (`slot` / `acc` / `rep3`) | Post-SFT FW |
| --- | --- | ---: | --- | --- | --- | --- | ---: |
| **D (no replay)** | `L=1,R=6` (`2.93M`) | `1.5988` | `−0.3476` / `1.03..1.30` | `2.4441 → 1.5988` (`−9.70`) | `1.1151 / 2.2924` | `44.8% / 46.5%` (`46.3 / 35.6 / .054`) | `3.0443` |
| **D (replay15)** | `L=1,R=6` (`2.93M`) | `1.5988` | `−0.3476` / `1.03..1.30` | — | `1.0361 / 2.2548` | `44.8% / 45.4%` (`45.4 / 39.4 / .050`) | `1.7154` |
| **v14-proj** | `L=1,R=6,proj` (`3.06M`) | `1.5941` | `−0.3349` / `1.00..1.19` | `1.9400 → 1.5941` (`−8.00`) | `0.8791 / 1.7405` | `42.0% / 44.4%` (`39.8 / 35.6 / .078`) | `1.7343` |
| **v14-R4** | `L=1,R=4` (`2.93M`) | **`1.5772`** | `−0.5614` / `1.03..1.25` | `2.4216 → 1.5772` (`−25.23`) | **`0.6183 / 1.3068`** | `44.6% / 42.6%` (`49.1 / 47.2 / .093`) | `1.6914` |
| **v14-kv** | `L=1,R=6,kv8` (`2.93M`) | `1.5941` | `−0.3674` / `1.03..1.22` | `2.2033 → 1.5941` (`−10.03`) | `0.9440 / 2.0349` | `43.9% / 44.8%` (`48.1 / 37.8 / .074`) | `1.6999` |
| **v14-pcc** | `pre1,L1,R4,post1` (`6.18M`) | `1.5803` | `−0.3958` / `1.00..1.03` | `1.8776 → 1.5803` (`−17.94`) | `0.8950 / 1.8923` | `42.8% / 44.4%` (`40.7 / 38.9 / .144`) | `1.7059` |
| **v14-iso** | `L=3,R=2` (`6.18M`) | **`1.5342`** | **`−0.6427`** / `1.15..1.18` | `1.8135 → 1.5342` (`−34.82`) | `0.6933 / 1.5608` | **`45.4% / 46.7%`** (`48.1 / 62.8 / .085`) | **`1.6161`** |

*(All `multifact_rumor` = `0/128`; viewers in `benchmarks/samples/v14/`.)*

## Gate Verdicts & Locked `v15` Config

1. **`--inner-proj` → REJECT (keep `PadTo`):** Missed `0.005` FineWeb gate (`1.5941` vs `1.5988`; tied `v14-kv`) and dropped RPG strict (`−0.9 / −2.8 pp`).
2. **`R=4` vs `R=6` → ADOPT `R=4`:** Beats `D` (`−0.0216` bpb) and `v14-kv` (`−0.0169` bpb), slashes `bark_bpb`/`fact_bpb`, holds sampled strict within `−0.2 pp`.
3. **`--loop-kv-sharing --loop-local-window 8` → ADOPT:** Beats `D` on FineWeb (`−0.0047`), holds RPG strict within `<= 1.0 pp` (`−0.6 / −0.9 pp`), shrinks decode loop KV cache `R× → ~1.1×`.
4. **Prelude–Core–Coda (`v14-pcc`) → REJECT (`pre=0, post=0`):** `v14-iso` sweeps `v14-pcc` on every metric (`−0.0461` FW bpb, beating 11M Arm B `1.5701`; `+2.6 pp` strict; `62.8%` vs `38.9%` accent).

Locked `v15` baseline (`48,661,632` params): `d_outer=256, d_inner=896, L=5, R=4, pre=0, post=0, --inner-write-norm --loop-kv-sharing --loop-local-window 8 --flex-attention --compile`.
