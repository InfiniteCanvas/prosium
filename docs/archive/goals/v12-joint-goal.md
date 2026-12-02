# v12 Joint Goal — 1-Stage Dynamic Codec + Load-Bearing Looped Core

**Created:** 2026-12-02  
**Status:** Completed (Milestone 1 diagnostic negative; Milestone 2 completed — T9 Item 3 cleared, prose loop pass delta small)

## Objective

Prove a single architecture combining:
1. A working **dynamic byte-level encoder** (`v10-a` local codec: `n_stages=1`, stage-0 attention-only `window=16`, `2+2` layers, untied Eq. 4 router q/k — Step 1b proved untied is required, chunk-rate anchor).
2. A working **load-bearing looped inner core** (`flat-pointer` mechanism: shallow shared global-attention block `L=1..2`, `pre=0, post=0`, `gate_init=1.0`, no `write_norm`, no `orthogonal_write`, pass count `R` sampled per batch from step 0).

Because there is no 9-layer GDN stage 1 and no global mixer in stage 0, the looped core is the **only** long-range sequence trunk.

---

## Milestone 1 (Step 1) — Synthetic Joint Proof: Chunked Pointer Chasing

- **Script:** `experiments/train/chunked_pointer.py`
- **Run directory:** `runs/step1-chunked-pointer/`
- **Setup:** Disjoint pool of 2,000 pronounceable 4–6 byte entity names (`GATE_SPLIT_SEED = 778899`, 1,600 train / 400 eval). 12-node permutation tables, `k ∈ {1..4}`, `prompt = f"{rules}\nk={k} {start}:"`, `HNetV5ByteLM(n_stages=1, d_outer=128, d_inner=256, stage0_window=16, stage0_enc=2, stage0_dec=2, inner_layers=1, inner_loops=6, inner_gate_init=1.0)`, `R ~ Uniform(1..6)` per batch, `steps = 25,000`.
- **Eval instrument:** `n = 1,000` held-out docs (seed `1234`), greedy autoregressive full-name decode up to `\n` for each `R ∈ 1..6`, plus `gate_zero` and `resample` ablations at `R=6` and boundary diagnostics.

### Pass Criteria (all required)
1. **Pass staircase across `R` (disjoint names, `n = 1,000`, greedy full-name exact match):**
   - `R=1` fails on `k >= 2` (`< 0.50`).
   - `acc(k=1..3)` at `R >= k+1` reaches `>= 0.90`.
   - Overall accuracy at `R=6` reaches `>= 0.85` with `acc(R=6) - acc(R=1) >= 0.50`.
2. **Zero Stage-0 bypass:** `gate_zero` and `resample` at `R=6` collapse full-name accuracy toward ~0 and sharply raise answer CE.
3. **Healthy dynamic chunking:** `0.12 <= keep0 <= 0.28`, `p0_std > 0.15`, entity internal-split rate `< 0.25`, and query-delimiter `:` boundary hit rate `>= 0.70`.

### Measured Results — Diagnostic Negative (Revisit via Prose-Pretrained Fine-Tuning After Milestone 2)

Four synthetic pointer-chasing runs (`~31` min total) isolated two structural facts and a cold-start saddle point:

| run | change | params | `acc(R=1..max)` | `keep0` | `ent_split` | `gate_zero` / `resample` CE delta | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `runs/step1-chunked-pointer` | 2,000 disjoint CVCV entities (1,600/400), tied router, `prompt_w=0.1` | 1.27M | `0.002` flat (`R=1..6`) | 0.185 train / 0.308 eval | 0.604 | `+0.767` / `+0.005` nats | pad-diluted router anchor + train-pool memorisation |
| `runs/step1b-chunked-pointer-12ent` | 12 shared-prefix entities, unpadded `doc_mask` router loss, tied router, `prompt_w=1.0` | 1.27M | `0.190..0.193` flat (`R=1..6`, `ans_ce=0.430`) | 0.179 train / 0.172 eval | 0.430 | `+0.431` / `+0.549` nats | inner load-bearing, but tied router double-fires around delimiters |
| `runs/step1c-oracle-delims` | oracle delimiter boundaries (`' '`, `'>'`, `':'`, `'\n'`), `prompt_w=0.1` | 1.28M | `0.19` flat (`R=1..6`, `ans_ce=0.430`) | 0.188 | 0.000 | `+0.017` / `+0.001` nats | inner output ignored; `s0_res=2.25` vs `inner_out=1.03` |
| `runs/step1d-oracle-k2` | oracle delims, `d_outer=d_inner=256`, `max_k=2, R=1..4`, `prompt_w=0.0`, `lr_mults=1.0,1.0,1.0` | 3.36M | `0.13` flat (`R=1..4`, `ans_ce=0.437`) | 0.188 | 0.000 | `+0.000` / `+0.0001` nats | Stage-0 `residual_proj` (`s0_res=1.874`) settles on 12-entity floor; loop unused |

**Key findings from Milestone 1:**
1. **Unpadded router loss (`doc_mask`):** Fixed the pad-dilution bug where trailing `\n` pad bytes made train `keep0=0.185` correspond to eval `keep0=0.308`.
2. **Untied Stage-0 router required (`router_tie_outer=False`):** A tied router (`cos(u_t, u_{t-1}) < 0`) is symmetric and double-fires around single-byte delimiters (`|z|o|ra|>`, `s|aba|:t|ali|`), burning chunk budget and leaving long spans unchunked. Stage 0 in Step 2 uses the untied Eq. 4 router (`v10-a` convention).
3. **Cold-start saddle point:** On cold-start synthetic entity tables, Stage 0 immediately reaches the 12-entity uniform guess floor (`ans_ce ≈ 0.437`) via `residual_proj` (`s0_res = 1.874`), starving the looped core of clean operand routing (`resample = +0.0001`). FineWeb prose avoids this because local `window=16` cannot predict long-range prose (`v10-a` `abl = -0.202` nats), so we move directly to Milestone 2 (`runs/step2-1s-L2-R6` first, fail-fast).

---

## Milestone 2 (Step 2) — Prose Capacity-Per-Parameter Proof (400 MB FineWeb)

- **Script:** `experiments/train/train_v5.py --n-stages 1` + `experiments/train/probe_abl.py`
- **Arms (`5,000` steps each, seed `1337`, 400 MB FineWeb cache, 64 KB fixed eval buffer):**
  - **2A — Depth-Starved Control:** `runs/step2-1s-L2-R1/` (`L=2, R=1`, `d_inner=960`)
  - **2B — Looped Core:** `runs/step2-1s-L2-R6/` (`L=2, R=6`, `d_inner=960`, `--random-passes 1,6`)
  - **2C — Param-Matched Deep Reference:** `runs/step2-1s-L12-R1/` (`L=12, R=1`, `d_inner` matched to ~2A/2B)

### Pass Criteria (all required)
1. **T9 Item 3 gate on `step2-1s-L2-R6` (64 KB buffer):** `gate_zero <= -0.05` nats (under uniform floor `5.5452`) **and** `resample <= -0.05` nats.
2. **Steep, non-flat 64 KB pass curve on `step2-1s-L2-R6`:** `n6 - n1 <= -0.05` nats (far above the `0.005` bpb noise bar) and monotonic or near-monotonic improvement with `R`.
3. **Capacity gain over depth-starved control:** `step2-1s-L2-R6` beats `step2-1s-L2-R1` on `heldout_fineweb_bpb` by `>= 0.05` bpb; report exact gap vs `step2-1s-L12-R1`.
4. **Healthy stage-0 router:** `keep0` near `0.22` (`~1/4.57`) and low invented-name internal-split rate (`probes_v5.name_split`).

### Measured Results — Completed (2026-12-02)

Full details and per-pass norm traces in [versions/v12-1stage-loop/README.md](../../../versions/v12-1stage-loop/README.md).

| arm | params | trainer bpb @4999 | 64 KB `full_bpb` | `keep0` @4900 | `abl` (nats) | `gate_zero` (nats) | `resample` (nats) | `n6 − n1` (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **2A (`step2-1s-L2-R1`)** | 21,958,560 | **1.6376** | 1.6885 | 0.234 | `−0.4406 ± 0.0082` | `−1.7312 ± 0.0143` | `−0.2646 ± 0.0152` | — |
| **2B (`step2-1s-L2-R6`)** | 21,963,360 | 1.7045 | 1.7482 | 0.221 | `−0.3587 ± 0.0045` | **`−1.7661 ± 0.0106`** | **`−0.0976 ± 0.0072`** | `−0.00138 ± 0.00035` |
| **2C (`step2-1s-L12-R1`)** | 20,781,984 | 1.6384 | **1.6818** | 0.228 | `−0.4325 ± 0.0062` | `−1.1583 ± 0.0119` | `−0.2426 ± 0.0116` | — |
| **2B-norm (`inner_proj + state_norm`)** | 22,270,720 | 1.7511 | 1.7995 | 0.225 | `−0.5508 ± 0.0056` | `−0.3985 ± 0.0072` | `−0.0165 ± 0.0026` | `+0.00096 ± 0.00028` |

**Milestone 2 Gate Check:**
1. **T9 Item 3 (`gate_zero <= -0.05` AND `resample <= -0.05`):** **PASSES** across all three baseline arms (`2B`: `−1.766` / `−0.098`; `2A`: `−1.731` / `−0.265`; `2C`: `−1.158` / `−0.243`). All are well below the uniform floor (`5.5452`).
2. **Pass curve (`n6 − n1 <= -0.05`):** **FAILS magnitude threshold** (`2B`: `−0.00138 ± 0.00035` nats = `3.9σ`, real and monotonic through `n5` at `−0.00140`, due to `14.67`-RMS pass-1 dominance under `random_passes=1,6`; `2B-norm` creates a `cos=0.99990` fixed-point attractor at `+0.00096` nats).
3. **Capacity gain over depth-starved control (`2B` beats `2A` by `>= 0.05` bpb):** **FAILS** (`2A` `1.6376` beats `2B` `1.7045` by `0.0669` bpb; `2A` and `2C` tie within `0.007` bpb on 64 KB buffer).
4. **Stage-0 router & entities:** `keep0 = 0.221–0.234` (healthy near `1/4.57 = 0.219`); at stage-0 resolution (`~4.57` B/chunk), 9-byte tokens contain internal subword boundaries (`word_stage0 = 1.0`, `name_stage0 = 0.946–1.000`, since stage 1's `~37` B/chunk level is absent).
