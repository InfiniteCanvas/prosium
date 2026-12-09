# v13 Goal — Depth-Starved Prose Yardstick & Clean Looped Refinement

**Created:** 2026-12-03 (Updated 2026-12-04)  
**Status:** DONE — Step 2 + 2b PASSED; Step 3 Downstream Baselines, Diagnostics & Frozen `v14` Harnesses Complete

---

## Objective

Behind `v12`'s load-bearing 1-stage local byte codec (`--n-stages 1`, `2+2` `window=16` attention stage 0, `d_outer=160`, untied Eq. 4 router — see [../../../versions/v12-1stage-loop/README.md](../../../versions/v12-1stage-loop/README.md)):

1. Establish a **width-matched, depth-starved prose yardstick** (`L=1, R=1` vs `L=6, R=1`), fixing `v12`'s `2A` vs `2C` confound where `2A` was `2.5×` wider (`d_inner=960` vs `384`).
2. Test **fixed-`R` looping (`R=6`)** without `R=1` readout pressure, then isolate stabilization levers **one variable at a time** (`--inner-write-norm` vs `--inner-input-mix` scalar `(1-α)*m + α*x`), informed by `v12` telemetry and *Huginn* (`arXiv:2502.05171`), *Ouro* (`arXiv:2510.25741`), and *Closing the Loop* (`arXiv:2610.00673`).
3. Once a clean prose loop win is established (or on the strongest codec checkpoint), evaluate on **warm-start chunked retrieval** (`chunked_pointer.py`) and **structured world-state → NPC bark conditioning** (via [../../../tools/sft/gen_rpg_sft.py](../../../tools/sft/gen_rpg_sft.py) / [../../todo/rpg-npc-sft.md](../../todo/rpg-npc-sft.md)), targeting an asynchronous CPU-friendly NPC dialogue model.

---

## Step 1 — Initial Matched-Width Probe (`d_inner=512`, 5k steps — DONE, Gate Not Cleared)

Common config: `--n-stages 1 --d-outer 160 --d-inner 512 --fineweb-bytes 400000000 --steps 5000 --seed 1337`. Uniform floor `5.5452` nats; negative delta = path helps.

| arm | run dir | params | trainer bpb @4999 | 64 KB `full_bpb` | `keep0` @4900 | `gshare` | `abl` (nats) | `gate_zero` (nats) | `resample` (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1A (`L=1, R=1`)** | `runs/v13-1s-d512-L1-R1` | 4,226,464 | `1.7043` | `1.7460` | `0.22` | `18.60%` | `−0.3382 ± 0.0054` | `−1.0143 ± 0.0169` | `−0.0984 ± 0.0067` |
| **1B (`L=6, R=1`)** | `runs/v13-1s-d512-L6-R1` | 18,813,344 | **`1.6840`** | **`1.7252`** | `0.22` | `21.74%` | `−0.4013 ± 0.0053` | `−1.2672 ± 0.0108` | `−0.1139 ± 0.0076` |

**Diagnosis:** Both arms passed T9 Item 3 cleanly (`gate_zero −1.01 / −1.27`, `resample −0.098 / −0.114`), **but** the `1A → 1B` depth gap was only `−0.0203` bpb (`−0.0208` on 64 KB), failing the `≥ 0.05` bpb gate. At 5,000 steps (164 MB), 18.8M `1B` was undertrained (~8.7 B/param) and only pulled ahead after step 3,499 (`−0.006 → −0.010 → −0.015 → −0.020`), while `v12 2C` (`d_inner=384, L=12`) had already hit `1.6384` bpb.

---

## Step 2 — Overnight Matched-Width & Fixed-Loop Suite (`d_inner=384`, 15,000 steps — DONE, BOTH GATES PASSED)

Moves to `d_inner=384` over **15,000 steps (~492 MB fresh FineWeb from `fineweb_11500mb`)**, seed `1337`, giving ~11M `L=6` ~45 B/param (no undertraining confound).

Common flags:
`--n-stages 1 --d-outer 160 --d-inner 384 --stage0-pattern A --stage0-window 16 --stage0-encoder-layers 2 --stage0-decoder-layers 2 --chunk-rate-weight 0.5 --chunk-rate-stages 0 --stage0-downsample 4.57 --inner-pattern A --inner-gate-init 1.0 --inner-pre-blocks 0 --inner-post-blocks 0 --fineweb-bytes 11500000000 --gutenberg-bytes 0 --steps 15000 --batch-size 4 --block-size 2048 --grad-accum 4 --lr 3e-4 --lr-mults 3.0,1.7,0.9 --warmup-frac 0.05 --decay-frac 0.2 --eval-every 1000 --log-every 200 --ckpt-every 5000 --abl-bytes 65536 --seed 1337`

| arm | run dir | config change vs common | role |
| --- | --- | --- | --- |
| **A** | `runs/v13-ov-d384-L1-R1` | `--inner-layers 1 --inner-loops 1` (`2,931,360`) | Shallow depth-starved lower bound |
| **B** | `runs/v13-ov-d384-L6-R1` | `--inner-layers 6 --inner-loops 1` (`11,045,280`) | Unshared 6-layer depth upper bound |
| **C** | `runs/v13-ov-d384-L1-R6-fixed` | `--inner-layers 1 --inner-loops 6` (`2,933,280`) | Pure fixed-`R` loop (`1/sqrt(20)` scaling, no `random_passes`) |
| **D** | `runs/v13-ov-d384-L1-R6-wnorm` | `--inner-layers 1 --inner-loops 6 --inner-write-norm` (`2,933,280`) | 1-variable test of output-bounded write norm |
| **E** | `runs/v13-ov-d384-L1-R6-mix` | `--inner-layers 1 --inner-loops 6 --inner-input-mix` (`2,933,281`) | 1-variable test of scalar `(1-α)*m + α*x` input injection |

Post-run instruments on `ckpt_0015000.pt`: `probe_abl.py --bytes 65536 --batch 2` (all 5 arms) and `probe_pass_norms.py` (Arms C, D, E).

### Pre-registered Overnight Decision Gates

1. **Yardstick gate — PASSED:** Arm B (`L=6, R=1`) beats Arm A (`L=1, R=1`) by **≥ 0.05 bpb** on held-out 64 KB FineWeb (`full_bpb` and trainer `heldout_fineweb_bpb`). Measured: **`−0.0807` bpb trainer / `−0.0743` bpb 64 KB**.
2. **Loop win gate — PASSED by Arm D (`L=1, R=6 + --inner-write-norm`):**
   - beats Arm A (`L=1, R=1`) by **≥ 0.03 bpb** (`−0.0508` trainer, `−0.0457` 64 KB),
   - satisfies T9 Item 3 (`gate_zero <= -0.05` and `resample <= -0.05` under the `5.5452` uniform floor): **`−1.1321` / `−0.3476` nats**, and
   - maintains healthy multi-pass updates in `probe_pass_norms.json` (no 10× Pass-1 norm spike and no `cos_prev > 0.999` fixed-point collapse).

### Measured Step 2 Results (15,000 steps, seed 1337)

Uniform floor `5.5452` nats; negative ablation deltas = inner path / routing helps.

| arm | params | trainer bpb @14999 (Δ vs A / % gap) | 64 KB `full_bpb` (Δ vs A / % gap) | `keep0` @14800 / `p0_std` | `gshare` | `gate_zero` (nats) | `resample` (nats) | `n6 − n1` (nats) | `probe_pass_norms.json` summary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A (`L1,R1`)** | 2,931,360 | `1.5959` (`+0.0000` / 0.0%) | `1.6445` (`+0.0000` / 0.0%) | `0.217` / `0.187` | `18.85%` | `−1.1368 ± 0.0169` | `−0.1580 ± 0.0098` | — | — |
| **B (`L6,R1`)** | 11,045,280 | **`1.5153`** (`−0.0807` / 100.0%) | **`1.5701`** (`−0.0743` / 100.0%) | `0.223` / `0.313` | `30.81%` | `−1.2656 ± 0.0155` | `−0.3288 ± 0.0171` | — | — |
| **C (`L1,R6-fixed`)** | 2,933,280 | `1.5793` (`−0.0166` / 20.6%) | `1.6265` (`−0.0179` / 24.1%) | `0.216` / `0.255` | `28.38%` | `−1.3828 ± 0.0134` | `−0.1413 ± 0.0100` | `−0.9102 ± 0.0088` | `step_rms 0.98→0.59→4.98`, `m_rms 1.11→8.49`, `cos_prev 0.62→0.94→0.80→0.92` |
| **D (`L1,R6-wnorm`)** | 2,933,280 | **`1.5451`** (`−0.0508` / **63.0%**) | **`1.5988`** (`−0.0457` / **61.4%**) | `0.222` / **`0.312`** | **`39.72%`** | `−1.1321 ± 0.0146` | **`−0.3476 ± 0.0165`** | `−0.5859 ± 0.0124` | `step_rms 1.04..1.30`, `m_rms 1.10..5.07`, `cos_prev 0.30..0.987`, `rel_move 1.92..0.33` |
| **E (`L1,R6-mix`)** | 2,933,281 | `1.5901` (`−0.0059` / 7.3%) | `1.6408` (`−0.0037` / 5.0%) | `0.212` / `0.241` | `26.89%` | `−1.2147 ± 0.0158` | `−0.1281 ± 0.0100` | `−0.8182 ± 0.0129` | `step_rms 0.80..5.33`, `m_rms 0.94..9.83`, `cos_prev 0.55..0.93→0.82→0.92` (`α=0.21468`) |

**Diagnostic takeaway:**
- **Gate 1 (Yardstick) PASSED:** Arm B (`L=6, R=1`, `11.05M`) beat Arm A (`L=1, R=1`, `2.93M`) by `−0.0807` bpb trainer (`1.5153` vs `1.5959`) and `−0.0743` bpb on 64 KB eval (`1.5701` vs `1.6445`), clearing `≥ 0.05` bpb.
- **Gate 2 (Loop Win) PASSED by Arm D (`L=1, R=6 + --inner-write-norm`, `2.93M`):** `1.5451` trainer (`−0.0508` vs A, **63.0%** of the `A → B` depth gap) and `1.5988` on 64 KB (`−0.0457` vs A, **61.4%** of the gap), clearing `≥ 0.03` bpb with `3.77×` fewer total params (and `6×` fewer inner-layer params) than Arm B. T9 Item 3 passed strongly (`gate_zero = −1.1321 ± 0.0146`, `resample = −0.3476 ± 0.0165` nats — stronger than 11M Arm B's `−0.3288`, `gshare = 39.72%`, router sharpened to `p0_std = 0.312` / `p0_frac_thr = 0.033` matching Arm B's `0.313` / `0.030`). Pass norms stayed bounded (`step_rms = 1.04..1.30`, `m_rms = 1.10..5.07`, `cos_prev = 0.30..0.987`, `rel_move = 1.92..0.33`), and gates remained positively correlated (`gate_corr_vs_0 = [+0.48, +0.76, +0.74, +0.73, +0.44]`).
- **Why Arms C (`fixed`) and E (`input_mix`) missed the gate:** Both suffered late-pass norm explosion (`step_rms` jumped to `4.98` in C and `5.33` in E at pass 6; `m_rms = 8.49 / 9.83`) with anti-correlated late gates (`gate_corr_vs_0 = −0.53..−0.73`), closing only `20.6%` (`C`: `1.5793`) and `7.3%` (`E`: `1.5901`, `α = 0.21468`) of the gap.

---

## Step 2b — Confound Control (`v13-ov-d384-L1-R1-wnorm` — DONE — Confound Cleared)

Tested `L=1, R=1 + --inner-write-norm` under the exact same 15,000-step Step 2 config (`seed 1337`, 78.9 min, `runs/v13-ov-d384-L1-R1-wnorm`) to isolate how much of Arm D's win comes from `R=6` looping versus `--inner-write-norm` alone at `R=1`.

| arm | params | trainer bpb @14999 | 64 KB `full_bpb` | `keep0` @14800 / `p0_std` / `p0_frac_thr` | `gshare` | `abl` (nats) | `gate_zero` (nats) | `compute` (nats) | `resample` (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A-wn (`L1,R1+wn`)** | 2,931,360 | `1.5873` | `1.6369` | `0.207` / `0.247` / `0.157` | `30.15%` | `−0.5335 ± 0.0127` | `−0.3240 ± 0.0087` | `−0.1781 ± 0.0065` | `−0.2920 ± 0.0117` |

**Attribution breakdown (`A → A-wn → D`):**
- **`A → A-wn` (`--inner-write-norm` alone at `R=1`):** `−0.0086` bpb trainer / `−0.0076` bpb 64 KB (~17% of total `A → D` gain; improves inner hygiene and `resample` `−0.1580 → −0.2920` nats).
- **`A-wn → D` (pure `R=1 → R=6` looping, `write_norm` held fixed):** **`−0.0422` bpb trainer / `−0.0381` bpb 64 KB** (**83%** of total `A → D` gain; still clears the `≥ 0.03` bpb gate; closes **58.6%** trainer / **57.1%** 64 KB of the `A-wn → B` depth gap with just `1,920` extra parameters; multiplies `gate_zero` `3.5×` (`−0.3240 → −1.1321`) and `compute` `3.7×` (`−0.1781 → −0.6563`), and sharpens Stage-0 routing from `p0_std = 0.247 / p0_frac_thr = 0.157` to `0.312 / 0.033`).

---

## Step 3 — Warm-Start Retrieval, Zero-Training Diagnostics & Game-Shaped NPC Eval (DONE)

Artifacts under `runs/v13-step3/`:

1. **WP1 Zero-Training Diagnostics (`experiments/train/probe_v13_diag.py`, `runs/v13-step3/wp1/`):**
   - **Arm D 64 KB FineWeb pass curve (`R=1..6`, `n=32` windows, `arm_d_pass_curve.json`):** `1.69413 → 1.50452 → 1.23072 → 1.14296 → 1.11664 → 1.10820` nats (`2.4441 → 1.5988` bpb). Passes 5 and 6 remain statistically significant (`−0.02632 ± 0.00116`, `z=−22.7`; `−0.00844 ± 0.00087`, `z=−9.7`), though **94.1%** of the `R1→R6` reduction (`−0.55118 / −0.58594` nats) occurs by Pass 4 (caveat: fixed-`R=6` truncation mixes lost compute with readout distribution shift).
   - **1-stage novel entity handling (`entity_handling.json`):** Stage 0 operates at subword granularity (`word_stage0 / name_stage0 = 0.681 / 0.846` for `A-wn`, `0.901 / 1.000` for `D`, `1.000 / 1.000` for `B`, `n=91`). `recall500` margins are near zero (`+0.0035` / `+0.0058` / `+0.0044`), invented mention-1..5 curves are flat (`2.867→2.887`, `2.596→2.530`, `2.659→2.749`), and continuation re-emission is `0/18` across all three arms.
2. **WP2 Warm-Start Retrieval (`experiments/train/chunked_pointer.py`, `fixed12`, 8k steps, `n=1000` eval):**
   - Under `prompt_weight=1.0, lr=3e-4, lr_mults=1,1,1` (`cp-A-wn`, `cp-D`, `cp-B`), warm-starting kept the inner path load-bearing (`gate_zero d_ce = −0.443 / −1.414 / −2.189`, `resample d_ce = −1.266 / −0.167 / −0.905`) and `A-wn`/`D` kept clean entity chunking (`ent_split = 0.097 / 0.184`, `colon_hit = 0.981 / 0.781` vs `B`'s `0.957 / 0.293`), **but all three arms stalled at the `0.430` nats/byte `fixed12` guess+`start`-echo saddle** (`acc = 0.190 / 0.188 / 0.191`, `k=1..4 ≈ 0.07–0.08 / 0.22 / 0.17 / 0.29`, `s0_res = 0.975 / 0.892 / 0.840`).
   - A follow-up `D` diagnostic with `prompt_weight=0.0, max_k=1, lr=5e-4, lr_mults=0.3,1.0,2.0` (`cp-D-diag-pw0-k1`, 4k steps, `n=500`) collapsed to constant `'kela'` prediction (`acc = 0.082`, `ans_ce = 0.442`, `resample d_ce = +0.0001`). Warm-starting alone does not break Stage 0's `s0_res` shortcut on synthetic tables.
3. **WP3 RPG NPC Bark Eval Harness & Matched SFT (`build_rpg_split.py`, `sft_rpg.py`, `eval_rpg_barks.py`, `render_rpg_html.py`):**
   - Built frozen strictly disjoint split (`runs/v13-step3/rpg_data/`: `9,000` train / `540` eval, `SPLIT_SEED=778899`, `0` text/prompt/entity/tuple leakage).
   - **Zero-shot (`base_*.json`):** `bark_bpb = 2.2202` (`A-wn`) / `2.1788` (`D`) / `2.1617` (`B`) — `D` closes **70.8%** of the zero-shot gap (`fact_bpb`: `2.6174 → 2.5554 → 2.5073`, 56.3%).
   - **Matched SFT (`ckpt_best.pt`, `2,250` max steps, `lr=1.5e-4`, `n=540`):**
     - `A-wn` (`best@500`): `bark_bpb = 1.1964`, `gz = −0.8714`, `rs = −1.2935`, `gshare = 33.8%`, sampled strict pass = **`36.3%`** (greedy `37.4%`), slot `34.3%`, paraphrase `8.1%`, accent `16.7%`, `d2 = 0.241`, `rep_3 = 0.150`.
     - **`D` (`best@750`):** `bark_bpb = 1.1151` (**45.3%** of `A-wn→B` bpb gap), **`gz = −2.4944`, `rs = −1.4551`, `gshare = 44.7%`**, sampled strict pass = **`44.8%`** (greedy **`46.5%`** — **beating 11M Arm B**), slot **`46.3%`** (`50.0%` greedy), paraphrase **`18.0%`** (`18.7%` greedy), accent **`35.6%`**, `d2 = 0.288`, `rep_3 = 0.054`.
     - `B` (`best@500`): `bark_bpb = 1.0169`, `gz = −2.2491`, `rs = −1.5984`, `gshare = 37.9%`, sampled strict pass = `43.3%` (greedy `45.4%`), slot `37.0%`, paraphrase `16.2%`, accent `27.8%`, `d2 = 0.280`, `rep_3 = 0.193`.
     - All three arms scored `0/128` (`0.0%`) on 3-field unseen `rumor`/`gossip` paraphrase barks, and pure SFT without pretraining replay forgot FineWeb prose (`1.637→2.645` / `1.599→3.044` / `1.570→2.451` bpb).
   - Standalone HTML viewers: `benchmarks/samples/v13/rpg_bark_samples.html` (20-prompt RPG panel) and `benchmarks/samples/v13/v13_prose_samples.html` (12-prompt prose/register panel via `sample_panel.py`, wired into `train_v5.py`).
