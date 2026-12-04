# What Works, and Why Combining Them Has Been Hard

**Date:** 2026-12-02  
**Scope:** Versions `v1`–`v12` and `flat-pointer` ([docs/findings.md](findings.md), [versions/README.md](../versions/README.md))  
**Sign convention:** For all loss-ablation deltas (`abl`, `gate_zero`, `compute`, `resample`, `n_R − n_1`), **negative means the path/extra pass helps** (ablation raises loss over baseline); the uniform byte-entropy floor is `5.5452` nats (`log(256)`). Any ablation pushing loss past `5.5452` indicates a broken decoder, not removed computation.

---

## Executive Summary

Dynamic chunking (H-Net) works on its own. Looped layers work on their own. For eleven versions (`v1`–`v11`), combining them failed because Stage 0's residual byte path or Stage 1's GDN stack absorbed the sequence computation, leaving the inner looped trunk bypassed or decorative. In `v12` ([versions/v12-1stage-loop/](../versions/v12-1stage-loop/README.md)), dropping Stage 1 (`--n-stages 1`) solved the load-bearingness problem on prose — clearing the T9 Item 3 gate by 2–5× at 21–22M params (`gate_zero = −1.158..−1.766`, `resample = −0.098..−0.265` nats). What remains unsolved is getting **multi-pass looping (`R > 1`)** to deliver substantial extra capacity over `R = 1` *behind* that dynamic codec on prose (`n6 − n1 = −0.00138 ± 0.00035` nats).

| component / combination | status | best measured evidence | source |
| --- | --- | --- | --- |
| **Dynamic chunking alone (H-Net)** | **Works** | 2-stage entity split `1.3%` (vs `21.4%` words), ~4× training throughput, `20/20` eq checks; 1-stage beats 50M `v10-a` at 21–22M (`1.638` vs `1.751` bpb) | [findings.md](findings.md) §5c, §5d, §18, §23 |
| **Looped layers alone (`flat-pointer`)** | **Works (5 seeds)** | `acc(k=1)`: `0.167–0.199` (`R=1`) → `0.993–1.000` (`R ≥ 2`) in all 5 seeds; `start_at_end`: `acc(4, R=4) = 0.99` (`n=4,000`) | [versions/flat-pointer/](../versions/flat-pointer/README.md) |
| **2-stage H-Net + loop (`v1`–`v9`)** | **Bypassed** | Deleting upper hierarchy costs `0.2%` accuracy (`v8`); `seed` R² on loop input = `0.025` linear / `0.001` MLP (vs `0.984` byte embed) | [findings.md](findings.md) §13, §19 |
| **2-stage H-Net + loop, demoted Stage 0 (`v10-a`, `v11`)** | **Stage 1 absorbs work** | Path becomes load-bearing (`abl = −0.20..−0.25` nats), but Stage 1 absorbs ~86–92%; `R=3` gates stall at `1.2%` and tie `R=1` within noise | [versions/archive/v10-bypass-removed/](../versions/archive/v10-bypass-removed/README.md), [v11](../versions/archive/v11-extra-passes/README.md) |
| **1-stage H-Net + loop (`v12`)** | **Inner path works; multi-pass prose gain small** | Clears T9.3 (`gate_zero −1.766`, `resample −0.098..−0.265` nats), **but** `R ∈ 1..6` hits a Pass-1 norm spike (`14.67` vs `1.26`), losing `0.067` bpb to `L=2, R=1` | [versions/v12-1stage-loop/](../versions/v12-1stage-loop/README.md) |

---

## 1. What Works Alone: Dynamic Chunking (H-Net)

Our dynamic chunking implementation ([experiments/train/hnet.py](../experiments/train/hnet.py), [experiments/train/hnet_v5.py](../experiments/train/hnet_v5.py)) reproduces equations (4)–(10) and Appendix C of arXiv:2507.07955 across **`20/20` checks** in [verify_paper_equations.py](../experiments/train/verify_paper_equations.py) (`max|ours-paper| ≤ 1.19e-7`).

### Where H-Net succeeds cleanly

1. **Invented proper nouns & entity handling at 2-stage resolution (`~37` B/chunk, [findings.md](findings.md) §5c):**
   - Rather than slowly consolidating names over mentions, the 2-stage H-Net keeps novel proper nouns in **one stage-1 chunk from first mention** (`1.3%` internal boundary split rate vs `21.4%` for ordinary capitalised words).
   - Loss on an unseen name (`Vaelthorn`) drops from **`2.76` nats** (first mention) to **`0.03` nats** (fifth mention), with `4/6` continuation re-emissions, vs nonsense control `Kvrnnthq` (`5.13 → 0.67` nats).
   - In `v1` (156.6M, [v1 README](../versions/archive/v1-two-stage-pass-through/README.md)), `1,000`-byte entity recall margin rose `0.004 → 0.372` (`500`-byte `0.03 → 0.906`) while FineWeb/Gutenberg bpb dropped `2.37 → 1.41`, with stable routers (`s1cos 0.62–0.81`, `p1 std 0.22–0.31`, `keep1 0.11–0.15`).
2. **Compute & throughput gain (`~4×`, [findings.md](findings.md) §5d):**
   - Running global attention on compressed chunks instead of raw bytes cuts attention sequence length drastically (~48 chunks vs 1,024 bytes). On GB10, a 75M 2-stage H-Net trains at **`~74–80 KB/s`** vs **`~17–20 KB/s`** for a 94M byte-level dense baseline.
3. **1-stage local byte codec (`--n-stages 1`, `v12`, [v12 README](../versions/v12-1stage-loop/README.md)):**
   - Using `v10-a`'s `2+2` `window=16` attention Stage 0 (`d_outer=160`) with an **untied** Eq. 4 router (`keep0 = 0.221–0.234`, near BPE-matched `1/4.57 = 0.219`), a 21–22M 1-stage model beats 50M 2-stage `v10-a` on 400 MB FineWeb (`1.6376` / `1.6384` vs `1.7509` bpb) while making the chunked inner path genuinely sequence-carrying (`resample = −0.2646` and `−0.2426` nats at `R=1`, `23–29%` gradient share).

### Non-obvious requirements & trade-off

- **Stage-0 router must stay untied (`router_tie_outer=False`):** A tied router (`cos(u_t, u_{t-1}) < 0`) is symmetric across adjacent positions and double-fires around single-byte delimiters (`|z|o|ra|>`, `s|aba|:t|ali|`), wasting chunk budget (`ent_split = 0.430` in `runs/step1b`).
- **Explicit chunk-rate anchor required:** Without `chunk_rate_weight` alongside Eq. 10, Stage 0 collapses toward `keep0 = 0` (`runs/v10-0` note).
- **Granularity trade-off in 1-stage vs 2-stage:** At Stage-0 resolution (~4.57 B/chunk), 9-byte words/names still get split into 1–2 subword chunks (`word_stage0 = 1.0`, `name_stage0 = 0.946–1.000` in `v12`); whole-name single-chunk compression (`1.3%` split) was a Stage-1 (~37 B/chunk) property.

---

## 2. What Works Alone: Looped Layers (`flat-pointer`)

When the residual escape hatches and chunkers are removed completely, looped depth works and tracks task depth cleanly ([versions/flat-pointer/](../versions/flat-pointer/README.md), [findings.md](findings.md) §20).

### Setup & 5-seed replication

- **Model:** `961,542` params (`0.96M`), `d=256`, 4 attention heads, 1 shared block applied `R ∈ 1..6` times per batch: `x = x + gate[r] * block(norm(x))` — no chunkers, no residual skip around the trunk.
- **Task:** `k`-hop pointer chasing (`k ∈ 1..4`) over a 16-node permutation table in the prompt, with `R` drawn per batch during training so the pass curve is measured in-distribution.

### Measured results (`n = 4,000` held-out documents)

1. **Five-seed `standard` layout sweep (200,000 steps, seeds 1337–1341, `runs/flat-pointer-ext/seed-*/`):**
   - Cleanest pass-count staircase (`k = 1`, fixed task depth, varying `R`): **`0.167–0.199` at `R=1` vs `0.993–1.000` at `R ≥ 2` across all 5 seeds**.
   - Matching pass budget (`R = k+1`): **`0.99 ± 0.01`** (`k=2`), **`0.98 ± 0.04`** (`k=3`), **`0.96 ± 0.07`** (`k=4`), vs one-pass-short (`R = k`): `0.34 ± 0.16`, `0.61 ± 0.05`, `0.73 ± 0.13`.
2. **One-byte operand offset (`start_at_end` layout, 40,000 steps, seed 1337, `runs/flat-pointer-ext/start-at-end-s1337/`):**
   - Moving the start letter directly before the prediction position (`... s=j k=2 j`) lifted `acc(4, R=4)` from `0.83 → 0.99`, achieving **`1.00 / 1.00 / 1.00 / 0.99`** at `R = k` (`k = 1..4`) while one-short (`R = k−1`) stayed `0.12 / 0.54 / 0.58` for `k = 2..4`. The earlier `0.83` ceiling was a 1-byte layout offset spent fetching the operand, not a loop capacity limit.

### Honest caveats

- This is a **`0.96M` synthetic task**, not prose.
- **Pass-count compilation (`acc(4, R=4) ≥ 0.85` on 3/5 seeds, spread `0.55–0.85`) is not established**, and learned gate magnitudes vary across seeds (`[0.03,0.08,0.17,0.35,0.69,0.35]` vs `[0.05,0.12,0.32,0.76,1.53,1.36]`) and predict accuracy.
- The `R=1` floor (`0.17–0.20`) is largely an echo of the neighbouring token rather than uniform random chance (`1/16 = 0.0625`).

---

## 3. Why Combining Them Failed (`v1`–`v12`): Six Failure Modes

Trying to put a looped inner core inside an H-Net exposed six distinct obstructions in sequence:

| failure mode | versions | key measured signature | resolved? |
| --- | --- | --- | --- |
| **1. Stage-0 bypass & operand starvation** | `v1`–`v9`, `v10-b` | Deleting upper hierarchy costs `0.2%` accuracy (`v8`); loop-input `seed` R² = `0.025` | **Yes** (`v10-a` / `v12`) |
| **2. Stage-1 GDN absorption** | `v10-a`, `v11` | `abl = −0.20..−0.25`, but `gate_zero = −0.037`, `resample = −0.021`; `R=3` ties `R=1` | **Yes** (`v12` `--n-stages 1`) |
| **3. Free-skip halting collapse** | `v5-act`, `v6-scalar-stop` | Halting head/counter collapses to `1.00` pass (`std = 0.00`) in ~200 steps | **Yes** (removed halting; draw `R` or fix `R`) |
| **4. Cold-start `residual_proj` saddle & tied router** | `v12 Step 1` | Tied router splits delimiters (`ent_split=0.430`); Stage 0 locks `ans_ce=0.437` (`resample=+0.0001`) | Untied router fixed; synthetic cold-start **open** |
| **5. `R ∈ 1..6` Pass-1 norm spike & non-depth-starved prose** | `v12 Step 2 (2B)` | Pass 1 spikes `|step|=14.67` vs `1.26`; `n6−n1 = −0.00138` nats; `L=2, R=1` = `L=12, R=1` | **Open** |
| **6. Post-update `RMSNorm` attractor** | `v12 Step 2 (2B-norm)` | `cos_prev = 0.99990` fixed point (`rel_move = 0.0139`); `resample = −0.0165`, passes hurt | **Avoided** (leave flag off) |

### Detailed breakdown

1. **Stage-0 byte-residual bypass & missing operands (`v1`–`v9`, [findings.md](findings.md) §13, §19):**
   - Stage 0's encoder + `residual_proj` + decoder sees raw bytes directly, so next-byte prediction routes through Stage 0 whenever local byte context suffices.
   - Zeroing the entire upper hierarchy above Stage 0 on the `v8` mastery ladder lost **0.0%** on chains (`399/400 → 399/400`) and **0.2%** on direct answers (`392/400 → 391/400`). Stage 1 produced 0% boundaries in the answer window (`probe_boundary_timing.py`, median `29` bytes stale).
   - A ridge probe (`probe_loop_reads.py`) recovered the prompt's `seed` at **`R² = 0.984`** from byte embeddings, vs **`R² = 0.025`** (linear) and **`0.001`** (MLP) from the loop's input chunk state.
   - All three auxiliary/lookback patches in a bypassed 2-stage H-Net failed: backward digit reconstruction (`v7-recon`: `seed R² = 0.000` with router anchored), byte lookback (`v7-lookback`: `seed R² = +0.014` at `n=2,000`), and forward next-8-byte aux head (`v10-b`: beats OOS marginal by `0.015–0.031` nats, `resample = −0.0005`). *(Note: `v1`'s early `−4.12` nat reading exceeded the `5.5452` uniform floor and was invalid; by step 5,000 its clean `gate_zero` was `−0.0005` with `0.1–0.2%` gradient share.)*

2. **Stage-1 absorption in 2-stage H-Net (`v10-a` & `v11`, [v10 README](../versions/archive/v10-bypass-removed/README.md), [v11 README](../versions/archive/v11-extra-passes/README.md)):**
   - Demoting Stage 0 to `2+2` `window=16` attention (`v10-a`, 50.00M) forced the upper path to carry real signal (`abl = −0.2023` nats at step 5k; `−0.2547` in `v11-r1` at step 8k).
   - **However**, Stage 1 still sat in front of the loop with **9 unbounded GDN layers** (`5 enc + 4 dec`), absorbing ~86–92% of the hierarchy's work: `v11-r1`'s loop gates contributed only **`gate_zero = −0.0368 ± 0.0038`** and **`resample = −0.0211 ± 0.0033`** (failing T9 Item 3's `≤ −0.05` bar on both).
   - Extending `v10-a` from `R=1` to `R=3` via exact zero-init gates (`v11-r3`, verified `|diff| = 0.000e+00`) opened `gate[1:]` to just **`1.2%`** of pass 1 and tied the controls within measured seed noise (`0.0024` mean / `0.0082` max bpb vs `0.0020` / `0.0046` between `v11-r1` and `v11-r1-s2`; 64 KB `n3 − n1 = −0.00000 ± 0.00004` nats).

3. **Adaptive-halting collapse (`v5-act`, `v6-scalar-stop`, [v5 README](../versions/archive/v5-act/README.md), [v6-scalar-stop README](../versions/archive/v6-scalar-stop/README.md)):**
   - Because random initial loop updates add noise, allowing early exit collapses the pass count to **`1.00` (`std = 0.00`)** within ~200 steps. Ponder cost sat on a knife edge (0.01 spent 11 passes, 0.20 spent 1), price conditioning was inert to 4 decimal places, and all 10 gating/counter schemes ended flat.

4. **Cold-start synthetic saddle & delimiter double-firing (`v12 Step 1`, `chunked_pointer.py`):**
   - With `n_stages=1` and a tied Stage-0 router (`runs/step1b`), delimiter symmetry caused double boundaries (`|z|o|ra|>`, `ent_split = 0.430`), keeping accuracy at `0.19` flat (`R=1..6`).
   - Even with **oracle delimiter boundaries** (`runs/step1c`, `runs/step1d`, `ent_split = 0.000`, `colon_hit = 1.000`), Stage 0's `residual_proj` (`s0_res = 1.874`) rapidly drove loss down to the 12-entity uniform guess floor (`ans_ce = 0.437`, `acc = 0.13` flat `R=1..4`) before the looped inner trunk learned to retrieve over chunks (`gate_zero = +0.0000`, `resample = +0.0001`).

5. **`v12 Step 2` (`2B` vs `2A`/`2C`): T9 Item 3 passes, yet `R ∈ 1..6` hurts prose vs `R=1` ([v12 README](../versions/v12-1stage-loop/README.md)):**
   - Dropping Stage 1 (`--n-stages 1`) decisively solved load-bearingness across all 3 baseline 21–22M arms on 400 MB FineWeb:
     - `2A` (`L=2, R=1`): `1.6376` trainer bpb (`1.6885` 64 KB), `gate_zero = −1.7312 ± 0.0143`, `resample = −0.2646 ± 0.0152`, `gshare = 28.97%`
     - `2B` (`L=2, R∈1..6`): `1.7045` trainer bpb (`1.7482` 64 KB), `gate_zero = −1.7661 ± 0.0106`, `resample = −0.0976 ± 0.0072`, `gshare = 18.79%`
     - `2C` (`L=12, R=1`): `1.6384` trainer bpb (`1.6818` 64 KB), `gate_zero = −1.1583 ± 0.0119`, `resample = −0.2426 ± 0.0116`, `gshare = 22.97%`
   - Yet `2B` lost `0.067` bpb to `2A` and only gained `n6 − n1 = −0.00138 ± 0.00035` nats (`3.9σ`, monotonic through `n5` at `−0.00140`) for two concrete reasons:
     1. **Not depth-starved:** `L=2, R=1` (`2A`, `1.6376`) and `L=12, R=1` (`2C`, `1.6384`) virtually tied at 21–22M / 5k steps, meaning 400 MB FineWeb at 5k steps did not demand more than 2 global layers above a `2+2` local codec.
     2. **Pass-1 norm spike under `random_passes=1,6`:** Pass 1 exploded (`init_rms = 0.400 → |step| = 14.67`, `|m| = 14.68`) because 1/6 of batches terminated at `R=1`, while Passes 2..6 emitted tiny parallel corrections (`|step| = 1.05..1.26`, `cos_prev = 0.9966..0.9981`), all penalised by `1/sqrt(32)` depth init scaling (`vs 1/sqrt(12)` in `2A`).

6. **Post-update `RMSNorm` attractor (`v12 Step 2B-norm`):**
   - Adding `--inner-proj --inner-state-norm` to balance pass norms forced `RMSNorm` after every residual add, creating a fixed-point attractor: Pass 1 emitted `|step| = 14.79` into unit `RMSNorm`, and Passes 2..6 emitted `|step| ≈ 14.0` aligned parallel to the state (`cos_prev = 0.99990`, `rel_move = 0.0139`). FineWeb bpb worsened to `1.7511`, `resample` collapsed to `−0.0165`, and extra passes hurt (`n6 − n1 = +0.00096 ± 0.00028` nats).

---

## 4. Core Tensions & Next Moves

Two structural lessons tie all twelve versions together:

1. **Compression vs. symbolic fidelity:** Dynamic chunking abstracts away surface bytes (great for entities like `Vaelthorn` and throughput, bad for cold-start multi-hop token lookups where Stage 0 can shortcut via `residual_proj`).
2. **Load-bearing path vs. depth demand:** `v1`–`v11` could not test looping at all because Stage 0 or Stage 1 did the work first. `v12` solved that (`--n-stages 1` puts the inner core directly behind a `window=16` local codec), exposing the cleaner remaining problem: **training `R > 1` on prose without `R=1` Pass-1 dominance, in a regime where deeper inner trunks (`L=12` or longer training) actually outperform `L=2`**.

Open follow-ups are tracked in [docs/todo/README.md](todo/README.md):
- Fixed `R > 1` (e.g. `R=4` or `R=6` without `R=1` in training) or `L=1` on prose at longer steps.
- Testing un-compounded per-stage LR (`2.0, 1.5, 1.0`) and a longer/larger prose regime where `L=12` actually separates from `L=2`.
- Fine-tuning a **prose-pretrained** `n_stages=1` checkpoint on `chunked_pointer.py` to bypass the cold-start `residual_proj` saddle.
