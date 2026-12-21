# What Works, and Why Combining Them Has Been Hard

**Date:** 2026-12-21  
**Scope:** Versions `v1`–`v17` and `flat-pointer` ([docs/findings.md](findings.md), [versions/README.md](../versions/README.md), [benchmarks/README.md](../benchmarks/README.md))  
**Sign convention:** For all loss-ablation deltas (`abl`, `gate_zero`, `compute`, `resample`, `n_R − n_1`), **negative means the path/extra pass helps** (ablation raises loss over baseline); the uniform byte-entropy floor is `5.5452` nats (`log(256)`). Any ablation pushing loss past `5.5452` indicates a broken decoder, not removed computation.

---

## Executive Summary

Dynamic chunking (H-Net) works on its own. Looped layers work on their own. For eleven versions (`v1`–`v11`), combining them failed because Stage 0's residual byte path or Stage 1's GDN stack absorbed the sequence computation, leaving the inner looped trunk bypassed or decorative. In `v12` ([versions/v12-1stage-loop/](../versions/v12-1stage-loop/README.md)), dropping Stage 1 (`--n-stages 1`) solved load-bearingness on prose (`gate_zero = −1.158..−1.766`, `resample = −0.098..−0.265` nats).

Between `v13` and `v16`, **we solved multi-pass prose looping behind that 1-stage dynamic codec and scaled it to `66.11M` params (`49.33M` active + `16.78M` Stage-0 `ByteEngram`)**:

- **`v13` (`2.93M`, `L=1, R=6, --inner-write-norm`):** Delivered the first confound-free prose looping win (`1.5451` vs `1.5873` `A-wn` and `1.5153` `11.05M` `L=6`, closing `58.6%` of the depth gap with `3.77×` fewer params; `resample = −0.3476`, `gshare = 39.72%`, bounded `step_rms = 1.04..1.30`).
- **`v14` (`2.93M–6.18M`, inner topology & SFT replay):** Adopted `R=4`, `--loop-kv-sharing --loop-local-window 8` (`~1.1×` decode KV cache), uniform whole-stack looping (`pre=0, post=0`, beating Prelude–Core–Coda by `−0.0461` bpb), and `--replay-frac 0.15` (cutting post-SFT FineWeb forgetting by `92%`, `3.0443 → 1.7154` bpb).
- **`v15a` / `v15a-cm` (`48.66M`, `256/896, L=5, R=4`, `60k–72k` steps):** Zero-graph-break `FlexKV` compilation (`124.3 KB/s` roofline); 4-pass loop strengthened monotonically (`n4 − n1 = −0.881` FW / `−1.019` EPUB in `v15a-60k`; `−1.033` FW / `−1.243` EPUB in `v15a-cm-72k`); `code+math` mid-training cut Code (`1.6489 → 0.7802`) and Math (`1.6563 → 1.1229`) while improving FineWeb (`1.2083 → 1.1990`).
- **`v16` (`66.11M` = `49.33M` active + `16.78M` Stage-0 `ByteEngram`, `72k` steps / `9.44 GB`):** Hybrid Stage-0 `GatedDeltaNet + Attn(w=16)` (`GA`) + `E1-Stage0` causal suffix Byte Engram + `hc_count=1` beat `v15a-cm-72k` on all 4 domains (`FineWeb 1.1416`, `LN-EPUB 1.1211`, `Code 0.7020`, `Math 1.0189`), cut Stage-0 entity splitting nearly in half (`1.000 → 0.418–0.439`), surged `recall @ 500 B` (`+2.825` FW / `+2.580` EPUB), and more than doubled invented-entity re-emission (`15/18` FW, `14/18` EPUB) while keeping the 4-pass loop load-bearing (`gshare = 46.84%`, `resample = −0.90..−1.67` nats, `R=4 z = −21.4 / −42.2`).
- **`v17` M4-Yoink Full Pipeline (`229.42M` = `51.34M` active + `33.57M` `1M`-vocab `ByteEngram` + `165.15M` routed MoE, [`benchmarks/v17/`](../benchmarks/v17/README.md), [`v17-mopd`](../benchmarks/v17-mopd/README.md), [`v17-mopd-20k`](../benchmarks/v17-mopd-20k/README.md)):** After diagnosing and damping a step-10k `--moe-bias-lr 5e-3` limit cycle (`→ 1e-3`, `0/20` dead slots by `20k`, `0.0472..0.0901` aggregated load at `72k`), **`v17-cool` (`72k`) beat `v16-72k` across every domain on `64 KB` `probe_abl`** (**FineWeb `1.1127`** vs `1.1416`, **LN-EPUB `1.0867`** vs `1.1211`, **Code `0.6387`** vs `0.7020`, **Math `0.9645`** vs `1.0189`, plus **Gutenberg `1.1539`**) with strong 4-pass loop utility (`gshare=44.39%`, `resample=−0.987..−2.027`, `n4−n1 z=−21.9..−76.5`). Progressive `2K → 8K` extension (`v17-8k`, `94.9 min`) preserved `0..2K` (`1.0423` vs `1.0377`), dropped monotonically to `1.0317` over `4K..8K`, and reached `+2.355` (`73.6%`) / `+1.307` (`44.2%`) entity recall at `2000` / `4000 B`. Extending `StaticV16Decoder` to MoE (`compile_inner_cudagraph` **`405–480 B/s`**, `64/64` exact parity), Stage-2 `v17` post-training delivered `90.56% / 90.74%` RPG SFT strict, `+0.4091` blind `qwen4-max` Ambient DPO (`23W/12T/9L`), and `2,400`-step 3-teacher Mini-MOPD hitting **`87.96%` RPG strict**, **`66.86%` Ambient eval sampled**, and **`1.1306` FW / `1.1056` EPUB / `1.2021` Gutenberg**. Re-running post-training with a 7-teacher `19.8k`-scene (`51,649`-row) SFT corpus and `364`-pair DPO (`v17-mopd-20k`) cut `eval_gold` SFT NLL by **`−0.0972` bpb (`1.2863 → 1.1891`)**, lifted blind judge coherence to **`1.8864`** (`30W/3T/11L`), and raised unified RPG strict to **`89.63% / 89.44%`** while eliminating memorized `"Twenty-one"` price priors (`findings.md` §45).

| component / combination | status | best measured evidence | source |
| --- | --- | --- | --- |
| **Dynamic chunking alone (H-Net)** | **Works** | 2-stage entity split `1.3%` (vs `21.4%` words), ~4× training throughput, `20/20` eq checks; 1-stage beats 50M `v10-a` at 21–22M (`1.638` vs `1.751` bpb) | [findings.md](findings.md) §5c, §5d, §18, §23 |
| **Looped layers alone (`flat-pointer`)** | **Works (5 seeds)** | `acc(k=1)`: `0.167–0.199` (`R=1`) → `0.993–1.000` (`R ≥ 2`) in all 5 seeds; `start_at_end`: `acc(4, R=4) = 0.99` (`n=4,000`) | [versions/flat-pointer/](../versions/flat-pointer/README.md) |
| **2-stage H-Net + loop (`v1`–`v9`)** | **Bypassed** | Deleting upper hierarchy costs `0.2%` accuracy (`v8`); `seed` R² on loop input = `0.025` linear / `0.001` MLP (vs `0.984` byte embed) | [findings.md](findings.md) §13, §19 |
| **2-stage H-Net + loop, demoted Stage 0 (`v10-a`, `v11`)** | **Stage 1 absorbs work** | Path becomes load-bearing (`abl = −0.20..−0.25` nats), but Stage 1 absorbs ~86–92%; `R=3` gates stall at `1.2%` and tie `R=1` within noise | [versions/archive/v10-bypass-removed/](../versions/archive/v10-bypass-removed/README.md), [v11](../versions/archive/v11-extra-passes/README.md) |
| **1-stage H-Net + loop (`v12`)** | **Superseded by `v13`–`v16`** | Clears T9.3 (`gate_zero −1.766`, `resample −0.098..−0.265` nats), **but** `R ∈ 1..6` hits a Pass-1 norm spike (`14.67` vs `1.26`), losing `0.067` bpb to `L=2, R=1` | [versions/v12-1stage-loop/](../versions/v12-1stage-loop/README.md) |
| **1-stage H-Net + fixed-`R` + `--inner-write-norm` (`v13`–`v15a-cm`)** | **Works** | `v13` `2.93M` `L=1,R=6`: `−0.0422` trainer / `−0.0381` 64 KB bpb vs `R=1`; `v15a-cm` `48.66M`: `n4−n1 = −1.033` FW / `−1.243` EPUB, `1.1990 / 1.1748 / 0.7802 / 1.1229` bpb | [v13](../versions/v13-write-norm-loop/README.md), [v14](../versions/v14-inner-topology/README.md), [v15a-cm](../benchmarks/v15a-cm/README.md) |
| **`v16` (`S0-GDN-Hyb + E1-Stage0`, `66.11M` total)** | **Superseded by `v17`** | `72k` WSD: `1.1416 / 1.1211 / 0.7020 / 1.0189` bpb, `gshare=46.84%`, `resample=−0.90..−1.67` nats, invented `re_emission` `15/18` FW / `14/18` EPUB; `561–1,153 B/s` CUDA-graph decode | [benchmarks/v16/](../benchmarks/v16/README.md), [findings.md](findings.md) §29–§35 |
| **`v17` (`ZeroNorm + per_pass MoE + 1M E1`, `229.42M` / `51.34M` active)** | **Best overall (`72k + 8K + MOPD`)** | Pretrain `1.1127` FW / `1.0867` EPUB / `1.1539` GB / `0.6387` Code / `0.9645` Math (`0/20` dead slots); `8K` `4K..8K=1.0317`, recall `@4k=+1.307`; `405–480 B/s` decode; `v17-mopd` `87.96%` RPG / `66.86%` Amb / `1.1306` FW; **`v17-mopd-20k` `89.63%` RPG / `1.8864` DPO judge / `1.1325` FW** | [benchmarks/v17/](../benchmarks/v17/README.md), [v17-mopd](../benchmarks/v17-mopd/README.md), [v17-mopd-20k](../benchmarks/v17-mopd-20k/README.md), [findings.md](findings.md) §37–§46 |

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
| **4. Cold-start `residual_proj` saddle & tied router** | `v12 Step 1`, `v13 Step 3` | Tied router splits delimiters (`ent_split=0.430`); Stage 0 locks `ans_ce=0.437` (`resample=+0.0001`; `v13` warm-start `chunked_pointer` also stalled at `0.430` / acc `~0.19`) | Untied router fixed; synthetic lookup **open** (prose entity recall solved in `v15a`/`v16`) |
| **5. `R ∈ 1..6` Pass-1 norm spike & non-depth-starved prose** | `v12 Step 2 (2B)` | Pass 1 spikes `|step|=14.67` vs `1.26`; `n6−n1 = −0.00138` nats; `L=2, R=1` = `L=12, R=1` | **Yes** (`v13` fixed-`R` + `--inner-write-norm`) |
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

## 4. What Made the Combination Work (`v13`–`v17`)

Separating the failure modes in §3 left a clear experimental path: drop `R=1` randomness, normalize only the loop update (`rms_norm(delta)`), pair Stage 0's local byte codec with a recurrent/attention hybrid plus static lexical Engram memory, add `ZeroCenteredRMSNorm` + `per_pass` fine-grained MoE capacity, and scale up on multi-domain WSD data. Every architectural change was gated on controlled single-variable ablations ([findings.md](findings.md) §24–§41).

### Progression (`v12` → `v17-cal`)

*(Evaluated on 64 KB held-out slices via `probe_abl.py` / `probe_v13_diag.py`; negative `resample` and `n_R − n_1` mean the inner loop / extra passes help; `recall500` in nats/B and invented `re_emission` out of `18` prompts on `fineweb_11500mb.eval.npy`.)*

| Milestone | Params (`active + Engram`) | FineWeb bpb | LN-EPUB bpb | Code bpb | Math bpb | `resample` FW (nats) | `n_R − n_1` FW (nats) | `gshare` | Invented `re_emit` / `recall500` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v12` `2A` (`L=2, R=1`, `5k`)** | `21.0M` | `1.6885` | — | — | — | `−0.2646` | — | `28.97%` | — |
| **`v13` Arm D (`L=1, R=6, wnorm`, `15k`)** | `2.93M` | `1.5988` | — | — | — | `−0.3476` | `−0.5859` | `39.72%` | `0/18` / `+0.0058` |
| **`v14-iso` (`L=3, R=2, wnorm, kv8`, `15k`)** | `6.18M` | `1.5342` | — | — | — | `−0.6427` | — | — | — |
| **`v15a-60k` (`L=5, R=4`, prose WSD)** | `48.66M` | `1.2083` | `1.1524` | `1.6489` | `1.6563` | `−1.0182` | `−0.8806` | — | `8/18` / `+2.562` |
| **`v15a-cm-72k` (`L=5, R=4`, `code+math` WSD)** | `48.66M` | `1.1990` | `1.1748` | `0.7802` | `1.1229` | — | `−1.0334` | `46.82%` | `7/18` / `+2.192` |
| **`v16-72k` (`S0-GDN-Hyb + E1`, `code+math` WSD)** | `49.33M + 16.78M` | `1.1416` | `1.1211` | `0.7020` | `1.0189` | `−0.9023` | `−0.6925` (`−0.818` EPUB) | **`46.84%`** | **`15/18` / `+2.825`** |
| **`v17-cool-72k` (`ZeroNorm + MoE + 1M E1`, 5-mix WSD)** | `51.34M + 33.57M` (`229.42M`) | **`1.1127`** | **`1.0867`** | **`0.6387`** | **`0.9645`** | **`−0.9866`** | `−0.2910` (`z=−46.4`) | `44.39%` | `Gutenberg 1.1539`; `recall500 +3.192` |
| **`v17-8k` (`+2k` Dense `8K`, `ckpt_0002000.pt`)** | `51.34M + 33.57M` (`229.42M`) | `1.1143` (`8K: 1.0349`) | **`1.0859`** | `0.6279` *(eval)* | `0.9745` *(eval)* | `−0.9845` | `−0.2942` (`z=−49.5`) | `44.46%` | `recall 500/2k/4k = +3.215/+2.355/+1.307` |

### Locked recipe — what passed gates

1. **1-stage local codec + Stage-0 hybrid `GatedDeltaNet + Attn(w=16)` (`GA`, [findings.md](findings.md) §23, §29):**
   - Keeping `--n-stages 1` with an untied Stage-0 router prevents Stage-1 GDN absorption, while interleaving `1× GatedDeltaNet + 1× Attn(w=16)` per encoder/decoder (`S0-GDN-Hyb`) cut 64 KB FineWeb bpb by **`−0.1414` bpb** at `5.51M` (`1.3970` vs `1.5384`) and lifted `resample` (`−0.2708`), `n6 − n1` (`−0.7194`), `gshare` (`36.39%`), and invented entity recall (`+1.473` at `500 B`, `15/18` re-emission).
2. **Causal suffix `ByteEngram` at Stage-0 exit (`E1-Stage0`, [findings.md](findings.md) §30):**
   - Hashing causal byte n-grams `(2,3,4,6)` (`2` heads each, `d_head=32`, `_no_weight_decay=True`, zero-init `conv1d(k=4)` after `stage0.enc[0]`) cut another **`−0.0321` bpb** at `14.0M` total (`1.3649` vs `1.3970`) at only `9.0%` throughput cost (`190.4 KB/s`), pushed `recall @ 500 B` to `+1.723`, dropped invented-name splitting (`0.967 → 0.758`), and hit `16/18` (`88.9%`) invented / `14/18` (`77.8%`) nonsense re-emission.
3. **Fixed-`R` looped inner trunk with `--inner-write-norm` ([findings.md](findings.md) §24–§25):**
   - Normalizing each loop write increment (`rms_norm(delta)`) keeps per-pass updates bounded (`step_rms = 1.04..1.30` in `v13`, `0.416..1.775` in `v16-72k`) without `v12 2B-norm`'s `cos_prev = 0.9999` fixed-point collapse.
   - `v14` locked **`R=4`** (`−0.0169..−0.0216` bpb vs `R=6`), **`--loop-kv-sharing --loop-local-window 8`** (`~1.1×` decode KV cache vs `R×`), and **uniform whole-stack looping (`pre=0, post=0`)** (`v14-iso` beat iso-param `v14-pcc` by `−0.0461` bpb).
4. **WSD `code+math` mid-training + linear cooldown, and SFT pretraining replay ([findings.md](findings.md) §25, §27–§28, §33):**
   - `45/20/20/15` FineWeb/LN-EPUB/Code/Math pretraining/mid-training followed by `45/35/10/10` linear cooldown improves all four domains without FineWeb regression and keeps the 4-pass loop strengthening through step `72k`.
   - Mixing `15%` raw FineWeb sequences into RPG SFT (`--replay-frac 0.15`) cut post-SFT FineWeb 64 KB forgetting by **`92%`** (`3.0443 → 1.7154` bpb) while improving `bark_bpb` (`1.1151 → 1.0361`) and preserving strict grounding (`44.8%`).
5. **GB10 compiler & memory stability stack ([findings.md](findings.md) §26, §32–§33, §37–§41):**
   - `smooth_triton` `torch.library.triton_op` + trash-slot `chunk_fast` (`0` graph breaks under `fullgraph=True`), `--no-residual-fp32`, `--flex-kv-sharing --chunk-bucket 128`, `--compile-scope inner` with `prebuild_flex_masks` and `torch._dynamo.config.cache_size_limit = 64` (`0` `recompile_limit` warnings), and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
6. **MiniMax M4 → `v17` upgrades & post-training (`per_pass` MoE + `ZeroCenteredRMSNorm` + `2K→8K` Dense + DPO/MOPD, [findings.md](findings.md) §37–§46):**
   - `--zero-centered-norm --qk-norm --qk-norm-wd` stabilizes activations/logits cleanly; `per_pass` routers eliminate cross-pass `expert_bias` collapse in looped MoE (`−0.0276` bpb, `min_load = 0.018..0.037` at `15k`), and casting `torch._grouped_mm` output back to `bfloat16` avoids multi-layer `float32` autocast fallback (`35.7 GB` vs `252 GiB` OOM) while `--moe-bias-lr 5e-3` unlocks faster early routing (`1.8945 / 1.8955 / 1.9401 / 2.4056` at step `500`, beating `v16-cal`).
   - Progressive `2K → 8K` extension with Dense MHA runs `3×` faster than unfused gathered `sparse_msa2` through `M = 16,384` chunks (`18.64 ms / 321 MB` vs `894 ms / 15.1 GB`).
   - Post-training (`v16` & `v17`): conservative on-policy DPO (`60` steps, `lr=4e-6, beta=0.5, replay=0.25`) boosted blind `qwen4-max` Ambient coherence by **`+0.500`** (`v16`) and **`+0.4091`** (`v17`, `23W/12T/9L`, `eval_gen_sampled 57.27% → 66.86%`), and `2,400`-step 3-teacher Mini-MOPD on `v17` consolidated **`87.96%` RPG strict**, **`66.86%` Ambient eval sampled**, and base prose retention (`1.1306` FW / `1.1056` EPUB / `1.2021` Gutenberg) into one checkpoint ([`v17-mopd`](../benchmarks/v17-mopd/README.md)). Scaling Ambient SFT to a 7-teacher `19.8k`-scene (`51,649`-row) 1-epoch corpus + `364`-pair DPO (`v17-mopd-20k`, [benchmarks/v17-mopd-20k/](../benchmarks/v17-mopd-20k/README.md)) prevented 6-epoch template overfitting, cut `eval_gold` SFT NLL by **`−0.0972` bpb**, lifted blind `qwen4-max` coherence to **`1.8864` (`30W/3T/11L`)**, lifted unified RPG strict to **`89.63% / 89.44%`**, and eliminated `"Twenty-one"` price priors — though `120` steps of length-normalized DPO compressed `ambient_scene` outputs toward `3` lines (`4.29 → 3.00`) and Mini-MOPD diluted `eval_gold` NLL (`1.2516 → 1.3429`).

### Controlled rejects — do not re-propose

| rejected idea | version | measured failure | source |
| --- | --- | --- | --- |
| **Unnormalized fixed-`R` (`C`) & `--inner-input-mix` (`E`)** | `v13` | Pass 5–6 update explosion (`step_rms = 4.98 / 5.33`, negative late gates `−0.53..−0.73`), closing only `20.6%` / `7.3%` of depth gap | [findings.md](findings.md) §24 |
| **`--inner-proj` (`v14-proj`)** | `v14` | Missed `0.005` FineWeb gate (`−0.0047` bpb) and dropped RPG strict grounding (`−2.8 pp` sampled) | [findings.md](findings.md) §25 |
| **Prelude–Core–Coda (`v14-pcc`)** | `v14` | Lost across every metric to iso-parameter `v14-iso` (`+0.0461` FineWeb bpb, `38.9%` vs `62.8%` accent, `−2.6 pp` strict) | [findings.md](findings.md) §25 |
| **`v15a-wide` (`256/1024, L=4`), `torchao` FP8, MXFP8** | `v15` | `v15a-wide` ran `−11.9%` slower at `bs=64` and trailed `v15a` on 64 KB bpb/loop; Float8 ran `−20.3%` slower; MXFP8 unsupported on `sm_121a` | [findings.md](findings.md) §26 |
| **Pure recurrent Stage 0 (`S0-GDN`, `S0-M2`) & `S0-M2-Hyb`** | `v16` Stage 2 | Pure recurrent Stage 0 weakened `resample` below gate (`−0.107 / −0.154` nats); `S0-M2-Hyb` gained `−0.0115` bpb and lost recall (`0/18`) | [findings.md](findings.md) §29 |
| **Chunk-boundary Engram (`E2-Inner`)** | `v16` Stage 3a | Only `−0.0050` bpb (`1.3921`) and regressed recall (`+0.808` vs `+1.723`, `9/18` vs `16/18`) because intra-chunk byte context was missing | [findings.md](findings.md) §30 |
| **4-branch mHC Hyper-Connections (`HC4-mHC`)** | `v16` Stage 3b | Regressed FineWeb by **`+0.0254` bpb** (`1.3903` vs `1.3649`), halved `n6−n1` (`−0.243` vs `−0.506`), cut `recall500` (`+0.614` vs `+1.723`) | [findings.md](findings.md) §31 |
| **`SharedKVMQAAttention` (`kv_heads=1`) in dense Stage 1** | `v17` Stage 1 | Cut KV cache `6×` (`1.3665` bpb), **but** squeezed recall (`recall500` `+1.759 → +0.702`) and narrowed `n6 − n1` (`−0.225` vs `−0.45` gate); asymmetric `d_qk != d_v` also bypassed fast Flash SDPA (`77.1` vs `18.6 ms` @ `16k`) | [findings.md](findings.md) §37, §39 |
| **Shared router on looped MoE (`2A-moe-shared`)** | `v17` Stage 2 | Single `expert_bias` across `R=6` residual scales collapsed Pass 0 (`min_load=0.0`, `load_cv=1.68` Pass 5), halved `resample` (`−0.124`), zero bpb gain (`1.3644`) | [findings.md](findings.md) §38 |
| **Unfused gathered `MSA2` sparse below `100 KB` (`3B`)** | `v17` Stage 3 | Quality matched `8K` Dense (`+0.00145` bpb), **but** PyTorch tensor gather ran `3×` slower end-to-end (`52.3` vs `157.7 KB/s`) until paired with a fused Triton block-sparse kernel | [findings.md](findings.md) §39 |
| **Aggressive multi-epoch DPO (`400`st, `lr=2e-5, beta=2.0`)** | `v16` Stage 4 | Memorized `117` pairs within `100` steps (`eval_gen 1.07 → 2.73`, `ambient_scene 0%`, `−0.273` `qwen4-max` coherence, `55` non-ASCII leaks) | [findings.md](findings.md) §40 |

---

## 5. Core Tensions & Current Open Problems

1. **Semantic & world-logic coherence at `49M–51M` active capacity:** Moving from `v16` (`49.33M` dense) to `v17` (`229.42M` MoE / `51.34M` active + `33.57M` `ByteEngram`) and scaling to a 7-teacher `19.8k`-scene ambient SFT + `364`-pair DPO (`v17-mopd-20k`, [findings.md](findings.md) §45) cut Ambient gold SFT NLL by **`−0.0972` bpb (`1.2863 → 1.1891`)**, lifted blind `qwen4-max` DPO coherence to **`1.8864` (`30W/3T/11L`)**, lifted unified RPG strict to **`89.63%` greedy / `89.44%` sampled** (`multifact_rumor = 86.72%`), and eliminated memorized `"Twenty-one"` price-anchor priors while preserving full titled speaker prefixes (`Sexton Oswin:`) and base prose (`1.1325` FW / `1.1077` EPUB / `1.2069` Gutenberg). Remaining multi-turn lexical/physical slips in [`v17-mopd-20k` samples](../benchmarks/samples/v17-mopd-20k/custom_npc_archaic_haggling.md) confirm that further semantic gains require scaling active capacity (`80–150M+` active FLOPs/byte) and/or donor distillation rather than more SFT data volume.
2. **Fast batch-1 streaming decode for MoE + DRY control:** Extending [`StaticV16Decoder`](../experiments/train/incremental_graph.py) to support `ZeroCenteredRMSNorm`, `QK-Norm`, and `per_pass` 16-expert `FineGrainedMoEFFN` hits **`405.41 B/s` (`90.09 tok/s`, `17.88×` over uncached `22.68 B/s`)** at `P=256` and **`480.29 B/s` (`106.73 tok/s`, `21.18×`)** at `P=1024` in `compile_inner_cudagraph` (`64/64` exact FP32 parity, [findings.md](findings.md) §44). Tight DRY (`dry_min_len=10, temp=0.72, min_p=0.06, dry_mult=0.8`) keeps `v17-mopd` Ambient `rep-3` at `0.0378–0.0403`.
3. **Longer-range (`1000 B+`) recall & `8K` context:** `v17-8k` (`+2k` progressive Dense `2K → 8K`, [findings.md](findings.md) §43) held `0..2048 B` (`1.0423`), improved monotonically through `4K..8K` (`1.0317` bpb), and pushed held-out entity recall to **`+3.215 / +2.751 / +2.355 / +1.307`** at `500 / 1000 / 2000 / 4000 B` (`92.1% / 82.1% / 73.6% / 44.2%`). Meanwhile `MSA2` block-sparse ([`sparse_msa2.py`](../experiments/train/sparse_msa2.py)) awaits a fused Triton block-sparse kernel before `> 100 KB` contexts ([findings.md](findings.md) §39).
4. **MoE bias-LR limit cycle vs. early routing collapse:** In `v17` Phase 1, `--moe-bias-lr 5e-3` accelerated step-`500` routing (`1.8945` vs `v16-cal`) but entered a step-`10k` bang-bang limit cycle (`5/20` single-pass slots at `0.0`) once softmax logits sharpened; damping to **`1e-3`** at step `10,119` cleared all dead slots by step `20k` (`0/20`, `0.0472..0.0901` aggregated load at `72k`, [findings.md](findings.md) §43; cold-start synthetic `chunked_pointer.py` remains deferred in [`todo/README.md`](todo/README.md)).
