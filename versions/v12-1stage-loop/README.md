# v12 — 1-Stage Local Byte Codec + Shallow Looped Inner Core

Added 2026-12-02. Findings: `docs/findings.md` §23; goal tracker: [`docs/archive/goals/v12-joint-goal.md`](../../docs/archive/goals/v12-joint-goal.md).

## Hypothesis

In `v10-a` / `v11`, demoting stage 0 to a 2+2 `window=16` attention codec kept the chunked path load-bearing (`abl = −0.20` to `−0.25` nats), **but stage 1's 9 unbounded GDN layers (`5 enc + 4 dec`) and 12-layer inner block absorbed ~86–92% of the hierarchy's work** (`gate_zero = −0.037`, `resample = −0.021`), leaving extra loop passes with nothing to compute (`n3 − n1 = −0.00000 ± 0.00004` nats).

v12 removes stage 1 entirely (`--n-stages 1`) so the inner net sits directly behind stage 0's local byte codec and dynamic router, with a shallow shared core (`L = 1` or `2` global-attention layers, `pre = 0`, `post = 0`, `gate_init = 1.0`, no `write_norm`, no `orthogonal_write`, `R` sampled per batch from step 0).

---

## Step 1 — Synthetic Joint Proof (`experiments/train/chunked_pointer.py`)

Four diagnostic runs (`~31` min total) tested cold-start chunked pointer chasing on `HNetV5ByteLM(n_stages=1)`:

| run | change | params | `acc(R=1..max)` | `keep0` | `ent_split` | `gate_zero` / `resample` CE delta | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `runs/step1-chunked-pointer` | 2,000 disjoint CVCV entities (1,600/400), tied router, `prompt_w=0.1` | 1.27M | `0.002` flat (`R=1..6`) | 0.185 train / 0.308 eval | 0.604 | `+0.767` / `+0.005` nats | pad-diluted router anchor + train-pool memorisation |
| `runs/step1b-chunked-pointer-12ent` | 12 shared-prefix entities, unpadded `doc_mask` router loss, tied router, `prompt_w=1.0` | 1.27M | `0.190..0.193` flat (`R=1..6`, `ans_ce=0.430`) | 0.179 train / 0.172 eval | 0.430 | `+0.431` / `+0.549` nats | inner load-bearing, but tied router double-fires around delimiters |
| `runs/step1c-oracle-delims` | oracle delimiter boundaries (`' '`, `'>'`, `':'`, `'\n'`), `prompt_w=0.1` | 1.28M | `0.19` flat (`R=1..6`, `ans_ce=0.430`) | 0.188 | 0.000 | `+0.017` / `+0.001` nats | inner output ignored (`s0_res=2.25` vs `inner_out=1.03`) |
| `runs/step1d-oracle-k2` | oracle delims, `d_outer=d_inner=256`, `max_k=2, R=1..4`, `prompt_w=0.0`, `lr_mults=1.0,1.0,1.0` | 3.36M | `0.13` flat (`R=1..4`, `ans_ce=0.437`) | 0.188 | 0.000 | `+0.000` / `+0.0001` nats | Stage-0 `residual_proj` (`s0_res=1.874`) settles on 12-entity floor |

**Three structural findings from Step 1:**
1. **Unpadded router loss (`doc_mask`):** Computing ratio/rate loss over trailing `\n` pad bytes diluted train `keep0 = 0.185` into eval `keep0 = 0.308`. Masking to real document bytes aligned train (`0.179`) and eval (`0.172`).
2. **Untied Stage-0 router (`router_tie_outer=False`):** A tied router (`cos(u_t, u_{t-1}) < 0`) is symmetric and cannot fire on a single-byte delimiter without firing on the adjacent byte (`|z|o|ra|>`, `s|aba|:t|ali|`), burning chunk budget and leaving 24-byte spans unchunked. Stage 0 stays untied in Step 2.
3. **Cold-start synthetic saddle point:** Stage 0 drives `ans_ce` from `5.54` to the 12-entity guess floor (`0.437`) via `residual_proj` (`s0_res = 1.874`) before the looped core receives clean operands.

---

## Step 2 — FineWeb Prose Proof (`train_v5.py --n-stages 1`, 400 MB FineWeb, 5,000 steps)

Common config: `--n-stages 1 --d-outer 160 --stage0-pattern A --stage0-window 16 --stage0-encoder-layers 2 --stage0-decoder-layers 2 --chunk-rate-weight 0.5 --chunk-rate-stages 0 --stage0-downsample 4.57 --inner-pattern A --inner-gate-init 1.0 --inner-pre-blocks 0 --inner-post-blocks 0 --fineweb-bytes 400000000 --gutenberg-bytes 0 --steps 5000 --batch-size 4 --block-size 2048 --grad-accum 4 --lr 3e-4 --warmup-frac 0.05 --lr-mults 3.0,1.7,0.9 --abl-bytes 65536 --seed 1337`.

### Arms

| arm | run dir | params | `d_inner` | `L` | `R` | `inner_proj` / `state_norm` |
| --- | --- | --- | --- | --- | --- | --- |
| **2A** | `runs/step2-1s-L2-R1` | 21,958,560 | 960 | 2 | 1 | False / False |
| **2B** | `runs/step2-1s-L2-R6` | 21,963,360 | 960 | 2 | 1..6 (`--random-passes 1,6`) | False / False |
| **2C** | `runs/step2-1s-L12-R1` | 20,781,984 | 384 | 12 | 1 | False / False |
| **2B-norm** | `runs/step2b-1s-L2-R6-norm` | 22,270,720 | 960 | 2 | 1..6 (`--random-passes 1,6`) | True / True |

### Results (step 5,000, 64 KB fixed FineWeb eval buffer, uniform floor = 5.5452 nats, negative delta = path helps)

| arm | trainer bpb @4999 | 64 KB `full_bpb` (`loss`) | `keep0` @4900 | `gshare` @4999 | `abl` (nats) | `gate_zero` (nats) | `compute` (nats) | `resample` (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **2A (`L2-R1`)** | **1.6376** | 1.6885 (`1.1704`) | 0.234 | 28.97% | `−0.4406 ± 0.0082` | `−1.7312 ± 0.0143` | `−0.6122 ± 0.0096` | **`−0.2646 ± 0.0152`** |
| **2B (`L2-R6`)** | 1.7045 | 1.7482 (`1.2118`) | 0.221 | 18.79% | `−0.3587 ± 0.0045` | `−1.7661 ± 0.0106` | `−0.6897 ± 0.0066` | **`−0.0976 ± 0.0072`** |
| **2C (`L12-R1`)** | 1.6384 | **1.6818** (`1.1657`) | 0.228 | 22.97% | `−0.4325 ± 0.0062` | `−1.1583 ± 0.0119` | `−0.6807 ± 0.0098` | **`−0.2426 ± 0.0116`** |
| **2B-norm** | 1.7511 | 1.7995 (`1.2473`) | 0.225 | 33.15% | `−0.5508 ± 0.0056` | `−0.3985 ± 0.0072` | `−0.5760 ± 0.0070` | `−0.0165 ± 0.0026` |

All four arms stay well below the uniform floor (`5.5452` nats) on every instrument (unlike `v10-0`).

### 64 KB Pass Curves (`probe_abl_64k.json`)

- **2B (`step2-1s-L2-R6`):**
  - `n2 − n1 = −0.00069 ± 0.00012` nats
  - `n3 − n1 = −0.00108 ± 0.00019` nats
  - `n4 − n1 = −0.00134 ± 0.00025` nats
  - `n5 − n1 = −0.00140 ± 0.00032` nats
  - `n6 − n1 = −0.00138 ± 0.00035` nats (`3.9σ`, monotonic through `n5`, but small in magnitude)
- **2B-norm (`step2b-1s-L2-R6-norm`):**
  - `n2 − n1 = +0.00008 ± 0.00022` nats
  - `n3 − n1 = +0.00033 ± 0.00027` nats
  - `n4 − n1 = +0.00042 ± 0.00027` nats
  - `n5 − n1 = +0.00069 ± 0.00028` nats
  - `n6 − n1 = +0.00096 ± 0.00028` nats (passes 2..6 hurt)

### Per-Pass Norm Traces (`pass_norms.json`, 2 × 2,048 bytes)

- **2B (`PadTo`, no state norm, `init_rms = 0.3998`):**
  - Pass 1: `|step|=14.6748`, `|m|=14.6787`, `cos_prev=0.02322`, `rel_move=36.7039`
  - Pass 2: `|step|=1.2645`, `|m|=15.0105`, `cos_prev=0.99662`, `rel_move=0.0861`
  - Pass 6: `|step|=1.0533`, `|m|=16.2541`, `cos_prev=0.99809`, `rel_move=0.0662`
- **2B-norm (`inner_proj + inner_state_norm`, `init_rms = 1.0000`):**
  - Pass 1: `|step|=14.7912`, `|m|=1.0000`, `cos_prev=0.17586`, `rel_move=1.2902`
  - Pass 2: `|step|=13.9041`, `|m|=1.0000`, `cos_prev=0.98998`, `rel_move=0.1415`
  - Pass 6: `|step|=14.1776`, `|m|=1.0000`, `cos_prev=0.99990`, `rel_move=0.0139`

### Entity Split & Recall Probes (`probe_entity.json`, Gutenberg `n = 37`)

| arm | `word_stage0` | `name_stage0` | `recall500` margin (nats/byte) |
| --- | --- | --- | --- |
| **2A (`L2-R1`)** | 1.000 | 1.000 | +0.0099 |
| **2B (`L2-R6`)** | 1.000 | 0.946 | −0.0034 |
| **2C (`L12-R1`)** | 1.000 | 1.000 | +0.0084 |

*(Note: `probes_v5.name_split` reports the fraction of 9-letter tokens with at least one stage-0 boundary; at stage 0's `~4.57` bytes/chunk rate, virtually every 9-byte token contains 1–2 subword chunks. The `1.3%` single-chunk name figure in `findings.md §5c` was measured at stage 1's `~37` bytes/chunk resolution, which is absent in `n_stages=1`.)*

---

## Verdicts

1. **T9 Item 3 is decisively cleared — 1-stage local codec makes the inner net genuinely load-bearing on prose.** Dropping stage 1 raised `resample` from `−0.021` (`v11-r1`) / `−0.016` (`v10-a`) to **`−0.098`** (`2B`) and **`−0.265` / `−0.243` nats** (`2A` / `2C`), with `gate_zero` at **`−1.766` / `−1.731` / `−1.158` nats** (all under the uniform floor) and `18.8%–29.0%` gradient share. All three baseline 21–22M models beat 50M `v10-a` (`1.7509` bpb) on held-out FineWeb (`1.6376–1.7045` trainer bpb).
2. **Prose capacity-per-parameter at 5,000 steps does NOT yet favour looping (`L2-R6` vs `L2-R1` / `L12-R1`):**
   - On 400 MB FineWeb at 5k steps, `L=2, R=1` (`1.6376` trainer / `1.6885` 64 KB bpb) and `L=12, R=1` (`1.6384` / `1.6818`) match within `0.007` bpb, and both beat `L=2, R∈1..6` (`1.7045` / `1.7482`) by `~0.06` bpb — because training with `random_passes=1,6` forces pass 1 (`R=1`) to solve prose 1/6 of the time under `1/sqrt(32)` depth scaling (`vs 1/sqrt(12)` for `L2-R1`), producing a Pass-1 norm spike (`14.67` vs `1.26` in pass 2) and leaving `n6 − n1 = −0.00138 ± 0.00035` nats (`3.9σ`, real and monotonic through `n5`, but `~0.002` bpb).
   - Adding `--inner-proj --inner-state-norm` (`2B-norm`) hurt bpb (`1.7511`), cut `resample` to `−0.0165`, and collapsed the loop into a fixed-point attractor (`cos = 0.99990`, `n6 − n1 = +0.00096` nats).
3. **Next before scaling:** Since `n_stages=1` now delivers `-0.26` nats of real sequence-specific computation through the inner trunk, the clean open tests are: (a) **fixed `R > 1` (e.g. `R=4` or `R=6` without `R=1` in training) or `L=1`** on prose at longer training, (b) **un-compounded LR** / larger inner depth vs width, and (c) re-testing **prose-pretrained** checkpoints on multi-hop chunked retrieval rather than cold-start synthetic tables.
