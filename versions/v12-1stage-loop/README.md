# `v12` — 1-Stage Local Byte Codec + Shallow Looped Inner Core

Added `2026-12-02` ([`docs/findings.md`](../../docs/findings.md) §23, [`docs/archive/goals/v12-joint-goal.md`](../../docs/archive/goals/v12-joint-goal.md)). Drops Stage 1 (`--n-stages 1`) behind `v10-a`'s `2+2 w=16` attention Stage 0 (`router_tie_outer=False`, `pre=0, post=0`, `gate_init=1.0`, `R` sampled `1..6`).

## Step 1 — Cold-Start `chunked_pointer.py` (Negative Saddle)

| run (`params`) | setup | `acc(R)` | `keep0` / `ent_split` | `gz` / `rs` (nats) | verdict |
| --- | --- | --- | --- | --- | --- |
| `step1` (`1.27M`) | 2k CVCV, tied, padded loss | `0.002` | `0.185→0.308` / `0.604` | `+0.767` / `+0.005` | Padded anchor diluted `keep0` |
| `step1b` (`1.27M`) | 12 ent, `doc_mask`, tied | `0.19` | `0.179 / 0.172` / `0.430` | `+0.431` / `+0.549` | Tied router double-fires on delims (`|z|o|ra|>`) |
| `step1c` (`1.28M`) | oracle delims (`pw=0.1`) | `0.19` | `0.188` / `0.000` | `+0.017` / `+0.001` | Stage-0 `residual_proj` (`2.25`) dominates |
| `step1d` (`3.36M`) | oracle delims, `max_k=2, d=256` | `0.13` | `0.188` / `0.000` | `+0.000` / `+0.0001` | Settles at 12-entity floor (`ans_ce=0.437`, `s0_res=1.874`) |

## Step 2 — 400 MB FineWeb Prose (`5,000` steps, `d_outer=160`, seed `1337`, `64 KB` buffer)

Common: `2+2 w=16` Stage 0, untied router (`chunk_rate_weight=0.5`, `4.57` target), `lr=3e-4`, `lr_mults=3.0,1.7,0.9`, `bs4×4×2048`. Uniform floor `5.5452` nats (negative = path helps):

| arm (`runs/...`) | params / `d_in/L/R` | trainer bpb | `64 KB` bpb | `keep0` / `gshare` | `abl` | `gate_zero` | `compute` | `resample` |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **2A** (`step2-1s-L2-R1`) | `21.96M` / `960/2/1` | **`1.6376`** | `1.6885` | `0.234 / 28.97%` | `−0.4406` | `−1.7312` | `−0.6122` | **`−0.2646 ± 0.0152`** |
| **2B** (`step2-1s-L2-R6`) | `21.96M` / `960/2/1..6` | `1.7045` | `1.7482` | `0.221 / 18.79%` | `−0.3587` | **`−1.7661`** | `−0.6897` | `−0.0976 ± 0.0072` |
| **2C** (`step2-1s-L12-R1`) | `20.78M` / `384/12/1` | `1.6384` | **`1.6818`** | `0.228 / 22.97%` | `−0.4325` | `−1.1583` | `−0.6807` | `−0.2426 ± 0.0116` |
| **2B-norm** (`step2b-1s-L2-R6-norm`) | `22.27M` / `960/2/1..6` (`proj+norm`) | `1.7511` | `1.7995` | `0.225 / 33.15%` | `−0.5508` | `−0.3985` | `−0.5760` | `−0.0165 ± 0.0026` |

- **Pass curves (`nR − n1`) & norms:** `2B` `n2..n6 − n1 = −0.00069 → −0.00108 → −0.00134 → −0.00140 → −0.00138 ± 0.00035` (`3.9σ`); Pass-1 spikes `|step|=14.67` vs `1.05..1.26` (`cos_prev=0.997–0.998`). `2B-norm` reverses (`n6−n1 = +0.00096 ± 0.00028`) into a `cos_prev = 0.99990` (`rel_move=0.0139`, `|step| ≈ 14`) fixed-point attractor.
- **Stage-0 entity splits (`n=37`):** `word_stage0 / name_stage0 = 1.000/1.000` (`2A`, `2C`), `1.000/0.946` (`2B`); `recall500 = +0.0099 / −0.0034 / +0.0084` (Stage 0 chunks subwords at `~4.57` B/chunk).

## Verdicts

1. **T9 Item 3 cleared cleanly:** All three `21–22M` baselines put the inner trunk on the critical path (`gate_zero −1.16..−1.77`, `resample −0.098..−0.265`) and beat `50M v10-a` (`1.7509` bpb).
2. **`random_passes=1,6` at `L=2, d=960` hurts prose (`−0.067` bpb):** `2A` ties `2C` (`not depth-starved`) while `R=1` batches trigger a Pass-1 norm spike (`14.67`). Next: matched-width depth-starved `L=1`, fixed `R > 1` (`v13`), and untied Stage 0.
