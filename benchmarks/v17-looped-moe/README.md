# `v17` Stage 2 — Looped Fine-Grained MoE Inner (`shared` vs. `per_pass` Router)

Completed **2026-12-10** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `15,000` steps / `492 MB` FineWeb behind Stage-1 `1A-norm`, `0` NaNs, `0` alarms, `0` Dynamo `recompile_limit` warnings). Module: [`experiments/train/moe.py`](../../experiments/train/moe.py) (`1` always-active shared SwiGLU expert + `16` routed experts `top_k=2`, `expert_hidden=384`, CUDA BF16 `torch._grouped_mm`, aux-loss-free bias updates `bias_lr=1e-3` + `z_loss=1e-4`).

## 1. Main Comparison (`ckpt_0015000.pt`, FineWeb Eval)

All `past_uniform_floor` flags are `false` (`5.5452`-nat floor; `512 KB` = `256` windows of `fineweb_11500mb.eval.npy`).

| Arm | Router Mode | Params (`Active`) | KB/s (`RAM`) | Trainer `fw_bpb` | 64 KB `full_bpb` | 512 KB `bpb ± SEM` | `abl` / `gz` / `comp` | `resample` (nats) | `n6 − n1` (nats) | `gshare` | `min_load` (`r=0..5`) | `recall500` / `reemit_inv` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| **`1A-norm`** (Dense) | — | `14.04M` (`5.64M`) | `~176` (`14.7G`) | `1.3277` | `1.3713` | `1.3638 ± 0.0108` | `−0.456 / −0.274 / −0.279` | `−0.2482 ± 0.0135` | `−0.4690 ± 0.0084` | `39.59%` | — | `+1.759` / `14/18` |
| **`2A-moe-shared`** | `shared` | `20.53M` (`6.0M`) | `150.3` (`27.0G`) | `1.3289` | `1.3733` | `1.3644 ± 0.0105` | `−0.378 / −0.309 / −0.312` | `−0.1240 ± 0.0102` | `−0.2496 ± 0.0064` | `33.18%` | `0.0000..0.0060` | `+1.706` / `17/18` |
| **`2B-moe-perpass`** | **`per_pass`** | `20.56M` (`6.0M`) | `150.5` (`21.8G`) | **`1.3011`** | **`1.3486`** | **`1.3362 ± 0.0107`** | **`−0.518 / −0.367 / −0.381`** | **`−0.3149 ± 0.0151`** | `−0.2310 ± 0.0060` | **`38.27%`** | **`0.0184..0.0368`** | `+1.470` / `13/18` |

## 2. Per-Pass Routing & Specialization (`16` Windows / `32 KB` Probe)

| Arm | Pass `0..5` `min_load` | Pass `0..5` `max_load` | Pass `0..5` `load_cv` | Pass `r=1..5` `top1_eq_vs_0` | Pass `r=1..5` `topk_overlap_vs_0` |
| --- | --- | --- | --- | --- | --- |
| **`2A-moe-shared`** | `[0.000, 0.0001, 0.001, 0.003, 0.002, 0.001]` | `[0.158, 0.153, 0.126, 0.184, 0.183, 0.419]` | `[0.92, 0.88, 0.65, 0.74, 0.86, 1.68]` | `[0.398, 0.281, 0.218, 0.137, 0.066]` | `[0.468, 0.345, 0.286, 0.184, 0.116]` |
| **`2B-moe-perpass`** | **`[0.037, 0.027, 0.031, 0.018, 0.032, 0.027]`** | **`[0.099, 0.133, 0.169, 0.232, 0.154, 0.200]`** | **`[0.25, 0.41, 0.49, 0.74, 0.60, 0.77]`** | **`[0.113, 0.150, 0.103, 0.064, 0.158]`** | **`[0.173, 0.204, 0.147, 0.128, 0.154]`** |

## 3. Gate Verdict & Mechanistic Findings

1. **Selected Stage-2 Winner: `2B-moe-perpass` (`--moe-experts 16 --moe-top-k 2 --moe-shared-experts 1 --moe-expert-hidden 384 --moe-router-mode per_pass`).**
   - Beats `1A-norm` by **`−0.0276` bpb** on `512 KB` FineWeb (`1.3362` vs `1.3638`), **`−0.0227` bpb** on `64 KB` (`1.3486` vs `1.3713`), and **`−0.0266` bpb** on trainer eval (`1.3011` vs `1.3277`), and beats `E1-Stage0` by **`−0.0210` bpb** on `512 KB` (`1.3572`) / **`−0.0591` bpb** on trainer eval (`1.3602`).
   - Preserves zero dead experts across all 6 passes (`min_load = 0.0184..0.0368 >= 0.01`), lifts `resample` to **`−0.3149 ± 0.0151`** nats, keeps `gshare = 38.27%` (`>= 25%`), bounded `step_rms = 0.985..1.031`, sharp Stage-0 routing (`p0_std = 0.327`), and `150.5 KB/s` throughput (`>= 100 KB/s`).
   - Note on `n6 − n1` (`−0.2310`): `R=1` base bpb improved markedly (`2.0478 → 1.6819`), narrowing the raw span while Passes `2..6` remain monotonically helpful (`adj Δ z = −28.5, −43.9, −34.3, −17.9, −7.5`).
2. **Why `per_pass` is essential when looping MoE (`2B` vs `2A`):** Under `--inner-write-norm`, residual norm grows across loop passes (`init_rms = 0.66–0.80 → m_rms = 4.48–4.89`). Sharing one router + one `expert_bias[1,16]` (`2A`) creates cross-pass bias conflicts (`Pass 0 min_load=0.0` vs `Pass 5 max_load=0.419`), halving `resample` (`−0.248 → −0.124`) and wiping out the bpb gain (`1.3644`). Separate lightweight per-pass routers (`+30,720` params) eliminate bias tug-of-war, balance every pass independently, and unlock depth-specialized routing (`topk_overlap = 12.8%..20.4%`, near uniform chance `12.5%`).

Sources: [`2a_probe_abl_64k.json`](./2a_probe_abl_64k.json), [`2a_moe_routing_stats.json`](./2a_moe_routing_stats.json), [`2b_probe_abl_64k.json`](./2b_probe_abl_64k.json), [`2b_probe_pass_norms.json`](./2b_probe_pass_norms.json), [`2b_pass_curve_64k.json`](./2b_pass_curve_64k.json), [`2b_entity_handling.json`](./2b_entity_handling.json), [`2b_moe_routing_stats.json`](./2b_moe_routing_stats.json), [`samples_bal_minp.md`](../samples/v17-looped-moe/samples_bal_minp.md), [`samples_bal_minp.html`](../samples/v17-looped-moe/samples_bal_minp.html).
