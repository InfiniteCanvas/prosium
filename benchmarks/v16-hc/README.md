# `v16` Stage 3b — 4-Branch Manifold-Constrained Hyper-Connections (`HC4-mHC` vs. `E1-Stage0`)

Completed **2026-12-07** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `torch 2.15.0+cu132`, `fla 0.6.0`, `--compile --compile-scope inner`, `0` NaNs, `0` alarms).

## 1. Controlled Design (`v13`-Scale Testbed behind `S0-GDN-Hyb + E1-Stage0`, `15,000` Steps / `492 MB` FineWeb)

`HC4-mHC` adds [`InnerHyperConnection`](../../experiments/train/hyper_conn.py) (`--hc-count 4 --hc-lowrank 32 --hc-sinkhorn-iters 10`, `92,710` extra routing params -> `14,128,630` total vs `14,035,920` for `E1-Stage0`) inside `InnerLoopedNet` on top of the locked Stage-3a winner (`S0-GDN-Hyb` + `--engram-mode stage0`), keeping every other architecture and optimization flag identical:

- **mHC design:** Expands `[B, M, D]` -> `[B, M, 4, D]`, uses per-pass `RMSNorm` + rank-`32` projections (`alpha_* = 0.05`, staggered round-robin `b_pre[r, r%4] = 1.5`, `b_post[r, r%4] = 1.5` vs `-0.5`, `b_res = 4.0*I`), log-space fp32 `sinkhorn_knopp(iters=10)` for doubly stochastic cross-stream mixing `H_res`, and softmax `exit_logits` collapse. All routing scalars/biases mark `_no_weight_decay = True`.
- **Init fix caught by GPU unit test:** Uniform `b_pre = b_post = 0, alpha = 0.01` kept all 4 streams identical under `bf16` rounding around `H_post = 1.0` (`spread = 0.0`, `exit_logits.grad = 0`); staggered round-robin `b_pre`/`b_post` broke stream symmetry immediately (`init_diff = 9.69e-07`, `exit_grad = 4.01e-04`, `causal_diff = 0.00e+00`, `gate[n:]=0` vs `_passes_override=n` `max_pass_diff = 0.00e+00`).

## 2. Main Comparison Table (`ckpt_0015000.pt`, 64 KB FineWeb Eval)

All `past_uniform_floor` flags are `false` (`5.5452`-nat floor; negative deltas = inner path helps).

| Arm (`config`) | Params | Med KB/s (`% E1`) | Trainer `fw_bpb` | 64 KB `full_bpb` (`Δ vs E1`) | `keep0` / `p0_std` / `thr` | `s0cos` | `gshare` | `abl` / `gz` / `compute` | `resample` (nats) | `n6 − n1` (nats) |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | --- | ---: | ---: |
| **`S0-GDN-Hyb`** (Stage 2) | `5,507,728` | `209.2` (`109.9%`) | `1.4040` | `1.3970` (`+0.0321`) | `0.223 / 0.289 / 0.055` | `0.112` | `36.39%` | `−0.537 / −0.468 / −0.428` | `−0.2708 ± 0.0146` | `−0.7194 ± 0.0124` |
| **`E1-Stage0`** (Stage 3a, `hc=1`) | `14,035,920` | **`190.4` (`100%`)** | **`1.3602`** | **`1.3649` (`+0.0000`)** | `0.223 / 0.312 / 0.042` | `0.174` | **`38.79%`** | **`−0.455 / −0.320 / −0.322`** | **`−0.2238 ± 0.0123`** | **`−0.5063 ± 0.0101`** |
| **`HC4-mHC`** (Stage 3b, `hc=4`) | `14,128,630` | `166.5` (`87.4%`) | `1.3799` | `1.3903` (**`+0.0254`**) | `0.222 / 0.304 / 0.053` | `0.181` | `38.59%` | `−0.312 / −0.277 / −0.269` | `−0.2058 ± 0.0126` | `−0.2434 ± 0.0049` |

## 3. Pass-Norm Trajectory, Stream Specialization, Entity Handling & Prose Diversity

- **`HC4-mHC` `probe_pass_norms`:** `init_rms = 0.793`, `step_rms = [0.867, 1.114, 0.897, 1.406, 1.315, 1.563]`, `m_rms = [1.185, 1.818, 2.327, 3.317, 4.206, 5.194]`, `cos_prev = [0.649, 0.922, 0.941, 0.938, 0.963, 0.963]`, `stream_cos_mean = [0.840, 0.848, 0.836, 0.910, 0.965, 0.961]`, learned `exit_weights = [0.41238, 0.30541, 0.16263, 0.11958]`.

| Arm | `word0 / name0` | `recall` @ `200 / 500 / 1000 B` | Inv `m1→m5` (`fall`) | `re_emission` (`fam / inv / nons`) | `bal_minp` (`greedy d2 / samp d2 / samp rep3`) |
| --- | ---: | --- | --- | --- | --- |
| **`S0-GDN-Hyb`** | `0.374 / 0.967` | `+2.171 / +1.472 / +0.445` | `2.627 → 0.021` (`125×`) | `12/18` / `15/18` (`V4`) / `5/18` | `0.543 / 0.879 / 0.167` |
| **`E1-Stage0`** | `0.505 /` **`0.758`** | **`+2.232 / +1.723 / +0.622`** | `2.755 → 0.0124` (`222.4×`) | `11/18` / **`16/18` (`V6/M5/K5`)** / **`14/18`** | `0.562 / 0.856 / 0.250` |
| **`HC4-mHC`** | `0.418 / 0.857` | `+1.263 / +0.614 / +0.205` | `2.805 → 0.0066` (**`422.1×`**) | **`12/18`** / `14/18` (`V5/M5/K4`) / `4/18` | `0.529 / 0.872 / 0.250` |

## 4. Gate Verdict & Decision

**REJECT `hc_count=4` inside `InnerLoopedNet` (`v13` / `v16` architecture keeps `hc_count=1`, i.e., `E1-Stage0` + `--inner-write-norm`).**

1. **Failed the pre-registered quality gate:** `HC4-mHC` degraded 64 KB FineWeb `full_bpb` by **`+0.0254` bpb** relative to `E1-Stage0` (`1.3903` vs `1.3649`; target `<= 1.3499`), missing the `>= 0.015` bpb gate by `0.0404` bpb (`trainer heldout_fineweb_bpb` also worsened `1.3602 -> 1.3799`) while adding `-12.6%` throughput cost (`166.5` vs `190.4 KB/s`, `max_mem_peak_gb = 5.9` vs `5.0 GB`).
2. **Failed loop-refinement & recall preservation:** Even though mHC's Sinkhorn routing operated as designed — keeping streams differentiated (`stream_cos_mean = 0.836..0.965`), specializing `exit_weights = [0.412, 0.305, 0.163, 0.120]`, and cutting short-range invented-mention loss `m1→m5` `422.1×` — spreading `L=1, R=6` updates across 4 streams dropped `n1` to `1.2071` nats (`2.095 -> 1.741` bpb at pass 1) and halved iterative refinement (`n6 − n1 = −0.2434 ± 0.0049` vs `−0.5063`, `abl = −0.3122` vs `−0.4546`, `resample = −0.2058` vs `−0.2238`), while slashing `recall @ 500 B` from **`+1.723` (`E1`)** to **`+0.614`**. Inside a 1-layer shared loop, single-stream `--inner-write-norm` (`hc_count=1`) is strictly better, faster, and cleaner.

Sources: [`hc4_mhc_probe_abl_fineweb_64k.json`](./hc4_mhc_probe_abl_fineweb_64k.json), [`hc4_mhc_pass_curve_fineweb_64k.json`](./hc4_mhc_pass_curve_fineweb_64k.json), [`hc4_mhc_probe_pass_norms.json`](./hc4_mhc_probe_pass_norms.json), [`entity_handling_fineweb.json`](./entity_handling_fineweb.json), [`hc_samples_bal_minp.html`](../samples/v16-hc/hc_samples_bal_minp.html).
