# `v17` Stage 5 — `229.42M` (`51.34M` Active) Multi-Domain Calibration (`500` Steps)

Completed **2026-12-13** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `torch 2.15.0+cu132`, `--compile --compile-scope inner`, `cache_size_limit=64`, `0` NaNs, `0` alarms, `0` `recompile_limit` warnings).

## 1. Locked `v17` Architecture & Parameter Breakdown

- **Total parameters:** **`229,418,000`** (`~2.29 GB` weights + FP32 AdamW state)
  - **Active compute parameters per token:** **`51,339,280`** (`+4.1%` over `v16`'s `49,331,344`)
  - **Off-compute lookup parameters (`ByteEngram`):** **`33,571,840`** (`_no_weight_decay=True`, `1,049,120 × 32` across 8 prime-modulo suffix n-gram tables `(2,3,4,6)` × `2` heads from `--engram-vocab-size 1048576`)
  - **MoE routed weights (`w13`, `w2`):** **`165,150,720`** across `L = 5` layers × `16` SwiGLU experts (`H = 768`, `top_k = 2` active = `20,643,840` active/token) + **`10,321,920`** shared MoE FFN (`1` shared expert/layer) + **`286,720`** `per_pass` routers (`5` layers × `4` passes × `896 × 16`)
- **Stage 1 + Stage 2 upgrades behind `S0-GDN-Hyb + E1`:** `--zero-centered-norm --qk-norm --qk-norm-wd`, `--moe-experts 16 --moe-top-k 2 --moe-shared-experts 1 --moe-expert-hidden 768 --moe-router-mode per_pass`, dense MHA `--loop-kv-sharing --loop-local-window 8 --flex-attention --flex-kv-sharing`.
- **Corpus (`45/20/20/15`, exact `v16-cal` protocol):** `fineweb_11500mb` (`0.45`) + `ln_epub_train` (`0.20`) + `code_6000mb` (`0.20`) + `math_4000mb` (`0.15`), `500` steps at `--batch-size 32 --grad-accum 2 --block-size 2048` (`131,072` B/step), `warmup_frac=0.1, decay_frac=0.0`, `--lr-mults 3.0,1.7,0.9`.

## 2. Two Issues Diagnosed & Resolved During Calibration

1. **Multi-layer MoE BF16→FP32 autocast promotion (`experiments/train/moe.py`):** In `FineGrainedMoEFFN._dispatch_routed`, `out_sorted.view(N, K, D).sum(dim=1)` promoted the output to `float32` under CUDA BF16 autocast. In Stage 2 (`L=1`), `InnerLoopedNet` cast `delta` back to `bfloat16` after the single layer; at `L=5`, Block 0 returned `float32`, causing Blocks `1..4` to fail `x_flat.dtype == torch.bfloat16`, bypass `torch._grouped_mm`, and hit a `252 GiB` OOM inside `self.w13[topk]`. Checking `torch.is_autocast_enabled("cuda")`, casting `x_in = x_flat.to(torch.bfloat16)`, and casting `.sum(dim=1).to(x_in.dtype)` eliminated the OOM and kept all 20 `(block, pass)` MoE calls on `torch._grouped_mm` (`35.70 GB` peak CUDA in standalone `(32, 2048)` compiled test).
2. **Router bias speed at `500` steps (`--moe-bias-lr 1e-3 → 5e-3`) & early `token_cos_to_mean = 1.000` transient:** With `--moe-bias-lr 1e-3`, `500` steps built only a `0.60–0.75` bias span against `[0, 1]` softmax probabilities peaking at `0.77–0.90`, leaving `14/16` experts inactive (`entropy = 0.28..1.2`). Raising `--moe-bias-lr 5e-3` doubled routing entropy (`1.10..2.34`), deepened `abl` (`−0.0657 → −0.1062` FW, `−0.1051 → −0.1901` Math) and `n4 − n1` (`−0.0151 → −0.0252` FW, `−0.0176 → −0.0392` EPUB), and beat `v16-cal` across every domain. *(Note: in a single frozen `ckpt_0000500.pt` snapshot, `blk2..4` passes `1..3` still show `min_load = 0.0` alongside active bias spans `0.25..0.71` because step-500 deeper-pass token vectors are initially batch-aligned `token_cos_to_mean = 1.000`, `logit_tok_std = 0.017–0.028` vs `blk0 p0`'s `0.273 / 1.438`; `expert_bias` rotates batch-level expert assignments across training steps while longer pretraining diversifies deep-pass token vectors.)*

## 3. Calibration Comparison (`ckpt_0000500.pt`, `0` NaNs, `0` Alarms, `0` Recompile Warnings)

| Arm (`bias_lr`) | Med KB/s (`>=100`) | Peak GPU / RAM | Max `gn` (`>=100`) | Eval@499 `fw / epub / code / math` | 64 KB `fw` (`n4−n1`) | 64 KB `epub` (`n4−n1`) | 64 KB `code` (`n4−n1`) | 64 KB `math` (`n4−n1`) | `step_rms` (Passes 1..4) |
| --- | ---: | --- | ---: | --- | --- | --- | --- | --- | --- |
| `v16-cal` (`cal-lr3e4-fixed`, `49.3M + 16.8M`) | **`77.4`** | **`27.3G / 35.94G`** | `0.4595` | `1.9465 / 1.9104 / 2.0873 / 2.3559` | `1.9011` (`−0.0360`) | `1.8959` (`−0.0535`) | `1.9773` (`−0.0961`) | — | `1.011..1.015` |
| `v17-cal-lr2e4` (`1e-3`) | `53.1` | `54.9G / 67.92G` | `0.5848` | `2.0061 / 1.9776 / 2.2092 / 2.4625` | `1.9470` (`−0.0530`) | `1.9609` (`−0.0579`) | `2.0978` (`−0.0833`) | `2.5455` (`−0.0918`) | `1.010..1.012` |
| `v17-cal-lr3e4` (`1e-3`) | `53.4` | `50.0G / 63.77G` | `0.3361` | `1.9479 / 1.9073 / 2.0891 / 2.3645` | `1.8993` (`−0.0151`) | `1.9034` (`−0.0176`) | `1.9746` (`−0.0414`) | `2.4360` (`−0.0329`) | `1.022..1.026` |
| **`v17-cal-lr3e4-b5e3` (`5e-3`)** | `52.9` | `43.1G / 56.72G` | **`0.3204`** | **`1.9345 / 1.9006 / 2.0604 / 2.3448`** | **`1.8945`** (`−0.0252`) | **`1.8955`** (`−0.0392`) | **`1.9401`** (`−0.0404`) | **`2.4056`** (`−0.0462`) | `1.014..1.018` |

## 4. Verdict & Scale-Up Lock

**Select `v17-cal-lr3e4-b5e3` (`--lr 3e-4 --moe-bias-lr 5e-3`, `--batch-size 32 --grad-accum 2`, `--compile --compile-scope inner`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).** It beats `v16-cal` across all 4 domains (`Eval@499` and `64 KB probe_abl`, `-0.0372` bpb on Code by step 500) at `43.1 GB` peak GPU / `56.72 GiB` host RAM (`~65 GiB` headroom below GB10's `121.6 GiB` limit). At `52.9 KB/s`, a full `60k + 12k = 72k` WSD run + `2k` progressive `8K` extension projects to `~51.1–51.6 h` (`41.3 h` Phase 1 + `8.3 h` Phase 2 + `~1.5–2.0 h` Phase 3). See [`../../docs/todo/v17-scaleup-spec.md`](../../docs/todo/v17-scaleup-spec.md).

Sources: `cal_{lr2e4,lr3e4,lr3e4_b5e3}_probe_abl_{fineweb,epub,code,math}_64k.json`, `cal_{lr2e4,lr3e4,lr3e4_b5e3}_probe_pass_norms.json`, `cal_{lr2e4,lr3e4,lr3e4_b5e3}_moe_routing_stats.json` (in this directory).
