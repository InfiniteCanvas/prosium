# `v16` Stage 3c — `~50M` Active + `16.8M` Engram Multi-Domain LR & RAM Calibration (`500` Steps)

Completed **2026-12-07** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `torch 2.15.0+cu132`, `fla 0.6.0`, `--compile --compile-scope inner`, `0` NaNs, `0` alarms).

## 1. Architecture & Multi-Domain Calibration Setup

- **Architecture (`66,113,744` total = `49,331,344` active + `16,782,400` `_no_weight_decay` O(1) lookup table):**
  - 1-stage `HNetV5ByteLM`, `d_outer=256`, `d_inner=896`, Stage-0 `2+2` hybrid (`--stage0-pattern GA --stage0-window 16 --mixer-kind gdn`, `downsample=4.57`), `ByteEngram` at Stage-0 exit (`--engram-mode stage0 --engram-vocab-size 524288 --engram-head-dim 32 --engram-heads-per-ngram 2 --engram-orders 2,3,4,6 --engram-conv-kernel 4`), inner `L=5, R=4` (`--inner-pattern A --inner-gate-init 1.0 --inner-write-norm --loop-kv-sharing --loop-local-window 8 --flex-attention --flex-kv-sharing --chunk-bucket 128 --ffn-align 128 --no-residual-fp32`, `hc_count=1`).
- **Corpus (`45/20/20/15`, `0%` `synth_math`):** `fineweb_11500mb` (`0.45`) + `ln_epub_train` (`0.20`) + `code_6000mb` (`0.20`) + `math_4000mb` (`0.15`), `500` steps at `--batch-size 32 --grad-accum 2 --block-size 2048` (`131,072` B/step), `warmup_frac=0.1, decay_frac=0.0`, `--lr-mults 3.0,1.7,0.9`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## 2. Memory Bug Caught & Fixed in `train_v5.py` (`94.60 → 35.94 GiB`)

Under `--compile-scope inner`, `train_v5.py` previously omitted `model.prebuild_flex_masks(args.block_size)` and `torch._dynamo.config.cache_size_limit` elevation (unlike `--compile-scope full`). On multi-domain `code+math` batches where Stage-0 chunk counts span many `chunk_bucket=128` multiples (`640`, `896`, ...), Dynamo hit its default `cache_size_limit=8` and fell back to eager `FlexAttention`:
- **Pre-fix (`cal-lr3e4`, `cache_limit=8`):** Hit `recompile_limit=8` warnings, peaking at `56.5 GB` GPU / `64.18 GiB` host RAM (step `350`) and **`89.0 GB` GPU / `94.60 GiB` host RAM** (step `450`).
- **Post-fix (`cal-lr3e4-fixed`, `prebuild_flex_masks` + `cache_size_limit >= 24`):** **Zero** `recompile_limit` warnings across `500` steps; peak dropped **`−58.66 GiB`** to **`27.3 GB` GPU / `35.94 GiB` host RAM** while boosting steady throughput `73.6 → 77.4 KB/s` and improving step-500 FineWeb 64 KB `full_bpb` (`1.9164 → 1.9011`).

## 3. Calibration Comparison (`ckpt_0000500.pt`, `0` NaNs, `0` Alarms)

| Arm (`cache_limit`) | Med KB/s (`>=100`) | Peak GPU / RAM | Max `gn` (`>=100`) | Eval@499 `fw / epub / code / math` | 64 KB `fw` (`n4−n1`) | 64 KB `epub` (`n4−n1`) | 64 KB `code` (`n4−n1`) | `step_rms` (Passes 1..4) |
| --- | ---: | --- | ---: | --- | --- | --- | --- | --- |
| `cal-lr2e4` (`8`) | `77.7` | `31.5G / 39.74G` | `0.5637` | `2.0101 / 1.9770 / 2.2146 / 2.4599` | `1.9560` (`−0.0693`) | `1.9656` (`−0.0856`) | `2.0985` (`−0.1099`) | `1.009..1.013` |
| `cal-lr3e4` *(pre-fix, `8`)* | `73.6` | `89.0G / 94.60G` | `0.3574` | `1.9718 / 1.9398 / 2.1234 / 2.3893` | `1.9164` (`−0.0250`) | `1.9333` (`−0.0393`) | `2.0175` (`−0.0403`) | `1.007..1.010` |
| **`cal-lr3e4-fixed` (`24`)** | **`77.4`** | **`27.3G / 35.94G`** | **`0.4595`** | **`1.9465 / 1.9104 / 2.0873 / 2.3559`** | **`1.9011`** (`−0.0360`) | **`1.8959`** (`−0.0535`) | **`1.9773`** (`−0.0961`) | `1.011..1.015` |

## 4. Verdict & Scale-Up Projection

**Select `--lr 3e-4` with `--batch-size 32 --grad-accum 2`, `--compile --compile-scope inner`, `cache_limit >= 24`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.** At step `500`, `cal-lr3e4-fixed` already reaches `1.9011` 64 KB FineWeb bpb (`−0.200` bpb ahead of `v15a`'s `2.1011` step-500 FineWeb baseline) inside a `< 36 GiB` host RAM envelope (`~85 GiB` headroom on the `121.6 GiB` GX10). At `77.4 KB/s`, a `60k`-step (`7.86 GB`) + `12k`-step (`1.57 GB`) = `72k`-step (`9.44 GB`) WSD run projects to `~33.9 h` (`28.2 h` Phase 1 + `5.6 h` Phase 2). See [`../../docs/archive/specs/v16-scaleup-spec.md`](../../docs/archive/specs/v16-scaleup-spec.md).

Sources: [`cal_lr2e4_probe_abl_fineweb_64k.json`](./cal_lr2e4_probe_abl_fineweb_64k.json), [`cal_lr2e4_probe_abl_epub_64k.json`](./cal_lr2e4_probe_abl_epub_64k.json), [`cal_lr2e4_probe_abl_code_64k.json`](./cal_lr2e4_probe_abl_code_64k.json), [`cal_lr3e4_fixed_probe_abl_fineweb_64k.json`](./cal_lr3e4_fixed_probe_abl_fineweb_64k.json), [`cal_lr3e4_fixed_probe_abl_epub_64k.json`](./cal_lr3e4_fixed_probe_abl_epub_64k.json), [`cal_lr3e4_fixed_probe_abl_code_64k.json`](./cal_lr3e4_fixed_probe_abl_code_64k.json), [`cal_lr3e4_fixed_probe_pass_norms.json`](./cal_lr3e4_fixed_probe_pass_norms.json).
