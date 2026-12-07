# `v16` Stage 3a — Qwen4-Inspired Hashed N-Gram `ByteEngram` (`E1-Stage0` vs. `E2-Inner`)

Completed **2026-12-07** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `torch 2.15.0+cu132`, `fla 0.6.0`, `--compile --compile-scope inner`, `0` NaNs, `0` alarms).

## 1. Controlled Design (`v13`-Scale Testbed behind `S0-GDN-Hyb`, `15,000` Steps / `492 MB` FineWeb)

Both Engram arms share the exact Stage-2 winning backbone (`S0-GDN-Hyb`) and optimization hyperparameters, adding `ByteEngram` ([`experiments/train/engram.py`](../../experiments/train/engram.py)):

- **Backbone:** `--n-stages 1 --d-outer 256 --d-inner 384 --stage0-encoder-layers 2 --stage0-decoder-layers 2 --stage0-pattern GA --stage0-window 16 --mixer-kind gdn --inner-layers 1 --inner-loops 6 --inner-pattern A --inner-gate-init 1.0 --inner-write-norm --flex-attention --ffn-align 128 --chunk-bucket 128 --no-residual-fp32 --chunk-rate-weight 0.5 --chunk-rate-stages 0 --ratio-loss-weight 0.03 --stage0-downsample 4.57 --steps 15000 --batch-size 16 --grad-accum 1 --block-size 2048 --lr 3e-4 --lr-mults 3.0,1.7,0.9 --warmup-frac 0.05 --decay-frac 0.2 --seed 1337`.
- **`ByteEngram` hyperparameters:** `--engram-vocab-size 262144 --engram-head-dim 32 --engram-heads-per-ngram 2 --engram-orders 2,3,4,6 --engram-conv-kernel 4` (`8` prime-modulo tables summing to `262,353` rows -> `8,395,328` lookup weights with `_no_weight_decay=True`, plus `132,864` active weights in `key_proj`, `value_proj`, `norm_query`, `norm_key`, `norm_conv`, and zero-init causal depthwise `conv1d(k=4)`).
- **Exact parameter parity across placements (`14,035,920` total = `5,640,592` active + `8,395,328` lookup vs `5,507,728` baseline):**
  - **`E1-Stage0` (`--engram-mode stage0`):** Injects byte-level suffix hashes after `stage0.enc[0]` (`GDN`), mirroring `Qwen/Qwen4-35B-A3B` (`layers.1.ple`).
  - **`E2-Inner` (`--engram-mode inner`):** Gathers chunk-start suffix byte hashes via `gather_chunk_hash_ids` (`tmax=z.shape[1]`) and injects into `z` right before `InnerLoopedNet`.

## 2. Main Comparison Table (`ckpt_0015000.pt`, 64 KB FineWeb Eval)

All `past_uniform_floor` flags are `false` (`5.5452`-nat floor; negative deltas = inner path helps).

| Arm (`engram_mode`) | Params (`Active + Table`) | Med KB/s (`% Base`) | Trainer `fw_bpb` | 64 KB `full_bpb` (`Δ vs Base`) | `keep0` / `p0_std` / `thr` | `s0cos` | `gshare` | `abl` / `gz` / `compute` | `resample` (nats) | `n6 − n1` (nats) |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | --- | ---: | ---: |
| **`S0-GDN-Hyb`** (`none`) | `5.51M` (`5.51M + 0`) | `209.2` (`100%`) | `1.4040` | `1.3970` (`+0.0000`) | `0.223 / 0.289 / 0.055` | `0.112` | `36.39%` | `−0.537 / −0.468 / −0.428` | `−0.2708 ± 0.0146` | `−0.7194 ± 0.0124` |
| **`E1-Stage0`** (`stage0`) | `14.04M` (`5.64M + 8.40M`) | `190.4` (`91.0%`) | **`1.3602`** | **`1.3649` (`−0.0321`)** | `0.223 / 0.312 / 0.042` | `0.174` | `38.79%` | `−0.455 / −0.320 / −0.322` | `−0.2238 ± 0.0123` | **`−0.5063 ± 0.0101`** |
| **`E2-Inner`** (`inner`) | `14.04M` (`5.64M + 8.40M`) | `198.1` (`94.7%`) | `1.3877` | `1.3921` (`−0.0050`) | `0.230 / 0.351 / 0.012` | `0.123` | `41.74%` | `−0.742 / −0.478 / −0.485` | `−0.5633 ± 0.0255` | `−0.4071 ± 0.0115` |

## 3. Pass-Norm Trajectory, Entity Handling & Prose Diversity

| Arm | `init_rms` | `step_rms` (Passes 1..6) | `cos_prev` (Passes 1..6) | `word0 / name0` | `recall` @ `200 / 500 / 1000 B` | Inv `m1→m5` (`fall`) | `re_emission` (`fam / inv / nons`) | `bal_minp` (`greedy d2 / samp d2 / samp rep3`) |
| --- | ---: | --- | --- | ---: | --- | --- | --- | --- |
| **`S0-GDN-Hyb`** | `0.648` | `1.002..1.150` | `0.346, 0.695, 0.912, 0.969, 0.985, 0.992` | `0.374 / 0.967` | `+2.171 / +1.472 / +0.445` | `2.627 → 0.021` (`125×`) | `12/18` / `15/18` (`V4`) / `5/18` | `0.543 / 0.879 / 0.167` |
| **`E1-Stage0`** | `0.815` | `1.011..1.035` | `0.614, 0.796, 0.930, 0.969, 0.983, 0.990` | `0.505 /` **`0.758`** | **`+2.232 / +1.723 / +0.622`** | **`2.755 → 0.0124` (`222.4×`)** | `11/18` / **`16/18` (`V6/M5/K5`)** / **`14/18`** | `0.562 / 0.856 / 0.250` |
| **`E2-Inner`** | `0.625` | `0.990..0.929` | `0.480, 0.686, 0.885, 0.954, 0.974, 0.987` | `0.703 / 0.989` | `+1.114 / +0.808 / +0.394` | `2.706 → 0.0271` (`99.8×`) | `9/18` / `9/18` / `1/18` | `0.556 / 0.853 / 0.250` |

## 4. Gate Verdict & Mechanistic Findings

**Selected Stage-3a Winner: `E1-Stage0` (`--engram-mode stage0`).**

1. **Quality & Throughput Gates Cleared Unambiguously:** `E1-Stage0` delivers **`−0.0321` bpb** on 64 KB FineWeb (`1.3649 <= 1.3670`, clearing the `>= 0.03` bpb bar; trainer `−0.0439` bpb) with only **`9.0%` throughput overhead** (`190.4` vs `209.2 KB/s`, well above `>= 178 KB/s`), `max_mem_peak_gb = 5.0 GB`, `max_ram_gib = 13.77 GiB`, and zero NaNs/alarms.
2. **Why `E1` (`stage0`) Outperformed `E2` (`inner`):** Placing `ByteEngram` after `stage0.enc[0]` gives every byte position local suffix-ngram lookup for Stage-0 lexical/orthographic chunking and decoding, whereas `E2-Inner` only inspects hashes at ~`1/4.57` chunk boundaries. Consequently `E2` yielded only `−0.0050` bpb (failing `>= 0.03`), hurt long-range entity recall (`+0.808` vs `+1.472` baseline / **`+1.723` in `E1`**), and dropped invented re-emission to `9/18`.
3. **Entity Consolidation & Re-emission Gains:** `E1-Stage0` reduced novel proper-noun Stage-0 splitting from `0.967` to **`0.758`** (keeping `"Vaelthorn"` in a single Stage-0 chunk), lifted `recall @ 500 B` by `+0.251` nats (`+1.723`), drove `222.4×` invented-name `mention 1→5` reduction (`2.755 → 0.0124`), reached **`16/18` (`88.9%`, `Vaelthorn 6/6`)** invented and **`14/18` (`77.8%`)** nonsense re-emission, and recalled unseen `Kaelorrow` in free `bal_minp` continuation (`"the Kaelorrow disparity"`).
4. **Loop Preservation & One Borderline Gate (`resample`):** `E1-Stage0` strongly preserved multi-pass loop utility (`n6 − n1 = −0.5063 ± 0.0101` nats `<= −0.40`, `pass 6 z = −6.70`, **`gshare = 38.79%`** up `+2.4pp`, `step_rms = 1.011..1.035`), sharp routing (`p0_std = 0.312`, `thr = 0.042`), and stayed below `5.5452`. `resample` eased slightly from `−0.2708` to **`−0.2238 ± 0.0123`** (`0.026` nats / `~2.1 SEM` shy of `−0.2500`), reflecting static lexical n-grams entering Stage 0 rather than inner-loop collapse; Stage 3b (`hc_count=4` inside `InnerLoopedNet`) should monitor whether multi-stream inner routing lifts `resample` back below `−0.25`.

Sources: [`e1_stage0_probe_abl_fineweb_64k.json`](./e1_stage0_probe_abl_fineweb_64k.json), [`e1_stage0_pass_curve_fineweb_64k.json`](./e1_stage0_pass_curve_fineweb_64k.json), [`e1_stage0_probe_pass_norms.json`](./e1_stage0_probe_pass_norms.json), [`e2_inner_probe_abl_fineweb_64k.json`](./e2_inner_probe_abl_fineweb_64k.json), [`entity_handling_fineweb.json`](./entity_handling_fineweb.json), [`engram_samples_bal_minp.html`](../samples/v16-engram/engram_samples_bal_minp.html).
