# `v17` Stage 3 — MSA2 Exp-Free Block-Sparse Indexer, Lookahead & `2K → 8K` Progressive Context Extension

Completed **2026-12-10** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `0` NaNs, `0` alarms). Modules: [`experiments/train/sparse_msa2.py`](../../experiments/train/sparse_msa2.py) and [`experiments/train/bench_msa2_longctx.py`](../../experiments/train/bench_msa2_longctx.py).

## 1. Progressive `2K → 8K` FineWeb Extension (`2,000` Steps, `lr=1e-4`, `bs=2×2`)

Warm-started from `2B-moe-perpass` (`runs/v17-s2-moe-perpass/ckpt_0015000.pt`, `20.56M`) onto `--block-size 8192` (`~1,800` chunks/seq). `3B` adds `MSA2BlockSparseAttention` (`block_len=16`, `pool_factor=4`, `idx_heads=4`, `idx_dim=32`, `local_blocks=2`, `top_k_blocks=16` -> `<= 304` attended keys/query `< 17%` density, `msa2_lookahead=1`, `idx_loss_weight=0.05`). Note the `matmul + max.values` Inductor fix in `sparse_msa2.py` eliminated a `torch.compile` `.amax()` backward NaN on `sm_121a`.

| Arm | Inner Attn (`ctx`) | Speed (`min`) | RAM (`VRAM Peak`) | Trainer `fw_bpb` | `64 KB (8×8K)` bpb | `abl` / `comp` / `resample` (nats) | `n6 − n1` (nats) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| **`2B` (`2K`)** | Dense MHA (`2048 B`) | `150.5 KB/s` (`55.0 m`) | `21.8G` (`7.0G`) | `1.3011` | `1.3486` (`2K`) | `−0.518 / −0.381 / −0.3149` | `−0.2310` |
| **`3A` (`8K Dense`)** | Dense MHA (`8192 B`) | **`157.7 KB/s`** (`7.5 m`) | **`38.1G`** (`24.7G`) | **`1.2907`** | **`1.3143`** | `−0.589 / −0.416 / −0.3522` | `−0.2561` |
| **`3B` (`8K MSA2`)** | MSA2 Sparse (`8192 B`) | `52.3 KB/s` (`28.4 m`) | `45.6G` (`24.6G`) | `1.2919` | `1.3152` | `−0.582 / −0.417 /` **`−0.3574`** | **`−0.2642`** |

## 2. Held-Out `256 KB` (`32 × 8192 B`) Positional BPB & `200..6000 B` Recall Sweep

| Arm | `0..2048 B` | `2048..4096 B` | `4096..8192 B` | `Full 0..8192 B` | `recall @ 200 / 500 / 1000 / 2000 / 4000 / 6000 B` |
| --- | ---: | ---: | ---: | ---: | --- |
| **`2B` (`2K`)** | `1.2814 ± 0.0288` | — | — | — | `+1.995 / +1.470 / +0.873 / — / — / —` |
| **`3A` (`8K Dense`)** | `1.2732 ± 0.0285` | **`1.2734 ± 0.0341`** | **`1.2945 ± 0.0262`** | **`1.2839 ± 0.0257`** | **`+2.266 / +1.608 / +0.983 / +0.451`** `/ +0.017 / +0.013` |
| **`3B` (`8K MSA2`)** | **`1.2730 ± 0.0284`** | `1.2745 ± 0.0342` | `1.2970 ± 0.0262` | `1.2854 ± 0.0257` | `+2.259 / +1.599 / +0.958 / +0.438 /` **`+0.044 / +0.027`** |

## 3. Standalone Attention Crossover Benchmark (`M = 512..16384` Chunks, `B=1, d=384, H=6`, BF16)

| `M` Chunks (`~Raw KB`) | `Dense MHA` (`fwdbwd ms / MB`) | `Dense Shared-KV MQA` (`r32/n96`) | `MSA2 Gathered Sparse` (`304 keys`) |
| ---: | ---: | ---: | ---: |
| `512` (`2.3 KB`) | **`2.40 ms / 46 MB`** | `2.58 ms / 43 MB` | `27.16 ms / 892 MB` |
| `1,024` (`4.6 KB`) | **`1.72 ms / 53 MB`** | `1.80 ms / 49 MB` | `50.91 ms / 1,329 MB` |
| `2,048` (`9.1 KB`) | **`1.74 ms / 66 MB`** | `2.64 ms / 62 MB` | `98.62 ms / 2,207 MB` |
| `4,096` (`18.3 KB`) | **`2.54 ms / 93 MB`** | `6.62 ms / 94 MB` | `199.55 ms / 3,981 MB` |
| `8,192` (`36.6 KB`) | **`6.54 ms / 163 MB`** | `21.08 ms / 171 MB` | `411.87 ms / 7,598 MB` |
| `16,384` (`73.1 KB`) | **`18.64 ms / 321 MB`** | `77.08 ms / 325 MB` | `894.04 ms / 15,116 MB` |

## 4. Gate Verdict & Decision

1. **Progressive `2K → 8K` extension works cheaply and effectively (`7.5 min`):** `3A` improved `0..2K` bpb (`1.2814 → 1.2732`), carried `2K..4K` at `1.2734`, reached `1.3143` on `64 KB (8K)` (`resample = −0.3522`), and lifted `recall @ 200/500/1000 B` cleanly (`+1.995→+2.266`, `+1.470→+1.608`, `+0.873→+0.983`, `2000 B = +0.451`). Adopt progressive `2K → 8K` context scaling for `v17` cooldown!
2. **MSA2 sparse algorithm is quality-verified, kernel-limited on GB10 up to `73 KB`:** Attending to `< 17%` of chunks with exp-free max scoring + `4→1` softmax key pooling + cross-pass lookahead matched `8K` Dense within **`+0.00145` bpb** (`1.2854` vs `1.2839` on `256 KB`; `+0.0009` on `64 KB`) and preserved inner loop depth (`resample = −0.3574`, `n6−n1 = −0.2642`). However, without a fused Triton/CUDA block-sparse kernel (like MiniMax's native MSA2 kernel), PyTorch gathered `[B, H, Mc, S_keys, D]` attention ran `3×` slower end-to-end (`52.3` vs `157.7 KB/s`) while Flash/cuDNN dense SDPA stayed fast through `M = 16,384` (`18.64 ms / 321 MB` vs `894 ms / 15.1 GB`). Note also why `Dense Shared-KV MQA` (`d_qk=128 != d_v=96`) slowed down at `M >= 4096` (`77.08 ms`): uneven `D_qk != D_v` bypasses PyTorch's fastest FlashAttention kernel. **Verdict:** Use Dense MHA + progressive `2K → 8K` extension in `v17` Stage 5, and keep `sparse_msa2.py` for future `> 100 KB` contexts once paired with a fused Triton block-sparse kernel.

Sources: [`3a_probe_abl_64k_8k.json`](./3a_probe_abl_64k_8k.json), [`3b_probe_abl_64k_8k.json`](./3b_probe_abl_64k_8k.json), [`bench_longctx.json`](./bench_longctx.json).
