# `v17` (`51.34M` Active / `229.42M` Total, `0 → 60k → 72k → +2k 8K`) Full Pretraining & Gate Evaluation

Completed **2026-12-16** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `torch 2.15.0+cu132`, host CUDA) following [`docs/todo/v17-scaleup-spec.md`](../../docs/todo/v17-scaleup-spec.md) (`229,418,000` total = `51,339,280` active/token + `33,571,840` Stage-0 `ByteEngram` LUT + `165,150,720` routed MoE + `10,321,920` shared MoE + `286,720` `per_pass` routers; `0` NaNs, `0` alarms, `0` `recompile_limit` warnings across all three phases).

---

## 1. Architecture, Corpus Mix & Runtime Profile

- **Model (`HNetV5ByteLM`, `n_stages=1`):**
  - **Stage 0 (`d_outer=256`, `2+2 GA(w=16, gdn)`, `downsample=4.57`):** Untied Eq. 4 router (`keep0 ≈ 0.24`), `E1` causal suffix `ByteEngram` (`1,049,120 × 32`, `(2,3,4,6)` × `2` heads, `33.57M` `_no_weight_decay` LUT) after `stage0.enc[0]`.
  - **Inner Loop (`d_inner=896`, `L=5`, `R=4`, `hc_count=1`):** `--inner-write-norm --loop-kv-sharing --loop-local-window 8 --flex-attention --flex-kv-sharing --chunk-bucket 128 --ffn-align 128 --no-residual-fp32 --zero-centered-norm --qk-norm --qk-norm-wd`, plus `FineGrainedMoEFFN` (`16` routed SwiGLU experts `H=768, top_k=2` + `1` shared expert, `per_pass` routers).
- **Phase 1 (`0 → 60,000` steps, `2K`, `7.86 GB`, `35%` FineWeb / `10%` Gutenberg / `20%` LN-EPUB / `20%` Code / `15%` Math, `--bs 32 --grad-accum 2`, `lr=3e-4`):**
  - `2,970.4 min` (`49.51 h`; resumed at step `10,119` to drop `--moe-bias-lr 5e-3 → 1e-3` and paused briefly at step `20,055` for the 20k MoE check), median **`44.1 KB/s`**, `peak_gpu = 78.4 GB`, `peak_ram = 89.06 GiB`.
  - Final trainer eval (`step 59,999`): `fw=1.1290 / epub=1.1570 / code=0.6532 / math=1.1495 / gutenberg=1.2874` bpb (`gshare=44.47%`).
- **Phase 2 WSD Cooldown (`60,000 → 72,000` steps, `2K`, `1.57 GB`, `30%` FineWeb / `15%` Gutenberg / `35%` LN-EPUB / `10%` Code / `10%` Math, `lr 3e-4 → 0`, `--moe-bias-lr 5e-4`):**
  - `583.9 min` (`9.73 h`), median **`45.4 KB/s`**, `peak_gpu = 75.9 GB`, `peak_ram = 88.77 GiB`.
  - Final trainer eval (`step 71,999`): **`fw=1.0736 / epub=1.0953 / code=0.6155 / math=1.0907 / gutenberg=1.2112` bpb** (`gshare=44.39%`).
- **Phase 3 Progressive `2K → 8K` Extension (`+2,000` steps, `8K`, `0.26 GB`, `30/15/35/10/10` mix, `--bs 4 --grad-accum 4 --block-size 8192`, `lr=1e-4`, `--moe-bias-lr 0.0`):**
  - `94.9 min` (`1.58 h`), median **`49.1 KB/s`**, `peak_gpu = 39.8 GB`, `peak_ram = 57.82 GiB`.
  - Final trainer eval (`step 1,999`, `8K`): **`fw=1.0471 / epub=1.0627 / gutenberg=1.1223 / code=0.6279 / math=0.9745` bpb** (`gshare=44.46%`). Total pretraining wall time: **`60.82 h`**.

---

## 2. Mid-Run & Cooldown MoE Routing Progression (`--moe-bias-lr` Damping)

Switching `--moe-bias-lr` from `5e-3` to `1e-3` at step `10,119` eliminated the `±0.005` bang-bang bias limit cycle in late-pass softmax routers while keeping all 80 experts balanced (`ideal = 0.0625`):

| Checkpoint | `--moe-bias-lr` | Single-Pass `fw_32k` Dead Slots (`min_load=0`) | Single-Pass `low (<0.01)` | Single-Pass `[min, max]` | 4-Pass Aggregated `mix_80k` `[min, max]` Across `blk0..4` |
| --- | ---: | ---: | ---: | --- | --- |
| **`step 10,000`** | `5e-3` | `5/20` | `16/20` | `0.00000 .. 0.27930` | `0.0258 .. 0.1243` *(at `10,119`)* |
| **`step 20,000`** | `1e-3` | **`0/20`** | `7/20` | `0.00093 .. 0.19395` | `0.0379 .. 0.0984` |
| **`step 72,000`** | `5e-4` | **`0/20`** | **`3/20`** | `0.00332 .. 0.20435` | **`0.0472 .. 0.0901`** |

Sources: [`moe_routing_10k.json`](./moe_routing_10k.json), [`moe_histograms_10k.json`](./moe_histograms_10k.json), [`moe_routing_20k.json`](./moe_routing_20k.json), [`moe_histograms_20k.json`](./moe_histograms_20k.json), [`moe_routing_72k.json`](./moe_routing_72k.json), [`moe_histograms_72k.json`](./moe_histograms_72k.json).

---

## 3. Cross-Domain `64 KB` `probe_abl` Trajectory (vs. `v16-72k`)

All `past_uniform_floor` flags are `false` (uniform floor `5.5452` nats; negative deltas = path/extra pass helps).

| Checkpoint / Eval Buffer (`64 KB`, `block=2048`) | `full_bpb` | vs `v16-72k` | `abl` (nats) | `gate_zero` (nats) | `compute` (nats) | `resample` (nats) | `n4 − n1` (nats) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v17-phase1-60k` FineWeb | `1.1676` | (`−0.0262` vs `v16-60k`) | `−1.0297` | `−1.7441` | `−1.1158` | `−0.8955 ± 0.0343` | `−0.20080 ± 0.00454` |
| **`v17-cool-72k` FineWeb** | **`1.1127`** | **`−0.0289`** (`1.1416`) | `−1.0577` | `−2.0489` | `−1.2541` | **`−0.9866 ± 0.0359`** | `−0.29099 ± 0.00627` (`z=−46.4`) |
| `v17-8k` FineWeb (`2K` slice) | `1.1143` | `−0.0273` | `−1.0564` | `−2.0436` | `−1.2435` | `−0.9845 ± 0.0375` | `−0.29418 ± 0.00594` (`z=−49.5`) |
| `v17-phase1-60k` LN-EPUB | `1.1435` | (`−0.0419` vs `v16-60k`) | `−1.2822` | `−1.8521` | `−1.2805` | `−1.2424 ± 0.0156` | `−0.20028 ± 0.00284` |
| `v17-cool-72k` LN-EPUB | `1.0867` | `−0.0344` (`1.1211`) | `−1.2850` | `−2.1513` | `−1.4447` | **`−1.3730 ± 0.0159`** | `−0.27844 ± 0.00364` (`z=−76.5`) |
| **`v17-8k` LN-EPUB (`2K` slice)** | **`1.0859`** | **`−0.0352`** | `−1.2776` | `−2.1519` | `−1.4289` | `−1.3664 ± 0.0155` | `−0.27982 ± 0.00354` (`z=−79.0`) |
| **`v17-cool-72k` Gutenberg** | **`1.1539`** | — | `−1.2287` | `−2.1945` | `−1.4068` | **`−1.3353 ± 0.0278`** | `−0.30209 ± 0.00558` (`z=−54.2`) |
| `v17-8k` Gutenberg (`2K` slice) | `1.1573` | — | `−1.2232` | `−2.1985` | `−1.3969` | `−1.3318 ± 0.0273` | `−0.30554 ± 0.00610` (`z=−50.1`) |
| **`v17-cool-72k` Code** | **`0.6387`** | **`−0.0633`** (`0.7020`) | `−1.7339` | `−2.4067` | `−1.9009` | **`−1.7086 ± 0.0564`** | `−0.30187 ± 0.01209` (`z=−25.0`) |
| **`v17-cool-72k` Math** | **`0.9645`** | **`−0.0544`** (`1.0189`) | `−1.8878` | `−2.5806` | `−2.2361` | **`−2.0273 ± 0.0669`** | `−0.37587 ± 0.01717` (`z=−21.9`) |

Sources: [`phase1_probe_abl_fineweb_64k.json`](./phase1_probe_abl_fineweb_64k.json), [`phase1_probe_abl_epub_64k.json`](./phase1_probe_abl_epub_64k.json), [`cool_probe_abl_fineweb_64k.json`](./cool_probe_abl_fineweb_64k.json), [`cool_probe_abl_epub_64k.json`](./cool_probe_abl_epub_64k.json), [`cool_probe_abl_gutenberg_64k.json`](./cool_probe_abl_gutenberg_64k.json), [`cool_probe_abl_code_64k.json`](./cool_probe_abl_code_64k.json), [`cool_probe_abl_math_64k.json`](./cool_probe_abl_math_64k.json), [`8k_probe_abl_fineweb_64k.json`](./8k_probe_abl_fineweb_64k.json), [`8k_probe_abl_epub_64k.json`](./8k_probe_abl_epub_64k.json), [`8k_probe_abl_gutenberg_64k.json`](./8k_probe_abl_gutenberg_64k.json).

---

## 4. `R=1..4` Pass Norms (`v17-cool`, `ckpt_0072000.pt`)

| Pass | Gate Mean (`corr vs 0`) | FineWeb `loss_by_n` (nats) | LN-EPUB `loss_by_n` (nats) | FineWeb `step_rms` / `m_rms` / `cos_prev` | LN-EPUB `step_rms` / `m_rms` / `cos_prev` |
| --- | --- | ---: | ---: | --- | --- |
| **Pass 1** | `0.955` (`+1.000`) | `1.06223` | `1.03170` | `0.7864` / `0.8420` / `0.30375` | `0.7533` / `0.8091` / `0.33767` |
| **Pass 2** | `1.149` (`−0.199`) | `0.86181` | `0.84017` | `1.0129` / `1.5687` / `0.78909` | `0.9707` / `1.4494` / `0.76306` |
| **Pass 3** | `1.317` (`−0.444`) | `0.79341` | `0.77559` | `1.2583` / `2.4950` / `0.88415` | `1.2404` / `2.2765` / `0.85585` |
| **Pass 4** | `0.955` (`+0.447`) | **`0.77123`** | **`0.75327`** | `1.4539` / `3.5056` / `0.93683` | `1.4922` / `3.2925` / `0.92362` |

`init_rms = 0.28011` (FW) / `0.27386` (EPUB); `gshare = 44.39%`. Note how `1.05M` `ByteEngram` + `L=5` MoE dropped `R=1` base loss dramatically vs `v16-72k` (`1.062` vs `1.484` nats FW; `1.032` vs `1.595` EPUB) while keeping passes `2..4` strongly load-bearing (`−0.291` / `−0.278` nats, `z = −46.4 / −76.5`).

Sources: [`cool_probe_pass_norms_fineweb.json`](./cool_probe_pass_norms_fineweb.json), [`cool_probe_pass_norms_epub.json`](./cool_probe_pass_norms_epub.json), [`phase1_probe_pass_norms.json`](./phase1_probe_pass_norms.json).

---

## 5. Phase 3 `2K → 8K` Positional & Long-Range Entity Recall (`256 KB`)

Measured over `32 × 8,192 B` (`256 KB`) FineWeb eval windows and `eval_recall` (`200..4,000 B`):

| Checkpoint | `0..2048 B` bpb | `2048..4096 B` bpb | `4096..8192 B` bpb | Full `0..8192 B` bpb | Recall Margin (`200 / 500 / 1000 / 2000 / 4000 B`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `v17-cool` (`2K` max) | `1.03769 ± 0.02449` | — | — | — | `+3.190 / +3.192 / +2.734 / — / —` (`94.2% / 93.0% / 82.2%`) |
| **`v17-8k` (`ckpt_0002000.pt`)** | `1.04226 ± 0.02462` (`+0.0046`) | **`1.03385 ± 0.02983`** | **`1.03174 ± 0.02145`** | **`1.03489 ± 0.02109`** | **`+3.206 / +3.215 / +2.751 / +2.355 / +1.307`** (`94.3% / 92.1% / 82.1% / 73.6% / 44.2%`) |

Source: [`8k_positional_and_recall.json`](./8k_positional_and_recall.json). **Selected Stage-2 post-training base checkpoint:** `runs/v17-8k/ckpt_0002000.pt` (preserves `0..2K` within `+0.0046` bpb, lowers bpb monotonically across `2K..4K → 4K..8K`, and sustains `+2.355` / `+1.307` entity recall margins out to `2,000–4,000` bytes).

---

## 6. Pre-Registered Evaluation Gate Scorecard

1. **Mid-Run MoE Gate (`10k` & `20k`):** Diagnosed `--moe-bias-lr 5e-3` bang-bang limit cycle at `10k` (`5/20` single-pass `fw_32k` `min_load=0.0` slots, `agg_mix min=0.0258`); lowered to `1e-3` on resume, passing `20k` with **`0/20` dead slots** (`agg_mix 0.0379..0.0984`) and tightening further to `0.0472..0.0901` (`3/20` `< 0.01`, `0` dead) by `72k`. **`PASS` (with `bias_lr` damping).**
2. **`64 KB` Cross-Domain `probe_abl` (`v17-cool` vs `v16-72k`):** Beat `v16-72k` on all domains (`1.1127 vs 1.1416` FW, `1.0867 vs 1.1211` EPUB, `0.6387 vs 0.7020` Code, `0.9645 vs 1.0189` Math, plus `1.1539` Gutenberg), `past_uniform_floor == False`. **`PASS`.**
3. **Loop Utility & Pass Norms:** `resample` `-0.9866` (FW) to `-2.0273` (Math) `<= -0.80`; `n4 - n1` `z = -21.9..-76.5 <= -10`; `gshare = 44.39% >= 35%`; bounded `step_rms = 0.753..1.492`. **`PASS`.**
4. **Long-Context `8K` Gate (`v17-8k`):** `0..2K` preserved (`+0.0046 <= +0.015` bpb), `2K..8K` monotonic gain (`1.0339 -> 1.0317`), `2000/4000 B` entity recall unlocked at `+2.355 / +1.307` (`73.6% / 44.2%`). **`PASS`.**
