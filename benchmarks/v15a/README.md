# `v15a` (`48.66M`, `60k` Steps / `7.86 GB`) WSD Pretraining & Diagnostics

Completed **2026-12-06** (`23h 25m` total wall-clock: `2026-12-05T08:50:50` → `2026-12-06T08:16:15` on ASUS Ascent GX10, `NVIDIA GB10`, `sm_121a`, `torch 2.15.0+cu132`, host CUDA) on the locked `v15a` architecture (`48,661,632` params).

## 1. Architecture & Pre-Launch Calibration

- **Model:** 1-stage `HNetV5ByteLM`, `d_outer=256`, `d_inner=896`, Stage-0 `2+2` attention (`window=16`, untied router, `downsample=4.57`, `chunk_rate_weight=0.5`, `ratio_loss_weight=0.03`), inner `L=5, R=4` (`--inner-write-norm`, `--inner-gate-init 1.0`, `--loop-kv-sharing --loop-local-window 8`, `--flex-attention --flex-kv-sharing`, `--chunk-bucket 128`, `--ffn-align 128`, `--no-residual-fp32`, `--compile --compile-scope full`).
- **3-point `bs=64` peak-LR sanity check (`500` steps, `fineweb_11500mb`):**
  - `--lr 2e-4`: `eval@499 = 2.2168` bpb, 64 KB `full_bpb = 2.1151`, `resample = −0.0461` nats.
  - **`--lr 3e-4` (selected):** `eval@499 = 2.1894` bpb (`−0.0274`), 64 KB `full_bpb = 2.1011` (`−0.0140`), `resample = −0.0428`, `n4−n1 = −0.23759` nats, max `grad_norm (step>=100) = 0.9116`.
  - `--lr 4.5e-4`: DNF @ step `226` (`earlyoom` SIGTERM at `121.37 GiB` RAM, trailing by `+0.084` train bpb at step `225`, `full_bpb = 3.0838` at step `226`).
- **Unified-memory allocator fix:** Running `bs=64` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` prevented caching-allocator fragmentation across `chunk_bucket=128` buckets (`76`-step verification dropped live host RAM from `92.46 GiB` to `55.36 GiB`; full 60k run peaked at `89.56 GiB` in Phase 1 and `78.74 GiB` in Phase 2, `0` OOMs, `0` NaNs, `0` alarms).
- **LN-EPUB corpus (`ln_epub_audit.json`):** Packed `/mnt/cloud/gdrive/ai/ln_pretrain.jsonl` in a single sequential pass (`2,688` volumes across `494` series, `971,264,953 B` normalized, `0` exact/near dups) with a strict series-level `98/2` split (`SPLIT_SEED = 778899`): train `487` series / `2,638` volumes (`951,993,843 B`), eval `7` held-out series / `50` volumes (`19,273,796 B`, `1.984%`) + stratified `64 KB` eval slice (`ln_epub_eval_64k.npy`).

## 2. WSD Training Trajectory (`75/25` → `35/65` Cooldown)

- **Phase 1 (`0 → 48,000` steps, `75%` FineWeb / `25%` LN-EPUB):** `18h 49m`, median `93.1 KB/s`, `ckpt_0048000.pt`.
- **Phase 2 (`48,000 → 60,000` steps, `35%` FineWeb / `65%` LN-EPUB linear WSD cooldown):** `4h 36m`, median `96.9 KB/s`, `ckpt_0060000.pt`.

| Metric | Phase 1 (`48k`, `75/25`) | Phase 2 (`60k`, `35/65`) | Cooldown Δ |
| --- | ---: | ---: | ---: |
| **FineWeb trainer eval bpb** | `1.2027` | **`1.1644`** | `−0.0383` |
| **LN-EPUB trainer eval bpb** | `1.2426` | **`1.1641`** | `−0.0785` |
| **FineWeb 64 KB `full_bpb`** | `1.2432` | **`1.2083`** | `−0.0349` |
| **LN-EPUB 64 KB `full_bpb`** | `1.2411` | **`1.1524`** | `−0.0887` |
| **FineWeb 64 KB `abl` / `gate_zero` / `compute` (nats)** | `−0.9944` / `−1.6162` / `−0.9856` | `−1.0454` / `−1.7855` / `−1.0373` | — |
| **LN-EPUB 64 KB `abl` / `gate_zero` / `compute` (nats)** | `−1.1572` / `−1.7759` / `−1.1599` | `−1.2009` / `−1.9345` / `−1.1903` | — |
| **FineWeb 64 KB `resample` (nats)** | `−1.0117 ± 0.0417` | **`−1.0182 ± 0.0437`** | `−0.0065` |
| **LN-EPUB 64 KB `resample` (nats)** | `−1.2831 ± 0.0131` | **`−1.4014 ± 0.0175`** | `−0.1183` |
| **FineWeb 64 KB `n4 − n1` (nats)** | `−0.72685 ± 0.01866` | **`−0.88057 ± 0.02432`** | `−0.15372` |
| **LN-EPUB 64 KB `n4 − n1` (nats)** | `−0.83103 ± 0.01043` | **`−1.01898 ± 0.01280`** | `−0.18795` |
| **Inner gradient share (`gshare`)** | `47.28%` | **`46.71%`** | `−0.57 pp` |
| **Stage-0 `p0_std` / `p0_frac_thr`** | `0.321` / `0.0015` | `0.288` / `0.0146` | — |

All `past_uniform_floor` flags are `false` (far below the `5.5452`-nat floor). Sources: [`phase1_probe_abl_fineweb_64k.json`](./phase1_probe_abl_fineweb_64k.json), [`phase1_probe_abl_epub_64k.json`](./phase1_probe_abl_epub_64k.json), [`phase2_probe_abl_fineweb_64k.json`](./phase2_probe_abl_fineweb_64k.json), [`phase2_probe_abl_epub_64k.json`](./phase2_probe_abl_epub_64k.json).

## 3. Full `R=1..4` Per-Pass Curve & Update Norms (`ckpt_0060000.pt`)

Sources: [`phase2_pass_curve_fineweb_64k.json`](./phase2_pass_curve_fineweb_64k.json), [`phase2_pass_curve_epub_64k.json`](./phase2_pass_curve_epub_64k.json), [`phase1_probe_pass_norms.json`](./phase1_probe_pass_norms.json), [`phase2_probe_pass_norms.json`](./phase2_probe_pass_norms.json).

| Pass | Gate Mean (corr vs 0) | FineWeb loss (bpb) | FineWeb adj Δ (nats, z) | LN-EPUB loss (bpb) | LN-EPUB adj Δ (nats, z) | FineWeb `step_rms` / `m_rms` / `cos_prev` |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **R=1** | `0.751` (`+1.000`) | `1.71813` (`2.4787`) | — | `1.81777` (`2.6225`) | — | `0.614` / `0.629` / `0.19679` |
| **R=2** | `0.990` (`+0.861`) | `1.12938` (`1.6294`) | `−0.58875 ± 0.01778` (`−33.1`) | `1.11004` (`1.6014`) | `−0.70774 ± 0.01029` (`−68.8`) | `0.847` / `1.079` / `0.53427` |
| **R=3** | `1.414` (`+0.905`) | `0.93844` (`1.3539`) | `−0.19094 ± 0.00610` (`−31.3`) | `0.89424` (`1.2901`) | `−0.21580 ± 0.00299` (`−72.2`) | `1.562` / `2.439` / `0.89577` |
| **R=4** | `0.833` (`−0.841`) | **`0.83755` (`1.2083`)** | `−0.10089 ± 0.00361` (`−27.9`) | **`0.79879` (`1.1524`)** | `−0.09545 ± 0.00268` (`−35.6`) | `1.476` / `3.343` / `0.91591` |

- `init_rms = 0.24585` on FineWeb (`0.23289` on LN-EPUB); no hypersphere collapse and strong Pass 4 contribution (`z = −27.9` FineWeb, `z = −35.6` LN-EPUB). Note fixed-`R=4` truncation mixes lost compute with readout distribution mismatch on `R=1..3`.

## 4. Entity & Chunk-Boundary Diagnostics (`v15a-48k` vs `v15a-60k`)

Sources: [`entity_handling_fineweb.json`](./entity_handling_fineweb.json), [`entity_handling_epub.json`](./entity_handling_epub.json) (`experiments/train/probe_v13_diag.py --entity-only`). Note: `mention_1_to_5` and `re_emission` use fixed prompts independent of the filler corpus; `name_split`, `boundary_dumps`, and `recall_probe` use the respective eval buffer.

| Metric | `v13` (`Arm D`, 15k) | `v15a-48k` (FineWeb / LN-EPUB) | `v15a-60k` (FineWeb / LN-EPUB) |
| --- | --- | --- | --- |
| **`name_split` (`word0 / name0`)** | `0.901 / 1.000` (`n=91`) | `1.000 / 1.000` (`n=91` / `n=82`) | `1.000 / 1.000` (`n=91` / `n=82`) |
| **`recall` @ `200 B` (margin, seen/ctrl)** | `+0.0044` | `+2.4480` (`79.5%`) / `+2.3121` (`80.3%`) | **`+2.5603`** (`76.1%`) / **`+2.5683`** (`79.3%`) |
| **`recall` @ `500 B` (margin, seen/ctrl)** | `+0.0058` | `+2.3883` (`77.7%`) / `+2.2401` (`77.7%`) | **`+2.5619`** (`77.4%`) / `+2.2496` (`71.2%`) |
| **`recall` @ `1000 B` (margin, seen/ctrl)** | `+0.0033` | `+2.3330` (`75.8%`) / `+2.1794` (`76.4%`) | **`+2.4688`** (`74.0%`) / `+1.8775` (`61.5%`) |
| **`mention 1 → 5` (familiar)** | — | `0.642 → 0.003` (`207.8×`) | `0.639 → 0.002` (**`378.4×`**) |
| **`mention 1 → 5` (invented)** | `2.596 → 2.530` | `2.523 → 0.283` (`8.93×`) | `2.984 → 0.234` (**`12.76×`**) |
| **`mention 1 → 5` (nonsense)** | — | `4.913 → 1.225` (`4.01×`) | `5.170 → 0.883` (**`5.86×`**) |
| **Exact `re_emission` (familiar)** | — | `12/18` (`66.7%`) | `6/18` (`33.3%`) |
| **Exact `re_emission` (invented)** | `0/18` (`Vaelthorn 0/6`) | `3/18` (`16.7%`: `Kaelen 3/6`) | **`8/18`** (`44.4%`: `Mirielle 5/6`, `Kaelen 3/6`, `Vaelthorn 0/6`) |
| **Exact `re_emission` (nonsense)** | — | `0/18` (`0%`) | `1/18` (`5.6%`: `Zhaaqel 1/6`) |

- **Boundary behavior at Stage 0 (`~4.5 B/chunk`):** Subword-level segmentation on both words and invented names, e.g. at `60k`: `the Co|mmunist he|ld` vs `the V|a|eltho|rn he|ld`, and `She|m|h|az|ar|` vs `V|a|eltho|rn|` on LN-EPUB. Strong in-context retrieval (`+2.47..+2.57` nats/byte at `200–1000 B`) and `12.76×` mention compression emerge in the looped Stage-1 workspace despite subword Stage-0 chunks.

## 5. Frozen 12-Prompt Prose Panel (`400` Bytes)

Sources: [`v15a_prose_samples.html`](../samples/v15a/v15a_prose_samples.html) · [`v15a_prose_samples.md`](../samples/v15a/v15a_prose_samples.md) · [`v15a_prose_samples.json`](../samples/v15a/v15a_prose_samples.json).

| Checkpoint | Step | Params | Greedy `distinct-2` / `rep-3` | Sampled `distinct-2` / `rep-3` |
| --- | ---: | ---: | --- | --- |
| **`v15a-48k`** | `48,000` | `48,661,632` | `0.295` / `1.000` | `0.895` / `0.250` |
| **`v15a-60k`** | `60,000` | `48,661,632` | `0.221` / `1.000` | `0.884` / `0.417` |

*(Nucleus-sampled continuations are fluent multi-paragraph prose/dialogue across all 12 registers; pure greedy `temp=0` still loops after ~1–2 sentences as expected at 48.66M.)*
