# v17 Goal — MiniMax M4 Architectural & Post-Training Yoink Campaign

**Created:** 2026-12-10  
**Completed:** 2026-12-13  
**Status:** DONE (Archived — Stages 0–5 complete; see active [`v17-scaleup-spec.md`](../../todo/v17-scaleup-spec.md))

---

## Objective

Systematically implement, ablate, and calibrate the high-leverage architectural and post-training mechanisms adapted from **MiniMax M4** (`minimax.io/blog/m4`, **MSA2** `arXiv:2612.07395`) for **Prosium `v17`**, while preserving backward compatibility with all `v16` checkpoints (`runs/v16-cool/ckpt_0072000.pt`, `runs/v16-sft-rpg/ckpt_best.pt`, `runs/v16-sft-ambient/ckpt_best.pt`):

1. **Stage 1 — Zero-Centered RMSNorm + QK-Norm WD + MSA2 Shared-KV MQA (`benchmarks/v17-norm-skvmqa/`):** Prevent cross-pass norm/logit drift and cut inner KV cache `6×–14×` while preserving `sm_121a` Triton SRAM bounds (`d_qk <= 128`).
2. **Stage 2 — Looped Fine-Grained MoE Inner (`benchmarks/v17-looped-moe/`):** Decouple world-knowledge capacity from active FLOPs (`1 shared + 16 routed, top-2`, `torch._grouped_mm`, aux-loss-free bias balancing) and test **shared router** vs **per-pass router** across `R=6` loop passes.
3. **Stage 3 — MSA2 Exp-Free Block-Sparse Indexer + Lookahead + Progressive `2K → 8K` Context (`benchmarks/v17-msa2-sparse/`):** Implement the "save for later" block (`16`-chunk blocks, `4→1` learned softmax key pooling, exp-free max-reduction scoring, cross-pass lookahead, `aux_index_loss`), extend Stage-2 winner `2048 B → 8192 B`, and benchmark the exact memory/latency crossover up to `M=16,384` chunks (~75 KB).
4. **Stage 4 — Mini-MOPD & Anti-Jumble On-Policy Post-Training on `v16` (`benchmarks/v16-mopd/`):** Run on-policy rollouts (`StaticV16Decoder`), hybrid programmatic + `qwen4-max` judge DPO (`runs/v16-dpo-ambient`), and 3-teacher on-policy distillation (`T_rpg`, `T_amb`, `T_base` → `runs/v16-mopd`).
5. **Stage 5 — `v17` Scale-Up Calibration & Spec (`benchmarks/v17-cal/`, `docs/todo/v17-scaleup-spec.md`):** Combine every gate-passing `v17` winner, run 500-step multi-domain GB10 calibration (`lr=3e-4`, `2e-4`), lock the `v17` launch spec, update `docs/findings.md` and `docs/report-what-works.md`, and archive this goal doc.

---

## Operational Protocol (Mandatory Across All Stages)

1. **One GPU job at a time** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `121.6 GiB` unified RAM).
2. **Python & Memory:** Exclusively `export PATH="$HOME/.local/bin:$PATH"`, `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and `uv run --no-sync python ...`. Run `bash tools/collect/check_mount.sh` before any job reading/writing `data/`. Keep `host_ram_gib <= 88 GiB`.
3. **Shared `v13`-Scale Baseline Reference (`E1-Stage0`, `benchmarks/v16-engram/README.md`):**
   - `14.04M` (`5.64M` active + `8.40M` lookup), `190.4 KB/s`, trainer `fw_bpb = 1.3602`, 64 KB FineWeb `full_bpb = 1.3649`, `resample = −0.2238 ± 0.0123`, `n6 − n1 = −0.5063 ± 0.0101`, `gshare = 38.79%`, `recall500 = +1.723`, invented `re_emission = 16/18`.
   - Standard 5-probe post-run eval battery on `ckpt_0015000.pt` against `data/processed/v5cache/fineweb_11500mb.eval.npy`: `probe_abl.py` (64 KB), `probe_pass_norms.py`, `probe_v13_diag.py --pass-curve-only`, `probe_v13_diag.py --entity-only`, and `sample_panel.py`.
4. **Commit Discipline:** After every stage, promote curated metrics/samples to `benchmarks/`, append findings to `docs/findings.md`, and commit cleanly on `master` (excluding `runs/`, `.idea/`, `experiments/train/hnet_qwen.py`, `experiments/train/train_qwen_retrofit.py`; never push unasked).

---

## Pre-Registered Decision Gates

| Stage | Arms | Primary Quality / Utility Gates |
| --- | --- | --- |
| **Stage 1** | `1A` (`ZeroCenteredRMSNorm` + `QK-Norm WD`) vs `1B` (+ `SharedKVMQAAttention`, `kv_heads=1, rope=32, nope=96`) | `1A` `full_bpb <= 1.3670`, `0` NaNs; `1B` `full_bpb <= 1.3670`, `6×` KV cache reduction, `resample <= -0.20`, `n6 - n1 <= -0.45`, `gshare >= 30%`, `past_uniform_floor == False`. |
| **Stage 2** | `2A` (`moe_experts=16, top_k=2, shared=1, H=384, shared router`) vs `2B` (`per_pass router`) behind Stage-1 winner | Beats Stage-1 dense control by **`>= 0.03` bpb** on 64 KB FineWeb; `n6 - n1 <= -0.40`, `resample <= -0.20`, `gshare >= 25%`, `min_load > 0.01`, `KB/s >= 100`, `past_uniform_floor == False`. |
| **Stage 3** | `3A` (`8K` Dense Shared-KV MQA) vs `3B` (`8K` MSA2 Block-Sparse, `block_len=16, pool=4, local=2, topk=16, lookahead=1`) | `3A` improves `4K..8K` bpb vs `2K` checkpoint; `3B` within `<= 0.02` bpb of `3A` at `8192 B`, `recall @ 4000 B > +1.0` nats/B, clear latency/RAM crossover at `M >= 4096`. |
| **Stage 4** | `4a` (`v16-dpo-ambient`) + `4b` (`v16-mopd` 3-teacher on-policy distillation) | On-policy DPO improves `qwen4-max` blind coherence / validation pass rate; `v16-mopd` retains RPG (`strict >= 80%`, `rumor >= 65%`), Ambient, and 64 KB FineWeb/EPUB retention in one checkpoint. |
| **Stage 5** | `v17` combined scale-up calibration (`500` steps, `45/20/20/15` mix, `d_inner=896, L=5, R=4`) | `0` NaNs/alarms/recompiles, `host_ram < 85 GiB`, `min_load > 0.01`, clears `v16-cal` 500-step 64 KB `1.9011 / 1.8959 / 1.9773`, locked `docs/todo/v17-scaleup-spec.md`. |

---

## Stage Progress Tracker

| Stage | Status | Outcome / Artifact | Commit |
| --- | --- | --- | --- |
| **Stage 0** | **DONE** | `docs/todo/v17-m4-yoink-goal.md` + `docs/todo/README.md` | `09ae661` |
| **Stage 1** | **DONE** | **`1A-norm` (`1.3638` 512KB, `resample -0.248`, `recall500 +1.759`) carried to Stage 2; `1B-skvmqa` (`6.0x` KV, `recall500 +0.702`) held for Stage 3** ([`v17-norm-skvmqa`](../../../benchmarks/v17-norm-skvmqa/README.md)) | `4aa485d` |
| **Stage 2** | **DONE** | **`2B-moe-perpass` (`1.3362` 512KB / `1.3011` trainer, `resample −0.315`, zero dead experts `min_load 0.018..0.037`) beats `2A-shared` (`1.3644`)** ([`v17-looped-moe`](../../../benchmarks/v17-looped-moe/README.md)) | `671eaa7` |
| **Stage 3** | **DONE** | **2K→8K extension works (`3A` Dense `1.3143` @ 158 KB/s; `3B` MSA2 Sparse `<17%` density matches within `+0.0015` bpb on 256KB `1.2854` vs `1.2839`; Flash dense SDPA wins through `M=16384`)** ([`v17-msa2-sparse`](../../../benchmarks/v17-msa2-sparse/README.md)) | `cefe282` |
| **Stage 4** | **DONE** | **Conservative DPO-v2 improves `qwen4-max` coherence (`+0.500`, `30W/5T/9L`, Gold greedy `58.9%` vs `48.4%`); 1,200-step 3-teacher Mini-MOPD retains prose (`1.1650` FW / `1.1451` EPUB) + Ambient `57.3%` + RPG `77.8%/78.3%` (near `80%` gate, `2K–2.4K` steps for `v17`)** ([`v16-mopd`](../../../benchmarks/v16-mopd/README.md)) | `902ce64` |
| **Stage 5** | **DONE** | **Fixed `moe.py` BF16→FP32 autocast bug (`35.7G` vs `252G` OOM); `v17-cal-lr3e4-b5e3` (`229.42M` / `51.34M` active) beats `v16-cal` on all 4 domains (`1.8945 / 1.8955 / 1.9401 / 2.4056` 64KB; `52.9 KB/s`, `43.1G / 56.72G` RAM); locked `v17-scaleup-spec.md`** ([`v17-cal`](../../../benchmarks/v17-cal/README.md)) | *this commit* |
