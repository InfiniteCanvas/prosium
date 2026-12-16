# `v17` Scale-Up Pretraining Specification (`51.34M` Active / `229.42M` Total)

> **Status: READY FOR LAUNCH** — Calibrated **2026-12-13** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `121.6 GiB` unified RAM) from the MiniMax M4 → Prosium `v17` yoink campaign ([Stages 1–5](../archive/goals/v17-m4-yoink-goal.md), [`v17-cal` benchmarks](../../benchmarks/v17-cal/README.md), [`docs/findings.md`](../findings.md) §37–§41).

---

## 1. Locked Architecture (`229,418,000` Total Parameters)

- **Active compute parameters per token:** **`51,339,280`** (`+4.1%` over `v16`'s `49,331,344`).
- **Off-compute lookup parameters (`ByteEngram`):** **`33,571,840`** (`_no_weight_decay=True`, 8 prime-modulo suffix n-gram tables `(2,3,4,6)` × `2` heads, `1,049,120 × 32` rows via `--engram-vocab-size 1048576`).
- **MoE capacity (`FineGrainedMoEFFN`, `per_pass`):** **`165,150,720`** routed weights across `L=5` layers × `16` SwiGLU experts (`H=768`, `top_k=2` active = `20,643,840`/token) + **`10,321,920`** shared FFN + **`286,720`** per-pass routers (`5 × 4 × 896 × 16`), with aux-loss-free bias balancing (`--moe-bias-lr 5e-3` in Phase 1, `z_loss=1e-4`).
- **Stage 0 (`GA` Hybrid + `E1` Engram):**
  - `--n-stages 1 --d-outer 256 --stage0-encoder-layers 2 --stage0-decoder-layers 2`
  - `--stage0-pattern GA --stage0-window 16 --mixer-kind gdn --stage0-downsample 4.57`
  - `--chunk-rate-weight 0.5 --chunk-rate-stages 0 --ratio-loss-weight 0.03`
  - `--engram-mode stage0 --engram-vocab-size 1048576 --engram-head-dim 32 --engram-heads-per-ngram 2 --engram-orders 2,3,4,6 --engram-conv-kernel 4`
- **Inner Loop (`L=5, R=4`, `hc_count=1`):**
  - `--d-inner 896 --inner-layers 5 --inner-loops 4 --inner-pattern A --inner-gate-init 1.0 --inner-write-norm --hc-count 1`
  - `--zero-centered-norm --qk-norm --qk-norm-wd` (Stage-1 winner)
  - `--moe-experts 16 --moe-top-k 2 --moe-shared-experts 1 --moe-expert-hidden 768 --moe-router-mode per_pass` (Stage-2 winner)
  - `--loop-kv-sharing --loop-local-window 8 --flex-attention --flex-kv-sharing --chunk-bucket 128 --ffn-align 128 --no-residual-fp32` (Dense MHA + Flash/FlexAttention; Stage-3 verified `3×` faster than gathered `sparse_msa2` up to `M=16,384`)

## 2. Verified Runtime, Memory & Wall-Clock Budget (`v17-cal-lr3e4-b5e3`)

- **Command requirement:** Use `uv run --no-sync python` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Run `bash tools/collect/check_mount.sh` before starting.
- **Calibrated peak footprint (`bs=32, grad_accum=2`, `131,072` B/step on `45/20/20/15` mix, `cache_limit=64`):**
  - **`max_mem_peak_gb = 43.1 GB`**, **`max_host_ram_gib = 56.72 GiB`**, `0` `recompile_limit` warnings, `0` NaNs, `0` alarms, `max_grad_norm(>=100) = 0.3204`.
- **Steady throughput & wall-clock projection (`52.9 KB/s` measured):**
  - **Phase 1 (`0 → 60,000` steps, `7.86 GB`, `2048 B`):** `~41.3 h`
  - **Phase 2 (`60,000 → 72,000` WSD cooldown, `1.57 GB`, `2048 B`):** `~8.3 h`
  - **Phase 3 (`72,000 → +2,000` progressive `2K → 8K` extension, `~0.26 GB`, `8192 B`):** `~1.5–2.0 h`
  - **Total:** `~51.1–51.6 h` (`~2.15` days)
- **Disk safety:** Each `ckpt_*.pt` is `~2.3 GB`. Using `--ckpt-keep 2 --milestone-every 20000` keeps `<= 4` checkpoints (`~9–11 GB`) under `runs/v17-phase1`, `runs/v17-cool`, and `runs/v17-8k`. Check `df -h .` before launch.

## 3. Sequential Launch Commands (`tmux`, Phase 1 → Phase 2 → Phase 3)

The 5-source mix (`35/10/20/20/15` in Phase 1 → `30/15/35/10/10` in Phase 2/3) ups both LN-EPUB and Gutenberg during cooldown for richer narrative and archaic/period NPC register.

```bash
cd /home/chaana/repos/prosium
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash tools/collect/check_mount.sh

MODEL_ARGS=(
  --n-stages 1 --d-outer 256 --d-inner 896
  --stage0-encoder-layers 2 --stage0-decoder-layers 2
  --stage0-pattern GA --stage0-window 16 --mixer-kind gdn
  --inner-layers 5 --inner-loops 4 --inner-pattern A
  --inner-gate-init 1.0 --inner-write-norm
  --loop-kv-sharing --loop-local-window 8 --flex-attention --flex-kv-sharing
  --chunk-bucket 128 --ffn-align 128 --no-residual-fp32
  --chunk-rate-weight 0.5 --chunk-rate-stages 0 --ratio-loss-weight 0.03
  --stage0-downsample 4.57
  --engram-mode stage0 --engram-vocab-size 1048576 --engram-head-dim 32
  --engram-heads-per-ngram 2 --engram-orders 2,3,4,6 --engram-conv-kernel 4
  --hc-count 1 --zero-centered-norm --qk-norm --qk-norm-wd
  --moe-experts 16 --moe-top-k 2 --moe-shared-experts 1
  --moe-expert-hidden 768 --moe-router-mode per_pass
)

CORPUS_ARGS=(
  --fineweb-bytes 11500000000 --gutenberg-bytes 11500000000
  --code-bytes 6000000000 --math-bytes 4000000000
  --epub-npy data/processed/v5cache/ln_epub_train.npy
  --epub-eval-npy data/processed/v5cache/ln_epub_eval.npy
)

# Phase 1: 0 -> 60,000 steps (2K context, 7.86 GB, ~41.3 h)
uv run --no-sync python experiments/train/train_v5.py \
  --out runs/v17-phase1 \
  "${MODEL_ARGS[@]}" "${CORPUS_ARGS[@]}" \
  --moe-bias-lr 5e-3 \
  --source-weights fineweb=0.35,gutenberg=0.10,epub=0.20,code=0.20,math=0.15 \
  --steps 60000 --batch-size 32 --grad-accum 2 --block-size 2048 \
  --lr 3e-4 --lr-mults 3.0,1.7,0.9 --warmup-frac 0.05 --decay-frac 0.0 \
  --eval-every 2000 --eval-batches 10 --log-every 100 \
  --ckpt-every 2000 --ckpt-keep 2 --milestone-every 20000 \
  --samples-every 0 --entity-every 0 --abl-bytes 65536 --seed 1337 \
  --compile --compile-scope inner

# Phase 2: 60,000 -> 72,000 WSD cooldown (2K context, 1.57 GB, ~8.3 h)
uv run --no-sync python experiments/train/train_v5.py \
  --out runs/v17-cool --resume runs/v17-phase1/ckpt_0060000.pt \
  "${MODEL_ARGS[@]}" "${CORPUS_ARGS[@]}" \
  --moe-bias-lr 1e-3 \
  --source-weights fineweb=0.30,gutenberg=0.15,epub=0.35,code=0.10,math=0.10 \
  --steps 72000 --batch-size 32 --grad-accum 2 --block-size 2048 \
  --lr 3e-4 --lr-mults 3.0,1.7,0.9 --warmup-frac 0.0 --decay-frac 0.1667 \
  --eval-every 2000 --eval-batches 10 --log-every 100 \
  --ckpt-every 2000 --ckpt-keep 2 --milestone-every 72000 \
  --samples-every 0 --entity-every 0 --abl-bytes 65536 --seed 1337 \
  --compile --compile-scope inner

# Phase 3: +2,000 steps progressive 2K -> 8K Dense context extension (~0.26 GB, ~1.5-2.0 h)
uv run --no-sync python experiments/train/train_v5.py \
  --out runs/v17-8k --init-from runs/v17-cool/ckpt_0072000.pt \
  "${MODEL_ARGS[@]}" "${CORPUS_ARGS[@]}" \
  --moe-bias-lr 0.0 \
  --source-weights fineweb=0.30,gutenberg=0.15,epub=0.35,code=0.10,math=0.10 \
  --steps 2000 --batch-size 8 --grad-accum 8 --block-size 8192 \
  --lr 1e-4 --lr-mults 1.0,1.0,1.0 --warmup-frac 0.1 --decay-frac 0.5 \
  --eval-every 500 --eval-batches 10 --log-every 50 \
  --ckpt-every 500 --ckpt-keep 2 --milestone-every 2000 \
  --samples-every 0 --entity-every 0 --abl-bytes 65536 --seed 1337 \
  --compile --compile-scope inner
```

## 4. Pre-Registered Mid-Run & Post-Run Evaluation Gates (vs. `v16-72k`)

1. **Mid-Run MoE Specialization Gate (`step 10,000` & `step 20,000`):** Run `moe_routing_stats(m, x_bytes)` on `32 KB` FineWeb eval; require `0` dead experts across all 20 `(block, pass)` slots (`min_load > 0.01`) once deeper-layer representations diversify beyond the step-500 `token_cos_to_mean = 1.000` initialization transient. *(If any block/pass stays below `0.005` at step `10,000`, inspect router load histograms before step `20,000`.)*
2. **64 KB Cross-Domain `probe_abl.py` (`v17-cool` vs `v16-72k` [`benchmarks/v16/README.md`](../../benchmarks/v16/README.md)):** Beat `v16-72k` (`FineWeb 1.1416`, `LN-EPUB 1.1211`, `Code 0.7020`, `Math 1.0189`) with `past_uniform_floor == False` everywhere.
3. **Loop Utility & Bounded Pass Norms:** `resample <= -0.80` nats, `n4 - n1` statistically strong (`z <= -10`), `gshare >= 35%`, bounded `step_rms`.
4. **Long-Context `8K` Gate (`runs/v17-8k/ckpt_0002000.pt`):** `256 KB (32 × 8192 B)` bpb preserves `0..2K`, holds `2K..8K` cleanly, and lifts entity recall at `500 / 1000 / 2000 / 4000 B` over `v17-cool`.
5. **Recommended `v17` Post-Training Pipeline (Stage 4 verified):** Run `sft_rpg.py` and `sft_ambient.py`, apply conservative on-policy `dpo_ambient.py` (`--steps 60 --lr 4e-6 --beta 0.5 --rpo-alpha 0.25 --replay-frac 0.25 --no-flex`), and consolidate into one deployment checkpoint with `2,000–2,400` steps of 3-teacher Mini-MOPD (`mopd_v16.py --steps 2400 --lr 5e-5`).
