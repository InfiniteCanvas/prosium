# `v16` Scale-Up Pretraining Specification (`49.33M` Active + `16.78M` Engram)

> **Status: COMPLETED (2026-12-09)** — Full `0 → 60k → 72k` (`9.44 GB`, `37.08 h`) training finished with `0` NaNs and `0` alarms; see **[`benchmarks/v16/README.md`](../../../benchmarks/v16/README.md)**, **[`benchmarks/samples/v16/ab_samples_bal_minp.html`](../../../benchmarks/samples/v16/ab_samples_bal_minp.html)**, and [`docs/findings.md`](../../findings.md) §33.

Calibrated **2026-12-07** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `121.6 GiB` unified RAM) from Stages 1–3c ([`v16-cal` benchmarks](../../../benchmarks/v16-cal/README.md)). Ready for multi-day WSD pretraining (`0 → 60k → 72k`, `9.44 GB` total).

---

## 1. Locked Architecture (`66,113,744` Total Parameters)

- **Active compute parameters:** **`49,331,344`** (`~1.4%` above `v15a`'s `48,661,632`).
- **Off-compute lookup parameters:** **`16,782,400`** (`_no_weight_decay=True`, 8 prime-modulo suffix n-gram tables totaling `524,450 × 32` rows from `--engram-vocab-size 524288`).
- **Stage 0 (`GA` Hybrid + `E1` Engram):**
  - `--n-stages 1 --d-outer 256 --stage0-encoder-layers 2 --stage0-decoder-layers 2`
  - `--stage0-pattern GA --stage0-window 16 --mixer-kind gdn` (`1×GatedDeltaNet + 1×Attn(w=16)` per encoder/decoder, Stage-2 winner: `1.3970` vs `1.5384` bpb)
  - `--stage0-downsample 4.57 --chunk-rate-weight 0.5 --chunk-rate-stages 0 --ratio-loss-weight 0.03`
  - `--engram-mode stage0 --engram-vocab-size 524288 --engram-head-dim 32 --engram-heads-per-ngram 2 --engram-orders 2,3,4,6 --engram-conv-kernel 4` (Stage-3a winner: `−0.0321` bpb, `+0.25` `recall500`, `16/18` invented re-emission)
- **Inner Loop (`L=5, R=4`, `hc_count=1`):**
  - `--d-inner 896 --inner-layers 5 --inner-loops 4 --inner-pattern A --inner-gate-init 1.0 --inner-write-norm --hc-count 1` (`hc_count=4` rejected in Stage 3b after `+0.0254` bpb regression & recall loss)
  - `--loop-kv-sharing --loop-local-window 8 --flex-attention --flex-kv-sharing --chunk-bucket 128 --ffn-align 128 --no-residual-fp32`

## 2. Verified Runtime, Memory & Wall-Clock Budget (`cal-lr3e4-fixed`)

- **Command requirement:** Use `uv run --no-sync python` (`mamba-ssm` is installed locally in `.venv` outside `uv.lock`) and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Calibrated peak footprint (`bs=32, grad_accum=2`, `131,072` B/step on `45/20/20/15` mix with `cache_limit=24`):**
  - **`max_mem_peak_gb = 27.3 GB`**, **`max_ram_gib = 35.94 GiB`**, `0` `recompile_limit` warnings, `0` NaNs, `0` alarms, `max_grad_norm(>=100) = 0.4595`.
- **Steady throughput & wall-clock projection (`77.4 KB/s` measured):**
  - **Phase 1 (`0 → 60,000` steps, `7.86 GB`):** `~28.2 h`
  - **Phase 2 (`60,000 → 72,000` steps, `1.57 GB`):** `~5.6 h`
  - **Total (`72,000` steps / `9.44 GB`):** `~33.9 h`
- **Disk safety (`/` has `218G` free, `/media/chaana/Data` `82G` free):** `--ckpt-keep 2 --milestone-every 20000` stores at most ~4–5 checkpoints (`< 5 GB` under `runs/v16-phase1` & `runs/v16-cool`).

## 3. Launch Commands (`tmux` Sequential Phase 1 → Phase 2)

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
  --engram-mode stage0 --engram-vocab-size 524288 --engram-head-dim 32
  --engram-heads-per-ngram 2 --engram-orders 2,3,4,6 --engram-conv-kernel 4
  --hc-count 1
)

CORPUS_ARGS=(
  --fineweb-bytes 11500000000 --gutenberg-bytes 0
  --code-bytes 6000000000 --math-bytes 4000000000
  --epub-npy data/processed/v5cache/ln_epub_train.npy
  --epub-eval-npy data/processed/v5cache/ln_epub_eval.npy
)

# Phase 1: 0 -> 60,000 steps (7.86 GB, ~28.2 h)
# Warmup 5% (3,000 steps) -> constant 3e-4 on 45% FineWeb / 20% LN-EPUB / 20% Code / 15% Math
uv run --no-sync python experiments/train/train_v5.py \
  --out runs/v16-phase1 \
  "${MODEL_ARGS[@]}" "${CORPUS_ARGS[@]}" \
  --source-weights fineweb=0.45,epub=0.20,code=0.20,math=0.15 \
  --steps 60000 --batch-size 32 --grad-accum 2 --block-size 2048 \
  --lr 3e-4 --lr-mults 3.0,1.7,0.9 --warmup-frac 0.05 --decay-frac 0.0 \
  --eval-every 2000 --eval-batches 10 --log-every 100 \
  --ckpt-every 2000 --ckpt-keep 2 --milestone-every 20000 \
  --samples-every 0 --entity-every 0 --abl-bytes 65536 --seed 1337 \
  --compile --compile-scope inner

# Phase 2: 60,000 -> 72,000 WSD cooldown (1.57 GB, ~5.6 h)
# Note: verify exact --resume + --steps semantics (v15a-cm ran 48k->72k by setting --steps 72000)
uv run --no-sync python experiments/train/train_v5.py \
  --out runs/v16-cool --resume runs/v16-phase1/ckpt_0060000.pt \
  "${MODEL_ARGS[@]}" "${CORPUS_ARGS[@]}" \
  --source-weights fineweb=0.45,epub=0.35,code=0.10,math=0.10 \
  --steps 72000 --batch-size 32 --grad-accum 2 --block-size 2048 \
  --lr 3e-4 --lr-mults 3.0,1.7,0.9 --warmup-frac 0.0 --decay-frac 0.1667 \
  --eval-every 2000 --eval-batches 10 --log-every 100 \
  --ckpt-every 2000 --ckpt-keep 2 --milestone-every 72000 \
  --samples-every 0 --entity-every 0 --abl-bytes 65536 --seed 1337 \
  --compile --compile-scope inner
```

*(Cooldown `decay_frac = 0.1667` on `72,000` steps decays linearly over the final `12,000` steps `60,000 → 72,000` from `3e-4` to `0`, matching `v15a-cm`.)*

## 4. Pre-Registered Post-Run Evaluation Gates (vs. `v15a-cm-72k`)

Compare `runs/v16-cool/ckpt_0072000.pt` against `v15a-cm-72k` ([`benchmarks/v15a-cm/README.md`](../../../benchmarks/v15a-cm/README.md)):

1. **64 KB Cross-Domain `probe_abl.py`:** Beat `v15a-cm-72k` (`FineWeb 1.1990`, `LN-EPUB 1.1748`, `Code 0.7802`, `Math 1.1229`) with `past_uniform_floor == False` everywhere.
2. **Loop Utility & Bounded Pass Norms:** `n4 − n1 <= −0.80` nats (`R=4` still significant `z <= −10`), `resample <= −0.80` nats, `gshare >= 35%`, bounded `probe_pass_norms` (`step_rms ~ 0.6..1.7`).
3. **Entity Consolidation & Recall (`probe_v13_diag.py --entity-only`):** Improve over `v15a-cm-72k` (`word0/name0 = 1.000/1.000`, `recall500 = +2.192` FineWeb / `+2.261` LN-EPUB, `invented re-emission = 7/18`).
4. **Prose Coherence (`sample_panel.py`, `bal_minp`, 400 B):** Qualitative & `distinct-2 / rep-3` comparison vs `v15a-cm-72k` (`benchmarks/samples/v15a-cm/ab_samples_bal_minp.html`).
