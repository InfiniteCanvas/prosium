#!/usr/bin/env bash
# v6: the bigger architecture, the Inkling sandwich, and a stop counter that rides the loop.
#
# From the user: the stop parameter ships WITH the loop as a scalar that enters at the loop
# input as 0 and is finished at 1; restore the [GGGA][loop][GGGA] pre/post framing; and go
# back up to the big model, because small-scale work stopped paying off.
#
# The counter is why this might work where the halting head did not: a free halting logit had
# std 0.00 and halted at the minimum for every position, so it was R=1 in disguise. The
# counter must climb 0 -> 1 and shows a real distribution (mean 4.56, std 0.76 at init).
set -euo pipefail
cd /home/chaana/repos/prosium
STEPS="${1:-10000}"
OUT="runs/v6-scalar-stop/big"; mkdir -p "$OUT"
echo "=== v6 big at $(date --iso-8601=seconds)"
.venv/bin/python -u experiments/train/train_v5.py \
  --out "$OUT" --steps "$STEPS" \
  --d-outer 256 --d-middle 448 --d-inner 768 \
  --outer-layers 4 --middle-layers 6 --decoder-layers 4 \
  --inner-layers 12 --inner-pattern GGGAGGGAGGGA --inner-loops 8 \
  --inner-stop-scalar --inner-stop-global --inner-stop-argmax --act-poll-temp 0.5 --inner-act-min 1 --act-ponder-lambda 0.05 \
  --inner-pre-blocks 1 --inner-post-blocks 1 --inner-frame-pattern GGGA \
  --mixer-kind gdn --mixer-pattern GGGA --window-stage1 4 --layer-scale-init 0.1 \
  --ratio-loss-weight 0.03 --inner-gate-init 1.0 --router-tie --middle-residual-off \
  --inner-orthogonal-write --inner-write-norm --chunk-rate-weight 0.1 --chunk-rate-stages 1 \
  --stage1-downsample 8.0 --batch-size 4 --grad-accum 8 --block-size 4096 --flex-attention \
  --fineweb-bytes 11500000000 --gutenberg-bytes 11500000000 \
  --code-bytes 6000000000 --math-bytes 4000000000 --synth-bytes 2000000000 \
  --lr 2e-4 --warmup-frac 0.1 --decay-frac 0.2 \
  --eval-every 500 --eval-batches 8 --entity-every 2000 --samples-every 0 \
  --ckpt-every 1000 --ckpt-keep 2 --milestone-every 20000 \
  --log-every 100 --seed 1337 > "$OUT/train.log" 2>&1
