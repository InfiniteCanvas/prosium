#!/usr/bin/env bash
# Curriculum stage 1: synthetic mathematics only, generated on the fly.
set -euo pipefail
REPO="/home/chaana/repos/prosium"; cd "$REPO"
STEPS="${1:-2500}"
OUT="runs/v3-curriculum/stage1-synth"; mkdir -p "$OUT"
"$REPO/.venv/bin/python" -u experiments/train/train_v5.py \
  --out "$OUT" --steps "$STEPS" \
  --d-outer 160 --d-middle 288 --d-inner 480 \
  --outer-layers 4 --middle-layers 5 --decoder-layers 4 \
  --inner-layers 12 --inner-pattern GGGAGGGAGGGA \
  --inner-pre-blocks 1 --inner-post-blocks 1 --inner-frame-pattern GGGA \
  --mixer-kind gdn --mixer-pattern GGGA \
  --window-stage1 4 --layer-scale-init 0.1 --ratio-loss-weight 0.03 \
  --inner-gate-init 1.0 --router-tie --middle-residual-off \
  --inner-orthogonal-write --inner-write-norm \
  --chunk-rate-weight 0.1 --chunk-rate-stages 1 --stage1-downsample 8.0 \
  --batch-size 4 --grad-accum 4 --block-size 4096 --flex-attention \
  --fineweb-bytes 0 --gutenberg-bytes 0 --synth-bytes 4000000000 \
  --lr 3e-4 --warmup-frac 0.05 --decay-frac 0.1 \
  --eval-every 250 --eval-batches 8 --entity-every 100000 --samples-every 0 \
  --ckpt-every 500 --ckpt-keep 2 --milestone-every 100000 \
  --log-every 100 --seed 1337 > "$OUT/train.log" 2>&1
