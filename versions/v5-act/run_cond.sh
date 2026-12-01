#!/usr/bin/env bash
# v5: too shallow to finish in one pass, and free to choose how many.
#
# 4 layers per pass, up to 12 passes, each position halting itself, ponder cost on the passes
# used. The first attempt at weight 0.01 spent 11.0 of 12 passes for every position, which is
# R=11 wearing adaptive clothes; the ponder weight is the knob that decides whether halting
# ever pays, so it is the first argument - now a dimensionless fraction of the LM loss,
# lambda: spending the whole loop budget may cost up to lambda * loss.
#
# Usage: bash versions/v5-act/run.sh <ponder> <steps> [outname]
set -euo pipefail
REPO="/home/chaana/repos/prosium"; cd "$REPO"
PONDER="${1:-0.05}"; STEPS="${2:-1500}"; NAME="${3:-p10}"
OUT="runs/v5-act/$NAME"; mkdir -p "$OUT"
echo "=== v5 ponder=$PONDER steps=$STEPS -> $OUT at $(date --iso-8601=seconds)"
"$REPO/.venv/bin/python" -u experiments/train/train_v5.py \
  --out "$OUT" --steps "$STEPS" \
  --d-outer 160 --d-middle 288 --d-inner 480 \
  --outer-layers 4 --middle-layers 5 --decoder-layers 4 \
  --inner-layers 4 --inner-pattern GGGA --inner-loops 12 \
  --inner-act --inner-act-min 1 --inner-act-cond --act-price-min 0.002 --act-price-max 0.05 \
  --inner-pre-blocks 1 --inner-post-blocks 1 --inner-frame-pattern GGGA \
  --mixer-kind gdn --mixer-pattern GGGA \
  --window-stage1 4 --layer-scale-init 0.1 --ratio-loss-weight 0.03 \
  --inner-gate-init 1.0 --router-tie --middle-residual-off \
  --inner-orthogonal-write --inner-write-norm \
  --chunk-rate-weight 0.1 --chunk-rate-stages 1 --stage1-downsample 8.0 \
  --batch-size 4 --grad-accum 4 --block-size 4096 --flex-attention \
  --fineweb-bytes 0 --gutenberg-bytes 0 --synth-bytes 4000000000 \
  --lr 3e-4 --warmup-frac 0.05 --decay-frac 0.1 \
  --eval-every 250 --eval-batches 4 --entity-every 100000 --samples-every 0 \
  --ckpt-every 500 --ckpt-keep 1 --milestone-every 100000 \
  --log-every 100 --seed 1337 > "$OUT/train.log" 2>&1
