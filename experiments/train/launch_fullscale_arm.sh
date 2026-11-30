#!/usr/bin/env bash
# Full-scale validation of the winning search configuration.
#
# Same protocol as the f-arms (runs/v5-arms/f0..f2): fresh 4 KB run, 107.6M params,
# 600 steps, batch 4 x accum 8, lr 2e-4, same seed and data order. The small-scale
# search ranks configurations; this checks that the ranking survives at full scale.
#
# Usage:
#   INNER_PATTERN=GGGAGGGAGGGA INNER_LAYERS=8 GATE_INIT=0.5 ANCHOR_W=0 \
#     PRE_BLOCKS=0 POST_BLOCKS=0 bash experiments/train/launch_fullscale_arm.sh f2-tied-gate
set -euo pipefail

NAME="${1:?usage: launch_fullscale_arm.sh <arm-name>}"
STEPS="${STEPS:-600}"
REPO="/home/chaana/repos/prosium"
cd "$REPO"
OUT="runs/v5-arms/$NAME"
mkdir -p "$OUT"

INNER_PATTERN="${INNER_PATTERN:-GGGAGGGAGGGA}"
INNER_LAYERS="${INNER_LAYERS:-8}"
GATE_INIT="${GATE_INIT:-0.5}"
ANCHOR_W="${ANCHOR_W:-0.0}"
PRE_BLOCKS="${PRE_BLOCKS:-0}"
POST_BLOCKS="${POST_BLOCKS:-0}"
TIE="${TIE:---router-tie}"

echo "=== arm $NAME starting $(date --iso-8601=seconds)" | tee -a "$OUT/train.log"
"$REPO/.venv/bin/python" experiments/train/train_v5.py \
  --out "$OUT" \
  --steps "$STEPS" \
  --batch-size 4 --grad-accum 8 --block-size 4096 --flex-attention \
  --fineweb-bytes 13750000000 --gutenberg-bytes 13750000000 \
  --mixer-kind gdn --mixer-pattern GGGA \
  --inner-pattern "$INNER_PATTERN" --inner-layers "$INNER_LAYERS" \
  --inner-pre-blocks "$PRE_BLOCKS" --inner-post-blocks "$POST_BLOCKS" \
  --inner-frame-pattern GGGA \
  --window-stage1 4 --layer-scale-init 0.1 --ratio-loss-weight 0.03 \
  --inner-gate-init "$GATE_INIT" \
  ${MIDDLE_RESIDUAL_RANK:+--middle-residual-rank "$MIDDLE_RESIDUAL_RANK"} \
  ${MIDDLE_RESIDUAL_OFF:+--middle-residual-off} \
  ${INNER_ORTHOGONAL_WRITE:+--inner-orthogonal-write} \
  ${INNER_WRITE_NORM:+--inner-write-norm} \
  --chunk-rate-weight "$ANCHOR_W" --chunk-rate-stages 1 \
  $TIE \
  --lr 2e-4 --warmup-frac 0.10 --decay-frac 0.0 \
  --eval-every 100 --eval-batches 8 --entity-every 100000 --samples-every 0 \
  --ckpt-every "$STEPS" --ckpt-keep 1 --milestone-every 100000 \
  --log-every 50 --seed 1337 >> "$OUT/train.log" 2>&1
echo "=== arm $NAME done $(date --iso-8601=seconds)" | tee -a "$OUT/train.log"
