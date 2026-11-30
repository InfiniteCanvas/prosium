#!/usr/bin/env bash
# The next full 4 KB run, with the router fixed and the gates armed.
#
# Configuration comes from the fresh-arm comparison (docs/v5-train-plan.md 1q):
#   - the stage-1 router's q and k are tied, so p is read off the input's own adjacent
#     cosine instead of a pair of projections that converge to mutual orthogonality
#   - the inner loop's gate starts non-zero, so the inner blocks get a gradient the
#     zero-init gate denied them (measured gate 0.012 after 600 steps, 0.02 after 50,000)
#   - the chunk-rate anchor, if the gentle-weight arm shows it is stable
#   - the inner layering, from the re-layering arms
#
# The trainer raises a loud !! ALARM line at every eval when the router's p goes flat,
# when a representation collapses, or when the inner stack contributes nothing. Those
# are failures, not observations: the first 4 KB run carried s1cos=0.99 for ~50,000
# steps and that was read as a metric.
#
# Usage:
#   bash experiments/train/launch_v5_fixed_router.sh [target-bytes] [out-dir]
set -euo pipefail

TARGET_BYTES="${1:-10400000000}"
OUT="${2:-runs/v5-gdn-4k-fixed}"
REPO="/home/chaana/repos/prosium"
cd "$REPO"
mkdir -p "$OUT"

INNER_PATTERN="${INNER_PATTERN:-GGGAGGGAGGGA}"
INNER_LAYERS="${INNER_LAYERS:-12}"
GATE_INIT="${GATE_INIT:-0.1}"
ANCHOR_W="${ANCHOR_W:-0.1}"
PRE_BLOCKS="${PRE_BLOCKS:-0}"
POST_BLOCKS="${POST_BLOCKS:-0}"
TIE="${TIE:---router-tie}"

systemd-run --user --unit=prosium-v5-fixed --collect \
  -p WorkingDirectory="$REPO" \
  -p OOMScoreAdjust=0 \
  -p KillSignal=SIGINT \
  -p TimeoutStopSec=900 \
  -p Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -p StandardOutput=append:"$REPO/$OUT/train.log" \
  -p StandardError=append:"$REPO/$OUT/train.log" \
  -- "$REPO/.venv/bin/python" experiments/train/train_v5.py \
    --out "$OUT" \
    --target-bytes "$TARGET_BYTES" \
    --batch-size 4 --grad-accum 8 --block-size 4096 --flex-attention \
    --fineweb-bytes 13750000000 --gutenberg-bytes 13750000000 \
    --mixer-kind gdn --mixer-pattern GGGA \
    --inner-pattern "$INNER_PATTERN" --inner-layers "$INNER_LAYERS" \
    --inner-pre-blocks "$PRE_BLOCKS" --inner-post-blocks "$POST_BLOCKS" \
    --inner-frame-pattern GGGA \
    --window-stage1 4 --layer-scale-init 0.1 --ratio-loss-weight 0.03 \
    --inner-gate-init "$GATE_INIT" \
    --chunk-rate-weight "$ANCHOR_W" --chunk-rate-stages 1 \
    $TIE \
    --lr 2e-4 --warmup-frac 0.10 --decay-frac 0.20 \
    --eval-every 1000 --eval-batches 8 --entity-every 20000 --samples-every 0 \
    --ckpt-every 5000 --ckpt-keep 2 --milestone-every 20000 \
    --log-every 100 --seed 1337

echo "started prosium-v5-fixed; log: $REPO/$OUT/train.log"
echo "config: inner=$INNER_PATTERN x$INNER_LAYERS gate=$GATE_INIT anchor=$ANCHOR_W tie=$TIE"
