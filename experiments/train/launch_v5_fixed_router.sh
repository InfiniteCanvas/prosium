#!/usr/bin/env bash
# The next full 4 KB run, with the router fixed and the gates armed.
#
# Configuration (docs/v5-train-plan.md 1q, 1s, 1t; chosen 2026-11-30):
#   - the stage-1 router's q and k are tied, so p is read off the input's own adjacent
#     cosine instead of a pair of projections that converge to mutual orthogonality
#   - the inner loop's gate starts at 1.0, not 0: the zero-init gate multiplied the inner
#     blocks' gradient by itself, so they never learned. The search puts gate 0 at
#     2.1733 bpb and gate 1.0 at 2.0684, monotone across 0.05/0.1/0.2/0.5/1.0.
#   - the inner net is 12 layers as 3x GGGA (GGGAGGGAGGGA), R=4, 157.8M params.
#     Depth 12 was the search's best arm (2.0464) and takes inner cos to -0.406, i.e. the
#     loop rewrites the stream instead of carrying it.
#   - 1 pre and 1 post block (user decision 2026-11-30): Inkling-2-Mini's shape, one
#     GGGA block either side of the loop, +18.1M. 4+4 was tested and does not stack with
#     depth 12 (2.0595 against 2.0464), so the cheap form is used.
#   - MIDDLE_RESIDUAL_RANK / MIDDLE_RESIDUAL_OFF control the stage-1 residual, which the
#     600-step diagnostic found is what lets the inner net stay decorative.
#   - the chunk-rate anchor at the gentle 0.1, the search's second-best arm (2.0531) with
#     the most stable keep rate.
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
GATE_INIT="${GATE_INIT:-1.0}"
MIDDLE_RESIDUAL_OFF="${MIDDLE_RESIDUAL_OFF:-1}"
INNER_ORTHOGONAL_WRITE="${INNER_ORTHOGONAL_WRITE:-1}"
INNER_WRITE_NORM="${INNER_WRITE_NORM:-1}"
ANCHOR_W="${ANCHOR_W:-0.1}"
PRE_BLOCKS="${PRE_BLOCKS:-1}"
POST_BLOCKS="${POST_BLOCKS:-1}"
TIE="${TIE:---router-tie}"

systemd-run --user --unit=prosium-v5-fixed --collect \
  -p WorkingDirectory="$REPO" \
  -p OOMScoreAdjust=0 \
  -p KillSignal=SIGINT \
  -p TimeoutStopSec=900 \
  -p Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -p StandardOutput=append:"$REPO/$OUT/train.log" \
  -p StandardError=append:"$REPO/$OUT/train.log" \
  -- "$REPO/.venv/bin/python" -u experiments/train/train_v5.py \
    --out "$OUT" \
    ${RESUME:+--resume "$RESUME"} \
    --target-bytes "$TARGET_BYTES" \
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
    --lr 2e-4 --warmup-frac 0.10 --decay-frac 0.20 \
    --eval-every 1000 --eval-batches 8 --entity-every 20000 --samples-every 0 \
    --ckpt-every 5000 --ckpt-keep 2 --milestone-every 20000 \
    --log-every 100 --seed 1337

echo "started prosium-v5-fixed; log: $REPO/$OUT/train.log"
echo "config: inner=$INNER_PATTERN x$INNER_LAYERS gate=$GATE_INIT anchor=$ANCHOR_W tie=$TIE"
