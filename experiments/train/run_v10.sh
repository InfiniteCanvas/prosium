#!/usr/bin/env bash
# v10 (external review §4C/§6): give the chunked path a consumer, then measure.
#
# Common config to every arm - a reference-shaped inner stage with NO loop and NO write
# constraints, so `m = m + gate*blocks(norm(m))` is an ordinary residual stack that starts as
# a clean pass-through:
#
#   --inner-loops 1 --inner-layers 12 --inner-pattern GGGA --inner-gate-init 1.0
#   --inner-pre-blocks 0 --inner-post-blocks 0 --middle-residual-off
#   (and deliberately NOT --inner-orthogonal-write, NOT --inner-write-norm)
#
# The rate anchor is applied to BOTH stages. Without it stage 0 collapses to keep0 = 0 within
# a few steps on prose, stage 1 receives a single vector, and the chunked path does not exist
# to be measured - which is what the first smoke run showed.
#
# Arms, in the review's order:
#   v10-0   control, nothing changed
#   v10-b   auxiliary next-8-bytes loss on the stage-1 output (review §4C.2)
#
# Pass criterion: abl <= -0.02 nats at step 5,000, and not shrinking between 3,000 and 5,000.
set -u
cd /home/chaana/repos/prosium
PY=.venv/bin/python
COMMON="--batch-size 4 --block-size 2048 --grad-accum 4
  --d-outer 160 --d-middle 288 --d-inner 480
  --outer-layers 4 --middle-layers 5 --decoder-layers 4 --inner-layers 12 --inner-loops 1
  --inner-pattern GGGA --inner-gate-init 1.0 --inner-pre-blocks 0 --inner-post-blocks 0
  --middle-residual-off --chunk-rate-weight 0.5 --chunk-rate-stages 0,1
  --mixer-kind gdn --mixer-pattern GGGA --router-tie
  --fineweb-bytes 400000000 --gutenberg-bytes 0
  --steps 5000 --eval-every 500 --log-every 100 --ckpt-every 1000 --abl-bytes 65536"

echo "=== v10-0 control $(date -Is) ==="
$PY -u experiments/train/train_v5.py $COMMON --out runs/v10-0 || exit 1

echo "=== v10-b next-chunk head $(date -Is) ==="
$PY -u experiments/train/train_v5.py $COMMON \
    --next-chunk-head --next-chunk-bytes 8 --next-chunk-weight 0.2 \
    --out runs/v10-b || exit 1

echo "=== both arms done $(date -Is) ==="