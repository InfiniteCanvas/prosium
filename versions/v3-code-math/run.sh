#!/usr/bin/env bash
# v3: does the loop earn its depth once the data needs thought?
#
# The user's suggestion. Both cheap probes came back negative - the pass curve is flat on
# held-out code and maths, and flat on synthetic arithmetic where the number of sequential
# operations is known - but both asked a model that had never learned any code to use it.
# Only a training run can settle it.
#
# The loop is v1's, not v2's: v1 held the larger clean ablation (-1.13 to -1.74 against
# v2a's -0.34 to -0.68 at matched steps), so it is the one with something to lose by being
# decorative.
#
# The mixture is set by byte quota (data_v5.MixedCorpus weights sources by requested size),
# roughly 35/35/18/12 FineWeb/Gutenberg/code/maths.
#
# Usage: bash versions/v3-code-math/run.sh [steps]
set -euo pipefail

STEPS="${1:-2000}"
REPO="/home/chaana/repos/prosium"
cd "$REPO"

OUT="runs/v3-code-math/v3-code"
mkdir -p "$OUT"
echo "=== v3 start $(date --iso-8601=seconds)"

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
  --fineweb-bytes 11500000000 --gutenberg-bytes 11500000000 \
  --code-bytes 6000000000 --math-bytes 4000000000 \
  --lr 1.2e-4 --warmup-frac 0.02 --decay-frac 0.0 \
  --eval-every 250 --eval-batches 8 --entity-every 100000 --samples-every 0 \
  --ckpt-every 1000 --ckpt-keep 1 --milestone-every 100000 \
  --log-every 100 --seed 1337 > "$OUT/train.log" 2>&1
echo "=== v3 done $(date --iso-8601=seconds)"