#!/usr/bin/env bash
# v4: same total loop work, but too shallow per pass to do the job in one.
#
# Stage 1 established the fact this version attacks: on synthetic mathematics, where the
# answers are exact and every generator's output is sympy-verified, the pass curve was
# n1:0.458 -> n4:0.453 at step 227 and dead flat by step 499 (n1:0.339 == n4:0.339). Four
# passes of a 12-layer stack were interchangeable with one. So one pass already computes what
# four compute - the loop is not redundant by accident, it is compressible.
#
# v4 tests that directly. Total loop work is held constant at 48 layer-applications, but the
# stack per pass shrinks from 12 layers (GGGAGGGAGGGA, 4 passes) to 4 layers (GGGA, 12
# passes). One pass is now a single GGGA block, which cannot plausibly compute what four
# passes of a 12-layer stack can, so if the model still uses the loop the pass curve should
# separate.
#
# Known confound, stated rather than hidden: the inner net's parameter count falls with the
# layer count (12 shared layers vs 4), so this is equal *compute* and not equal *parameters*.
# If v4 separates, the next step is to widen d_inner to restore parity and confirm.
#
# Usage: bash versions/v4-shallow-loop/run.sh deep|shallow [steps]
set -euo pipefail
REPO="/home/chaana/repos/prosium"; cd "$REPO"
WHICH="${1:-shallow}"
STEPS="${2:-1500}"

case "$WHICH" in
  deep)    LAYERS=12; PATTERN="GGGAGGGAGGGA"; LOOPS=4 ;;
  shallow) LAYERS=4;  PATTERN="GGGA";         LOOPS=12 ;;
  *) echo "usage: $0 deep|shallow [steps]" >&2; exit 2 ;;
esac

OUT="runs/v4-shallow-loop/$WHICH"; mkdir -p "$OUT"
echo "=== v4 $WHICH: $LAYERS layers x $LOOPS passes = $((LAYERS*LOOPS)) applications"
"$REPO/.venv/bin/python" -u experiments/train/train_v5.py \
  --out "$OUT" --steps "$STEPS" \
  --d-outer 160 --d-middle 288 --d-inner 480 \
  --outer-layers 4 --middle-layers 5 --decoder-layers 4 \
  --inner-layers "$LAYERS" --inner-pattern "$PATTERN" --inner-loops "$LOOPS" \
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
  --ckpt-every 500 --ckpt-keep 1 --milestone-every 100000 \
  --log-every 100 --seed 1337 > "$OUT/train.log" 2>&1
echo "=== v4 $WHICH done"
