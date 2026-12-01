#!/usr/bin/env bash
# Curriculum stage 2: resume from stage 1 onto the mixed corpus.
#
# Stage 1 (stage1.sh) trains on synthetic mathematics alone until held-out synthetic bpb is
# low - it reaches 0.66 by step 227 - and, crucially, its pass curve is no longer flat
# (n1:0.458 -> n4:0.453, where v1's settled checkpoint was flat to 1e-4). This stage asks
# whether that survives contact with language, code and mathematics text.
#
# A small synth quota is kept (1 GB, about 3% of the mixture) for two reasons: it evaluates
# held-out synthetic bpb every time, so catastrophic forgetting of the maths is visible in the
# logs rather than assumed; and it anchors the regime the loop was found to help in. Set
# SYNTH=0 for a pure mixed-corpus stage.
#
# Usage:
#   bash versions/v3-code-math/stage2.sh                    # newest stage-1 checkpoint
#   STEPS=6000 bash versions/v3-code-math/stage2.sh
set -euo pipefail

REPO="/home/chaana/repos/prosium"; cd "$REPO"
STEPS="${1:-6000}"
SYNTH="${SYNTH:-1000000000}"
OUT="runs/v3-curriculum/stage2-mixed"
mkdir -p "$OUT"

RESUME="${RESUME:-$(ls -t runs/v3-curriculum/stage1-synth/ckpt_*.pt 2>/dev/null | head -1)}"
if [ -z "$RESUME" ] || [ ! -f "$RESUME" ]; then
  echo "no stage-1 checkpoint to resume from - run stage1.sh first" >&2
  exit 1
fi
echo "=== stage2 resuming from $RESUME at $(date --iso-8601=seconds)"

"$REPO/.venv/bin/python" -u experiments/train/train_v5.py \
  --out "$OUT" --steps "$STEPS" --resume "$RESUME" \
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
  --code-bytes 6000000000 --math-bytes 4000000000 --synth-bytes "$SYNTH" \
  --lr 2e-4 --warmup-frac 0.02 --decay-frac 0.1 \
  --eval-every 500 --eval-batches 8 --entity-every 2000 --samples-every 0 \
  --ckpt-every 1000 --ckpt-keep 2 --milestone-every 10000 \
  --log-every 100 --seed 1337 > "$OUT/train.log" 2>&1
echo "=== stage2 done $(date --iso-8601=seconds)"