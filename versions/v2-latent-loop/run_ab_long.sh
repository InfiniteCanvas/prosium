#!/usr/bin/env bash
# v2, long form: the pair that can actually discriminate.
#
# The 600-step A/B (run_ab.sh) cannot answer the question. In v1's long run the loop was
# still worth -4.12 nats at step 1,000 and only fell to -0.34 at step 2,000, so a 600-step
# arm ends inside the load-bearing phase and both architectures look the same. The decay is
# the signal, and it needs ~2,000 steps to appear.
#
# Two arms only, because the budget matters and v2b (orthogonal write + write norm) is the
# less interesting variant: if the empty state alone does not hold the loop up, keeping v1's
# write constraints will not save it.
#
# Schedule: constant 1.2e-4, matching the regime where v1's loop decayed.
#
# Usage: bash versions/v2-latent-loop/run_ab_long.sh [steps]
set -euo pipefail

STEPS="${1:-2000}"
REPO="/home/chaana/repos/prosium"
cd "$REPO"

COMMON=(
  --d-outer 160 --d-middle 288 --d-inner 480
  --outer-layers 4 --middle-layers 5 --decoder-layers 4
  --inner-layers 12 --inner-pattern GGGAGGGAGGGA
  --inner-pre-blocks 1 --inner-post-blocks 1 --inner-frame-pattern GGGA
  --mixer-kind gdn --mixer-pattern GGGA
  --window-stage1 4 --layer-scale-init 0.1 --ratio-loss-weight 0.03
  --inner-gate-init 1.0 --router-tie --middle-residual-off
  --chunk-rate-weight 0.1 --chunk-rate-stages 1 --stage1-downsample 8.0
  --batch-size 4 --grad-accum 4 --block-size 4096 --flex-attention
  --fineweb-bytes 13750000000 --gutenberg-bytes 13750000000
  --lr 1.2e-4 --warmup-frac 0.02 --decay-frac 0.0
  --eval-every 250 --eval-batches 8 --entity-every 100000 --samples-every 0
  --ckpt-every 1000 --ckpt-keep 1 --milestone-every 100000
  --log-every 100 --seed 1337
)

run_arm() {
  local name="$1"; shift
  local out="runs/v2-ab-long/$name"
  mkdir -p "$out"
  echo "=== $name start $(date --iso-8601=seconds)"
  "$REPO/.venv/bin/python" -u experiments/train/train_v5.py \
    --out "$out" --steps "$STEPS" "${COMMON[@]}" "$@" > "$out/train.log" 2>&1
  echo "=== $name done $(date --iso-8601=seconds)"
}

run_arm v1-baseline --inner-orthogonal-write --inner-write-norm
run_arm v2a-zero    --inner-latent-init zero --inner-input-each-pass