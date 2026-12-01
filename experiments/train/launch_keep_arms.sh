#!/usr/bin/env bash
# Does a gentler stage-1 keep rate make the loop load-bearing?
#
# The loop is decorative in the 156.6M run (clean gate-zero ablation ~0 from step 5,000)
# and consumes 23% of the compute. One explanation is starvation: stage 1 compresses
# 896 stage-0 chunks to 112, and 112 tokens is too few for a 12-layer loop to do more
# than pass through. This pair varies exactly that and nothing else.
#
# The two arms mirror the long run's structural configuration scaled to 39M
# (runs/v5-long-orth): 12 inner layers as three GGGA cycles, 1+1 framing blocks, gate 1.0,
# tied middle router, middle residual off, orthogonal write + write norm.
#
# Why the slow warmup: a 600-step arm with --warmup-frac 0.10 reaches full lr at step 60
# and is not a valid instrument for load-bearing questions (docs/v5-train-plan.md 1af -
# the same architecture reads -0.0007 on such an arm and -2.96 in the long run). Both arms
# here spend half the run warming up, matching the long run's shape, and they share the
# schedule so the returned comparison is fair even if neither is a full replica.
#
# Usage: bash experiments/train/launch_keep_arms.sh [steps]
set -euo pipefail

STEPS="${1:-2500}"
REPO="/home/chaana/repos/prosium"
cd "$REPO"
export PATH="$HOME/.local/bin:$PATH"

run_arm() {
  local name="$1"; shift
  local out="runs/v5-keep/$name"
  mkdir -p "$out"
  echo "=== $name starting $(date --iso-8601=seconds)" | tee -a "$out/train.log"
  "$REPO/.venv/bin/python" -u experiments/train/train_v5.py \
    --out "$out" --steps "$STEPS" \
    --d-outer 160 --d-middle 288 --d-inner 480 \
    --outer-layers 4 --middle-layers 5 --decoder-layers 4 \
    --inner-layers 12 --inner-pattern GGGAGGGAGGGA \
    --inner-pre-blocks 1 --inner-post-blocks 1 --inner-frame-pattern GGGA \
    --mixer-kind gdn --mixer-pattern GGGA \
    --window-stage1 4 --layer-scale-init 0.1 --ratio-loss-weight 0.03 \
    --inner-gate-init 1.0 --router-tie \
    --middle-residual-off --inner-orthogonal-write --inner-write-norm \
    --chunk-rate-weight 0.1 --chunk-rate-stages 1 \
    --batch-size 4 --grad-accum 4 --block-size 4096 --flex-attention \
    --fineweb-bytes 13750000000 --gutenberg-bytes 13750000000 \
    --lr 2e-4 --warmup-frac 0.5 --decay-frac 0.0 \
    --eval-every 250 --eval-batches 8 --entity-every 100000 --samples-every 0 \
    --ckpt-every 100000 --ckpt-keep 0 --milestone-every 100000 \
    --log-every 50 --seed 1337 "$@" >> "$out/train.log" 2>&1
  echo "=== $name done $(date --iso-8601=seconds)" | tee -a "$out/train.log"
}

run_arm keep8                                   # 112 inner tokens (the long run's ratio)
run_arm keep2 --stage1-downsample 2.0           # 448 inner tokens