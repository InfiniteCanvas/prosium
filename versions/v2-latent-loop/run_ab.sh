#!/usr/bin/env bash
# v2 A/B: does forcing the loop to BUILD the representation make its blocks matter?
#
# v1's failure (versions/v1-two-stage-pass-through): the loop's state started as its own
# input, so its output was passthrough-dominated, the blocks wrote small corrections the
# decoder could ignore, and their gradient share sat at 0.1-0.2% of stage 0's from step
# 5,000 onward. Five mechanical fixes did not change that.
#
# v2 changes the one thing all five fixes left alone - where the loop's state comes from:
#
#   v1   m = pad(z)                      the loop starts at its answer
#   v2   m = 0, and the input is projected into every pass's read
#                                        the loop must construct the representation
#
# Three arms, identical except for that, all at 58.6M with the same schedule. A constant
# learning rate of 1.2e-4 approximates the regime where v1's loop decayed (the long run sat
# at 8.6e-5 around step 3,000), which matters because a fast-warmup arm is not a valid
# instrument for load-bearing questions.
#
# Report for each: held-out bpb, the clean gate-zero loop ablation, and the gradient share.
# The decisive one is the loop ablation: if v2 is right it is large and stays large, because
# removing the passes removes the only route from the input to the output.
#
# Usage: bash versions/v2-latent-loop/run_ab.sh [steps]
set -euo pipefail

STEPS="${1:-1000}"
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
  --lr 1.2e-4 --warmup-frac 0.05 --decay-frac 0.0
  --eval-every 200 --eval-batches 8 --entity-every 100000 --samples-every 0
  --ckpt-every 100000 --ckpt-keep 0 --milestone-every 100000
  --log-every 100 --seed 1337
)

run_arm() {
  local name="$1"; shift
  local out="runs/v2-ab/$name"
  mkdir -p "$out"
  echo "=== $name start $(date --iso-8601=seconds)"
  "$REPO/.venv/bin/python" -u experiments/train/train_v5.py \
    --out "$out" --steps "$STEPS" "${COMMON[@]}" "$@" > "$out/train.log" 2>&1
  echo "=== $name done $(date --iso-8601=seconds)"
}

# v1: state starts at the input, with the five fixes (orthogonal write + write norm)
run_arm v1-baseline --inner-orthogonal-write --inner-write-norm
# v2a: state starts empty, input read every pass, blocks free to write at any magnitude
run_arm v2a-zero --inner-latent-init zero --inner-input-each-pass
# v2b: same, plus the orthogonal write and write norm kept from v1
run_arm v2b-zero-orth --inner-latent-init zero --inner-input-each-pass \
                     --inner-orthogonal-write --inner-write-norm