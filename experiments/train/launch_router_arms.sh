#!/usr/bin/env bash
# Three fresh 4 KB arms, same seed, same data order, one knob apart.
#
#   F0  baseline      : separate router projections, inner gate 0   (what the 4 KB run did)
#   F1  tied router   : q and k tied, inner gate 0
#   F2  tied + gate   : q and k tied, inner gate initialised at 0.1
#
# The surgery runs (runs/v5-gdn-4k-tie*) could not answer this: they started from a
# checkpoint whose chunking changed underneath the model, so the stage-1 representation
# collapsed as a reaction to that shift. Fresh arms have no shift.
#
# The arms run SEQUENTIALLY inside one systemd unit: on unified memory only one
# memory-resident job may run at a time (AGENTS.md), and the 2026-11-26 incident took
# two jobs down together.
#
# Usage: bash experiments/train/launch_router_arms.sh [steps]
set -euo pipefail

STEPS="${1:-600}"
REPO="/home/chaana/repos/prosium"
cd "$REPO"

arm () {   # name, extra flags...
  local name="$1"; shift
  local out="runs/v5-arms/$name"
  mkdir -p "$out"
  echo "=== arm $name starting $(date --iso-8601=seconds)" | tee -a "$out/train.log"
  "$REPO/.venv/bin/python" experiments/train/train_v5.py \
    --out "$out" \
    --steps "$STEPS" \
    --batch-size 4 --grad-accum 8 --block-size 4096 --flex-attention \
    --fineweb-bytes 13750000000 --gutenberg-bytes 13750000000 \
    --mixer-kind gdn --mixer-pattern GGGA --inner-pattern GGGGGGGA --inner-layers 8 \
    --window-stage1 4 --layer-scale-init 0.1 --ratio-loss-weight 0.03 \
    --lr 2e-4 --warmup-frac 0.10 --decay-frac 0.0 \
    --eval-every 100 --eval-batches 8 --entity-every 100000 --samples-every 0 \
    --ckpt-every "$STEPS" --ckpt-keep 1 --milestone-every 100000 \
    --log-every 50 --seed 1337 \
    "$@" >> "$out/train.log" 2>&1
  echo "=== arm $name done $(date --iso-8601=seconds)" | tee -a "$out/train.log"
}

arm f0-baseline
arm f1-tied      --router-tie
arm f2-tied-gate --router-tie --inner-gate-init 0.1
echo "all arms done $(date --iso-8601=seconds)"
