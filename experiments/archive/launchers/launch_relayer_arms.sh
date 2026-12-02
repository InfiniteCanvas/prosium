#!/usr/bin/env bash
# The re-layering comparison, on top of the router configuration the first arm set
# settles. Same seed, same data order, same everything else as runs/v5-arms/*, so the
# arm sets are comparable to each other.
#
#   r1  8 layers, 3x(3:1)    105.2M   density only: global attention 12.5% -> 25%,
#                                       and 2.4% FEWER params (attention blocks are
#                                       smaller than GDN blocks at d_inner=768)
#   r2  12 layers, 3x(3:1)   139.0M   depth on top of r1
#   r3  8 layers, 3x(3:1) + framing groups  172.7M   Inkling-2-Mini's shape:
#                                       [GGGA] [3x(3:1) looped] [GGGA]. Over the
#                                       ~150M target, run as an experiment.
#
# The 7:1/8-layer control is arm f1 from the first set (same router configuration, so
# the layering is the only difference). The gate init stays 0 in all of these, so the
# ranking is not confounded by the gate question f1/f2 settle.
#
# Usage: bash experiments/train/launch_relayer_arms.sh [steps]
set -euo pipefail

STEPS="${1:-600}"
REPO="/home/chaana/repos/prosium"
cd "$REPO"

# Wait for the router arm set to release the GPU (one memory-resident job at a time).
while systemctl --user is-active --quiet prosium-router-arms; do sleep 30; done
echo "router arms finished $(date --iso-8601=seconds), starting re-layering arms"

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
    --mixer-kind gdn --mixer-pattern GGGA --inner-layers 8 \
    --window-stage1 4 --layer-scale-init 0.1 --ratio-loss-weight 0.03 \
    --lr 2e-4 --warmup-frac 0.10 --decay-frac 0.0 \
    --eval-every 100 --eval-batches 8 --entity-every 100000 --samples-every 0 \
    --ckpt-every "$STEPS" --ckpt-keep 1 --milestone-every 100000 \
    --log-every 50 --seed 1337 \
    "$@" >> "$out/train.log" 2>&1
  echo "=== arm $name done $(date --iso-8601=seconds)" | tee -a "$out/train.log"
}

# f3 settles criterion 4: the chunk-rate anchor, at a weight gentle enough not to
# act as a stiff second-order controller. At weight 1.0 the anchor swung the keep rate
# between 0.001 and 0.306 over 300 steps (with the tie in place); at 0.1 its gradient at
# a 0.12 deviation is comparable to the ratio loss's rather than 7x it.
arm f3-tied-anchor01   --inner-pattern GGGGGGGA --router-tie --chunk-rate-weight 0.1
arm r1-3to1-8          --inner-pattern GGGAGGGAGGGA --router-tie
arm r2-3to1-12         --inner-pattern GGGAGGGAGGGA --inner-layers 12 --router-tie
arm r3-3to1-8-framed   --inner-pattern GGGAGGGAGGGA --router-tie \
    --inner-pre-blocks 4 --inner-post-blocks 4 --inner-frame-pattern GGGA
echo "re-layering arms done $(date --iso-8601=seconds)"
