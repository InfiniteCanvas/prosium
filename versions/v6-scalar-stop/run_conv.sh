#!/usr/bin/env bash
# Does the loop stay worth using once skipping is ALLOWED? The ramp hypothesis, tested at a
# scale that finishes: the floor starts at R and decays to 1 over the first half.
set -euo pipefail
cd /home/chaana/repos/prosium
OUT="runs/v6-scalar-stop/conv"; mkdir -p "$OUT"
echo "=== v6 ramp test at $(date --iso-8601=seconds)"
.venv/bin/python -u experiments/train/train_v5.py \
  --out "$OUT" --steps 2400 \
  --d-outer 160 --d-middle 288 --d-inner 480 \
  --outer-layers 4 --middle-layers 5 --decoder-layers 4 \
  --inner-layers 4 --inner-pattern GGGA --inner-loops 12 \
  --inner-stop-scalar --inner-stop-global --inner-stop-argmax --act-poll-temp 0.5 \
  --inner-stop-convergence --conv-tau 0.5 --conv-weight 1.0 --act-ramp-frac 0.5 --act-min-final 1 --act-ponder-lambda 0.0 \
  --inner-pre-blocks 1 --inner-post-blocks 1 --inner-frame-pattern GGGA \
  --mixer-kind gdn --mixer-pattern GGGA --window-stage1 4 --layer-scale-init 0.1 \
  --ratio-loss-weight 0.03 --inner-gate-init 1.0 --router-tie --middle-residual-off \
  --inner-orthogonal-write --inner-write-norm --chunk-rate-weight 0.1 --chunk-rate-stages 1 \
  --stage1-downsample 8.0 --batch-size 4 --grad-accum 4 --block-size 2048 --flex-attention \
  --synth-bytes 2000000000 --code-bytes 0 --math-bytes 0 --fineweb-bytes 0 --gutenberg-bytes 0 \
  --lr 3e-4 --warmup-frac 0.05 --decay-frac 0.2 \
  --eval-every 100 --eval-batches 8 --entity-every 0 --samples-every 0 \
  --ckpt-every 1000 --ckpt-keep 2 --log-every 50 --seed 1337 > "$OUT/train.log" 2>&1
