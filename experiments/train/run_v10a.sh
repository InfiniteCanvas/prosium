#!/usr/bin/env bash
# v10-a (review §4C.1): demote stage 0 to a local codec, so the chunked path has to carry
# what stage 0 can no longer reach. Attention-only, window 16, 2 encoder + 2 decoder layers
# -> hard reach ~64 bytes either side. Everything else identical to v10-0.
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
$PY -u experiments/train/train_v5.py $COMMON \
    --stage0-pattern A --stage0-window 16 \
    --stage0-encoder-layers 2 --stage0-decoder-layers 2 \
    --out runs/v10-a || exit 1
echo "=== v10-a done $(date -Is) ==="
