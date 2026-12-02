#!/usr/bin/env bash
# v11 (review §4D): put the loop back on the best v10 checkpoint (v10-a), and measure.
#
# R = 3 was installed by extend_passes.py: gate[0]/loop_pos[0] copied from the checkpoint,
# gate[1:] zero-initialised, and the no-op asserted at exactly 0.000e+00. So the new passes
# can only open if they pay, and the earlier zero-gate problem (gate 0.02 -> 2% gradient)
# cannot recur: pass 1 keeps its full gradient.
#
# Two arms, same steps, same data order:
#   v11-r3  pass count drawn uniformly from 1..3 per micro-batch (in-distribution pass curve)
#   v11-r1  control, continues at R = 1
#
# Read: the norm of gate[1:] (did the passes open), the pass curve, and held-out bpb against
# the control.
set -u
cd /home/chaana/repos/prosium
PY=.venv/bin/python
COMMON="--batch-size 4 --block-size 2048 --grad-accum 4
  --d-outer 160 --d-middle 288 --d-inner 480
  --outer-layers 4 --middle-layers 5 --decoder-layers 4 --inner-layers 12
  --inner-pattern GGGA --inner-gate-init 1.0 --inner-pre-blocks 0 --inner-post-blocks 0
  --middle-residual-off --chunk-rate-weight 0.5 --chunk-rate-stages 0,1
  --mixer-kind gdn --mixer-pattern GGGA --router-tie
  --stage0-pattern A --stage0-window 16
  --stage0-encoder-layers 2 --stage0-decoder-layers 2
  --fineweb-bytes 400000000 --gutenberg-bytes 0
  --steps 8000 --eval-every 500 --log-every 100 --ckpt-every 1000 --abl-bytes 65536"

echo "=== v11-r3 loop extended 1->3, random passes $(date -Is) ==="
$PY -u experiments/train/train_v5.py $COMMON --inner-loops 3 --random-passes 1,3 \
    --resume runs/v11/ckpt_r3_init.pt --out runs/v11-r3 || exit 1

echo "=== v11-r1 control at R=1 $(date -Is) ==="
$PY -u experiments/train/train_v5.py $COMMON --inner-loops 1 \
    --resume runs/v10-a/ckpt_0005000.pt --out runs/v11-r1 || exit 1

echo "=== both v11 arms done $(date -Is) ==="
