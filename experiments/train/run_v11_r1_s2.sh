#!/usr/bin/env bash
# Review 4, Step C (T9 item 2): the second v11 control run.
#
# v11-r1 is R=1 resumed from v10-a; v11-r3 is R in {1,3} resumed from v10-a. They are both
# "no extra capacity" arms, and their bpb difference at steps 6999/7499/7999 is the noise bar
# the inner-net verdict has to clear. One control is not a noise estimate, so this runs the
# same configuration as v11-r1 with --seed 1338.
#
# Review 4 T8 noted `start = ck["step"] + 1` on resume was deliberately left unchanged so this
# run reproduces v11-r1's resume dynamics. Do not "fix" it here.
#
# One memory-resident job at a time: the guard below is inside the success branch, because a
# `cmd && echo BUSY || echo clear; nohup ...` chain runs the launch unconditionally.
set -u
cd /home/chaana/repos/prosium
export PATH="$HOME/.local/bin:$PATH"

if ps -eo cmd | grep -q "[p]ython3 experiments"; then
  echo "BUSY: another experiment is running; not launching"
  exit 1
fi

uv run python -u experiments/train/train_v5.py \
  --batch-size 4 --block-size 2048 --grad-accum 4 \
  --d-outer 160 --d-middle 288 --d-inner 480 \
  --outer-layers 4 --middle-layers 5 --decoder-layers 4 --inner-layers 12 \
  --inner-pattern GGGA --inner-gate-init 1.0 --inner-pre-blocks 0 --inner-post-blocks 0 \
  --middle-residual-off --chunk-rate-weight 0.5 --chunk-rate-stages 0,1 \
  --mixer-kind gdn --mixer-pattern GGGA --router-tie \
  --stage0-pattern A --stage0-window 16 \
  --stage0-encoder-layers 2 --stage0-decoder-layers 2 \
  --fineweb-bytes 400000000 --gutenberg-bytes 0 \
  --steps 8000 --eval-every 500 --log-every 100 --ckpt-every 1000 --abl-bytes 65536 \
  --inner-loops 1 --seed 1338 \
  --resume runs/v10-a/ckpt_0005000.pt --out runs/v11-r1-s2

# The probe runs only if training exited 0 - a failed run must not get a "probe" that scores a
# half-written checkpoint.
rc=$?
if [ $rc -ne 0 ]; then echo "training failed rc=$rc"; exit $rc; fi

uv run python experiments/train/probe_abl.py runs/v11-r1-s2/ckpt_0008000.pt \
  --bytes 65536 --batch 2 --build-run-corpus --out runs/v11-r1-s2/probe_abl_64k.json