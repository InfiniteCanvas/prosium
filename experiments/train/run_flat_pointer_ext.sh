#!/usr/bin/env bash
# Review 4, T9 item 1: the flat pointer run, extended. 5 seeds x 200,000 steps, eval n = 4,000
# every 10,000 steps, gates and per-document predictions logged, args archived.
#
# One memory-resident job at a time: seeds run sequentially (~100 it/s => ~35 min each).
# The start-at-end layout arm is run separately (see the review's thresholds).
set -u
cd /home/chaana/repos/prosium
export PATH="$HOME/.local/bin:$PATH"
if ps -eo cmd | grep -q "[p]ython3 experiments"; then echo "BUSY: another experiment is running"; exit 1; fi
for S in 1337 1338 1339 1340 1341; do
  echo "=== flat pointer seed $S, 200k steps $(date -Is) ==="
  uv run python -u experiments/train/flat_pointer.py \
    --prompt-format standard --steps 200000 --eval-every 10000 --eval-n 4000 \
    --ckpt-every 50000 --seed "$S" --out "runs/flat-pointer-ext/seed-$S" || exit 1
done
echo "=== all seeds done $(date -Is) ==="
