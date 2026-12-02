#!/usr/bin/env bash
# Sweep the ponder weight: with the cost differentiable, 0.01 spends all 11 passes and
# 0.10 spends 1, so the informative regime is between them.
set -euo pipefail
cd /home/chaana/repos/prosium
for W in "$@"; do
  bash versions/v5-act/run.sh "$W" 800 "w$W"
done
