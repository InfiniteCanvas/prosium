#!/usr/bin/env bash
# Launch (or resume) the confirmed v5-small run under a systemd --user unit.
#
#   experiments/train/launch_v5.sh <target-bytes> [out-dir]
#
# Why systemd-run: this shell inherits an OOM score of 200 (the value the 2026-11-25
# kernel OOM kill found), and a DSH child can die with the session. The unit sets
# OOMScoreAdjust=0, survives the agent session, and stops with SIGINT so the trainer's
# handler writes a checkpoint (SIGTERM would not).
set -euo pipefail

TARGET_BYTES="${1:?usage: launch_v5.sh <target-bytes> [out-dir]}"
OUT="${2:-runs/v5-gdn-4k}"
REPO="/home/chaana/repos/prosium"
cd "$REPO"
mkdir -p "$OUT"

RESUME_ARGS=()
if [[ -n "${RESUME:-}" ]]; then
  RESUME_ARGS=(--resume "$RESUME")
fi

# Extra flags for a variant (e.g. the chunk-rate anchor):
#   EXTRA_ARGS="--chunk-rate-weight 1.0 --chunk-rate-stages 1"
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
UNIT="${UNIT:-prosium-v5-gdn4k}"

systemd-run --user --unit="$UNIT" --collect \
  -p WorkingDirectory="$REPO" \
  -p OOMScoreAdjust=0 \
  -p KillSignal=SIGINT \
  -p TimeoutStopSec=900 \
  -p Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -p StandardOutput=append:"$REPO/$OUT/train.log" \
  -p StandardError=append:"$REPO/$OUT/train.log" \
  -- "$REPO/.venv/bin/python" experiments/train/train_v5.py \
    --out "$OUT" \
    --target-bytes "$TARGET_BYTES" \
    --batch-size 4 --grad-accum 8 --block-size 4096 --flex-attention \
    --fineweb-bytes 13750000000 --gutenberg-bytes 13750000000 \
    --mixer-kind gdn --mixer-pattern GGGA --inner-pattern GGGGGGGA --inner-layers 8 \
    --window-stage1 4 --layer-scale-init 0.1 --ratio-loss-weight 0.03 \
    --lr 2e-4 --warmup-frac 0.10 --decay-frac 0.20 \
    --eval-every 1000 --eval-batches 8 --entity-every 20000 --samples-every 0 \
    --ckpt-every 5000 --ckpt-keep 2 --milestone-every 20000 \
    --log-every 100 --seed 1337 \
    "${RESUME_ARGS[@]}" "${EXTRA[@]}"

echo "started $UNIT; log: $REPO/$OUT/train.log"