#!/usr/bin/env bash
# Full evaluation of a trained 2-stage H-Net checkpoint.
#
#   uv run bash experiments/train/final_eval.sh runs/hnet2-v3/ckpt_0046000.pt
#
# Runs every measurement that the docs cite for a finished model:
#   1. entity handling (splitting, in-context learning, re-emission) with controls
#   2. the consolidation metric against its positional null, at both chunking levels
#   3. the byte-level dense control for the same metric (validates it)
#   4. sample generations
#
# Everything is written next to the checkpoint so the run is self-documenting.

set -uo pipefail
cd "$(dirname "$0")/../.."

CKPT="${1:?usage: final_eval.sh <checkpoint> [dense-control-checkpoint]}"
export DENSE="${2:-runs/baseline-byte-94m/ckpt_0002685.pt}"
export OUTDIR="$(dirname "$CKPT")"

echo "############################################################"
echo "# model: $CKPT"
echo "############################################################"

echo
echo "### 1. entity handling (with controls)"
uv run python experiments/train/eval_model.py \
    --model "$CKPT" --n-docs 20 --out "$OUTDIR/eval.json" 2>&1 | grep -v "Uninstalled\|Installed"

echo
echo "### 2. consolidation metric vs positional null (level 0)"
uv run python experiments/train/consolidation.py \
    --model "$CKPT" --n-docs 20 --context-bytes 16384 --level 0 \
    --out "$OUTDIR/consolidation-L0.json" 2>&1 | grep -v "Uninstalled\|Installed"

echo
echo "### 3. consolidation metric vs positional null (level 1)"
uv run python experiments/train/consolidation.py \
    --model "$CKPT" --n-docs 20 --context-bytes 16384 --level 1 \
    --out "$OUTDIR/consolidation-L1.json" 2>&1 | grep -v "Uninstalled\|Installed"

echo
echo "### 4. dense control for the same metric (must be 0.000 excess everywhere)"
if [ -f "$DENSE" ]; then
  uv run python experiments/train/consolidation.py \
      --model "$DENSE" --n-docs 20 --context-bytes 16384 --level 0 \
      --out "$OUTDIR/consolidation-dense-control.json" 2>&1 | grep -v "Uninstalled\|Installed"
else
  echo "  dense control checkpoint $DENSE not found - skipped"
fi

echo
echo "### 5. excess vs null, side by side"
uv run python - <<'PY'
import json, os, sys
outdir = os.environ.get("OUTDIR", ".")
def load(p):
    try:
        return json.load(open(p))
    except OSError:
        return None
model = load(os.path.join(outdir, "consolidation-L0.json"))
dense = load(os.path.join(outdir, "consolidation-dense-control.json"))
if model is None:
    print("  no model results"); sys.exit(0)
print(f"  {'tier':24s} {'model excess':>13s}  {'dense excess':>13s}  verdict")
for grp in ("ladder", "control"):
    for k, v in model[grp].items():
        if not v.get("n"):
            continue
        d = ""
        if dense:
            dv = dense[grp].get(k)
            if dv and dv.get("n"):
                d = f"{dv['excess_consolidation']:>13.3f}"
        print(f"  {k:24s} {v['excess_consolidation']:>13.3f}  {d:>13s}  {v['verdict']}")
PY

echo
echo "### 6. sample generations"
uv run python experiments/train/generate.py \
    --model "$CKPT" --n-bytes 300 --temperatures 0.8 \
    --out "$OUTDIR/samples.json" 2>&1 | grep -v "Uninstalled\|Installed"

echo
echo "### done - artefacts in $OUTDIR"
