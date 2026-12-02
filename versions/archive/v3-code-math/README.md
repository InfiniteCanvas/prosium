# v3 — does the loop earn its depth once the data needs thought?

**Status: prepared** (2026-12-01). Data collected, pipeline built, run not yet started.

## The hypothesis

Every architecture tried so far — v1's five fixes, v2's empty state — shows the same shape:
the loop is worth several nats early and near-zero once the model matures. One explanation
survives all of them: **prose does not need iterative depth.** Byte-level prediction on
news and fiction is overwhelmingly local, and a shallow path resolves it. Code and
mathematics are where multi-step structure is dense.

This is the user's suggestion, and it is the one remaining lever that is about the *task*
rather than the architecture.

## Why it is not already settled

Two probes were run first. Both are negative and neither is conclusive.

**`probe_depth_by_corpus.py`** — the pass-count ablation on held-out prose, code and maths
using the pretrained v1 checkpoint:

| corpus | 1 pass | 2 | 3 | 4 | gain |
| --- | --- | --- | --- | --- | --- |
| prose | 1.0072 | 1.0072 | 1.0072 | 1.0072 | +0.0000 |
| code | 1.6667 | 1.6667 | 1.6668 | 1.6669 | +0.0002 |
| maths | 1.2348 | 1.2349 | 1.2349 | 1.2349 | +0.0001 |

Flat everywhere. But the model had never seen code or maths, so it had no code competence to
exercise — a flat curve out of distribution does not prove the curve stays flat after
training on them.

**`depth_probe_synthetic.py`** — left-to-right arithmetic, where the number of sequential
operations is known and a model that cannot chain them cannot do the task:

```
R=1  25.5-26.5% accuracy, pass curve 32.0 / 28.0 / 28.0 / 33.0
R=4  25.5%        accuracy, pass curve flat
```

R=4 is not better than R=1. But at 4.6M parameters and 1,500 steps the model was at 26% on
four-operation arithmetic — undertrained, so this says "not yet" rather than "cannot".

Neither probe can settle it, because both ask a model that cannot do the task whether more
depth would help it. v3 is the training run.

## Design

- **Loop:** v1's, not v2's. At matched steps v1 held the larger clean ablation
  (−1.13 to −1.74 nats against v2a's −0.34 to −0.68), so it is the version with something
  to lose.
- **Data:** FineWeb-Edu + Gutenberg + code + maths, weighted by byte quota to roughly
  35/35/18/12. Code is `codeparrot-clean`; maths is `open-web-math`. Both normalised through
  the project's own table so typography cannot become a corpus-specific style signal.
- **Scale:** 58.6M for the first read, comparable to the v1/v2 arms.
- **Schedule:** constant 1.2e-4, 2,000 steps. Not 600 — the decay this is testing for only
  appears after ~1,000 steps, and a shorter arm cannot see it.
- **Instruments:** held-out bpb per corpus (prose, code, maths), the clean gate-zero loop
  ablation, the gradient share, and the pass-count curve.

## The falsification

The decisive comparison is the pass curve on *held-out code* against *held-out prose*, at
matched steps:

- **If depth is the answer:** the pass curve on code falls (3 or 4 passes meaningfully better
  than 1) while the prose curve stays flat, and the clean loop ablation stays below −0.002
  past step 1,000 instead of decaying to zero.
- **If it is not:** both curves stay flat, the ablation decays as it did in v1, and the
  conclusion is that this scale — 58.6M and 156.6M at 4 KB — cannot use iterative depth on
  any data available here. The lever then becomes scale, not data and not architecture.

## Results

Filled in when the run completes: `runs/v3-code-math/v3-code`.

## Data pipeline

```
bash tools/collect/check_mount.sh
uv run python tools/collect/fetch_codemath.py --code-gb 6 --math-gb 4
bash versions/v3-code-math/run.sh 2000
```

`fetch_codemath.py` streams, resumes by id, and writes `{id, text, source}` JSONL. The
corpus builder caches each source as an npy pair under `data/processed/v5cache/`, held out
0.2% by id hash for evaluation.