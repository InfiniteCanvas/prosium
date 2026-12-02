# v4 — the shallow-pass arm

**Status: dead end** (2026-12-01). This directory had no README until 2026-12-01; the finding
was recorded only in `docs/findings.md`, `AGENTS.md` and `versions/README.md`. Written up here
because the index linked here and found nothing.

## The fact it attacks

Stage 1 of the maths curriculum showed the pass curve was flat: `n1:0.458 → n4:0.453` at step
227, dead flat by step 499 (`n1:0.339 == n4:0.339`). One pass of a twelve-layer stack computed
what four passes computed. The loop was not redundant by accident — it was *compressible*.

## The hypothesis

If the passes are interchangeable because one pass is already deep enough to do the whole job,
then making one pass too shallow to do it should force the loop back into use.

Total loop work is held constant at **48 layer-applications** and only the shape changes:

| arm | per pass | passes | applications |
| --- | --- | --- | --- |
| deep | 12 layers (`GGGAGGGAGGGA`) | 4 | 48 |
| shallow | 4 layers (`GGGA`) | 12 | 48 |

## Result

| arm | pass-curve gap | outcome |
| --- | --- | --- |
| deep | **0.002 nats** | flat almost immediately |
| shallow | **0.344 nats** at step 249 | **70× larger** — and still flattens, by step 749 |

## Verdict

The shallow arm separates the pass curve far more than the deep one and then flattens anyway.
That is the useful shape of the result: **shallowness delays the collapse, it does not prevent
it.** The model eventually finds a one-pass circuit regardless of how thin the pass is made.

## A confound, stated rather than hidden

The inner net's parameter count falls with the layer count (12 shared layers vs 4), so the two
arms are matched on *compute* and not on *parameters*. If the shallow arm had stayed separated,
the next step would have been to widen `d_inner` to restore parity and confirm. It did not stay
separated, so that follow-up was never needed.

## Reproducing

```bash
bash versions/v4-shallow-loop/run.sh deep 1500
bash versions/v4-shallow-loop/run.sh shallow 1500
```

Same 32.8 M base architecture for both arms; only `--inner-layers`, `--inner-pattern` and
`--inner-loops` differ.