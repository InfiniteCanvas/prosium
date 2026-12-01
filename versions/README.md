# Architecture versions

One folder per architecture attempt, so versions can be compared directly. Each folder
holds the hypothesis, the exact configuration, the measured results, and a verdict.

The point of the numbering is that these are *different models*, not hyperparameter
variants of one: v2 changes where the loop's state comes from, which changes what the
network can learn.

| version | what changes | status | headline |
| --- | --- | --- | --- |
| [v1](v1-two-stage-pass-through/) | two-stage dynamic chunking on GGGA + a 12-layer looped inner net (R=4), tied routers, gate 1.0, middle residual off, orthogonal write | retired 2026-12-01 | chunking works (entity margin 0.004 → 0.37, bpb 2.37 → 1.41); the loop is decorative from step ~5,000 (clean ablation ~0.000, gradient share 0.1-0.2%) |
| [v2](v2-latent-loop/) | the loop's state starts **empty** and the input is projected into every pass, so the representation must be built | **rejected** 2026-12-01 | loop takes 2x the gradient share (5.8% vs 2.9%) but its removal costs a third as much (-0.34 vs -1.13 nats); pass curve still flat |

## What every version must report

The same instruments, so versions are comparable:

- **held-out bpb** on FineWeb and Gutenberg (`run_status.py` prints both)
- **the clean loop ablation** (`inner_gate_zero_delta`, printed as `loop=`): zero the
  per-pass gates so the path keeps its shape and scale and only the passes go. Negative
  means the loop helps. Materially below −0.002 is the bar.
- **the gradient share** (`experiments/train/diagnose_inner.py`): the inner net's gradient
  norm against stage 0's. A large ablation with a tiny gradient share means the decoder
  depends on the loop's output *shape*, not on its parameters.
- **s1cos, router p1 std, keep1** — the chunking must stay healthy throughout, or the loop
  is being judged against a broken encoder.

## Two rules, learned the hard way

1. **Do not trust an ablation that pushes the loss past the uniform floor** (5.5452 nats
   over 256 bytes, 8 bits). Zeroing or bypassing the inner output hands the stage decoder
   input it was never trained on; if the ablated loss exceeds uniform the decoder is broken,
   not the computation removed. That is why the gate-zero ablation is the one to report.
2. **Do not judge load-bearing-ness on a short arm with a fast warmup.** A 600-step arm
   with `--warmup-frac 0.10` reaches full learning rate at step 60; the same architecture
   reads −0.0007 there and −2.96 under a slow schedule. Use a slow warmup or a constant
   learning rate that matches the regime being compared.

## Layout

```
versions/vN-name/
  README.md      hypothesis, architecture, results table, verdict
  args.txt       the exact model config and trainer arguments
  results.json   the eval curve
  run_ab.sh      the comparison runs, if the version has one
runs/vN-*/       its training runs
```

Model code stays shared in `experiments/train/hnet_v5.py`; a version is defined by the
configuration flags plus any code change recorded in its README.