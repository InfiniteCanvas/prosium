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
| [v3](v3-code-math/) | code and maths added to the corpus; curriculum: synthetic maths first, then the mixed corpus | partly run | stage 1 trained to step 916, synth bpb 0.41; the loop flattened by step 499 exactly as on prose |
| [v4](v4-shallow-loop/) | 4 layers x 12 passes instead of 12 x 4, at equal 48 layer-applications | **dead end** | the shallow arm's pass curve gap is 70x larger (0.344 vs 0.002 nats) but flattens by step 749 |
| [v5](v5-act/) | adaptive computation time: per-position halting in [min, loops] with a ponder cost | **dead end, decisive** | collapsed to 1.00 passes / std 0.00; price conditioning across five orders of magnitude left the loss identical to four decimals - an inert dial, not a saturated one |
| [v7-recon](v7-recon/) | byte-reconstruction auxiliary loss on the stage-1 chunk, so the chunk the loop reads carries its bytes | **negative, closed** | four variants; the clean one (router held by a 1.0 anchor) reads the seed at R² 0.000 at step 1,000. Reconstruction is the wrong tool |
| [v7-lookback](v7-lookback/) | a learned summary of the W bytes before each chunk boundary, added to the loop's input | **running** | the architectural alternative: the loop reads what the chunk *says* as well as what it *means* |
| [v6](v6-scalar-stop/) | the stop parameter rides the loop as a counter, 0 to 1, with four poolings and a ramped floor; then convergence- and correctness-trained halting | **the answer** | every gating scheme reproduces the same flat pass curve; and separately, **depth in tokens works: 95% against 1%** |

## The conclusion, in one table

The same checkpoint, the same distribution, one prefix from the `answer_pair` generator, two
operators. Exact match over 100 problems at depths 2, 4, 6 and 8:

| form | depth 2 | depth 4 | depth 6 | depth 8 | overall |
| --- | --- | --- | --- | --- | --- |
| direct (`⇛ 447`) | 0% | 4% | 0% | 0% | **1%** |
| chain (`⇝ 13→27→...→447`) | 96% | 92% | 100% | 92% | **95%** |

The model executes a depth-8 recurrence correctly 92% of the time when it spends tokens, and
0% when it must compose the same recurrence inside one forward pass — with twelve inner-loop
passes available. Trained on direct answers **only**, with no worked chains anywhere in the
data, it still scores 0% at every depth while reaching bpb 0.576: it learns the format, not the
computation.

So the capacity was never missing. It is present and unusable within a single forward pass at
this scale, while being freely available across tokens. **Depth in weights compiles away;
depth in tokens does not.**

Then the question moved upstream, and the answer is in `docs/findings.md` §13: **the chunk
state the loop reads does not carry the bytes.** A linear probe recovers the seed from the
loop's input at R² 0.025, an MLP at 0.001, while the same probe reads it at 0.984 from the byte
embedding. The loop was never given the operands — which explains every flat pass curve above.
Reconstruction could not fix it (v7-recon). The loop reads what the chunk *means*; it needs
what the chunk *says*. v7-lookback gives it both.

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