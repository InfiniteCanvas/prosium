# v1 — two-stage dynamic chunking with a looped inner net (2026-11-27 → 2026-11-30)

**Status: retired.** Stopped at step 9,681 of 69,580 by user decision (2026-12-01).

## Hypothesis

Cartesia's H-Net hierarchy (two dynamic-chunking stages) combined with a looped inner
stack, built throughout on the 3 GDN + 1 attention group (`GGGA`) as the smallest block
rather than H-Net's Mamba-2 interleave. The loop is supposed to give the model depth
without parameters: 12 shared layers applied four times. The second stage is supposed to
carry information rather than be a pass-through.

## Architecture

```
bytes 4096
  stage 0   d=256   4 enc + 4 dec GGGA, window 256, tied router, keep 1/4.57
  stage 1   d=448   6 enc + 4 dec GGGA, window 4, centred, tied router, keep 1/8
  inner     d=768   12 layers = GGGAGGGAGGGA, 1+1 framing blocks, R=4,
                    gate init 1.0, orthogonal write + write norm, latent starts at input
  dechunk x2, byte head 256
156.6M params. 4 KB context.
```

Exact flags in `args.txt`; the eval curve in `results.json`.

## What was fixed along the way, and why

Each of these was measured, not assumed:

1. **Tied router projections.** Untied q/k converge to mutual orthogonality, so p becomes a
   constant: std 0.0028 with 100% of positions within ±0.05 of the cut, and the hard
   boundary is a coin flip on a ~0.003 bias. Tied, p is read off the input's own adjacent
   cosine; p1 std 0.263 with 0.8% at the cut.
2. **Gate init 1.0.** `m = m + gate·(out − h_in)` with a zero-init gate multiplies the inner
   blocks' gradient by the gate, so they never learn. Gate 0 gives 2.1733 bpb at 39M,
   gate 1.0 gives 2.0684.
3. **12 inner layers as three GGGA cycles** beat 8 layers in the 39M search (2.0464 vs
   2.0684) and take the loop's input/output cosine to −0.48.
4. **The middle stage's residual removed.** With it, the loop's dechunked output is a
   0.78-cosine copy of the residual and takes 0.03% of stage-0's gradient. Without it the
   loop is the only route from stage 1 to the outer decoder.
5. **Orthogonal write + write norm.** The blocks had learned to amplify their input 193x
   while staying parallel to it, and the closing RMSNorm cancels a pure scale — 101M
   parameters spent on a scalar gain. Removing the component of the write along h_in and
   normalising the increment makes scale useless. Pass correlation 0.97 → 0.02, write
   magnitude 686 → 2.92.

These are real and transferable; they are why v1 trains stably and why the router behaves.

## Results

Held-out bpb (FineWeb / Gutenberg), clean gate-zero loop ablation, and the 1,000-byte
entity margin:

| step | bpb fw / gu | loop (clean) | recall@1k | s1cos | p1 std |
| --- | --- | --- | --- | --- | --- |
| 999 | 2.3658 / 2.3774 | **−4.1191** | 0.011 | 0.766 | 0.290 |
| 1,999 | 1.8704 / 1.8595 | −0.3380 | 0.003 | 0.726 | 0.263 |
| 2,999 | 1.7425 / 1.7240 | −0.0105 | 0.004 | 0.651 | 0.251 |
| 3,999 | 1.6694 / 1.6497 | −0.0561 | 0.005 | 0.620 | 0.314 |
| 4,999 | 1.5923 / 1.5880 | −0.0000 | 0.004 | 0.742 | 0.308 |
| 5,999 | 1.5087 / 1.5281 | −0.0034 | 0.263 | 0.813 | 0.267 |
| 6,999 | 1.4585 / 1.4861 | +0.0004 | 0.223 | 0.770 | 0.291 |
| 7,999 | 1.4500 / 1.4808 | +0.0007 | 0.267 | 0.652 | 0.223 |
| 8,999 | 1.4167 / 1.4537 | −0.0026 | 0.372 | 0.754 | 0.270 |
| 9,681 | **1.4088 / 1.4416** | −0.0286 | 0.37+ | — | — |

## Verdict

**The chunking works; the loop does not.**

- The **two-stage dynamic chunking** is real and produces what the project wanted: a
  multi-word entity property appears from step ~6,000 (the 1,000-byte entity margin goes
  0.004 → 0.372, and 500-byte 0.03 → 0.906) while bpb falls 2.37 → 1.41. The routers are
  healthy throughout: stage-1 adjacent cosine 0.62–0.81 (target < 0.9), p1 std 0.22–0.31,
  keep1 stable 0.11–0.15.
- The **looped inner net is decorative** from step ~5,000 onward. Its clean contribution is
  ~0.000 nats, and its parameters take 0.1–0.2% of stage-0's gradient. Three independent
  instruments agree on the step-5,000 checkpoint: clean gate-zero −0.0005, replace-with-input
  −0.0003, gradient share 0.1%; and a context sweep at 1/2/4/8 KB reads zero at every length.

The cause is structural and is what v2 has to fix: the loop's state **starts as its own
input** (`m = pad(z)`), so its output is passthrough-dominated and the blocks write only
small corrections which the decoder can ignore. Every fix above made the loop mechanically
sound without changing that — the loop is *allowed* to be useful, and the cheapest solution
is still to hand back a near-copy.

Two measurement lessons, both recorded in `docs/v5-train-plan.md`:

- The ablation delta reported here as "loop" is the clean one. The two cruder ablations
  (zero the inner output, replace it with its own input) hand the decoder out-of-distribution
  input and can report values past the uniform floor of 5.5452 nats, which measures a broken
  decoder rather than computation.
- 600-step arms with `--warmup-frac 0.10` reach full lr at step 60 and are invalid for
  load-bearing questions: the same architecture reads −0.0007 on such an arm and −2.96 in
  the long run under a slow schedule.

## Reproducing

```
RESUME= bash experiments/train/launch_v5_fixed_router.sh 9120000000 runs/v1-long
```

with the flags in `args.txt`. The run used `launch_v5_fixed_router.sh` at its defaults at
the time: 12 inner layers, gate 1.0, 1+1 framing, middle residual off, orthogonal write,
write norm, tied middle router.