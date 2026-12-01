# v2 — the loop builds its representation

**Status: rejected** (2026-12-01). The empty state did not make the loop necessary.

## The problem v2 attacked

v1's loop was decorative from step ~5,000 despite five mechanical fixes (see
[v1](../v1-two-stage-pass-through/)). The diagnosis: **the loop's state started as its own
input**, so its output was passthrough-dominated. The blocks wrote small corrections, the
decoder could ignore them, and the parameters took 0.1–0.2% of stage-0's gradient.

Every fix in v1 made the loop *allowed* to be useful. None required it to be. The cheapest
solution — hand back a near-copy of the input — stayed available the whole time.

## The change

One thing, in `InnerLoopedNet.forward`:

```
v1    m = pad(z)                                          # the loop starts at its answer
v2    m = 0                                                # the loop starts empty
      h_in = loop_norm(m) + loop_pos[r] + input_proj(z)     # reads the input every pass
      m = m + gate[r] * blocks(h_in)
```

Now the only route for input information to reach the output is *through the blocks*, four
times. Two variants: **v2a** with a free write, **v2b** keeping v1's orthogonal write and
write norm.

## Results

A/B at 58.6M, constant 1.2e-4, identical schedule. `loop` is the clean gate-zero ablation
(negative = the inner stack helps), `gshare` the inner net's share of the gradient.

| step | v1 bpb | v1 loop | v1 gshare | v2a bpb | v2a loop | v2a gshare |
| --- | --- | --- | --- | --- | --- | --- |
| 199 | 2.8723 | −1.3329 | 2.87% | 2.8269 | −0.6808 | **5.79%** |
| 399 | 2.2663 | −1.7434 | 2.23% | 2.2525 | −0.5474 | **4.14%** |
| 599 | 2.1267 | −1.1308 | 1.28% | 2.1103 | −0.3402 | **2.84%** |

Pass-count ablation at step 599 (loss with 1..4 passes):

```
v1-baseline  n1:1.737  n2:1.737  n3:1.738  n4:1.737     flat
v2a-zero     n1:1.720  n2:1.720  n3:1.720  n4:1.720     flat
```

## Verdict

**Rejected.** v2 produced exactly the reversal of the intended effect:

- The blocks take **twice the gradient share** (5.8% vs 2.9%). Building the representation
  from an empty state does make the blocks' *parameters* work harder.
- Their removal costs **a third as much** (−0.34 vs −1.13 nats). The network needs the loop
  less, not more.
- The pass curve is flat in both, so the extra passes still buy nothing. v2 did not make
  iteration pay; it only moved where the gradient goes.

The likely mechanism, though not isolated: with no passthrough the loop's output is entirely
the product of its blocks, so the blocks receive a much larger gradient; but the decoder
learns that product as a fixed function, and replacing it with a zero state costs less than
replacing v1's near-copy. Using more gradient is not the same as being more necessary.

That is the third independent architecture in which the loop is load-bearing early and
decorative once the model matures, and the second in which a targeted diagnosis changed the
gradient share without changing the outcome.

## What would still be open

Whether *data* can give the loop work to do. Both probes aimed at that came back negative
(see [v3](../v3-code-math/)): the pass curve is flat on held-out code and maths, and it is
flat on synthetic arithmetic where the number of sequential operations is known. Neither is
conclusive — both ask a model that has not learned code to use it — which is why v3 is a
training run rather than another probe.

## Reproducing

```
bash versions/v2-latent-loop/run_ab.sh 600        # the three-arm short comparison
bash versions/v2-latent-loop/run_ab_long.sh 2000  # the pair with enough steps to see decay
```