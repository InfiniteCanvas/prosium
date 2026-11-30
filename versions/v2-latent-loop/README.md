# v2 — the loop builds its representation

**Status: testing** (A/B running, 2026-12-01).

## The problem v2 attacks

v1's loop was decorative from step ~5,000 despite five mechanical fixes (see
[v1](../v1-two-stage-pass-through/)). The diagnosis: **the loop's state started as its own
input**, so its output was passthrough-dominated. The blocks wrote small corrections, the
decoder could ignore them, and the parameters took 0.1–0.2% of stage-0's gradient.

Every fix in v1 made the loop *allowed* to be useful. None required it to be. The cheapest
solution — hand back a near-copy of the input — stayed available the whole time.

## The change

One thing, in `InnerLoopedNet.forward`:

```
v1    m = pad(z)                                  # the loop starts at its answer
v2    m = 0                                       # the loop starts empty
      h_in = loop_norm(m) + loop_pos[r] + input_proj(z)    # reads the input every pass
      m = m + gate[r] * blocks(h_in)
```

Now the only route for input information to reach the output is *through the blocks*, four
times. Removing the passes removes the signal, so the clean gate-zero ablation should be
large from the first eval and stay large. That is the test.

Two variants, because v1's orthogonal write and write norm were added to fight a pathology
that may not exist once the state starts empty:

- **v2a** — empty state, input each pass, blocks write freely (no orthogonal write, no norm)
- **v2b** — same, with v1's orthogonal write and write norm kept

`run_ab.sh` runs both plus a v1 baseline at 58.6M with an identical schedule
(constant 1.2e-4, which matches the regime where v1's loop decayed).

## What would falsify it

If v2a/b's clean loop ablation is still ~0 by step 1,000, then "the loop inherits its
answer" was not the reason the blocks do not matter, and the problem is deeper: the model
may simply not need a compressed cross-chunk path at this scale. If the ablation is large
but the gradient share stays at 0.1%, the ablation is again measuring the decoder's
dependence on the loop's output shape rather than its computation.

## Results

Filled in when the A/B completes: `runs/v2-ab/{v1-baseline,v2a-zero,v2b-zero-orth}`.
