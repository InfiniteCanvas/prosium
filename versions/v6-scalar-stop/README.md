# v6 — a stop counter that rides the loop

**Status: running** at 156.6M (2026-12-01). The design went through four iterations in one
day, each driven by a measurement that killed the previous one.

## Why not the halting head

v5's adaptive computation time used a free halting head: a logit per position per pass,
trained against a ponder cost. Measured at the end of training it had collapsed to
**mean 1.00 passes, std 0.00, 100% of positions at the minimum** — R=1 in costume. Making the
price an input (`--inner-act-cond`) did not help: sweeping the price over five orders of
magnitude left the pass count at exactly 1.00 and the loss identical to four decimal places.
The dial was inert, not saturated.

A free logit has nothing to stop it collapsing to the corner. So the mechanism was replaced
with something that cannot.

## The counter

From the user: the stop parameter should ride with the loop as a scalar that enters at the
loop input as 0 and is finished at 1.

```
stop  = 0                                          # enters the loop as exactly zero
each pass r:
    h_in = loop_norm(m) + pos[r] + stop_proj(stop) # the scalar rides into the read
    out  = blocks(h_in)
    inc  = sigmoid(stop_head(src) + stop_bias[r])  # scalar in (0, 1)
    stop = clamp(stop + inc, max=1.0)              # monotone accumulator, saturates
    halt when stop >= 1
```

Properties that matter:

- **Monotone and bounded.** It can only be spent, never refunded, and saturates at exactly 1.
  Stopping early means emitting large increments every pass — a visible choice, unlike a logit
  that drifts to the corner.
- **Sigmoid, not ReLU.** A ReLU increment can be exactly zero (the counter stalls and the
  position never halts, burning the whole budget) or arbitrarily large (it jumps past 1 in a
  single pass, so "minimum passes" means nothing). Sigmoid bounds each increment to (0, 1).
- **Cheap.** `Linear(d→1)` for the increment, 8 biases, `Linear(1→d)` for the projection —
  about 1.5K parameters on 156.6M.
- **Only the inner loop's state.** `stop_head` reads the loop's own block-stack output at the
  end of each pass. No outer stage sees the counter and it cannot influence stage 0 or 1.

## Per-position, then global, then weighted, then argmax

Four versions, each with a measured reason:

1. **Per position** — one counter per token. At init: mean 4.56 passes, std 0.76, p10 3.45,
   p90 5.52. Real spread, unlike the halting head. But it saves nothing: the GPU still
   executes every pass for every token, and masking a halted position does not skip a matmul.
2. **Global** (`--inner-stop-global`) — the state is mean-pooled over the sequence, so one
   counter decides for the window and the loop can actually exit. All tokens take the same
   number of passes; the per-position spread measurement becomes meaningless.
3. **Weighted** (`--inner-stop-weighted`) — the pooling becomes a learned softmax weighting.
   A plain mean has a real defect: the easiest tokens have converged, their increment is
   nearly zero, so they drag the average down and keep the loop running while nothing is being
   computed. Weighting gives the still-working tokens the vote. Vote weights span 3.5× at init
   (0.0054 to 0.0186).
4. **Argmax** (`--inner-stop-argmax`, the user's choice: err toward quality) — forward takes
   the single highest-poll position's state, backward routes through the softmax. Hard argmax
   would be a trap: the selection is discrete, `poll_head` would get no gradient at all, and
   the selected token could flip between passes. Straight-through keeps argmax semantics with a
   trainable selector. Measured at init on the same seed: weighted 4.66 passes, argmax 5.44 —
   **17% more**, because the most-demanding token sets the rate instead of being averaged with
   111 others.

The cost of argmax is variance: one pathological token can pin the loop at the ceiling. The
ponder cost is the only counter-pressure, and if the two fight the loop always runs to max,
which is R=8 with extra steps. The signature is `passes` climbing toward 8 while bpb stalls.

## Three bugs, all the same family

Each was found by a specific check, not by reading the code — and each is the same shape as
the detached ponder cost in [v5](../v5-act/):

1. **`passes_used` accumulated from the hard halt mask**, so the ponder term was a constant.
   Now it accumulates `(1 - stop)` from the continuous value.
2. **`stop_proj` zero-initialised**, so the counter could not influence the loop's read at init
   and `stop_head` received an exactly-zero gradient forever. Now `normal(std=0.02)`.
3. **`self.stop_scalar` created inside the `if self.act:` branch**, so running the counter
   without ACT raised `AttributeError`. Hoisted out; ACT and the counter are alternatives and
   the ACT branch takes precedence.

The check that caught them is now the standard one:

```python
inner.last_ponder.requires_grad              # is the cost in the graph
inner.stop_head.weight.grad.abs().sum() > 0  # does the mechanism actually learn
```

## Configuration

156.6M · d 256/448/768 · 4 outer / 6 middle / 4 decoder GGGA · 12 inner layers as three GGGA
cycles · [GGGA][loop][GGGA] Inkling sandwich · up to 8 passes · argmax vote at temperature 0.5
· ponder λ 0.05 · mixed corpus (FineWeb 11.5 GB, Gutenberg 11.5 GB, code 6 GB, maths 4 GB,
synth 2 GB) · 10,000 steps.

## Reporting

`passes=` in the training log from step 0, and the eval record's `act` block: mean, std, p10,
p50, p90, fraction at the minimum and at the maximum — over windows now, not positions.

## Success and failure

- **Success:** `passes` settles above the minimum with a spread across windows, the pass curve
  still falls at the end of training, and bpb keeps improving.
- **Failure mode to watch:** `passes` climbs toward 8 while bpb stalls — the argmax vote being
  held hostage by one token, with the ponder cost losing the fight.
- **The collapse mode:** `passes` falling to 1.00 with std 0.00, which is what the halting head
  did and what the counter was built to prevent.