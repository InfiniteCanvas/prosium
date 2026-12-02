# v6 — a stop counter that rides the loop

**Status: closed** at 156.6M (2026-12-01). Every gating scheme reproduced the same flat pass
curve. The design went through four iterations in one day, each driven by a measurement that
killed the previous one.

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

## The ramp postpones; it does not fix

With the floor decaying 12 -> 1 over 1,200 steps, the pass count tracked it exactly:
floor 11 -> passes 12, floor 10 -> 11, floor 9 -> 10, and at floor 1, **passes 2.00**. The
counter halts at the first permitted pass every time. The `+1` is the counting convention, not
a choice — one pass per forced iteration plus the first permitted one. The ramp buys the loop
time to become useful; it does not make it useful.

## Stopping on convergence (the deployable signal)

The ponder cost cannot work: in training, skipping a useless loop lowers the loss, so the
cheapest policy is always to stop; at deployment the loss does not exist at all. So the halt
signal was retrained against **state convergence**, which is computable at inference from the
loop alone.

Measured, and the result is the important part: **the loop state never converges.** The
relative per-pass delta is `1.0, 1.19, 1.11, 1.14, 1.17, 1.24, 1.29` — flat, not decaying.
Every pass moves the state by as much as the first. There is no settled state to detect,
which explains why no stopping rule has ever found a natural place to stop. Trained this way
the head simply runs to the maximum (`frac_at_max = 1.0`).

## Stopping on correctness (the user's rule)

"Do not stop looping while the answer is wrong, and do not depend on loss for deployment."
Implemented as: in training the target is whether the window is answered above threshold
accuracy at full depth; the head learns to predict that from the loop state; at deployment the
head fires alone, with no label and no loss term.

Behaviour is exactly as specified — below 90% accuracy the target is "not done" and it runs
all 12 passes. But the pass curve says why this cannot help:

| step | n1 | n2 | n12 | gain from 11 extra passes |
| --- | --- | --- | --- | --- |
| 99 | 2.326 | 1.926 | 1.906 | 0.42 |
| 199 | 0.742 | 0.719 | 0.718 | 0.024 |
| 299 | 0.584 | 0.581 | 0.577 | **0.007** |

Keeping the loop running while the answer is wrong spends twelve passes to change the loss by
0.007 nats. The loop is not idle because it is allowed to stop — it is idle because additional
passes no longer change the output.

## Depth in tokens works where depth in weights did not

The same checkpoint, the same distribution, one prefix, two operators. The `answer_pair` kind
emits both forms in training, so the model has seen each:

    series x-11  seed 606 n 02 ⇛ 544      want 584   -> WRONG (echoed a neighbour)
    series x-11  seed 606 n 02 ⇝ 606→595→584          -> RIGHT
    series x*2+3 seed 133 n 04 ⇛ 133      want 173   -> WRONG (echoed the seed)
    series x*2+3 seed 133 n 04 ⇝ 133→269→541→85→173  -> RIGHT

Exact-match accuracy over 100 problems (25 each at depths 2, 4, 6, 8):

| depth | 2 | 4 | 6 | 8 | overall |
| --- | --- | --- | --- | --- | --- |
| direct | 0% | 4% | 0% | 0% | **1%** |
| chain | 96% | 92% | 100% | 92% | **95%** |

This is the comparison the whole line of work was set up to make. The model **can** execute a
depth-8 recurrence — it does so correctly 92% of the time — but only when it spends tokens
doing it. It cannot compose the same recurrence into a single forward pass, even though it has
twelve inner-loop passes available to try. Depth in weights was never a capacity problem: the
capacity is there and unusable when the computation has to happen inside one pass.

The earlier run of this probe reported 0%/0% and both causes were in the probe: it prompted
with a format that existed only in an earlier probe, and it capped generation at 30 bytes so
the last number was truncated. `probe_cot_pair.py` uses the corpus's real format and prints
raw generations before any accuracy number.

## Stripping the token escape hatch did not save it

The last hypothesis: the loop compiled away because the model could always write the
computation into tokens instead. So the corpus was regenerated with **no worked chains at
all** — every recurrence emits only the bare answer, and the `chain` and `notation` kinds emit
the direct form — leaving the loop as the only serial resource.

Result: the pass curve is flat by step 199 anyway. `n1 = 0.649` against `n12 = 0.641`, eight
thousandths of a nat across eleven extra passes.

The test is confounded and the confound is worth stating: the outer stack is fourteen layers
deep on its own. A depth-8 recurrence can be composed inside a single forward pass through
those layers, so the loop was never the only serial resource. Isolating it would need a task
whose depth exceeds the outer stack, or a deliberately shallow outer stack — neither of which
was run.

## Training only on direct answers does not teach one-pass composition

The 95%-vs-1% result left an obvious hole: the direct arm was never trained against, because
the loss treats both formats identically. So a model was trained with **no worked chains at
all** — direct answers only, 1,000 steps, bpb 0.576.

It produces confident, well-formed, wrong answers:

    k=2 want=181  got '973'
    k=4 want=934  got '236'
    k=8 want=189  got '937'

Exact match: **0% at every depth**, including depth 2. The low bpb is the format being
predictable — three digits and a newline — not the answer being right. This is why token
accuracy and bpb must be measured separately: bpb 0.576 looks like a model that knows the task.

So the 1% was not a training-pressure artifact. One-pass composition of a depth-2 recurrence
fails even when it is the only thing trained on. The loop does not do it, and neither does the
rest of the network.

## Success and failure

- **Success:** `passes` settles above the minimum with a spread across windows, the pass curve
  still falls at the end of training, and bpb keeps improving.
- **Failure mode to watch:** `passes` climbs toward 8 while bpb stalls — the argmax vote being
  held hostage by one token, with the ponder cost losing the fight.
- **The collapse mode:** `passes` falling to 1.00 with std 0.00, which is what the halting head
  did and what the counter was built to prevent.