# v5 — adaptive computation time

**Status: closed, dead end** (2026-12-01). The finding is about economics, not architecture:
the pass count collapsed to 1.00 with std 0.00, and price conditioning across five orders of
magnitude left the loss identical to four decimals — an inert dial, not a saturated one.

## The hypothesis

Every earlier version showed the same shape: the loop is load-bearing early, then the model
finds a one-pass circuit and the loop goes idle (see [v1](../v1-two-stage-pass-through/) and
[v2](../v2-latent-loop/)). v4 showed the collapse can be delayed by making a pass too shallow
to finish the job, but not prevented.

The reason may be the *objective*, not the architecture: with a fixed R every token gets
identical computation, and the gradient is dominated by the easy majority. The cheapest global
solution is then one pass that suffices everywhere. If instead each position chooses how many
passes to take, and taking a pass costs something, the marginal pass is only paid for where it
buys accuracy.

v5 implements that: a halting head over the loop state, a per-pass halt probability, an output
accumulated as the expectation over halting times, and a ponder cost charged for the passes
actually used.

## What went wrong first

The first two runs were meaningless and it took a specific observation to notice: **raising the
ponder weight tenfold from 0.01 to 0.1 changed nothing** — the model spent 11 of 12 passes for
every position both times.

The cause was that `passes_used` was accumulated with `.detach()`. The ponder cost was therefore
a *constant* added to the loss: real in its arithmetic, absent from the graph. The gradient never
reached the halting head, so the head was trained only by the language-model loss — and that loss
is minimised by never halting.

Fixed, the cost works, and both ends became degenerate in the expected way: a heavy price spends
1 pass, a light one spends all 11.

## The economics, which is the real result

The pass curve on synthetic maths says what an extra pass is *worth*:

| passes | 1 | 2 | 3 | 4 | 6 | 12 |
| --- | --- | --- | --- | --- | --- | --- |
| loss | 0.511 | 0.449 | 0.454 | 0.448 | 0.448 | 0.448 |

One pass to two is worth **0.062 nats**. Passes three through twelve are worth less than a
thousandth each. Set a price of `w` nats per pass and the choice is break-even when
`w · 11 ≈ 0.062`, i.e. `w ≈ 0.0056`.

So the transition from "spend everything" to "spend nothing" is not a tuning failure — it is a
threshold, and it sits at w ≈ 0.006. Any weight above it spends one pass, any weight well below
it spends all of them. There is almost no regime in between, because the pass curve has almost
no slope after the second pass.

**Adaptive computation time is therefore working correctly and reporting bad news**: given a
price, it declines to buy passes that are not worth the price. The loop's inference-time value
on this data is 0.062 nats, which is the number the whole investigation has been circling.

## The deployment problem, and the fix

Tying the price to the training loss raises an obvious objection: at inference there is no loss
term, so how is this adaptive?

Two separate things:

- **The stopping rule itself needs no price.** At inference the halting head is frozen and emits
  halt probabilities from the hidden state. Per-position adaptivity is free.
- **But a head trained under one price learns one policy.** That gives per-position adaptivity
  inside a *fixed* budget, with no way to choose the budget.

`--inner-act-cond` makes the price an **input to the halting head**, sampled log-uniformly from
`[act_price_min, act_price_max]` during every training batch. The head learns a family of
policies indexed by price, and at inference the price is set explicitly — that is the dial.

`probe_act_budget.py` is the test: it holds the weights fixed, sweeps the price, and reports the
mean and spread of passes. A working dial falls monotonically; a flat column means the
conditioning is decorative.

### The dial does not work, and the reason is the same one as everywhere else

At step 500 of the conditioned run, sweeping the price over five orders of magnitude:

| price | 0.0001 | 0.001 | 0.002 | 0.02 | 0.1 |
| --- | --- | --- | --- | --- | --- |
| mean passes | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| std | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| loss | 0.3978 | 0.3978 | 0.3978 | 0.3978 | 0.3978 |

The loss is identical to four decimal places at every price. That is not a saturated dial — it
is an *inert* one: the halting head's output does not depend on its price input at all, and it
has collapsed to halting at the first permitted pass for 100% of positions.

Two mechanisms compound. The halting head's final layer is zero-initialised, so at init the
price embedding has no path to the logit and no gradient; the weights have to grow before the
conditioning can engage at all. And by the time they could, the corner solution is already
optimal: halting at one pass costs almost nothing in language-modelling loss, so no price in the
range makes buying passes worthwhile.

So the honest summary of v5 is that adaptive computation works exactly as specified and returns
a negative answer. The price is a correct incentive; it finds nothing worth buying. This is the
fifth independent instrument to report the same thing, and it is the one with the cleanest
economics attached: an extra pass is worth 0.062 nats, the loop spends 0.062 nats' worth of
compute on it, and no other pass is worth anything at all.

## Reporting

Per the project rule, every run reports held-out bpb, the clean gate-zero loop ablation, the
gradient share, and the pass curve, plus for v5 the `act` block: mean, std, p10, p50, p90,
fraction at the minimum and at the maximum. The mean alone cannot distinguish adaptive
computation from a fixed R in a new costume — that is exactly what a mean of 11.00 with standard
deviation 0.0 would look like, and it is why the spread is logged.

## Reproducing

```
bash versions/v5-act/run.sh 0.05 1500 p05        # fixed price, lambda as a fraction of loss
bash versions/v5-act/sweep.sh 0.02 0.05          # two prices, sequential
bash versions/v5-act/run_cond.sh 0 1200 cond     # price-conditioned (the dial)
uv run python experiments/train/probe_act_budget.py runs/v5-act/cond/ckpt_0001200.pt
```