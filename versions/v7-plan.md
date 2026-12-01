# v7 — the loop, given a reason

**Status: superseded.** The audit found its central diagnostic was a measurement bug, and its stage 2 (byte-reconstruction) was run and failed — see `v7-recon/`. The direction that survives is `v7-lookback/`. Kept for the record. Six versions established that our loop compiles away, and the last two
sessions established *why*. v7 keeps the architecture the user wants — H-Net chunking with a
looped inner net between Inkling's pre and post blocks — and changes the one thing that was
never right: the objective.

## What is worth keeping, with the measurement that earned it

| component | evidence | keep |
| --- | --- | --- |
| two-stage dynamic chunking, tied routers | entity margin 0.004 → 0.37, bpb 2.37 → 1.41 | yes |
| pre/post GGGA framing around the loop (Inkling sandwich) | trained stably in every v5/v6 run | yes |
| 12 inner layers as three GGGA cycles, gate 1.0, orthogonal write + write norm, middle residual off | all five "mechanical fixes" worked as designed | yes |
| the loop itself | load-bearing early: 6.3 nats at step 99 in the 4×12 config | yes, but see below |
| adaptive halting (ACT, scalar counter, convergence, correctness gating) | ten variants, all reproduce the same flat pass curve | **no** |
| ponder cost / price dial | sweeping price over five orders of magnitude left the loss identical to four decimals | **no** |

## The two escapes, and why the loop never had to work

v6 measured the contradiction directly. The model is wrong on direct answers (0–1% exact), and
the loop is not load-bearing (n1 ≈ n12), and *both* are true because neither the task nor the
loss required the computation.

**Escape one: the token channel.** Writing the recurrence out gets 95% exact match; composing
it in one pass gets 1%. The model takes the token channel whenever it is available, and it is
always available in natural text.

**Escape two: the objective doesn't ask for correctness.** Measured on the direct-only
checkpoint:

```
answer digits: 180 of 2177 bytes (8.3%)
bpb on the answer digits:  2.223   (uniform over digits = 3.32)
bpb everywhere else:       0.616
share of total loss from the answer digits: 24.6%
```

(The first draft reported 0.689 / 0.754 / 7.6%. That was a measurement bug: the mask was
indexed by character while `⇛` is three bytes, so it drifted. The corrected numbers invert
the conclusion.)

The answer digits carry 3.6x the per-byte loss of the rest of the line and a quarter of the
total. **The objective already asks for correctness.** The model has learned the marginal
statistics of answers — 2.223 bpb against 3.32 for a uniform digit — but not the mapping from
prompt to answer. It wants to be right and cannot. That is a circuit-finding problem, not an
incentive problem.

v7 closes both, and nothing else changes.

## Architecture changes

Everything above the loop is unchanged. Two additions.

### 1. The answer head reads the loop, and only the loop

The reason the loop can be bypassed is that anything it produces is added to a residual stream
the outer stack already populates. So the answer is decoded from the loop's final state alone:

```
outer stages → chunk states z
                 ↓
      [pre GGGA] → loop (R passes, fixed) → [post GGGA]
                 ↓
      h_ans = loop's final state at the answer position
                 ↓
      answer head: h_ans → digit 1 → digit 2 → digit 3   (no residual from the outer path)
```

The byte head keeps predicting ordinary text from the full residual stream, exactly as now.
Only the answer region is routed through the loop. If the loop does not compute the
recurrence, the answer head has nothing to read, and the accuracy is zero — which is the
point: the pass curve then measures a real dependency instead of an optional one.

### 2. Per-pass answer probes, for measurement only

At every pass `r`, decode from the state at that pass and score the answer. This gives a
per-pass accuracy curve, which is a sharper instrument than the loss curve and is what "the
loop does work at inference" actually means.

## Training stages

### Stage 1 — language, as before (unchanged)

Mixed corpus, standard bpb. This is the stage that already works. The loop runs fixed R at the
ramped floor, no gating, no ponder cost. Purpose: bring the outer stack up so that stage 2 is
measuring the loop and not the model's general immaturity.

### Stage 2 — correctness-weighted supervised math

Synthetic maths only, with the answer region's loss upweighted (start at 10×, tune to a point
where answer NLL is comparable to the rest of the document rather than 7.6% of it). Fixed R.
This is the cheapest test of the architecture change: does the answer head, reading only the
loop, learn the recurrence at all?

### Stage 3 — RLVR

Group Relative Policy Optimisation against the verifier. For each prompt, sample K
completions, reward 1 for an exactly-correct parsed answer and 0 otherwise, use the group mean
as the baseline — no value network, no reward model, because the synthetic maths is exactly
checkable by construction. This is the stage the premise always pointed at and it has never
been run.

Direct-answer prompts only in stages 2 and 3. The chain forms stay in the corpus for stage 1
so the model can write, but are excluded from the tasks that are graded, which keeps the token
channel from being the answer.

## What we measure, and what would kill it

The pass curve is the primary instrument, as it has been throughout — but in v7 it finally
measures a dependency rather than a preference.

| instrument | success | kill |
| --- | --- | --- |
| per-pass answer accuracy | rises with passes at the end of stage 2 | flat from pass 1 |
| exact-match accuracy, direct | > 20% at depth 8 (from 0%) | at chance after stage 3 |
| gate-zero ablation on math | materially below −0.002 at end of training | ≈ 0 |
| bpb per corpus | no regression against v6 | regression |
| chain vs direct, after stage 3 | direct closes most of the 95% gap | gap unchanged |

**Kill criteria, stated in advance so they cannot be rationalised after:**

- If stage 2's per-pass answer accuracy is flat at the end, one-pass composition is beyond this
  model at this scale, and that is a capability limit rather than an incentive problem — stop
  and report it as such.
- If stage 3's reward is verified but accuracy does not move, the failure is in the sampling or
  the parse, not the architecture — fix the harness before touching the model.
- If the answer head reading only the loop collapses the model's language ability in stage 1,
  the routing is wrong: the loop must carry the answer without starving the byte head.

## Risks

**The structural bet might be too strong.** Routing the answer exclusively through the loop
puts all the pressure on 12 layers at 480 width while the outer stack is 13 blocks deep at up
to 768. If the loop cannot represent the answer, accuracy stays at zero for a reason that has
nothing to do with the idea. Mitigation: run stage 2 with and without the exclusive routing
(an A/B), so the value of the constraint is measured rather than assumed.

**GRPO at this scale may not move.** The chain result says the model can compute when the
computation is scaffolded by tokens; whether policy gradient on exact-match reward can teach
the *direct* form with no scaffolding is genuinely unknown. If it cannot, the useful outcome is
the chain, trained with RLVR, and the loop is a training-time capacity multiplier rather than
an inference-time one — which is still a result worth having, and is what v1's −4.12 nats
already hinted at.

**Do not add another halting mechanism.** The floor stays fixed for all three stages. Adaptive
depth gets a run only after a fixed-R loop has been shown load-bearing on a graded task, which
has never happened yet.

## Configuration

Start from v6's trained config — H-Net 2-stage, d 256/448/768, 4/6/4 outer, 12 inner layers as
GGGA cycles, 1 pre + 1 post frame block, R fixed at 8 — and change only the answer routing and
the objective. One change at a time, so a failure stays attributable.

## The thing this plan is betting on

That the loop has been a capable mechanism with no obligation. Every measurement is consistent
with that: it carries 6.3 nats of work when the outer stack is weak, then the outer stack
absorbs the function because nothing requires the loop to keep it. v7 does not make the loop
better. It removes the alternatives, and points a verifiable reward at the door.
## Audit findings (2026-12-01)

**Blocking.**

1. **The central diagnostic was wrong.** Answer digits are 24.6% of loss, not 7.6%, at 3.6x the
   per-byte loss of the rest. Upweighting 10x would push them to ~77% of the loss and starve
   everything else without teaching a circuit the model has not found at 25%. Stage 2 as
   written is the wrong lever.
2. **Architectural change 1 is already in place.** Every v5/v6 run uses
   `middle_residual_off=True`, whose code path is literally `y = dechunk(inner) only`: the loop
   is already the sole route through stage 1. The real bypass is **stage 0** — its own
   byte-level encoder feeds the head through `residual_proj`, and its decoder blocks attend
   across positions. An exclusive answer head must tap the dechunked stage-1 output at stage 0,
   before `+ residual` and before `dec`, or it changes nothing. The plan did not specify that
   and misdescribed the structure it was changing.
3. **GRPO has no gradient to start from.** Direct accuracy is 0% at every tested depth, so
   every sample earns reward 0, group-relative advantage is 0, and nothing learns. The kill
   criterion blames "sampling or the parse"; the actual cause is the cold start, and the plan
   has no answer for it.

**Major.**

4. **The configuration does not match the evidence.** The plan describes d 256/448/768, 4/6/4,
   12 inner layers, R=8 — the 156.6M config, which never completed a clean multi-thousand-step
   run. Every number it cites (95% vs 1%, 0% direct, flat pass curves, 6.3 nats at step 99)
   came from the 32.8M config: d 160/288/480, 4/5/4, 4 inner layers, R=12.
5. **"Fixed R at the ramped floor, no gating" contradicts itself.** A ramped floor is a gating
   mechanism. Stage 1 should say fixed R and nothing else.
6. **"Escape one" does not explain the direct form.** Removing the token channel entirely did
   not make the loop load-bearing — n1 0.649 against n12 0.641. It explains why the loop idles
   on mixed text; it does not explain why one-pass composition fails, which it does on its own.

**Minor.** The 20% bar at depth 8 is arbitrary and should be labelled so. The "earned" table
conflates the 12-layer and 4-layer inner configs. GRPO generation on direct answers is cheap
(~5 bytes per sample, no KV cache needed at that length) — worth stating, since it is in the
plan's favour.

**What survives.** Dropping every adaptive-halting variant. Stating kill criteria before the
run. The A/B on exclusive routing. The goal itself — a loop that is load-bearing on a graded
task.

**What the corrected evidence says the plan should be.** Not incentive; circuit-finding.

- **Depth-1 baseline first.** One rule application was never probed; depth 2 is the shallowest
  tested. If a 32.8M byte model cannot learn `x*2+1` in one pass, the problem is reading the
  seed and rule out of the chunk states, not composing depth.
- **Distil from the chain.** The chain form has the circuit, spread across tokens, at 95%.
  Train the direct head's target on the chain's final hidden state.
- **Align passes to iterations.** The loop refines a state R times; nothing ties pass r to
  iteration r. A pass-indexed read — `loop_pos[r]` already injects the index — is the smallest
  change that gives the loop the right shape.
- RLVR comes *after* something has non-zero accuracy, seeded from the chain.
