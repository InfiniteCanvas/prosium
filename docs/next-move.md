# Next move

**STATUS: SUPERSEDED — four adversarial audits found blocking defects. See `audit-summary.md`
for the consolidated findings and the corrected next move.**

**Date:** 2026-12-01. Written after v7-lookback closed. Every claim below cites a measurement
from `docs/findings.md` §13 or a version folder.

## Where the evidence actually points

| what was tested | result | status |
| --- | --- | --- |
| fixed-R loop, 2 depths, 4 settings | load-bearing early, flat within a few hundred steps | closed |
| 10 stopping rules (ACT, price, counter, ramp, convergence, correctness) | same curve every time; the counter collapses to 1 or maxes out | closed |
| the chunk carries its bytes (4 reconstruction variants) | seed R² 0.000 with the router held healthy | closed |
| the loop can read the bytes (byte lookback W=32) | seed R² at the answer position +0.014 at n=2000 | closed, insufficient |
| the loop can route across chunks (all-attention loop) | no improvement; probe ill-conditioned | closed |
| **depth in tokens** | **95% exact at depths 2–8 where direct gets 1–3%** | **works** |

The loop does not engage at inference, and four separate obstructions have been removed without
changing that. What works is the token channel. That is where the next move goes.

## Move 1 — build RLVR on the chain (the main programme)

The chain already succeeds 95% of the time, so there is a real behaviour to reinforce; and the
synthetic maths has an exact verifier, so the reward is free. This is the stage the premise has
pointed at since the beginning and it has never been run.

**Why chain-first and not direct:** GRPO needs non-zero reward variance within a group. At 0–3%
direct accuracy, most groups are all-zero and the advantage vanishes — measured, the direct form
is exactly the case where RLVR has nothing to learn from. At 95% chain accuracy, groups contain
both successes and failures.

**Reward.** `r = 1[parsed answer == verified answer] − λ · bytes_generated`, with λ small
enough that correctness dominates. The model is byte-level, so the token count *is* the byte
count — compression is measured directly, no conversion.

**This is the user's notation proposal, formalised.** `f≜2x+1;f^5(13)⇛447` is 24 bytes against
96 for the prose form. RLVR with a length term is the mechanism that would make the model
prefer the compressed form, because both forms verify identically and one is cheaper. The
`notation` kind already exists in `synth_math.py`.

**Implementation sketch.** Sample K=8 completions per prompt at temperature 1.0, parse the final
value, verify, compute group-relative advantage, REINFORCE with a KL penalty to the stage-1
checkpoint. No value network, no reward model.

**Measurements that decide it:**

| instrument | success | kill |
| --- | --- | --- |
| accuracy vs bytes, before and after | same accuracy at fewer bytes, or higher accuracy | accuracy falls with no compression |
| fraction of chains in notation form | rises above the 4/15 prior | stays at the corpus prior |
| held-out accuracy at depths beyond the corpus (`n ≥ 11`) | generalises past the training depths | memorisation only |

**Kill criterion:** if the group reward variance is near zero for 500 steps (all correct or all
wrong), the sampler or the parse is wrong, not the method — fix the harness first.

## Move 2 — settle the scale question once, since it is the user's original instinct

"Small-scale work stopped paying off" was the reason we went to 156.6M, and that run never
completed. Every number in this project is from a 32.8M model. The direct-form failure is
measured only at 32.8M.

One run: **156.6M, direct-only synth, lookback W=32, fixed R, 4,000 steps** (~10 h). Instrument:
direct exact accuracy at depths 2–8, and seed R² at the answer position.

- If direct accuracy rises materially above 3%, scale is part of it and the direct arm is worth
  pursuing at size.
- If it stays at 0–5%, one-pass composition is not a scale-reachable capability at this
  budget, and Move 1 is the programme rather than a fallback.

Either answer is worth having and it is a single run.

## Move 3 — fix the instruments, because they cost more than the models did

Four measurement bugs in one stretch, each caught by a sanity check rather than by reasoning:

1. **Byte/char mask.** Answer-region loss "7.6%" → actually 24.6%.
2. **Out-of-distribution baseline.** Depth 1 probed against a corpus that samples `k ∈ [2,10]`.
3. **Reading at a causally impossible position.** The seed's own chunk cannot contain the seed.
4. **p > n in the probe.** 480 features, 320 samples; the same checkpoint read +0.049 and
   +0.017.

**Three rules to encode, in `AGENTS.md` and in the probe code:**

- **Recover a known-present quantity before trusting a null result.** Every probe gets a
  positive control (byte embedding 0.984) in the same run as the measurement.
- **n ≥ 4d for any fitted probe**, and report the ridge path or a held-out R², never an
  in-sample one.
- **Check the config the run actually used** (`config.json`) against what the flags were meant
  to do. This caught the no-op window test.

## What is deliberately not in this plan

- **Another loop intervention on the H-Net.** Four failed before this plan and four more since
  (v7-recon, v7-lookback, v10's two arms, v11). Each cost a run and a write-up.

  **The reopening condition stated here has since been met** — a graded task where the loop is
  the only serial resource, with the pass curve measured on it — and it was met with a model that
  is not the H-Net: `versions/flat-pointer/`, no chunkers and no residual bypass, k-hop pointer
  chasing, R drawn per batch. At `n = 4,000` the `start_at_end` layout reads `acc(4, R=4) = 0.99`
  one-short at 40k; the `standard` layout at 200k reads 0.84 one-short with `R = k+1` at 1.00. So
  passes buy the depth the task has left, and being one pass short costs accuracy rather than
  being free. Two consequences for this plan:

  - "The loop does not engage at inference" is **true of the H-Net and false in general**. It is a
    statement about a loop with a bypass, and v10/v11 show what happens when the bypass is removed
    in the H-Net: the path becomes load-bearing (`abl` −0.20 nats) and more passes still buy
    nothing. So the H-Net failure is now *attributable* rather than unexplained, which is a better
    position than "never met".
  - A loop arm is still not the next move here. What flat-pointer establishes is that the *task*
    has to demand serial depth and forbid the token shortcut; the v8/v9 tasks permit both. Move 1
    (RLVR on the chain) is unaffected: it works on the token channel, which is where the evidence
    points for this architecture.
- **RLVR from zero on the direct form.** Measured to have no gradient.
- **Answer-weighted CE.** The answer is already 24.6% of the loss at 3.6× the per-byte rate;
  upweighting starves the rest without teaching a circuit that is not there.

## Order and cost

| # | work | cost | decision it produces |
| --- | --- | --- | --- |
| 1 | harness fixes (rules above) | hours | enables everything else |
| 2 | Move 2: the 156.6M direct-only run | ~10 h background | does scale reach one-pass composition |
| 3 | Move 1: RLVR build + first run | ~1 day | is compressed CoT the programme |
| 4 | notation-format RLVR | follows 3 | does the model compress its own reasoning |

Move 2 runs in the background while Move 1 is built, so the wall-clock is roughly Move 1's cost.

## The bet, stated so it can be wrong

That the loop's failure and the direct form's failure are the same fact seen twice: at this
size and budget, a computation that needs several internal steps gets externalised into tokens
rather than composed in one pass. If so, RLVR on compressed chains is the productive path and
the loop is a training-time scaffold — which v1's −4.12 nats already hinted it was.

The bet is wrong if the 156.6M run moves direct accuracy sharply, which would say the loop is
a scale-reachable capability and 32.8M was simply too small to show it.