# v8 — the mastery ladder

**Status: built and running** (2026-12-01). A curriculum over compositional depth, with gates
that cannot be passed by guessing.

## Why this shape

Every failure in this project starts at the easiest depth. We measured 1–3% at depth 2 and 0%
at depth 1, and the model never had a chance to establish a prerequisite before being asked for
depth-4 and depth-8 chains. A mastery curriculum tests exactly the thing that might be missing.

Two design decisions separate this from a "train on easy data first" wrapper:

**The ladder is ordered by compositional depth, not by mathematical topic.** Topic changes which
rule applies; our measurements say the binding variable is how many sequential applications are
needed and whether the operand is visible. Addition at depth 1 and multiplication at depth 1
are the same task to this model.

**The gate is held out, interval-bounded and invariance-tested.** "All tests correct" on an
in-distribution probe is satisfiable by memorisation — at 524 MB of data every prompt in the
90,000-point space was seen ~19 times (`docs/audit-scale.md` B1). So:

- the gate draws from seeds **800–999**, which the training corpus never sees (train uses 0–799);
- n = 800 by default (the scale audit's number for a 2× effect at 80% power);
- pass requires accuracy ≥ 99% **and** the Wilson lower bound ≥ 97%;
- **and** the model must agree with itself on two presentations equal by construction:

      series x+7  seed S n 03   ->  S + 21
      series x+21 seed S n 01   ->  S + 21

  A model that computes agrees. A model keying on surface form does not. The identity is pure
  modular arithmetic and was verified exact across 4 rules × 7 depths × 27 seeds before use.

## The rungs

| stage | task | what it proves |
| --- | --- | --- |
| 0 | one rule, one step, direct | can read the operands at all |
| 1 | depth 2, chain | can execute a step it writes down |
| 2 | depth 2, direct | can compose two steps in one forward pass |
| 3 | depth 3–4, direct | composition scales |
| 4 | depth 6–8, direct | long composition |

Stage 0 is the control everything rests on. It is out of distribution in the old corpus, which
sampled k ∈ [2,10] — a `n 01` prompt had never been trained on, which is why the depth-1 probe
we ran earlier collapsed to 2% even in chain form.

## Machinery

- **`experiments/train/curriculum.py`** — stages, `CurriculumSource` (the stage plus 15%
  rehearsal from earlier rungs), `gate()`, Wilson intervals, `passed()`.
- **`experiments/train/ladder.py`** — the driver. Trains a rung, gates it, advances only on a
  pass. Retries once with a fresh data seed, then **stops**. Re-gates every earlier rung at
  every stage so forgetting is visible.

## Rules baked into the driver, each for a reason

- **Advance only on a pass.** No lowering the bar, no skipping ahead. A stalled rung is the most
  informative result the ladder can produce, and it is reported as an outcome rather than a
  failure.
- **Retry once, then stop.** Attempt 2 exists to rule out a bad data seed; it is not a licence
  to grind.
- **Re-gate everything below.** Rehearsal is the mitigation; the re-gate is the check.
- **Write `ladder.json` after every stage**, so a partial run is still interpretable.

## What each outcome means

| outcome | reading |
| --- | --- |
| stage 0 stalls | the model cannot read an operand and apply one rule. Nothing above matters, and the failure is upstream of composition entirely. |
| 0 clears, 2 stalls | it can execute a step and cannot compose two — a clean, unambiguous statement about the architecture at this size. |
| 0–2 clear, 4 stalls | composition works to short depth and degrades with length; the limit becomes measurable. |
| all clear | direct one-pass composition is learnable at 32.8M, and the earlier 1–3% was a training-schedule artifact, not a capability limit. |

The second row is the most likely and the most valuable: it would be the first result in this
line of work that is unambiguous in either direction.

## Cost

~0.86 s/step at 32.8M, 2,000 steps per rung, five rungs plus gating ≈ **3 hours** for the first
complete ladder. Cheap enough that a stall at any rung is affordable information.

## Built but not yet launched

The smoke test exercised the full path: stage-0 training on the curriculum source, then the gate
on its final checkpoint, returning `0/200 = 0.0% (CI 0.0–1.9%)` with raw samples showing the
model emitting `'377'` for every prompt — the marginal-belief signature this project now knows
to look for. The gate failed correctly.