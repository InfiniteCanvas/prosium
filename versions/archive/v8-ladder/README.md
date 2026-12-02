# v8 — the mastery ladder

**Status: stalled at stage 2, verdict recorded 2026-12-01.** A curriculum over compositional
depth, with gates that cannot be passed by guessing. Rungs 0 and 1 cleared; rung 2 failed
twice at 97% and stopped the ladder.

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

- the gate draws from a **frozen random 20% of seeds** (`GATE_SPLIT_SEED = 778899`) that the
  training set never sees. It is not a range and not a residue: see "the split, three times"
  below for why both of those are splits on a digit;
- n = 800 by default (the scale audit's number for a 2× effect at 80% power);
- pass requires accuracy ≥ 99% **and** the Wilson lower bound ≥ 97%;
- **and** the model must agree with itself on two presentations equal by construction, at the
  same depth and in the same form the rung trains:

      series x+7  seed S      n k   ->  S + k*7
      series x+13 seed S-6k   n k   ->  S + k*7

  A model that computes agrees. A model keying on surface form does not.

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

## What happened, in order

Every row is a measured gate at n = 800 on the held-out partition, written to
`runs/ladder*/gate_*.json` (or `ladder.json`).

| # | split | invariance | gate result | verdict |
| --- | --- | --- | --- | --- |
| 1 | contiguous 000–799 / 800–999 | composition form | **21.0%** (CI 15.9–27.2), inv 0% | invalid — hundreds digit 8–9 never trained |
| 2 | `seed % 5` | composition form | **2.6%** (CI 1.7–4.0) and **5.4%** (CI 4.0–7.2), inv 0% | invalid — units digit 0 and 5 never trained |
| 3 | frozen random 20% | shifted-operand, same depth | **97.75%** at step 1,000; **99.5%** (CI 98.7–99.8) at step 2,000. Invariance reading invalid — see below | **stage 0 cleared** |

**Instrument defect, 2026-12-01: every invariance number taken on the shifted-operand pair is
invalid.** The second prompt was built as `... n 02⇛ ` where the corpus writes
`... n 02 ⇛ ` — one missing space. It read 99.6% at stage 0, 97% at stage 1 and 53% at
stage 2; all three measure tolerance of a malformed prompt. Fixed in `curriculum.py` with an
assertion on the composed string; every checkpoint needs re-gating before any invariance claim
is quoted. Accuracy is unaffected.

Run 3 is `runs/ladder2/stage0-a0` (2,000 steps, 65 MB, seed 1337, 32.8M params). Gate files:
`runs/ladder2/gate_stage0_step1000.json`, `runs/ladder2/gate_stage0_step2000.json`.

### The ladder, rung by rung

Running log on the corrected instrument (`runs/ladder2`, unit `prosium-ladder4`). Each rung is
trained 2,000 steps from scratch with 15% rehearsal of earlier rungs, then gated at n=800 on
every stage from 0 up to itself.

| rung | checkpoint | own gate (fixed instrument) | earlier-rung re-gate | verdict |
| --- | --- | --- | --- | --- |
| 0 one-step-direct | `runs/ladder2/stage0-a0/ckpt_0002000.pt` | 796/800 = **99.5%** (98.7–99.8), inv 100% | — | **passed** |
| 1 two-step-chain | `runs/ladder2/stage1-a0/ckpt_0002000.pt` | 800/800 = **100.0%** (99.5–100.0), inv 100% | stage 0: 790/800 = 98.8% | **passed** |
| 2 two-step-direct | `runs/ladder2/stage2-a0`, `-a1` | 97.5% (96.2–98.4) and **97.1%** (95.7–98.1), inv 100% | stage 0: 95.0–96.1%, stage 1: 96.2–96.4% | **failed twice — ladder stops** |

**Verdict: stalled at stage 2.** Error taxonomy at the failing rung, 300 held-out depth-2
problems: 293 exact, 4 within ±9, 3 other, **0 echoed the seed, 0 applied the rule once instead
of twice**. So the residual failure is arithmetic precision, not composition.

**Transfer test — RETRACTED 2026-12-01.** The stage-1 checkpoint scores 2/800 = 0.2% when asked
the same problems in direct form, but that question (`n 02 ⇛`) appears **zero times** in its
training data: it has only seen `n 02 ⇝` (chain) and `n 01 ⇛`. It answered the one-step value in
four of five sampled prompts, because to this checkpoint `⇛` means "apply once". The number
measures operator semantics, not transfer. See `docs/findings.md` §15.

Consolidated record: `runs/ladder2/verdict.json`. Write-up: `docs/findings.md` §15.

Stage 1's checkpoint is perfect on unseen depth-2 chains. Stage 0 on that same checkpoint reads
98.8%, a hair under the 99% bar `passed()` wants for stage 0 — that is the rehearsal check
doing its job (15% of stage 1's data is stage 0), and it does not block, because only the
current rung's gate decides. Worth watching: if stage 0 keeps decaying as rungs are added,
rehearsal is too thin and the "re-gate every earlier rung" check is what will say so.

### The split, three times

The gate was built to answer "did the rung generalise to operands it never saw". Both early
splits made that question unanswerable, and both produced a *partial-looking* number rather
than an obvious failure:

- **Contiguous.** Train 000–799, gate 800–999. Removes the hundreds digit 8–9 from training.
  The first run's 21.0% looked like emerging competence. Error taxonomy over 300 problems
  (`runs/ladder/probe_stage0_a0_errors.json`): 72% of errors had the last two digits exactly
  right and only the hundreds digit wrong, and every sampled error had an input hundreds digit
  of 8.
- **Stratified `seed % 5`.** `s % 5 == 0` *is* "units digit is 0 or 5", so the gate became 100%
  seeds ending in 0 or 5 and training saw neither. The second run's 2.6%/5.4% again looked like
  a weak model. Measured on the a1 checkpoint (`runs/ladder/probe_stage0_a1_gate_errors.json`,
  n = 300): 58% of answers ended in 0 against 15% of targets, and **40% were the correct answer
  rounded to the nearest ten**. Same checkpoint on training seeds: **300/300 exact**.
- **Frozen random assignment.** Uniform in every digit on both sides (chi-square 1.5–9.4 on
  9 df, critical 16.9 at p=0.05), disjoint, reproducible. Verified by drawing 4,000 training
  documents and checking zero of their seeds fall in the gate set.

The lesson generalises: a split keyed on a numeric residue is a split on a digit. Both defects
were caught by printing raw prompts, not by reading the summary number.

### The invariance instrument was also wrong at stage 0

The original invariance pair compared `x+a n k` against `x+(a*k) n 01`. It is equal by
construction, but at a depth-1 rung it asks for a depth-3 chain that was never trained, so it
read **0% for a structural reason** — it would have blocked a stage-0 pass no matter how good
the accuracy was. Under the fixed split, stage 0 reads 99.5% accuracy with inv 0% on the old
instrument and 99.6% on the shifted-operand pair. The pair now uses the rung's own depth and
form, so it tests surface-keying rather than untrained composition.

### A pass at depth does not prove iteration, because every rule is affine

All ten rules in `SynthMathGenerator.RULES` are `x -> a*x + b`, so k applications have an exact
closed form:

    f^k(s) = a^k * s + b * (a^k - 1)/(a - 1)          (mod 1000),  b*k when a == 1

Verified over 400 random `(s, k)` pairs per rule with k in [1, 8]
(`experiments/train/synth_math.py`, `RULES`). Every rule matched.

So the direct form at depth k is a function of `s` alone, given the rule and k: a two-parameter
affine map. A model that clears stage 4 in direct form could be computing `a^k` and the offset
rather than composing eight times. That is still generalisation and still not a lookup table,
but it is not evidence of iterative computation inside one forward pass. **The chain arm is the
only rung that forces a serial dependency**, because each intermediate is written down and read
back, so the next step genuinely depends on the previous one.

This is a property of the task family, not of any one run, and it bounds what the ladder can
conclude: a direct pass says "this depth is computable in one pass", not "this depth is
iterated in one pass". Recorded before stage 2 lands, so the result cannot be over-read
afterwards.

### What stage 0 establishes

At 32.8M params, 65 MB of curriculum data, 2,000 steps: one-step modular arithmetic is learned
and **generalises to unseen operands** — 99.5% exact on 200 held-out seeds, perfect invariance.
The byte path can read three-digit operands out of the prompt and compute. The eighth finding's
concern (the chunk state does not carry the bytes) does not block this rung: the byte residual
path serves it directly.

It also separates two things the earlier numbers conflated. The model does memorise: 100% exact
on training-partition prompts. It *also* computes: 99.5% on prompts it has never seen. The gate
is the instrument that can tell those apart, and only once the held-out distribution is the
same distribution.

## Machinery

- **`experiments/train/curriculum.py`** — stages, `CurriculumSource` (the stage plus 15%
  rehearsal from earlier rungs), `gate()`, Wilson intervals, `passed()`.
- **`experiments/train/ladder.py`** — the driver. Trains a rung, gates it, advances only on a
  pass. Retries once with a fresh data seed, then **stops**. Re-gates every earlier rung at
  every stage so forgetting is visible.
- **`experiments/train/synth_math.py`** — `GATE_SPLIT_SEED`, `_split_for()`.

## Rules baked into the driver, each for a reason

- **Advance only on a pass.** No lowering the bar, no skipping ahead. A stalled rung is the most
  informative result the ladder can produce, and it is reported as an outcome rather than a
  failure.
- **Retry once, then stop.** Attempt 2 exists to rule out a bad data seed; it is not a licence
  to grind.
- **Re-gate everything below.** Rehearsal is the mitigation; the re-gate is the check.
- **Write `ladder.json` after every stage**, so a partial run is still interpretable.

## What each outcome means

| outcome | reading | status |
| --- | --- | --- |
| stage 0 stalls | the model cannot read an operand and apply one rule; nothing above matters | **not observed** — stage 0 cleared at 99.5% |
| 0 clears, 2 stalls | it can execute a step and cannot compose two in one pass | **observed** — but see the taxonomy: the shortfall is arithmetic precision, not composition, and the chain-trained checkpoint scores 0.2% in direct form |
| 0–2 clear, 4 stalls | composition works to short depth and degrades with length | open |
| all clear | direct one-pass composition is learnable at 32.8M | open |

The second row is the most valuable outcome in either direction: it would be the first
unambiguous statement about whether direct composition works when the prerequisite is
established.

## Cost

27.3 min per rung at 2,000 steps and 32.8M params, plus ~2 min of gating per rung (each rung is
gated on every stage from 0 to itself, so later gates cost more). Four remaining rungs ≈ 2 h
if nothing stalls, ≈ 3.5 h worst case with retries.

## History

- 2026-12-01: built. Smoke test gated a 200-problem checkpoint at `0/200 = 0.0%` with raw
  samples showing the model emitting `'377'` for every prompt — the marginal-belief signature.
  The gate failed correctly.
- 2026-12-01: full ladder run 1 (contiguous split) — stage 0 stalled at 21.0%. Split invalid.
- 2026-12-01: full ladder run 2 (`% 5` split, after the stratification "fix") — stage 0 stalled
  twice, 2.6% and 5.4%. Split invalid again, in the same way.
- 2026-12-01: split replaced with a frozen random assignment; invariance pair fixed. Single
  stage-0 run clears the gate at 99.5% / inv 99.6%.
- 2026-12-01: ladder relaunched from stage 1 on the corrected instrument
  (`runs/ladder2`, unit `prosium-ladder4`).