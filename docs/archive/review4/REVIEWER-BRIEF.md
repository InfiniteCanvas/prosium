# Reviewer brief — H-NeNeNet package, revision 4

You are reviewing a small byte-level language-model project that has just had a run of
self-inflicted measurement errors. The package is deliberately built to let you check its claims
rather than believe them. **Assume at least one claim in it is wrong, and try to find which.**

## What to do first

1. `cd hnene-review/experiments/train && PYTHONPATH=. python verify_paper_equations.py`
   This re-implements every equation of arXiv:2507.07955v2 from the paper text and diffs it
   against the code. It should print `all 13 checks reproduce the paper within tolerance`.
   **If it fails, stop and report that** — everything else about the architecture is downstream.

2. Read `review-response.md` (the previous review, verbatim), then `docs/findings.md` §17–§22
   (what each of its recommendations produced). §17–§19 are corrections; §20–§22 are new runs.

3. Re-derive the headline numbers from raw files, without a GPU. There is a worked example at
   the bottom of `README.md`; every table in §20–§22 comes from `measurements/runs/`.

## The claims worth attacking

Ranked by how much damage a failure would do.

**1. §19 — deleting everything above stage 0 costs 0.2% accuracy.** This is the strongest claim
in the package: it says the two headline accuracy results (100% chain, 97% direct) are produced
by eight blocks of byte transformer and are not statements about the hierarchy.
Check: `measurements/runs/ladder2/gate_stage1_no_hierarchy.json` and `..._stage2_...`.
The instrument zeroes the inner net's output via a forward hook. **The obvious attack:** a
zeroed output is out of distribution, so maybe the model just routes around it rather than
genuinely not needing it. §19 also reports that 0% of gate prompts have a stage-1 boundary in the
answer window, which is the mechanical reason — check whether that measurement is right
(`measurements/probes/boundary_timing_stage2.txt`, source `probe_boundary_timing.py`).

**2. §20 — the flat pointer-chasing model shows passes = hops + 1.** This is the project's only
positive loop result. Check whether it proves what it claims. It is 1.1M params on a synthetic
task with a single seed; the staircase could be a property of the task or of the readout position
rather than of the loop. `measurements/runs/flat-pointer/log.json`, source `flat_pointer.py`.

**3. §22 — two extra passes buy nothing.** The negative depends on the arms being matched. Both
resumed the same checkpoint, but timings show the R=3 loss oscillating; check whether the
comparison is fair, and whether `gate[1:]` plateauing at 0.012 could be an artefact of weight
decay pulling toward zero rather than of the loss not wanting them.

**4. §21 / v10-b — the aux head "cannot see the future".** The conclusion rests on a fresh MLP
converging to the marginal (3.087 vs 3.074). **The attack:** a fresh head on a *fixed* state may
need far more than 1,500 steps, or the target may be unlearnable for a reason unrelated to the
state (offsets 1–7 after a boundary may be near-random in FineWeb bytes). Test whether the
marginal itself is a strong baseline here.

**5. The ablation instruments.** §21 says `compute` and `gate_zero` go past the uniform floor
(5.5452 nats) for most of v10, so only `abl` is readable. Check whether the paper is entitled to
use `abl` as its criterion at all when the other two instruments have failed.

## Known-invalid things — do not spend time on them

- **v1's −4.12 nats headline is invalid** (5.759 nats ablated, above the 5.5452 uniform floor).
  The v1 run directories no longer exist; it cannot be re-derived, only marked invalid.
- **The chain→direct "transfer" test is retracted** — it asked a prompt format that appears zero
  times in that checkpoint's training data.
- **v10-b's `abl` may not be read** by the review's own kill condition. Do not count it as a win.
- **Everything is single-seed.** Differences below ~0.01 bpb between arms are not results.
- **The v10-a arm is not parameter-matched** (50.0M vs 42.1M control) because attention layers
  are heavier than the GDN layers they replace. Any v10-a conclusion inherits that confound.

## What has already gone wrong here

Nine measurement, wiring or launch defects in two days, catalogued with their guards in
`AGENTS.md`. They include two held-out splits that each removed a digit from training, an
invariance prompt missing a space, an all-attention stack trained for 2,900 steps under a GGGA
label, a `None`-loss crash hidden by a bare `except`, and a positive control that could not have
passed. The most useful thing you can do is find the tenth.

The pattern they share: **each looked like a natural consequence of a real config value.** The
label swap looked like a finding, the broken decoder looked like a load-bearing loop, the
all-attention run looked like a GGGA run.

## How to report

For each item above: **confirmed / refuted / cannot check**, with the file and line you used. If
you can run a cheap check the package does not contain, do it — that is worth more than a careful
read. State your own uncertainties: you have no GPU and no checkpoints, so anything requiring a
forward pass is a read of code and logs, not a measurement.

Most useful output, in order: (1) any claim that is wrong, (2) any claim that is unsupported by
the evidence shown, (3) what to run next and why, (4) prose criticisms last.