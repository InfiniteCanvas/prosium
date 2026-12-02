# External review of H-NeNeNet — revision 4 (package dated 2026-12-01)

You are reviewing a research package, not writing code. Your deliverable is one markdown file,
`REVIEW-r4.md`, written to the current working directory (outside the package). Be adversarial,
specific and brief. Every criticism must come with the check that would settle it.

## 0. What this is

`hnenenet-review-2026-12-01.zip` is in your working directory. Unpack it; it expands to
`hnene-review/` (165 entries): `README.md`, `review-response.md`, `AGENTS.md`, `docs/`,
`versions/*/README.md`, `experiments/train/*.py` (every training, probe and verification module),
and `measurements/` (raw `log.jsonl`, `config.json`, archived `EVAL` lines, probe JSON).

This is **revision 4** of a package that was reviewed once before. **`review-response.md` is
that earlier review, verbatim** — the label swap in the ablation columns, "nothing above stage 0
is in use", the flat-model pointer-chasing proposal (its §4B), the v10/v11 spec with fixed
pass/kill thresholds (its §6). A previous session in your role wrote it. Treat it as your own
prior work: hold this revision to it, and correct it where the new evidence shows it was wrong.

Revision 4's summary of itself is `README.md` → "What changed in this revision". It claims two
results **changed the project's conclusions**:

- **§20** — a flat looped model (no chunkers, no bypass) on k-hop pointer chasing, where "each
  pass buys exactly one hop". The first positive loop result in the project.
- **§19** — the H-Net's hierarchy is "architecturally unable to contribute" on the synthetic
  tasks, because no stage-1 boundary falls before the answer byte.

Around those: a paper audit (§18), three v10 arms (§21), and a preliminary v11 (§22).

The project acts on reviews by running the recommended experiments with thresholds fixed in
advance. Your "what next" section will be executed; make it concrete enough to run.

## 1. Constraints

- **Read-only on the package.** Do not edit, format or delete anything under `hnene-review/`.
  Scratch files and `REVIEW-r4.md` go outside it.
- **No checkpoints, no GPU, no corpora** are in the package. Do not train, do not download
  models or data, do not install packages (no pip, no uv, no conda).
- You **may execute** CPU-only, stdlib-only re-derivations from the JSON/JSONL logs, and the two
  checks in `README.md` → "How to check":

  ```
  cd hnene-review/experiments/train
  PYTHONPATH=. python verify_paper_equations.py      # README claims 13/13 vs arXiv:2507.07955v2
  PYTHONPATH=. python -c "import hnet_v5; print('runs')"
  ```

  only if their dependencies are already importable. If they are not, record that under "could
  not check" and move on.
- Read `AGENTS.md` early. It is the project's error log: about twenty measurement, wiring and
  launch defects, every one of which produced a plausible wrong number. Your job is to find the
  next one. Be most suspicious of any number that looks like the natural consequence of a real
  config value — that is the shape most of them had.
- `AGENTS.md` also lists questions the project has closed. Do not re-propose them unless you can
  show that the measurement which closed them is one that §17–§22 invalidate.

## 2. Reading order

1. `README.md` (144 lines)
2. `review-response.md` — your prior review
3. `docs/findings.md` §17–§22 (lines 1749–2180) — this round
4. `AGENTS.md`
5. `docs/provenance.md` §9 — the unverified borrowings; item 7 (LR multipliers) now claims fixed
6. For each claim: the raw file it cites, then the code that produced it

## 3. What revision 4 claims, and where the evidence is

`runs/` below means `measurements/runs/`.

| claim | doc | raw evidence | code |
| --- | --- | --- | --- |
| Paper audit 13/13; Eq. 4 time index fixed; `λ^s` un-compounded (every run before 2026-12-01 used the compounded version); α = 0.03 is published | findings §18 | `measurements/paper_equation_check.txt` | `verify_paper_equations.py`, `hnet.py` (`Router`), `hnet_v5.py` (`lr_multiplier_for`) |
| A2: zeroing the inner output costs 0.000 (chain: 399/400 both) and 0.002 (direct: 392 vs 391 of 400) | findings §19 | `runs/ladder2/gate_stage{1,2}_no_hierarchy.json` | the gate's no-hierarchy path (`ladder.py`, `probe_hierarchy_ablation.py`) |
| A3: stage-1 boundary in the answer window 0/200, stage-0 163/200, median 29 bytes since the last stage-1 boundary | findings §19 | `measurements/probes/boundary_timing_stage2.txt` | `probe_boundary_timing.py` |
| Resample ablation (your §4A.4) implemented: delta −1.7e-08 on ladder stage 2 — while findings §17 still says "has not been implemented" | §17 vs the file | `runs/ladder2/probe_abl_64k.json` | `probe_abl.py` |
| §20: flat model, 1.1M params, 40k steps, 6.7 min; accuracy staircase at R = k+1; plateau 0.88–0.90 for k ≥ 2; 400 held-out documents | findings §20, README | `runs/flat-pointer/log.json` | `flat_pointer.py` |
| v10: three arms, 5,000 steps, prose, `abl` on a fixed 64 KB buffer; v10-0 −0.0603 / 1.6098 bpb; v10-b "instrument failed"; v10-a −0.2024 / 1.7509 "passes, still growing"; `compute` and `gate_zero` past the uniform floor for most of training | findings §21 | `runs/v10-{0,a,b}/{config.json,log.jsonl}`, `measurements/v10_eval.txt`, `runs/v10-b/probe_next_head.json` | `hnet_v5.py` (next-bytes head, per-stage pattern/window), `train_v5.py`, `probe_next_head.py` |
| v11 preliminary: v10-a extended R = 1 → 3 with zero gates; no-op assertion exactly 0.000e+00; `gate[1:]` opens to ~0.012 and plateaus; bpb within 0.008 of the R = 1 control at matched steps; control incomplete at pack time | findings §22, README | `runs/v11-r3/{config.json,log.jsonl}`, `measurements/v11_eval.txt` | `extend_passes.py`, `train_v5.py` |
| Context corrections: v1's −4.12 nats is invalid (past the uniform floor); chain→direct transfer retracted as a prompt artifact | README, findings §17 | — (v1 logs no longer exist) | — |

## 4. What to do, in priority order

### T1 — Is §20 real, and what does it license?

This is the headline. Re-derive the whole table from `runs/flat-pointer/log.json` at the final
step — every cell including the "overall" row — with per-cell n and Wilson intervals. `k` is drawn
per document, so cells are uneven (at step 4000 they hold ~47–98 documents each). Then:

- Does the staircase survive at that n? Is "R = k+1 vs R > k+1" (0.90 vs 0.88) inside noise? Is
  "exact" a justified word?
- **R = 1 reads 0.13–0.16, which is not chance.** The doc calls 0.15 "the marginal over the four
  depths", but chance is 1/16 at every depth. Either explain what the one-pass model learned (a
  letter prior at the answer position? a positional shortcut?) or show the sentence is wrong.
- Read `flat_pointer.py` against your own §4B spec. Is `R` drawn per **batch** in training, and
  over what range? Is the per-R eval in-distribution (was that R seen in training)? Is the answer
  a single letter at a fixed position? Can the answer leak through the table's layout, through
  position, or through the start-node letter? Is the held-out set a different permutation/seed
  split from training — apply the `AGENTS.md` guard and check the letter histogram of both
  partitions.
- `k` is per document, `R` per batch, so most (k, R) pairs are mismatched in training. What does
  the model learn to do with surplus passes, and is the 0.88 plateau at R > k+1 the price of
  them? Are the per-pass gates logged?
- Does the trajectory across all eval steps show the staircase sharpening, or was 40,000 already
  the plateau? Five points before a trend.
- Is "passes needed = hops + 1" explained or asserted? The doc admits the offset is unexplained
  and that the plateau has no error taxonomy. Say what is missing before 0.88 is quoted as a
  ceiling.
- State precisely what §20 does and does not license. The doc concludes "the problem is located
  in the hierarchy, not in looping". Is that inference supported by a 1.1M flat model on a
  ~30-byte synthetic task, single seed?

### T2 — Are §19's two instruments valid?

- **A2.** How is "stage 0 alone" implemented — zeroing the inner output under
  `middle_residual_off`, or something else? Does the gate's decode path for both columns run the
  trained forward, not `scale_trace`'s partial forward (your §5.2)? Which 400 seeds — a subset of
  the 800 gate seeds, or fresh ones, and from which split? Same decode (greedy or sampled) as the
  headline gates? Is the resample row ≈ 0 in `probe_abl_64k.json` consistent with A2, and is
  `abl` = −0.0007 there the same statement as the 0.0025 accuracy drop, in different units?
- **A3.** Does `probe_boundary_timing.py` call `chunk_boundaries()` on the trained forward? Does
  "prediction position" mean the byte whose logits predict the first answer digit? Does it account
  for the Eq. 5 smoothing EMA? Are the 200 prompts from the held-out split? Is 0/200 a property of
  the prompt format (shorter than two mean chunks) rather than of training — and if so, is that a
  stronger or a weaker claim than "nothing asks for a boundary where the answer begins"?
- Is "architecturally unable to contribute" the right strength for what A2 + A3 show?

### T3 — Audit v10 against your own §6 spec

For each of `v10-0`, `v10-b`, `v10-a`: diff `config.json` against the §6 common flags
(`--inner-loops 1 --inner-layers 12 --inner-pattern GGGA --inner-gate-init 1.0
--inner-pre-blocks 0 --inner-post-blocks 0 --middle-residual-off`, no write norm, no orthogonal
write) and against the arm's one change. Record every deviation. In particular:

- `mixer_kind` and `mixer_pattern`. `AGENTS.md` records a launcher that trained an all-attention
  stack under a GGGA label for 2,900 steps. Was the run restarted, and does the shipped config
  prove it?
- Do the v10 runs post-date the LR-multiplier fix? Does `lr_multiplier_for` now match Appendix C,
  and does `verify_paper_equations.py` exercise it?
- **Units.** The JSON key is `inner_ablation_bpb_delta`; the docs and your prior review quote
  `abl` in nats. Settle it from `train_v5.py` and report every `abl` figure in one unit.
- Was `abl` in the v10 logs computed on the **fixed ≥ 64 KB buffer** you asked for (A1), or on the
  training batch? What is its noise (per-batch SEM)? Is the v10-0 → v10-a gap (−0.06 → −0.20)
  resolved at that noise?
- **v10-0's `abl` is −0.06, not the ≈ 0 you predicted.** The doc attributes it to removing stage
  1's residual. Diff `runs/v9/v9_run0_config.json` against `runs/v10-0/config.json`, list every
  field that changed, and count them. Is "one change at a time" still true of v10, and which of
  its comparisons remain attributable?
- **v10-b.** Verify from `log.jsonl` and `probe_next_head.json` that the head never beat the
  offset-conditional marginal at any offset. The decisive control — a fresh MLP fit on the stage-1
  output, 29,005 pairs, 80/20 split, 1,500 steps, held-out 3.0868 against marginal 3.0740 — is
  quoted in findings §21; I find no file for it under `measurements/`. If it is only quoted, say
  so: `AGENTS.md` requires probe outputs to be archived. Confirm the head sits on the stage-1
  output before dechunk and before the residual, fixed horizon J = 8, offset-conditioned linear
  head, weight 0.2 — or record what it actually is.
- **v10-a.** Does it meet the pre-fixed pass criterion (≤ −0.02 at 5,000 and not shrinking
  3k → 5k)? §6 also asked for bpb against v10-0 at matched steps, keep0/keep1 and the recall
  margins — are they in the logs at all? The 50.0M vs 42.1M parameter confound is stated; is
  anything else confounded (schedule, warmup, buffer, steps)?
- **Instruments.** `compute` and `gate_zero` sit past the uniform floor for most of training. Is
  the sign convention written into the log line? Does "the decoder broke" follow, and what does
  losing two of three instruments do to the v10 verdicts?
- `AGENTS.md` records that older `log.jsonl` files wrote `bpb: 0.0` while the console was right,
  making the archived `EVAL` lines the record. Do the shipped `log.jsonl` files carry real bpb,
  and do they agree with `v10_eval.txt`?

### T4 — v11, preliminary

- How is the no-op assertion produced — by code in `extend_passes.py` or by hand? On the full
  loss including auxiliary terms, or the LM loss alone? On one batch or the fixed buffer? Would it
  catch a bug in copying `gate[0]` or `loop_pos[0]`?
- Re-derive `gate[1]`, `gate[2]`, bpb and `abl` per step from `runs/v11-r3/log.jsonl`. Is "opened,
  then plateaued at ~1.2%" supported at five points?
- In `v11_eval.txt` the R = 3 arm logs `passes=n1:1.184,n2:1.184,n3:1.184` — identical across
  forced pass counts — and the R = 1 control logs `n1:1.162`, not 1.0. Determine what this field
  measures in v10/v11 and whether it means anything here. If the pass curve is identical for 1, 2
  and 3 passes while `gate[1:]` is non-zero, what does that say about §22's "they opened"?
- The control was incomplete at pack time. State exactly what can and cannot be concluded, and
  fix the completion criterion now (steps, buffer, noise bar) so it is not chosen after the fact.

### T5 — Status of your previous recommendations

One table, one row per item — A1–A4, B, C1–C7, D1–D3, E, and §5 corrections 1–6 — with
**done / partially done / not done / done but flawed** and the evidence path. Include:

- Was `scale_trace` fixed, or does the v10/v11 configuration (no pre/post blocks, no write norm,
  no orthogonal write) make it coincide with the trained forward by accident — and do the docs
  say which?
- Was the pre/post "GGGA" wording corrected? Was "the loop state never converges" retracted?
- Did the package become executable (your §7)? `hnet2.py`, `attention_flex.py` and
  `probe_cot_pair.py` are now present; run the import check if the dependencies allow.
- Which of your hypotheses did this round refute?

### T6 — Stale and contradictory statements

`versions/README.md` has no v10/v11 entry and there is no `versions/v10-*` or `v11-*` README.
`AGENTS.md` still says "Do not build another loop variant" and names the strip-the-escape-hatch
experiment as "the one loop experiment still worth running" — §20 ran it and it succeeded. Find
every statement in `AGENTS.md`, `docs/external-review.md` (especially §5–§7), `docs/next-move.md`,
`versions/README.md`, and `docs/findings.md` §1–§16 that §17–§22 contradict or re-attribute, with
line numbers. Flag findings §17's "resample ablation … has not been implemented" against the
resample row in `probe_abl_64k.json`. Flag README against findings where they differ: the README
table stops at R = 5 (findings has R = 6); the README says 42.1M for every arm (findings says
v10-a is 50.0M).

### T7 — Correct your own review

Where the new evidence shows a claim in `review-response.md` was wrong or an expectation missed,
say so plainly. Candidates: the v10-b "the direction is the problem" hypothesis (§21 reports the
state does not contain the future either); the "v10-0 `abl` ≈ 0" expectation; whether your §3(c)
one-line check — the cosine between the inner output and its input at step 0 under the real
forward — was ever run. `v11_eval.txt` carries `inner cos = 0.18–0.27`, but via `scale_trace`,
which you said does not run the trained forward. Does that change your reading of §3(c)?

### T8 — Code review of the new modules

`flat_pointer.py`, `extend_passes.py`, `probe_hierarchy_ablation.py`,
`probe_boundary_timing.py`, `probe_next_head.py`, `probe_abl.py`, `verify_paper_equations.py`,
and the v10/v11 changes in `hnet_v5.py` and `train_v5.py`. Look for the defect classes
`AGENTS.md` records: a bare `except` around a measurement; a loss term not in the graph; a buffer
that serves the same bytes as several examples; a probe prompt that does not match the corpus
format; a split keyed on a residue; a positive control that could not pass; a guard that does not
gate its launch; `--steps` treated as a delta after a resume; a checker that disagrees with a
constructive generator. Cite file:line.

### T9 — What to do next

In order, with success and kill thresholds **fixed here, before the run**: the v11 completion;
a parameter-matched v10-a and the v10-ab arm; the §20 error taxonomy and the staircase offset;
your C5 (`--stage1-downsample 2.0`) and the un-compounded LR, which §6 deliberately left out;
your D.3 stepwise-internalisation curriculum; the savings-curve transfer test from §5.1. Name the
single experiment you would run next, and why.

## 5. Output

Write `REVIEW-r4.md`, structured as your previous review was:

1. **The short answer** — one paragraph: are §20 and §19 supported, and what is the one thing to
   do next.
2. **Verification table** — every number in `README.md` → "What changed in this revision":
   claim → file → your re-derived value → agrees / disagrees / not in the package.
3. **T1–T8 findings.** Tag every claim **[log]** (re-derived from `measurements/`; cite file and
   key), **[code]** (cite file:line), **[run]** (cite the command) or **[doc]** (asserted in the
   docs with no backing measurement in the package). Distinguish *contradicted* from *unsupported
   by the package* from *verified*.
4. **T9**, with thresholds.
5. **What I could not check.**

Rules: every number names its file; every verdict names its instrument and its sample size; n ≥ 4d
for any fitted probe, held-out only; five points before a trend, and one new point does not
overturn an established one; a positive control must be something the instrument could pass. No
praise padding — if a claim checks out, one line is enough. Spend the words on what does not.
