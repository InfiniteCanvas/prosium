# Audit — "Move 2: settle the scale question once" (`docs/next-move.md`, lines 55–69)

**Auditor:** independent adversarial review, 2026-12-01. Read-only: no training launched, no
processes touched. Sources: `docs/next-move.md`, `versions/v7-lookback/README.md`,
`versions/v6-cot/README.md`, `versions/v1-two-stage-pass-through/README.md`,
`runs/v7-lookback/small/{config.json,train.log,log.jsonl}`,
`runs/v5-long-orth/{config.json,train.log}`, `runs/v5-arms/f7-orth-wnorm/{config.json,train.log}`,
`runs/v6-scalar-stop/{direct,big}/*`, `experiments/train/{probe_cot_pair.py,probe_loop_reads.py,synth_math.py}`,
`docs/findings.md` §13. Statistics computed with `.venv/bin/python` (exact Clopper–Pearson and
Fisher; scripts in `/tmp/stats_audit.py`).

## Verdict

**Move 2 as written cannot produce a trustworthy answer.** It is a single underpowered run
whose instrument is not held out (the probe problems are in the training data), whose only
comparator is a different architecture at a different step count and a different data budget,
whose configuration is not specified anywhere in the repo, and whose decision rule has no
defined threshold. A "no change" result would not falsify "scale matters" (the run is far
below the scale and data where the project's own reference shows the effect), and a "change"
result is confounded with memorisation of the 90,000-prompt synthetic space. **The run would
cost 4–10 h and buy a number that cannot be interpreted in either direction.** Fixing it to
produce a *bounded* answer costs ≈16 h; settling the user's instinct is not affordable on this
box at all (≈1,400 days at the reference scale).

---

## BLOCKING findings

### B1. The instrument is not held out: the probe measures retrieval of training prompts
`probe_cot_pair.py` draws problems from exactly the generator the training corpus comes from:
10 rules × seeds `000–999` × `k ∈ [2,10]` = **90,000 direct prompts**; the probe uses
`rng.randrange(1000)` and the same 10 rules, with no exclusion of anything seen in training.
I sampled the real generator (`synth_math.SynthMathGenerator`, `FORCE_DIRECT=True`) to
measure the overlap:

```
docs=11,071,813  bytes=600.0MB  mean doc=54.2B
direct-format docs: 18.01% of docs (11.3% of bytes)   # answer_pair 12% + chain 6% become direct
prompt space = 90,000
 78.6MB seen  ->   261,241 direct docs -> lambda =  2.90 exposures/prompt -> P(prompt seen)= 94.5%
 524.3MB seen -> 1,742,602 direct docs -> lambda = 19.36 exposures/prompt -> P(prompt seen)=100.0%
```
Both arms of the comparison train on this corpus:
- the 32.8M baseline (`runs/v7-lookback/small`: `MixedCorpus weights: synth=1.000`, 2,400
  steps × 32,768 B/step = **78.6 MB**) already sees **94.5 %** of any probe prompt ~2.9 times;
- the proposed 156.6M run, if it uses the f7 shape (the only 156.6M shape in the repo),
  4,000 steps × 131,072 B/step = **524 MB**, and sees every probe prompt
  **~19 times**.

A 156.6M model that memorises even ~10 % of the prompts it has seen 19 times scores
**16/160 = 10 %** — above the plan's success threshold (see B3) — **without any improvement in
one-pass composition**. The metric cannot separate "can compose" from "can recall". The
project's own instrument rules (AGENTS.md, "Probes") require a positive control and a
held-out reading; this probe has neither a held-out split nor a memorisation control.

**Fix:** carve out a held-out prompt space before generating the training corpus (e.g. reserve
seeds `900–999` or two rules such as `x*3-2` and `x*4+1`, exclude them from the corpus
filter), probe only on it, and report both in-distribution and held-out accuracy. The gap
between the two is the memorisation control. Cost: a filter in the synth corpus builder plus
corpus regeneration (CPU, minutes).

### B2. No matched control: the 32.8M vs 156.6M comparison confounds scale with ≥12 variables
The only 156.6M configurations in the repo are `runs/v5-arms/f7-orth-wnorm` and
`runs/v5-long-orth`, and they are **not** the 32.8M baseline scaled up:

| variable | 32.8M baseline (`runs/v7-lookback/small`) | 156.6M config in repo (`f7`/`v5-long-orth`) |
| --- | --- | --- |
| params | 32.8–32.9M | 156.6M (4.8×) |
| inner layers × R | 4 layers × **R=12** | 12 layers × **R=4** |
| inner pattern | `GGGA` | `GGGAGGGAGGGA` (3 GGGA cycles) |
| d_outer / d_middle / d_inner | 160 / 288 / 480 | 256 / 448 / 768 |
| middle layers | 5 | 6 |
| block size | 2048 | 4096 |
| batch × grad-accum | 4 × 4 | 4 × 8 |
| bytes/step | 32,768 | 131,072 (4×) |
| steps | 2,400 | 4,000 (1.67×) |
| bytes seen | 78.6 MB | 131 MB (small shape) or 524 MB (f7 shape) |
| bytes/param | 2.40 | 0.84 (small shape) or 3.35 (f7 shape) |
| lr | 3e-4 | 2e-4 (f7); unspecified |
| warmup frac / decay frac | 0.05 / 0.2 | 0.1 / 0.0 (f7 600-step arm); 0.1 / 0.2 (`v5-long-orth`); unspecified for Move 2 |
| corpus | synth only, 2 GB | mixed corpus in the f7 config; direct-only must be re-specified |

The *loop's serial depth* — the mechanism Move 2 is supposed to test — changes from 12 passes
to 4, and the inner stack from 4 layers to 12: a scale-up is not the only change, it is one of
a dozen. AGENTS.md's own rule ("match the regime … compare at matched steps only") is violated
on steps, bytes/step, LR, warmup and data budget simultaneously. The plan must add a **32.8M
arm at identical steps / bytes-per-step / schedule / data / lookback**, otherwise the result is
attributable to nothing in particular.

Worse, **the 3.1 % comparator is itself an uncontrolled A/B.**
`versions/v7-lookback/README.md` describes its baseline as `v6-scalar-stop/direct` with "one
difference: byte lookback", but `runs/v6-scalar-stop/direct/config.json` has
`inner_stop_scalar=true`, `inner_stop_global=true`, `inner_stop_argmax=true` and the log shows
`passes=2.00` at the end of training, while `versions/v7-lookback/run.sh` passes
`--inner-loops 12` and **no** stop flags (fixed R=12). So the "lookback effect" that produced
3.1 % is lookback **plus** removing the stop counter and running 6× the passes — the plan's
reference number is not a clean measurement of the thing it cites.

### B3. The decision rule is statistically unreadable at n=160
`probe_cot_pair.py` defaults to n=40 per depth × depths 2,4,6,8 = **160 trials**. (Also note
the premise in `docs/next-move.md` labels 3.1 % the "baseline"; in
`versions/v7-lookback/README.md` 3.1 % is the **lookback-W=32 arm**; the no-lookback baseline
is 0–1 %. That matters: the plan is comparing against a result whose own significance is
marginal — 5/160 vs 0/160, Fisher p = 0.061; vs 1/160, p = 0.21.)

Exact statistics for the comparator **5/160 = 3.125 %**:

```
95% Clopper-Pearson CI:      [1.0%, 7.1%]          (true value could be 1/7th to 2.3x the point estimate)
per-depth 1/40 = 2.5%:       [0.1%, 13.2%]
per-depth 2/40 = 5.0%:       [0.6%, 16.9%]
Minimum treated k distinguishable from 5/160 (Fisher, two-sided, alpha=0.05): 15/160 = 9.4%
   with Bonferroni over 4 depths (alpha=0.0125): 18/160 = 11.3%
MDE at 80% power, n=160:     11.6% (19/160) — 3.7x the comparator
Power at n=160: 6.2% true => 17.6%; 8% => 38.5%; 10% => 64.1%; 12.5% => 86.4%
Required n/arm (80% power):  3.1->6.2% (2x) = 717;  3.1->8% = 346;  3.1->10% = 203
```
The decision rule's two branches are both wrong at material rates:
- If the true accuracy is 6.2 % (a doubling — a real effect), the observed value is **≤5 %
  32.6 % of the time**, and the plan records "no scale effect".
- If the observed value is 6.2–8.1 % (10–13/160), Fisher p vs 5/160 is **0.29–0.087**: not
  distinguishable — yet the plan's rule calls it "materially above 3 %". A 9.4 % result is the
  first one that is significant, and that is 3× the comparator, not "materially above".
- The success band "materially above 3 %" and the failure band "0–5 %" **overlap** at 3–5 %.

**Fix:** pre-register the test before the run — pooled held-out accuracy, n ≥ 800 problems
(200/depth), success = 95 % CI of the 156.6M − 32.8M difference excludes 0 and the lower bound
exceeds a stated practical threshold; report the CI, not the point estimate. At n=800 and 3.1 %
control: a 2× effect is detectable with ~84 % power (normal approximation; exact 80 % needs 717/arm);
  at n=500, ~65 %. Report per-depth numbers
as secondary only (per-depth CIs at n=40 are enormous).

### B4. The run's configuration does not exist in the repo, and "fixed R" is undefined
`docs/next-move.md` specifies only "156.6M, direct-only synth, lookback W=32, fixed R, 4,000
steps". There is no launcher, config, or command for this run in `versions/`, `runs/`, or
`docs/` (the only v7 launcher, `versions/v7-lookback/run.sh`, is the 32.8M 2,400-step arm). R
matters mechanically and economically: the f7 156.6M config is **R=4** (measured 3.65 s/step,
36.6 KB/s, `runs/v5-arms/f7-orth-wnorm/train.log`: 600 steps / 36.5 min), while the 32.8M
baseline is **R=12**. At R=12 on the f7 shape the inner cost roughly triples; no measurement
exists. The plan's "~10 h" is consistent with ~9 s/step, i.e. an R=12 extrapolation (or a
contended run), and is 2.4× the measured R=4 rate (4.0–4.1 h). Batch/block/GA, LR, warmup,
data mix and data budget are all unstated, and each changes both the cost and the comparison.

**Fix:** commit the exact command and the intended `config.json` in the plan; after launch,
read `config.json` back and diff it (the project has already been burned by a launcher that
set flags it never passed). State R, bytes/step, LR/warmup, corpus and steps explicitly.

---

## MAJOR findings

### M1. The data budget makes a null uninformative
The baseline saw 2.40 B/param (78.6 MB / 32.8 M). The proposed run, depending on the unstated
bytes/step, sees **0.84 B/param** (131 MB, v7-small shape) or **3.35 B/param** (524 MB, f7
shape) — both far below the repo's own "10 B/param = first checkpoint, 20 B/param = healthy"
guidance. A null at 0.8–3.4 B/param is a null at an undertrained budget, not evidence about
capacity. To reach 10 B/param at 156.6M takes 1.566 GB = 11,947 steps at 131,072 B/step =
**11.9 h** (measured rate). Either say "at this data budget", or fund 10 B/param.

### M2. Single seed, single point, and the existing 32.8M numbers disagree by themselves
There are three 32.8M direct-accuracy measurements from three checkpoints/configs: 0/100
(v6-cot direct-only), 1/100 (v6-scalar-stop mixed), 5/160 (v7-lookback lookback). The
point estimates span 0–3.1 %; no seed replicates exist anywhere. A single 156.6M run adds one
more point with unknown seed variance. Scale is a continuous variable; one point cannot test
"scale matters", only "4.8× at this exact budget does/doesn't".

### M3. The second instrument is underpowered by the project's own rule
The plan also promises "seed R² at the answer position". `probe_loop_reads.py` fits a ridge on
the loop input; the feature dimension is `d_middle` (448 at 156.6M), so the project's own
"n ≥ 4d for any fitted probe" rule requires **n ≥ 1,792** (AGENTS.md). The probe's default is
**n=400**. The v7-lookback record already shows the damage: the same checkpoint read
R² +0.049 at n=400 and **+0.014 at n=2000** (README lines 65–70 and 109–118). At n=400 the
sampling SE of R²≈0.03 is ≈0.04, i.e. the plan's R² instrument cannot separate 1 % from 5 %
variance. Specify n ≥ 1,800 and a held-out R², or drop the instrument.

### M4. "That run never completed" is a governance failure, not a hardware one — and it will repeat
- `runs/v5-long-orth` (156.6M, f7 config): stopped at **step 9,681 of 69,580**, after
  **596.9 min**, by *user decision* (`versions/v1-two-stage-pass-through/README.md`: "Stopped at
  step 9,681 of 69,580 by user decision (2026-12-01)"). The log ends with `SIGNAL: checkpoint
  at the end of this step` and `done in 596.9 min`. No crash.
- `runs/v6-scalar-stop/big` (156.6M, R=8): stopped after **28 steps / 9.0 min** because its own
  diagnostic alarmed (`passes=n1:5.54…`, stage-1 p 69 % at the cut). Deliberate abandonment.
- Kernel journal since 2026-11-30: **no oom-kill anywhere, and no NVRM error during either run**
  (the only NVRM line is Nov 30 06:26, which falls between the two: after the 9-min v6 arm,
  before the 10 h long run). So the failure mode to fear is *preemption*, not
  memory: a 156.6M run is expensive enough that it gets stopped for the next experiment.

This is also a scheduling problem: the plan says Move 2 runs "in the background while Move 1 is
built". Move 1's first RLVR run needs the same GPU; the box measurably halves throughput when
two memory-resident jobs share it (38→19.5 KB/s in `runs/v5-long-orth/train.log`), and
AGENTS.md records a 2026-11-26 precedent where a concurrent job killed a 53 GiB training run.
If Move 2 runs, it must be a protected `systemd-run --user` unit with a pre-registered
stop condition, not a background `nohup`.

### M5. Endpoint-only measurement cannot distinguish "not reachable" from "not yet"
The plan measures accuracy at the end of 4,000 steps only. The baseline model itself is still
improving at 2,400 steps (bpb 0.5343 on the last eval), and the 156.6M f7 arm improves from
eval bpb 1.96 at step 399 → 1.87 at step 599. A single endpoint on an undertrained model is the
"read the curve off one point" error AGENTS.md documents. **Fix:** probe every checkpoint
(e.g. 1k/2k/3k/4k, ckpt_every 1,000) and report the trajectory; the *slope* is more
informative than the endpoint.

### M6. The probe lost its documented parse guard
`versions/v6-cot/README.md` (line 41) says `probe_cot_pair.py` "prints raw generations before
any accuracy number, which is the guard that would have caught the earlier 0 %/0 % probe bug."
The current code prints no raw generations (`grep` for `print` in the file: only the table). A
generation that fails to parse is indistinguishable from a wrong answer, which is exactly the
failure class the project already suffered. **Fix:** print 3 raw `(prompt, generation, want)`
lines per depth before the table.

---

## MINOR findings

- **"Depths 2–8"** is implemented as depths **2, 4, 6, 8** only; the plan should say so.
- **"Every number in this project is from a 32.8M model"** (next-move line 57) is false: bpb,
  loop-ablation and entity-margin numbers exist at 156.6M (`runs/v5-long-orth`,
  `runs/v5-arms/f7-orth-wnorm`, `versions/v1-two-stage-pass-through`). The direct-form claim
  is the part that is only 32.8M — say that.
- **The 3.1 % figure has no stored artifact.** It appears only as prose in
  `versions/v7-lookback/README.md` and a commit message; no probe log, JSON, `n`, or per-depth
  counts were committed. 3.1 % is consistent with 5/160 but the denominator is inferred; a
  result this load-bearing needs the probe output saved next to the README.
- **Param label inconsistency:** the v7-small log says `params=32.9M`, docs say 32.8M.
- **The comparator's own effect is marginal:** 5/160 vs 0/160 is Fisher p=0.061. The plan
  treats 3.1 % as a solid reference point; it is a single 160-problem sample whose CI includes
  the 1 % baseline.

---

## Throughput: what the run actually costs

Measured 156.6M rates on this box (same `v5-small` trainer, 131,072 B/step, block 4096,
bs4×ga8, R=4):

| source | wall clock | steps | s/step | throughput |
| --- | --- | --- | --- | --- |
| `runs/v5-arms/f7-orth-wnorm/train.log` | 36.5 min | 600 | 3.65 | 36.6 KB/s |
| `runs/v5-long-orth/train.log` (9,682 steps) | 596.9 min | 9,682 | 3.70 | 35–38 KB/s |
| same, while a second job shared the GPU (steps 9,200–9,600) | — | — | ~6.7 | 19–20 KB/s |

So for the f7 shape (R=4): **4,000 steps = 4.0–4.1 h**, not 10 h. The plan's ~10 h is only
reachable with (a) R≈12 (inner cost ≈2–2.5×, unmeasured), (b) a concurrent job (7.5 h), or
(c) a much smaller bytes/step at poor utilisation. Since R and bytes/step are unspecified
(B4), the honest cost range is **4–10 h**, with 4 h measured and 10 h extrapolated.

What the previous 156.6M attempts did: 9,681 steps in 10 h (stopped by user decision), and 28
steps in 9 min (stopped by its own alarm). Neither was an OOM or a driver failure.

---

## Is the experiment decisive? (Q4)

**No, in both directions.**

- **A null (0–5 %) does not falsify "scale matters".** It bounds it to "≤156.6M at 0.8–3.4
  B/param, one seed, one architecture point". The project's own reference (Cartesia
  `hnet_2stage_L`, 1.75B params, ~400 GB of data) is 11× larger in parameters and ~500–760×
  larger in data than this run; at measured throughput (36.5 KB/s at 156.6M, scaling ≈1/params)
  reproducing the reference scale is **≈1,400 days**. Even 400 GB at 156.6M rates is **127 days**.
  No affordable run on this box can reach the regime where the reference shows a load-bearing
  deep stack, so "one-pass composition is not scale-reachable" is not testable here in general.
- **A positive result is confounded.** A rise over 3.1 % is indistinguishable from (i)
  memorisation of the 90k-prompt space (B1: 19 exposures/prompt at the proposed budget), (ii)
  6.7× more data seen (or a different data/param ratio), and (iii) the R/layer redistribution
  (B2), none of which is "scale".
- **The mechanism evidence points away from a pure-scale fix.** `docs/findings.md` §13: the
  chunk state does not carry the seed (byte-embedding probe R² 0.984 vs chunk 0.025); adding a
  byte lookback raised seed R² at the answer position 4.3× (0.011→0.049 at n=400; 0.014 at
  n=2000) and direct accuracy to 3.1 %, but routing still fails and the pass curve is flat. The
  failure is a readout/routing/objective problem, not obviously a capacity ceiling — and a
  4.8× parameter increase with the same objective does not address it.

**Minimum scale that would make the test informative:** either
1. a **matched 2-point test** (32.8M vs 156.6M, identical steps/bytes-per-step/schedule/data,
   held-out probe, ≥2 seeds): detectable ≥2.6× effect if n≈800/arm; cost ≈**12–16 h** — this is
   the only affordable design that supports a *bounded* claim; or
2. a **3-point trend** (e.g. 32.8M / 110M / 350M at 10 B/param, 2–3 seeds, held-out probe):
   ≈**8.5 days** — the minimum for any claim containing the word "scale"; or
3. the **reference regime** (≥1.75B, ≥100–400 GB): **months to years** — unaffordable.

Move 2 is option 0: one point, no control, no held-out probe. It is not on that ladder.

---

## What a trustworthy version would cost

**Cheap version (bounded claim, ~0.7 day):** two scales × two seeds, all at 4,000 steps ×
131,072 B/step (524 MB, matched steps and tokens), lookback W=32 both, direct-only synth
corpus with seeds 900–999 (or two rules) held out of training, probe on the held-out set with
n=800 pooled (200/depth), report the 156.6M − 32.8M difference with a 95 % CI, plus
in-distribution accuracy as the memorisation control.

| item | cost |
| --- | --- |
| 32.8M × 2 seeds, 4,000 steps at 131,072 B/step | 2–4 h/seed (est.) → 4–8 h |
| 156.6M × 2 seeds, 4,000 steps | 4.1 h/seed → 8.2 h |
| held-out corpus filter + probe (CPU + short GPU forwards) | < 1 h |
| total | **≈13–17 h** |

**Proper matched-tokens version (10 B/param, 3 seeds):** 32.8M 2.3 h/seed + 156.6M 11.9 h/seed
→ 42.5 h + eval ≈ **1.8 days**; powered at n≈800 to detect a 2× effect. This is the cheapest
design that can say anything about capacity rather than memorisation.
**3-point trend:** ≈8.5 days. **Reference scale:** ≈3.9 years. Pick 1 or 2; nothing above is
compatible with "one run while Move 1 is built".

---

## Recommendation

1. **Do not launch Move 2 as written.** It is 4–10 h for an unreadable number.
2. If the scale question must be touched now: run the cheap version above (~13–17 h,
   two scales, two seeds, held-out probe). If the 32.8M/156.6M difference is under ~2.6×, the
   honest conclusion is "no effect detectable at this budget and size" — not "scale does not
   matter".
3. Otherwise put the GPU into Move 1 (chain RLVR), which has a measured 95 % behaviour to
   reinforce, and revisit scale only with a matched ladder (option 2) — the only version whose
   result could change the programme.
4. If Move 2 is run anyway despite this audit, the minimum non-negotiable changes are: held-out
   prompt split (B1), matched 32.8M control arm (B2), n≥800 and a pre-registered CI-based
   decision rule (B3), a committed config with R/bytes-step/LR stated (B4), 2 seeds, and
   per-checkpoint probes (M5). Without those, the run cannot be cited for anything.