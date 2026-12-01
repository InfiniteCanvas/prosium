# Strategy audit — `docs/next-move.md`

**Date:** 2026-12-01. **Scope:** premise and priorities (adversarial), not implementation details.
**Read:** `docs/next-move.md` (full), `docs/findings.md` §13, `versions/README.md`; cross-checked
`docs/architecture-sweep.md`, `AGENTS.md`, `versions/v7-plan.md` and its 2026-12-01 audit, the
version folders/READMEs that carry the claims (v1, v6-scalar-stop, v6-cot, v7-lookback; v7-recon via
`findings.md` §13), the run `config.json`/`train.log` files, `probe_cot_pair.py`,
`probe_direct_errors.py`, `probe_loop_reads.py`, `synth_math.py`, `docs/training-harness.md` Block C
and `docs/eval.md`. Numbers labelled *computed* come from `/tmp/audit_numbers.py` (read-only, run
against the repo's own generator, configs and logs).

**Verdict, blunt:** do not run this plan as written. The central bet is a hypothesis the project's
own evidence does not distinguish — and in one place contradicts. Move 1 is cold-start-dead and
targets a data format that does not exist in the repo. Move 2 is a four-way confounded single run
that spends the project's scarce scale budget on a disposable synthetic model. The plan abandons
the project's stated target without saying so and ignores the 75.3M product model that finished
training. Move 3 is the only part I would keep. The one experiment the plan needs is the
one it explicitly excludes.

## 1. The five questions, answered

### Q1 — Is the bet actually supported? No.

The plan's bet (`next-move.md:112-118`) says "the loop's failure and the direct form's failure are
the same fact seen twice: … a computation that needs several internal steps gets externalised into
tokens rather than composed in one pass." That is an inference over two differently-confounded
measurements, not a measured fact:

- **The loop-side measurement is redundancy, not capability.** "Loop compiles away" is a marginal
  ablation in a model whose byte path already predicts the next byte; finding 8 shows the chunk
  path is a semantic by-product the byte head never needed for local prediction. A loop that is
  bypassed by a cheaper route is not evidence that a loop cannot compute.
- **The direct-side measurement is confounded three ways.** (i) The answer needs a seed that the
  loop's input provably does not carry — seed R² 0.025 linear / 0.001 MLP on the loop input, 0.984
  on the byte embedding (`findings.md:1360-1389`); (ii) the direct-only run that produced the 0%
  number did *not* run 12 loop passes — its config sets `inner_stop_scalar/global/argmax` and its
  `train.log` ends at `passes=2.00` (see M1); (iii) it trained for 2,400 steps = 78.6 MB = 2.4
  bytes/param, one-eighth of the project's own 20 B/param guidance.
- **The "same fact" is not required.** Finding 8 in `findings.md` already explains both phenomena
  without externalisation: the loop is bypassed because the byte path serves next-byte prediction,
  and the direct form fails because the operand/state path is the byte stream, not the chunk state.
  Both are routing facts. The plan chooses the externalisation story over the routing story the
  project itself established.

**Experiment that would distinguish them.** The distinction is (a) the loop is capable but
out-competed for serial work vs (b) serial composition in weights is genuinely unavailable. The
test is a 2×2, all four cells needed: **token channel present/absent × serial resource
normal/shallow-outer-stack**, on a task whose depth exceeds the outer stack. Measure the loop's
gate-zero ablation, the forced pass curve, and exact match in each cell. If the loop becomes
load-bearing only in the answer-only + shallow-outer-stack cell, the loop was capable and under-used
(a); if it stays idle there, one-pass composition in weights is the limit (b). No existing
measurement populates that missing cell:

| run | token channel | serial resource | operand readable by loop? | verdict |
| --- | --- | --- | --- | --- |
| v1–v6 loop ablations | present (LM) | 14-layer outer stack + byte path | no (R² 0.025) | loop redundant |
| v6 "token escape hatch" | absent | **14-layer outer stack** (own README: a depth-8 task can be composed inside it) | no | confounded, admitted in `versions/v6-scalar-stop/README.md:184-188` |
| v6 direct-only | absent | 14-layer outer stack | no | 0%, but 2 loop passes and 2.4 B/param |
| v7-lookback | absent | 14-layer outer stack | marginal (R² +0.014 at n=2000) | 3.1%, loop ablation +0.0000 |

The plan itself states the condition for reopening the loop ("a graded task where the loop is the
only serial resource and the pass curve is measured on it", `next-move.md:92-94`) and then declares
it unmet and excludes it. That is the experiment the bet needs; excluding it leaves the bet
untested. Note `AGENTS.md` itself names this experiment as "the one loop experiment still worth
running"; the plan does not run it.

### Q2 — Is a cheaper decisive experiment being missed? Yes, several; ranked below.

| # | experiment | cost | what it settles | info/hour |
| --- | --- | --- | --- | --- |
| 1 | Forced-R accuracy sweep + depth-1/"one-step-from-supplied-operand" controls on the **existing** checkpoints (R ∈ {1,2,4,12}; lookback on/off) | <2 h, no training | whether "depth in weights doesn't work" has ever actually been tested; whether one step works and only composition fails; whether v7's +3.1% is passes or lookback | highest |
| 2 | Continue the existing 32.8M direct-only run to ~8-12 B/param with the loop **fixed at R=12** (and an R=2 matched arm) | ~3-5 h | whether 0% is a training-budget + halting artifact; directly falsifies or supports the plan's premise | very high |
| 3 | Answer-only task with **depth > outer stack** and a **shallow outer stack** (the missing 2×2 cell), loop-only vs byte-path control | ~half a day incl. config/task work | the actual distinguishing experiment for (a) vs (b) | high strategic value, medium setup cost |
| 4 | Tiny dense model of equal depth on the same direct-only task | ~1-2 h, 2,400 steps | whether one-pass failure is loop-specific or a general 32.8M capability limit | medium |
| 5 | Oracle/teacher-forcing upper bound: give the model the penultimate value / one intermediate and ask for the final step | <1 h | separates "cannot compose" from "cannot do the arithmetic at all" | high, and part of #1 |
| 6 | 156.6M single synth-only run (the plan's Move 2) | 4-10 h, one seed | confounded; cannot attribute to scale | low |
| 7 | RLVR build + first run (the plan's Move 1) | 1-3 days; no code exists | cold-start-dead (B2); nothing to learn from | lowest |

Run #1 tomorrow morning; run #2 in the afternoon. The plan runs neither and jumps to #6 then #7.

### Q3 — Is "the model externalises computation into tokens" a theory or a description? A description, and a misleading one.

Tokens are the output; the model does not "choose" to externalise a computation it cannot do. The
measured fact is:

- chain form: k+1 sequential next-byte predictions, each conditioned on the previous value **present
  in the context**; per-step accuracy implied by 95% over depth 8 is ~99.4%, i.e. one step per
  forward pass is easy;
- direct form: one prediction requiring k composed operations in a single forward pass, with no
  intermediate write and no operand in the internal chunk state.

The simpler explanation is information availability: the token stream is the only writable memory
in the system (the architecture's internal state does not carry the operand — finding 8). The
chain does not externalise a computation; the *format* writes the intermediate values down, and
the byte path reads them back. That framing has a different implication: **compression toward
fewer intermediates is exactly the one-pass composition the model cannot do**, so RLVR cannot
teach it from a zero-accuracy starting point. (This is developed in B2.)

The vocabulary matters because it smuggles the remedy. "Externalisation" suggests a strategy that
can be trained away with a length penalty; "the only writable memory is the token stream" suggests
you must either give the model internal operand access or accept tokens as the reasoning substrate
and optimise the protocol. The plan never tests which one it is.

### Q4 — What would falsify the whole plan cheaply, and does the plan run it first? No.

The plan's own falsifier is the 156.6M run (`next-move.md:117-118`): "the bet is wrong if the
156.6M run moves direct accuracy sharply." That costs 4-10 h, changes size, lookback, halting and
data at once, and has no matched 32.8M control, so a sharp move cannot be attributed to scale.

The same falsifier at 32.8M costs ~3-5 h and is clean: train the direct form longer (8-12 B/param)
with the loop actually forced to use depth (R=12), and measure exact match at depths 1-8 plus a
depth-1 control. If direct accuracy rises above ~15-20% under either longer training or forced
depth, "one-pass composition is hard at this size and budget" is false, and the entire
"depth-in-tokens is the only route → RLVR on compressed chains" direction collapses. The plan
does not run this before spending a day on RLVR and 10 h on a scale run.

### Q5 — Priorities: the plan spends everything on synthetic arithmetic and drops the project's stated target.

`AGENTS.md` says the first model is "~80-150M params, looped depth, dynamic encoding, emergent entity
awareness, byte-level" and that "the real open question is Q3: does the model consolidate invented
names in context?" The plan mentions none of Q3, entity awareness, chunking, roleplay or prose
quality. Worse:

- **Q3 has already been answered** (`findings.md` §5c, Block C in `training-harness.md`): no
  consolidation, but invented names are one chunk from first mention and are re-emitted 4/6 times —
  the roleplay requirement is met by a different mechanism. The plan neither cites that result nor
  reconciles `AGENTS.md`'s stale "real open question" note.
- **The project's actual objective is prose quality** (`findings.md` §6: "This is the project's
  actual objective and the least supported by the literature"), and `docs/eval.md` exists precisely
  to measure it. The plan has zero items on prose, sampling, repetition, or roleplay. RLVR on
  synthetic maths cannot move any of those metrics.
- **A 75.3M product model finished training.** `runs/hnet2-v3.log`: `params=75.3M steps=46000
  bytes/step=32768 total=1.51GB`, held-out bpb 1.3776, with both dechunk bugs fixed. It is the
  current product model, it sits inside the 80-150M target, and the plan does not mention it.
  The 156.6M scale run the plan proposes is synthetic-only and disposable — it produces no product
  model.

If the intent is a post-training reframe (which `architecture-sweep.md` anticipates if Q3 fails),
the post-training objective should be the product objective — roleplay prose, entity consistency,
invented-name handling — not synthetic arithmetic chains. As written, the plan is a new, third
programme that serves neither the product target nor the sweep's Q1/Q2.

## 2. Ranked findings

### BLOCKING

**B1. The central bet is an inference from confounded evidence, and the experiment that would make
it a fact is excluded.**
*Claim:* `next-move.md:112-118` — loop failure and direct failure are one fact; computation is
externalised into tokens.
*Flaw:* loop idling is a marginal-ablation fact in a model with a byte path that already predicts
the next byte; direct failure is a 32.8M synthetic-task fact with a loop input that does not carry
the seed (R² 0.025), a run that halted at 2 passes, and 2.4 B/param. The project's own finding 8
explains both as routing/reading, without externalisation. The four-cell test (tokens × serial
resource) that would separate (a) under-use from (b) incapacity is unpopulated; the one cell that
exists (v6 token-escape) is admitted in its own README to be confounded by a 14-layer outer stack
against depth-8. The plan excludes the experiment.
*Do instead:* run the missing cell — shallow outer stack, answer-only data, depth beyond the outer
stack, operand made readable to the loop — with gate-zero loop ablation and forced pass curve. If
the loop engages, the bet is wrong; if it stays idle, the plan finally has the clean negative it is
currently asserting. Either way, do this before RLVR.

**B2. Move 1 (RLVR on compressed chains) is cold-start-dead and targets data that does not exist.**
*Claim:* `next-move.md:20-53` — chain 95% gives reward variance; the `notation` kind already exists;
RLVR with a length term will compress reasoning; ~1 day.
*Flaw:*
1. `synth_math.py` has 15 kinds (`synth_math.py:97-113`) and **no `notation` kind**; no notation
   generator exists anywhere in the repo. The plan's "4/15 prior" is unsourced (the only occurrence
   of "4/15" in the repo is `next-move.md:49`); the measured share of docs in the `⇝` form the probe
   uses is ~5.75% (the separate `chain` kind writes a different ` -> ` form). The data for the
   target behaviour has to be built first.
2. The compressed form `f≜2x+1;f^5(13)⇛447` contains no intermediate values; emitting the correct
   final answer requires the exact one-pass composition measured at 0-3%. So the target behaviour is
   the zero-accuracy one: every sampled group is all-wrong, reward variance is zero, and the plan's
   own "near-zero variance for 500 steps" kill criterion will misfire ("fix the harness") on a
   design error. This is the same cold-start problem the earlier v7 audit already recorded as
   blocking (`versions/v7-plan.md:177-180`) and the plan itself invokes to reject direct RLVR.
3. Even on the *existing* chain, correctness is nearly saturated: at greedy 95% with K=8,
   P(all 8 correct) = 0.95^8 = **66%**, so 66% of groups carry no correctness advantage (depth 2:
   72%; depth 8: 51%) — *computed*. The only pervasive signal is the `−λ·bytes` length term, which
   will shorten chains even when shortening destroys correctness. The plan's variance argument is
   quantitatively backwards: 95% is too correct for correctness RL, not a source of variance.
4. The 24-byte vs 96-byte figure compares against a "prose form" that exists nowhere in the corpus.
   Measured: chain form is 39.8/47.5/55.3/63.1 bytes at depths 2/4/6/8, direct form 32.0 bytes;
   the real compression opportunity against the trained format is ~1.5-2.6×, not 4×, and the
   notation form still requires computing the answer.
5. RLVR samples at T=1.0, but the 95% chain number is greedy. Accuracy at T=1.0 is unmeasured; it
   should be measured before the reward design is fixed.
*Do instead:* no RLVR until (a) a target format exists in the data, (b) the model's accuracy on it
is non-zero and measured at sampling temperature, and (c) the compression-accuracy frontier is
mapped. If the goal is shorter reasoning, a supervised length-penalized chain fine-tune answers the
same question without a reward cold start. If the goal is correctness, direct RLVR is already known
to have no gradient — the plan says so itself.

**B3. Move 2 is a four-way confounded single run that spends the scale budget on the wrong model.**
*Claim:* `next-move.md:55-69` — one 156.6M direct-only synth run, lookback W=32, fixed R, 4,000
steps (~10 h), "settles the scale question".
*Flaw:*
1. Against the 32.8M direct-only baseline it changes **size** (4.8×), **lookback** (off → W=32),
   **halting** (adaptive ~2 passes → fixed R), and **data budget** (78.6 MB → 524 MB at the big
   config's 131,072 B/step). A rise is not attributable to scale; a null cannot rule scale out. The
   project's own sweep controls — fixed data, matched tokens-per-parameter, three seeds
   (`architecture-sweep.md:20-33`) — are all violated. There is no matched-data 32.8M arm (16,000
   steps, ~4 h at the measured rate) and no seed replication.
2. Budget: at the project's big-config 131,072 B/step the run sees 524 MB = 3.35 B/param; at the
   direct-run 32,768 B/step it sees 131 MB = 0.84 B/param. The plan does not state which. Even the
   larger figure is 6× below the project's own 20 B/param healthy line and 2.4× below the existing
   156.6M v1 run's 1.27 GB (8.1 B/param). "Direct accuracy stays 0-5%" at 3.35 B/param cannot
   separate scale from undertraining; the 3% decision threshold is at the measurement floor.
3. The claim "every number in this project is from a 32.8M model" (`next-move.md:57-59`) is false:
   v1 is 156.6M and ran 9,682 steps (1.27 GB, 8.1 B/param; `runs/v5-long-orth/train.log`), and it is
   the run that produced the central loop finding. `hnet2-v3` is 75.3M / 46,000 steps / 1.51 GB
   (20.0 B/param), held-out bpb 1.3776. There is also a 94M dense baseline and a 58M v2. What is
   missing is direct-form accuracy above 32.8M, not "all scaling evidence".
4. The proposed 4,000-step run is **smaller than training that already exists**: v1 did 9,682 steps
   at the same 131,072 B/step in 596.9 min. The measured rate implies 4,000 steps ≈ 4.1 h, not
   10 h; either the plan's cost is inflated or its bytes/step differ from the config it names.
5. One seed. The plan's own sweep says effects at this scale need 3 seeds and two sizes for a trend
   (`architecture-sweep.md:31-46`); a single point is a coin flip.
*Do instead:* if scale is the question, resume/complete the existing 156.6M **mixed-corpus** run
(the `v6-scalar-stop/big` config already exists: 156.6M, 131,072 B/step, 6,000-step plan, 16.3 GB
target) with the fixed dechunk, and probe direct/chain on its checkpoints — that produces the first
156.6M product model *and* the scale data, instead of a disposable synth-only model. If the
direct-only question is the goal, run 32.8M at matched data (16k steps, ~4 h) and 156.6M at ≥8k
steps with 2-3 seeds and a no-lookback fixed-R arm. Do not call a four-way change "settling scale".

**B4. The plan abandons the project's stated target without saying so and ignores the finished
product model.**
*Claim (implicit):* RLVR on synthetic maths is the productive path.
*Flaw:* `AGENTS.md`'s target is an 80-150M looped byte model with emergent entity awareness; its
"real open question" is Q3. The plan covers none of that and never flags the pivot. Meanwhile Q3 is
answered in `findings.md` §5c (no consolidation, but invented names are one chunk from first mention
and re-emitted 4/6 — the requirement is met), the actual objective is prose quality (`findings.md`
§6, `eval.md`), and a 75.3M product model with fixed dechunk just finished
(`runs/hnet2-v3.log`: 46,000 steps, 20.0 B/param, held-out bpb 1.3776). If the project is pivoting
to post-training, the target should be the product objective (roleplay prose, entity consistency,
invented names), not synthetic arithmetic; if the user's scale instinct is the driver, the 156.6M
run should be on the product corpus. As written the plan is a third programme that serves neither
goal — and it never asks the user to choose.
*Do instead:* put the decision to the user explicitly: (A) product programme — evaluate `hnet2-v3`
with `docs/eval.md`, scale to 80-150M on the mixed corpus, decide the loop's fate, run the entity
benchmark; or (B) architecture science — run the missing 2×2 experiment and the sweep's Q1/Q2
controls. Do not run a synthetic RLVR programme under a roleplay project's name.

### MAJOR

**M1. The "12 passes" claim is false, and the v7-lookback A/B is confounded.**
*Claim:* `versions/README.md:31-33` and `findings.md:1330-1332` — direct fails "with twelve inner-loop
passes available"; `versions/v7-lookback/README.md:44-56` — the A/B differs by "one difference: byte
lookback", with both arms at "fixed R=12, no gating".
*Flaw:* the v6 direct-only run that produced 0% has `inner_stop_scalar=true`, `inner_stop_global=true`,
`inner_stop_argmax=true` in `runs/v6-scalar-stop/direct/config.json` and ends at `passes=2.00` in
`runs/v6-scalar-stop/direct/train.log`; the n1..n12 numbers in its eval line are a forced loss sweep,
not the model's inference. It did **not** run 12 passes. The only direct-only run that actually used
R=12 is the v7-lookback treatment (stop flags off), which scored 3.1% — but its baseline is the v6
direct run at 2 passes, so the +3.1% change is lookback **plus** 2→12 passes, not one difference.
The seed-R² improvements (+0.011 → +0.049 at 400 sequences, then +0.014 at n=2000) are also measured
under different pass regimes. The plan's inference "the loop ran and did nothing" is therefore not
supported by a clean measurement.
*Do instead:* run the direct probe on the existing checkpoints with forced R ∈ {2,4,12} (override
`inner_stop_scalar` in the probe config; minutes) and with lookback on/off; retrain a fixed-R=12
no-lookback baseline (2,400 steps, ~34 min) if the v7 claim is to be used; report effective passes
next to every direct/chain number.

**M2. The evidence record contradicts itself; the plan cites a stale findings file.**
*Flaw:*
- `findings.md:1412-1418` ends saying the byte lookback is "the untested fix", but `v7-lookback`
  ran it and is closed (next-move cites its +0.014). The plan treats the stale text as current.
- The direct-only run is described as 1,000 steps / bpb 0.576 (`versions/v6-cot/README.md:21-23`,
  `versions/README.md:33-35`) and as 2,400 steps / bpb 0.520 (`findings.md:1330-1332`); the actual
  log is 2,400 steps, eval bpb 0.5314, step bpb 0.5201. The 1,000-step figure is untraceable.
- "Every number … is from a 32.8M model" vs v1 156.6M (9,682 steps), hnet2-v3 75.3M, 94M dense,
  58M v2.
- `versions/README.md:18` still says v7-lookback "running"; the plan says closed.
- `AGENTS.md` says Q3 is the real open question; `findings.md` §5c says it is answered.
- "10 stopping rules" is not reconstructible from the folders: I count 9 (ACT, price conditioning,
  four counter variants, ramp, convergence, correctness); the plan's preface claims every number is
  cited, and this one is not.
*Do instead:* one status table (run, config hash, size, steps, bytes, B/param, effective passes,
result, status), written from `config.json`/`train.log`, and make it the single source of truth.
Update `findings.md` §13 and the `AGENTS.md` Q3 note, or the next plan will be built on another
stale sentence.

**M3. The schedule and cost plan ignore the box and the missing stack.**
*Flaw:*
- There is **no GRPO/RLVR implementation** in the repo (grep over `experiments/`, `tools/` and
  `pyproject.toml` finds only the word in docs). "~1 day" omits T=1.0 sampling, byte-level parsing,
  verifier integration, group baseline, KL, eval harness, and the RL diversity early-stop that
  `docs/eval.md` §6 already specifies as mandatory. This is a 2-3 day build whose first run mostly
  debugs the harness.
- "Move 2 runs in the background while Move 1 is built" conflicts with the project's own rule: one
  memory-resident job at a time; a second run alongside a training job has already destroyed a run
  on this box (`AGENTS.md`, memory section). A 156.6M training job plus RLVR sampling/eval on the
  same GPU must be scheduled serially, with `systemd-run` and a config/ps verification, not assumed.
- Move 2's ~10 h estimate contradicts the measured 156.6M rate (v1: 4.1 h for 4,000 steps at
  131,072 B/step); either state the bytes/step and expected bytes, or do not schedule against it.
*Do instead:* scope the RLVR build honestly (2-3 days), run the inference-only diagnostics first
(hours), and make the training runs serial with the project's launch discipline.

### MINOR

**m1. Probe precision and thresholds.** The headline accuracies are 100-sample probes (25/depth):
95% has a 95% CI of 88.8-97.8%, 1% has 0.2-5.4%, and depth-8 92% has 75.0-97.8% — computed. The 3%
and 20% decision thresholds are inside or adjacent to that noise. Report n≥400 for headline claims
and pre-register effect sizes; otherwise "scale moved it sharply" is unfalsifiable.

**m2. The "4/15 prior" and "notation kind" are fabricated.** `synth_math.py` has no notation kind;
the only "4/15" in the repo is the plan's own sentence. Delete both and rebuild the target-format
measurement from the generator that exists.

**m3. Terminology is doing argumentative work.** "Externalises computation into tokens" and "the
loop is a training-time scaffold" are descriptions, not mechanisms. State them as operational
claims ("the internal state does not carry operand X; the token stream does; therefore …") and test
the prediction. Otherwise the plan's causal story is unfalsifiable by construction — which is the
opposite of what its title ("The bet, stated so it can be wrong") promises.

**m4. What the plan gets right.** Move 3's probe rules (positive control, n≥4d, check config.json)
are correct and already partly encoded in `AGENTS.md`; the refusal to build another halting variant
is consistent with the evidence; the chain-first intuition (don't RL from 0% direct accuracy) is
correct, it just doesn't survive the compression form. Keep the habit of pre-registered kill
criteria.

## 3. What I would do instead (order of work)

1. **Stop the plan.** Do not start the 156.6M synth run or the RLVR build.
2. **Run the cheap diagnostics (today).** Forced-R direct accuracy (R=2/4/12) and depth-1/one-step
   controls on `runs/v6-scalar-stop/direct/ckpt_0002400.pt`, `runs/v6-scalar-stop/ramp/ckpt_0002400.pt`
   and `runs/v7-lookback/small/ckpt_0002400.pt`; with lookback on/off. Pre-register the decision:
   direct accuracy rising above ~15-20% at any R kills the plan's premise; ≤3% keeps it alive for a
   fair test.
3. **Run the missing training falsifier (half a day).** Continue the 32.8M direct-only run to ~10
   B/param with the loop fixed at R=12, with an R=2 matched arm; if direct accuracy still ≤3%, the
   plan's premise is finally established rather than assumed.
4. **Then run the 2×2 distinguishing experiment** (shallow outer stack, answer-only, depth beyond
   the stack, readable operand) before any RLVR. This is the experiment the bet actually needs, and
   it is the one the plan excludes.
5. **Fix the record** (status table, findings §13, AGENTS Q3 note, pass counts, "32.8M" claim) and
   **ask the user to choose the programme**: product (hnet2-v3 → 80-150M mixed run + eval.md) or
   architecture science (Q1/Q2 sweep + the 2×2). Only after that choose RLVR — if at all, and only
   with a target format whose accuracy and variance have been measured.

## If I had to run one experiment tomorrow, it would be …

… the **forced-depth direct-composition test**, as a single campaign on the existing 32.8M
checkpoints: continue the direct-only run to ~10 B/param with the loop fixed at R=12, with an R=2
matched arm, then evaluate exact match at depths 1, 2, 4 and 8 under forced R ∈ {2, 12}, with a
depth-1 / "one-step-from-supplied-operand" control and the corpus's exact prompt format. It costs
half a day, needs no new architecture, no reward model and no 156.6M run, and it is the smallest
experiment that can falsify the plan's load-bearing premise — that one-pass composition is hard at
this size and budget. Pre-register the rule: if direct accuracy rises above ~15-20% under either
longer training or forced depth, "depth in tokens is the only route" is false and the RLVR
programme must not start; if it stays ≤3%, the premise survives its first fair test, and the next
spend is the shallow-outer-stack experiment that AGENTS.md itself calls the one loop experiment
still worth running — not a day of RLVR and 10 h of synthetic scale. Nothing else in the plan is
worth starting before that half-day result exists.