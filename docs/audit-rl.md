# Audit — Move 1, "build RLVR on the chain" (docs/next-move.md:20–53)

**Verdict up front: Move 1 as written does not survive.** The core idea — GRPO on the model's own
chain outputs with a length pressure — is defensible in weakened form. Everything that makes the
plan sound quantified does not: the 95% base rate is a **greedy argmax** number, not a
temperature-1.0 sampling rate; the GRPO arithmetic in the plan is wrong in both directions; the
reward's global optimum is the **bare answer**, not the notation; the `notation` kind **does not
exist**; `24 vs 96` is wrong twice; λ has no safe value and a blank completion outranks a correct
chain for λ > 1/(B−1); and the cost is days, not ~1 day, because no sampler for this checkpoint
exists.

**Method.** Read `docs/next-move.md`, `docs/findings.md` §13, `versions/v7-recon/README.md`;
`synth_math.py`, `probe_cot_pair.py`, `hnet_v5.py`, `train_v5.py`, `incremental_v5.py`,
`generate.py`; logs `runs/v6-scalar-stop/ramp/{train.log,log.jsonl,config.json}`. CPU-only probes
with `.venv/bin/python` (20,000 generated synth docs; checkpoint config/state-dict load; parser and
reward arithmetic). I did **not** run the model: CUDA init fails in this session (torch error 304,
observed), and the box has live multi-hour runs — no GPU work attempted, no process touched. Every
number below comes from a command shown here or a cited line. Things I could not measure are
listed at the end.

---

## BLOCKING

### B1 [BLOCKING] The 95% is greedy; the plan uses it as a T=1.0 per-sample rate
**Claim:** next-move.md:26–29 — "At 95% chain accuracy, groups contain both successes and failures",
so 95% is the per-sample success probability for GRPO.
**Evidence:** `probe_cot_pair.py:59–69` decodes with `logits[0,-1].argmax()` — greedy, no
temperature, no `multinomial`. The findings §13 table is that probe. No T=1.0 sampler exists for
this checkpoint: `incremental_v5.generate_bytes` (incremental_v5.py:204) requires
`model.supports_incremental`, which is **False** here — `mixer_kind="gdn"`, `mixer_pattern="GGGA"`
(`runs/v6-scalar-stop/ramp/config.json`) ⇒ `hnet_v5.py:901–903`; `train_v5.py:722–725` disables
sampling for exactly this case. `generate.py:37–53` loads hnet2 / dense-loop / 1-stage models, not
`HNetV5ByteLM`. So the sampler has to be written and its rate has never been measured.
**Why it matters:** the only checkpoint datum bearing on sampling is `heldout_synth_bpb = 0.48469`
bits/byte (`runs/v6-scalar-stop/ramp/log.jsonl`, step 2399). A correct k=8 chain completion averages
51 B (measured; max 52). Exact-sample probability at T=1.0 is ∏p_i; at the eval average that is
2^(−0.485·51) ≈ 2^(−24.7) ≈ 4e−8. P(sample exact) = 0.95 would need ≤0.0015 bits/byte on those
bytes. Chain-specific CE is unmeasured, but the gap is 300× in bits/byte, so 95% cannot be assumed
from a greedy number.
**Fix:** implement a full-forward T=1.0 sampler for this checkpoint (the only option today),
generate K=8 for ≥100 prompts, log per-sample exact and parse-failure rates, and put the measured
p into the group arithmetic before any GRPO claim. If p_sample is low, the problem is variance and
the run needs many more than 8 samples per prompt.

### B2 [BLOCKING] The GRPO arithmetic contradicts the plan's own numbers
**Claim:** next-move.md:26–29 — "GRPO needs non-zero reward variance… at 0–3% direct accuracy, most
groups are all-zero and the advantage vanishes — measured, the direct form is exactly the case
where RLVR has nothing to learn from. At 95% chain accuracy, groups contain both successes and
failures."
**Evidence (binomial, K=8, computed):**
- p=0.95: P(all correct)=0.95⁸=**0.6634**; P(all wrong)=0.05⁸=3.9e−11 ⇒ **66.3% zero-variance
  groups**, 33.7% informative. P(exactly one failure)=8·0.95⁷·0.05=**0.279** — the accuracy signal
  is a single failure in 28% of groups and *nothing* in 66%.
- p=0.03 (the "no gradient" case): P(all wrong)=0.97⁸=**0.7837** ⇒ 78.4% zero, **21.6%
  informative** — only 1.56× worse than 95%. "Exactly the case where RLVR has nothing to learn
  from" is false: a 3% arm has 21.6% of groups carrying a gradient; with K=8, one success in five
  groups is enough for GRPO.
- With the plan's actual reward (λ>0) the 66.3% figure is not even the operative one: all-correct
  groups get advantage from *length* differences. The plan never reconciles its correctness
  binomial with its own length term.
**Fix:** compute P(0 successes), P(0 failures), P(single outlier) from measured p; pick K and
prompts/step from those numbers. State which signal the run is exploiting: at 95% accuracy the
headroom is 5 pp, so this is mostly a **length** run, not an accuracy run.

### B3 [BLOCKING] The reward cannot select the notation form; its optimum is the bare answer
**Claim:** next-move.md:36–38 — "RLVR with a length term is the mechanism that would make the model
prefer the compressed form, because both forms verify identically and one is cheaper."
**Evidence:** reward `1[parsed==verified] − λ·bytes` with the existing parser (last/first 1–4-digit
number, `probe_cot_pair.py:109,116`) gives the *same correctness* to `"447\n"` (4 B), `"⇝447"` (3 B),
`"13→…→447"` (30–64 B) and `"f≜2x+1;f^5(13)⇛447"` (22 B). The reward therefore orders them strictly
by bytes: the shortest correct completion wins, and it is the **direct answer** (measured direct
completion: mean 3.9 B, max 4 B; the direct arm already scores 1% greedy). The notation is 5.5×
longer than that optimum and the chain 10–16× longer. The mechanism that should "make the model
prefer the compressed form" is exactly the mechanism that makes it drop the chain — and the plan's
success criterion ("same accuracy at fewer bytes") would score that collapse as success.
Also, "both forms verify identically" is true only for the *final value*; the notation's definition
(`f≜2x+1`) is never checked, so `"f≜x;f^5(13)⇛447"` also earns 1.
**Fix:** constrain the format. Either (a) reward only completions that match a grammar and whose
steps verify, or (b) use the free step-level verifier the plan ignores: the prompt gives rule, seed
and k, so every intermediate number is checkable — reward step correctness and let length be a
pressure *within* that. Without this, length is an incentive to answer-only.

### B4 [BLOCKING] The `notation` kind does not exist; the instrument built on it is unmeasurable
**Claim:** next-move.md:38 "The `notation` kind already exists in synth_math.py"; :49 "fraction of
chains in notation form rises above the 4/15 prior".
**Evidence:** `synth_math.py:97–113` KINDS = arith, poly, taylor, fourier, ode, series, chain,
answer_pair, verify, vector, matrix, transform, camera, quat, visibility — **no `notation`**. The
string `≜` and `f^` occur nowhere in `experiments/`; `f≜…` occurs only in next-move.md. So the
notation prior is **0**, not 4/15. Measured prior of arrow-bearing docs: only **3 kinds** emit
arrows (verify 1403, answer_pair 1167, chain 1195 of 20,000 docs) = **18.8% of documents**; "4/15"
matches neither the kind count (3) nor the doc share (18.8%).
**Fix:** implement the notation kind + grammar verifier + detector, and correct the prior to the
measured 0; or delete the notation row and Move 1 step 4. As written no reward term references
notation and no training document contains it — "rises above the prior" cannot happen except by
noise.

### B5 [BLOCKING] "24 bytes against 96" is wrong twice
**Claim:** next-move.md:35–36 — `f≜2x+1;f^5(13)⇛447` is 24 bytes against 96 for the prose form (4×).
**Evidence (measured):** the string is **22 bytes**, not 24. For the same problem (rule x*2+1, seed
13, k=5), the chain document is **61 B** and the model-generated chain completion (after `⇝ `) is
**30 B**; the direct completion is **4 B**. "96" is the *maximum* chain document (measured max 95 B,
mean 68.3 B over k∈[2,10]; it corresponds to a k=10, 3-digit chain), not the prose form of this
example. Same problem, same unit (generated bytes): 22 vs 30 = **1.36×**, not 4×; doc-vs-doc
22 vs 61 = 2.8×; and the notation is **5.5× longer** than the direct answer the corpus already
teaches.
**Fix:** recompute on the same (rule, seed, k) and the same unit (completion after the same prompt).
The compression actually on offer is ~1.4× on generated bytes.

### B6 [BLOCKING] λ has no safe value stated; a blank can outrank a correct chain, and low-accuracy prompts teach silence
**Claim:** next-move.md:31–33 — "λ small enough that correctness dominates."
**Evidence (measured lengths: correct chain mean 39.3 B / max 64 B; wrong direct answer mean 3.9 B /
min 1 B; blank = 1 B):**
- wrong-brief beats right-long: `−λb_w > 1−λB_c ⇔ λ > 1/(B_c−b_w)`. Worst pair 1/(64−1)=**0.0159**;
  typical 1/(39−2)=0.027; the plan's own 96/24 pair 1/72=0.0139.
- **blank beats right-long:** `−λ·1 > 1−λB_c ⇔ λ > 1/(B_c−1)` = **0.0159** (64 B chain) or
  **0.0105** (96 B form). So the categorical safety bound is λ < ~0.010–0.016: narrow,
  length-dependent, and unstated.
- For any λ>0 a wrong-but-parsed answer (−λb) ranks **below** a blank (−λ). At λ=0.01, attempting
  beats blanking only if per-prompt accuracy > ~2–3% (computed over the measured length
  distribution) — i.e. exactly on the direct-form and OOD (`n≥11`) prompts the model cannot do, the
  reward teaches it to emit nothing. That directly corrupts the plan's own generalisation
  instrument (:50).
**Fix:** state λ numerically with this derivation; apply the length term only to correct samples
(`r = 1[correct]·(1−λB)`, wrong = 0, blank never preferable) **or** add a parse/format penalty
larger than λ·max_len. Never subtract length from wrong answers.

### B7 [BLOCKING] Parse handling is undefined; the existing parser silently mislabels correct answers and cannot tell a chain from the bare answer
**Claim:** the plan parses "the final value" (:40–42) and blames "the parse" for zero variance
(:52–53).
**Evidence:** `probe_cot_pair.py:109,116` = `re.search(r"\d{1,4}")` / `re.findall(...)[-1]`. CPU
simulation of that exact parser: `"13→…→447 2"` → 2 (MISS; 447 present); `"10447"` → 7 (MISS);
truncated final number → 44 (MISS); `"447"` after `⇝` → 447 (**OK** — so a 4-byte bare answer
counts as a chain success). Parse failure does not crash: it yields no number and is silently
counted wrong. There is no parse-failure metric anywhere, and the probe prints no raw generations
(AGENTS.md's "print three raw generations" rule). At 95% greedy the failure share is ≤5% and
unsplit; at T=1.0 byte-level sampling it will be higher.
**Fix:** anchored grammar (e.g. `^(?:\d{1,4}→){k}\d{1,4}\n?$`, depth known from the prompt), a
separate parse-failure counter, raw generations logged, and a fixed parse/format penalty. Measure
whether the model writes chains before calling 95% a chain rate.

### B8 [BLOCKING] Cost: no sampler exists for this checkpoint, and a useful run is days, not ~1 day
**Claim:** next-move.md:105 — "Move 1: RLVR build + first run | ~1 day".
**Evidence:** measured training throughput for this 32.8M stack is **36.9–39.5 KB/s** at 32,768
B/step (`runs/v6-scalar-stop/ramp/train.log`; 4×4×2048) ⇒ **0.83–0.89 s per fwd+bwd step**.
Forward ≈ 1/3 ⇒ ~8.4 µs/token-position at training-batch efficiency. The existing decoder is
full-forward, one forward per byte, no cache (`probe_cot_pair.py:62–66`). For P=30 B prompt and
L=51 B completion: L·P+L(L−1)/2 = **2,805 positions/completion**; K=8 = 22,440 positions/prompt.
Ideal batched: 8 prompts/step ≈ 1.5 s/step (500 steps ≈ 0.2 h) — but batch-1 micro-forwards carry
a 10–30× efficiency penalty (unmeasured; each forward is ~80 positions through 4+5+4 outer layers
plus inner passes), giving **2–6 h per 500 steps at 8 prompts/step** and **34–101 h at 2,000 steps
× 32 prompts/step** (67–202 h at 64). Add a KL-reference pass. Incremental decoding is unavailable
for this checkpoint (`supports_incremental` False, hnet_v5.py:901; samples disabled,
train_v5.py:722–725), so the bad end is the only current option.
**Fix:** build and measure a batched full-forward sampler first, then a GDN cache; size the run from
measured tokens/s; quote days, not 1 day, until that exists.

---

## MAJOR

**M1 [MAJOR] The kill criterion is wrong in both directions.** :52–53: "if group reward variance is
near zero for 500 steps (all correct or all wrong), the sampler or the parse is wrong". At p=0.95
(pure correctness) **66% of groups are all-correct and zero-variance by construction** — the
criterion would fire on expected behaviour. With λ>0, length variation keeps group variance non-zero
even if every parse is broken — it would never fire. *Fix:* log sampled accuracy, parse-failure rate,
P(group has 0 successes), P(0 failures), mean bytes; alarm on parse failure and on degenerate p, not
on variance.

**M2 [MAJOR] The chain-first justification is overstated.** At 3% direct, 21.6% of groups are
informative vs 33.7% at 95% (factor 1.56), not "nothing to learn from". The defensible reason to
start from chains is that the behaviour *exists* there (95%) and not in the direct arm (1–3%), not
that GRPO cannot learn at 3%. *Fix:* say that instead.

**M3 [MAJOR] The 95% is not a chain-format number.** The parser accepts a 4-byte bare answer after
`⇝` as a chain success (B7), and the probe has no format check; so "the chain already succeeds 95%"
is at most "the final value is right with the `⇝` prompt 95% of the time, greedy". *Fix:* measure
the fraction of completions that are actual chains, and report it next to accuracy.

**M4 [MAJOR] The exact verifier is under-used.** The prompt gives rule, seed and k, so every
intermediate number is verifiable for free — yet the plan checks only the final value. A chain with
wrong intermediate steps and a lucky final earns reward 1 and reinforces wrong reasoning. *Fix:*
verify steps; use step-correctness as the reward (or at least as a diagnostic).

**M5 [MAJOR] Move 2 in the background + Move 1 on the GPU.** :108 says Move 2 "runs in the
background while Move 1 is built" — fine while building, but Move 1's first run is GPU-resident and
AGENTS.md's rule is one memory-resident job at a time (the 2026-11-26 double-OOM precedent). *Fix:*
sequence them, or state the concurrency budget explicitly.

**M6 [MAJOR] T=1.0 sampling has no termination/top-p/max-length spec.** The probe stops at `\n`
(`probe_cot_pair.py:67–68`); at T=1.0 a byte-level model may not emit one. *Fix:* max-byte cap,
no-newline handling, and top-p; otherwise rollouts are unbounded and unparsable.

---

## MINOR
- **"24 bytes"** — measured **22** (next-move.md:35).
- **"4/15 prior"** — measured **3 kinds / 18.8% of docs / 0% notation** (next-move.md:49).
- **Generator composition bug:** `synth_math.py:97–119` KINDS weights sum to **1.18** and `doc()`
  compares `r∈[0,1)` against the cumulative sum, so **quat and visibility are never sampled**
  (0/20,000 each) and camera gets 2.05% not 6%. Any "x/15" prior computed from KINDS is wrong.
- **`probe_cot_pair.py:92`** uses `load_state_dict(..., strict=False)`. I verified the selected
  checkpoint loads with **0 missing, 0 unexpected** (32.82M params), so the 95% is not affected
  here — but an RL harness must be strict.
- **No accuracy-or-bytes instrument exists** in `train_v5.py` (eval logs bpb only; probes log exact
  match but not bytes). The plan's first instrument must be built, not run.
- **"KL penalty to the stage-1 checkpoint"** (:41) is ambiguous — state the exact path and that the
  same weights initialise policy and reference.

---

## Claims that SURVIVE, and the check I ran
1. **Byte-level ⇒ byte count is the length unit.** True: head is `Linear(d_outer, 256)` with vocab
   256 (`hnet_v5.py` model build); checked by constructing `HNetV5ByteLM` from the checkpoint
   (32.82M params) — a generated token is a byte.
2. **Chain ≫ direct is a real, large effect on this checkpoint.** Survives **as the greedy
   measurement it is**: findings §13 table (96/92/100/92% vs 0/4/0/0%, 25/depth) is produced by the
   probe code I read; the generator emits exactly the probe's format (`synth_math.py:328–351`: same
   `series {rule} seed {seed:03d} n {k:02d}` prefix, `⇛`/`⇝`, `→`); the checkpoint
   `runs/v6-scalar-stop/ramp/ckpt_0002400.pt` loads cleanly (0 missing/unexpected, 32.82M params).
   I could not re-run it (no GPU), but code and data are consistent.
3. **A final-answer verifier is free.** True: `truth(rule, seed, k)` (`probe_cot_pair.py:72–77`)
   recomputes from the prompt; no reward model is needed.
4. **The probe's chain budget is adequate for true chains.** Measured per-depth true completion
   max: k=2 16 B, k=4 28 B, k=6 40 B, k=8 52 B, against budgets 26/38/50/62 — 0/20,000 over budget
   at each depth. (The earlier 30-byte truncation bug is fixed for these depths; the remaining risk
   is model overrun, not the true chain.)
5. **GRPO needs group variance and no value network.** True as an algorithm statement; the number
   the plan plugs into it is wrong (B2), but the choice of GRPO is fine.
6. **The loop is not the lever.** Not re-audited; findings §13 and versions/v7-recon README are
   internally consistent, and Move 1 does not depend on the loop.

## Could not verify (and why)
- **Sampled accuracy at T=1.0** and **parse-failure rate on the 95% run**: no sampler for this
  checkpoint (B1/B8) and no saved generations; CUDA is unavailable to this session (torch error
  304), and running a 32.8M model would contend with the live multi-hour runs. The exact probe:
  full-forward sampler, K=8, T=1.0, 100 prompts from the `answer_pair` distribution, log raw bytes,
  exact, parse status, and byte length. That single probe would settle B1, B2, B7 and M3.
- **Actual K=8 rollouts / gradient behaviour**: requires GPU; not attempted.

## Bottom line
**Move 1 as written is not runnable and would not measure what it claims.** Required before any
implementation: measure p_sample at T=1.0 and rebuild the group arithmetic (B1, B2); delete the
notation premise until the kind, grammar and reward exist (B4, B5) or make the reward
format-constrained (B3); fix the reward so length applies only to correct samples, with a stated
λ < 1/(B−1), a parse-failure penalty, and chain-step verification (B6, B7, M4); build a batched
sampler and re-quote cost in days (B8); replace the variance kill criterion with parse/accuracy/
degeneracy counters (M1). What survives is a defensible experiment: **"apply the exact final-answer
verifier to the model's chain outputs and put a length pressure only on correct completions; measure
whether shorter correct chains emerge."** That is testable. The notation half, the "95% is a
sampling rate" half, and the "~1 day" half are not.