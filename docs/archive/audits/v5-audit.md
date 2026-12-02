# prosium v5 — audit of the specs and the plan

Status: **audit, 2026-11-27. Verdict: the v5 documents do not check out as written. No
training was launched.** This is the gate the user asked for before committing GPU time.
The raw sub-audit reports are in `runs/audit/` (gitignored); everything they found is
reproduced or cited below, and the numbers were re-derived from committed logs,
checkpoints, code and, where needed, re-measured on this box.

Scope: [v5-spec.md](v5-spec.md) (0.8B byte-first retrofit, 10,000 steps, R=2, detached
dechunk, loop-position embedding), [v5-from-scratch-plan.md](v5-from-scratch-plan.md)
(~504M H-Net from scratch on FineWeb-Edu) and [v5-architecture.html](v5-architecture.html).
Read before changing or launching anything v5.

Method: lead audit + three independent sub-audits (spec, plan, environment), each told to
try to falsify the document. Every number below says where it comes from. Claims that
could not be verified are labelled.

---

## 0. The short version

| # | Finding | Severity |
| --- | --- | --- |
| 1 | The two "v5" documents describe **different experiments**, both named v5; the architecture diagram mixes both into a third thing that exists nowhere. | blocking (decision) |
| 2 | v5-spec's `loop_pos` is **v4's `inject` renamed** — identical formula, placement and scale — and its premise ("the model shrank inject 0.02→0.0017") is a **√d units error**: the parameter started at 6.25e-4 elementwise and **grew 2.8x**. | blocking |
| 3 | v5-spec's detach claim is wrong: there is **no task gradient through `b`**. Detaching the dechunk weight removes **all** task gradient to the router; v2's regime was forward `w=1` + backward `dp`, so v5 is neither v2 nor v4. | blocking |
| 4 | v5-spec's decision rule is **not evaluable**: wrong bytes/token divisor for the twin bar (2.13 should be 2.84-2.94 nats/byte), "matched steps" is a 4-5x data mismatch, and d=2000 is 2x outside the byte arm's training context. | blocking |
| 5 | v5-spec's wall clock is **2.7x stale** (4.7 s/step quoted; measured 1.76 s/step ⇒ 10k ≈ 4.9 h, R=2 ≈ 3 h, not 9-13 h). | doc-fix |
| 6 | The from-scratch plan's "matched 504M" matches the **total only**: chunker is 8.27x bigger (185.2M vs 22.4M), inner net is 0.64x (318.6M vs ~499M). "Identical chunker to v4" is false at size, code, norm and layer type. | blocking |
| 7 | The from-scratch plan's arithmetic is off 15-31x: **10,000 steps is 0.65 B/param, not 10 B/param**; 10 B/param at 504M is 153,809 steps at v2/v3's bytes/step. Its 2k/5k/10k "early stop" checkpoints are 0.13/0.32/0.65 B/param. | blocking |
| 8 | The from-scratch plan's wall clock assumes a 2.4x kernel gain that **exists only for the donor's Qwen kernels, not our architecture**; the measured 521M rate is 9.2-9.5 KB/s ⇒ 6.2-6.3 days for 5.04 GB, i.e. slower than the plan's "pessimistic" 5.2 d. | blocking |
| 9 | Almost everything the from-scratch plan needs **does not exist**: GainNorm boundaries in the from-scratch model, fla linear-attention stages, FineWeb split, cross-corpus eval, in-loop recall/name-split probes, checkpoint rotation. | blocking |
| 10 | The FineWeb pull is **not what the commit and plan say**: the score filter was not applied (`kept_total == rows` for all 14 shards; no `int_score` column retained), and typography was **not normalised** (64% of docs sampled contain curly quotes) though AGENTS.md requires it and Gutenberg eval is normalised. | blocking (data decision) |
| 11 | The from-scratch decision rule has **no from-scratch control**; a <0.3 nats/byte result would be over-determined (under-training, missing norms, 8x chunker, linear-vs-windowed, cross-corpus shift) and could not identify the chunker. | blocking |
| 12 | Environment is ready (GPU healthy, 121.6 GiB, 367G SSD, data/HF present), but a long run needs: `systemd-run --user` (OOM score 0), SIGINT not SIGTERM, non-atomic saves, and checkpoint rotation (from-scratch would write 466 GB of checkpoints against 367 GB free). | precondition |

**What follows from this:** do not launch either run as written. The cheapest sound next
step is §6A: a 4-arm dechunk ablation at 0.8B (hours, not days) that answers the question
v5-spec actually has, with a corrected metric. The from-scratch plan needs design decisions
and implementation first (§6B).

---

## 1. The documents are different experiments, and the diagram is a chimera

- **v5-spec.md** continues the v4 retrofit: Qwen3.5-0.8B donor, 2-stage byte chunker,
  R=2, 10,000 steps, detached dechunk weight, loop-position embedding. Its question is
  whether the chunker can be made to preserve names/recall by changing its gradient.
- **v5-from-scratch-plan.md** trains a ~504M H-Net from random init on FineWeb-Edu, to
  separate "architecture" from "adoption". Its inner net is ours, not the donor's.
- The two share only "v5". They differ in donor-vs-random init, Gutenberg-vs-FineWeb,
  R=4-vs-2, 2k-vs-10k steps and the actual question. One of them has to be the current
  line before any code or GPU time is spent. The plan was written 4 minutes after the
  v5-spec revision and the FineWeb pull started the same evening, which suggests the plan
  is newer; but the plan's step 2 ("same R=2, same GainNorm boundaries") refers back to
  v5-spec, so they were written as a pair without being reconciled.
- **v5-architecture.html is neither.** It says "donor: Qwen3.5-0.8B text layers (LLLF x6)"
  + "looped pretrained inner net" (v5-spec) and also "trained from scratch on
  FineWeb-Edu" (plan). Its stage 0 is "8 x windowed attn, d=256" and stage 1 "12 x
  windowed attn, d=768" (the plan's depths, v4's widths) while the plan's own config is
  512/768/1536 with 8/12 blocks. No document describes this model. Its commit message
  ("numbers on the diagram are the measured ones") is therefore not checkable and the
  diagram cannot be used to argue for either run.

---

## 2. v5-spec.md (retrofit, 10,000 steps) — findings

### S1 [blocking] `loop_pos` is v4's `inject` renamed, and its motivation is a units error

- The proposed parameter (`v5-spec.md:52`) `randn(n_loops,d) * (0.02/sqrt(d))` and use
  (`:54`) `h_in = loop_norm(m + loop_pos[r])` are **the same formula, the same placement
  and the same scale** as v4's `LoopGates.inject` (`retro.py:106` with
  `inject_scale=in_gain=0.02`, used at `retro.py:193`). `grep -rn loop_pos experiments/`
  returns nothing — none of this exists yet; it is a rename plus a rationale.
- "Unlike `inject`, it is not a learned update the model can shrink toward zero"
  (`v5-spec.md:57-59`) is false: it is an `nn.Parameter`, and `train_retro.py:151` assigns
  `weight_decay=0.1` to every parameter not named bias/norm/gate, exactly as for `inject`.
- The premise is inverted by a √d error. The formula gives elementwise RMS
  `0.02/√d = 6.25e-4` at d=1024 (per-row L2 = 0.02). Measured on the checkpoints:
  `runs/v4-byte/ckpt_0000500.pt` elementwise **1.445e-3**, `ckpt_0002000.pt` **1.743e-3**
  — it **grew 2.8x**, and the zero-init pre-fix run (`runs/v4-byte-symmetric`, ckpt 500:
  1.245e-3) shows training pushes it up. v4-spec §15 / v5-spec:23's "shrank `inject` 0.02 →
  0.0017" compares the *intended per-row* 0.02 with the *measured elementwise* 0.0017.
  The passes were clones because the perturbation was ~0.1% of `m` (elementwise
  1.4e-3 vs `after_entry` 1.27-1.96 in `runs/v4-byte/log.jsonl`), not because it was
  learned down.
- Consequence: as written, the one dedicated architectural change in v5 is a no-op on a
  false premise. If a per-pass signal is wanted it must be non-learned (a buffer, not a
  Parameter) and sized as a real fraction of `h_in` — see §6A.

### S2 [blocking] The detach has no `b` path; it removes all task gradient to the router

`v5-spec.md:37-43` says the task gradient still reaches the router "through the chunk
selection `b` — the straight-through path that was active in v2". It does not:

- `hnet2.chunk` uses `b` only as `bool()`/`long()` (`hnet2.py:117-136`), and
  `chunk_start_positions` as a bool mask (`hnet2.py:161-177`), so the task-loss graph never
  consumes `b`. The straight-through `b = b_hard + (p-p.detach())` (`hnet.py:123-125`) is
  differentiable only into the aux losses.
- Re-measured on the real modules (CPU, small HNet2, task loss only): with `w=p`, router
  gradient means are `boundary_offset 0.0041, q 0.00038, k 0.00033`; with `w=p.detach()`
  they are **None** for all three (aux+rate alone gives 0.262/0.0048/0.0048 in the
  sub-audit's larger model). So detach leaves the router shaped by the rate/load-balance
  losses only — which is the *opposite* of "selection pressure", and the spec's own §2
  risk paragraph (`v5-spec.md:45-46`) states this correctly while `:40-43` states the
  opposite.
- **v2 was not that regime either.** v2 ran before the dechunk fix (v2 log ends 10:57 on
  2026-11-25; the fix `04ab775` is 14:01): its weight was `p + (1-p).detach()` — forward
  **1.0**, backward **dp**. v2 therefore *did* receive task gradient through the dechunk
  weight (inconsistent with its forward); v5 has forward `p` and **no** task gradient.
  v5-spec §1/§2's "v2's regime, which preserved names" is a misreading of v2's code.
  The honest summary of the three regimes is:

  | regime | forward weight | task gradient to router | run |
  | --- | --- | --- | --- |
  | v2 (buggy) | 1 | dp | `runs/hnet2-v2` |
  | v3/v4 | p | dp | `runs/hnet2-v3`, `runs/v4-byte` |
  | v5 proposed | p | **none** | not run |

  The missing fourth cell (forward 1, no task gradient) is the clean test of "is the
  forward confidence weighting the cause?" and is one line of code (§6A).
- Consequence: success on "names split < words split" after detach can be produced by a
  rate-driven, semantically blind chunker; it would not be evidence of name awareness, and
  the "chunk is losing the information" fallback (`v5-spec.md:114`) is not identified by
  anything v5 measures.

### S3 [blocking] The decision rule is not evaluable

1. **Wrong bytes/token divisor.** The twin's "+2.13 nats/byte" (`v5-spec.md:86`) is
   8.5219 nats/token ÷ 4.01 (`v4-spec.md:688`, `docs/recall-v4-token.json`). But the token
   probe scores only tokens *inside the fact*; on the donor tokenizer the four facts are
   covered by 10 scored tokens over 29 bytes ≈ **2.9 bytes/scored token** (re-measured:
   `Vaelthorn` 8/3=2.67, `Mirielle` 7/2=3.5, `Kaelendor` 8/2=4.0, `Zhaaqel` 6/3=2.0;
   totals 29/10; a second tokenization gives 3.0), so the twin's fact-correct margin is
   **2.84–2.94 nats/byte**, not 2.13. The 4.01 constant has no recorded measurement
   (sub-audit measures 4.19 on random corpus text). Effect on the bar: the byte arm's
   control loss is **2.622 / 2.700 nats/byte** (`docs/recall-v4-byte.json`), so "within
   0.3 of the twin" demands ≥2.5-2.6, i.e. **92–100% of the byte arm's entire ceiling**
   (seen ≤0.0-0.1 nats/byte — near-perfect copying); with the 2.94 conversion the d=500
   target exceeds the 2.622 ceiling outright. With the 4.01 divisor the bar is 70% / 66%.
   The divisor alone decides "ambitious" vs "impossible".
2. **"Matched steps" is not a common currency.** A byte step is 16,384 **bytes**; a twin
   step is 16,384 **tokens** ≈ 65.7 kB (4x more data per step). v4's actual comparison was
   data-matched (byte 2,000 steps × 16,384 B = 32.8 MB; twin 500 steps × 16,384 tok ×
   ~4.01 B = 32.8 MB). v5 judged at 500 byte steps = 8.2 MB (4x *less* data than the
   twin) or at 10,000 = 163.8 MB (5x *more*); the spec (`:74-76`) never says which
   checkpoint is judged. It also calls the twin "the R=2 reference" (`:76`) although the
   twin is R=4 (`runs/v4-token/config.json`).
3. **d=2000 is outside the byte arm's context.** Training block is 1,024 bytes; the d=2000
   probe is ~2,057 bytes (head+fact + 2000 + tail), 2x the training window. For the twin
   (1,024 tokens ≈ 4.2 kB) the same probe is half its context. The v4 d=500 negative
   result is clean; a d=2000 clause measures length extrapolation, not recall.
4. **Attribution.** detach + R=2 + 10,000 steps + `loop_pos` + two probes change together,
   so one verdict and a miss→lever table cannot say which change failed. The repo's own
   rule is one change at a time (v4-spec §14/§7).

### S4 [doc-fix] The wall-clock estimate is 2.7x stale

`v5-spec.md:72` uses 4.7 s/step. The actual v4-byte run measured **1.76 s/step**
(`runs/v4-byte/log.jsonl`: mean 9.21 KB/s over 16,384 B/step; 2,000 steps in 59.7 min from
config mtime 00:40:11 to last ckpt 01:39:54; checkpoint-to-checkpoint 1.77-1.79 s/step).
So 10,000 steps at the measured R=4 pace is **4.9 h**, and R=2 (60→36 looped layer-passes,
0.6x) ≈ **3 h** — not 9-13 h. The "R=2 ~30% cheaper" figure is also untraceable (the only
~30% in the docs is loop_periods 4→2, v4-spec §13). The 4.7 s/step number is itself
inconsistent with the run that produced v4 (see v4-spec §13 correction). Probe cost is not
budgeted (S5).

### S5 [doc-fix] The in-loop probes do not exist

`train_retro.py` contains no recall or name-split probe (`grep -in "probe|recall|name"` →
docstring only). Recall exists as `recall_retro.py` (checkpoint-loading CLI, 16 forwards
of ~2 kB per probe); name splitting exists as `eval_model.py:split_rates`, which loads
`HNet2ByteLM` only and needs a `RetroStack` adapter. The v4 70.3%/100% baseline has no
committed script, so it is post-hoc rather than a reproducible instrument. Probe cost per
eval is not negligible if run every 250 steps (15 docs x 8 kB x paired substitutions).

### S6 [doc-fix] The exactness test cannot detect any v5 change

`retro.exactness_test` (`retro.py:333`) runs token mode, `n_loops=1`, `loop_periods=1`,
gates zero-init, so `_loop` is an exact skip and `loop_pos`/`inject` never enter the
compared path; detach is forward-identical; byte mode is not exercised. "Must still pass"
is trivially true. §7.2 of the spec should instead assert: (a) byte-mode forward/backward
runs, (b) task-only router gradients are `None` under the chosen detach, (c) per-loop
signal RMS is logged and above a pre-registered floor.

### S7 [minor] Wrong labels / retracted numbers

- `v5-spec.md:91` labels 0.974 as corr(loop 0, 1); from `runs/v4-byte/ckpt_0002000.pt`
  corr(0,1)=**0.9958**, corr(0,3)=0.9741. The twin's 0.994 is corr(0,1) ✓. The cloning
  claim is stronger than stated.
- `v5-spec.md:133` quotes the E2B "6-day" budget that findings §12 retracted (the 1.1
  Ktok/s was measured on fallback kernels; native kernels are 2.4x faster; re-measure,
  don't quote).
- `v5-spec.md:22` target "recall margin > 0.5" vs §5's "within 0.3 of twin" (≈1.83 or
  ≈2.4 fact-correct) — 4-5x apart.
- `v5-spec.md:8` "Three changes" but four parameter changes plus two probes.

### What v5-spec does get right (verified)

Every v4 number checked against the run artifacts holds: recall margins +0.001/-0.001 at
d=500/1000 (`docs/recall-v4-byte.json`); heldout bpb 1.78918 and 5.3445; stage-1 keep
0.217/0.210/0.193/0.204/0.193; stage-0 keep 0.188-0.205; `inner_in` 0.0111; 2,000/46,000 =
4.3%; names 100% vs words 70.3% = 1.42x and v2 1.1% vs 22.0% = 0.05x (doc claim, script
not committed); gate |mean| 0.002126-0.002164 vs twin 0.0234-0.0246 (10.8x). The problem
is not the v4 measurement record; it is what v5 concluded from it.

---

## 3. v5-from-scratch-plan.md — findings

### P1 [blocking] "Matched" changes the suspect; "identical chunker" is false

Config table reproduced by direct instantiation (504.0 / 610.2 / 496.9 / 1,092.2M — the
plan's table is correct). But the split is not the v4 split:

| | total | chunker stages | inner net | inner share |
| --- | --- | --- | --- | --- |
| v4 byte arm | 521.4M | **22.4M** | **~499M** donor text layers | 95.7% |
| plan (504M) | 504.0M | **185.2M** | **318.6M** | 63.2% |
| v2/v3 (sanity) | 75.3M | 22.1M | 53.1M | 70.5% |

The chunker is **8.27x** bigger (185.2M vs 22.4M) and the inner net **0.64x** smaller;
effective inner compute (unique params × R) is ~0.51x of v4's. "Matched total params" is
true (504 vs 521.4M, 3.3%) but it is matched on the wrong quantity for an experiment whose
suspect is the chunker. And "same 2-stage chunker, identical to v4" fails four ways: size
(above), **code** (`retro._Stage` at 256/384 with 4/5/4 layers + `GainNorm` vs
`hnet2._Stage` at 512/768 with 8/12/8 and only `LayerNorm`), **norm** (GainNorm absent from
`hnet2.py`), and **layer type** (the plan would swap windowed for fla linear attention —
which is a third change to the thing claimed unchanged). R also differs: v4 ran R=4, the
plan R=2.

What would actually hold the intended variable (both instantiated): keeping v4's chunker
dims/layers and matching inner capacity, **256/384/1536, 4/5 enc, inner 18, dec 4 =
500.7M** (chunker 22.7M, inner 477.9M); keeping both chunker and inner capacity,
**256/384/768, 4/5, inner 75, dec 4 = 520.1M** (chunker 22.1M, inner 497.9M). At the
plan's widths, a 500M inner net needs inner=19 → **689.9M total**. There is no ~504M
config with both the plan's width ratios and v4's chunker: the chosen point trades inner
capacity for chunker capacity while calling the chunker unchanged. That is a decision, not
a typo.

### P2 [blocking] The step arithmetic is wrong by 15-31x

- v2/v3: 32,768 bytes/step (bs 8 x ga 4 x 1024), 46,000 steps = 1.507 GB = **20.02
  B/param** at 75.3M.
- Plan budget: 10 B/param at 504M = **5.04 GB** ⇒ **153,809 steps** at 32,768 B/step (or
  307,617 at v4's 16,384 B/step).
- The plan's milestones "recall at 2k / 5k / 10k steps" = **0.13 / 0.32 / 0.65 B/param**
  at 32,768 B/step: the 10k checkpoint is 1/15 of the plan's own budget, so the
  early-stopping ladder can never reach the bar it was written for. "10,000 steps" was
  probably inherited from v5-spec's 0.8B adoption run (16,384 B/step, 0.22 B/param at
  752M), not recomputed for a from-scratch run.
- v4-byte's 2,000 steps were 0.063 B/param; the twin's 500 steps 0.011 B/param. A
  from-scratch 504M model at 0.13-0.65 B/param is far below v2/v3's demonstrated regime.

### P3 [blocking] Wall clock, and the kernel premise

- The plan's "pessimistic" 5.2 d corresponds to 11.5-11.9 KB/s — **faster** than the only
  measured 521M run (9.21-9.49 KB/s, 1.76 s/step). At the measured rate, 5.04 GB is
  **6.2-6.3 days**; the 20 B/param row (10.08 GB) is ~12.5 days. The appended section's
  4.8-11.6 d is the same 1/params estimate (12 KB/s) with a 2.4x tail, and it contradicts
  the table's 2.2 d "with kernels" claim by 2.2x.
- The 2.4x premise is not implemented or measured for this architecture: no `import fla`
  anywhere in `experiments/`; `attention.py` has only windowed attention; the 2.4x
  (1.48→3.50 Ktok/s) is Qwen donor layers on native Triton kernels. It may be a real gain
  for fla layers once written, but it does not exist yet and is not a budget line.
- Measure in the 300-step plumbing run: actual bytes/step, s/step, peak torch and system
  memory, initial bpb, both keep rates. (v4-byte 521M peak was 72 GiB torch at 16,384
  B/step; 504M at 32,768 B/step will be higher.)

### P4 [blocking] Nothing the plan needs is implemented

| Plan item | Status |
| --- | --- |
| GainNorm at every boundary | absent from `hnet2.py` (only LayerNorm). findings §9 measured the 20-40x inner-path collapse without it; a from-scratch run without it is predicted to collapse the inner path regardless of chunker. |
| fla linear-attention outer stages | no code; `fla 0.6.0` importable but unused. |
| exactness test for the attention layers | no such test exists (only donor conversion `retro.exactness_test`). |
| FineWeb split manifest | absent (only `gutenberg_split.json`); `data.py:work_id()` splits uuid ids on "-", so holdout degenerates to per-document. |
| cross-corpus eval (train FineWeb, eval Gutenberg) | unsupported: `ByteCorpus` builds `eval_buf` from the same JSONL; `train_hnet2.py` has no `--eval-corpus`; with no split the in-loop eval is silently skipped. |
| in-loop recall + name-split probes | absent from `train_hnet2.py`. |
| checkpoint rotation | absent; 12.00 B/param measured. The plan's real step count at ckpt-every-2000 = 77 x 6.05 GB = **466 GB vs 367 GB free** (and 1.85 TB at ckpt-every-500). Rotation mandatory. |
| training config (bytes/step, LR, batch, seed) | absent from the plan; needed to convert B/param into steps. |

### P5 [blocking] The decision rule is not attributable

- The bar is borrowed from a **pretrained-donor fine-tune** (twin: 500 steps, 0.011
  B/param, evaluated on its own corpus distribution). A 504M random-init model at
  0.13-10 B/param is a different regime, and its control loss differs (twin control ≈9.1
  nats/token; v4-byte control 2.62 nats/byte), so a fixed absolute margin is not
  like-for-like.
- There are now **three bars in two docs written a day apart**: plan ≥1.5; v5-spec
  "within 0.3 of twin" (≈1.83, or ≈2.4 fact-correct); v5-spec §1 >0.5. The plan calls its
  numbers "committed in advance" while relaxing the relative rule by 0.33 nats/byte.
- **No from-scratch control.** If the margin is <0.3, "the chunker destroys the
  information" is only one of several live explanations: under-training (0.65 B/param at
  10k), the missing GainNorm, the 8.3x chunker, R=2 vs 4, linear vs windowed, and the
  FineWeb→Gutenberg typography/corpus shift. A negative result is over-determined.
- What would make it attributable: (a) a matched from-scratch control at the same
  params/bytes/steps with the chunker path ablated (dense byte-level, no chunking); (b) a
  positive from-scratch baseline where the same architecture demonstrably learns (v2/v3's
  recipe at matched B/param); (c) one pre-registered threshold relative to (a), not to the
  pretrained twin. Also state n: the recall instrument uses 3 facts (`docs/
  recall-v4-token.json` "n": 3), below the resolution of a 0.3 band.

### P6 [blocking decision] The data does not match the plan or the commit

- **The score filter was never applied.** `runs/fineweb_pull.log` shows
  `kept_total == rows` for all 14 shards (726,000/726,000 ... 182,101/182,101), final
  `{"docs": 9672101, "tokens": 9.9729e9}` — the full 10BT. The jsonl records carry only
  `{id, text}`; `int_score` was not retained, so the filter cannot be applied offline.
  Commit `8d8df69`'s "Pulled with the fixed score filter" is false, and
  `corpus-status.md` records no deviation. Measured on the source parquet: `int_score` is
  3 for 86.8% of docs, 4 for 13.1%, 5 for 0.07%; `>=4` would keep 13.2% of docs /
  13.6% of tokens ≈ **6.25 GB, not 46 GB**. "46 GB" and "filtered by int_score" are
  mutually exclusive; the plan's 20 B/param row is not available from a score-4-filtered
  10BT. Decision needed: keep the unfiltered pull (and correct the docs) or re-pull
  filtered (~6.25 GB, only 1.24x the 5.04 GB budget).
- **Typography was not normalised.** AGENTS.md requires a new corpus to go through
  `tools/collect/normalise.py`; Gutenberg was normalised. In a 20,000-doc FineWeb sample,
  12,735 docs (64%) contain typographic punctuation, 0.26% of characters are non-ASCII
  (curly quotes, dashes). Training would learn a byte distribution the Gutenberg eval does
  not contain — exactly the bytes the chunker routes — so a low margin could be the
  distribution shift rather than the architecture. Normalise (46.9 GB pass) or measure and
  state the shift.
- **Dedup arithmetic is inconsistent.** "0.05% exact dups (~44.1 GB unique)": 0.05% of
  9.672M docs x 4,753 B ≈ 23 MB, so unique is ≈45.95 GB; 44.1 GB would imply 1.87 GB
  (4.07%) of duplicated bytes. The 45.97 GB text figure itself is sound.
- Minor: the plan's "fits with ~48 GB headroom" cites 94 GB free; `df` now shows 132 GB
  free on the USB drive (stale but not a blocker).

---

## 4. Environment (the GPU was never broken)

The earlier `cuInit` error 304 is not a hardware fault: the agent sandbox made
`/dev/nvidia*` read-only (strace: `O_RDWR -> EACCES`, `O_RDONLY` succeeds; nodes are 666).
Under full access the host verifies: `torch 2.15.0+cu132 cuda True`, GB10 cap (12,1),
driver 580.178.04, bf16 matmul OK; the sub-audit measured **93.8 TFLOP/s** in a GPU
container (~96 ceiling, not throttled), 38 C, 10 W, no processes. The venv matches
`uv.lock` exactly (torch 2.15.0+cu132, transformers 5.24.1, fla 0.6.0, causal_conv1d 1.7.0,
triton 3.9.0, pyarrow 26.0.1); do not use `uv run` (cache/venv churn — use
`.venv/bin/python`), and a bare `uv sync` would drop the `collect` extra. Host idle: 8 d
uptime, load 0.09, 111.9 GiB MemAvailable, no jobs, no GPU holders. Disk: 367 GB free on
`/`, 132 GB on the USB drive; ckpt = 12.00 B/param (6.25 GB at 521M, 6.05 GB at 504M).
Data/models present: Gutenberg 15.03 GB + valid split (38,024 works / 1,070 heldout),
FineWeb 46.87 GB readable at 809 MB/s, Qwen3.5-0.8B complete.

Launch preconditions for any future long run (from the environment audit): use
`systemd-run --user` with `OOMScoreAdjust=0` (this shell inherits 200, the value that was
OOM-killed on 2026-11-25), `KillSignal=SIGINT` (SIGINT saves a checkpoint; SIGTERM does
not), keep >=2 checkpoints (saves are non-atomic), set `--max-corpus-bytes` explicitly,
check `tools/collect/check_mount.sh` before launch and each resume, and add checkpoint
rotation before any from-scratch run.

---

## 5. What was not done

- **No training was launched.** The user's instruction was to start training if the audit
  checks out; it does not. Starting either run as written would have burned hours to days
  on a design whose outcome cannot be interpreted.
- No code was changed. The fixes below are design decisions first; changing
  `dechunk_weight`/`loop_pos`/the config before those decisions is how the v5 confusion
  happened in the first place.
- The audit does not re-measure the v4 name-split numbers (70.3%/100%) or v3's +2.3 at
  d=50: no committed scripts/artifacts exist for them, and they need the trained models on
  GPU. They are taken from v4-spec §15/§17 as recorded, flagged as unverified here.

---

## 6. What would make v5 sound

### 6A. Recommended first experiment: a 4-arm dechunk ablation (hours, not days)

The question v5-spec actually has is "which part of the dechunk design produced v2's
name-preserving behaviour?" The audit shows the answer needs a 2x2, not one detach:

| arm | forward weight | task grad through w | this is |
| --- | --- | --- | --- |
| A | 1 | none | v2's forward, cleanly (no inconsistent gradient) |
| B | p | dp | v4 (current) |
| C | p | none | v5's proposed detach |
| D | 1 | dp | v2 exactly (`p + (1-p).detach()`) |

All four: same donor, same 2-stage chunker, R=2 over 3 periods, same seed/data, 10,000
steps (~3 h each at the measured 1.76 s/step x 0.6; four arms ≈ 13 h sequential). Evaluate
offline at 2,000 steps (32.8 MB — data-matched to the twin's 500) and at 10,000; report
name split (paired, reproducible script first), recall margin and **margin/control** at
d = 500/1000, heldout bpb, keep rates. This answers the mechanism question by *relative*
comparison, so it does not need the broken absolute bar; then a separate decision can set
the bar for "byte-first works".

Optional add-on, if the loop question matters: make the per-pass signal a **fixed buffer**
(not a Parameter, no weight decay), added after `loop_norm` at a real fraction of
`h_in` (start ~0.25-0.5x, log its RMS per loop), instead of v5's renamed `inject`.

### 6B. The from-scratch plan, before it can start

1. Pick the design point: (i) v4 chunker held fixed at 256/384 4/5/4 + inner 18x1536 =
   500.7M, or (ii) both chunker and inner capacity matched at 256/384/768, inner 75 =
   520.1M, or (iii) keep the current 512/768/1536 config and state explicitly that the
   experiment is "our whole scaled architecture from scratch", not "the v4 chunker alone".
2. Decide the attention layer type: keep windowed (implement GainNorm boundaries, no new
   kernels) or implement fla linear attention and measure it first — do not change the
   chunker's layer type while claiming it is identical.
3. State bytes/step and express milestones in B/param (e.g. 2/5/10 B/param); recompute the
   wall clock from a measured 300-step plumbing run, not from 1/params.
4. Add a matched from-scratch control with the chunker path ablated (dense byte-level), and
   one pre-registered rule relative to that control.
5. Implement what the plan assumes exists: GainNorm boundaries, FineWeb split, cross-corpus
   eval, in-loop probes, checkpoint rotation.
6. Settle the data: unfiltered vs re-pulled score>=4; normalise typography or measure the
   shift. Correct the FineWeb claims in the commit/corpus-status.

---

## 7. Doc changes in this audit commit

- This file (new).
- `v5-spec.md`: status banner, inline audit annotations on the wrong claims, corrections
  pointer.
- `v5-from-scratch-plan.md`: status banner and audit corrections section.
- `v5-architecture.html`: warning that it mixes two experiments and describes neither.
- `v4-spec.md`: correction notes on §13 (4.7 s/step), §15 (`inject` "shrink"), §17 ("v2
  was shaped only by selection").
- `corpus-status.md`: FineWeb pull corrected (unfiltered, un-normalised, no int_score
  retained; dedup arithmetic).
- `AGENTS.md`: one line on the FineWeb pull caveat.