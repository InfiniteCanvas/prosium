# v5 — from scratch, scaled up, on FineWeb-Edu

Status: **plan — superseded for execution (2026-11-27).** The architecture-vs-adoption
experiment it specifies is no longer being run: the user decided the donor-adoption path
is abandoned and everything is trained from scratch. The analysis and audit annotations
stay; the run is now [v5-train-plan.md](v5-train-plan.md).

**plan.** Written 2026-11-26 after the v4 control comparison (v4-spec.md §18).

> **AUDIT 2026-11-27 — cannot be started as written.** See [v5-audit.md](v5-audit.md).
> Blocking findings: (1) "matched 504M" matches the total only — the chunker is **8.27×**
> bigger (185.2M vs 22.4M) and the inner net **0.64×** (318.6M vs ~499M), so it does not
> hold the variable it claims, and "identical chunker" is false at size, code, norm and
> layer type; (2) **10,000 steps is 0.65 B/param, not 10 B/param** (10 B/param at 504M is
> 153,809 steps at v2/v3's 32,768 B/step), so the 2k/5k/10k early-stop ladder is
> 0.13/0.32/0.65 B/param and cannot reach the bar; (3) the wall clock assumes a 2.4×
> kernel gain that exists only for the donor's Qwen kernels, not our architecture
> (measured 521M rate ⇒ 6.2–6.3 days for 5.04 GB); (4) GainNorm boundaries, fla
> linear-attention stages, a FineWeb split, cross-corpus eval, in-loop probes and
> checkpoint rotation **do not exist**; (5) no from-scratch control ⇒ a negative result
> cannot be attributed to the chunker; (6) the FineWeb pull was unfiltered and
> un-normalised, contrary to this plan and to commit 8d8df69. Corrections and the
> design decision points are in §"Audit corrections" at the end.

## The question

> Is it our model's architecture, or the adoption, that's making this not work?

v4's byte arm (521M, pretrained donor + random chunker) has **recall margin +0.001** at
d=500. Its own control — the same donor with its own tokenizer — has **+2.13**. So the
retrofit loses information the donor can otherwise preserve. Two explanations:

- **the adoption**: the donor's layers receive chunk vectors from a chunker that starts out
  destroying information, and 2,000 steps cannot recover what the pretrained weights
  expected. The architecture is fine; the graft is the problem.
- **the architecture**: the 2-stage chunker destroys information *before* the inner net sees
  it, and no inner net — pretrained or not — can recover it.

They predict different outcomes for the same chunker trained from scratch. That is the
experiment.

## The design — matched, or it answers nothing

| | v4 byte arm | **from-scratch run** |
| --- | --- | --- |
| params | 521M | **~500M — MATCHED** |
| inner net | Qwen3.5-0.8B donor layers | **our own, random init** |
| chunker | 2-stage, random | **identical to v4** |
| data | 1.5 GB Gutenberg | **FineWeb-Edu** |
| boundary norms | GainNorm at every boundary | **same** |
| metric | recall margin @ d=500 | **recall margin @ d=500** |

> **Audit 2026-11-27 (P1): "MATCHED" is matched on the total only.** Direct instantiation:
> the 504M config = **185.2M chunker + 318.6M inner**, while v4's 521.4M = **22.4M chunker
> + ~499M donor inner**. Chunker ×8.27, inner ×0.64, effective inner compute ×0.51. For an
> experiment whose suspect is the chunker, that is the wrong variable. "Same GainNorm
> boundaries" is also not true yet: `hnet2.py` has no GainNorm (only LayerNorm).

**Why matched parameters:** v2/v3 were 75M from scratch. Comparing those to a 521M retrofit
would let "from scratch works" mean "bigger works" — the confound we are trying to escape.
The from-scratch model must be the same size as the thing it is explaining.

**Why the same chunker:** it is the suspect. Changing it would answer a different question.

> **Audit 2026-11-27 (P1): this claim is false at size, code and layer type.** v4's
> chunker is `retro._Stage` at 256/384 with 4/5/4 layers and GainNorm boundaries; the plan's
> is `hnet2._Stage` at 512/768 with 8/12/8 layers and no GainNorm; and the plan also swaps
> its windowed attention for fla linear attention (a third change). The intended design is
> reachable with the chunker held fixed: **256/384/1536, 4/5 enc, inner 18, dec 4 =
> 500.7M** (chunker 22.7M, inner 477.9M), or both capacities matched at **256/384/768,
> inner 75 = 520.1M**. At the plan's widths a 500M inner net needs 689.9M total. See
> v5-audit.md P1.

## Architecture choice — ours, and the fast kernels change the calculus

Train **our H-Net architecture from scratch**, not the donor's hybrid. Reasons:

1. It is the thing we actually want to know: does our design work when nothing is grafted on.
2. We know how to train it (v2/v3).
3. **The fast kernels (`flash-linear-attention`, `causal-conv1d`) now install and run on
   this box** (v4-spec §11). Our v2/v3 used windowed attention as a stand-in for the
   reference's Mamba-2 outer stages because `mamba-ssm` would not build. The stand-in can now
   be replaced with real linear-attention layers — which also retires the "results are not
   comparable to the paper" caveat the project has carried since the beginning.

If this run **succeeds**, the adoption path is unnecessary. If it **fails**, the chunker is
the problem and the donor's layers cannot save it — and the next move is the chunker's design
(a single-stage chunker), not more adoption.

## Decision rule — committed in advance

The control is the **v4 token twin's +2.13 nats/byte at d=500**, the bar a fixed tokenizer
clears on the same donor.

| from-scratch recall margin @ d=500 | reading |
| --- | --- |
| **≥ 1.5 nats/byte** | **the adoption was the problem.** Our architecture works from scratch; the graft was the handicap. |
| **0.3–1.5** | partial — the architecture preserves *some* information; the chunker is lossy but not fatal. Next: chunker design, not adoption. |
| **< 0.3** | **the architecture is the problem.** The 2-stage chunker loses the information before the inner net sees it, pretrained or not. Next: single-stage chunker, or a reconstruction loss on the chunk stream. |

Either way the experiment is decisive: it is the one comparison that separates the two
explanations.

## Data

`HuggingFaceFW/fineweb-edu`, `sample/10BT`: **10B GPT-2 tokens = 46 GB of bytes**
(docs/data-collection.md; the repo table is in tokens, our unit is bytes). Fits the 94 GB
drive with ~48 GB headroom. Pull with the existing streaming tool, filtered by `int_score`
as it goes — a row group at a time, never a shard whole.

Gutenberg (14.86 GB) stays as the **held-out / eval** set so recall is measured on the same
distribution v4 was, and the comparison is not confounded by eval data.

## Compute, from measured rates

At 521M and the v2/v3 from-scratch rate (80 KB/s at 75M, 1/params):

| budget | bytes | pessimistic | if fast kernels help us 2.4× (unmeasured for our arch) |
| --- | --- | --- | --- |
| 10 B/param | 5.2 GB | 5.2 days | ~2.2 days |
| 20 B/param | 10.4 GB | 10.5 days | ~4.4 days |

> **Audit 2026-11-27 (P3): both wall-clock columns are wrong.** The only measured 521M
> run (v4-byte) did **9.21–9.49 KB/s = 1.76 s/step**, so 5.04 GB is **6.2–6.3 days**, not
> 5.2 — the "pessimistic" column is already faster than measured. The 2.4× column is not
> implemented or measured for this architecture: `grep -rn "import fla" experiments/` is
> empty, `attention.py` has only windowed attention, and the 2.4× (1.48→3.50 Ktok/s) is
> Qwen donor layers on native Triton kernels. Measure s/step and peak memory in the
> 300-step plumbing run before committing any wall clock.

**Start at 10 B/param.** v2/v3 reached useful behaviour at 20 B/param on 75M; at 521M with
FineWeb-Edu's quality, 10 B/param is the first checkpoint, not the final one. Measure recall
at 2k / 5k / 10k steps — if it is clearing the bar early, the run can stop early.

> **Audit 2026-11-27 (P2): 10,000 steps is 0.65 B/param, not 10 B/param.** At v2/v3's
> 32,768 bytes/step (bs 8 × ga 4 × 1024), 10 B/param at 504M = 5.04 GB = **153,809 steps**.
> The stated 2k/5k/10k checkpoints are **0.13/0.32/0.65 B/param** — 1/15 of the plan's own
> budget at 10k — so the early-stopping ladder can never reach its own bar. "10,000 steps"
> appears to have been inherited from v5-spec's 0.8B adoption run, where it is 16,384
> B/step. Milestones must be expressed in B/param, not steps.

## Order of work — one job on the GPU at a time

1. Pull FineWeb-Edu `sample/10BT` to the drive (~46 GB; the pull is I/O, not GPU, but it
   saturates the USB4 link — nothing else on the drive meanwhile).
2. Build the from-scratch ~500M H-Net config with **linear-attention outer stages** (real
   kernels) and the identical v4 chunker + GainNorm boundaries. Verify the exactness test
   still passes for the attention layers (exact vs reference), and `scale_trace` at init.
3. A 300-step plumbing run. One job.
4. The 10 B/param run with recall + name-split probes in the eval loop every 500 steps.
5. Run the decision rule. Report whichever way it goes.

## Config selection — measured by instantiation, not a formula

A param formula calibrated on v2 kept miscounting (my first attempt gave 3M for a scaled
config), so the candidates were counted by direct instantiation:

| d_outer | d_middle | d_inner | enc0 | enc1 | inner | dec | **params** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | 768 | 1536 | 8 | 12 | 12 | 8 | **504M** ✓ |
| 512 | 768 | 1536 | 8 | 12 | 16 | 8 | 610M |
| 512 | 768 | 1408 | 8 | 12 | 14 | 8 | 497M |
| 640 | 960 | 1920 | 10 | 14 | 18 | 10 | 1,092M |

**Chosen: 512 / 768 / 1536, 8+12 / 12 blocks, 504M** — within 4% of v4's byte arm (521M),
keeping v2's width ratios (2×, 3×, 6×) and depth proportions. Same `GainNorm` boundaries,
same 2-stage chunker, same R=2, same per-stage LR multipliers.

Training budget at the measured v2/v3 rate scaled by 1/params (80 KB/s × 75/504 ≈ 12 KB/s,
flagged as likely 2–3× pessimistic given the fast kernels): 10 B/param = 5.0 GB → **4.8–11.6
days**. First recall measurement at 2k steps; early stopping if it clears the bar.

## Audit corrections, 2026-11-27

Full report: [v5-audit.md](v5-audit.md). Verdict: **the plan cannot be started as written.**
Corrections and decisions required, in order:

1. **Design point.** The 504M config changes the suspect (chunker ×8.27, inner ×0.64) while
   claiming to hold it fixed. Choose: (i) chunker held at v4 dims/depths + inner 18×1536 =
   500.7M; (ii) both chunker and inner capacity matched at 256/384/768 + inner 75 =
   520.1M; or (iii) state explicitly that the experiment is "our whole scaled architecture
   from scratch", not "the v4 chunker alone".
2. **Attention type.** Keep windowed attention and implement GainNorm boundaries first
   (findings §9 says the inner path collapses without them), or implement fla linear
   attention and measure it — do not change the chunker's layer type while calling it
   identical.
3. **Arithmetic.** State bytes/step and the training config; express milestones in B/param;
   10 B/param at 504M = 5.04 GB = 153,809 steps at 32,768 B/step. Wall clock from the
   plumbing run, not from 1/params; the honest measured range so far is ~6.2–12.5 days.
4. **Attribution.** Add a matched from-scratch control with the chunker path ablated (dense
   byte-level, same params/bytes/steps) and one pre-registered rule relative to it. The
   twin's +2.13 nats/byte is a pretrained-donor result at 0.011 B/param and is not
   transposable; the three thresholds in the two v5 docs (≥1.5, ≥1.83, >0.5) must become
   one.
5. **Implementation.** GainNorm boundaries, FineWeb split, cross-corpus eval, in-loop
   recall + name-split probes, checkpoint rotation (6.05 GB/ckpt; the real step count at
   ckpt-every-2000 is 77 ckpts = 466 GB vs 367 GB free) — none exist.
6. **Data.** The pull is **unfiltered** (all 14 shards `kept_total == rows`; `int_score`
   not retained, so it cannot be filtered offline) and **not typography-normalised** (64% of
   a 20,000-doc sample contain curly quotes; 0.26% non-ASCII chars) while Gutenberg eval is
   normalised. Decide: keep unfiltered (and correct the docs/commit) or re-pull `>=4`
   (~6.25 GB, 13.2% of docs); normalise, or measure and state the shift.
