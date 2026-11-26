# v5 — from scratch, scaled up, on FineWeb-Edu

Status: **plan.** Written 2026-11-26 after the v4 control comparison (v4-spec.md §18).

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

**Why matched parameters:** v2/v3 were 75M from scratch. Comparing those to a 521M retrofit
would let "from scratch works" mean "bigger works" — the confound we are trying to escape.
The from-scratch model must be the same size as the thing it is explaining.

**Why the same chunker:** it is the suspect. Changing it would answer a different question.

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

**Start at 10 B/param.** v2/v3 reached useful behaviour at 20 B/param on 75M; at 521M with
FineWeb-Edu's quality, 10 B/param is the first checkpoint, not the final one. Measure recall
at 2k / 5k / 10k steps — if it is clearing the bar early, the run can stop early.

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
