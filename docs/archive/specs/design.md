# prosium — design notes

> **HISTORICAL (initial 2026-11-24 design note):** Archived for provenance. Several open questions and kill criteria here (decode benchmarks, FLOP-matched dense-vs-looped sweep, Open Question 1 consolidation) were later rejected or answered — see `docs/findings.md` and `AGENTS.md` before citing anything below.

Small prose-specialised LM for roleplay (SillyTavern). Target <1B params on one GB10 box (ASUS Ascent GX10).

## The constraint that drives everything

Roleplay users invent names mid-conversation: "Lord Vaelthorn", "Xzqath", made-up races, invented spells.
**No fixed token dictionary can contain these.** This is not a preference, it's a correctness requirement.

Consequences:
- BPE with a 128k vocab is disqualified as the *only* substrate. An unseen name shreds into bytes
  and the model must reassemble it from fragments on every mention.
- The encoding must be byte-level, so every possible string is representable.
- And it should be *learned*, so structure can be inferred in-context rather than hardcoded.

## Open question 1 — in-context entity consolidation

The property we actually want: a string the model has never seen should, after a few mentions,
behave like one stable unit ("consolidate"), without any dictionary or entity-ID parser.

Cartesia's H-Net blog reports this qualitatively as **in-context tokenization**:
> New concepts: when an H-Net encounters an unfamiliar word, it splits it into multiple chunks;
> as it encounters the same word repeatedly, it progressively learns to group it into fewer chunks.

That is exactly the roleplay case. But it is a *qualitative sideline* in a scaling paper, illustrated
on made-up words in a figure. Unknown: does it hold for invented proper nouns? At small scale? Does it
beat a tokenized baseline?

Proposed test: held-out prose with a character name replaced by a *difficulty ladder* of invented names
(plausible -> unlikely bigrams -> string noise), measuring whether compression of later mentions converges.
Run against BPE baseline and against 1-stage / 2-stage H-Net.

## Open question 2 — dynamic chunking buys data efficiency

Cartesia Post I: 1.28x compute on val bpb; Post II: 1.61x loss-to-loss vs BPE; H-Net matches the
byte-level ceiling on downstream transfer while keeping BPE-like compute efficiency.

Caveat we must not forget: these are multipliers on the **compute-optimal frontier at 1e18-1e21 FLOPs**.
We will train ~4 orders of magnitude below that, on a corpus rather than a data mix. Multipliers do not
transfer across regimes; they typically compress at small scale.

Also from the paper (§3.1): **1-stage H-Net collapses to whitespace boundaries** — i.e. it rediscovers
words, roughly what BPE does. Only the 2-stage model found multi-word groups ("the backbone", "such as").
So any phrase-level chunking claim requires 2 stages. That roughly doubles the engineering.

## Open question 3 — looped layers for a decode-bound device

Hypothesis (yours): the Spark has plenty of compute but little bandwidth, so spend parameters on a
deeper-but-shared network, which costs compute at train time and extra serial steps at decode.

Status: **partially verified, needs care.**
- Official: 273 GB/s (128 GB LPDDR5X, 256-bit). See findings.md §1.
- Measured CPU-side streaming bandwidth on this box: ~35 GB/s read, ~52 GB/s (2r+1w), ~41 GB/s copy.
  This is the CPU's view; the GPU path may differ, so it bounds decode speed only loosely.
- The argument is plausible but the *arithmetic intensity* matters. Looped layers help if you are
  memory-bound. If the added serial steps make you latency-bound first, looped layers make decode
  **worse**, not better. This needs measurement, not assumption: tokens/sec for R=1,2,3,4 at matched
  parameter count, at realistic batch sizes (roleplay is usually batch 1!).

- **Correction (see findings.md §5): at batch 1 looping is bytes-neutral.** Dense D params read
  once costs the same bytes as L unique params read R times when D = L*R. So loops do not save
  decode bandwidth at batch 1. What they buy is **depth at equal weight bytes** -- more serial
  steps at constant decode cost. That is a capacity argument, and it is the correct one to make.
- Latency is explicitly NOT a constraint for this project. The binding resource is weight bytes.

## What the evidence does NOT support (keeping ourselves honest)

- "Multi-token entities materially hurt coherence" is plausible but unproven here; a transformer can
  attend across token boundaries. The real win may be *binding/persistence*, which H-Net does not
  directly provide (its router is a local adjacent-difference detector: p_t = 1/2(1 - cos(q_t, k_{t-1}))).
- The 10x-less-data headline is vs a 3B model on a frontier mix; it is not a property we can bank.
- Looped-layer gains are mostly reported at fixed *parameters*, not fixed FLOPs.
- **From-scratch looping loses on pretraining compute.** Zhipu's GLM-5.4 report states
  plainly that "looped models trained from scratch still lag behind unshared models under
  the same pre-training compute budget", and they therefore *retrofit* an already-pretrained
  base rather than pretrain looped. Our justification for looping is the **decode
  bandwidth** constraint (273 GB/s, depth must stay cheap at batch 1), not pretraining
  efficiency. Those are different claims; do not conflate them. See findings.md §5b.

## Experiment ladder (ordered by information gained per dollar)

0. **Measure the box.** Decode tokens/sec for a dense vs looped model at batch 1. Settles Open Q3 cheaply.
1. **In-context consolidation benchmark.** The central bet (Open Q1). Cheap, decisive, and it is also
   the metric that predicts roleplay performance.
2. **Fixed-data capacity sweep.** Hold data fixed, sweep params, BPE vs byte vs H-Net. Tests whether
   dynamic encoding defers the saturation point (the real data-efficiency claim).
3. Only then: scale.

## Kill criteria

- If in-context consolidation shows no advantage over BPE, drop dynamic encoding; the model is then
  just a byte-level looped transformer.
- If looped layers do not beat a FLOP-matched dense baseline at batch 1, drop looping.
- Data curation work happens in parallel regardless; it is not contingent on any architecture result.