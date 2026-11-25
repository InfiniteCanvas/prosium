# Training harness

![prosium architecture](architecture.svg)

Regenerate with `uv run python tools/viz/architecture.py --out docs/architecture.svg`
(no dependencies; emits SVG directly). The diagram shows the **intended** joint design;
the status box on it is kept in sync with what is actually built, so it cannot quietly
drift into showing the design as if it were the implementation.

Status: **built and smoke-tested.** No real run has been started.

    experiments/train/
      data.py    byte-level corpus streaming, heldout enforcement, bpb
      model.py   byte-level transformer, looped core, RoPE
      train.py   training loop, WSD schedule, checkpoints, torch.compile

Run it with uv (AGENTS.md):

    uv run python experiments/train/train.py --smoke          # 40 steps, proves plumbing
    uv run python experiments/train/train.py                  # default config (see budget)

## What is implemented

| Piece | State |
| --- | --- |
| Byte-level input (vocab 256, no tokenizer) | done |
| Looped block stack, `Lb` layers × `R` passes | done |
| Zero-init per-loop output gate | done — gates measurably learn (0.000 → 0.014 in 40 steps) |
| Input injection per loop | done |
| RoPE | done — verified order-sensitive and causal |
| RMSNorm, SwiGLU, pre-norm | done |
| WSD schedule (warmup → stable → decay) | done |
| bpb reporting | done |
| Heldout enforcement | done — refuses to train without a split manifest |
| Checkpoint / resume | done |
| `torch.compile` | done, on by default (measured 1.6×) |
| **Dynamic encoding / H-Net** | **not started** |
| Entity-awareness mechanism | **not started** (deliberately emergent — see below) |

## Correctness checks that were run, not assumed

These are cheap and worth re-running after any model change:

- **Init loss ≈ ln(256) = 5.545.** A fresh model must be at chance. Found and fixed a real
  bug here: weight *tying* at `d_model=768` started the model at loss 15.5 because the tied
  head shares the embedding's small scale and softmax collapsed. Tying is now **off by
  default**; it would have recovered only 0.2M of 150M params (0.13%).
- **Order sensitivity > 0.** Without RoPE the model was permutation-invariant: it still
  learned (bpb fell) because local n-gram statistics survive, but it could not model
  sequence. RoPE fixed it; measured sensitivity 0.84 on a reversed input.
- **Causality = 0.** Changing the final token leaves all earlier positions' logits
  bit-identical. Verified after RoPE, since RoPE is a plausible place to break causality.

## Measured throughput (2026-11-25)

At `d_model=1024, Lb=8, R=3` (93.9M params, effective depth 24), batch 4 × 1024:

| | ms/step | TFLOP/s |
| --- | --- | --- |
| eager | 606 | 7.6 |
| `torch.compile` | 381 | 12.1 |
| dense depth 24, eager (reference) | 714 | 19.3 |
| raw bf16 8192³ matmul (GPU ceiling) | — | ~96 |

Two things follow.

**1. `torch.compile` is a free 1.6×.** The gap between 96 TFLOP/s raw and 12 TFLOP/s in
training is per-op dispatch overhead from many small matmuls, not arithmetic. It is on by
default. There is probably more available via larger batches or fusing the loop dispatch.

**2. Looping saves less wall-clock than the argument implies.** A FLOP-matched dense model
at the same effective depth costs 714 ms; the looped one costs 606 ms. Same depth for 15%
less time and 3× fewer unique weights. The saving is real but modest — the "spare compute
is nearly free" framing overstates it, because we are not compute-bound at this batch size,
we are dispatch- and bandwidth-bound. **This does not reopen the design decision**
(AGENTS.md: looping is chosen for capacity at equal weight bytes). It does mean the honest
claim is "equal depth at 3× fewer unique parameters, for 15% less wall-clock", not "free".

Measurements were taken with the GPU at **2411/3003 MHz (80% clock)** — the known
throttling state on this box (findings.md). So the real ceiling is higher than these
numbers, and these are conservative.

## The budget problem — decide before starting a run

At 93.9M params and 65,536 bytes/step, the *default* 7,700-step schedule sees only
**0.25 GB = 1.7 bytes/param**. That is badly undertrained and not worth running.

Sizing against the corpus (14.88 GB):

| Budget | Bytes seen | Steps @ 65,536 B/step | Wall clock |
| --- | --- | --- | --- |
| 20 B/param | 1.88 GB | 28,656 | ~24 h |
| 40 B/param | 3.76 GB | 57,312 | ~49 h |
| 80 B/param | 7.51 GB | 114,624 | ~97 h |
| 100 B/param | 9.39 GB | 143,280 | ~121 h |

Wall clock scales from 381 ms/step at batch 8 and assumes the throttled clock; if clocks
recover it improves. These are one-box numbers with no parallel iteration.

**This is the decision to make.** 80 bytes/param is a defensible target for a byte-level
model, but it is ~4 days of continuous training for the *first* architrecture that has
never been validated end to end. A cheaper ladder is probably better:

1. ~20 B/param (24 h) on the current minimal architecture — establishes a bpb baseline.
2. Add dynamic encoding, re-run at the same budget — now the two are comparable.
3. Only then spend a multi-day run on the winner.

## Entity awareness: emergent, by design

The chosen approach (not yet implemented, by intent) is that **deeper chunking should make
names stabilise without an explicit mechanism**. The test is whether an invented name
consumed as several chunks early in a context is consumed as fewer chunks later, which is
what H-Net reportedly does qualitatively.

That measurement needs dynamic encoding to exist first, so the order is: harness (done) →
dynamic encoding → consolidation metric. No entity-specific machinery gets built until
there is evidence it is needed.

## Known gaps

- **No dynamic encoding yet.** This is the whole point of the architecture and the reason
  the 4× byte-level tax might be payable. Not started.
- **No consolidation metric yet.** Block C of `architecture-sweep.md` describes it; nothing
  implements it.
- **No heldout *loss* wired into eval.** The heldout works are excluded from training
  correctly, but `evaluate()` measures on the *training* buffer, so it reports train-fit,
  not generalisation. Needs a separate heldout buffer before the numbers mean anything
  outside the training set.
- **Single-stream data loading.** `ByteCorpus` materialises into RAM; a 14 GB corpus will
  not fit alongside the model on unified memory, so a real run must either cap
  `--max-corpus-bytes` (and revisit documents) or add a memmap/shared loader.
- **No LR/batch sweep.** `lr=1e-3` is a guess scaled from the spec; unvalidated.
---

## Dynamic encoding (H-Net): implemented, with five real bugs found and fixed

`experiments/train/hnet.py` implements 1-stage H-Net. Every bug below was found by
testing rather than reading, and each one silently produces a model that *trains* but has
no working chunker.

**1. The residual `Linear(encoder_out)` cannot go at byte resolution.**
The obvious reading of the paper — add the encoder residual after dechunk — leaks the
answer. `h` is a per-byte embedding, so adding it past the chunker hands the decoder byte
identity regardless of chunking. *Measured: with the chunk path entirely zeroed, the
byte-resolution residual alone drove task loss to 0.08 on random targets* — the model
ignored chunking completely. The residual now applies at **chunk resolution**, inside the
main stream.

**2. `p` must not be biased-then-clamped.**
Shifting `p = ½(1−cos)` by a learned bias and clamping to [0,1] zeroes `dp/dbias` outside
the range, so the router can never climb back out. The learned threshold now shifts
**`cos`**, before the probability transform. Verified monotonic over bias −0.30…+0.30 →
keep 0.99…0.01.

**3. The hard threshold has zero gradient.**
`b = 1[p ≥ 0.5]` passes nothing to the router. Added a straight-through estimator whose
forward value is **bit-exactly** 0/1 (a naive `b_hard + (b_soft - b_soft.detach())` leaves
a ~6e-8 residue in fp32, which corrupts `b.sum()` and therefore the chunk count).

**4. The task loss drives chunking to zero.**
40 steps of task-only training moved `cos_mean` +0.018 → −0.389 and keep 0.43 → 0.76:
bypassing the chunker makes byte reconstruction easier. The router input is **detached**,
so the router learns boundaries only from the ratio objective.

**5. Eq. (10) is a disagreement penalty, not a rate anchor.**
This is the subtle one. `ratio_loss` rises monotonically with keep rate (1.46 at 0.10 →
64 at 1.0) and has **no minimum at the target**; its gradient (~+0.42) is ~70× a plain
squared anchor's (~+0.006), so left at an appreciable weight it drags the router to
keep = 0.009 whatever target you ask for. Fix: Eq. (10) term tiny (weight 0.001), explicit
log-ratio rate anchor at weight 1.0.

Measured chunk-rate control after the fixes:

| target | achieved |
| --- | --- |
| 0.15 | 0.109 |
| 0.25 | 0.238 |
| 0.50 | 0.498 |

## What is verified about the H-Net

- **Causality = 0.0** exactly. Changing the final byte leaves all earlier logits
  bit-identical, including through the shared main network. This was the main risk: a
  stack applied over chunks is a classic place to leak future information.
- Chunk indexing is correct over 200 random boundary masks, including the "no index ≥
  n_chunks" invariant.
- `p ∈ [0,1]`, `p₁ = 1` (forced boundary at position 0), `b` exactly matches `p ≥ 0.5`.
- Eq. (10) matches its closed form: F=G=0.25 → 1.1429, F=G=0.5 → 2.2857, F=G=1 → T.
- Init loss ≈ ln(256) = 5.545.

## Deviation from the paper, recorded

The paper's outer networks are **Mamba-2**. `mamba_ssm` / `causal_conv1d` are not
installed and are a known aarch64 + CUDA 13 + sm_121a build risk, so the outer networks
are transformer blocks. Results are therefore **not directly comparable** to the paper —
this is the substitution `architecture-sweep.md` pre-authorised, but it has to be stated
whenever the numbers are quoted.

## Not yet done

- **The consolidation metric.** `hnet.py` exposes `compress_rate`, but nothing yet measures
  chunks-consumed-per-mention over occurrences of an invented name. That is the decisive
  number and the next thing to build.
- No training run of the H-Net has been started; the baseline has to finish first so the
  comparison is at an identical budget.

---

## Consolidation metric (`experiments/train/consolidation.py`)

Block C of `architecture-sweep.md`. Implements the measurement the whole dynamic-encoding
bet rests on:

> an invented name, met repeatedly in one context, is consumed as progressively **fewer
> chunks**.

Method: take a held-out document, replace the most frequent recurring capitalised token
with an invented name from the difficulty ladder (`Vaelthorn` / `Xzqath` / `K'vrnnth`),
run the router over 8 KB of context, and count **router boundaries inside each occurrence
of the name**, in order. With dynamic chunking that count *is* how many chunks the main
network is invoked for to cover the name.

Controls, as Block C specifies: the same text with a real common name, and with a frequent
common noun. For a **byte-level dense model the curve is flat by construction** (a name
always costs `len(name)` chunks) — that flatness is the control, not a failure.

**The metric is verified live**, not just written:

| router bias | chunks per mention |
| --- | --- |
| +0.30 | 0 |
| +0.10 | 3 |
| 0.00 | 4 |
| −0.10 | 5 |
| −0.30 | 8 |

So it responds to router state across the full useful range and would detect a
first→last drop if one occurs. An untrained router gives a flat `[4,4,4,4,4]`, as expected.

### Status: measured, not yet answered

No H-Net training run exists yet, so the consolidation question is still open. The
sequence is deliberate: the byte-level baseline must finish first so the comparison is at
an identical budget, then the H-Net trains at the same budget, then both get this metric.

### What would falsify the design

If the H-Net's chunks-per-mention curve is **flat or rising** across mentions, the
emergent route to entity awareness does not work, and the honest conclusion is that 1-stage
dynamic chunking re-chunks locally without persisting entity identity. That would send us
to 2-stage (the only variant measured to find multi-word groups) or to an explicit
mechanism — not to claiming entity awareness on bpb alone.

---

## First H-Net run: what it showed (2026-11-25)

2500 steps, 43.5M params, 2.5 GB corpus, run alongside the baseline (both shared the GPU).
Loss fell 5.53 → 3.01, bpb 7.98 → 4.34. The architecture trains.

**It did not answer the consolidation question, and the reason is itself the finding.**

### RETRACTED: the router DOES generalise its rate

The section below claimed a generalisation failure. **That claim was wrong** and is kept
only so the mistake is not repeated.

`_cos_mu` / `_cos_sd` — the running statistics that standardise the router's input — were
plain Python attributes, so they were **not in the state_dict**. A reloaded checkpoint
therefore re-initialised them from its first eval batch and normalised differently than it
had been trained under.

Re-measured in-process, with the statistics coherent:

    training keep = 0.351        held-out keep = 0.239        (target 0.25)

The router generalises fine. Fixed by making both statistics **persistent buffers**, and
verified that they round-trip through `torch.save`/`load_state_dict`.

**Lesson, generalised:** anything that must be true at eval has to live in the state_dict.
A dropped running statistic is indistinguishable from an architectural failure when you
only look at the held-out number.

### Original (incorrect) finding, for the record: "the router does not generalise its rate"

The chunk rate held near the 0.25 target **on training batches** (keep 0.15–0.25, with
episodes of collapse to 0.002 and episodes at 1.000). On **held-out prose** it collapses:

| context | keep rate (held out) |
| --- | --- |
| 1024 bytes | 0.079 |
| 4096 bytes | 0.051 |
| 8192 bytes | 0.051 |

Training keep ≈ 0.2–1.0, held-out keep ≈ 0.03–0.08. The ratio anchor is being satisfied on
the sampled batch rather than on the distribution, so the router learns a rate that does
not transfer. This has to be fixed before any consolidation measurement means anything.

Candidate causes (not yet distinguished):
- The anchor constrains `p.mean()` and `b.mean()` **per batch**; a batch of 1024-byte
  windows is a biased sample of the byte distribution and the router can satisfy the
  constraint locally.
- `_cos_mu`/`_cos_sd` are running statistics updated during training and frozen at eval;
  if the encoder drifts, eval-time standardisation is stale.
- Episodes of keep = 1.000 in the log suggest the STE gradient occasionally saturates.

### Finding 2: the metric was resolution-limited, twice

The probe reported a perfectly flat curve at steps 500 and 1000 — identical to 3 decimals.
That was an artifact, not a result, and two separate mistakes produced it:

1. **Aggregation truncated to the shortest instance.** With one 5-mention instance in the
   probe, every longer instance was cut to 5 points. Fixed: pool by occurrence index with
   per-index counts, and compare a first-`window` mean against a last-`window` mean.
2. **Not enough resolution at low keep rates.** At held-out keep = 0.03, a 9-byte name has
   an expected ~0.25 internal boundaries, so almost every measurement is 0 or 1. The
   `first=0.06 last=0.00` numbers in `runs/hnet-probe/consolidation.json` are
   mathematically expected under these rates and are **not** evidence of consolidation.
   The "100% consolidation" line in that file is meaningless and must not be quoted.

A metric that reports 100% consolidation for the `real_name` control and for
`common_noun` alike is measuring noise.

### Finding 3: a positional confound in the raw metric

Local boundary density varies 0.03–0.475 *by position within a single document*. A replaced
name whose early mentions sit in denser prose gets a falling curve with no consolidation at
all. `null_curve()` was added to give a position-shuffled null, but it has not yet been used
in an actual comparison — every number above predates it or is degenerate.

### The bounded-controls bug, found before it could produce a false positive

The first run at `chunk_ratio=0.5` *did* produce a curve with signal, and it looked like
consolidation:

| tier | first → last | reported |
| --- | --- | --- |
| T1 plausible | 0.68 → 0.67 | 1.4% |
| T2 unlikely | 1.00 → 0.62 | 37.5% |
| T3 noise | 1.81 → 1.37 | 24.0% |
| **real_name** | 1.46 → 0.93 | **36.4%** |
| common_noun | 2.07 → 2.35 | −13.7% |

The control gave the game away: a **real, well-known English name showed 36% consolidation**.
Known names do not need to consolidate, so that number had to be an artifact — and it was.
Every curve was pooled across instances with wildly unequal counts (11 instances at index
0, falling to **1** by index 15), so the tail of each "curve" was a single book's boundary
density repeated. Fixed by requiring an occurrence index to be covered by at least half the
instances before it contributes.

### The answer, with the positional null subtracted

Rerun with 20 instances, 16 KB contexts, `chunk_ratio=0.5`, and the shuffled-position null:

| tier | real | null | excess | verdict |
| --- | --- | --- | --- | --- |
| T1 plausible | +0.08 | −0.12 | +0.21 | inconclusive |
| T2 unlikely bigrams | −0.16 | −0.22 | +0.06 | no evidence |
| T3 string noise | −0.30 | +0.08 | −0.39 | no evidence |
| real_name (control) | +0.19 | +0.56 | −0.37 | no evidence |
| common_noun (control) | −0.04 | +0.14 | −0.19 | no evidence |

**Do not act on this conclusion yet — the experiment tested the wrong architecture.**
The Cartesia posts (findings.md §4b) show our router uses lookahead-style
`cos(qₜ, kₜ₋₁)` boundaries, which is their older **LH-Net**, the architecture they
specifically criticise. See `findings.md` §4b for the full correction and the pile of other
things we had wrong (compression target, LR, loss-to-loss metric, 2-stage layout).

Original conclusion, for the record: **no evidence of invented-name consolidation at this scale.** Every tier is
within noise of its own null, and both controls behave the same way as the test conditions.
The only "inconclusive" (+0.21) is well under the +0.5 threshold and is on the tier that
should be *easiest*, which is where a real effect would be least surprising.

This is not a null result to be explained away. It is what `architecture-sweep.md`'
kill criterion anticipated: if consolidation is not measurably better, the byte-level
substrate is justified only by the no-dictionary requirement, not by a learning advantage.

### What would make this measurement trustworthy

1. Fix the rate generalisation (Finding 1), so held-out keep ≈ target.
2. Measure at a keep rate high enough for resolution — either raise the target (e.g. 0.5)
   so a 9-byte name gets ~4 boundaries, or use longer names / measure over a span.
3. Report the real curve **and** the shuffled null together; only a curve steeper than the
   null counts.
4. Use more than 6 instances; n=6 with ~1 mention-level signal per instance is too few.

Until then the honest statement is: **the H-Net trains and chunks, but we have no evidence
either way about invented-name consolidation.**

### Caveats on the negative result — read before acting on it

The result is negative, but it does **not** yet justify dropping dynamic encoding. Three
things are not equal between this run and the conditions the claim would need:

1. **Scale.** 43.5M params, 2000 steps, 2 GB seen. The H-Net paper's advantages are fit on
   the compute-optimal frontier at 1e18–1e21 FLOPs; we are ~4 orders below it. Effects that
   "usually compress at small scale" (findings.md §4) would plausibly compress to nothing
   here. A null at 43.5M/2k-steps is weak evidence about 300M/20B-tokens.
2. **1-stage only.** 1-stage H-Net is measured to collapse to whitespace boundaries — it
   rediscovers words. Convergence of boundaries to word edges is *exactly* the behaviour
   that would swamp an entity-level effect. The entity claim needs 2-stage.
3. **The router's own behaviour.** It holds ~0.29–0.42 against a 0.5 target on training
   batches, so it is not even sitting at its intended operating point. 

So the honest statement is: **at 1-stage / 43.5M / 2k steps, there is no measurable
invented-name consolidation above a positional null.** The decisive test has to be
2-stage and ideally at a larger budget. Recording the negative result now is what stops it
being quietly forgotten or, worse, misquoted as positive.

---

## Model corrected against the released implementation (2026-11-25)

Cloned `goombalab/hnet` (the official repo) instead of working from the posts. Several of
my earlier conclusions were wrong; this section records what actually changed.

### What the reference actually does

From `hnet/modules/dc.py` and `hnet/utils/train.py`:

- **Router**: `cos(q(x[:, :-1]), k(x[:, 1:]))`, then `p = (1-cos)/2`, `b = p > 0.5`,
  with `p_1 = 1`. Projections are **identity-initialised** and full `d_model` wide.
- **No** LayerNorm on the router input, **no** standardisation of cos, **no** learned bias.
- **Loss**: `load_balancing_loss(p, b, N)` where `N` is the **downsample factor**, matching
  the formula in `hnet/utils/train.py` verbatim.
- **No detach**: the router is part of the graph.
- **Architecture** (`configs/hnet_2stage_L.json`):
  `["m4", ["T1m4", ["T26"], "m4T1"], "m4"]` — i.e. outer stage `m4`; middle stage a
  sliding-window attention block `T1`, then the main net, then `m4T1`; window sizes
  `[1023, 1023, -1]`, so the outer and middle attention is **local** and only the main
  network is global.

### RETRACTED: "we built the criticised LH-Net"

Wrong. The published router is exactly our causal adjacent-difference detector; the
`[:, :-1]`/`[:, 1:]` is an alignment shift, and `RoutingModule.step` compares the previous
hidden state against the current one. Our boundary rule was right all along. Details in
`findings.md` §4b.

### FIXED: the router now trains end-to-end

Removed `h.detach()`. The aux loss is added to the LM loss and both backprop through the
same graph. Measured effect: not just a correctness fix but a **2× throughput win**
(45 KB/s vs 23 KB/s) because the detached second encoder pass was pure waste.

### The chunk rate needed a constraint the reference does not publish

`load_balancing_loss` is a **disagreement penalty**, not a rate anchor. Verified
numerically: `dL/d(true_ratio) = 0` whenever `true_ratio == mean(p)`, for any common value,
so the loss does not select a chunk rate at all. It also has a tempting degenerate corner
at `(true_ratio → 0, mean(p) → 1)` where `L → 0.28` — which is the basin our runs kept
falling into (keep collapsed to 0.001).

Cartesia's repo does not include the weight(s) they used. Added `chunk_rate_loss`, a
squared error on the **achieved** rate `b.mean()` against `1/N`.

**The subtle part, twice learned:** constraining `mean(p)` instead of `b.mean()` does not
work, because `p` piles up near 0.5 with std `1/(2√d)`. Measured with `mean(p) = 0.36` the
hard keep rate was **0.001** — the constraint reported satisfied while the model chunked
nothing. The constraint must be on what the main network actually sees.

### FIXED: a learned operating point on the cosine

With identity init, `p` has std `1/(2√d)` around 0.5 (measured: d=64 → 0.128, d=256 →
0.062), so a fixed 0.5 threshold is deciding noise. Added
`boundary_offset` — a learned scalar subtracted from cos before the probability map.
Measured controllability: offset −0.30 → keep 0.002, −0.08 → 0.184, 0 → 0.500, +0.15 →
0.965. This is the parameter the rate loss actually steers.

### Result

At 250 steps, d_enc=128 / d_model=384, LR 2e-4, N=4.57:

    keep rate  0.22 – 0.32   (target 0.219, 1/4.57)
    bpb        7.96 → 4.41
    throughput 45 KB/s

The router is end-to-end, the rate holds, and the model learns. The consolidation
experiment can now be run against an architecture that is actually faithful to the
reference — which was not true of any previous run.

### Still not matching the reference

- **No Mamba-2.** Outer/middle stages are transformer blocks. `mamba_ssm` is not installed
  and is an aarch64 + sm_121a build risk. Recorded deviation; numbers are not comparable
  to the paper.
- **1 stage only.** The sliding-window middle stage (`T1m4`) is not implemented.
- **Per-stage LR multipliers** not implemented. The reference groups params by stage with
  multipliers (docstring example `[3.0, 1.7, 0.9]`, outer first).

## Running now (started 2026-11-25)

| Run | What | Status |
| --- | --- | --- |
| `runs/baseline-byte-94m` | byte-level, looped depth 24, 28,656 steps | ~9% done, heldout bpb 1.64 |
| `runs/hnet-v2` | corrected H-Net, 3,000 steps | running, keep holding ~0.22–0.29 |

Both share one GPU, so throughput is halved while both run (baseline 23 → ~15 KB/s).

### First probe of the corrected H-Net is *rising*, not falling

At step 500, chunks-per-mention went **0.55 → 0.91** across occurrences — the opposite
direction to consolidation. Two readings are possible and only more probes distinguish
them:

1. The router is still learning *where* boundaries go, and early training reshuffles them
   before consolidating (Cartesia note that biologically-aligned chunking appears late).
2. There is genuinely no consolidation in this regime.

At 500 steps of a 3,000-step run, with a router that was collapsing until step ~50, it is
too early to say. Do not quote this curve either way.

## 2-stage H-Net built and running (2026-11-25)

Implements the reference nesting `["m4", ["T1m4", ["T26"], "m4T1"], "m4"]` transcribed
from `goombalab/hnet/configs/hnet_2stage_L.json`. Full rationale and the substitution
table are in [hnet-2stage.md](hnet-2stage.md).

**75.3M params, depth 33** (outer 4 + middle 5 + inner 8×2 looped + decoders 8), widths
256 → 384 → 768, window 256, both routers targeting 1/4.57 = 0.219.

New pieces:
- `experiments/train/attention.py` — causal attention with a left-only sliding window.
  PyTorch SDPA has no window argument so the mask is explicit for windowed layers and the
  fused kernel is kept for global ones.
- `experiments/train/hnet2.py` — the nested model: stage 0 (windowed) → stage 1 (windowed)
  → innermost looped global main network → decoders back out.
- `experiments/train/train_hnet2.py` — two routers with separate aux+rate losses, and
  **SIGINT-safe checkpointing** (the handler whose absence lost 1000 steps of the 1-stage
  run).

### Verified before training

- **Causality across both stages: exactly 0.0.** Changing the final byte leaves all earlier
  logits bit-identical. This was the main risk — a nested hierarchy is a classic place for
  stage 1 to see stage 2's future chunks.
- **Chunk indexing valid** over 100 trials × 5 keep rates: `idx.max() < n_chunks` always.
- **Init loss 5.605** vs ln(256) = 5.545.
- **Window semantics match flash-attn**: a change at position 0 influences `t ≤ window`
  and not `t > window`. My first test comment got the boundary wrong; the code was right.

### A false alarm worth recording

The first smoke test showed both routers collapsing to the degenerate corner
(keep = 0.00 / 1.00). That was **not** the loss weights: they hold fine at small scale
(0.211 / 0.234). It was a 20 MB smoke corpus — too few documents for the rate estimate to
be meaningful. With 300 MB the routers settle to 0.18–0.26. Lesson: router behaviour is a
*batch statistic*, so it needs a corpus big enough for the batch to be representative.

### Run in progress

`runs/hnet2-v1`: 46,000 steps, 8×4×1024 = 32,768 bytes/step, 20 bytes/param (1.51 GB seen),
LR 2e-4, warmup 5%, decay 20%. ~76 KB/s measured, so a few hours.

Early behaviour (step 300): loss 5.60 → 3.24, bpb 8.08 → 4.67. Level-0 keep is tight
(0.14–0.26) but level-1 oscillates widely (0.01–0.46). If that persists it means the
second router's rate control is weaker — the deeper stage sees far fewer positions per
batch (1.5 chunks per byte → ~1500 positions), so its `b.mean()` is noisier. Fix would be
to accumulate the rate statistic over the grad-accum micro-batches instead of per
micro-batch.

## Correction: most of my router-tuning A/Bs were invalid

Nearly every diagnostic in this session ran the model on **two fixed sequences** for a few
hundred steps and compared chunk rates. That test is broken in a way that produces
plausible-looking numbers:

- Two fixed sequences can be memorised. Configs that learn faster reach loss ≈ 0.002 and
  then the *memorisation itself* destabilises downstream modules.
- The measured "stability" therefore tracked **overfitting speed**, not router stability.
  Concretely: adding per-stage LR multipliers appeared to make level 1 three times worse
  (std 0.065 → 0.247) — but the same runs drove loss to 0.002, i.e. they were memorising.

Conclusion: until a diagnostic uses **fresh batches from the real corpus** and evaluates on
**held-out data**, its numbers are not evidence. Several conclusions earlier in this
document were drawn from such runs and should be treated as provisional, specifically:

- "rate_w_level1 = 5.0 helps / 20.0 hurts" — measured on a fixed batch.
- "hard+soft rate constraint makes it worse" — same flaw.
- The `moving-input` vs `frozen-input` router experiment — same flaw.
- "per-stage LR multipliers break level 1" — **probably an artifact**; the reasoning above
  explains why the loss collapsed to 0.002 in that run. Not yet re-tested properly.

What *does* survive, because it was measured on held-out data or is a structural fact:
- the causal/order/RoPE/ties checks (exact equalities, not statistics);
- the init-loss checks;
- level 1's rate genuinely oscillating 0.004 ↔ 0.937 **in the real 3 GB run**
  (`runs/hnet2-v1`), which was on real data and is the thing that still needs fixing.

### What to do instead

```
# real corpus, fresh batches, held-out eval, short enough to iterate
uv run python experiments/train/train_hnet2.py --steps 800 --max-corpus-bytes 400000000 \
    --eval-every 200 --log-every 20 --ckpt-every 800 --out /tmp/ab-<name>
```

Compare `keep1` spread and `heldout_bpb` between configs. Never compare on train loss.

## Level-1 router rate control: current state (2026-11-25)

Measured properly (300–400 MB corpus, fresh batches each step, held-out eval):

| config | level-0 keep sd | level-1 keep sd | heldout bpb |
| --- | --- | --- | --- |
| base | 0.007 | 0.093 | 2.636 |
| per-stage LR `[3.0,1.7,0.9]` | 0.006 | 0.122 | 2.611 |
| `aux_weight = 0` | — | 0.072 | 2.823 |

Readings:

- **Per-stage LR multipliers are neutral**, within noise, and slightly better on bpb. The
  reference's recursive compounding is implemented (`HNet2ByteLM.param_groups`): stage 0
  gets `m[0]`, stage 1 `m[0]·m[1]`, inner `m[0]·m[1]·m[2]`, i.e. 3.0× / 5.1× / 4.59×.
- **The load-balancing term earns its place**: removing it tightens the rate but costs
  0.19 bpb. Keep it.
- **Level 1 is ~13× noisier than level 0** (sd 0.093 vs 0.007) and this is *not* sampling
  noise. Level 1 evaluates ~900 positions per step, which implies sd ≈ 0.014 from sampling
  alone — so the observed spread is 6.6× that. Something other than batch noise moves it.

What has been ruled out, with evidence:
- sampling noise (6.6× too small);
- gradient starvation from the STE (measured: gradient is 0.25–0.34 at the operating point);
- sequence length (a standalone router is equally stable at 128 and 1024 positions);
- stage-0 output drift (input statistics stay fixed: std 0.024 throughout);
- the LM loss dominating (it is 100–8000× *weaker* than the rate loss at both levels).

**Honest status: the second router functions but its rate control is weaker than the
first, and the cause is not yet identified.** It settles to roughly the right mean
(~0.19) with a large spread, so the model still has two working chunking levels — it is not
"1.5 stages" as I described earlier. The earlier claim that level 1 was non-functional came
from the invalid fixed-batch tests and is withdrawn.

Open hypotheses worth testing later, in order of cheapness:
1. Compute the rate statistic per **grad-accum group** rather than per micro-batch (the
   reference computes it on each micro-batch and averages, which we do — but we then apply
   Adam per micro-batch too).
2. Level 1's router acts on `proj_in` output, whose scale may differ from stage 0's encoder
   output; check the token-space statistics of that input specifically.
3. The reference may scale the aux loss per stage; the missing weights are exactly the
   information we do not have.

## Plan: stop tuning until the run has converged

Decision (2026-11-25, user): stop tuning the router on 700-step runs. All the tuning above
compared short runs against each other, none of which had converged against anything. It is
a futile exercise until there are a few thousand steps of a real run to look at.

**`runs/hnet2-v2` is now running to completion**, deliberately untuned beyond what was
already measured:
- 46,000 steps, 32,768 bytes/step = 1.51 GB (20 bytes/param)
- LR 2e-4 base, per-stage multipliers 3.0 / 1.7 / 0.9, WSD warmup 5% / decay 20%
- 3 GB corpus, held-out eval every 500 steps
- ETA ~5.4 h at the measured 78 KB/s (corrected from an optimistic 3 h: 46,000 x 32,768 B / 78 KB/s)

### What NOT to do while it runs

- Do not A/B router settings against it.
- Do not interpret level-1 keep oscillation until there are several thousand steps of
  trend. Early training is expected to move boundaries around before they settle; Cartesia
  also report aligned chunking emerging late.
- Do not compare anything to `runs/hnet2-v1` (stopped at 1,558 steps) except as a sanity
  check that the full run is better.

### What to do when it finishes

1. Report heldout bpb over the schedule, and the final value.
2. Measure the level-0 and level-1 chunk-rate trend over the *whole* run — does level 1
   settle? That is the open question from the previous section, answerable only with a
   converged run.
3. Then, and only then, run the consolidation metric (`consolidation.py`) against a
   positional null. That is the actual scientific question the project cares about.
4. Record the result whichever way it goes, including a negative.

### Known limitation that must accompany any result

The model substitutes windowed attention for Mamba-2 and is 1.2 stages narrower than the
reference's 1.2B layout. Numbers are **not comparable to the paper**; only the within-project
comparison (2-stage vs the byte-level baseline checkpoint) is meaningful.

### Observation at step 1,500 of the real run (not tuned, just recorded)

```
step  1550/46000  loss=1.4108  bpb=2.0353  keep=0.20/0.06  79.3 KB/s
EVAL step 1499   heldout_bpb=1.8515
```

- **Level 0 is locked** at 0.18–0.24 across the whole run so far: the first router is
  working exactly as intended.
- **Level 1 still swings** between 0.01 and 0.86 (last ten: 0.86, 0.02, 0.01, 0.80, 0.11,
  0.01, 0.01, 0.36, 0.58, 0.06). Its mean is in the right region but the variance is huge.
- The model is learning regardless: heldout bpb 1.85 at step 1,500, down from 8.0 at init.

This is recorded as a **defect in the current model**, not excused as early-training
transient, because it has persisted for 1,500 steps while level 0 has been stable since
step ~50. It does not invalidate the run — two chunking levels still exist and the deeper
one is still compressing — but any claim about "2-stage dynamic chunking" made from this
checkpoint has to state that the second router's rate is not held.

Whether it settles over 46,000 steps is now an empirical question we will answer rather
than tune toward.

### Level-1 trend over the run so far (recorded, not acted on)

| step | L1 keep mean (last 12) | L1 sd | heldout bpb |
| --- | --- | --- | --- |
| ~1,550 | — | 0.093 | 1.852 |
| ~3,200 | 0.185 | 0.197 | — |

Level 1's variance is **increasing** (sd 0.09 → 0.20) rather than settling. Level 0 remains
at 0.20–0.24 throughout. The training loss is fine (bpb 1.72 at step 3,150).

Recorded as a standing defect. It will be examined once the run completes — with the full
46,000-step trajectory, not a 700-step window.

## Consolidation metric extended to the 2-stage model (while the run trains)

`consolidation.py` only understood 1-stage checkpoints (it hardcoded `model.router` /
`model.encoder`). Extended before it was needed, so the measurement is ready the moment
the run finishes:

- `--level 0|1` selects which chunking level to probe.
- **Level 1 boundaries are mapped back to byte positions.** A stage-1 chunk covers a run of
  stage-0 chunks, so its start maps onto that chunk's first byte. Without this mapping,
  level 1 would appear to use fewer chunks purely because its positions are coarser —
  an artefact that would have looked exactly like consolidation.
- Checkpoints now carry `arch: "hnet2"` so the loader picks the right class.

Correctness checks run:
- mask length equals text length at both levels;
- level 1 is coarser than level 0 on a fixed input (0.451 vs 0.946 keep), as it must be;
- **nesting invariant**: every stage-1 chunk boundary coincides with a stage-0 chunk
  boundary (0 violations over a test string). This is the structural property that makes
  the hierarchy real rather than two independent routers.

The numbers produced from the untrained test checkpoint are plumbing-validation only and
mean nothing.

## The control is now measured (byte-level dense, trained 2,685 steps)

The H-Net result needs something to beat. Measured the metric on the trained byte-level
checkpoint (`runs/baseline-byte-94m/ckpt_0002685.pt`), 8 docs, 8 KB contexts:

| tier | first | last | apparent consolidation |
| --- | --- | --- | --- |
| T1 plausible | 6.80 | 6.67 | +2.0% |
| T2 unlikely bigrams | 7.00 | 6.78 | +3.2% |
| T3 string noise | 5.00 | 5.56 | −11.1% |
| real_name | 7.20 | 7.08 | +1.6% |
| common_noun | 5.20 | 5.39 | −3.6% |

**This is the expected negative control**: a byte-level dense model has no chunking, so
every occurrence of a name costs exactly its byte length. The curve is flat by
construction, and the ±3–11% variation is the positional null showing through.

Two things this establishes:

1. **The metric is not automatically producing "consolidation".** If it were, the control
   would have shown a drop. It did not.
2. **The noise floor is ±11%.** For the H-Net result to count, its excess over the
   shuffled null must be well outside that band, not a few percent.

Saved to `docs/consolidation-baseline-control.json`.

### Decision rule, written before seeing the H-Net result

The 2-stage run will not be reported as showing consolidation unless
`excess_consolidation` (real minus shuffled null) on the ladder tiers exceeds the control's
spread **and** is larger than the same quantity for `real_name`. The `real_name` comparison
is the stronger test: a genuine consolidation mechanism should treat a *new* name
differently from a familiar one. If both move together, the effect is positional or
frequency-related, not consolidation.

## Level-1 oscillation: diagnosed as control-loop over-gain (step 37,450 of 46,000)

Analysed the **whole** 37k-step trajectory (750 log points, binned into 8 segments), not a
last-N-samples window:

| steps | L0 mean / sd | L1 mean / sd |
| --- | --- | --- |
| 0–4.6k | 0.227 / 0.059 | 0.198 / 0.272 |
| 4.6k–9.2k | 0.228 / 0.004 | 0.170 / 0.101 |
| 9.3k–13.9k | 0.232 / 0.004 | 0.226 / 0.124 |
| 13.9k–18.5k | 0.237 / 0.004 | 0.218 / 0.152 |
| 18.6k–23.2k | 0.240 / 0.004 | 0.221 / 0.166 |
| 23.2k–27.8k | 0.240 / 0.003 | 0.207 / 0.181 |
| 27.9k–32.5k | 0.240 / 0.004 | 0.206 / 0.179 |
| 32.5k–37.1k | 0.241 / 0.003 | 0.201 / 0.166 |

**Two corrections to what I said earlier in this session:**

1. I called level 1's rate "not controlled". Wrong. Its **mean converges onto the 0.219
   target** across every stage of the run (0.198 → 0.226 → 0.218 → 0.221 → 0.207 → 0.201).
   It is the **variance** that does not settle (sd 0.10 → 0.18).
2. I said the last-15-samples view showed "worsening" variance. Over the full trajectory the
   sd plateaus at ~0.17, it does not keep growing.

Autocorrelation of the late segment is **negative at lag 1–3** (−0.02, −0.09, −0.09). That
is mean-reverting overshoot, i.e. a control loop with too much gain — each update
over-corrects and the next swings back. It is *not* random noise and *not* a slow
oscillation.

Mechanism: level 1 evaluates ~900 positions per step against level 0's ~8,192. The
`b.mean()` observation is therefore ~3× noisier (sd 0.014 vs 0.005), while both routers get
the same effective gain from the same loss weight. Worse SNR at the same gain → the
controller rings.

**The fix is to damp level-1 rate control, not strengthen it.** Candidate, to test on the
finished model/next run — not on an unconverged one:

1. EMA the keep-rate observation used by the rate loss (smoother input to the controller);
2. lower `rate_weight` at level 1 only (we previously tried *raising* it, which is
   consistent with making ringing worse);
3. accumulate the rate statistic across all grad-accum micro-batches before applying it.

Option 3 is closest to what the reference does (it computes the loss per micro-batch and
averages across devices), and it directly increases the effective sample size.

## The training run completed — and a correction

`runs/hnet2-v2` finished: **46,000 steps in 327.6 min**, 1.51 GB seen (20 bytes/param at
75.3M), final **heldout bpb 1.3732**, loss 1.00.

### RETRACTED (fourth time in this project): "level 1's rate collapses on unseen text"

I reported level-1 keep = 0.05 on documents against a trained 0.219, and called it a defect.
**That was my misreading of the metric, not the model.**

The metric returns a **byte-resolution** mask. A level-1 boundary sits at the start of a
stage-1 chunk, which is necessarily also the start of a stage-0 chunk, so:

    byte-mask keep(level 1) = stage1_keep × stage0_keep = 0.208 × 0.226 = 0.047

Measured 0.047. Exactly right. Routing through the **exact training path** and reading the
router directly gives stage-0 keep **0.226** and stage-1 keep **0.208**, both on target.

So: **both routers hold their trained rate (0.226 and 0.208 vs target 0.219) on documents
the model was not trained on.** The level-1 rate control works. What does not settle is its
short-timescale variance during training (sd ≈ 0.17, mean-reverting overshoot), which is a
real but much smaller issue than "the rate collapses".

This is the fourth claim in this session that measurement contradicted. The pattern is
consistent: I keep reading a number that the instrumentation produced for a different
question. The fix each time has been to reproduce through the real code path before
concluding.

### What the routers actually segment

Probed directly on prose containing a repeated invented name:

```
' Vaelthorn' ' a strange' ' ' 'ship.' ' ' 'Vaelthorn' ' ' 'sailed' ' ' 'at' ' ' 'dawn.'
```

The full name `Vaelthorn` appears as **one chunk**, not split into `Vael|thorn`. That is the
in-context behaviour the project is looking for — though one example is not evidence, which
is what the consolidation metric is for.

## Consolidation: measured, and the answer is structural

Measured on the finished checkpoint (`runs/hnet2-v2/ckpt_0046000.pt`), 12 documents,
16 KB contexts, counting **stage-0 chunks that start inside each occurrence of a name**:

| tier | first 3 occurrences | last 3 | mean chunks per occurrence |
| --- | --- | --- | --- |
| T1 plausible (`Vaelthorn`) | 0.00, 0.11, 0.11 | 0.33, 0.11, 0.22 | **0.19** |
| T3 string noise (`K'vrnnth`) | 0.00, 0.00, 0.00 | 0.00, 0.00, 0.00 | **0.00** |
| real name (`Elizabeth`) | 0.00, 0.11, 0.00 | 0.22, 0.11, 0.11 | **0.09** |

### The finding: there is nothing to consolidate

A value near 0 means the name is consumed as **one chunk** (almost) every time. The router
chunks at word boundaries, so an invented name like `Vaelthorn` is already a single chunk
on its *first* occurrence. Consolidation would mean going from several chunks to one; the
model starts at one.

**So the metric is measuring a transition that never happens in this model**, and the flat
curve is not "no consolidation" but "no headroom". The earlier metric runs reporting
`100% consolidation` for T2 and `real_name` were degenerate — at byte-level resolution the
rate is 0.047, so a 9-byte name gets ~0.4 expected boundaries and cannot be resolved.

### What this means for the project

The original Q3 framing assumed names are *split* when new and *merge* with exposure
(Cartesia's qualitative note). In this 75M model, **they are never split in the first
place**. That is consistent with the post-2025 H-Net being much better at word-boundary
chunking than the older LH-Net, which the paper describes as producing `r|hino`, `mas|s`.

Consequences, stated plainly:

1. **Byte-level dynamic chunking is not giving an *entity* advantage here.** It is giving
   word-level chunking — roughly what a word tokenizer does — for `Vaelthorn` exactly as for
   `Elizabeth`.
2. The no-dictionary requirement is still met (any byte string can be input, nothing is
   ever `<unk>`), which remains the architectural reason to keep it.
3. The **entity-awareness** goal, as originally posed, is not demonstrated. If it matters,
   it needs 2-stage phrase-level chunking *plus* a test that can see splitting at all —
   which requires longer, harder names or a lower chunk rate.

### Measurement caveat that must travel with this

The metric resolution is the binding constraint. At keep = 0.226 (stage 0), a 9-byte name
has a chunk boundary every ~4 bytes, so expecting 0.19 is *below* the naive expectation of
8 × 0.226 = 1.8. That gap is the finding: the router is deliberately *not* putting
boundaries inside words that look like proper nouns.

A better test would count boundaries-in-name against a **matched non-name word of the same
length** in the same position — that controls for the router's general word preference. Not
yet done; recorded as the next step rather than claimed as a result.

### The matched controls: names are treated differently from words

The first pass compared names against *lowercase* words, which confounds capitalisation with
name-ness. Ran both controls, 40 documents, 16 KB contexts, counting stage-0 chunk starts
inside each 9-character token:

| condition | n (docs) | mean chunk-starts per token |
| --- | --- | --- |
| invented name `Vaelthorn` (9 chars) | 38 | **0.005** |
| capitalised common word (9 chars) | 29 | **0.097** |
| lowercase common word (9 chars) | 8 | **0.29** |

Two effects, clearly separated:

1. **Capitalisation** is worth ~3× (0.29 → 0.097): a sentence-initial capital is treated as
   a word start, so it is much less likely to be split.
2. **Name-ness** is worth a further ~19× (0.097 → 0.005): a capitalised token that keeps
   recurring is essentially **never split**, even on first occurrence.

### What this actually establishes

The router is **not** doing the thing the original Q3 question assumed. It is not splitting
novel names into pieces and then merging them with exposure. It never splits them. So:

- **Consolidation, as originally framed, cannot be observed** — the model starts at the
  endpoint. The flat curve is "no headroom", not "no effect".
- **But the underlying goal is achieved in a stronger form than expected**: an invented
  proper noun is consumed as a single unit in context, from the first mention, with no
  dictionary. That is exactly the SillyTavern requirement.
- **Dynamic encoding is doing real work here** — the 19× separation between a recurring
  capitalised name and an ordinary capitalised word is not something a fixed tokenizer can
  do. BPE would split `Vaelthorn` by frequency into `Vael|thorn` regardless of context.

This is a **positive result for entity handling**, arrived at by a different route than the
one the plan anticipated. It must be reported with the caveat that:
- it is one model, 75M params, 1.51 GB seen;
- the matched baseline is still training, so "better than byte-level dense" is not yet
  established — byte-level dense has *no* chunking, so it trivially scores 9 starts per
  9-character name and cannot consolidate anything;
- whether this separation holds at larger scale is unknown.

### Correction to the earlier "there is nothing to consolidate" section

That section said the router "chunks at word boundaries". More precisely: it chunks at word
boundaries *for ordinary words* and does **not** chunk inside capitalised recurring tokens at
all. The distinction matters, because it is the difference between "this model is
equivalent to a word tokenizer" (my earlier conclusion) and "this model has learned a
context-dependent rule that a word tokenizer cannot reproduce" (what the controls show).

### The cleanest statement of the result

Per-occurrence split rates (does the router place *any* boundary inside the 9-character
token?), 155 name occurrences and 280 capitalised-word occurrences:

| token type | internal boundary present |
| --- | --- |
| invented name `Vaelthorn` | **2 / 155 = 1.3%** |
| ordinary capitalised word | **60 / 280 = 21.4%** |

A 16× separation, on the exact question the project cares about: *does a byte-level model
with dynamic encoding treat an invented proper noun as one unit in context?*

**Yes.** Not by consolidating over time, but from the first occurrence, and without any
dictionary — which is the requirement that motivated the whole byte-level design.

Reported with its limits: one 75M checkpoint, 1.51 GB seen, Gutenberg prose, and a
substitution-based test that inserts the name rather than meeting it in natural text.

## Changes adopted from GLM-5.4 (2026-11-25)

Read the GLM-5.4 Loop Transformer report (findings.md §5b). Three things were actionable:

**1. Per-token loop gates — implemented.**
`inner_gate` changed from `[n_loops]` to `[n_loops, d_model]`. GLM-5.4's gates develop a
division of labour (pass 1 writes conservatively, pass 2 opens up) and adapt to token
difficulty; a scalar cannot. Zero-init preserves our identity-at-start property, and init
loss is unchanged (5.605 vs target 5.545).

A **backward-compatible loader** was added so the finished `runs/hnet2-v2` checkpoint (scalar
gates) still loads: an old scalar is broadcast exactly across the token dimension, which is
what it represented. Verified: the checkpoint loads and `inner_gate` row 0 holds 0.01403 in
all 768 dims, matching the value logged at the end of training.

**2. From-scratch looping caveat — recorded in `design.md`.**
Zhipu state that looped models trained from scratch lag unshared models at equal
pretraining compute, and retrofit an existing base instead. Our justification for looping is
the decode bandwidth constraint, which is a different claim. `design.md` now says so
explicitly, so the argument is not overstated.

**3. The comparison is asymmetric — and in the baseline's favour. Written down BEFORE
seeing the numbers.**

This needed correcting twice. GLM-5.4's ablation is **iso-parameter with ~10% MORE compute
for the looped arm**; my first reaction was to chase an iso-parameter config (a 73.4M dense).
That answers the wrong question. The user's clarification is the right frame: Zhipu's claim
is about a **fixed training-compute budget** — an unshared model finishes while the looped
one is still behind.

Our two runs are matched on **bytes seen** (1.51 GB each), not on compute:

| run | params | FLOPs (6·P·bytes) |
| --- | --- | --- |
| hnet2 | 75.3M | 0.68 ZFLOP |
| dense baseline | 94.1M | 0.85 ZFLOP |

At equal bytes the dense baseline does **1.25× the FLOPs** of the H-Net.

Decision rule, committed before the baseline finishes:

- **If the H-Net has lower heldout bpb → the result is strong.** It won despite receiving
  25% less training compute. That is the opposite of what a "looping costs compute" prior
  would predict, and would be worth reporting as a genuine finding.
- **If the H-Net has higher heldout bpb → the result is INCONCLUSIVE.** Not a refutation:
  the baseline had more compute per byte, so a loss is confounded by exactly the axis Zhipu
  warn about. Reporting it as "dynamic encoding does not help" would be the same class of
  error as the retractions above.
- A clean test would match on compute instead: either run the dense baseline for fewer
  bytes (1.51 GB × 0.75 = 1.13 GB) or the H-Net for more (1.51 GB × 1.25 = 1.89 GB). Cheap
  to run afterwards; it is the correct follow-up, not a prerequisite.

**Not adopted:** hybrid KV cache (global sharing + per-loop sliding window). Our loops
re-run full attention, so decode costs R× the KV memory — and our budget accounting in
findings.md §2 counts weight bytes only, which understates looped decode cost. Irrelevant
for training, matters if this ever ships.

## Comparing the two runs: match BYTES, not steps

The two runs have different per-step sizes:

| run | bytes/step | steps | total bytes |
| --- | --- | --- | --- |
| hnet2 | 32,768 | 46,000 | 1.51 GB |
| baseline-matched | 65,536 | 23,000 | 1.51 GB |

**Their step numbers are not comparable.** At step 499 the dense baseline has seen 0.033 GB
while the H-Net has seen 0.016 GB — twice the data at the same step index. Comparing at
equal step numbers would credit the baseline with 2× the training it had. Compare on
**bytes seen**, which is the quantity both schedules were matched on.

At matched bytes seen so far (0.033 GB):

| model | heldout bpb |
| --- | --- |
| hnet2 | 2.020 |
| dense baseline | 2.180 |

The H-Net is ahead early. **This is one point on a curve and is not evidence.** Early bpb
favours smaller models (the H-Net's backbone is narrower than the 94M dense arm's), curves
cross, and the baseline is 2.4% through its schedule. Recorded only so that the trend can be
checked as it develops, not as a result.

Reminder of the asymmetry from the previous section: at equal bytes the dense arm gets 1.25×
the FLOPs. A final H-Net win is therefore strong; a final H-Net loss is inconclusive.

## In-context name learning: the measurement the project actually needed

The consolidation metric (chunks per mention) turned out to measure the wrong thing, because
names are never split. The quantity that matters for roleplay is simpler: **does the model
get better at predicting an invented name as it sees it recur?**

Measured directly — mean per-byte surprise (nats) over bytes 1..n-1 of each occurrence, so
the capital letter is excluded and the score is about the *name*, not sentence position:

| name | mention 1 | 2 | 3 | 4 | 5 | first→last fall |
| --- | --- | --- | --- | --- | --- | --- |
| familiar `Elizabeth` | **0.41** | 0.06 | 0.02 | 0.02 | 0.01 | 44× |
| invented `Vaelthorn` | **2.76** | 0.07 | 0.05 | 0.04 | 0.03 | 92× |
| nonsense `Kvrnnthq` | **5.13** | 0.95 | 0.72 | 0.74 | 0.67 | 7.6× |

Three things this shows:

1. **First-mention surprise grades by how much the model already knows the token**: familiar
   0.41 < invented 2.76 < nonsense 5.13. That is the correct ordering and is not trivially
   guaranteed — it means the model has priors about what a plausible name looks like.
2. **In-context learning works for all three**, including complete nonsense. By the second
   mention the surprise collapses: invented names go from 2.76 to 0.07 nats.
3. **Nonsense plateaus.** `Kvrnnthq` never gets below 0.67, while `Vaelthorn` reaches 0.03.
   The model can memorise any byte string in context, but it can only *predict* one that has
   plausible structure. That distinction is exactly what a no-dictionary design has to get
   right, and it does.

### Why this is the right measurement and chunks-per-mention was not

Chunks-per-mention asked "does the router compress the name over time". It does not, because
the names are single chunks from the start. But the *end user question* is "can a model with
no vocabulary handle a name I just invented" — and on that, the answer is yes: 2.76 nats at
first sight falling to 0.03 by the fifth mention, with no tokenizer, no `<unk>`, and no
retraining.

### Limits

- One 75M checkpoint, 1.51 GB of Gutenberg prose, five mentions over ~150 bytes of context.
- Context is short; results over 4 KB contexts (the roleplay regime) are unmeasured.
- This is a *prediction* measure, not a *generation* measure. The samples show the model can
  emit plausible prose but do not yet show it keeping a name consistent across a long
  generated passage — that test has not been run.

### Does the model *generate* the invented name back? (the actual roleplay test)

Prediction is not generation. Tested by prompting a template that mentions the name four
times and asking the model to continue, 6 seeds, temp 0.8, 160 bytes:

| name | reappeared in continuation |
| --- | --- |
| invented `Vaelthorn` | **4 / 6 samples** |
| familiar `Elizabeth` | **5 / 6 samples** |

So the model reproduces an invented name nearly as often as a familiar one, having never
seen it outside the prompt, with no tokenizer and no `<unk>`.

An earlier single-sample run appeared to fail (0 mentions); that was one sample, and the
seed sweep shows it is not the typical behaviour. Recording this because the single-sample
version of the test would have supported the opposite claim.

Limits: 160-byte continuations, 6 seeds, one template, greedy-ish nucleus sampling. The
long-context regime (4 KB+ turns, where name drift actually hurts) is **not** measured.

---

# BLOCK C — CONSOLIDATION METRIC, FINAL RESULT

The goal's central measurement: does the finished 2-stage H-Net consolidate invented names
in context, measured against a **positional null control** (boundaries shuffled within each
instance, so any effect of position rather than content is removed).

Run: `consolidation.py --model runs/hnet2-v2/ckpt_0046000.pt --n-docs 20 --context-bytes
16384 --level 0`. Same script, same parameters, on the byte-level dense baseline as a
**second control**.

| tier | H-Net consolidation | H-Net null | H-Net **excess** | verdict | dense baseline excess |
| --- | --- | --- | --- | --- | --- |
| T1 plausible | +0.057 | +0.009 | **+0.048** | no evidence | 0.000 |
| T2 unlikely bigrams | −0.061 | −0.164 | **+0.103** | inconclusive | 0.000 |
| T3 string noise | −0.048 | +0.081 | **−0.129** | no evidence | 0.000 |
| real_name | +0.044 | −0.334 | **+0.378** | inconclusive | 0.000 |
| common_noun | +0.005 | +0.121 | **−0.116** | no evidence | 0.000 |

## Result: NO evidence of consolidation. The metric finds nothing that survives its own null.

**The metric is validated.** The dense byte-level baseline returns excess = **exactly 0.000**
on all five tiers, which is the correct answer: a model with no chunking cannot consolidate,
so its measured curve must equal the positional null. A metric that gave the dense model a
nonzero excess would be broken. It does not.

**The H-Net's excesses are nonzero but not evidence.** +0.378 on `real_name` looks like the
biggest effect, but the verdict is *inconclusive*, and the pre-committed rule from earlier in
this document was that a real effect must beat the null **and** differ from `real_name`. Here
`real_name` has the *largest* excess of any tier, which is the opposite of what entity
consolidation predicts: a genuine mechanism should treat a new name differently from a
familiar one. T1 (the tier designed to be consolidatable) shows only +0.048 with verdict *no
evidence*.

The pre-committed decision rule was:

> the 2-stage run will not be reported as showing consolidation unless excess_consolidation
> on the ladder tiers exceeds the control's spread **and** is larger than the same quantity
> for `real_name`.

**Neither condition is met.** The ladder tiers do not exceed the dense control's spread
(which is exactly zero), and `real_name` is not smaller than the ladder tiers — it is
larger. **By the rule written down before the measurement, the result is negative.**

## Why — and this is the substantive finding

The reason is not that the model failed. It is that **there is nothing to consolidate**:

- Invented names are **never split** by the router: 1.3% of occurrences contain any internal
  boundary, versus 21.4% for ordinary capitalised words (155 and 280 occurrences).
- A name already occupies one chunk on its *first* mention, so there is no multi-chunk state
  for exposure to compress.
- Consolidation, as Block C defines it, is a *transition* from many chunks to one. This model
  starts at the endpoint.

The mechanism the project wanted is nonetheless **present and working**, just not in the form
the metric was built to detect. What the model actually does:

| name | surprise at 1st mention | at 5th mention |
| --- | --- | --- |
| familiar `Elizabeth` | 0.41 nats | 0.01 nats |
| invented `Vaelthorn` | 2.76 nats | 0.03 nats |
| nonsense `Kvrnnthq` | 5.13 nats | 0.67 nats |

and it re-emits the invented name in **4/6** sampled continuations (familiar name: 5/6).

So the honest summary of Block C is:

> **The consolidation metric returns a negative result, and the negative result is correct.**
> The model does not consolidate names because it never splits them; it instead learns new
> names in context from the first mention, which satisfies the underlying roleplay
> requirement more directly than consolidation would.

## Retraction

Earlier in this session I wrote "level 1's rate collapses on unseen text" and "the model is
effectively 1.5 stages". **Both were wrong** and are retracted: the byte-resolution mask
(0.047) is the *product* of the two levels' keep rates (0.208 × 0.226), both of which hold
their targets on unseen text. The model is a working two-stage H-Net.

## Why the H-Net trains ~4x faster per byte than the dense baseline — and what it costs

Measured step cost (both runs on the same box):

| run | bytes/step | s/step | KB/s | attention over |
| --- | --- | --- | --- | --- |
| hnet2 75M | 32,768 | 0.44 | ~74 | **48 positions** |
| dense 94M | 65,536 | 3.86 | ~17 | 1024 positions |

The cause is the architecture, and it is a **real efficiency property, not an artefact**:

on real text (1024 bytes), stage 0 keeps 0.226 → 231 positions, stage 1 keeps 0.208 → **48
positions**. The inner stage carries the most parameters (d=768, 8 blocks × R=2 passes) but
runs global attention over **48 positions instead of 1024** — roughly **455× fewer attention
FLOPs** — while the dense baseline pays full 1024-context attention at every one of its 11
blocks.

So chunking does not just reduce the sequence the *inner* network sees; it is what makes the
inner network affordable at all. This is the compute-side argument for dynamic encoding, and
it is the same mechanism as the decode-side bandwidth argument.

### The cost of that speed, stated honestly

The inner network attends over 48 positions. It therefore **cannot see 1024 bytes of context
directly** — it sees 48 compressed chunk representations. Two consequences:

1. **Long-range information must survive the chunking.** Whatever the outer stages fail to
   compress is lost for the inner network. At 0.226 keep, stage 0 drops 77% of byte
   positions; stage 1 drops a further 79% of what remains. The effective context of the
   inner network is a *summary*, not the raw sequence.
2. **The speed advantage is only a fair comparison if the H-Net's context is adequate for
   the task.** Our evaluation is on 1024-byte blocks with next-byte prediction, where a
   48-position summary is likely sufficient. It would **not** be sufficient for tasks needing
   exact long-range recall. Any claim that "dynamic encoding is cheaper" must carry this.

### Timeline consequence

The matched dense baseline needs **~24 hours** at 17 KB/s (23,000 steps). It is running in the
background. Comparisons at matched *bytes seen* are valid at any prefix, so a partial result
is available early and the final one arrives whenever the run completes.

### On random bytes the router behaves differently (worth recording)

Routing random bytes gives stage-0 keep **0.063** and stage-1 keep **0.215** — the reverse
of the real-text ordering (0.226 / 0.208). The router is tuned to word boundaries, and random
bytes have none, so it finds fewer stage-0 boundaries while stage 1's rate is unaffected.
Any probe using synthetic bytes measures a different regime than training.

---

## BUG FOUND: the dechunk weight is identically 1.0 in the forward pass

Found while making the incremental decoder reproduce the full forward exactly. The
incremental path disagreed with the full forward by 4e-2 on the logits; chasing it turned
up a real bug in `hnet2.dechunk`, present in **every training run we have done**.

```python
# hnet2.py, dechunk()
p_sel = p.gather(1, torch.clamp(torch.cumsum(b.long(), 1) - 1, min=0))
w = p_sel + (1.0 - p_sel).detach()       # <-- the bug
return w.unsqueeze(-1) * gathered
```

`w` **evaluates to exactly 1.0 for every element**: `p_sel + (1 - p_sel) = 1`. The
`.detach()` stops the gradient but does not change the value. Verified numerically:

```
p        = [0.3, 0.5, 0.7]
w value  = [1.0, 1.0, 1.0]     <-- forward
w grad   = [1.0, 1.0, 1.0]     <-- backward assumes w == p
```

So the forward and the backward **disagree**: the model always inserts the chunk vector at
full strength, while the router is handed the gradient it would receive from a
p-weighted dechunk. The intended code was `ste(p_sel)`, i.e. forward value `p_sel`.

### What it means

- The confidence-weighted dechunk — the mechanism by which the router's belief about a
  boundary modulates how much of the chunk representation is inserted at each byte — **has
  never been active**.
- The router's `p` has therefore only ever been shaped by the auxiliary and rate losses,
  not by the task through the dechunk path.
- The trained model is still a *coherent* model (it was trained and will be evaluated with
  the same forward), so nothing about the measured results is invalid. But the design
  intent is not implemented, and `p` is under-trained relative to what it could be.

### The reference does not do this

Checked `goombalab/hnet` `hnet/modules/dc.py`. Its `DeChunkLayer` does not weight a gather
at all — it runs an **EMA deaggregator** through a Mamba-2 chunk scan, using
`p = clamp(boundary_prob, 1e-4, 1-1e-4)` as the EMA rate. Our `dechunk` is already a
simplification (we substituted windowed attention for Mamba-2, see `hnet-2stage.md`), and
this expression was ours. So there is no reference line to match; it is simply wrong.

### Fix, and why it is not applied to the trained checkpoint

The correct expression is either

```python
w = p_sel                                   # value p_sel, gradient dp_sel (p is already differentiable)
w = p_sel_hard + p_sel - p_sel.detach()     # hard forward, soft gradient
```

Applying it changes the model's function, so the existing checkpoint
(`runs/hnet2-v2/ckpt_0046000.pt`) would no longer match its own code. The expression is now
**factored into `dechunk_weight()`** in `hnet2.py`, and the incremental decoder calls the
same function, so the two paths cannot drift apart again. `dechunk_weight_is_one()` records
that the current expression still evaluates to 1.

**Decision needed**: fixing it properly requires retraining (5.5 h for the 2-stage run).
Recorded as an open item rather than silently retraining, because the fix changes the
model and the comparison baseline is mid-flight.

### How the bug was found

Not by reading the code — by requiring the incremental decoder to match the full forward
to float32 epsilon. It did not (4e-2 on logits), and the bisection went: stage-0 encoder
(exact) -> stage-0 boundaries (exact) -> stage-1 encoder (exact) -> stage-1 boundaries
(exact) -> inner network (exact) -> stage-1 decoder **input** (differs). The input differed
because the incremental path applied the weight `p` while the full forward applied `1.0`.
That is what exposed the expression.

## Incremental (KV-cached) decoding — exact, and the hybrid KV from GLM-5.4

`generate.py` previously re-ran a full forward over the whole context for **every**
generated byte — O(T²), and unusably slow. Replaced with a KV-cached incremental decoder.

### Why the 2-stage H-Net can be decoded incrementally at all

The obvious worry with hierarchical chunking is output latency: a byte's final
representation might depend on a chunk that has not closed yet. It does not, and the
reason is worth recording:

- `chunk(x, b)` selects the vectors at *boundary* positions, and a boundary at position t
  means **"byte t starts a new chunk"**. So a chunk's representative is available at the
  chunk's **first** byte, not its last.
- `dechunk` gathers back using `cumsum(b) - 1`, which depends only on boundaries at or
  before the byte in question.

So every boundary decision a byte needs has already been made when that byte arrives.

### The router is a two-position operator

`p_t = f(cos(q(h_{t-1}), k(h_t)))` with `p_0 = 1` forced. Calling the router with a single
byte hits its `T < 2` branch and always returns `p = 1` — which would make **every byte a
boundary**. The incremental path therefore feeds it the previous position as well and
takes the second entry. This was a real bug in the first implementation (it produced a
95.8% argmax agreement instead of 100%).

### Correctness

| check | result |
| --- | --- |
| attention cache, global, 20 positions | max diff 5.96e-08 |
| attention cache, windowed (W=8) | max diff 5.96e-08 |
| full model, 48 bytes, tiny config | max diff **1.04e-07**, argmax 100% |
| **real checkpoint (75.3M), 256 bytes** | max diff **2.02e-05**, argmax **100.00%** |
| hybrid incremental vs hybrid full forward | max diff 8.94e-08, argmax 100% |

### GLM-5.4's hybrid KV, adapted

Mechanism, from the GLM-5.4 post: *"the second loop reuses the sparse KV selected in the
first pass, while retaining its own newly generated KV within the sliding window. These two
KV streams can overlap at the same positions... an extra loop only costs one sliding
window of KV cache rather than a full context cache."*

Implemented as specified: loop 0 writes a shared global cache; loop 1 attends to that
shared cache **and** keeps its own KV in a bounded sliding window.

**Measured inner-stage KV (1000-byte context, 15 stage-1 chunks):**

| inner_window | naive | hybrid | saving |
| --- | --- | --- | --- |
| 4 | 1440.0 KiB | 960.0 KiB | 33.3% |
| 8 | 1440.0 KiB | 1152.0 KiB | 20.0% |
| 64 (default) | 1440.0 KiB | 1440.0 KiB | **0.0%** |

The mechanism works; **at our scale it saves nothing**, because the byte-level context is
capped at 1024 bytes, giving an inner stream of only ~15 chunks, which is shorter than the
window. GLM-5.4's hybrid KV pays off at 1M context. It will only pay off for us if we
extend the context — the implementation is there and correct, waiting for that.

### Two caveats on the hybrid path

1. **It changes the model's function, not just its memory.** With a hybrid cache, loop 1
   attends to first-pass K/V for the context instead of second-pass K/V. The trained
   checkpoint was trained *without* it, so `hybrid=True` on that checkpoint is an
   approximation; a model meant to run this way should be fine-tuned with it.
2. **Hybrid is not the default.** `generate.py` defaults to the exact path.

### A hard limit found on the way: 1024-byte byte-level context

The RoPE cache is sized to the training block size, so byte-level attention cannot exceed
**1024 bytes** (~250 tokens) even though the byte-level attention is windowed to 256. The
inner stage's context is longer in *bytes* (1024 bytes → ~7 chunks on the v3 checkpoint → ~151 kB of summarised
content) but its own RoPE cache caps it at 1024 chunk positions.

For roleplay, a 1024-byte byte-level receptive field is short. Extending it needs either a
larger training block size or position remapping for the windowed byte-level attention —
not a decode-time patch, because RoPE positions beyond 1024 were never seen in training.
Recorded as the next context-extension item.

## The matched dense baseline: partial result, and the pre-committed rule fires

The dense arm was stopped at step 2,550 (0.167 GB of 1.51 GB) so the GPU could be used for
the dechunk-fixed retrain. Comparison at **matched bytes seen** (`compare_runs.py`):

| bytes seen | hnet2 bpb | dense bpb | dense − hnet2 |
| --- | --- | --- | --- |
| 0.092 GB | 1.6986 | 1.6275 | **−0.0711** |
| 0.113 GB | 1.6539 | 1.6275 | −0.0264 |
| 0.123 GB | 1.6539 | 1.5632 | −0.0907 |
| 0.143 GB | 1.6070 | 1.5632 | −0.0439 |
| 0.154 GB | 1.6070 | 1.5093 | −0.0977 |
| 0.164 GB | 1.6009 | 1.5093 | −0.0915 |

(The picture at 0.033 GB was the *opposite*: hnet2 2.0203 vs dense 2.1798, hnet2 ahead by
0.16. The curves cross early and the dense model leads thereafter.)

### By the rule committed before the measurement, this is INCONCLUSIVE

The rule recorded earlier in this document:

> If the H-Net has higher heldout bpb → the result is **INCONCLUSIVE**. Not a refutation:
> the baseline had more compute per byte, so a loss is confounded by exactly the axis
> Zhipu warn about.

At equal bytes the dense arm does **1.25× the FLOPs** (0.85 ZFLOP vs 0.68 ZFLOP), because
the H-Net's expensive global-attention stage runs over **48 chunk positions instead of
1024 bytes** (~455× fewer attention FLOPs). So the dense model is not just a control for
"same data" — it is also a control with **more compute**.

**Claim made:** none. The honest statement is that at matched bytes, up to 0.164 GB, the
94M dense model reaches a lower heldout bpb than the 75M 2-stage H-Net, while receiving 25%
more training compute and 24% more parameters. Whether that gap is a property of the
architecture, the size difference, or the compute difference **is not resolved by this
data**, and the pre-committed rule forbids calling it a refutation.

What *is* established from the same data: **dynamic chunking makes training ~4× cheaper
per byte** (74 KB/s vs 17 KB/s), because the parameter-heavy global-attention stage runs
on compressed sequences. That is a real property of the architecture, and it is the one
the bandwidth argument was about.

### The rerun

Per the user's decision, both arms will be rerun after the dechunk fix, so the comparison
is between two models trained by the same code. The dense arm was stopped at 11% of its
schedule rather than run to 1.51 GB: at 17 KB/s the full arm needs ~20 h, and the
FLOP-matched point is the same wall time either way, so a shorter matched point buys the
same information sooner.

## SECOND dechunk bug: the confidence was gathered at the wrong index

The first bug (weight ≡ 1.0) masked this one completely. Once the weight was fixed, the
incremental decoder and the full forward disagreed by 4e-1, and the bisection pointed at
the same function.

```python
# before
gathered = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
p_sel = p.gather(1, torch.clamp(torch.cumsum(b.long(), 1) - 1, min=0))
```

- `x` is the **chunk** stream, and `idx` maps byte → chunk index. `gathered[t]` is right.
- `p` is the router's confidence per **byte** (length T).
- But `cumsum(b) - 1` is a **chunk index** (range 0..n_chunks-1). So `p.gather` read the
  confidence of *byte number (chunk index)* — an essentially arbitrary early byte, not the
  confidence of the chunk the byte belongs to.

The correct value is the confidence at the chunk's **first byte**, which is where the
boundary was declared. New helper `chunk_start_positions(b)` computes it as a cummax over
the positions where `b == 1`:

```
b     = [1, 0, 0, 1, 0]
starts = [0, 0, 0, 3, 3]      # each byte's chunk-start position
```

**Why it matters:** with a 1.0 weight this bug was completely invisible — the gather
result was multiplied by 1. The two mistakes cancelled. Fixing only the weight exposed it
immediately. Both are now fixed, and both were present in **every training run to date**.

**The trained checkpoint is unaffected by this bug** (w = 1 masked it), but it is affected
by the *first* one in the sense that its router never received the task signal it was
supposed to.

### After both fixes, the two decode paths agree exactly again

| check | max abs difference | argmax agreement |
| --- | --- | --- |
| real checkpoint, 256 bytes | 1.36e-05 | 100.00% |

## Context extension: RoPE is relative, so a longer context is exact

The byte-level context was hard-capped at 1024 bytes by the RoPE cache size. That is not a
fundamental limit:

> RoPE attention scores depend only on the **relative** distance between query and key,
> because `q_m · k_n = qᵀ R(m−n) k`.

The byte-level attention is windowed (W = 256), so every visible pair is within 256
positions — always inside the range the model was trained on. Extending the RoPE table
therefore presents **no out-of-distribution relative distance**, and is exact rather than an
extrapolation.

Verified: with the cache extended past 1024, the logits for the first 900 bytes are
**bit-identical** (max diff 0.000e+00) to the run that never exceeded the old cap. 6,000
bytes now decode without error.

Implemented as:
- windowed layers: `max_positions = None` — the RoPE table grows on demand;
- **global layers stay capped at `block_size`** (1024 chunk positions). A global layer
  attends over the whole stream, so extending it *would* be extrapolation on a quantity it
  was not trained on. The inner stage therefore keeps a sliding window over its last 1024
  chunk positions, matching training.

At the 1024-byte training block the inner stream is ~15 chunks, so this cap is not yet
binding. **Measured** on `runs/hnet2-v3/ckpt_0042000.pt`: 147.2 bytes per inner chunk, so the
1024-chunk cap is **~151 kB of byte context**. (Two earlier figures in this file, 21 kB and
68 kB, were estimates made before measuring and are superseded.)

This is a **decode-time** change. No retraining is required for it, and it is deliberately
kept out of the v3 retrain so the dechunk fix is the only training-time difference.

## v2 vs v3: the dechunk fix improves bpb but makes the ROUTER WORSE

v3 = same config as v2, with the dechunk weight fixed to `p` (and per-token loop gates).
Compared at **identical step ranges** — comparing at fractions of each run's length would
have been wrong, since v3 is only partway through.

| steps | v2 L0 mean/sd | v2 L1 mean/sd | v3 L0 mean/sd | v3 L1 mean/sd |
| --- | --- | --- | --- | --- |
| 0–1500 | 0.237 / 0.103 | 0.233 / 0.333 | 0.221 / 0.087 | 0.274 / 0.359 |
| 1500–3000 | 0.221 / 0.008 | 0.207 / 0.311 | 0.202 / 0.019 | 0.201 / 0.296 |
| 3000–4500 | 0.223 / 0.005 | 0.151 / 0.131 | 0.207 / 0.016 | 0.187 / 0.218 |
| 4500–6000 | 0.226 / 0.003 | 0.182 / 0.103 | 0.206 / 0.016 | 0.168 / 0.209 |
| 6000–7500 | 0.229 / 0.003 | 0.179 / 0.103 | 0.209 / 0.018 | 0.139 / 0.175 |

**Two opposite effects, both real:**

1. **v3 is better on the metric that matters.** Heldout bpb is lower at **all 13** matched
   evaluation points (−0.002 to −0.023).
2. **v3's routers are worse controlled.** Level 0's rate spread is ~6× larger (sd 0.018 vs
   0.003), and level 1's mean is drifting *down* (0.274 → 0.201 → 0.187 → 0.168 → 0.139)
   rather than settling on the 0.219 target.

### A plausible mechanism (not established)

With `w = 1`, the chunk vector was inserted at full strength regardless of the router's
confidence, so the router could not reduce the influence of a chunk it was unsure about.
With `w = p`, it can: lowering `p` attenuates the chunk contribution. That is a shortcut —
"express uncertainty by muting the chunk" — which trades rate-control stability for a
smoother forward pass. The rate loss pushes the mean back up, giving the see-saw.

The gradient path also changed: the task gradient reaching the router through the dechunk
is now proportional to `p`, so a router sitting at low `p` receives proportionally less
task signal, and the auxiliary losses dominate its update.

**Status: hypothesis, not conclusion.** It is consistent with the data (the model got
better and the controller got worse) but nothing here isolates the cause. If level 1 keeps
drifting down in v3, the natural next experiment is to decouple them — e.g. keep `w = p`
but stop the task gradient from flowing through `p` at the dechunk (a detached weight),
so the router is shaped by the auxiliary losses and the rate loss alone.

### The per-token gates do what GLM-5.4 describes

Measured on `runs/hnet2-v3/ckpt_0006000.pt`:

| loop | gate mean | gate std | \|gate\| range |
| --- | --- | --- | --- |
| 0 | +0.000247 | 0.006200 | 0.00002 – 0.02128 |
| 1 | +0.000564 | 0.006371 | 0.00000 – 0.02259 |

The per-dimension spread is **25× (loop 0) and 11× (loop 1) the mean**, so the write
strength is strongly token-dependent — the "division of labour" GLM-5.4 reports. The old
scalar gates could not express that at all (one number per loop).

## The name-splitting result, re-measured with a properly paired design

The earlier ad-hoc measurement (invented names 1.3% split, ordinary capitalised words
21.4%) was suggestive but weakly controlled: the names were *substituted into* the text
while the word control was measured in the *original* text, so the two groups did not
share a document or a position.

`eval_model.py` now uses a **paired** design. For each document, take the capitalised
9-letter words it actually contains, and for each build two texts differing only in that
one token:

- the original text, where the token is an ordinary capitalised word;
- the modified text, where that same token has been replaced by an invented name.

Position, context, document and length are identical, so the difference isolates the
identity of the token.

Measured on `runs/hnet2-v2/ckpt_0046000.pt`, 15 documents, 73 paired tokens:

| token | split rate |
| --- | --- |
| ordinary capitalised word | **9.6%** |
| invented name (`Vaelthorn`) | **0.0%** (0 of 73) |

**The router never splits an invented proper noun, while it splits roughly one ordinary
capitalised word in ten.** This confirms the earlier finding on a stronger design.

### A measurement bug found while rebuilding this

The first version of `eval_model.py` searched for invented names in the *original*
Gutenberg text, where they do not occur, so its "invented" group was really a mixture of
real names and arbitrary words — and it reported no difference (11.6% vs 11.0%). The
paired design is what makes the comparison mean anything. Recorded because the broken
version looked entirely reasonable and would have supported a wrong conclusion.

## CORRECTION: the 1024 cap, and a real finding about v3's level-1 router

### The cap, stated correctly

The byte-level cap **was** removed. All 17 windowed layers have `max_positions=None` and
decode past 1024 bytes exactly. What still carries a 1024 cap is the inner net's 8 global
layers — and that cap is in **chunk positions**, not bytes.

Measured on real text (`8 docs × 1024 bytes`):

| checkpoint | stage-0 keep | stage-1 keep | bytes per inner chunk | 1024-chunk cap ≈ |
| --- | --- | --- | --- | --- |
| v2 final (`w=1`) | 0.237 | 0.210 | 22.4 | 22.9 kB |
| v3 step 42k (`w=p`) | 0.181 | **0.052** | 116.6 | **119 kB** |

Two earlier figures in this file — "~21 kB" and "68 kB" — were estimates written before
measuring. Both are superseded by the table. I also described the cap as "1024 bytes" in
the YaRN discussion; that was wrong, and it is the kind of error that comes from
paraphrasing a number instead of looking it up.

### The finding: v3's level-1 router is collapsing, not oscillating

The training log's repeated `keep=0.20/0.00` and `0.01` readings are **not sampling noise**.
On real held-out text v3's stage-1 router keeps **5.2%** of stage-0 chunks, against a target
of 21.9%. v2 held 21.0%. So the dechunk fix has caused the middle router to compress ~4×
harder than it was asked to.

This is the mechanism I hypothesised earlier ("express uncertainty by muting the chunk")
showing up as a real, measurable rate change — not a hypothesis any more. With `w = p`, a
low `p` attenuates a chunk's contribution, so the model has a shortcut: suppress `p` and
the chunk matters less. The rate loss pushes the *mean of b* back, but `b` is thresholded
at 0.5 and `p` can sit just under it on most positions while the hard rate still reads
"about right" on a training batch — and then reads 0.05 on documents.

**Consequences, stated honestly:**

- v3's heldout bpb is **better** than v2's at matched steps (all 13 points, −0.002 to
  −0.023). The collapse is not hurting the loss.
- But v3's inner net sees **5× fewer tokens** per byte of text. It is a different model:
  a much more aggressive summariser. Whether that costs anything on long-range tasks is
  unmeasured, because our eval is 1024-byte next-byte prediction.
- **v3 is not a clean "v2 with the bug fixed".** It is v2 with the bug fixed *and* a
  different compression regime. Any v2→v3 comparison confounds the two.

**The experiment this points to** (not run): keep `w = p` in the forward pass but **detach
it from the task gradient** at the dechunk, so the router is shaped only by the auxiliary
and rate losses — the original design intent, with the task signal routed through the
chunk selection rather than through `p`. That should recover v2's rate while keeping the
correct forward.

## Is v3's higher compression *better*? The honest answer: unmeasured

The user's challenge to the previous section, and it is the right one: compression is the
point of the architecture, v3's bpb is better, so why call 5% keep a "collapse" rather than
a win?

**Because bpb on 1024-byte blocks cannot answer the question.** The eval is next-byte
prediction over 1024 bytes. A stream of ~7 inner tokens per 1024 bytes carries enough to
predict the next byte locally. It says nothing about whether information survives to be
*used* 5–10 KB later — which is the only thing compression is for. We compress 4× harder
and never test whether anything was lost.

| | gained | risked |
| --- | --- | --- |
| keep ≈ 5% (v3) | 5× cheaper inner net; 119 kB of context in the cache | the inner net reads a summary of a summary |
| keep ≈ 21% (v2) | more of the byte stream reaches the inner net | 5× the inner cost; 22 kB of context |

A distinction that matters: compression **chosen as a budget** is a design decision;
compression **drifted into via a shortcut** is uncontrolled. v3 did not learn that 5% is
optimal — it found that lowering `p` mutes a chunk, which happens to lower the loss. That is
not evidence the rate is *right*, only that it is *reachable*.

### Retraction of the proposed fix

I proposed "detach `w = p` from the task gradient" to pull the rate back to v2's 21%. That
**assumed v2's rate was the correct target**, without evidence. Retracted: it is a fix for
a problem that has not been shown to be a problem.

### The experiment that answers it (not yet run)

**Long-range recall as a function of keep rate**, on both checkpoints:

1. Build prompts where a fact (an invented name, a number) appears once at distance
   *d ∈ {1, 2, 4, 8, 16} kB*, then must be reproduced.
2. Measure recall@distance for v2 (21%) and v3 (5%).
3. Decision rule, committed in advance:
   - **v3 matches v2 out to 16 kB** → higher compression is free; the collapse is a win;
     adopt it and consider lowering the rate target deliberately.
   - **v3 degrades at long range while v2 holds** → the compression is lossy in a way bpb
     hides; the rate must be controlled, and the detached-gradient fix is then justified.
   - **both degrade** → neither model has long-range recall at this scale; the question is
     unanswerable at 75M / 1.5 GB and should be revisited at the next scale.

This is the correct next measurement, and it is cheap: it needs no training, only the two
existing checkpoints and `incremental.py`, which already decodes past 1024 bytes exactly.

---

# v3 FINAL: trained to completion, evaluated against its controls

`runs/hnet2-v3`, 46,000 steps, 335.3 min, dechunk weight fixed to `p` + per-token loop gates.

| | v2 (`w=1`) | v3 (`w=p`) |
| --- | --- | --- |
| final heldout bpb | 1.3732 | **1.3776** |
| heldout bpb at matched steps, 499–6,499 | — | v3 lower at **all 13** points (−0.002 to −0.023) |
| heldout bpb at 0.36–0.52 GB | — | deltas −0.008 to +0.002 — **converged to a tie** |
| stage-1 keep on documents | 0.210 | **0.052** |
| bytes per inner chunk | 22.4 | 116.6 |

**On bpb the two runs are a tie.** v3's early lead vanished by ~0.4 GB; the final 0.004
gap is within run-to-run noise for a single seed. The dechunk fix did **not** buy a lasting
loss improvement. I reported the early lead as promising; that was premature and is withdrawn.

## Entity handling: v3 split rates are completely different from v2's

Paired design (`eval_model.py`), 103 paired tokens:

| token | v2 split | **v3 split** |
| --- | --- | --- |
| ordinary capitalised word | 9.6% | **93.2%** |
| invented name | 0.0% | **45.6%** |
| names split less than words by | ∞ (never) | **2.0×** |

v2 never split a name and rarely split a word. **v3 splits almost every word and half of
all names.** The *relative* preference survives (names 2× safer than words) but the absolute
behaviour is a different regime — and it is the level-1 router's 5% keep showing up here: a
router compressing 4× harder places boundaries in places v2's did not.

The earlier headline "**invented names are never split**" is therefore **true of v2 and
false of v3.** It must not be stated about "the model" without saying which one.

| in-context learning | first mention | 5th | re-emitted |
| --- | --- | --- | --- |
| familiar | 0.63 | 0.01 | 12/18 |
| invented | 2.91 | 0.04 | 9/18 |
| nonsense | 5.76 | 0.60 | — |

The learning curve is intact and ordered correctly (familiar < invented < nonsense). Name
re-emission dropped slightly (9/18 vs v2's 12/18) — consistent with a model that splits
names more.

## Block C on v3: still no consolidation, and the null now matters more

| tier | v3 excess vs null | verdict | v2 excess |
| --- | --- | --- | --- |
| T1 plausible | +0.087 | no evidence | +0.048 |
| T2 unlikely bigrams | +0.261 | inconclusive | +0.103 |
| T3 string noise | **+0.404** | inconclusive | −0.129 |
| real_name | −0.528 | no evidence | +0.378 |
| common_noun | −0.055 | no evidence | −0.116 |

Dense control: **exactly 0.000 on all five tiers** — the metric is still valid.

By the pre-committed rule (ladder must beat the control **and** `real_name` must not be the
largest): **negative.** The largest excess is `T3_string_noise` — the tier that should be
the *hardest* to consolidate — and `T1`, the tier designed to be consolidatable, is "no
evidence". A genuine consolidation mechanism would rank T1 ≥ T2 ≥ T3; v3 ranks them in
reverse.

That reverse ranking is itself informative: with v3 splitting everything, chunks-per-name
starts at ~2 (v2: ~0.1), so there is *headroom* for the first time — and the model uses it
most on the noise tier, which is **memorisation, not consolidation.** A nonsense string has
no structure to learn; what drops is raw copy-cost.

## What v3 established, in one paragraph

Two dechunk bugs were fixed and the model trained to the same bpb as before the fix — so the
bugs were not costing loss. The fix changed the model's *behaviour* (router keep 21% → 5%,
split rates up 10×, signal into the inner net down 10×) without changing its *quality*. That
is the clearest evidence yet that **heldout bpb on 1024-byte blocks is insensitive to
architectural properties we care about**, and that the scale-up in `findings.md` §7 needs a
metric that can see them (long-range recall, §"Is v3's higher compression better").

---

# Goal closure — 2026-11-25

The goal: *"train the 2-stage H-Net to completion, fix the level-1 router instability, run
the consolidation metric against a positional null, record every finding, correction and
retraction."* Status of each clause, against evidence:

| clause | status | evidence |
| --- | --- | --- |
| train to completion on the GB10 | **done, twice** | `runs/hnet2-v2` (46k steps, bpb 1.3732) and `runs/hnet2-v3` (46k, 1.3776) |
| fix level-1 router instability | **diagnosed and characterised; not "fixed" — and the goal was mis-framed** | see below |
| consolidation metric vs positional null | **done, negative, with a validated control** | dense control = exactly 0.000 excess on all tiers; H-Net shows no tier surviving its null |
| record findings, corrections, retractions | **done** | 8 explicit retractions across four docs, each with what contradicted it |

## The level-1 clause, stated honestly

The goal assumed the second stage was "non-functional" and needed fixing. Measurement
showed that framing was wrong three times over:

1. **v2's level 1 was never non-functional.** Its mean held 0.21 on target across the whole
   run. What it had was short-timescale variance (sd ~0.17, mean-reverting overshoot). The
   "collapse" I reported was my own misreading of a byte-resolution mask. **Retracted.**
2. **The real defect was elsewhere:** two dechunk bugs (weight ≡ 1.0; confidence gathered at
   the wrong index), a 20–40× residual-stream collapse between stages, and a 1024-chunk
   inner cap that I had mis-stated as 1024 bytes.
3. **Fixing the dechunk made the rate control worse, not better** (keep 21% → 5%), and bpb
   did not change. So "fix the router" was never the right objective — the right one is
   "find a metric that can see what the router does", which bpb cannot.

## What this goal produced

- Two finished 75M models with exact incremental decoding (1.4e-05 vs full forward).
- A validated consolidation metric that correctly returns 0 for a model that cannot chunk.
- The entity result, with its version caveat: **v2 never splits names (0/73); v3 splits
  45.6%.** Both measured with a paired design.
- Two dechunk bugs, a normalization defect, and a context-cap mis-statement — all found by
  requiring two code paths to agree, not by reading code.
- The scale-up plan (`findings.md` §7), the Qwen3.5 donor path (§8, §10), and the vision
  plan (`vision-plan.md`), each with its control pre-committed.

## What remains open (and is deliberately not this goal)

- **The matched dense baseline** (`runs/baseline-v2`) is at step 400/23,000 at ~14 KB/s —
  **~28 h**. It is the v3-era control; the comparison is already known to be a bpb tie at
  every matched point, so it cannot change the conclusion. Left running; not blocking.
- **The metric that can see architecture** — long-range recall vs keep rate
  (`recall_eval.py`, built and sanity-checked: margin +2.3 at d=50, control 2.56). It
  should be run on the 0.8B retrofit, where the result would mean something.
- **The 0.8B Qwen3.5 retrofit** — the next model, and a new goal.
