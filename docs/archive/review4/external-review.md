# H-NeNeNet — architecture and training regime, for an outside reviewer

> **HISTORICAL SNAPSHOT (Revision 4, 2026-12-01, pre-v12):** Archived external-review brief preserved verbatim. Do not use `.venv/bin/python` (use `uv run python`) or treat v9 / 2-stage H-Net as current — see `docs/findings.md` §23 and `versions/v12-1stage-loop/`.

Written 2026-12-01 by the agent working on this repo. Its purpose is to let someone who has
never seen the project audit it: everything needed to judge the design is here, the claims
carry their sample sizes, and §9 is a list of the ways we might be fooling ourselves.

If you are reviewing this, the most useful thing you can do is attack §8 and §9. The project
has a strong track record of producing confident wrong results from subtle measurement
defects (three in the last day alone), so a fresh reading of *how we measure* is worth more
than a fresh reading of the architecture.

---

## 1. What this is

A from-scratch byte-level language model whose distinguishing features are (a) **dynamic
chunking** — the model learns where to collapse bytes into "chunks" and treats a chunk as one
token downstream — and (b) a **looped inner network**: between the two chunking stages the
representation is passed through a shared block of layers twelve times, so depth is bought
with compute rather than parameters.

The premise is that on this hardware (NVIDIA GB10, 121.6 GiB unified memory, compute-rich and
bandwidth-poor) serial compute is nearly free, so a loop should buy capacity at no parameter
cost.

The premise about *parameters* holds. The premise about *inference* has failed repeatedly:
**in the H-Net**, repeatedly applied shared layers get compiled away by training into a one-pass
circuit. That is the central result of the project for this architecture, and §7 records it.

**Scope correction (2026-12-01): it is not a fact about loops in general.** With the chunked path's
bypass removed entirely — no chunkers, no residual route, one shared block applied R times — the
loop is load-bearing and passes buy depth: `acc(4, R=4) = 0.99` at `n = 4,000` on k-hop pointer
chasing (`versions/flat-pointer/`, findings §20). And extending a *load-bearing* H-Net inner
stage from R=1 to R=3 bought nothing (findings §22). The honest statement is narrower and more
useful than "loops compile away": **a loop with a bypass gets compiled away; a loop that is the
only trunk does not; and more passes only help when the task still has depth left to spend them
on.**

The long-term target is entity-aware compression: a chunk should become "Vaelthorn" as one
token, and the model should hold invented names in context. Arithmetic is used as the test
bed because it has exact right answers, which makes every measurement cheap and unambiguous.

---

## 2. The tasks (synthetic only)

Everything the model is trained on is generated on the fly from a seeded RNG. There is no
corpus on disk for these runs. Two task families exist; the second replaces the first.

### v8: the "series" task (superseded)

```
series x*3 seed 596 n 02 ⇛ 364
```

`x*3` means `(v*3) mod 1000`. `n 02` means apply it twice. The model must emit the final
value. **Nothing in the line defines the rule or the modulus** — the model has to induce both
from co-occurrence. This is the flaw that motivated v9: the loss is equally satisfied by
storing the answer, and nothing in the document requires computing.

### v9: the "program" task (current)

```
f(x)=x*5+32
n0=3476
n1=f(n0)%10009
n2=f(n1)%10009
n3=f(n2)%10009
n3=5105
```

The prompt states the function, the seed, the modulus, and every step. The model emits the
final value. Every quantity needed to compute the answer is visible, so a correct answer is
evidence of execution rather than of recall.

Drawn per document: `a ∈ 2..9`, `b ∈ 0..99`, `M` a prime from `{97, 101, 103, 997, 1009,
1013, 9973, 10007, 10009}`, `n0 < M`, `k ∈ 1..8`. Support is ~10⁹; measured 400 distinct
problems in 400 draws, so no held-out split is needed — a fresh draw is novel by construction.

Primes rather than powers of ten: `1000 = 8·125` aligns with decimal digit boundaries, so a
digit-local mechanism can produce partial answers (the v8 error taxonomy showed exactly that:
72% of errors correct on the last two digits, answers rounded to the nearest ten). A prime
residue has no such structure, and multiple primes per magnitude mean the modulus must be read
from the prompt rather than assumed.

---

## 3. The architecture

Byte level, vocab 256, no tokenizer. Four stages in series, with a residual byte path that
bypasses the middle ones.

```
bytes
  │
  ├─────────────────────────────► decoder (4 blocks) ──► next byte
  │                                  ▲          ▲
  │                                  │          │
  ▼                                  │          │
stage 0 encoder (4 blocks, d=160) ───┤          │        residual byte path
  │                                  │          │        (stage 0 skips the
  ▼                                  │          │         inner stack entirely)
router 0: hard downsampling (≈1/4.57)│          │
  │                                  │          │
  ▼                                  │          │
stage 1 encoder (5 blocks, d=288)    │          │
  │                                  │          │
  ▼                                  │          │
inner stack ── pre blocks (1) ── loop ×12 ── post blocks (1)
  │                                                  d=480
  ▼
router 1: hard upsampling (×8)
  │
  └──────────────────────────────────┘
```

### Block type: "GGGA"

Every encoder block is a repeating pattern of three **gated delta net** layers (linear
attention, stateful, O(1) per token in the recurrence) plus one **sliding-window attention**
layer (window 256, FlexAttention). This is the substitution for Mamba-2 in the reference H-Net
implementation, chosen because it is the linear-time mixer that trains stably here.

### The routers (dynamic chunking)

A router decides, per position, whether to *boundary* a chunk. It uses
`p_t = ½(1 − cos(q_t, k_{t−1}))` with **tied** q/k projections, and a hard threshold
`b_t = [p_t ≥ 0.5]`. (The paper's Eq. 4 is `≥`; the implementation used `>` until 2026-12-01. Fixed in
`experiments/train/hnet.py`; `verify_paper_equations.py` passes 20/20 and includes a `p == 0.5`
tie-break check. The boundary case was not tie-tested before.) Tied projections are essential: with untied ones the router had no
reason to be consistent and the chunk rate collapsed.

At training time the boundary is hard but the gradient to `p` flows through a straight-through
estimator: forward weight 1.0, backward `dp`. This is `p + (1 − p).detach()`.

Chunking is not free: an auxiliary **chunk-rate anchor** (weight 0.1, applied at stage 1)
holds the keep-rate near a target. Without it the router degenerates to "every byte is a
chunk" or "no bytes are chunks", both of which are local minima.

### The loop

The middle stage's output is passed through a shared 4-block GGGA stack **twelve times**:

```
h_in = loop_norm(m) + loop_pos[r] + stop_proj(stop)     # r = pass index 0..11
Δ    = inner_layers(h_in)                                # shared weights
m    = m + gate[r] · Δ                                   # gate init 1.0
out  = out_norm(m)[..., :d_parent]                       # truncate back to 288
```

`loop_pos` is a **fixed buffer** (not a Parameter, no weight decay) added at 0.1 of unit
scale. A learned per-pass signal is free to shrink to zero, and when it does the passes become
97–99.6% correlated — i.e. the loop is doing the same thing twelve times.

The write `gate[r] · Δ` is orthogonalised and norm-constrained (`inner_orthogonal_write`,
`inner_write_norm`), which was needed for stability.

Bracketing the loop are one "pre" and one "post" block, the "Inkling-style" frame: these are
per-call weights, not shared, and they give the loop something to write into that is not the
shared body.

**Correction 2026-12-01: these are a single GDN layer each, not a GGGA cycle.** With
`--inner-pre-blocks 1`, `inner_block_kinds("GGGA", "gdn", 1)` returns `["gdn"]`. The docs and
the flag's help text said GGGA until an external reviewer checked it. They also miss the
depth-scaled initialisation that the main stacks get.

### Sizes

| | |
| --- | --- |
| d_outer / d_middle / d_inner | 160 / 288 / 480 |
| layers (outer, middle, decoder, inner) | 4, 5, 4, 4 |
| loop passes | 12 |
| ffn multiplier | 3.6 |
| parameters | **32.8 M** |

### The residual byte path, which is the important part

Inside each `Stage`, the decoder input is `dechunk(child_output) + residual_proj(encoder_out)`.
So alongside the chunked path there is a **projected copy of the encoder's own output**, which
never passes through the child — for stage 0 that means a path from raw bytes to the decoder
that skips stage 1 and the entire inner stack. `residual_proj` is zero-initialised, so this
path is learned rather than given, but it is free to become the main one. It is the reason the
loop never matters:
next-byte prediction is mostly served by the byte path, so the chunked path only has to carry
what the byte path cannot. For synthetic arithmetic, the digits are available to the decoder a
shorter way round, so nothing ever pressured the chunk bottleneck to preserve them. Measured:
a linear probe on the loop's *input* recovers the seed at R² = 0.025, against R² = 0.984 from
the byte embedding, i.e. the loop is asked to compute on a representation that does not contain
the operand.

---

### Where each part came from

Almost nothing in this stack was invented here. The borrowed pieces are tabulated in
[`docs/provenance.md`](provenance.md) — one row per component, each naming the source, whether
it is **faithful** / **adapted** / **inspired only** / **not used**, and the file the code
lives in. Three rows matter for interpreting any result from this model:

| component | source | status |
| --- | --- | --- |
| dynamic chunking: router, chunk/dechunk, STE gate, zero-init residual projection, depth-scaled init | Hwang, Wang & Gu, *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (arXiv:2507.07955); goombalab/hnet | **faithful** — transcribed equation by equation in `hnet.py` |
| the linear mixers | reference H-Net uses Mamba-2; we use fla's **GatedDeltaNet** plus our windowed attention, 3:1 ("GGGA") | **adapted** — same role, different operator; **not a like-for-like comparison with the paper** |
| the loop and its framing | loop element from GLM-5.4 / SenseNova-Loop; pre/post blocks from Inkling-2-Mini's `loop_config` | loop = **inspired only**; pre/post framing = **faithful in shape**, but Inkling's low-rank gate was not adopted |

`provenance.md` also lists six things that have **not** been cross-checked against their
sources — including that no SenseNova-Loop config was ever transcribed, and that the fla kernel
was never checked against the paper's equations rather than the library's approximation.

## 4. The training regime

| | |
| --- | --- |
| optimiser | AdamW, β = (0.9, 0.95), weight decay 0.1 |
| LR | 3e-4, per-stage multipliers (3.0, 1.7, 0.9), 5% linear warmup, 20% decay |
| batch | 4 sequences × 2048 bytes × 4 gradient-accumulation steps = **32,768 bytes/step** |
| steps | **2,000** per run (~27 min at 32.8 M) |
| precision | bf16 autocast, fp32 residuals |
| data | fully synthetic, generated fresh per batch, seeded |
| total data | 65.5 MB per run (~760k documents) |
| seed | 1337 (data, model init, batch order) |

That data budget is ~2 bytes/parameter, which is very small. The runs are **short by design**:
each is a probe of whether a mechanism works at all, not a serious training run. This is the
single largest caveat on every number in §7 — see §9.

### The stability recipe

These were each added to fix a measured failure, not for taste:

- fixed `cos < 0` routing (the router's decision rule)
- ratio loss weight 0.03 (chunk-count consistency between stages)
- fp32 residuals
- chunk-rate anchor 0.1 at stage 1
- layer scale init 0.1
- inner gate init 1.0 (zero-init gates killed the loop's gradient)
- tied router q/k
- middle-stage residual **off**
- orthogonal write + write norm inside the loop

### Reproducibility

Data, model init, gate problem sets and evaluation buffers reproduce exactly from their seeds.
**Training runs do not**: the same seed diverges at ~5e-7 after about three steps.
`torch.are_deterministic_algorithms_enabled()` is False and the chunkers use
`scatter_reduce`/index assignment where CUDA does not guarantee ordering. Consequence: every
comparison must go through a held-out gate with a confidence interval, never a loss
trajectory, and no two runs of the same arm will match loss-for-loss.

---

## 5. How we measure

### The gate

A checkpoint is scored by generating answers on **freshly drawn** problems (v9) or on a
frozen random 20% of seeds held out from training (v8), n = 800 by default, greedy decoding
(argmax). Reported: exact-match accuracy, Wilson 95% interval, and a per-cell breakdown.

Pass criteria, fixed in advance: accuracy ≥ 99% **and** Wilson lower bound ≥ 97%. For v8 there
was also an invariance check (two prompts equal by construction must agree, ≥ 95%).

Why n = 800: it gives a Wilson half-width of ~1.4% at 99%, which is the resolution needed to
distinguish 99% from 97%. An earlier plan used n = 160, which had a minimum detectable effect
of 11.6% — useless for this question.

### The ablation instruments (for the loop)

Three numbers are logged every evaluation step, each a difference in nats on the same batch:

- **`abl`** — **delete everything above stage 0**: the inner stack's output is zeroed, so with
  the middle residual off the stage-1 decoder runs on zeros and stage 0's decoder receives only
  its own residual. This measures *the hierarchy*, not the loop. It is a large out-of-distribution
  intervention; past the uniform floor (5.5452 nats) it means the decoder broke, not that
  compute was removed.
- **`compute`** — replace the loop's output with its own input `z`. If this costs nothing, the
  loop is a passthrough. Also out of distribution.
- **`loop`** — **gate-zero: the clean one**. The per-pass gates are zeroed so the loop's state
  never leaves `pad(z)`; the output still passes through the same `out_norm` at the same width
  and scale, so the decoder sees an input of the shape it was trained on.

**The `abl` and `loop` labels were swapped in the first version of this document and in
`docs/findings.md` §16.** The reviewer caught it against `train_v5.py:962–964`. The correction
matters: `abl` moving to zero means *the entire chunked path* stopped mattering, which is a much
stronger and more useful statement than "the loop stopped mattering".

Sign convention: **negative means the path helps**. Past the uniform floor for bytes
(5.5452 nats) the decoder has broken and the reading is meaningless.

- **`passes`** — for adaptive-halt runs, the per-position pass count, with mean, std and
  p10/p90. The loss looks fine while the counter collapses, so the pass count is the thing to
  read, not the loss.

### Probe rules (each paid for by a wrong result)

1. Every probe ships a **positive control in the same run** — a quantity known to be present
   that it must recover. Without one, a null result cannot be distinguished from a broken probe.
2. **n ≥ 4d** for any fitted probe, and report held-out R², never in-sample.
3. Read **the position that can hold the information** (a causally-masked state cannot contain
   something that comes later).
4. Check the config the run actually used against what the flags meant to do.

---

## 6. What has been rejected, so you don't propose it

- **Decode-speed benchmarks.** At batch 1, looping is bytes-neutral: dense `D` params read once
  costs the same weight bytes as `L` shared params read `R` times when `D = L·R`. Loops are not
  a decode-speed win.
- **FLOP-matched dense-vs-looped sweeps.** Looping is justified by capacity on a
  compute-rich/bandwidth-poor box. That is a design decision, not a hypothesis under test.
- **Byte reconstruction on the chunk state** (making the chunk carry its bytes with an
  auxiliary loss). Four variants, all negative; the clean one held the router healthy with a
  1.0 anchor and still read seed R² = 0.000. Forward reconstruction is causally impossible and
  backward reconstruction is too demanding for an auxiliary loss to impose.

---

## 7. What we have established, with numbers

Each claim names its instrument. All n are stated.

**Loop results (the central negative result).**

| setting | loop ablation | outcome |
| --- | --- | --- |
| 156.6 M, prose | −4.12 nats at step 1,000 → **0.000** by step 5,000 | the loop went idle as held-out bpb fell 2.37 → 1.41 |
| 58 M, empty latent state | −0.34, twice the gradient share of the 156 M run | used more, needed less |
| recurrence task, exact answers | R=4 trained to 0.346 nats vs R=1 at 1.214 | but R=4 predicted *identically* with 1 or 4 passes |
| curriculum stage 1, verified maths | n1:0.458 → n4:0.453 at step 227 | flat by step 499 |

Every adaptive-halt variant (ten of them: free halting head, price conditioning, scalar
counter with four poolings, ramped floor, convergence-trained, correctness-gated) reproduced
the same pass curve. One specific trap: **giving the model the option to skip the loop lets it
skip the loop** — with a free stop counter the pass count collapsed to 1.00 within 200 steps.

**Depth in tokens works; depth in weights does not.** On the v8 ladder, held-out operands,
n = 800, greedy:

| arm | accuracy (Wilson 95%) |
| --- | --- |
| trained on chain form, depth 2 | **100.0%** (99.5–100.0) |
| trained on direct form, depth 2 | **97.1%** (95.7–98.1) — two attempts: 97.5%, 97.1% |
| trained on chain, asked in direct form | **0.2%** |
| trained on one step, asked in direct depth-2 | 0.1% |

Error taxonomy at the failing direct rung, 300 held-out problems: 293 exact, 4 within ±9,
3 other, **zero** cases of echoing the seed or applying the rule once instead of twice. So the
residual failure is arithmetic precision, not composition.

**Correction (2026-12-01):** this section previously read "direct composition of two steps is
learnable (97%) but *not transferred* from chain training (0.2%). They are separate circuits." The
0.2% row is **retracted as an invalid test**, not evidence of separate circuits: the stage-1
checkpoint was asked `n 02 ⇛`, a format whose training count is **zero** (`n 02 ⇝` appears 7,727
times, `n 01 ⇛` 1,362 times). For that checkpoint `⇛` meant "apply once", and it answered the
one-step value in four of five sampled prompts. Zero-shot transfer was never measured; it needs a
savings curve, which has not been run. Do not cite the pair as evidence of separate circuits.

**The chunk state does not carry the bytes.** Linear probe recovering the seed from the loop's
input: R² = 0.025; from the byte embedding (positive control): R² = 0.984. The rule at the rule
position: 11% against 10% chance.

**The v9 program task is not learned at this budget.** After 2,000 steps (65.5 MB, 32.8 M
params), a gate on 800 freshly drawn programs gives **3/800 = 0.4%** (Wilson 95% 0.1–1.1%).
The breakdown says it is not a depth problem: `k=1` cells are also 0.0%, so the model is not
executing even a single written step. Taxonomy over the 800: 745 "other", 25 within a small
constant, 15 echoed an intermediate value, 12 consistent with having used a different modulus,
3 exact. In other words the model emits numbers of the right shape and almost never the right
number.

This is the one result in the document that is a *failure of a new task*, not of a mechanism,
and it is ambiguous in the way §9 warns about: it may be that 2,000 steps is simply far too
few for a task whose answer entropy is ~17 bits per document against v8's 8,000-member answer
table. The correct next measurement is the same gate at 10–20× the steps before concluding
anything about the task.

**A held-out gate is worthless if the held-out distribution is not the same distribution.**
Three split defects in one day: a contiguous seed split removed the hundreds digit 8–9 from
training (gate read 21.0% against a true 99.5%); a `seed % 5` split removed the units digit
0 and 5 (gate read 2.6%); and an invariance prompt built in code was missing a space, so the
invariance reading (53%) was measuring tolerance of a malformed prompt rather than agreement.

---

## 8. What is open

1. **Does the v9 program task get executed at all?** That is what the current run measures.
   The key reading is not the aggregate but the breakdown by modulus magnitude: if accuracy
   collapses from `M ≈ 100` to `M ≈ 10000`, the modulus is not being read from the prompt.
2. **Is the loop ever load-bearing when the operands are in the prompt?** Every prior task
   either hid the operand behind the chunk bottleneck or let the token stream do the serial
   work. v9 is the first where the prompt states the recurrence and every operand, so the
   loop has something visible to iterate over.
   **Answered 2026-12-01, in two parts.** (a) Where the loop *cannot* be bypassed it is
   load-bearing: `acc(4, R=4) = 0.99`, `n = 4,000` (`versions/flat-pointer/`). (b) Where the
   chunked path was made load-bearing but a residual byte path still exists, extra passes buy
   nothing: R=3 against R=1 differs by 0.0024 bpb against a measured noise bar of 0.0020
   (`versions/v11-extra-passes/`). So "load-bearing" and "worth more passes" are separate
   questions with different answers.
3. **Does anything here scale?** All results are at 32.8 M, 2,000 steps, 65 MB. Nothing has
   been measured at a size where these mechanisms would be expected to matter.
4. **Entity awareness.** The original motivating question — does the model consolidate
   invented names in context — has an instrument built but has not been tested on a model
   trained on prose at a useful scale.

---

## 9. Where we might be fooling ourselves

This is the section worth your time.

- **The residual byte path may make the entire chunked path decorative.** If the decoder can
  serve next-byte prediction from stage 0 alone, every measurement of the loop is measuring
  something the model does not need. We have one result consistent with this (the chunk state
  does not carry the operands).
  **Measured 2026-12-01:** removing stage 1's residual and demoting stage 0 to a ~64-byte local
  codec holds `abl` at **−0.20 nats** on a fixed 64 KB buffer (v9 read −0.0002), so the chunked
  path is no longer bypassed (`versions/v10-bypass-removed/`). Giving that path more passes
  still bought nothing (§22), which is the interesting half: a load-bearing path is not
  automatically an *under-supplied* one.
- **Every negative loop result could be an artefact of that same bypass.** Ten failed
  variants is either a real architectural fact or ten variations on a confound.
  **Partly resolved:** the bypass is now measurable and removable, and with it removed the loop
  is load-bearing (`versions/flat-pointer/`). What is *not* resolved is whether any of the ten
  H-Net failures would have succeeded had the bypass never existed — v11 suggests not, but
  v11 is one architecture and one scale.
- **2,000 steps and 65 MB is 2 bytes/parameter.** These are probes, not training runs. Two
  live examples: the v8 ladder's direct form reaches 97% against a 99% bar, and the v9 program
  task reads 0.4% including at depth 1 — in both cases "has not converged" is as likely an
  explanation as "cannot". Neither has been run long enough to tell, and until one of them is,
  no conclusion about the mechanism should be drawn from it.
- **One seed per configuration.** Training is not bit-reproducible, so seed variance is
  unmeasured. All gaps quoted are single-run gaps with binomial confidence intervals that
  cover *sampling* error, not *training* variance.
- **The tasks are synthetic arithmetic only.** They are clean, exactly checkable, and
  completely unrepresentative of prose. A mechanism that works on 3-digit modular arithmetic
  may not work on language, and vice versa.
- **Greedy decoding only.** All accuracy numbers are argmax. A sampled decode could be better
  or worse; no sampler exists for the GDN blocks, which is also why RL is not yet viable here.
- **The gate measures the end of the prompt.** For the program task the model emits only the
  final value, so a mostly-right computation scores zero. The taxonomy partially compensates,
  but the metric is unforgiving in a way that may understate competence.
- **We have had three measurement defects in one day.** The prior that a fourth is currently
  live is not low. Specifically: any instrument that composes a prompt or a split *in code*
  should be checked against the corpus format before its numbers are believed.

---

## 10. How to reproduce

Python is `uv` only; the environment is `pyproject.toml` + `uv.lock` with a pinned
`torch 2.15.0+cu132` index (the only aarch64 wheel with a native `sm_121a` cubin for this GPU).

```bash
# the v9 run (current): 32.8M, 2,000 steps, ~27 min
.venv/bin/python experiments/train/train_v5.py --out runs/v9-prog/run0 --steps 2000 \
  --d-outer 160 --d-middle 288 --d-inner 480 \
  --outer-layers 4 --middle-layers 5 --decoder-layers 4 \
  --inner-layers 4 --inner-loops 12 --inner-pattern GGGA \
  --inner-pre-blocks 1 --inner-post-blocks 1 --inner-frame-pattern GGGA \
  --mixer-kind gdn --mixer-pattern GGGA --window-stage1 4 --layer-scale-init 0.1 \
  --ratio-loss-weight 0.03 --inner-gate-init 1.0 --router-tie --middle-residual-off \
  --inner-orthogonal-write --inner-write-norm --chunk-rate-weight 0.1 --chunk-rate-stages 1 \
  --stage1-downsample 8.0 --batch-size 4 --grad-accum 4 --block-size 2048 --flex-attention \
  --fineweb-bytes 0 --gutenberg-bytes 0 --code-bytes 0 --math-bytes 0 \
  --synth-bytes 2000000000 --allow-small-corpus --prog-task \
  --lr 3e-4 --warmup-frac 0.05 --decay-frac 0.2 --seed 1337

# gate a checkpoint on fresh draws, with per-modulus / per-depth breakdown
.venv/bin/python experiments/train/prog_curriculum.py \
  --gate runs/v9-prog/run0/ckpt_0002000.pt --n 800 --out runs/v9-prog/gate_step2000.json
```

The full argument set of every run is written to `runs/<name>/config.json`, and every seed is
recorded in `docs/seeds.md`. Findings live in `docs/findings.md` (§1–15); the running list of
mistakes is in `AGENTS.md`.

---

## 11. Glossary

| term | meaning |
| --- | --- |
| **GGGA** | block pattern of three gated DeltaNet layers + one windowed-attention layer |
| **H-Net** | the reference architecture (goombalab/hnet) whose dynamic chunking this follows |
| **chunk** | a run of bytes the router collapses into one position for the middle stage |
| **keep rate** | fraction of positions that begin a chunk; logged as `keep0`/`keep1` per stage |
| **inner stack / loop** | the shared GGGA block applied 12 times between the two chunkers |
| **bpb** | bits per byte; the only loss number reported, never raw nats |
| **nats** | natural-log loss; used only for *differences* in ablations |
| **Wilson interval** | binomial confidence interval, correct near 0 and 1 where normal approximation fails |
| **STE** | straight-through estimator: forward passes the hard value, backward passes the gradient |
| **R²** | held-out coefficient of determination of a ridge probe |