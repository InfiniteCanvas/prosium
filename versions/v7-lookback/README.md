# v7-lookback — give the loop what the chunk says

**Status: closed, partial** (2026-12-01). The A/B against `runs/v6-scalar-stop/direct`.

## The finding it answers

`docs/findings.md` §13. A linear probe on the loop's input at the seed's chunk recovers the
seed at R² 0.025; an MLP at 0.001; the rule at chance. The same probe reads the seed at 0.984
from the byte embedding. **The loop never received the operands.** The chunk state is the
encoder's hidden at a boundary byte — what the chunk *means* — and the byte head gets the
digits a shorter way round through stage 0's byte-level path, so nothing ever made the chunk
carry them.

Reconstruction could not fix it (`../v7-recon/`, four variants, the clean one at seed R² 0.000
with the router held healthy). An auxiliary loss fights the hard-threshold router and loses.

## The change

Give the loop the bytes by construction. For every stage-1 chunk, a learned summary of the W
bytes **before** its boundary is added to the loop's input:

```
byte -> stage-0 chunk (idx0) -> stage-1 chunk (idx1);  start[c] = first byte of chunk c
window[c] = byte embeddings of [start[c] - W, start[c])      zeros before the sequence
lookback[c] = Linear( depthwise_conv_over_W( window[c] ) )   -> d_middle, zero-initialised
loop input = chunk_state + lookback
```

- **Causal-safe.** Only bytes behind the boundary, which the encoder has already seen.
- **No loss to fight the router.** The router is untouched; the lookback is a skip from the
  byte path to the loop, not a target.
- **A no-op at init.** The pointwise is zero-initialised and restored after the generic init
  pass; verified `max|diff| = 0.0` against the baseline at init. The model is unchanged until
  it learns to use the lookback.
- **Cheap.** Depthwise conv `d_outer × W` + pointwise `d_outer → d_middle` ≈ 15K params at
  the test config, ~0.5%.
- **The loop is the only route for it.** The lookback enters the loop's input and reaches the
  byte head only through the loop's output. If byte content helps, it helps *through the loop*.

Verified in a 60-step run: the lookback trains like every other parameter (the step-1 zero is
the architecture's shared init saddle — `tok_emb` is 0.0 at step 1 and 11.0 at step 5; the
lookback's pointwise is 1.53 at step 5).

## The A/B

| | baseline (`v6-scalar-stop/direct`) | this run |
| --- | --- | --- |
| model | 32.8M, d 160/288/480, 4/5/4, inner 4 × R=12 | identical |
| data | direct-only synth, no worked chains | identical |
| loop | fixed R=12, no gating, no ponder cost | identical |
| router anchor | 0.1 | 0.1 |
| **byte lookback** | off | **W = 32** |

One difference. Fixed R, because the question is upstream of halting: does the loop compute
once it can read?

## Result: it helps, and not enough

First, a correction to the probe. `probe_loop_reads.py` originally read the loop input at the
chunk containing the seed's first byte. That position **cannot** contain the seed: the chunk
state is the hidden at that chunk's start and its lookback covers the bytes *before* that
start. Both the baseline and this run measured ~0 there by construction. The meaningful
position is where the answer is produced, and that is where the numbers below are taken.

At the answer position, 400 sequences, depth 4:

| | seed R² at the answer position | first-answer-digit accuracy |
| --- | --- | --- |
| baseline (no lookback) | +0.011 | 0% |
| **lookback W=32** | **+0.049** | 0% |

End of training, 2,400 steps, both arms direct-only synth:

| | direct exact match |
| --- | --- |
| baseline | 0–1% |
| **lookback W=32** | **3.1%** |

And the pass curve at step 2,399:

```
n1 0.403  n2 0.403  n3 0.403  n4 0.403  n5 0.403  n6 0.403
n7 0.403  n8 0.403  n9 0.403  n10 0.403  n11 0.403  n12 0.403
```

**The lookback moves the bottleneck and does not clear it.** Seed readability at the answer
position improves 4.3× and direct accuracy goes from ~0% to 3.1% — real, repeatable, and far
from the ~50% the chain form achieves. The extra passes still buy exactly nothing.

What this says: putting the bytes into the loop's *input* is necessary but not sufficient. The
seed enters at the chunk near the seed and must then travel to the answer chunk through twelve
passes of GDN and windowed attention. That path is long, and nothing in the training signal
teaches the loop to use it — the same reason the pass curve stays flat. The remaining problem
is not "the loop cannot read" but "the loop cannot route": a single chunk's lookback carries
information, and the answer is produced many chunks later.

## The routing test: all-attention does not help

Two things were wrong with the routing A/B as proposed, and one was mine.

**The window was never active.** `loop_local_window` is only applied when `loop_kv_sharing` is
on, and it is off in every run. The loop's attention was already unwindowed, so "unwindow the
loop" was a no-op — caught by reading the config rather than launching it.

**The probe was underdetermined.** 480 features against 320 training samples (p > n), which is
why the same GGGA checkpoint measured +0.049 at one step and +0.017 at another. Re-measured at
n=2000:

| model | seed R² at the answer position |
| --- | --- |
| baseline, chunk state only | −0.004 |
| lookback W=32, loop GGGA | **+0.014** |
| lookback W=32, loop **all-attention** | −0.487 (ill-conditioned) |

The all-attention arm's large negative R² is the probe breaking down on collinear features, not
a property of the model; the honest reading is that none of the three carries the seed in a
linearly recoverable form. The lookback's real contribution is ~1% of variance, not the 5% the
under-powered run suggested.

So: making every loop block able to move information across chunks does not put the seed where
the answer is produced. Routing is not the missing piece either.

## Three instruments, in order

1. **`probe_loop_reads.py`** — seed R² at the loop input. Baseline 0.025. *This must rise
   first.* It should, because the lookback hands the loop the raw bytes; if it does not, the
   probe is looking at the wrong position and must be fixed before anything else is read.
2. **`probe_cot_pair.py`** — direct exact-match at depths 2–8. Baseline 0%.
3. **`inner_pass_curve`** — baseline flat (n1 0.649 against n12 0.641).

## What each outcome means

| seed R² | direct acc | pass curve | reading |
| --- | --- | --- | --- |
| high | > 0 | falls with passes | the loop reads and computes: **the loop works** |
| high | > 0 | flat | the answer is computed in one pass through the loop; depth still not needed |
| high | 0 | flat | **the loop has the operands and cannot use them** — the clean negative the whole line of work has been waiting for |
| low | — | — | the probe is wrong; fix it before interpreting anything |

The third row is the one that would finally close the question, and it is only trustworthy
after the first row's precondition is met.

## Kill criteria

- Seed R² does not rise above ~0.5 by step 1,000 → the lookback is not reaching the probe's
  position; check the chunk-index mapping before touching the model.
- bpb regresses badly against baseline → the lookback is fighting the LM; lower W or gate it.
