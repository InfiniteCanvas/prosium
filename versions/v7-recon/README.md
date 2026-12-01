# v7-recon — make the chunk carry its bytes, then re-measure the loop

**Status: negative result, closed** (2026-12-01). The A/B against `runs/v6-scalar-stop/direct`.

## The finding it tests

Eighth finding: a linear probe on the loop's *input* at the seed's chunk recovers the seed at
R² 0.025; an MLP at 0.001; the rule at chance. The same probe reads the seed at R² 0.984 from
the byte embedding, so the method works and the chunk state genuinely lacks the operand.

**The loop never received the question.** Every loop measurement in v1–v6 was taken on a
state that did not contain the seed. The flat pass curves are consistent with a loop that
cannot compute because it has nothing to compute on — which is a different claim from "loops
do not work", and the one this run exists to separate.

Why the chunk lost the bytes: the byte head reads from stage 0's byte-level residual path,
which sees raw bytes. Next-byte prediction is served by that path. The chunked path only had to
contribute what the byte path could not — format, long-range structure — and never digit
identity. The chunk learned exactly the semantic compression it was asked for. That is the
same mechanism that makes entity chunking work, which is the tension at the centre of the
project: entities *want* surface form abstracted away; arithmetic *needs* it.

## The change

One auxiliary loss. For every byte, the stage-1 chunk state it belongs to must decode it,
conditioned on its offset within the chunk:

```
byte -> stage-0 chunk (idx0) -> stage-1 chunk (idx1)
state = z1[chunk1(byte)] + recon_pos(offset within chunk)
loss  = CE(recon_head(state), byte)        weight 0.5
```

`z1` is the loop's input. Gradient flows into the stage-1 encoder and back through stage 0's
chunking. A `Linear(d_middle, 256)` head and a 64-entry offset embedding — about 75K
parameters on 32.8M.

## The A/B

| | baseline (`v6-scalar-stop/direct`) | this run |
| --- | --- | --- |
| model | 32.8M, d 160/288/480, 4/5/4, inner 4 × R=12 | identical |
| data | direct-only synth, no worked chains | identical |
| loop | fixed R=12, no gating, no ponder cost | identical |
| chunk reconstruction | off | **on, weight 0.5** |

Fixed R deliberately. Ten adaptive-halting variants produced nothing, and the question here is
upstream of halting: does the loop compute once it has the operands?

## Result: reconstruction does not fix the bottleneck

Four variants, each killed by a measurement:

| variant | what happened | killed by |
| --- | --- | --- |
| forward: chunk start → bytes after it | recon stuck at 3.4 nats, **above** the 2.894 byte-marginal floor | causally impossible: the chunk state is the hidden at the boundary and the encoder is causal, so it cannot see ahead |
| backward, all bytes → next boundary | recon 0.86 (below floor) but **router collapsed** to one chunk, n1=1 | a broad target is satisfied by collapse + learning the line format, which reconstructs ~70% of bytes from position alone |
| backward, digits only | recon 2.31 = digit floor; router collapsed again | the same cheat on the digit marginal |
| digits only + anchor 1.0, recon 0.2 | **router healthy** (keep 0.23/0.22, n1=111), recon 2.248 = floor | the probe |

The clean run, step 1000, `probe_loop_reads.py`:

| probe | baseline | with reconstruction |
| --- | --- | --- |
| loop input @ seed → seed value | R² 0.025 | **R² 0.000** |
| loop input @ rule → rule id | 11% | 11% (chance 10%) |
| loop output @ answer → answer | R² −0.034 | R² −0.002 |

The chunk state at the loop's input does not carry the seed, and a reconstruction auxiliary
loss could not make it. The question "does the loop work once it can read" stays open because
the loop still cannot read.

Why it failed, as far as the evidence goes. The target is both too demanding and the wrong
shape. Decoding the digit `k` bytes behind a boundary, for every `k` up to the chunk span, asks
the boundary state to carry the last ~40 bytes in a linearly separable arrangement, which a
0.2-weight auxiliary loss did not impose in 1,000 steps against an LM loss that has no reason
to want it: the LM gradient at the answer region is "predict the marginal digit", which does
not require the seed. And the router's boundary is a hard threshold, so reconstruction cannot
shape *where* chunks go; it can only perturb the encoder, and the perturbation collapses the
router unless the anchor holds it.

**Reconstruction is the wrong tool for this bottleneck.** Recorded so it is not proposed again.

## What the evidence points at instead

The loop reads only the chunk state, the *abstraction*, and never the bytes. Entity chunking
wants surface form abstracted away; arithmetic needs it. Both are the same mechanism and the
loop is on the wrong side of it. The architectural fix is a **byte lookback**: give each chunk
state a learned summary of the W bytes before its boundary, as a skip from the byte path to
the loop. The loop then has what the chunk *means* and what it *says*. For entities the
lookback is redundant; for arithmetic it supplies the operands. No loss to fight the router,
no target to game.

Not built. It is an architecture change and the user's call.

## Three instruments, in order

1. **`probe_loop_reads.py`** — seed R² at the loop input. Baseline 0.025. *This must rise
   first; if it does not, the reconstruction failed and the rest is uninformative.*
2. **`probe_cot_pair.py`** — direct exact-match at depths 2–8. Baseline 0%.
3. **`inner_pass_curve`** in the eval record. Baseline flat (n1 0.649 against n12 0.641).

## What each outcome means

| seed R² | direct acc | pass curve | reading |
| --- | --- | --- | --- |
| high | > 0 | falls with passes | the loop computes once it can read: **the loop works** |
| high | 0 | flat | the loop has the operands and still cannot use them: **a loop result, finally clean** |
| high | > 0 | flat | the answer is computed in the chunk or the decoder, not the loop |
| low | — | — | reconstruction failed; fix it before interpreting anything |

The second row is the one that would close the question for good, and it is only trustworthy
*after* the first row's precondition is met.

## Kill criteria

- Reconstruction loss does not fall below ~2 nats by step 1,000 → the chunk state cannot carry
  its bytes at this width; widen `d_middle` before concluding anything about the loop.
- Seed R² rises but bpb on the byte head regresses badly → reconstruction is fighting the LM
  objective; lower the weight and re-run.
