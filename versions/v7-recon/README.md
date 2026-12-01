# v7-recon — make the chunk carry its bytes, then re-measure the loop

**Status: running** (2026-12-01). The A/B against `runs/v6-scalar-stop/direct`.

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
