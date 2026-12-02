# v9 — the program task

**Status: first run complete — 0.4% exact, and the loss sits exactly at the "cannot compute" floor** (2026-12-01). Supersedes the v8 `series` task as the thing the model is trained on.

## Why

v8's documents were

    series x*3 seed 596 n 02 ⇛ 364

Nothing in that line says what `x*3` means, that the arithmetic is modulo 1000, or that `n 02`
means "apply twice". The model had to induce all of it from co-occurrence, and the loss is
equally satisfied by storing the answer — which it did: 300/300 on training prompts and 99.5%
on held-out ones is *both* a lookup table and a computation, and v8's gate could only separate
them by luck of the split, which it got wrong three times.

v9 writes the computation out:

    f(x)=x*5+32
    n0=3476
    n1=f(n0)%10009
    n2=f(n1)%10009
    n3=f(n2)%10009
    n3=5105

Every quantity needed to reach the answer is in the prompt. Nothing has to be induced, so a
correct answer is evidence of execution rather than of recall — and there is nothing to
memorise, because `a`, `b`, `M`, `n0` and `k` are all drawn per document.

## The two design choices

**Prime moduli, not powers of ten.** `M ∈ {97, 101, 103} ∪ {997, 1009, 1013} ∪ {9973, 10007,
10009}`. A modulus of 1000 is `8·125` and lines up with decimal digit boundaries, so an answer
can be assembled digit-wise and partial credit is available to any mechanism that works
locally on digits — which is exactly what the v8 error taxonomies showed the model doing
(72% last-two-digits-right; answers rounded to the nearest ten). A prime modulus has no
decomposition: the residue is not aligned with any digit, so digit-local reasoning cannot
assemble it. Several primes per magnitude, so the modulus must be **read** rather than
guessed — a model that assumes 1000 fails every problem whose header says 1009.

**Depth is unrolled, not counted.** The number of steps is the number of `n{i}=f(n{i-1})` lines
in the prompt. There is no `n 02` token whose meaning must be memorised.

## Forms

| form | prompt ends at | model emits |
| --- | --- | --- |
| `direct` | the answer slot (`n3=`) | the final value |
| `chain` | after the last step line | `pre%M=residue` for every step, one per line |

Chain sample for the same problem:

    17412%10009=7403
    37047%10009=7020
    35132%10009=5105

The pre-modulus value is written out, so the chain form supervises the arithmetic and not only
the endpoint.

## What it changes for the loop

v8's loop never had a valid target to iterate on: the operand sat behind a chunk bottleneck
(finding 8), and the token stream could do the serial work instead (finding 7). In v9 the direct
form states a recurrence and asks for k applications **inside one forward pass**, with every
operand in the prompt. If the inner loop can carry an intermediate value from pass to pass, this
is the first task in the project where that capability is both required and observable — the
pass count becomes a number that can mean something.

## Support, and why the gate needs no split

`a` ∈ 8 values, `b` ∈ 100, `M` ∈ 9 primes, `n0` < M (up to 10008), `k` ≤ 8. The space is on the
order of 10⁹. Measured: **400 random draws gave 400 distinct problems.** A 2,000-step run draws
~540,000 documents, so essentially every problem is seen once.

Consequence: the held-out split machinery from v8 is unnecessary here. A fresh random draw *is*
held out. That removes the instrument that went wrong three times in v8 — there is no partition
to get wrong.

## What would count as a pass

A rung clears when, on fresh random draws (n=800), the exact-match accuracy has a Wilson lower
bound ≥ 97% and the mean ≥ 99%, and the invariance check agrees — for v9 the invariance pair is
two equivalent programs (`f` shifted so the same answer is reached by different bytes), same
depth, same modulus.

## First run: `runs/v9-prog/run0`

2,000 steps, 65.5 MB, 32.8 M params, mixed distribution, direct form, fixed sampler.
Gate `runs/v9-prog/gate_step2000.json`.

| metric | value |
| --- | --- |
| exact match, 800 fresh draws | **3/800 = 0.4%** (Wilson 95% 0.1–1.1%) |
| `k=1` cells (no composition to fail) | **0/101** |
| per modulus band | 0.011 at M≈100, 0.000 at M≈1000 and M≈10000 |
| taxonomy | 745 other, 25 near-miss, 15 echoed an intermediate, 12 consistent with a wrong modulus, 3 exact |

**The exact-match number is nearly uninformative; the loss is not.** The document's entropy
decomposes into 25.78 bits of random inputs plus 9.97 bits of answer, over 87.9 bytes:

| | bpb |
| --- | --- |
| floor if it computes (inputs only) | **0.293** |
| floor if it cannot compute (inputs + answer) | **0.407** |
| **measured** | **0.412** |

So the model has modelled the document perfectly — every random input byte at its entropy —
and recovered **none** of the answer's information. The three exact matches are noise.

This is not yet a verdict on the task: 2,000 steps is 2 bytes/parameter and the model has not
started solving, so there is no evidence either way about whether it *can*. What it does
establish is a sensitive readout for the longer run — watch bpb against 0.293, not exact match,
because 0.4% → 5% is a difference the gate can barely resolve while 0.412 → 0.35 is obvious.

### The loop on this task

Same collapse as everywhere else: `compute` (replace the loop's output with its input) costs
−2.49 nats at step 199, −0.020 at step 999, −0.003 at step 1,999; gradient share falls 3.03% →
0.24%. First task in the project where the loop's input *does* contain the operands, and it
still idles — but it idles on a task the model has not learned, so the loop was never given a
working task to help with. The long run separates those.

## Design decisions

- **Mixed distribution, no rungs.** Decided 2026-12-01. Every document draws its own `a`, `b`,
  `M`, `n0` and `k` from the full space, so the training and evaluation distributions are the
  same distribution. A rung structure was the other option; it buys nothing here, because the
  reason v8 needed rungs and a held-out split was that its support was 8,000 problems wide.
  With ~10^9 the gate is just a fresh draw.
- **`b` ranges 0..99; `a` ranges 2..9.** `a=1` is excluded because it degenerates to the old
  additive series.
- **Chain form is available but not the default.** In v8 the chain form existed to show the
  procedure; here the procedure is already in the prompt, so chain-vs-direct is a compute
  comparison rather than a teaching device.

## Measured properties of the mixed source

| | |
| --- | --- |
| mean document | 86.8 bytes (~9 lines of program) |
| documents per 200 KB | 2,305 |
| distinct problems in 400 draws | **400** |
| fresh bytes per 2,000-step run | 65.5 MB (32,768/step after the sampler fix) |
| distinct problems per run | ~755,000 against a ~10^9 space |

## Sampler fix shipped with this version

The batch sampler cut `batch_size` windows of `block_size` out of a `block_size + 1 +
batch_size*64` buffer, so a batch was four shifted copies of the same ~2.3 KB and the effective
fresh text was 9,220 bytes/step against the 32,768 the log printed. Fixed in `curriculum.py`,
`data_v5.py` and the new `ProgSource`: one stride per example, windows verified independent
(longest shared run < 10 bytes). Every synthetic run before 2026-12-01 trained on the broken
sampler; v9 does not.

## Supersedes

The v8 `series ... ⇛` documents. v8's ladder result stands as measured (see
`versions/v8-ladder/` and `docs/findings.md` §15); v9 replaces the task, not the measurement.