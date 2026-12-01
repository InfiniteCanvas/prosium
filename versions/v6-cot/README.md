# v6-cot — depth in tokens

**Status: the mechanism that works.** Not yet trained as its own run; measured on a
checkpoint trained with both formats in the corpus.

## The result

Same checkpoint, same distribution, one prefix, two operators. `synth_math.py`'s `answer_pair`
kind emits both forms, so the model has seen each:

    series x-11  seed 606 n 02 ⇛ 544      want 584   -> WRONG (echoed a neighbour)
    series x-11  seed 606 n 02 ⇝ 606→595→584          -> RIGHT

Exact match over 100 problems:

| form | 2 | 4 | 6 | 8 | overall |
| --- | --- | --- | --- | --- | --- |
| direct | 0% | 4% | 0% | 0% | **1%** |
| chain | 96% | 92% | 100% | 92% | **95%** |

Trained on direct answers alone, with no worked chains anywhere in the data, the model scores
0% at every depth while reaching bpb 0.576 — it learns the three-digit format, not the
computation. So the 1% is not a training-pressure artifact.

## Why this is the conclusion

The model can execute a depth-8 recurrence 92% of the time when it spends tokens, and 0% when
it must compose the same recurrence inside one forward pass, with twelve inner-loop passes
available. Depth in weights compiles away; depth in tokens does not.

## What to build next

1. **RLVR / GRPO against the verifier.** The synthetic maths has exactly computable answers, so
   the reward is free. 95% chain accuracy means there is a real behaviour to reinforce.
2. **Compressed notation as the reasoning format.** `f≜2x+1;f^5(13)⇛447` is 24 bytes against
   96 for the prose form, and context is the binding constraint at 4 KB.
3. **Do not build another loop variant.** Ten have failed identically; see `../README.md`.

## Instruments

`probe_cot_pair.py` — prints raw generations before any accuracy number, which is the guard
that would have caught the earlier 0%/0% probe bug.
