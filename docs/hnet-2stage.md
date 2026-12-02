# 2-stage H-Net layout: what we are building and why

Transcribed from `goombalab/hnet` (cloned at `/tmp/hnetref`, config
`configs/hnet_2stage_L.json`). Written down because the nesting is easy to get wrong and
the reference expresses it as a string, not prose.

## The reference layout

```json
"arch_layout": ["m4", ["T1m4", ["T26"], "m4T1"], "m4"]
"d_model":     [1024,  1024,   1536]
"window_size": [1023,  1023,   -1]
```

Reading it (`hnet/models/hnet.py` + `hnet/modules/isotropic.py`):

- A layout of **3 elements** means a stage with `["encoder", "main_network", "decoder"]`.
- A layout of **1 element** means the innermost stage (`["main_network"]` only).
- A layout string is parsed by `re.findall(r"([mMtT])(\d+)")`, i.e. repeated
  `letter+count`. `m`/`t` = one layer (height +1); `M`/`T` = +2 (the uppercase forms use a
  gated MLP with 3 matrices).
- `t`/`T` = causal multi-head attention with a **left-only sliding window**;
  `m`/`M` = Mamba-2 SSM.

So the full model is:

```
stage 0 (outer, d_model=1024, window=1023)
  encoder : m4                      (4 Mamba-2)
  [chunk]  router -> chunk
    stage 1 (d_model=1024, window=1023)
      encoder : T1m4                (1 sliding-window attn + 4 Mamba-2)
      [chunk] router -> chunk
        stage 2 (innermost, d_model=1536, window=-1 = global)
          main_network : T26        (26 attention layers, 2 each via uppercase)
      [dechunk]
      decoder : m4T1                (4 Mamba-2 + 1 sliding-window attn)
    [dechunk]
  decoder : m4
```

The residual projection at each dechunk is `nn.Linear` **zero-initialised**
(`residual_proj`), and the residual function is `out * ste(p) + residual`.

## Our substitution, and what it costs

`mamba_ssm` and `causal_conv1d` are **not installed** and are a known aarch64 + CUDA 13 +
sm_121a build risk. So every `m`/`M` becomes an attention block. Concretely:

| reference | ours | consequence |
| --- | --- | --- |
| `m4` (4 Mamba-2) | 4 sliding-window attention layers | same *role* (cheap local mixer), different operator |
| `T1m4` | 5 sliding-window attention layers | keeps the window semantics |
| `T26` | 26 sliding-window/global attn layers | `window=-1` is genuine global attention; unchanged in kind |
| `m4T1` | 5 sliding-window attention layers | as above |

**This is not a like-for-like comparison with the paper and must never be quoted as one.**

**Correction 2026-12-01: this section previously claimed that what survives the substitution is
that "the outer and middle stages see only a local window, and only the innermost main network
sees the full sequence". That is wrong for both models.** `window_size` in the reference config
applies only to the `t`/`T` attention layers; the outer stages are mostly Mamba-2 (`m`/`M`),
whose recurrent state has no window. Our GGGA blocks are three gated-DeltaNet layers plus one
attention layer, so three of four layers are likewise unbounded. Neither outer stage is a local
judgement, and the intuition that locality is what makes outer-stage chunking meaningful does
not survive contact with either architecture.

What the substitution actually preserves is the *stage structure* — encoder, chunk, main,
dechunk, decoder, with the main network operating on a compressed sequence — not any locality
property. The copied sentence continued:
router cannot cheat by looking at everything — so the *experiment* is still meaningful even
though the *numbers* are not comparable.

The alternative (build mamba-ssm for sm_121a) is a multi-hour-to-multi-day yak shave with
a real chance of not working at all. Not worth it before we know the 2-stage structure
helps at all.

## Scale for our run

The reference `L` config is ~1.2B params total. We are targeting ~100M, so the stage widths
shrink while keeping the *ratio* of the layout:

| | reference L | our v3 |
| --- | --- | --- |
| stage 0 d_model (outer) | 1024 | 256 |
| stage 1 d_model (middle) | 1024 | 384 |
| stage 2 d_model (main) | 1536 | 768 |
| outer layers | m4 | 4 × windowed attn |
| middle layers | T1m4 | 1 windowed + 4 windowed |
| main layers | T26 | 8 (we are 100M, not 1.2B) |
| window | 1023 | 256 |
| total depth | 4+5+26+5+4 = 44 | 4+5+8+5+4 = 26 |

Window 256 at block_size 1024 means the outer stage sees a quarter of the sequence - which
is the point: it must make local judgements.

## Loop connection

Our existing looped main network goes in the **innermost** stage: `stage 2` applies its
unique blocks `R` times with the zero-init per-loop gate and input injection. That is the
"both dynamic encoding and looped layers" requirement: chunking at two levels, looping at
the innermost one where the sequence is shortest and extra depth is cheapest.

## What to verify before training

1. Chunk/dechunk round-trip at **each** stage, including `n_chunks` never exceeding the
   index range (the earlier bug).
2. **Causality** through both stages - the classic failure is stage 1's chunker seeing
   stage 2's future chunks.
3. Init loss ≈ ln(256).
4. Achieved keep rate ≈ 1/N at both routers.
5. Parameter count in the 80-150M band.
---

## What we took from GLM-5.4 — and a correction on the retrofit

GLM-5.4 (Zhipu) converts a **pretrained dense** base into a Loop Transformer by looping its
middle layers and **continuing to train the whole model**.

> **RETRACTION.** This section previously said that path was "impossible for us" because
> the dynamic encoder must train jointly with everything else. That was overstated. Zhipu's
> recipe *is* joint training — it starts from pretrained weights instead of random ones.
> The joint requirement rules out **freezing** the chunker; it does not rule out
> **warm-starting** the inner net. Analysis and a controlled experiment design are in
> `findings.md` §8.

What remains true of the original point: a retrofit cannot **skip** joint training. The
chunker still has to learn to produce inputs the pretrained blocks can use, and our inner
net's input is 5–25× coarser than the donor's (bytes per vector: ~4.5 for BPE, ~22 for v2,
~117 for v3). So this is a *weaker* form of what Zhipu did, and whether it pays off is an
open, testable question — not a given.

### What we did adopt

| change | source | status |
| --- | --- | --- |
| per-token loop gates `[loops, d_model]` instead of `[loops]` | GLM-5.4 gated progressive updates | **implemented** |
| from-scratch looping caveat in `design.md` | GLM-5.4 finding that from-scratch loops lag unshared at equal compute | **recorded** |
| iso-compute-aware comparison rule | GLM-5.4 ablation design (+10% compute to the looped arm) | **recorded** |

### What we did not adopt, and why

- **Retrofit from pretrained**: impossible (above).
- **Hybrid KV cache** (global sharing + per-loop sliding window): a decode-memory
  optimisation. Irrelevant to training; would matter if this ever ships. Recorded as a gap
  because our decode budget in `findings.md` §2 counts weight bytes only and therefore
  understates a looped model's inference cost.
- **Their "marathon thinking" fix**: a generation-control issue at 750B that a 75M prose
  model does not exhibit.

### The honest position on looping

Zhipu's evidence is that looping costs pretraining compute and pays best on long reasoning
chains. Roleplay is not long-chain reasoning — it is local coherence over long context. So
for us, looping is justified **only** by the decode bandwidth constraint (depth at fixed
weight bytes at batch 1), not by any expectation of the gains Zhipu measured. That is a
weaker claim than `design.md` originally implied, and it is now stated as such there.
