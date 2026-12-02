# Provenance: what is ours and what is borrowed

Every component of this model that was not invented here, where it came from, exactly what was
taken, what was changed, and where to look. The purpose is cross-checking: a reviewer should be
able to take any row below and verify it against the reference or against our code without
trusting this document's prose.

Five status words are used, and they mean specific things:

- **faithful** — same algebra as the reference, transcribed deliberately.
- **adapted** — same role, different operator or different constants. Never quotable as the
  reference's result.
- **inspired only** — the idea, with no code or config transcribed.
- **library** — an external package called as a dependency, not reimplemented here.
- **not used** — a thing a reader might reasonably assume we took and we did not. These are
  listed because *not* sharing a component with the source is the other half of provenance.

Where a row is marked "faithful in shape" the structure was copied but a numeric or rank detail
differed; the §5 note about Inkling's gate is the example.

> **Scope note.** This file was assembled on 2026-12-01 from the citations already present in
> the code and in `docs/`. It has *not* been re-verified against the upstream repositories in
> this session: where a row says "transcribed in `docs/...`", that document is the source, not
> the upstream repo. The rows that are verifiable inside this repo cite `file:line`.

---

## 1. Summary table

| component | source | status | lives in |
| --- | --- | --- | --- |
| 2-stage nesting (encoder / main / decoder per stage) | arXiv:2507.07955 + goombalab/hnet `configs/hnet_2stage_L.json` | faithful | `hnet_v5.py::Stage`, `HNetV5ByteLM.__init__` |
| 1-stage local codec (`--n-stages 1`, v12) | arXiv:2507.07955 1-stage + `v10-a` local attention stage 0 (`2+2`, `window=16`, untied router) + `InnerLoopedNet` | adapted | `hnet_v5.py::HNetV5ByteLM` (`n_stages=1`), `--inner-proj`, `--inner-state-norm` |
| dynamic chunking: learnable boundary router → chunk → dechunk | arXiv:2507.07955; goombalab/hnet `hnet/modules/dc.py` | faithful | `hnet.py::Router`, `hnet_v5.py::chunk_fast` (303), `::dechunk` (358) |
| `HNet.pad_dimension` (learned zero-pad up, truncate down) | goombalab/hnet `hnet/models/hnet.py` | faithful | `hnet_v5.py::PadTo` (428), used by `Stage` (788) |
| `Isotropic.rmsnorm` (every sub-network ends in RMSNorm) | goombalab/hnet, `hnet/modules/isotropic.py` | faithful | `hnet_v5.py` `enc_norm` / `dec_norm` |
| residual function `out * ste(p) + residual` | goombalab/hnet | faithful | `hnet_v5.py` `Stage.forward` |
| `residual_proj` zero-initialised (`_no_reinit`) | goombalab/hnet | faithful | `hnet_v5.py` `__init__` weights block |
| `ste_func(p)`: forward 1.0, backward `dp` | goombalab/hnet `ste` | faithful | `hnet_v5.py::ste_weight` (347) |
| depth-scaled output projections `1/sqrt(#residual adds)` | goombalab/hnet `_init_weights` | faithful | `hnet_v5.py` `_scale_out` |
| router: identity q/k init, zero offset, no learnable threshold, position 0 always a boundary | goombalab/hnet `RoutingModule` | faithful | `hnet.py::Router`, init at `hnet_v5.py::_init_weights` |
| chunk-count ratio loss, "Eq. (10)" | goombalab/hnet | faithful | `hnet_v5.py` ratio-loss term |
| Mamba-2 as the linear mixer | goombalab/hnet (`m`/`M` in the layout) | **not used** | replaced, see §2 |
| per-token loop gates instead of per-pass scalars | GLM-5.4 (Zhipu) | inspired only → implemented in our own code | `hnet_v5.py` `gate[r]` vector |
| retrofit recipe (pretrained→looped, continue joint training) | GLM-5.4 | **not used** | analysed in `findings.md` §8 |
| low-rank per-pass gate (`gate_rank 64`) | Inkling-2-Mini | **not used** | our gate is a free per-dimension vector |
| pre/post blocks framing a looped core | Inkling-2-Mini config | faithful in shape | `--inner-pre-blocks` / `--inner-post-blocks` |
| looped inner net at all | GLM-5.4 / SenseNova-Loop-9B | inspired only | `--inner-loops` |
| gated DeltaNet mixer | fla 0.6.0 `fla.layers.GatedDeltaNet` | library | `mixers.py` `_FLAMixer` |
| gated linear attention mixer | fla 0.6.0 `fla.layers.GatedLinearAttention` | library (available, unused in final runs) | `mixers.py` |
| left-only sliding-window causal attention | reference H-Net uses `flash_attn` `window_size=(W,-1)` | adapted | `attention.py` `WindowedAttention` |
| RoPE | standard | faithful | `attention.py` |
| memory-efficient masked attention kernel | PyTorch `flex_attention` | library | `--flex-attention` |
| AdamW, β=(0.9,0.95) | standard | faithful | `train_v5.py` optimiser |
| straight-through estimator | standard | faithful | same as `ste_func` above |
| Wilson score interval | standard | faithful | `curriculum.py` `wilson`, `prog_curriculum.py` |

---

## 2. Dynamic chunking — the paper, and the reference implementation

The primary source is not the repository, it is the paper:

> Hwang, Wang, Gu. *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling*.
> arXiv:2507.07955. Recorded in `docs/findings.md` §4.

`experiments/train/hnet.py` is the transcription (1-stage), and it carries the equations
verbatim so they can be checked against the paper without reading our code:

```
p_t = 1/2 (1 - cos(q_t, k_{t-1}))     in [0,1];  p_1 = 1
b_t = 1[p_t >= 0.5]
z_bar_t = P_t ẑ_t + (1 - P_t) z_bar_{t-1}          (EMA smoothing)
c_t   = p_t if b_t else 1 - p_t
z_tilde_t = z_bar_{cumsum(b)_t}
out_t = STE(c_t) * z_tilde_t
ratio loss: L = N/(N-1) * ((N-1) F G + (1-F)(1-G)),  F = mean(b), G = mean(p)
```

Three things in that transcription are flagged as easy to get wrong, and they are the parts to
check first if our results disagree with the paper:

1. **The `P_t` weight in the EMA is not the same as `p_t`** — it differs at the first position.
2. **`cumsum(b)` must index from 0 and must never exceed the number of kept chunks.**
3. **`b_t` is a hard threshold**, so gradients for the boundary decision arrive only through
   the ratio loss — *not* through a straight-through estimator on `b`. (The STE is on the
   dechunk weight `c_t`, which is a different quantity. Confusing the two is the most likely
   way to build something that trains and is not this model.)

**Router specifics taken from the paper's ablation:** there is **no learnable threshold or
offset**. The decision boundary is fixed at `cos = 0`, i.e. `p = 0.5`. The paper's ablation makes
the intent explicit — the router must become *confident* through the training signal, not
through a moving threshold. An earlier version of this project added a learnable
`boundary_offset` and it was removed for that reason.

**Not from the paper:** the aux-loss weight (0.02) is unpublished in the reference and is our
number; the explicit chunk-rate anchor weight exists because the ratio loss alone did not hold
the target rate.

The 2-stage nesting (three stages, widths 1024/1024/1536, windows 1023/1023/global) comes from
the reference config `configs/hnet_2stage_L.json`, transcribed in `docs/archive/specs/hnet-2stage.md`. That
document reads the `arch_layout` string, which is a nested list parsed by
`re.findall(r"([mMtT])(\d+)")` — easy to get wrong, and the reason it was written down as prose.

**What we do not take: the mixers.** The reference interleaves Mamba-2 with attention; we use a
pattern called **"GGGA"** — three gated-DeltaNet layers per sliding-window attention layer —
because:

- `mamba_ssm` and `causal_conv1d` are not installed and are an aarch64 + CUDA 13 + sm_121a
  build risk;
- fla's Mamba-2 fallback is a naive PyTorch loop (~100× slower), while fla's GLA and
  GatedDeltaNet kernels are fast on this GPU.

`docs/archive/specs/hnet-2stage.md` states the consequence plainly and it should be repeated: **this is not a
like-for-like comparison with the H-Net paper and must never be quoted as one.** What survives
is the **stage structure** — encoder, chunk, main, dechunk, decoder, with the main network on a
compressed sequence.

**Not preserved, despite an earlier claim here: locality.** `window_size` in the reference
applies only to its attention layers; its outer stages are mostly Mamba-2, which has no window,
and our GGGA blocks are three gated-DeltaNet layers to one attention layer, so ours have no
window either. See `docs/findings.md` §18.

Measured cost of the substitution on this box, B=32, fwd+bwd ms (from `mixers.py`):

| mixer | (T,d) = (1024,256) | (224,448) | (28,768) |
| --- | --- | --- | --- |
| GatedDeltaNet | 19.3 | 8.4 | 3.8 |
| GLA | 14.8 | 7.6 | ~4 |
| our windowed attention (w=256/4/global) | 13.7 | 5.6 | 3.6 |

**The "GGGA" ratio is ours.** Three linear layers per attention layer was a choice, not a
transcription; fla exposes both GDN and GLA precisely because which earns its compute is an
open experiment.

## 3. GLM-5.4 (Zhipu) — the loop

Full section with the project's own retraction lives in `docs/archive/specs/hnet-2stage.md` ("What we took
from GLM-5.4 — and a correction on the retrofit"). Summary:

| | |
| --- | --- |
| what GLM-5.4 does | converts a pretrained dense model into a Loop Transformer by looping its middle layers and continuing to train the whole model |
| what we adopted | per-token loop gates `[loops, d_model]` rather than a per-pass scalar; the from-scratch-looping caveat; the iso-compute comparison rule (+10% compute to the looped arm) |
| what we did not adopt | the retrofit itself — we train from scratch; the hybrid KV cache design; the "marathon thinking" fix (a 750B-scale generation issue) |

**The retraction is part of the record and is worth reading before proposing a retrofit.** An
earlier version of that document claimed the retrofit path was "impossible" because the dynamic
encoder must train jointly. That was overstated: Zhipu's recipe *is* joint training, starting
from pretrained weights. The joint requirement rules out *freezing* the chunker, not
*warm-starting* the inner net.

**What remains true:** a retrofit cannot skip joint training, and our inner net's input is far
coarser than a BPE donor's (bytes per vector ~4.5 for BPE, ~22 for v2, ~117 for v3).

---

## 4. SenseNova-Loop-9B

Cited alongside GLM-5.4 as the source of the "looped inner net" element
(`hnet_v5.py:73`, `docs/archive/specs/v5-train-plan.md`). **Be precise about the claim: what we took from it
is the idea of a shared block applied repeatedly at the innermost stage, not any code or
configuration.** No SenseNova-Loop config file has been transcribed into this repo, unlike
Inkling's. If a reviewer wants to check the loop's gating scheme against it, that comparison has
not been done here and should be treated as open.

---

## 5. Inkling-2-Mini (Thinking Machines) — the loop's framing

Source as transcribed in `docs/archive/specs/v5-train-plan.md` §1p (commit date 2026-11-30). From its
`config.json`:

```
num_hidden_layers: 24, hidden_size 2304, 128 routed experts (8 per token)
loop_config: { core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64 }
local_layer_ids: 20 of 24 layers, sliding_window_size 1024
```

So: 6 layers before the looped core, 12 layers inside it run 3 times, 6 layers after — all at
the same width.

| | |
| --- | --- |
| adopted | blocks at the inner resolution applied **once before** and **once after** the loop (`--inner-pre-blocks`, `--inner-post-blocks`), outside the gate so they always keep a full gradient |
| adopted, but mislabelled | framing blocks **before and after** the loop. They are **one GDN layer each**, not a GGGA cycle: `inner_block_kinds("GGGA", "gdn", 1)` returns `['gdn']`. The docs said GGGA until 2026-12-01; corrected after an external review checked the code |
| **not** adopted | the low-rank per-pass gate (rank 64). Ours is a free per-dimension vector. This is a real difference and is not been tested against the reference. |

**Why the framing was added at all** — it is a fix for a measured failure, not decoration. The
inner net previously had nothing at its own resolution except the shared blocks, so every pass
had to serve both input preparation and readout with the same weights, and the gate multiplying
them was measured at ~0.02, damping the inner blocks' gradient to ~2% of the outer stack's.
`hnet_v5.py:140` records this.

**A caveat that matters for the loop question:** the pre/post blocks sit *downstream* of the
router, so they cannot help the router read boundaries. They fix the inner path's gradient, not
the chunk state's information content.

---

## 6. fla — the fast linear mixers

`flash-linear-attention` 0.6.0 (`pyproject.toml`: `flash-linear-attention>=0.6`; installed
0.6.0). We import `fla.layers.GatedDeltaNet` and `fla.layers.GatedLinearAttention` and wrap
them in `mixers.py::_FLAMixer` behind the same tiny interface as our own attention
(`y = mixer(x, cache=None, shared=None)`), so they are drop-in inside `RMSBlock`.

Two consequences recorded in `mixers.py`:

- fla layers expose `past_key_values`/`use_cache` and a fused-recurrent decode step, so a cached
  decoder *can* be written for them — but `incremental_v5` currently supports attention-only
  models, and `HNetV5ByteLM.supports_incremental` is `False` for GDN/GGGA models. This is why
  RL with a sampler is not yet viable here.
- fla's CUDA kernels require bf16 activations; that is why the model runs under bf16 autocast
  with fp32 residuals rather than fp32 throughout.

The GatedDeltaNet paper attribution should be taken from fla's own documentation rather than
from this file; what is verifiable here is that we call `fla.layers.GatedDeltaNet` at version
0.6.0.

---

## 7. Attention, and what was substituted for what

The reference H-Net uses `flash_attn` with `window_size=(W, -1)` — each position attends to at
most the previous W positions, causally. We implement that mask explicitly in
`attention.py::WindowedAttention`, because PyTorch's `scaled_dot_product_attention` has no
window argument, and we optionally compile it through `torch.nn.attention.flex_attention`
(`--flex-attention`).

The architectural detail that matters, and the reason the substitution is acceptable: in the
reference the **outer and middle stages use a bounded window and only the innermost network is
global**. That is what makes outer-stage chunking a local judgement. If the outer stages were
global the hierarchy would be decorative. We preserve the windowing property; we do not
preserve the operator (attention is O(W) per position against an O(1) SSM state, and has no
recurrence).

The stage-1 window is 4, not 256, for a measured reason recorded in `hnet_v5.py:78`: stage 1's
sequence is ~250 tokens after chunking, so a 256-byte window would be *global* there, and six
blocks of global attention averaged all chunk representations to rank-1 (measured cos
0.999993, singular values 344 vs 1 after 300 steps) after which the router saw a constant and
its keep rate went to 0 or 1.

---

## 8. Measurement and optimisation borrowings

These are standard, but they are listed so an auditor can check the implementations are the
standard ones and not local variants:

| | where | note |
| --- | --- | --- |
| straight-through estimator | `ste_gate` | forward 1.0, backward `dp`; algebraically `p + (1-p).detach()` |
| Wilson score interval | `curriculum.py::wilson`, `prog_curriculum.py::wilson` | used because it is correct near 0 and 1 where the normal approximation fails |
| ridge probe with held-out R² | `probe_loop_reads.py` | positive control in the same run |
| AdamW with decoupled weight decay | `train_v5.py:720` | β=(0.9, 0.95), wd 0.1 |
| cosine/WD schedule | `train_v5.py` | 5% warmup, 20% decay fraction |
| GRPO | considered, **not implemented** | blocked: no sampler for the GDN/GGGA blocks, and at p=0.95 with K=8 roughly two thirds of groups are zero-variance. See `docs/archive/audits/audit-rl.md` |

---

## 9. What has not been cross-checked, and should be

An honest list, because a provenance document that only lists successes is not useful:

1. **SenseNova-Loop-9B** — cited, never transcribed. The loop's gating and pass structure have
   not been compared against it.
2. **GLM-5.4's exact gating formulation** — we took "per-token gates instead of per-pass
   scalars"; whether our gate is the same function of the hidden state as theirs has not been
   checked against their code.
3. **Inkling's low-rank gate** — deliberately not adopted, never tested. It is a candidate
   difference if the loop behaves unlike the reference.
4. **fla kernel version behaviour** — we pin `>=0.6` and have 0.6.0 installed; no check has been
   made that the GDN recurrence matches the paper's equations rather than the library's
   approximation.
5. **The `docs/archive/specs/hnet-2stage.md` transcription itself** — it was written from a clone at
   `/tmp/hnetref`, which is not in the repository and may not still exist. The transcription is
   the source of record here, not the upstream file.
6. **The "GGGA" 3:1 ratio** — ours, not a reference value. No ablation in this repo compares it
   against 1:1 or 7:1.
7. **The per-stage LR multipliers are applied cumulatively, not directly.** `lr_multiplier_for`
   multiplies `lr_multipliers[0..stage]`, so `(3.0, 1.7, 0.9)` becomes 3.0× for stage 0, **5.1×**
   for stage 1 and **4.59×** for the inner net and byte head. An external reviewer reports that
   arXiv:2507.07955 Appendix C applies each λ directly to the base rate, with outer stages
   highest (their example: 2.0, 1.5, 1.0) — which would invert our ordering. They checked the
   paper's HTML but not the goombalab configs.

   **Resolved 2026-12-01**: verified directly against the paper's Appendix C — "we employ
   modulated learning rates for each stage by multiplying a scalar λ^s to the base learning
   rate ... e.g. λ^0 = 2.0, λ^1 = 1.5, λ^2 = 1.0". The superscript is a stage label, not an
   exponent. `lr_multiplier_for` now returns the stage's own entry; the compounding is gone and
   `verify_paper_equations.py` checks it. **Every run before 2026-12-01 trained with the inner
   net at ~4.6× base and the outer stack at 3.0×.**

If you are auditing, items 1, 2, 4 and 7 are the ones where a borrowed component could differ
from its source without anyone here noticing.