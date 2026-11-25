# prosium v4 — image input

Status: **plan, not started.** Written 2026-11-25 while the v3 text model finished training.
Every number below is measured; the method is stated with it.

## The decision in one paragraph

Add image input with a **frozen pretrained vision tower** feeding **our** byte-level 2-stage
H-Net through a **learned connector that replaces fixed pixel-shuffle with our dynamic
chunker**. Do not train a vision tower from scratch. The hypothesis worth testing is not
"can we build CLIP" — it is *"does learned, content-adaptive chunking beat fixed
pixel-shuffle on image tokens?"*, and that needs only the router and the LM to be trained.

## 1. "Can we use any VL model backbone?" — partly

| question | answer | evidence |
| --- | --- | --- |
| does a pretrained vision **encoder** run here? | **yes** | SigLIP2-so400m, 428.8M params, loaded from the hub, ran on aarch64 + sm_121a, 144 ms/image fp32 |
| does a **full VLM** run here? | **untested** | configs load for SmolVLM-256M, SmolVLM2, Qwen2-VL, Qwen2.5-VL; PaliGemma and Chameleon are gated; moondream needs custom code |
| can a tower feed **our** LM? | **yes, by construction** | the tower emits `[1024, 1152]` patch vectors; a connector maps them into the LM's `d_outer` |

The important distinction: a VL model is **tower + connector + LM**. We want the first two
and to keep our own LM, because the whole point of this project is a byte-level LM with a
jointly-trained chunker. Swapping in a VLM's language model would discard that.

**Backbone choice (recommended): SigLIP2-so400m-patch16-512.** It is the tower SmolVLM-256M
uses, it is ungated, it ran here, and its 1024-patch grid is a clean input for a chunker.
SmolVLM-256M is the right *reference* for scale: a 428M tower feeding a 256M LM. The tower
being larger than the LM is normal and is fine — it is frozen, so it costs no training
compute and its weights are read once per image, not per token.

## 2. Why not train our own vision pipeline

| | pretrained tower | from scratch |
| --- | --- | --- |
| params | 428.8M, frozen, free | must fit the 80–150M budget |
| data | 4B image-text pairs, already paid for | **we have no images** |
| tests | "does chunking help on image tokens?" | "can we build CLIP?" |

The second question is a different project, and we cannot answer it without an image
corpus we do not have. The first is answerable with the GPU we have.

## 3. What the measurement says about chunking images

The user's hypothesis: *"images might benefit even more from dynamic encoding, since we can
chunk regions of pixels."* Tested on a frozen tower by asking how much patch-feature energy
a partition explains (**unexplained energy**: 1.0 = no compression, 0.0 = perfect):

| partition | groups | unexplained |
| --- | --- | --- |
| global mean | 1 | 0.604 |
| random | 128 | 0.530 |
| spatial blocks, 128 px | 16 | 0.531 |
| spatial blocks, 64 px | 64 | 0.449 |
| **spatial blocks, 32 px** | **256** | **0.281** |
| sky vs rest (a semantic region) | 2 | 0.570 |

**The hypothesis is right about *where* the gain is and wrong about *what kind*.**

- Spatial locality is real and strong: 16 spatial blocks match 128 random groups.
- But the gain is at the **neighbourhood** scale (~32 px), not the **semantic region** scale.
  Sky-vs-rest barely beats the global mean. A contrast-trained tower is *invariant* to
  exactly the local variation a chunker exploits.
- So expect **content-adaptive spatial pooling**, not object segmentation. That is still a
  1024 → ~64 reduction (16×) — the same ratio fixed pixel-shuffle gets, but adaptive.

**Caveat:** one synthetic image, final-layer features only. A tiny router trained on the
patch sequence is the real test and has not been run.

## 4. Architecture

```
image ──► SigLIP2 tower (FROZEN, 428.8M) ──► [1024, 1152] patches
                                                 │
                 ┌───────────────────────────────┴──────────────────────────┐
                 │  OPTION A (control): pixel-shuffle 4x4 + MLP  → 64 tokens │  (SmolVLM's design)
                 │  OPTION B (ours):     router → chunk   → N tokens          │  (N learned)
                 └───────────────────────────────┬──────────────────────────┘
                                                 ▼
                                   project to d_outer (256)
                                                 │
bytes ──► stage 0 ──► stage 1 ──► looped inner ──┤  (image tokens are injected
                                                 │   into the byte stream at the
                                                 ▼   position of an <image> marker)
                                              256-way head
```

Key properties:

- **The text model is unchanged.** Image tokens enter the byte stream as extra positions
  at the `<image>` marker, the same way SmolVLM does it. The 2-stage H-Net, the looped
  inner net, the routers — all stay exactly as they are. This keeps the v3 model loadable
  as the initialisation, so v4 is a *continued* training, not a from-scratch one.
- **Image tokens are never byte-predicted.** The loss is masked on them. Bytes around an
  image are predicted; the image positions are pure context.
- **The router is shared with text.** Option B uses the *same* `Router` module the byte
  stream uses. That is the actual experiment: one chunker, two modalities, trained jointly.

## 5. The experiment, with its control built in

This is what makes v4 a measurement rather than a feature.

| arm | connector | what it isolates |
| --- | --- | --- |
| **A** | fixed pixel-shuffle 4×4 + MLP → 64 tokens | the standard design (SmolVLM's) |
| **B** | our router → N learned chunks | adaptive pooling |
| **C** | no compression: all 1024 patches | upper bound on information, at 16× the cost |

Same tower, same LM init (v3), same data, same steps. Decision rule, committed in advance:

- **B beats A on image-conditioned bpb** → dynamic chunking generalises to images. Report
  the token count it settles on; if it is far from 64, that is itself the finding.
- **B ties A** → the router rediscovers pixel-shuffle. Not a win, but a strong result:
  it means the mechanism transfers and finds the same scale unprompted.
- **B loses to A** → fixed pooling is better for this tower. Report which; do not tune
  B's rate toward A's answer and then claim parity.
- **C beats both** → the compression is lossy for the task; the bottleneck is information,
  not tokens.

## 6. Data — the actual blocker

**We have no images.** Everything else is cheap; this is the expensive part.

| need | size | notes |
| --- | --- | --- |
| image–caption pairs | ~1–3 M | enough for a connector + router at this scale |
| interleaved (text + images in prose) | ~100 k docs | the roleplay case: an image *mid-passage* |

The project's data rules still apply (AGENTS.md): no copyrighted scraping, no training on
eval sets, private corpora stay in `data/private/`.

**Verified on the hub 2026-11-25** (checked with `huggingface_hub`, not from memory):

| dataset | license | notes |
| --- | --- | --- |
| `mlfoundations/datacomp_small` | cc-by-4.0 | ~12 M pairs; the right scale to start |
| `silk-road/MMC4-130k-image-english` | odc-by | **interleaved** documents with images — the roleplay case |
| `HuggingFaceM4/OBELICS` | cc-by-4.0 | 141 M interleaved web documents; large |
| `pixparse/cc12m-wds` | other (CC) | 12 M pairs, webdataset format |

**Correction:** the first draft of this plan cited "DCDC / CommonPool (SaFMIR-style)" and
"DataComp (12M)". Neither DCDC nor a SaFMIR dataset exists on the hub under those names —
I wrote them from memory and they were wrong. The table above is what a direct lookup
returns. DataComp does exist, under `mlfoundations/datacomp_*`, with `datacomp_small`
(~12 M) the right entry point.

The light novels on the disconnected drive are **text only** — they do not help here.

## 7. Compute budget

| item | cost | notes |
| --- | --- | --- |
| tower encoding | 144 ms/image fp32 | **once per image**, cacheable to disk; bf16 will be ~2× faster |
| connector + router training | ~1 GPU-h per 1 M images at 64 tokens | estimated, not measured |
| LM continued training | same per-byte cost as v3 | image tokens are a small fraction of positions |

Encoding is the bottleneck and it is **precompute, not training** — encode once, store the
`[1024, 1152]` features, reuse forever. At 144 ms/image, 1 M images is **40 GPU-hours**.
That is the number to plan around, and the reason to start with ~100 k images.

## 8. Order of work

1. **Pick and download ~100 k image–caption pairs.** Needs a decision; the only real
   gate in this plan. Recommended: `mlfoundations/datacomp_small` for captions (cc-by-4.0)
   plus `silk-road/MMC4-130k-image-english` for interleaved (odc-by) — both open, both
   verified to exist, and 130 k is the right size for a first pass.
2. **Precompute tower features** for them (≈4 GPU-h at 144 ms).
3. **Build the connector + `<image>` injection**, train arm A (pixel-shuffle) first as the
   control. Text-only bpb must not regress — that is the first thing to check.
4. **Train arm B** with the shared router, same budget.
5. **Run the decision rule in §5.** Report whichever way it goes.
6. Only then consider interleaved data, more images, or unfreezing the last tower block.

## 9. What this plan deliberately does not do

- Does not train a vision tower (§2).
- Does not swap in a VLM's language model (§1).
- Does not claim images benefit "even more" from dynamic encoding. The measurement says
  they benefit *differently* — at the neighbourhood scale, not the region scale (§3).
- Does not assume any full VLM runs on this box; only the encoder is verified.


---

## 10. Encoder design: separate outer stages, shared inner net

**Decision (2026-11-25, user direction):** stop probing, train it in v4 and see. The
standalone-router probe was retired — it was turning into the small-scale tuning that does
not transfer (`AGENTS.md`, "Smoke tests"), and it could not answer the question anyway
because a router trained in isolation never sees the task.

### Why the text encoder cannot simply be reused on patches

The text pipeline's outer stages are **1D windowed attention over a sequence**. A 32×32
patch grid flattened row-major breaks that:

- a window of 256 positions spans **8 rows**, so a patch sees its row-neighbours on either
  side and **nothing above or below**;
- patches 31 and 32 are sequence-adjacent but at opposite ends of a row.

That is a broken receptive field, and it is structural, not a tuning issue. The §3
measurement says image compressibility is **spatial-local** — exactly what a 1D window
cannot represent.

### The design

| stage | text | vision | shared? |
| --- | --- | --- | --- |
| stage 0 | 1D windowed, d=256, byte RoPE | **2D windowed**, d=256, (row, col) RoPE | **separate** |
| stage 1 | 1D windowed, d=384 | **2D windowed**, d=384, (row, col) RoPE | **separate** |
| inner looped net | global, d=768, 8 blocks × R=2 | same | **shared** |
| routers | 1D cosine over sequence neighbours | **2D cosine over the 4 spatial neighbours** | separate |

**Rationale, from what is already measured:**

- The outer stages are the **cheap, narrow** ones (d=256/384). They are where
  modality-specific structure belongs: bytes need word boundaries, patches need spatial
  ones. Making them separate costs ~6M params on a 75M model.
- The inner net holds **most of the parameters** and does the cross-position reasoning.
  Sharing it is what puts image and text representations in one space — the property that
  makes "describe this image in prose" work at all.
- The **routers** must be separate for the same reason the stages are: the text router's
  only input is `cos(q(h_{t-1}), k(h_t))`, sequence adjacency. A vision router needs the
  four spatial neighbours. Same mechanism, different adjacency.

### 2D windowing — the one new piece of machinery

A 2D windowed attention with window W attends to the (2W+1)² patch neighbourhood. Two
implementation notes:

- **RoPE must be factorised** into (row, col) rotations, not applied to the flattened index,
  or relative position is wrong across row boundaries.
- **The inner net stays 1D.** After stage-1 chunking the sequence is ~48 compressed tokens
  for a 1024-byte text block, and ~64 for an image. By then the tokens are semantic, not
  spatial, and the global attention over them is what we want. Only the outer stages need 2D.

### What the experiment isolates

| arm | vision outer stages | isolates |
| --- | --- | --- |
| **A** | fixed pixel-shuffle connector → text stages | the standard design |
| **B** | separate 2D outer stages, shared inner | modality-specific chunking |

Both arms share the frozen SigLIP2 tower and the v3 text init. The decision rule from §5
stands: report whichever wins, and if B's learned token count is far from pixel-shuffle's
64, that is itself the finding.

### Revised order of work

1. Download ~100 k captions + the 130 k interleaved set (§6, verified sources).
2. Precompute SigLIP2 patch features (~4 GPU-h per 100 k images at 144 ms).
3. Build 2D-windowed attention with factorised RoPE, with a test that it is **exact** against
   a full 2D attention (the same discipline that found the dechunk bugs).
4. Build the `<image>` injection; train arm A first as the control and confirm text bpb
   does not regress.
5. Train arm B. Run the decision rule.

---

## 11. `WindowedAttention2D`: built, and the test that almost misjudged it

`experiments/train/attention.py::WindowedAttention2D` — a (2W+1)² window over the patch
grid with factorised (row, col) RoPE. Two checks:

| check | result |
| --- | --- |
| window covering the whole grid ≡ global attention | max diff **0.00e+00** |
| same (dr, dc) at 100 absolute positions, content fixed | spread **8.3e-07** |
| (2,3) vs (3,2) vs (5,6) | −1.510 / −1.792 / −3.674 — distinct, as required |
| within-row neighbour (0,1) at col 5→6 vs col 0→1 | identical to 0.00e+00 |

### A test that was wrong twice before it was right

The first two "verifications" reported the rotation **broken** (spread 0.33, then 5.02).
The rotation was fine; the test was not. It compared `q_m · k_n` at two positions with the
same *offset*, using **random q and k at every position** — so the dot product also varied
with the *content*, which differs per position. Relative position only constrains the
rotation, not the content.

The correct test holds the content fixed (the same vector at every position) and varies
only position. Done that way the property holds to 8e-07. Analytically the identity is
`R(m)q · R(n)k = q · R(n−m)k`, which is what the per-pair rotation implements.

Recorded because "the test says broken" is only evidence once the test is known to be
right — the same lesson as the dechunk and consolidation-metric bugs, in the other direction.

## 12. Two variations, one experiment

Yes — but they are **one experiment with a control**, not two products:

| arm | vision outer stages | role |
| --- | --- | --- |
| **A** | fixed pixel-shuffle connector → the *text* stages | the standard design; the control |
| **B** | separate 2D stages, 2D routers, shared inner net | modality-specific chunking |

**Train A first.** It is the cheap arm (a pixel-shuffle + MLP, ~a day) *and* the integration
test: if A regresses text bpb, B would too, and that is better learned on the cheap arm. If
B then cannot beat A, the finding is "fixed pooling is good enough at this scale", which is
a real answer and must be reported as such.

## 13. YaRN: not now, and the reason is specific

YaRN is a **post-hoc** context extension: it rescales RoPE frequencies and adds a
temperature so a model trained at length L keeps working at 10L. That is the right tool
when a trained model must be stretched. We are not in that situation, and the two halves
of our model have different context problems.

**The windowed byte-level stages do not need it.** Their RoPE depends only on relative
distance, so extending the cache is *exact* — verified bit-identical for the first 900
bytes past the old 1024 cap (`training-harness.md`, "Context extension"). YaRN would add an
approximation where none is needed.

**The inner net is where context binds** — the looped global-attention stage, capped at
1024 **chunk** positions. In bytes that is 22.9 kB on v2 and 119 kB on v3 (measured,
`training-harness.md`), because the cap is in chunks and the two models compress
differently. Options, honestly:

| approach | when it is right | cost |
| --- | --- | --- |
| train at longer blocks | the target length is known | ~4× attention at 4× block |
| YaRN | v3 is already the model of record | free, approximate, **untested on a looped net** |
| nothing | 22–119 kB of context is already available (measured) | 0 |

The open question worth testing: **YaRN has never been validated on a looped inner
network**, where the same weights see the sequence on two passes. Whether per-loop position
scaling stays coherent across passes is unknown, and this project should measure it rather
than assume it.

For the vision plan: no YaRN. The patch grid is 1024 positions, inside the cache. For the
text model: the binding limit is **not** 1024 bytes (that cap is gone) — it is 22–119 kB
at the inner net, which roleplay may not exceed. Extend the training block only if a
measured task needs more; keep YaRN as the cheap fallback, with the looped-net caveat above.
