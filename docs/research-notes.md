# Research notes

Working summary of the literature read during design. See `findings.md` for the verified
numbers; this file is the *argument* and the open questions.

## H-Nets — dynamic chunking

**Hwang, Wang, Gu (2025), arXiv:2507.07955.** Cartesia blog series *From Tokens to Bytes*
I and II (Oct 2026).

What they show:
- Byte-level 1-stage H-Net beats a BPE Transformer at matched compute/data (1.28× on val bpb).
- 2-stage beats it further; overtakes a strong tokenized Transformer after ~30B bytes.
- Loss-to-loss: H-Net matches the **byte-level ceiling** on downstream transfer (1.61× better
  than BPE at equal val bpb) while keeping BPE-like compute efficiency — "best of both worlds".
- End-to-end matters: H-Net proxy boundaries beat entropy-heuristic boundaries; end-to-end
  beats frozen H-Net boundaries.
- In-context tokenization: unfamiliar words split, then consolidate as they recur. **Qualitative
  sideline, illustrated on made-up words in a figure. Never measured for proper nouns.**

What we must not over-read:
- Multipliers are **compute-optimal-frontier multipliers at 1e18–1e21 FLOPs** on a diverse mix.
  We train ~4 orders of magnitude below that on a narrow corpus. Multipliers compress at scale.
- **1-stage collapses to whitespace boundaries.** Only 2-stage finds multi-word groups.
  Any phrase-level claim needs 2 stages — and 2-stage wants SSM outer layers.
- Cartesia's own note: BPE and H-Nets compress subdomains in opposite directions, so data- and
  compute-matching cannot both be done. The "10× less data" headline is not a clean multiplier.
- The router is `p_t = ½(1 − cos(q_t, k_{t−1}))` — a **local adjacent-difference detector**.
  No notion of entity identity or persistence. "Semantic chunking" describes its output, not
  its mechanism.

## Looped / weight-shared layers

Partly read; the deep pass is outstanding.

Established locally:
- At batch 1 looping is **bytes-neutral**: dense `D` read once ≡ `L` unique read `R` times when
  `D = L·R`. Loops do **not** reduce decode bandwidth at batch 1.
- What loops buy is **depth at equal weight bytes** — more serial steps at constant decode cost.
  That is the correct claim and it is what we are testing.
- Published wins are mostly at fixed **parameters**, not fixed FLOPs. Must FLOP-match.
- Add serial kernel launches; irrelevant here since latency is not a constraint.

Still needs: Geiping et al. arXiv:2502.05171 (recurrent depth) — mechanism details,
stability recipe, `R` curriculum, instability gotchas. Universal Transformers.

## Roleplay / prose quality

**MiniMax, *MiniMax-M2-her* blog.** The most directly useful source on our actual use case.

- Top failure modes are **reference confusion** (mis-attributing dialogue to the wrong
  character) and **physical logic errors** — not world knowledge. They explicitly note that
  strong general reasoning does **not** automatically give role-play fidelity.
- **Entropy degradation from RLHF**: overfits by the second epoch; they early-stop on a
  diversity metric. This is the boring-prose failure mode seen in production, caused by
  post-training, not data composition.
- Performance for most models collapses after **turn 20**; they optimise response length
  for brevity.
- Eval design insight worth stealing: *"while it's hard to define aligned responses, it is
  feasible to detect a misaligned one."* **Negative evaluation.** Much more tractable than
  scoring prose.

**Not covered by any source read so far:** what makes prose *interesting*. bpb is indifferent.
Everything we can measure is a proxy for variety/richness, not quality.

## Open questions ranked by information value

1. **In-context entity consolidation** for invented names — unmeasured anywhere; decides
   whether the byte-level bet pays off for roleplay. → sweep Block C.
2. **Dynamic chunking at ~30–300M** — decides the encoding and the data-efficiency bet.
   → sweep Block B.
3. **Looped vs FLOP-matched dense at ~30–300M** — decides the base architecture.
   → sweep Block A.
4. **A metric that penalises blandness** — decides whether the post-training step can be
   judged at all. → `eval.md` (open).

## Sources

- arXiv:2507.07955 — Dynamic Chunking for End-to-End Hierarchical Sequence Modeling
- https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1
- https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2
- https://www.minimax.io/blog/minimax-m2-her
- https://huggingface.co/datasets/MiniMaxAI/role-play-bench