# Evaluation

> **Status (2026-12-04): §1 frozen sample panel & RPG NPC eval harness built; §3–6 prose-scale suite deferred.** `experiments/train/sample_panel.py` (with `experiments/train/prompts/prose_panel.json`) implements §1's frozen multi-register panel with standalone HTML side-by-side output (`--out-html`) and is wired into `train_v5.py` (`--samples-every`). `experiments/train/eval_rpg_barks.py` + `render_rpg_html.py` implement the RPG NPC bark loss, ablation, grounding, diversity, and HTML panel harness (`runs/v13-step3/rpg_eval/`). Note that §4 (Block C entity consolidation) was answered in [`../findings.md`](../findings.md) §5c (in 2-stage H-Net, invented names stay 1 chunk from mention 1; `v12`/`v13` 1-stage runs at subword granularity).

Written before training, on purpose. Every pretraining metric in this project (bpb, loss)
is **indifferent to whether prose is interesting**. A model can improve bpb by becoming
maximally predictable — which selects for exactly the bland prose we are trying to avoid.

So the eval has two jobs:
1. catch the blandness failure mode
2. give a cheap, comparable way to read samples

## The hard admission

**No judge-free metric reliably measures whether prose is good.** The metrics below measure
*variety* and *richness* — necessary, not sufficient conditions. The only honest test is
reading output, which means the eval's real deliverable is **making reading cheap and
comparable**, not declaring victory.

## 1. Frozen sample panel (build this first)

The most useful artifact and the least glamorous.

- Fixed set of ~30 prompts spanning registers: dialogue-only, description-heavy, action,
  interior monologue, continuation from a real paragraph, multi-character scene
- **Fixed seeds and fixed length** per prompt
- Generated from every checkpoint into a timestamped directory
- Side-by-side diff view between two checkpoints

Without this, nothing is comparable and every judgement is vibes against memory.

## 2. Judge-free metrics

Cheap, run on every eval. All detect *collapse*, none detect *dullness*.

| Metric | What it catches | How it's gamed |
| --- | --- | --- |
| **distinct-n** (n=1..3) | lexical collapse | raise temperature |
| **rep-n** | self-repetition | trivially |
| **modal agreement** | see below | — (my favourite) |
| **self-BLEU** | mode collapse across samples | — |
| **output entropy** | low-variance phrasing | — |
| **held-out bpb, prose vs. non-prose** | *ratio* is more informative than either | — |

### Modal agreement (proposed novel metric)

Generate **K=8 continuations** from the same prompt and seed-free sampling. Embed each with
a cheap sentence encoder and measure mean pairwise cosine similarity.

**Boring models produce near-identical samples.** This is a direct, judge-free
operationalisation of "soporific", and unlike distinct-n it is not gamed by temperature
(it measures what the model is *drawn* to, not what it emits at one setting).

Unvalidated — treat as a hypothesis. Validate by checking it separates known-good from
known-bad generations before trusting it.

## 3. Negative evaluation (borrowed from MiniMax)

*"While it's hard to define aligned responses, it is feasible to detect a misaligned one."*

Detectable-without-a-judge failures:
- **Reference confusion**: same scene, wrong speaker attributed → detectable if roles are
  in the prompt
- **Repetition / stagnation**: n-gram overlap across turns
- **Speaking for the user**: generated user-side text when it should have stopped
- **Length drift**: does response length grow monotonically across turns
- **Turn-20 degradation**: quality by turn index — the curve is more informative than the mean

## 4. Entity consolidation benchmark (the roleplay-specific one)

Directly tests the no-fixed-dictionary requirement. Full design in `../archive/specs/architecture-sweep.md`
Block C.

Summary: invented names across a difficulty ladder, measure whether compression /
prediction improves across repeated mentions.

Two extra tests once a base exists:
- **Reference confusion under invented names**: N characters with invented names, ask which
  one did X after 20 turns. Measure accuracy vs. N.
- **Vocabulary robustness**: does a model trained on prose handle `Xzqath`'s possessive,
  plural, and mid-sentence capitalisation without breaking?

## 5. Style fidelity vs. memorisation

For the finetunes on your novels:

- held-out whole novels (see `../archive/specs/data-collection.md` §3)
- **verbatim overlap check**: longest common substring between generations and training text;
  >50 chars is a flag
- style-transfer: generate the same prompt under two finetunes; samples should be
  *distinguishable* — if they are not, the finetune did nothing

## 6. Diversity early-stop (the RL safeguard)

MiniMax's account: RLHF overfit by the second epoch and they caught it with a diversity
metric, not loss. At our scale the window is narrower.

Implement as: every N steps during any finetune or RL, generate the frozen panel, run
distinct-n + modal agreement, and **stop when they fall below a set threshold** regardless
of what loss says.

This is the safeguard for the manual-reinforcement step, so build it before needing it.

## What is not measured here, and why that's fine for now

- human preference (only you can provide it — that's the point of the sample panel)
- coherence over 100 turns (expensive; do it once the base is good)
- actual "is it good" (no substitute for reading)

## Order of work

1. Frozen sample panel + generation script
2. judge-free metric battery (distinct-n, rep-n, modal agreement)
3. long-conversation negative-eval harness
4. entity consolidation benchmark (sweep Block C)
5. memorisation checks for finetunes