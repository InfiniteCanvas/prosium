# Evaluation

> **Status:** §1 frozen sample panel (`sample_panel.py` + `prompts/prose_panel.json`) & RPG NPC harness (`eval_rpg_barks.py`, `render_rpg_html.py`) are built; §4 Block C entity consolidation was answered in [`../findings.md`](../findings.md) §5c (2-stage keeps novel names in 1 chunk from mention 1); §2–§3/§5–§6 prose-scale suites remain deferred (`docs/todo/README.md`).

Because pretraining `bpb` rewards safe/bland predictability, evaluation splits into two jobs: catching collapse cheaply and making human reading comparable. Judge-free metrics catch collapse, never quality.

## 1. Frozen Sample Panel (`sample_panel.py`, built)

Fixed multi-register prompts (dialogue, description, action, interior monologue, continuation, multi-character) evaluated with fixed seeds/lengths and side-by-side HTML diffs (`--out-html`, wired into `train_v5.py --samples-every`).

## 2. Judge-Free Collapse Metrics (deferred for full prose suite)

| Metric | Catches | Caveat |
| --- | --- | --- |
| `distinct-n` (n=1..3), word entropy | Lexical collapse | Trivially gamed by temperature |
| `rep-n`, `self-BLEU` | Repetition / mode collapse | — |
| Held-out bpb ratio (prose vs non-prose) | Domain specialization | Relative ratio only |
| **Modal agreement** *(unvalidated)* | Soporific / bland outputs | Mean pairwise cosine of embeddings over `K=8` seed-free continuations; verify separation first |

## 3. Multi-Turn Negative Checks & Safeguards (deferred)

- **Multi-turn negatives:** Reference confusion (wrong speaker), turn-to-turn repetition, speaking for user, monotonic length drift, and turn-20 quality curve.
- **Diversity early-stop for RL/DPO:** Poll `distinct-n` / modal agreement alongside loss on the frozen panel and stop if diversity collapses (`findings.md` §40).
- **Finetune memorisation:** Check held-out whole novels (`corpus-status.md`), flag verbatim overlap `> 50` chars, and verify style-transfer separation across finetunes.
- **Deferred Block-C stress tests:** Invented-name reference accuracy over 20 turns (`N` characters) and morphological inflections (`Xzqath`'s / plural / mid-sentence caps).
