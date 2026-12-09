# docs index

## Current Reference Docs (Start Here)

- [`report-what-works.md`](report-what-works.md) — synthesis report (`v1`–`v16`, updated 2026-12-09) on why H-Net chunking and looped layers work separately, the six `v1`–`v12` failure modes, and how `v13`–`v16` resolved multi-pass looping (`S0-GDN-Hyb + E1-Stage0 + --inner-write-norm`).
- [`findings.md`](findings.md) — verified measurements and architecture findings (§1–§33, updated 2026-12-09 with `v16` 72k pretraining & pre-SFT NPC sampling).
- [`provenance.md`](provenance.md) — every borrowed component, its source, status (`faithful` / `adapted` / `inspired only` / `not used`), and file location.
- [`seeds.md`](seeds.md) — authoritative seed table, held-out `GATE_SPLIT_SEED = 778899`, and reproducibility notes for every run.
- [`corpus-status.md`](corpus-status.md) — what corpora actually exist on disk, measured byte/doc counts, cleaning & normalisation caveats.

## Open Work & Active Plans

- [`todo/README.md`](todo/README.md) — active `v16` RPG SFT & JSON prompting tracks, next scale-up plans, remaining Review 4 T9 items, and deferred tracks.
- [`todo/eval.md`](todo/eval.md) — prose sample panel & RPG harness built (`sample_panel.py`, `eval_rpg_barks.py`); §3–§6 prose-scale suites deferred.
- [`todo/rpg-npc-sft.md`](todo/rpg-npc-sft.md) & [`todo/rpg-npc-sft-examples.md`](todo/rpg-npc-sft-examples.md) — RPG-NPC SFT dataset contract and samples (paired with `experiments/train/sft_rpg.py` and `eval_rpg_barks.py`).
- [`todo/vision-plan.md`](todo/vision-plan.md) — deferred dynamic-chunking vision connector plan.

## Historical Archive

- [`archive/README.md`](archive/README.md) — index of closed goals (`archive/goals/`), adversarial audits (`archive/audits/`), Revision 4 review snapshot (`archive/review4/`), superseded specs & plans (`archive/specs/`), architecture diagrams (`archive/diagrams/`), and early probe JSONs (`archive/measurements/`).
