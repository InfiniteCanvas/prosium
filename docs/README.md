# docs index

- `findings.md` — verified facts with sources. Start here.
  §20–§22 were corrected on 2026-12-01 after review 4: the loop's ceiling in the flat-pointer
  task was a prompt-layout offset (not the loop), v10's parameter counts and the
  `compute`/`gate_zero` verdicts were wrong, and v11 now has a measured noise bar.
- `review4-resume-plan.md` — the working checklist for acting on the Revision 4 external
  review, with a progress log of what has been run and verified.
- `provenance.md` — every component borrowed from a paper/repo, with source, status
  (faithful / adapted / inspired only / not used) and the file it lives in; plus the
  list of borrowings that have **not** been cross-checked.
- `external-review.md` — self-contained architecture + training description for an
  outside reviewer, including where we might be fooling ourselves.
- `design.md` — arguments and constraints built on the findings.
- `research-notes.md` — literature summary, ranked open questions.
- `data-collection.md` — corpus plan. Read before downloading.
- `base-model.md` — provisional base spec.
- `architecture-sweep.md` — the three gating experiments + kill criteria.
- `eval.md` — judge-free prose metrics and the diversity safeguard.
- `v5-audit.md` — audit of the v5 specs and from-scratch plan (2026-11-27). **Neither
  checks out as written; read this before launching anything v5.** Raw sub-audit reports
  are in `runs/audit/` (gitignored).
- `v5-train-plan.md` — the current model **H-NeNeNet** (from-scratch H-Net, dynamic
  2-stage chunking + looped inner layers), entity-aware. Read this before changing the v5 model.
- `v5-from-scratch-architecture.svg` — diagram of the implemented 500.8M architecture.