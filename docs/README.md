# docs index

- `findings.md` — verified facts with sources. Start here.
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