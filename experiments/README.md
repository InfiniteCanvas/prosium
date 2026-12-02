# Experiments

All active training, model, data, verification, and probe code lives together in [`train/`](train/) because scripts rely on sibling imports from the repository root (`uv run python experiments/train/<script>.py`). Completed one-off probes, pre-v5 trainers, and historical shell launchers live in [`archive/`](archive/).

---

## Active Harness (`experiments/train/`)

### Core Model & Mixers
- [`hnet_v5.py`](train/hnet_v5.py) — Active model `HNetV5ByteLM` (`--n-stages 1|2`, `InnerLoopedNet`, `Stage`, `Router`, `--inner-proj`, `--inner-state-norm`), plus built-in 1-stage & 2-stage self-test (`uv run python experiments/train/hnet_v5.py`).
- [`hnet.py`](train/hnet.py) — Reference-faithful Eq. 4–10 1-stage dynamic chunking (`Router`, `chunk_fast`, `dechunk`).
- [`hnet2.py`](train/hnet2.py), [`model.py`](train/model.py) — Shared stage/transformer/rope helpers still imported by active modules.
- [`mixers.py`](train/mixers.py), [`attention.py`](train/attention.py), [`attention_flex.py`](train/attention_flex.py) — GDN/GLA wrappers (`fla`), causal windowed attention, and `flex_attention`.
- [`incremental_v5.py`](train/incremental_v5.py) — Incremental KV-cached decoder for attention-only `HNetV5ByteLM`.

### Active Trainers & Task Runners
- [`train_v5.py`](train/train_v5.py) — Main trainer supporting `--n-stages 1|2`, `--random-passes`, ablations, and `config.json`/`log.jsonl` archiving.
- [`chunked_pointer.py`](train/chunked_pointer.py) — v12 Step 1 synthetic multi-byte entity pointer chasing harness.
- [`flat_pointer.py`](train/flat_pointer.py) — Unbypassable flat looped baseline (`versions/flat-pointer/`).
- [`ladder.py`](train/ladder.py), [`curriculum.py`](train/curriculum.py), [`prog_curriculum.py`](train/prog_curriculum.py), [`extend_passes.py`](train/extend_passes.py) — Mastery ladder, curriculum, and exact R=1→R=N checkpoint extension utilities.

### Data & Verification
- [`data_v5.py`](train/data_v5.py), [`build_v5_corpus.py`](train/build_v5_corpus.py) — FineWeb-Edu + Gutenberg stream/mmap loader (with `/media/chaana/Data` → `/media/chaana/Data1` read fallback) and cache builder.
- [`synth_math.py`](train/synth_math.py), [`synth_prog.py`](train/synth_prog.py), [`probe_cot_pair.py`](train/probe_cot_pair.py) — Synthetic task generators with frozen `GATE_SPLIT_SEED = 778899`.
- [`verify_paper_equations.py`](train/verify_paper_equations.py) — 20/20 equation verification against arXiv:2507.07955.
- [`verify_synth_math.py`](train/verify_synth_math.py) — Independent SymPy verifier for `synth_math.py`.

### Active Probes & Status Tools
- [`probe_abl.py`](train/probe_abl.py) — Standard 64 KB buffer paired ablation + SEM + pass-curve instrument (`abl`, `compute`, `gate_zero`, `resample`).
- [`probes_v5.py`](train/probes_v5.py) — Entity split & 500-byte recall probes (`name_split`, `recall_500`).
- [`probe_boundary_timing.py`](train/probe_boundary_timing.py), [`probe_hierarchy_ablation.py`](train/probe_hierarchy_ablation.py), [`probe_next_head.py`](train/probe_next_head.py), [`probe_router_swap.py`](train/probe_router_swap.py) — Review 4 diagnostic probes.
- [`diagnose_inner.py`](train/diagnose_inner.py), [`run_status.py`](train/run_status.py), [`summarize_flat_pointer_ext.py`](train/summarize_flat_pointer_ext.py) — Gradient share, training status, and 5-seed flat-pointer summary.

---

## Archive (`experiments/archive/`)

See [`archive/README.md`](archive/README.md). Archived scripts were moved out of `experiments/train/` to keep the active workspace clean; if you ever need to run one that imports sibling helpers (e.g., `hnet_v5`), pass `PYTHONPATH=experiments/train`:

```bash
export PATH="$HOME/.local/bin:$PATH"
PYTHONPATH=experiments/train:experiments/archive/legacy uv run python experiments/archive/probes/probe_router.py --help
```
