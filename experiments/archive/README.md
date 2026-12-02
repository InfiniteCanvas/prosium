# Experiments Archive

Historical code and launchers moved out of `experiments/train/` on 2026-12-02:

- [`legacy/`](legacy/) — Pre-v5 trainers, v4 donor retrofit (`retro*.py`), and standalone `train.py` / `train_hnet*.py` / `generate.py` / `eval_model.py` / `consolidation.py` / `recall_*.py`.
- [`probes/`](probes/) — One-off v1–v9 diagnostic scripts (`probe_act_budget.py`, `probe_cot_benefit.py`, `probe_loop_*`, `search_inner.py`, `tie_router.py`, etc.).
- [`launchers/`](launchers/) — Completed shell launchers (`launch_v5*.sh`, `run_v10*.sh`, `run_v11*.sh`, `run_flat_pointer_ext.sh`, etc.).

None of these are imported by the active modules in `../train/`. To execute an archived script that imports from `../train/`, run from repo root with `PYTHONPATH=experiments/train`.
