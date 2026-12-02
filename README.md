# prosium

Byte-level dynamic-chunking and looped-depth language model experiments (`H-NeNeNet`), targeting creative prose and roleplay under 1B parameters on a single **ASUS Ascent GX10** (GB10, 121.6 GiB unified memory, 273 GB/s).

---

## Current State (2026-12-02 — after v12)

- **Environment:** Host CUDA runs natively (`torch 2.15.0+cu132`, capability `(12, 1)`). Run Python **exclusively** via `uv run python ...` (`export PATH="$HOME/.local/bin:$PATH"`).
- **2-stage H-Net vs 1-stage local codec (`v12`):**
  - Across `v1`–`v9`, Stage 0's residual byte path and Stage 1's 9 GDN layers absorbed sequence computation, leaving the inner loop bypassed or idle.
  - `flat-pointer` ([versions/flat-pointer/](versions/flat-pointer/README.md)) proved on **5 seeds** (200k steps) that when the loop is the sole unbypassable trunk, passes buy sequential depth (`0.167–0.199` at `R=1` vs `0.993–1.000` at `R >= 2` for `k=1`).
  - `v12` ([versions/v12-1stage-loop/](versions/v12-1stage-loop/README.md)) removed Stage 1 (`--n-stages 1`) and put a shallow global-attention looped core directly behind `v10-a`'s `2+2` `window=16` Stage-0 local byte codec with an **untied** Eq. 4 router (`router_tie_outer=False`). At 21–22M params on 400 MB FineWeb (5k steps), **T9 Item 3 is cleared decisively**: `gate_zero = −1.158..−1.766` nats and `resample = −0.098..−0.265` nats (all well below the `5.5452` uniform floor), beating 50M `v10-a` (`1.6376–1.7045` vs `1.7509` bpb).
- **Open architectural focus:** Eliminating the `R ∈ 1..6` Pass-1 norm spike (`14.67` vs `1.26`, where `n6 − n1 = −0.00138 ± 0.00035` nats) so extra passes deliver substantial prose capacity gains over `R=1`, plus prose-pretrained chunked retrieval. See [docs/todo/README.md](docs/todo/README.md).

---

## Quickstart

```bash
export PATH="$HOME/.local/bin:$PATH"
uv sync                                                     # verify env against uv.lock
uv run python experiments/train/verify_paper_equations.py   # 20/20 Eq. 4-10 & App. C checks
uv run python experiments/train/hnet_v5.py                  # 1-stage & 2-stage model self-tests

# 1-stage local codec + shallow inner core (v12 baseline)
uv run python experiments/train/train_v5.py \
  --n-stages 1 --d-outer 160 --d-inner 960 \
  --stage0-pattern A --stage0-window 16 --stage0-encoder-layers 2 --stage0-decoder-layers 2 \
  --chunk-rate-weight 0.5 --chunk-rate-stages 0 --stage0-downsample 4.57 \
  --inner-layers 2 --inner-loops 6 --random-passes 1,6 --inner-pattern A \
  --inner-gate-init 1.0 --inner-pre-blocks 0 --inner-post-blocks 0 \
  --fineweb-bytes 400000000 --gutenberg-bytes 0 --steps 5000 --abl-bytes 65536 \
  --out /tmp/v12-smoke
```

Always check `ps -eo pid,etime,cmd | grep "[p]ython3 experiments"` before starting a GPU job, and run `tools/collect/check_mount.sh` before anything that writes under `data/`. Read [`AGENTS.md`](AGENTS.md) before changing code or proposing experiments.

---

## Repository Layout

| path | purpose |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | Operating rules, hardware/env constraints, and recorded project lessons |
| [`docs/`](docs/README.md) | Current verified truth (`findings.md`, `provenance.md`, `seeds.md`, `corpus-status.md`) |
| [`docs/todo/`](docs/todo/README.md) | Prioritized open experiments, remaining Review 4 items, and deferred tracks |
| [`docs/archive/`](docs/archive/README.md) | Superseded goals, audits, Revision 4 snapshot, historical specs, diagrams, probe JSONs |
| [`versions/`](versions/README.md) | Active/milestone versions (`v12-1stage-loop/`, `flat-pointer/`) and `archive/` (`v1`–`v11`) |
| [`experiments/`](experiments/README.md) | Active training/probe harness (`train/`) and retired scripts/launchers (`archive/`) |
| [`tools/`](tools/) | Corpus collection/cleaning (`collect/`), RPG SFT generator (`sft/`), diagrammer (`viz/`) |
| `data/` | Corpora (`raw/`, `processed/` symlinked to external USB4 drive; `private/` on internal SSD; gitignored) |
