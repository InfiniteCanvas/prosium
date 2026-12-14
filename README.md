# prosium

Byte-level dynamic-chunking and looped-depth language model experiments (`H-NeNeNet`), targeting creative prose and roleplay under 1B parameters on a single **ASUS Ascent GX10** (GB10, `121.6 GiB` unified memory, `273 GB/s`).

---

## Current State (`2026-12-13` — `v16` Complete, `v17` Calibrated at `229.42M` / `51.34M` Active)

- **Environment:** Host CUDA runs natively (`torch 2.15.0+cu132`, capability `(12, 1)`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). Run Python **exclusively** via `uv run --no-sync python ...` (`export PATH="$HOME/.local/bin:$PATH"`).
- **Architecture arc (`v1`–`v17`):**
  - `v1`–`v12` & `flat-pointer` ([`versions/flat-pointer/`](versions/flat-pointer/README.md), [`versions/v12-1stage-loop/`](versions/v12-1stage-loop/README.md)): Solved Stage-0/Stage-1 bypass by dropping Stage 1 (`--n-stages 1`) behind an untied `2+2` Stage-0 local byte codec.
  - `v13`–`v15a-cm` ([`v13`](versions/v13-write-norm-loop/README.md), [`v14`](versions/v14-inner-topology/README.md), [`v15a-cm`](benchmarks/v15a-cm/README.md)): Locked `--inner-write-norm`, `R=4`, `--loop-kv-sharing --loop-local-window 8`, `FlexKV` compilation, and `45/20/20/15` FineWeb/LN-EPUB/Code/Math WSD pretraining.
  - **`v16-72k`** ([`benchmarks/v16/`](benchmarks/v16/README.md), [`docs/findings.md`](docs/findings.md) §33–§40): `66.11M` total (`49.33M` active + `16.78M` causal Stage-0 `ByteEngram`) with hybrid `GatedDeltaNet + Attn(w=16)` Stage 0 trained for `72k` steps (`9.44 GB`, `37.08 h`), beating `v15a-cm-72k` on every domain (`FineWeb 1.1416`, `LN-EPUB 1.1211`, `Code 0.7020`, `Math 1.0189` 64 KB bpb; `15/18` invented re-emission). Fast batch-1 decode hits **`561–1,153 B/s`** via compiled static CUDA graphs ([`incremental_graph.py`](experiments/train/incremental_graph.py)), and Stage-4 post-training (`60`-step conservative on-policy DPO `+0.500` blind `qwen4-max` coherence + 3-teacher Mini-MOPD, [`benchmarks/v16-mopd/`](benchmarks/v16-mopd/README.md)) consolidated RPG (`78.3%`), Ambient (`57.3%` gold greedy), and prose retention (`1.1650` FW / `1.1451` EPUB) into one checkpoint.
  - **`v17` M4-Yoink Scale-Up (ready for launch):** Adds `--zero-centered-norm --qk-norm --qk-norm-wd`, `per_pass` 16-expert `FineGrainedMoEFFN` (`top_k=2`, `torch._grouped_mm`), `1.05M`-entry `ByteEngram`, and progressive `2K → 8K` Dense context extension (`229.42M` total = `51.34M` active + `33.57M` Engram LUT + `165.15M` routed MoE). Multi-domain `500`-step calibration (`v17-cal-lr3e4-b5e3`, `--moe-bias-lr 5e-3`) beat `v16-cal` across all four domains (**`1.8945 / 1.8955 / 1.9401 / 2.4056`** 64 KB bpb at `43.1 GB` GPU / `56.72 GiB` RAM, `0` NaNs) and is locked in [`docs/todo/v17-scaleup-spec.md`](docs/todo/v17-scaleup-spec.md).

---

## Quickstart

```bash
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

uv run --no-sync python experiments/train/verify_paper_equations.py   # 20/20 Eq. 4-10 & App. C checks
uv run --no-sync python experiments/train/hnet_v5.py                  # 1-stage & 2-stage model self-tests
uv run --no-sync python experiments/train/moe.py                      # FineGrainedMoEFFN CPU + BF16 _grouped_mm tests
uv run --no-sync python experiments/train/sparse_msa2.py             # MSA2 block-sparse + lookahead unit tests

# Fast v17 architecture smoke test (Stage-0 GA hybrid + ZeroCenteredRMSNorm + per_pass MoE)
uv run --no-sync python experiments/train/train_v5.py \
  --n-stages 1 --d-outer 256 --d-inner 384 \
  --stage0-pattern GA --stage0-window 16 --mixer-kind gdn --stage0-encoder-layers 2 --stage0-decoder-layers 2 \
  --chunk-rate-weight 0.5 --chunk-rate-stages 0 --ratio-loss-weight 0.03 --stage0-downsample 4.57 \
  --inner-layers 2 --inner-loops 4 --inner-pattern A --inner-gate-init 1.0 --inner-write-norm \
  --zero-centered-norm --qk-norm --qk-norm-wd --moe-experts 16 --moe-top-k 2 --moe-router-mode per_pass --moe-bias-lr 5e-3 \
  --fineweb-bytes 400000000 --gutenberg-bytes 0 --steps 200 --batch-size 8 --abl-bytes 65536 \
  --out /tmp/v17-smoke
```

For full `v17` `0 → 60k → 72k → +2k (8K)` pretraining commands (`~51 h` on GB10), see [`docs/todo/v17-scaleup-spec.md`](docs/todo/v17-scaleup-spec.md). Always check `ps -eo pid,etime,cmd | grep "[p]ython3 experiments"` before starting a GPU job, and run `tools/collect/check_mount.sh` before anything reading or writing `data/`. Read [`AGENTS.md`](AGENTS.md) before changing code or proposing experiments.

---

## Repository Layout

| path | purpose |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | Operating rules, hardware/env constraints, and recorded project lessons |
| [`benchmarks/`](benchmarks/README.md) | Promoted evaluation tables, JSON metrics, and generation panels (`v15a-cm`, `v16`, `v16-mopd`, `v17-*`) |
| [`docs/`](docs/README.md) | Current verified truth (`findings.md` §1–§41, `report-what-works.md`, `provenance.md`, `seeds.md`, `corpus-status.md`) |
| [`docs/todo/`](docs/todo/README.md) | Active specs and open tracks (`v17-scaleup-spec.md`, deferred Review 4 & eval items) |
| [`docs/archive/`](docs/archive/README.md) | Completed goals (`v17-m4-yoink-goal.md`, `v16-*`), audits, Revision 4 snapshot, historical specs, diagrams |
| [`versions/`](versions/README.md) | Active/milestone versions (`flat-pointer/`, `v12-1stage-loop/`, `v13-write-norm-loop/`, `v14-inner-topology/`) and `archive/` (`v1`–`v11`) |
| [`experiments/`](experiments/README.md) | Active training, post-training (`dpo_ambient.py`, `mopd_v16.py`), decode, and probe harness (`train/`) + `archive/` |
| [`tools/`](tools/) | Corpus collection/cleaning (`collect/`), RPG & ambient SFT generators (`sft/`), diagrammer (`viz/`) |
| `data/` | Corpora (`raw/`, `processed/` symlinked to external USB4 drive; `private/` on internal SSD; gitignored) |
