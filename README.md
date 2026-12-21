# prosium

Byte-level dynamic-chunking and looped-depth language model experiments (`H-NeNeNet`), targeting creative prose and roleplay under 1B parameters on a single **ASUS Ascent GX10** (GB10, `121.6 GiB` unified memory, `273 GB/s`).

---

## Current State (`2026-12-21` — `v17` Pretraining, `8K` Extension, Fast Decode, Mini-MOPD & `v17-mopd-20k` Complete)

- **Environment:** Host CUDA runs natively (`torch 2.15.0+cu132`, capability `(12, 1)`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). Run Python **exclusively** via `uv run --no-sync python ...` (`export PATH="$HOME/.local/bin:$PATH"`).
- **Architecture arc (`v1`–`v17`):**
  - `v1`–`v12` & `flat-pointer` ([`versions/flat-pointer/`](versions/flat-pointer/README.md), [`versions/v12-1stage-loop/`](versions/v12-1stage-loop/README.md)): Solved Stage-0/Stage-1 bypass by dropping Stage 1 (`--n-stages 1`) behind an untied `2+2` Stage-0 local byte codec.
  - `v13`–`v15a-cm` ([`v13`](versions/v13-write-norm-loop/README.md), [`v14`](versions/v14-inner-topology/README.md), [`v15a-cm`](benchmarks/v15a-cm/README.md)): Locked `--inner-write-norm`, `R=4`, `--loop-kv-sharing --loop-local-window 8`, `FlexKV` compilation, and `45/20/20/15` FineWeb/LN-EPUB/Code/Math WSD pretraining.
  - `v16-72k` ([`benchmarks/v16/`](benchmarks/v16/README.md), [`benchmarks/v16-mopd/`](benchmarks/v16-mopd/README.md)): `66.11M` (`49.33M` active + `16.78M` `ByteEngram`) hybrid `GatedDeltaNet + Attn(w=16)` Stage 0 (`72k` steps: `1.1416` FW / `1.1211` EPUB / `0.7020` Code / `1.0189` Math bpb; `561–1,153 B/s` decode; `v16-mopd`: `78.3%` RPG / `57.3%` Ambient).
  - **`v17` M4-Yoink (`229.42M` total = `51.34M` active + `33.57M` `1M`-vocab `ByteEngram` + `165.15M` `per_pass` 16-expert MoE, `ZeroCenteredRMSNorm`, `QK-Norm WD`):**
    - **Pretraining & `8K` extension ([`benchmarks/v17/`](benchmarks/v17/README.md), [`docs/findings.md`](docs/findings.md) §43):** `72k` WSD (`60k` + `12k` cooldown with damped `--moe-bias-lr 1e-3 → 5e-4`, `0/20` dead slots) beat `v16-72k` on every `64 KB` domain (**`1.1127` FineWeb**, **`1.0867` LN-EPUB**, **`1.1539` Gutenberg**, **`0.6387` Code**, **`0.9645` Math** bpb). Progressive `+2k` `2K → 8K` extension (`v17-8k`) improved `4K..8K` to **`1.0317` bpb** and lifted entity recall to **`94.3% / 92.1% / 82.1% / 73.6% / 44.2%`** across `200..4000 B`.
    - **Fast MoE decode & unified post-training ([`benchmarks/v17-mopd/`](benchmarks/v17-mopd/README.md), [`v17-mopd-20k`](benchmarks/v17-mopd-20k/README.md), [`docs/findings.md`](docs/findings.md) §44–§45):** [`StaticV16Decoder`](experiments/train/incremental_graph.py) (`compile_inner_cudagraph`) reaches **`405.41–480.29 B/s` (`90–107 tok/s`, `17.9–21.2×` over uncached)** with `64/64` exact FP32 parity ([`decoder_bench.json`](benchmarks/v17/decoder_bench.json)). `v17-sft-rpg` (`90.56% / 90.74%` strict), conservative on-policy Ambient DPO (`+0.4091` blind `qwen4-max` coherence, `23W/12T/9L`), and `2,400`-step 3-teacher Mini-MOPD consolidated **`87.96%` RPG strict**, **`66.86%` Ambient eval sampled**, and **`1.1306` FW / `1.1056` EPUB / `1.2021` Gutenberg** bpb (`v17-mopd`). Re-running post-training with a 7-teacher `19.8k`-scene (`51,649`-row) SFT corpus + `364`-pair DPO (`v17-mopd-20k`) cut Ambient `eval_gold` SFT NLL by `−0.0972` bpb (`1.2863 → 1.1891`), lifted blind judge coherence to **`1.8864`** (`30W/3T/11L`), eliminated `"Twenty-one"` price priors, and reached **`89.63% / 89.44%` RPG strict** ([samples](benchmarks/samples/v17-mopd-20k/custom_npc_archaic_haggling.md)).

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

For the executed `v17` `0 → 60k → 72k → +2k (8K)` pretraining and post-training specification, see [`docs/archive/specs/v17-scaleup-spec.md`](docs/archive/specs/v17-scaleup-spec.md). Always check `ps -eo pid,etime,cmd | grep "[p]ython3 experiments"` before starting a GPU job, and run `tools/collect/check_mount.sh` before anything reading or writing `data/`. Read [`AGENTS.md`](AGENTS.md) before changing code or proposing experiments.

---

## Repository Layout

| path | purpose |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | Operating rules, hardware/env constraints, and recorded project lessons |
| [`benchmarks/`](benchmarks/README.md) | Promoted evaluation tables, JSON metrics, and generation panels (`v15a-cm`, `v16`, `v17`, `v17-mopd`, `v17-mopd-20k`) |
| [`docs/`](docs/README.md) | Current verified truth (`findings.md` §1–§46, `report-what-works.md`, `provenance.md`, `seeds.md`, `corpus-status.md`) |
| [`docs/todo/`](docs/todo/README.md) | Active tracks and deferred Review 4 / eval items |
| [`docs/archive/`](docs/archive/README.md) | Completed goals & archived specs (`v17-scaleup-spec.md`, `v17-m4-yoink-goal.md`, `v16-*`), audits, Revision 4 snapshot |
| [`versions/`](versions/README.md) | Active/milestone versions (`flat-pointer/`, `v12-1stage-loop/`, `v13-write-norm-loop/`, `v14-inner-topology/`) and `archive/` (`v1`–`v11`) |
| [`experiments/`](experiments/README.md) | Active training, post-training (`dpo_ambient.py`, `mopd_v16.py`), decode, and probe harness (`train/`) + `archive/` |
| [`tools/`](tools/) | Corpus collection/cleaning (`collect/`), RPG & ambient SFT generators (`sft/`), diagrammer (`viz/`) |
| `data/` | Corpora (`raw/`, `processed/` symlinked to external USB4 drive; `private/` on internal SSD; gitignored) |
