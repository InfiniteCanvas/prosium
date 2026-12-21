# prosium

Byte-level dynamic-chunking and looped-depth language model (`H-NeNeNet`) for creative prose and roleplay under 1B params on one **ASUS Ascent GX10** (`GB10`, `121.6 GiB` unified memory, `273 GB/s`).

## Current State (`2026-12-21` — `v17` Pretraining, `8K` Extension, Fast Decode, Mini-MOPD & `v17-mopd-20k` Complete)

- **Environment:** Host CUDA runs natively (`torch 2.15.0+cu132`, `sm_121a`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). Run Python strictly via `uv run --no-sync python ...` (`export PATH="$HOME/.local/bin:$PATH"`).
- **Architecture arc:**
  - `v1`–`v12` & `flat-pointer` ([`versions/flat-pointer/`](versions/flat-pointer/README.md), [`versions/v12-1stage-loop/`](versions/v12-1stage-loop/README.md)): Dropped Stage 1 (`--n-stages 1`) behind an untied `2+2` Stage-0 local codec to put the inner loop on the critical path.
  - `v13`–`v15a-cm` ([`v13`](versions/v13-write-norm-loop/README.md), [`v14`](versions/v14-inner-topology/README.md), [`v15a-cm`](benchmarks/v15a-cm/README.md)): Locked `--inner-write-norm`, `R=4`, `--loop-kv-sharing --loop-local-window 8`, `FlexKV`, and `code+math` WSD pretraining.
  - `v16` (`66.11M` = `49.33M` active + `16.78M` `ByteEngram`, [`benchmarks/v16/`](benchmarks/v16/README.md)): Hybrid `GatedDeltaNet + Attn(w=16)` (`GA`) Stage 0 + `E1-Stage0` (`72k` steps: `1.1416` FW / `1.1211` EPUB / `0.7020` Code / `1.0189` Math bpb; `v16-mopd`: `78.3%` RPG / `57.3%` Ambient).
  - **`v17` (`229.42M` total = `51.34M` active + `33.57M` `1M`-vocab `ByteEngram` + `165.15M` `per_pass` 16-expert MoE, `ZeroCenteredRMSNorm`, `QK-Norm WD`):**
    - Pretraining & `8K` extension ([`benchmarks/v17/`](benchmarks/v17/README.md)): `72k` WSD (`0/20` dead MoE slots) scored `1.1127` FW / `1.0867` EPUB / `1.1539` GB / `0.6387` Code / `0.9645` Math bpb; `+2k` `2K→8K` extension reached `1.0317` bpb (`4K..8K`) and `94.3% / 92.1% / 82.1% / 73.6% / 44.2%` entity recall (`200..4000 B`).
    - Fast MoE decode & post-training ([`v17-mopd`](benchmarks/v17-mopd/README.md), [`v17-mopd-20k`](benchmarks/v17-mopd-20k/README.md)): [`StaticV16Decoder`](experiments/train/incremental.py) hits `405.41–480.29 B/s` (`90–107 tok/s`, `64/64` parity). `v17-mopd` reached `87.96%` RPG / `66.86%` Ambient / `1.1306` FW; expanding to a 7-teacher `19.8k`-scene (`51,649`-row) 1-epoch SFT + `364`-pair DPO (`v17-mopd-20k`) cut `eval_gold` SFT NLL by `−0.0972` bpb (`1.2863 → 1.1891`), lifted blind judge coherence to `1.8864` (`30W/3T/11L`), eliminated `"Twenty-one"` price priors, and reached **`89.63% / 89.44%` RPG strict** ([samples](benchmarks/samples/v17-mopd-20k/custom_npc_archaic_haggling.md)).

## Quickstart

```bash
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

uv run --no-sync python experiments/train/verify.py paper   # 20/20 Eq. 4-10 & App. C checks
uv run --no-sync python experiments/train/verify.py synth-math --n 5
uv run --no-sync python experiments/train/hnet_v5.py         # 1-stage & 2-stage model self-tests
uv run --no-sync python experiments/train/attention.py       # Windowed, Flex, SharedKVMQA & MSA2 tests
uv run --no-sync python experiments/train/moe.py             # FineGrainedMoEFFN CPU + BF16 _grouped_mm tests
uv run --no-sync python experiments/train/incremental.py     # Eager + CUDA-graph decode parity tests

# Fast v17 smoke test (Stage-0 GA hybrid + ZeroCenteredRMSNorm + per_pass MoE)
uv run --no-sync python experiments/train/train_v5.py \
  --n-stages 1 --d-outer 256 --d-inner 384 \
  --stage0-pattern GA --stage0-window 16 --mixer-kind gdn --stage0-encoder-layers 2 --stage0-decoder-layers 2 \
  --chunk-rate-weight 0.5 --chunk-rate-stages 0 --ratio-loss-weight 0.03 --stage0-downsample 4.57 \
  --inner-layers 2 --inner-loops 4 --inner-pattern A --inner-gate-init 1.0 --inner-write-norm \
  --zero-centered-norm --qk-norm --qk-norm-wd --moe-experts 16 --moe-top-k 2 --moe-router-mode per_pass --moe-bias-lr 5e-3 \
  --fineweb-bytes 400000000 --gutenberg-bytes 0 --steps 200 --batch-size 8 --abl-bytes 65536 \
  --out /tmp/v17-smoke
```

See [`AGENTS.md`](AGENTS.md) before changing code or proposing runs, [`docs/archive/specs/v17-scaleup-spec.md`](docs/archive/specs/v17-scaleup-spec.md) for the `v17` pretraining spec, `ps -eo pid,etime,cmd | grep "[p]ython3 experiments"` before GPU launches, and `tools/collect/check_mount.sh` before touching `data/`.

## Repository Layout

| path | purpose |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | Operating rules, hardware/env constraints, and recorded lessons |
| [`benchmarks/`](benchmarks/README.md) | Promoted evaluation tables, JSON metrics, and generation panels |
| [`docs/`](docs/README.md) | Verified truth (`findings.md` §1–§46, `report-what-works.md`, `provenance.md`, `seeds.md`, `corpus-status.md`) |
| [`docs/todo/`](docs/todo/README.md) | Active next tracks and deferred eval/SFT/vision plans |
| [`docs/archive/`](docs/archive/README.md) | Completed goals, audits, Revision 4 snapshot, historical specs |
| [`versions/`](versions/README.md) | Milestone versions (`flat-pointer/`, `v12`–`v14/`) and `archive/` docs (`v1`–`v11`) |
| [`experiments/`](experiments/README.md) | Consolidated training, SFT/DPO/MOPD, decode, eval, and probe CLIs (`train/`) |
| [`tools/`](tools/) | Corpus collection (`collect/corpus.py`), ambient/RPG SFT (`sft/ambient_pipeline.py`), diagrammer (`viz/`) |
| `data/` | Corpora (`raw/`, `processed/` symlinked to USB4 drive; `private/` on SSD; gitignored) |
