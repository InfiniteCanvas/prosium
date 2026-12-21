# AGENTS.md

Operating rules for AI agents in this repo. Cross-references: [`docs/findings.md`](docs/findings.md), [`docs/report-what-works.md`](docs/report-what-works.md), [`docs/provenance.md`](docs/provenance.md), [`docs/seeds.md`](docs/seeds.md).

---

## Python & Environment (`uv` only)

Run Python exclusively via `uv` (`~/.local/bin/uv`, not on `PATH` by default):

```bash
export PATH="$HOME/.local/bin:$PATH"
uv run --no-sync python <script.py>
uv sync          # sync .venv from pyproject.toml + uv.lock
uv add <pkg>     # never pip/conda/pyenv/system python3
```

- **Why:** PyPI's default `aarch64` torch wheel is `cu130`; only `torch 2.15.0+cu132` from `download.pytorch.org` (`pytorch-cu132` index + `unsafe-best-match` in `pyproject.toml`) carries a native `sm_121a` cubin for GB10.
- **`.venv` disk usage:** `uv` hardlinks from the pre-populated `~/.cache/uv` (109 GB); `.venv` (~5.3 GB apparent) shares inodes with the cache, so don't judge disk use with `du -sh .venv`. Do not install `uv` inside `.venv`.

---

## Hardware & Memory Rules (ASUS Ascent GX10 / GB10)

Partner OEM GB10 system (`aarch64`, CUDA Toolkit `>= 13.0`, compute capability `12.1` / `121-real`), **not** an NVIDIA DGX Spark Founders Edition (`findings.md` §1):

- **Memory:** `121.6 GiB` usable unified host+GPU memory (128 decimal GB), not 128 GiB; plan around **~113 GiB** available (`free -g` printing `121` is normal).
- **Host CUDA works natively:** `torch 2.15.0+cu132` reports `cuda_available=True`, capability `(12, 1)`; train directly on the host without Docker. If `nvidia-smi` returns NVML error `999` / CUDA error `304` or `uv` hits cache `EACCES`, check whether the shell is running inside a restricted sandbox (`findings.md` §42).
- **GB10 UMA page-cache CUDA OOM trap (`findings.md` §46):** Heavy disk I/O can leave `>50–100 GiB` in Linux `buff/cache`, starving `torch.cuda.mem_get_info()` (`cuDevicePrimaryCtxRetain` OOM) even when `free -h` shows `>100 GiB` available. Check `free -h` and `torch.cuda.mem_get_info()` and ask the user to flush caches (`sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`).
- **One GPU / memory-resident job at a time:** Training, evals, and model loads share the 113 GiB unified pool (an overlapping 3-model eval alongside a 53 GiB run driver-OOM-killed both). Check before launching:
  ```bash
  ps -eo pid,etime,cmd | grep "[p]ython3 experiments/train"
  ```
  *(Never run un-bracketed `pgrep -f "<pattern>"` — it self-matches the `bash -c` wrapper string and creates false "running" alerts.)*
- **Firmware:** OEM-specific — use ASUS guidance, not NVIDIA DGX Spark Founders Edition updates.

---

## External Drive & Corpora

- `data/raw`, `data/processed`, and `~/.cache/huggingface` are symlinks to `/media/chaana/Data/prosium/` (USB4 NTFS; `data_v5.py` falls back to `/media/chaana/Data1/prosium/data/processed` for reads if udisks2 renames the mountpoint). Check `df -h` before large HuggingFace pulls (`~60 GiB` free as of `2026-12-02` note / check live).
- **Guard before writing under `data/`:** Always run `tools/collect/check_mount.sh` first so writes never land silently on the internal SSD when unmounted.
- **No secrets in `data/processed/`** (NTFS lacks POSIX permissions); private corpora belong in gitignored `data/private/`.
- **Corpus rules (`docs/corpus-status.md`):**
  - Pretraining uses normalised Gutenberg (`data/processed/gutenberg_norm.jsonl`, `14.86 GB`) + FineWeb-Edu (`data/processed/fineweb_edu.jsonl`, `45.97 GB` text — note: unfiltered & un-normalised) / streamed slices (`tools/collect/normalise.py` keeps typography consistent).
  - `data/processed/sft/*.jsonl` carries `"split": "sft_only"` — **SFT only, never pretrain**. `role-play-bench` is eval-only (not downloaded). Do not invent or drop synthetic substitutes into `data/private/novels/in/`.
- **Byte-level budget math:** ~4.5 bytes/BPE-token, so `14.86 GB / 20 B/param = 743M params` in 1 pass; below ~750M params, **training time**, not token count, is the binding constraint. Report **bpb** (uniform floor = `5.5452` nats = `log(256)`), never raw loss alone.

---

## Architecture & Rejected Questions

Target architecture: byte-level dynamic chunking + looped depth (`80–150M+` active params target). Do **not** re-propose settled dead ends (`docs/report-what-works.md`, `docs/findings.md`):

- **Do not benchmark batch-1 decode speed to judge looping:** Looping `L` weights `R` times reads the same weight bytes as dense `D = L·R` params (bytes-neutral at batch 1). The reason for looping is parameter capacity under compute headroom.
- **Do not run FLOP-matched dense-vs-looped sweeps** to "test if looping works" — that premise is accepted (`v13` proved confound-free looping gains on prose; `flat-pointer` proved it on 5 seeds).
- **Q3 ("do invented names consolidate across mentions?") is closed (`findings.md` §5c):** Stage-1 (~37 B/chunk) keeps novel names in 1 chunk from mention 1 (`1.3%` internal split); 1-stage Stage-0 (~4.57 B/chunk) splits ~9 B words/names at subword granularity (`word_stage0=1.0`, `name_stage0=0.946–1.000`).
- **Pre-`v12` bypasses & rejected variants (`findings.md` §13–§39):**
  - 2-stage H-Net (`v1`–`v9`): Stage-0 byte residual starves chunk state (`seed R² = 0.025` linear / `0.001` MLP vs `0.984` byte embed; deleting upper hierarchy loses `0.2%` on `v8`); backward/forward reconstruction (`v7-recon`), byte lookback (`v7-lookback`, `R²=+0.014`), and next-chunk aux (`v10-b`) do not cure it.
  - 2-stage with demoted Stage 0 (`v10-a`, `v11`): Stage 1's GDN stack absorbs `~86–92%`; extra `R=3` gates stall at `1.2%` and tie controls within `0.0020/0.0046` bpb noise.
  - Adaptive halting / ACT (`v5-act`, `v6-scalar-stop`): collapses to `1.00` pass within ~200 steps or sits on a knife edge; if testing ramping later, force max passes with a zero counter increment (not 1).
  - Unnormalized fixed-`R` (`v13` Arm C), `--inner-input-mix` (`v13` Arm E), `--inner-proj --inner-state-norm` (`v12 2B-norm`, `cos_prev=0.99990` attractor), Prelude–Core–Coda (`v14-pcc`), tied Stage-0 router (`router_tie_outer=True`, splits delimiters `ent_split=0.430`), pure recurrent Stage 0 (`S0-GDN`, `S0-M2`), chunk-boundary Engram (`E2-Inner`), 4-branch mHC (`HC4-mHC`), `SharedKVMQAAttention` (`kv_heads=1`), shared MoE router (`2A-moe-shared`), and unfused gathered `MSA2` `<100 KB` are all **controlled rejects**.

### Current Working Stack (`v12` → `v17-mopd-20k`)

| Milestone | Key Spec & Result | Ref |
| --- | --- | --- |
| `flat-pointer` | `0.96M` no-bypass loop, 5 seeds: `acc(k=1)` `0.167–0.199` (`R=1`) → `0.993–1.000` (`R≥2`); `start_at_end` `acc(4,R=4)=0.99`; pass compilation not established (`3/5` seeds) | [`versions/flat-pointer/`](versions/flat-pointer/README.md) |
| `v12` (`--n-stages 1`) | Untied `2+2 w=16` Stage 0 puts inner net on critical path (`21–22M`, `gate_zero −1.766`, `resample −0.265`, beats 50M `v10-a`) | [`versions/v12-1stage-loop/`](versions/v12-1stage-loop/README.md) |
| `v13`–`v15a-cm` | Fixed `R=4`, `--inner-write-norm`, `--loop-kv-sharing --loop-local-window 8`, `pre=0 post=0`, `FlexKV`, `code+math` WSD; `v13` closes `58.6%` of depth gap at `3.77×` fewer params | [`versions/v13-write-norm-loop/`](versions/v13-write-norm-loop/README.md), [`v14`](versions/v14-inner-topology/README.md), [`benchmarks/v15a-cm/`](benchmarks/v15a-cm/README.md) |
| `v16` (`66.11M`) | Stage-0 `GatedDeltaNet + Attn(w=16)` (`GA`) + causal suffix `E1-Stage0` `ByteEngram`; `72k` WSD `1.1416` FW / `1.1211` EPUB / `0.7020` Code / `1.0189` Math, `15/18` invented re-emission | [`benchmarks/v16/`](benchmarks/v16/README.md) |
| `v17` (`229.42M` / `51.34M` act) | `ZeroCenteredRMSNorm`, `QK-Norm WD`, `1M`-vocab `ByteEngram`, `per_pass` 16-expert MoE (`--moe-bias-lr 5e-3→1e-3→5e-4`, `0/20` dead slots); `72k` WSD (`1.1127` FW / `1.0867` EPUB / `1.1539` GB / `0.6387` Code / `0.9645` Math) + `2K→8K` Dense (`4K..8K=1.0317`); `v17-mopd-20k` `89.63%` RPG / `1.8864` DPO judge | [`benchmarks/v17/`](benchmarks/v17/README.md), [`benchmarks/v17-mopd-20k/`](benchmarks/v17-mopd-20k/README.md) |

---

## Experiment, Probe & Hygiene Rules

Rules learned from caught measurement bugs (details in [`docs/seeds.md`](docs/seeds.md), [`docs/findings.md`](docs/findings.md)):

- **Minimum `300 MB` corpus** (`--max-corpus-bytes 400000000` default) for any router/chunk/per-stage run; tiny corpora measure corpus variance as router collapse.
- **Fresh batches & held-out eval only:** Never reuse a fixed tensor across steps or claim gains from training loss. Shorten runs by reducing `--steps`, not data.
- **Verify `config.json` immediately after launch:** Diff `runs/<name>/config.json` against intended flags; remember `--steps` is an absolute step target on `--resume`, not a delta. Check non-empty logs before trusting a background launch.
- **Match regimes:** Compare arms at matched step counts and warmup schedules; report `ps` output when verifying live processes.
- **Probe discipline:**
  - Always include an **in-run positive control** (e.g., byte-embed `R²=0.984`) alongside any null result, fit with `n >= 4d` on held-out slices, and verify read positions aren't causally blind.
  - Check **ablation sign & floor:** negative deltas (`abl`, `gate_zero`, `resample`, `n_R − n_1`) mean the ablated path helps; any value past `5.5452` nats indicates decoder breakage, not compute attribution. Require `>=5` points for trends and causal evidence (`gate_zero`/`pass_curve`), never gradient share alone.
  - Never key held-out splits on numeric residues (`%` or leading digits); use `GATE_SPLIT_SEED = 778899` (`docs/seeds.md`), print raw prompts before trusting metrics, and check input vs. answer bpb floors before calling `0%` a capacity failure.
  - Archive JSON outputs under `runs/<name>/probe_*.json` (promoted reports live in `benchmarks/`) and keep `docs/provenance.md` status tags exact (`faithful` / `adapted` / `inspired only` / `library` / `not used`).
  - Never swallow probe exceptions silently (`except Exception: pass` / bare `nan` without logging).

---

## Repository Layout

- [`README.md`](README.md) — quickstart commands and current state.
- [`docs/`](docs/README.md) — active truth (`findings.md` §1–§46, `report-what-works.md`, `provenance.md`, `seeds.md`, `corpus-status.md`), `docs/todo/` (active/deferred plans), `docs/archive/` (superseded specs/goals/audits).
- [`versions/`](versions/README.md) — milestone notes (`flat-pointer/`, `v12`–`v14/`) and `versions/archive/` (`v1`–`v11`).
- [`experiments/`](experiments/README.md) — consolidated model, training, post-training (`posttrain.py`), eval (`eval_suite.py`), decode (`incremental.py`), bench (`bench.py`), probes (`probes.py`), and verification (`verify.py`) scripts under `train/` (retired scripts live in git history).
- [`tools/`](tools/) — corpus tools (`collect/corpus.py`, `collect/normalise.py`), SFT generators & pipeline (`sft/ambient_pipeline.py`, `sft/gen_*.py`), and diagrammer (`viz/architecture.py`).
- [`benchmarks/`](benchmarks/README.md) — promoted metrics JSONs and generation samples (`samples/`).
