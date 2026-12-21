# Experiments

Consolidated training, model, post-training, decode, eval, and probe CLIs live in [`train/`](train/) so sibling imports resolve cleanly (`uv run --no-sync python experiments/train/<script>.py --help`). Retired archival scripts live in git history.

## Active Harness (`experiments/train/`)

### Core Model, Mixers, Norms & Attention
- [`hnet_v5.py`](train/hnet_v5.py) — Active `HNetV5ByteLM` (`--n-stages 1|2`, `InnerLoopedNet`, `Stage`) + self-test.
- [`hnet_ops.py`](train/hnet_ops.py) — `Router`, `chunk`/`dechunk`/`smooth_chunks_fast`, Eq. (4)–(10) losses, `GatedDeltaNetMixer`/`GLAMixer`/`Mamba2Mixer`, `ByteEngram`, `ZeroCenteredRMSNorm`, `InnerHyperConnection`.
- [`attention.py`](train/attention.py) — `WindowedAttention`, `FlexWindowedAttention`, `SharedKVMQAAttention`, `MSA2BlockSparseAttention` + self-tests.
- [`moe.py`](train/moe.py) — `FineGrainedMoEFFN` (BF16 `_grouped_mm`, `shared` & `per_pass` routers) + self-test.
- [`common.py`](train/common.py) — Shared checkpoint/config helpers (`build_cfg`, `load_ckpt_model`, `atomic_save`, `cosine_lr`, `wsd_lr`, `wilson`).

### Training, Post-Training, Incremental Decode & Benchmarks
- [`train_v5.py`](train/train_v5.py) — Main pretrainer/extension driver (`WSD`, `--init-from`, `--compile-scope`, `--status`).
- [`data_v5.py`](train/data_v5.py) — Multi-domain mmap/stream loader (`/media/chaana/Data` + `Data1` read fallback) and cache builder CLI (`--build`).
- [`posttrain.py`](train/posttrain.py) — Unified post-training CLI (`sft-ambient`, `sft-rpg`, `dpo`, `mopd`).
- [`incremental.py`](train/incremental.py) — Cached streaming decoder, CUDA-graph/Inductor `StaticV16Decoder`, and exactness tests.
- [`bench.py`](train/bench.py) — Unified benchmark CLI (`decode`, `gb10`, `msa2-longctx`, `roofline`).

### Evaluation, Probes, Synthetic Tasks & Verification
- [`eval_suite.py`](train/eval_suite.py) — Evaluation CLI (`ambient`, `rpg-barks`, `rpg-split`, `rpg-html`, `sample-panel`).
- [`probes.py`](train/probes.py) — Diagnostic & probe CLI (`abl`, `boundary-timing`, `cot-pair`, `hierarchy`, `next-head`, `pass-norms`, `router-swap`, `v13-diag`, `inner`, `extend-passes`).
- [`pointer_tasks.py`](train/pointer_tasks.py) — Pointer-chasing benchmarks (`chunked`, `flat`, `summarize-flat`).
- [`synth_tasks.py`](train/synth_tasks.py) — Synthetic math (`GATE_SPLIT_SEED=778899`), `ProgramTask`, curricula & ladder CLI (`synth-prog`, `curriculum`, `prog-curriculum`, `ladder`).
- [`verify.py`](train/verify.py) — `20/20` H-Net paper equation check & SymPy math verifier (`paper`, `synth-math`, `all`).
