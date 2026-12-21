# Experiments

Active training, model, post-training, decode, and probe scripts live in [`train/`](train/) so sibling imports resolve from repo root (`uv run --no-sync python experiments/train/<script>.py`). Retired scripts/launchers live in [`archive/`](archive/).

## Active Harness (`experiments/train/`)

### Core Model, Mixers, Norms & Attention
- [`hnet_v5.py`](train/hnet_v5.py) — Active `HNetV5ByteLM` (`--n-stages 1|2`, `InnerLoopedNet`, `Stage`, `ByteEngram` hooks, `FineGrainedMoEFFN` support) + self-test.
- [`hnet.py`](train/hnet.py), [`hnet2.py`](train/hnet2.py), [`model.py`](train/model.py) — Eq. (4)–(10) `Router`, `chunk`/`dechunk`, and shared transformer/RoPE helpers.
- [`mixers.py`](train/mixers.py), [`attention.py`](train/attention.py), [`attention_flex.py`](train/attention_flex.py), [`sparse_msa2.py`](train/sparse_msa2.py), [`engram.py`](train/engram.py), [`moe.py`](train/moe.py), [`norms.py`](train/norms.py), [`hyper_conn.py`](train/hyper_conn.py), [`attention_msa2.py`](train/attention_msa2.py) — `fla` GDN/GLA & Mamba-2 wrappers, causal windowed/Flex attention, MSA2 block-sparse indexer, `ByteEngram`, BF16 `_grouped_mm` `per_pass` MoE, `ZeroCenteredRMSNorm`, mHC helpers.

### Training, Post-Training & Incremental Decode
- [`train_v5.py`](train/train_v5.py) — Main pretrainer/extension driver (`WSD`, `--init-from`, `--compile-scope`, ablations, `config.json`/`log.jsonl`).
- [`sft_rpg.py`](train/sft_rpg.py), [`sft_ambient.py`](train/sft_ambient.py), [`dpo_ambient.py`](train/dpo_ambient.py), [`mopd_v16.py`](train/mopd_v16.py) — Replay-controlled SFT, on-policy DPO pair builder/trainer, and 3-teacher Mini-MOPD consolidation.
- [`incremental_v5.py`](train/incremental_v5.py), [`incremental_graph.py`](train/incremental_graph.py), [`bench_decode_v16.py`](train/bench_decode_v16.py) — Cached streaming decoder, CUDA-graph/Inductor `StaticV16Decoder`, and parity/throughput benchmarks.
- [`flat_pointer.py`](train/flat_pointer.py), [`chunked_pointer.py`](train/chunked_pointer.py), [`ladder.py`](train/ladder.py), [`curriculum.py`](train/curriculum.py), [`prog_curriculum.py`](train/prog_curriculum.py), [`extend_passes.py`](train/extend_passes.py) — Synthetic pointer/ladder harnesses & `R=1→R=N` checkpoint extender.

### Data, Verification, Evaluators & Probes
- [`data_v5.py`](train/data_v5.py), [`build_v5_corpus.py`](train/build_v5_corpus.py) — Multi-domain mmap/stream loader (`/media/chaana/Data` + `Data1` read fallback) and cache builder.
- [`synth_math.py`](train/synth_math.py), [`synth_prog.py`](train/synth_prog.py), [`verify_paper_equations.py`](train/verify_paper_equations.py), [`verify_synth_math.py`](train/verify_synth_math.py) — Synthetic generators (`GATE_SPLIT_SEED=778899`), `20/20` H-Net equation verifier, SymPy checker.
- [`probe_abl.py`](train/probe_abl.py), [`probes_v5.py`](train/probes_v5.py), [`eval_rpg_barks.py`](train/eval_rpg_barks.py), [`eval_ambient.py`](train/eval_ambient.py), [`sample_panel.py`](train/sample_panel.py), [`probe_boundary_timing.py`](train/probe_boundary_timing.py), [`probe_hierarchy_ablation.py`](train/probe_hierarchy_ablation.py), [`probe_next_head.py`](train/probe_next_head.py), [`probe_router_swap.py`](train/probe_router_swap.py), [`diagnose_inner.py`](train/diagnose_inner.py), [`run_status.py`](train/run_status.py) — Cross-domain ablations, entity recall, RPG/ambient evaluators, and diagnostics.

## Running Archived Scripts (`experiments/archive/`)

Pass `PYTHONPATH=experiments/train` if importing active modules:
```bash
export PATH="$HOME/.local/bin:$PATH"
PYTHONPATH=experiments/train:experiments/archive/legacy uv run --no-sync python experiments/archive/probes/probe_router.py --help
```
