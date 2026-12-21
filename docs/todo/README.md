# Active & Deferred Todos

Updated **2026-12-21** following completion of the **`v17` Full Pretraining, `8K` Extension, Fast Decode, Mini-MOPD & `v17-mopd-20k` 7-Teacher Data-Scaling Campaign** (`229.42M` total / `51.34M` active, [`v17`](../../benchmarks/v17/README.md), [`v17-mopd`](../../benchmarks/v17-mopd/README.md), [`v17-mopd-20k`](../../benchmarks/v17-mopd-20k/README.md), [../findings.md](../findings.md) §43–§46, [../report-what-works.md](../report-what-works.md)).

> **Recently Completed & Archived:**
> - **`v17-mopd-20k` Data-Scaling Campaign** — 7-teacher `19.8k`-scene (`51,649`-row) 1-epoch Ambient SFT + `364`-pair DPO + `2,400`-step Mini-MOPD **DONE** ([`v17-mopd-20k`](../../benchmarks/v17-mopd-20k/README.md), [findings.md](../findings.md) §45–§46): eliminated 6-epoch SFT overfitting & memorized `"Twenty-one"` price priors, cut `eval_gold` SFT NLL by `−0.0972` bpb (`1.2863 → 1.1891`), lifted blind `qwen4-max` coherence to `1.8864` (`30W/3T/11L`), reached `89.63% / 89.44%` RPG strict, and confirmed the `51.34M`-active pretraining ceiling ([samples](../../benchmarks/samples/v17-mopd-20k/custom_npc_archaic_haggling.md)).
> - **[`v17-scaleup-spec.md`](../archive/specs/v17-scaleup-spec.md)** — Full `v17` pipeline **DONE**: `72k` WSD + `+2k` `8K` extension ([`v17`](../../benchmarks/v17/README.md): `1.1127` FW / `1.0867` EPUB / `1.1539` GB / `0.6387` Code / `0.9645` Math, `0/20` dead MoE slots after `--moe-bias-lr 1e-3` damping, `8K` `1.0317` bpb, recall `@4000B = +1.307`), MoE `StaticV16Decoder` (`405–480 B/s`), `90.56% / 90.74%` RPG SFT, `+0.4091` blind `qwen4-max` Ambient DPO, and `2,400`-step 3-teacher Mini-MOPD ([`v17-mopd`](../../benchmarks/v17-mopd/README.md): **`87.96%` RPG / `66.86%` Ambient / `1.1306` FW**).
> - **[`v17-m4-yoink-goal.md`](../archive/goals/v17-m4-yoink-goal.md)** — Stages 0–5 **DONE**: `ZeroCenteredRMSNorm + QK-Norm WD` ([`v17-norm-skvmqa`](../../benchmarks/v17-norm-skvmqa/README.md)), `per_pass` 16-expert `FineGrainedMoEFFN` ([`v17-looped-moe`](../../benchmarks/v17-looped-moe/README.md)), `MSA2` block-sparse indexer + `2K→8K` extension ([`v17-msa2-sparse`](../../benchmarks/v17-msa2-sparse/README.md)), `v16` conservative DPO + 3-teacher Mini-MOPD ([`v16-mopd`](../../benchmarks/v16-mopd/README.md)), and `229.42M / 51.34M`-active `v17` calibration ([`v17-cal`](../../benchmarks/v17-cal/README.md)).
> - **[`v16-scaleup-spec.md`](../archive/specs/v16-scaleup-spec.md)** — Full `72k`-step (`9.44 GB`, `37.08 h`) `v16` WSD pretraining **DONE**: beats `v15a-cm-72k` on all 4 domains (`FineWeb 1.1416`, `LN-EPUB 1.1211`, `Code 0.7020`, `Math 1.0189` bpb), `recall500 = +2.825 / +2.580`, `15/18` invented re-emission.
> - **[`v16-reasoning-mixer-engram-goal.md`](../archive/goals/v16-reasoning-mixer-engram-goal.md)** — Stages 0–3c **DONE**: `v15a-cm` eval ([`v15a-cm`](../../benchmarks/v15a-cm/README.md)), `S0-GDN-Hyb` Stage-0 winner ([`v16-stage0-mixers`](../../benchmarks/v16-stage0-mixers/README.md)), `E1-Stage0` `ByteEngram` winner ([`v16-engram`](../../benchmarks/v16-engram/README.md)), `HC4-mHC` rejected ([`v16-hc`](../../benchmarks/v16-hc/README.md)), and 500-step multi-domain calibration ([`v16-cal`](../../benchmarks/v16-cal/README.md)).
> - **[`v13-depth-loop-goal.md`](../archive/goals/v13-depth-loop-goal.md)** — Steps 1–3 **DONE** ([`versions/v13-write-norm-loop/`](../../versions/v13-write-norm-loop/README.md)): established fixed-`R` + `--inner-write-norm` looping (`Arm D`) plus the frozen `chunked_pointer` and `rpg_data` eval harnesses.

---

## 1. Next Architecture & Scale-Up Tracks

- **Active-parameter scale-up & donor distillation/retrofit beyond `v17` (`51.34M` active / `229.42M` total):** Scaling `v17-mopd-20k` to `~20k` clean 7-teacher scenes eliminated price-anchor priors and improved gold NLL, confirming that remaining multi-turn semantic/lexical slips (`apprentary`, `corward` in [`custom_npc_archaic_haggling.md`](../../benchmarks/samples/v17-mopd-20k/custom_npc_archaic_haggling.md)) stem from the `51.34M`-active world-model ceiling. Next scale lever: increase active trunk FLOPs/byte (`80–150M+` active, e.g., `d_inner = 512..640`) and/or explore donor-model distillation/retrofit.
- **Post-training refinements (`DPO` length preservation, `MOPD` weighting, JSON framing):** Address length-normalized DPO compressing `ambient_scene` outputs toward `3` lines (`4.29 → 3.00`), tune Mini-MOPD `T_amb` weighting/temperature to avoid the `+0.091` bpb `eval_gold` dilution (`1.2516 → 1.3429`), and test structured JSON input/output framing for RPG/ambient prompting.
- **Long-context (`> 100 KB`) sparse attention kernel:** Pair [`sparse_msa2.py`](../../experiments/train/sparse_msa2.py) with a fused Triton block-sparse kernel before pushing past dense `8K` contexts.
- **Remaining Review 4 T9 items (Items 4–8, optional / backlog):**
  - **T9 Item 4 (`C5`):** gentler Stage-1 compression (`--stage1-downsample 2.0`) if ever revisiting 2-stage H-Net.
  - **T9 Item 5 (`v10-b′`):** re-run next-chunk auxiliary loss with the patched target alignment (`hnet_v5.py::_next_chunk_loss`).
  - **T9 Item 6:** un-compounded per-stage LR ablation (comparing old compounded vs Appendix C direct multipliers).
  - **T9 Item 7 (`D.3`):** test structural/loss interventions in `flat_pointer.py` first before moving them into H-Net (plus cold-start `chunked_pointer` beyond the `0.430` saddle).
  - **T9 Item 8:** chain→direct savings curve (`v8` follow-up) with matching prompt operators.

---

## 3. Deferred Product & Dataset Tracks

- **Prose-scale evaluation suite:** [eval.md](eval.md) — §1 frozen sample panel & RPG NPC eval harness are built (`sample_panel.py`, `eval_rpg_barks.py`); §3–§6 prose-scale judge/fidelity suites remain deferred.
- **Private novel ingestion:** drop books into `data/private/novels/in/` and run `tools/collect/ingest_novels.py` (pipeline ready, waiting on user-supplied texts; see [../corpus-status.md](../corpus-status.md)).
- **Vision dynamic-chunking connector:** [vision-plan.md](vision-plan.md) — spatial patch chunking over a frozen vision tower (deferred until text architecture & SFT stabilize).
