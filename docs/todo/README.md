# Active & Deferred Todos

Updated **2026-12-13** following completion of the **`v17` M4-Yoink & `v16` Post-Training Campaign** (`229.42M` total / `51.34M` active calibrated & ready for launch, [`v17-cal`](../../benchmarks/v17-cal/README.md), [`v16-mopd`](../../benchmarks/v16-mopd/README.md), [../findings.md](../findings.md) §37–§41, [../report-what-works.md](../report-what-works.md)).

> **Recently Completed & Archived:**
> - **[`v17-m4-yoink-goal.md`](../archive/goals/v17-m4-yoink-goal.md)** — Stages 0–5 **DONE**: `ZeroCenteredRMSNorm + QK-Norm WD` ([`v17-norm-skvmqa`](../../benchmarks/v17-norm-skvmqa/README.md)), `per_pass` 16-expert `FineGrainedMoEFFN` ([`v17-looped-moe`](../../benchmarks/v17-looped-moe/README.md)), `MSA2` block-sparse indexer + `2K→8K` extension ([`v17-msa2-sparse`](../../benchmarks/v17-msa2-sparse/README.md)), `v16` conservative DPO + 3-teacher Mini-MOPD ([`v16-mopd`](../../benchmarks/v16-mopd/README.md)), and `229.42M / 51.34M`-active `v17` calibration ([`v17-cal`](../../benchmarks/v17-cal/README.md)).
> - **[`v16-scaleup-spec.md`](../archive/specs/v16-scaleup-spec.md)** — Full `72k`-step (`9.44 GB`, `37.08 h`) `v16` WSD pretraining **DONE**: beats `v15a-cm-72k` on all 4 domains (`FineWeb 1.1416`, `LN-EPUB 1.1211`, `Code 0.7020`, `Math 1.0189` bpb), `recall500 = +2.825 / +2.580`, `15/18` invented re-emission.
> - **[`v16-reasoning-mixer-engram-goal.md`](../archive/goals/v16-reasoning-mixer-engram-goal.md)** — Stages 0–3c **DONE**: `v15a-cm` eval ([`v15a-cm`](../../benchmarks/v15a-cm/README.md)), `S0-GDN-Hyb` Stage-0 winner ([`v16-stage0-mixers`](../../benchmarks/v16-stage0-mixers/README.md)), `E1-Stage0` `ByteEngram` winner ([`v16-engram`](../../benchmarks/v16-engram/README.md)), `HC4-mHC` rejected ([`v16-hc`](../../benchmarks/v16-hc/README.md)), and 500-step multi-domain calibration ([`v16-cal`](../../benchmarks/v16-cal/README.md)).
> - **[`v13-depth-loop-goal.md`](../archive/goals/v13-depth-loop-goal.md)** — Steps 1–3 **DONE** ([`versions/v13-write-norm-loop/`](../../versions/v13-write-norm-loop/README.md)): established fixed-`R` + `--inner-write-norm` looping (`Arm D`) plus the frozen `chunked_pointer` and `rpg_data` eval harnesses.

---

## 1. Active Now (`v17` `229.42M / 51.34M`-Active Scale-Up)

- **[`v17-scaleup-spec.md`](v17-scaleup-spec.md)** — Ready for sequential `tmux` WSD pretraining (`0 → 60k → 72k` at `2K`, plus `+2k` progressive `2K → 8K` extension, `~51.1–51.6 h` total on GB10) with locked Stage 1–5 flags (`--lr 3e-4 --moe-bias-lr 5e-3`, `43.1 GB` GPU / `56.72 GiB` host RAM, `0` NaNs) and pre-registered post-run + Stage-4 DPO/Mini-MOPD gates.
- **`v16` RPG/Ambient SFT + DPO + Mini-MOPD (completed baseline for `v17` post-training):**
  - RPG SFT ([`experiments/train/sft_rpg.py`](../../experiments/train/sft_rpg.py), [`v16_rpg_bark_samples.md`](../../benchmarks/samples/v16-sft-rpg/v16_rpg_bark_samples.md)): `87.04%` greedy / `86.48%` sampled strict.
  - Ambient SFT + Conservative On-Policy DPO (`60` steps, `lr=4e-6, beta=0.5`, [`dpo_ambient.py`](../../experiments/train/dpo_ambient.py)) + 3-teacher Mini-MOPD ([`mopd_v16.py`](../../experiments/train/mopd_v16.py), [`v16-mopd`](../../benchmarks/v16-mopd/README.md)): `+0.500` blind `qwen4-max` coherence from DPO-v2 and `78.3%` RPG / `57.3%` Ambient / `1.1650` FW / `1.1451` EPUB in one consolidated checkpoint ([`../findings.md`](../findings.md) §34–§40).
  - *Follow-up for `v17` post-training:* Increase Mini-MOPD duration (`1,200 → 2,400` steps) to clear `80%+` RPG strict / `65%+` rumor alongside Ambient coherence, and test structured JSON input/output framing + `recall1000` retention beyond `v16-72k`.

---

## 2. Next Architecture & Scale-Up Tracks

- **Next capacity scale-up beyond `66.11M` (`49.33M` active):** Move toward the `80–150M` active parameter target (or explore pretrained donor retrofit if `66M` SFT hits a semantic/instruction ceiling).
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
