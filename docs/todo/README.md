# Active & Deferred Todos

Updated **2026-12-09** following completion of the **`v16`** `66.11M` (`49.33M` active + `16.78M` Stage-0 `ByteEngram`) WSD scale-up pretraining run ([`v16` benchmarks](../../benchmarks/v16/README.md), [`samples`](../../benchmarks/samples/v16/ab_samples_bal_minp.html), [../findings.md](../findings.md) §33, [../report-what-works.md](../report-what-works.md) §4).

> **Recently Completed & Archived:**
> - **[`v16-scaleup-spec.md`](../archive/specs/v16-scaleup-spec.md)** — Full `72k`-step (`9.44 GB`, `37.08 h`) `v16` WSD pretraining **DONE**: beats `v15a-cm-72k` on all 4 domains (`FineWeb 1.1416`, `LN-EPUB 1.1211`, `Code 0.7020`, `Math 1.0189` bpb), `recall500 = +2.825 / +2.580`, `15/18` invented re-emission.
> - **[`v16-reasoning-mixer-engram-goal.md`](../archive/goals/v16-reasoning-mixer-engram-goal.md)** — Stages 0–3c **DONE**: `v15a-cm` eval ([`v15a-cm`](../../benchmarks/v15a-cm/README.md)), `S0-GDN-Hyb` Stage-0 winner ([`v16-stage0-mixers`](../../benchmarks/v16-stage0-mixers/README.md)), `E1-Stage0` `ByteEngram` winner ([`v16-engram`](../../benchmarks/v16-engram/README.md)), `HC4-mHC` rejected ([`v16-hc`](../../benchmarks/v16-hc/README.md)), and 500-step multi-domain calibration ([`v16-cal`](../../benchmarks/v16-cal/README.md)).
> - **[`v13-depth-loop-goal.md`](../archive/goals/v13-depth-loop-goal.md)** — Steps 1–3 **DONE** ([`versions/v13-write-norm-loop/`](../../versions/v13-write-norm-loop/README.md)): established fixed-`R` + `--inner-write-norm` looping (`Arm D`) plus the frozen `chunked_pointer` and `rpg_data` eval harnesses.

---

## 1. Active Now (`v17` M4-Yoink Campaign & `v16` Post-Training)

- **[`v17-m4-yoink-goal.md`](v17-m4-yoink-goal.md)** — Active 5-stage `/goal` campaign adapting MiniMax M4 / MSA2 (`arXiv:2612.07395`): Zero-Centered RMSNorm + QK-Norm WD + Shared-KV MQA (Stage 1), Looped Fine-Grained MoE (Stage 2), MSA2 Exp-Free Block-Sparse Indexer + `2K → 8K` Context (Stage 3), Mini-MOPD & On-Policy Anti-Jumble DPO on `v16` (Stage 4), and `v17` scale-up calibration (Stage 5).

### `v16` Downstream SFT & Prompting Notes

1. **`v16-72k` replay-controlled RPG NPC SFT & market haggling eval (`runs/v16-sft-rpg`):**
   - Training `v16-72k` (`runs/v16-cool/ckpt_0072000.pt`) via [`experiments/train/sft_rpg.py`](../../experiments/train/sft_rpg.py) (`--replay-frac 0.15 --no-flex`) on the frozen 9,000-row dataset (`### role / ### voice / ### player / ### intent / ### facts / ### reply`, [rpg-npc-sft.md](rpg-npc-sft.md), [rpg-npc-sft-examples.md](rpg-npc-sft-examples.md)).
   - Gate on the frozen 540-row `eval_rpg_barks.py` benchmark (grounding, format, slot/paraphrase, accent, loop utility), 64 KB FineWeb/LN-EPUB forgetting probes, custom market barks, and live 3-turn market haggling rollouts.
2. **Structured JSON prompting exploration on `v16`:**
   - Explore JSON input/output framing for traits, alignments, environment state, and multi-turn market haggling after evaluating Option 1 (`v16-sft-rpg`).
3. **Sampling & long-range recall follow-ups:**
   - Tightening DRY window (`dry_min_len=10` vs `14`) cut pre-SFT `v16-72k` sampled `rep-3` from `0.917 → 0.125` (`distinct-2 = 0.911`); validate best inference decoding presets on post-SFT generations.
   - Understand why FineWeb `recall1000` eased slightly in `v16-72k` (`+2.209 → +1.912`, while LN-EPUB improved `+2.200 → +2.236` — likely Stage-0 GDN decay + `--loop-local-window 8`).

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
