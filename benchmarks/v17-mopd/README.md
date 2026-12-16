# `v17` Post-Training (`SFT` → Conservative `DPO` → `2,400`-Step `3`-Teacher Mini-MOPD)

Promoted **2026-12-17** from `runs/v17-{sft-rpg,sft-ambient,dpo-ambient,mopd}` starting from Stage-3 `8K` base `runs/v17-8k/ckpt_0002000.pt` (`229.42M` total / `51.34M` active).

**Fast decoder (`StaticV16Decoder`)**: Extended in [`incremental_graph.py`](../../experiments/train/incremental_graph.py) and [`norms.py`](../../experiments/train/norms.py) for `ZeroCenteredRMSNorm`, `QK-Norm`, and `per_pass` 16-expert `FineGrainedMoEFFN`; matches full-forward & eager CPU FP32 exactly (`64/64` greedy tokens, `max_diff = 0.000e+00`) and hits **`405.41 B/s` (`90.09 tok/s`, `17.88×` over uncached `22.68 B/s`)** at `P=256` and **`480.29 B/s` (`106.73 tok/s`, `21.18×`)** at `P=1024` in `compile_inner_cudagraph` ([`../v17/decoder_bench.json`](../v17/decoder_bench.json)).

---

## Stage Summary vs. `v16` Baselines

| Checkpoint | RPG NLL (`bpb`) | RPG Greedy Strict | RPG Sampled Strict | Ambient Gold NLL | Ambient Gold Greedy | Ambient Gold Sampled | Ambient Eval Sampled | FW 64KB (`bpb`) | EPUB 64KB (`bpb`) | Gutenberg 64KB (`bpb`) | Artifact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v17-8k` (base) | — | — | — | — | — | — | — | `1.1143` | `1.0859` | `1.1573` | [`../v17/`](../v17/README.md) |
| `v17-sft-rpg` (`2k` steps) | `0.0462` | **`90.56%`** (`489/540`) | **`90.74%`** (`490/540`) | — | — | — | — | — | — | — | [`sft_rpg_eval.json`](sft_rpg_eval.json) |
| `v17-sft-ambient` (best@`450`) | — | — | — | **`1.2863`** | `58.06%` (`72/124`) | `41.13%` (`51/124`) | `57.27%` (`197/344`) | — | — | — | [`sft_ambient_eval.json`](sft_ambient_eval.json) |
| `v17-dpo-ambient` (`60` steps) | — | — | — | `1.3251` | **`60.48%`** (`75/124`) | **`45.97%`** (`57/124`) | **`66.86%`** (`230/344`) | — | — | — | [`dpo_eval_ambient.json`](dpo_eval_ambient.json) |
| **`v17-mopd`** (`2,400` steps) | `0.1008` | **`87.96%`** (`475/540`) | **`86.48%`** (`467/540`) | `1.3425` | `59.68%` (`74/124`) | `43.55%` (`54/124`) | **`66.86%`** (`230/344`) | **`1.1306`** | **`1.1056`** | **`1.2021`** | [`mopd_eval_rpg.json`](mopd_eval_rpg.json), [`mopd_eval_ambient.json`](mopd_eval_ambient.json) |
| `v16-mopd` (ref, `1,200` steps) | `0.3408` | `78.3%` | `74.4%` | `1.3908` | `57.3%` | — | `59.9%` | `1.1650` | `1.1451` | — | [`../v16-mopd/`](../v16-mopd/README.md) |

---

## Key Details

- **RPG Specialist (`runs/v17-sft-rpg`, `2,000` steps, `lr=6e-5, bs=16, replay=0.15, --no-flex`):** Clears `90%+` strict pass (`90.56%` greedy / `90.74%` sampled vs `v16` specialist `87.04% / 86.48%`), `multifact_rumor_pass = 90.62%` greedy / `87.50%` sampled, `clean_eos = 100%`, `no_confabulation = 100%`.
- **Ambient SFT → On-Policy DPO (`116` pairs from `400 × K=4` rollouts at `285.6 B/s`, blind `qwen4-max` + programmatic checks; `60` steps at `lr=4e-6, beta=0.5, rpo_alpha=0.25, replay=0.25`):**
  - `eval_gen_sampled` strict rate jumped `+9.59 pp` (`57.27% → 66.86%`, `next_turn 64.95% → 92.52%`, `single_bark 95.45% → 100.0%`), `rep_3_rate` fell `0.0610 → 0.0407`, EOS rate rose `88.37% → 97.38%` (`gold_greedy 96.77% → 99.19%`).
  - Blind `qwen4-max` head-to-head judge (`n=44`, [`dpo_blind_judge.json`](dpo_blind_judge.json)): **`1.2045 → 1.6136` (`+0.4091`, `23 W / 12 T / 9 L`)**.
- **Consolidated `2,400`-Step 3-Teacher Mini-MOPD (`0.35 T_rpg / 0.45 T_amb / 0.20 T_base`, `lr=5e-5`):**
  - **Exceeded every `v17` target in one checkpoint:** `87.96%` RPG greedy strict (`+9.7 pp` over `v16-mopd`, beating `v16`'s dedicated specialist; `multifact_rumor = 80.47%` vs `65%` target), `66.86%` ambient `eval_gen_sampled` (`single_bark 100.0%`, `next_turn 92.06%`, lowest `rep_3_rate = 0.0378`, `gold_greedy EOS = 100.0%` at `292.3 B/s`), and retains prose within `+0.0163 / +0.0197 / +0.0448` bpb of `v17-8k` across FineWeb / LN-EPUB / Gutenberg with full loop utility intact (`resample = −0.9463 / −1.2524 / −1.2828` nats, `n4−n1 = −0.3022 / −0.2850 / −0.3186` nats).
- **Samples & Qualitative Behavior:**
  - Promoted transcripts: [`dpo_ambient_samples.md`](../samples/v17-mopd/dpo_ambient_samples.md), [`mopd_ambient_samples.md`](../samples/v17-mopd/mopd_ambient_samples.md), and custom market-haggling / archaic-register / structured RPG prompts in [`custom_npc_archaic_haggling.md`](../samples/v17-mopd/custom_npc_archaic_haggling.md).
  - *Observed behavior:* Format adherence, entity-slot grounding, `compile_inner_cudagraph` decode speed (`306–421 B/s`), and Gutenberg archaic open-prose style are clean; in multi-turn `Scene:/Dialogue:` scenes, `51.34M` active parameters still exhibit occasional price-anchor priors (`"Twenty-one"`), missed single-turn speaker lines, or semantic drift across longer exchanges.
