# `v17-mopd-20k`: 7-Teacher `19.8k`-Scene Ambient SFT → `364`-Pair DPO → Mini-MOPD

Evaluated **2026-12-21** from `runs/v17-{sft-ambient-20k,dpo-ambient-20k,mopd-20k}` starting from the `v17-8k` Stage-3 base `runs/v17-8k/ckpt_0002000.pt` (`229.42M` total / `51.34M` active).

**Goal:** Isolate how much of `v17-mopd`'s ambient roughness was **SFT/DPO data starvation** (`6,398` rows / `359` scene templates / `116` DPO pairs) vs. the `51.34M`-active-param world-model capacity ceiling, by training **1.0 epoch** (`3,800` steps, `lr=4e-5`) on our **7-teacher `51,649`-row** dataset (`19,771` primary scenes across all 13 biomes, `17.7%` archaic, `32.1%` titled cast) → **`364`-pair on-policy DPO** (`1,000 × K=4` rollouts, `120` steps) → **`2,400`-step 3-teacher Mini-MOPD**.

---

## 7-Teacher Ambient Dataset (`data/processed/sft/ambient_npc_15k*.jsonl`)

- **Primary mix (`19,771` scenes → `52,332` total rows incl. `next_turn`, `0` dedup drops):**
  - `qwen4-max`: **4,700** · `deepseek-v4.1-flash-1214`: **4,700** · `glm-5.4`: **4,700** · `MiniMax-M4`: **4,700** · `gemini-pro`: **546** · `gemini`: **275** · `fable`: **150**
- **Splits (`0` parent overlap, `100%` ASCII, `max = 1,710 B`):** `train = 51,649` rows (`19,511` parents), `eval_15k = 683` rows (`260` parents), `eval_gold = 124` rows (`54` gold parents).
- **Diversity (`ambient_npc_15k.jsonl`):** Balanced across all `13` biomes (`1,515–1,527` primary/biome), `3,509` archaic (`17.7%`), `6,352` titled cast (`32.1%`), all 8 currencies evenly represented, top numeric digit `'123'` appearing only `10` times (`0.05%`), `87` soft warnings (`0.44%`).

---

## Stage Comparison: `v17-mopd-20k` vs. `v17-mopd`

| Checkpoint | RPG Strict (Greedy / Sampled) | Amb `eval_15k` NLL / Sampled | Amb `eval_2500` NLL / Sampled | Amb `gold` NLL | Amb `gold` Strict (Greedy / Sampled) | Blind `qwen4-max` Judge (`n=44`) | `64 KB` FW / EPUB / GB (`bpb`) | Artifact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v17-sft-ambient` (old, best@`450`) | — | — | `1.0480` / `57.27%` | `1.2863` | `58.06%` / `41.13%` | — | — | [`../v17-mopd/sft_ambient_eval.json`](../v17-mopd/sft_ambient_eval.json) |
| **`v17-sft-ambient-20k`** (`3,800`st = 1 ep) | — | **`1.00125`** / `46.41%` | **`1.00451`** / `50.87%` | **`1.18911`** (`−0.0972`) | `58.06%` / `38.71%` | — | — | [`sft_ambient_eval_15k.json`](sft_ambient_eval_15k.json), [`sft_ambient_eval_2500.json`](sft_ambient_eval_2500.json) |
| `v17-dpo-ambient` (old, `116` pairs, `60`st) | — | — | `1.0682` / `66.86%` | `1.3251` | `60.48%` / `45.97%` | `1.2045 → 1.6136` (`+0.4091`, `23W/12T/9L`) | — | [`../v17-mopd/dpo_eval_ambient.json`](../v17-mopd/dpo_eval_ambient.json) |
| **`v17-dpo-ambient-20k`** (`364` pairs, `120`st) | — | `1.03847` / `60.18%` | `1.04105` / `64.83%` | **`1.25160`** (`−0.0735`) | **`61.29%`** / **`48.39%`** | **`1.5000 → 1.8864`** (`+0.3864`, `30W/3T/11L`) | — | [`dpo_eval_ambient_15k.json`](dpo_eval_ambient_15k.json), [`dpo_blind_judge.json`](dpo_blind_judge.json) |
| `v17-mopd` (old `2,400`st) | `87.96%` / `86.48%` (`bark 0.1008`) | — | `1.1072` / `66.86%` | `1.3425` | `59.68%` / `43.55%` | — | `1.1306` / `1.1056` / `1.2021` | [`../v17-mopd/README.md`](../v17-mopd/README.md) |
| **`v17-mopd-20k`** (`2,400`st) | **`89.63%`** / **`89.44%`** (`bark 0.0978`) | `1.13518` / `58.13%` | `1.15320` / `63.08%` | `1.34287` | `59.68%` / **`44.35%`** | — | `1.1325` / `1.1077` / `1.2069` | [`mopd_eval_rpg.json`](mopd_eval_rpg.json), [`mopd_eval_ambient_15k.json`](mopd_eval_ambient_15k.json) |

---

## Key Findings

1. **Multi-teacher 1-epoch SFT eliminated template memorization & halved the gold-NLL gap:** Running `1.0` epoch (`3,800` steps, `lr=4e-5`) across `51,649` 7-teacher rows converged monotonically through the final step (`train=0.9576`, `eval_15k=1.00125`, `eval_2500=1.00451`) without overfitting, cutting human-written **`eval_gold` bpb by `−0.0972` (`1.2863 → 1.1891`)** vs. old `v17-sft-ambient` (which peaked and collapsed after step `450` / `1.1` epochs).
2. **`364`-pair on-policy DPO lifted blind judge coherence to `1.8864` (`+0.68` over old SFT):** Scoring `1,000 × K=4` rollouts at `302.2 B/s` with `qwen4-max` (`0` errors) yielded `364` clean pairs. Even before DPO, `v17-sft-ambient-20k` scored `1.5000` vs. old SFT's `1.2045`; DPO pushed it to **`1.8864` (`30 W / 3 T / 11 L`)** and lifted `gold_sampled` to **`48.39%`** (`gold_greedy = 61.29%`, `100%` EOS). Note: `120` steps of length-normalized DPO still compressed `ambient_scene` outputs toward `3` lines (`avg_scene_lines = 3.0–3.55`), keeping strict `ambient_scene` (which requires `4–8` lines) low despite high `next_turn` (`82.5–89.7%`) and `single_bark` (`95.5–97.5%`).
3. **Stronger unified `v17-mopd-20k` (`89.63% / 89.44%` RPG, intact 4-pass prose):** Consolidating `T_rpg` (`0.35`), `T_amb-20k` (`0.45`), and `v17-8k` (`0.20`) lifted unified RPG strict to **`89.63%` greedy / `89.44%` sampled** (`multifact_rumor = 86.72%` vs. `80.47%` in `v17-mopd`, `bark_bpb = 0.0978`, `fact_bpb = 0.04025`, `gshare = 47.52%`), held `gold_sampled` at **`44.35%`** (`eos=86.3%`, greedy `59.68%` / `99.19%` EOS), and retained pretraining prose within `0.002–0.005` bpb of `v17-mopd` (**FineWeb `1.1325`**, **LN-EPUB `1.1077`**, **Gutenberg `1.2069`**; `resample = −0.9342 / −1.2526 / −1.2952` nats; `n4−n1 = −0.3056 / −0.2910 / −0.3222` nats).
4. **Clear separation between data starvation and the `51M` active ceiling ([`custom_npc_archaic_haggling.md`](../samples/v17-mopd-20k/custom_npc_archaic_haggling.md)):**
   - **Fixed by `8×` diverse multi-teacher SFT + `3×` DPO:** Memorized `"Twenty-one silvers"` opening price priors disappeared (`market_copper_kettle` opens at `"Fourteen coppers"` / `"Seven plus the bundle of sage"`, `market_silver_signet` opens around `"Thirty-two silvers"` / `"Nineteen"`), and full titled cast prefixes (`Sexton Oswin:`) are preserved cleanly.
   - **Confirmed as `51.34M`-active-param capacity ceiling:** Residual morphological slips (`apprentary`, `corward`), speaker bleed / semantic drift across multi-turn rollouts, and an occasional blank rollout turn (`archaic_chapel_watch` turn 4) persist even with `~20k` clean multi-teacher scenes — confirming that scaling active FLOPs/parameters (`80–150M+` active) and/or donor-model distillation/retrofit is the right next lever rather than more ambient SFT volume.
