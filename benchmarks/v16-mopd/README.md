# `v16` Stage 4 — On-Policy Anti-Jumble DPO (`v16-dpo-ambient-v2`) & 3-Teacher Mini-MOPD (`v16-mopd`)

Completed **2026-12-13** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`) via [`experiments/train/dpo_ambient.py`](../../experiments/train/dpo_ambient.py) and [`experiments/train/mopd_v16.py`](../../experiments/train/mopd_v16.py).

## 1. Stage 4a — On-Policy Rollouts, `qwen4-max` Judging & Anti-Jumble DPO

Using `StaticV16Decoder(mode="cudagraph")` on `runs/v16-sft-ambient/ckpt_best.pt`, we sampled `K = 4` rollouts across `400` stratified prompts (`1,600` rollouts @ `486.9 B/s`, `794.2 s`), scored each with programmatic anti-bleed/format/price checks (`prog_score_rollout`) + blind `qwen4-max` coherence (`90.3 s`, `0` errors), and extracted **`133` clear-margin DPO pairs** (`65` `single_bark`, `59` `next_turn`, `9` `ambient_scene`; mean judge `1.62`, chosen judge **`3.27`** vs rejected **`1.09`**; split `117` train / `16` val):

- **Aggressive DPO overfit (`runs/v16-dpo-ambient`, `lr=2e-5, steps=400, beta=2.0, rpo_alpha=0.1, replay_frac=0.15` — rejected):** `117` pairs (`~14.6` steps/epoch) + length-normalized RPO NLL overfit within `~7` epochs (`step 100`), driving train NLL `0.4712 → 0.1346 → 0.0048`, inflating held-out `eval_gen` (`1.0726 → 2.7288 → 3.1542`) / `eval_gold` (`1.3485 → 3.0095 → 3.3769`), collapsing `ambient_scene` to `0.0%` (`avg_scene_lines = 1.47`, `55` non-ASCII failures on `eval_gen_sampled`), and dropping blind `qwen4-max` coherence (`1.6364 → 1.3636`, `9W / 14T / 21L`).
- **Conservative DPO (`runs/v16-dpo-ambient-v2`, `lr=4e-6, steps=60, beta=0.5, rpo_alpha=0.25, replay_frac=0.25` — selected `T_amb`):** Converged cleanly to `val_dpo = 0.6891` (`val_pair_acc = 0.812`, `keep0 = 0.261`) with bounded held-out NLL (`eval_gen = 1.1335`, `eval_gold = 1.4294`), lifting blind `qwen4-max` coherence by **`+0.5000`** (**`1.8182` vs `1.3182`**, `30W / 5T / 9L` across `44` items) and raising strict format/grounding pass rates on every Ambient split.

| Checkpoint | `eval_gen` bpb | `eval_gold` bpb | Gold Greedy Strict (`EOS`) | Gold Sampled Strict (`EOS`) | Gen Sampled Strict (`EOS`) | Blind `qwen4-max` (`n=44`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `v16-sft-ambient` | **`1.0725`** | **`1.3485`** | `48.39%` (`87.1%`) | `50.00%` (`87.1%`) | `63.66%` (`85.8%`) | `1.3182` (`base`) |
| `v16-dpo-ambient` (`400`st, overfit) | `2.7288` | `3.0095` | `51.61%` (`95.2%`) | `46.77%` (`98.4%`) | `55.81%` (`100.0%`) | `1.3636 vs 1.6364` (`−0.273`) |
| **`v16-dpo-ambient-v2` (`60`st)** | `1.1335` | `1.4294` | **`58.87%`** (`99.2%`) | **`54.03%`** (`96.8%`) | **`65.99%`** (`95.9%`) | **`1.8182 vs 1.3182` (`+0.500`, `30W/5T/9L`)** |

Sources: [`dpo_v2_blind_judge.json`](./dpo_v2_blind_judge.json), [`dpo_v2_eval_ambient.json`](./dpo_v2_eval_ambient.json), [`dpo_ambient_samples.md`](../samples/v16-mopd/dpo_ambient_samples.md).

## 2. Stage 4b — 3-Teacher On-Policy Mini-MOPD Consolidation (`runs/v16-mopd`)

Initialized from `runs/v16-cool/ckpt_0072000.pt` and trained for `1,200` steps (`lr=5e-5`, `0` NaNs, `keep0 = 0.243..0.266`, on-policy buffers refreshed every `200` steps via `StaticV16Decoder`) against 3 frozen teachers: `T_rpg` (`v16-sft-rpg`, weight `0.35`), `T_amb` (`v16-dpo-ambient-v2`, weight `0.45`), and `T_base` (`v16-72k`, weight `0.20`). Composite score dropped monotonically `1.29648 (0) → 1.07845 (200) → 1.02795 (400) → 1.01488 (600) → 0.98514 (800) → 0.96384 (1000) → 0.95180 (1200)`.

| Model | RPG Greedy Strict / Rumor (`n=540`) | RPG Sampled Strict / Rumor | Ambient Gold Greedy / Eval Sampled (`EOS`) | `64 KB` FineWeb bpb (`n4−n1`) | `64 KB` LN-EPUB bpb (`n4−n1`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `v16-72k` (base) | — | — | — | **`1.1416`** (`−0.6925`) | **`1.1211`** (`−0.8176`) |
| `v16-sft-rpg` | **`87.04%` / `79.69%`** | **`86.48%` / `74.22%`** | — | `1.1570` | `1.2000` |
| `v16-sft-ambient` | — | — | `48.39%` / `63.66%` (`85.8%`) | `1.1793` (`−0.7180`) | `1.1968` (`−0.8064`) |
| `v16-dpo-ambient-v2` | — | — | **`58.87%`** / **`65.99%`** (`95.9%`) | — | — |
| **`v16-mopd` (`1` unified ckpt)** | `77.78%` / `59.38%` (`fmt 99.07%`) | `78.33%` / `57.81%` (`fmt 98.89%`) | `57.26%` / `61.92%` (`90.1%`) | **`1.1650`** (`−0.7062`, `rs −0.8724`) | **`1.1451`** (`−0.7995`, `rs −1.2037`) |

- **Gate assessment:** Strong single-checkpoint multi-capability consolidation and prose retention (`+0.023` FineWeb and `+0.024` LN-EPUB vs `v16-72k`, beating `v16-sft-rpg`'s LN-EPUB by `−0.0549` bpb and `v16-sft-ambient`'s by `−0.0517` bpb, with Ambient gold greedy `+8.87%` over SFT and `4/4` live custom barks passing). RPG strict (`77.8%` greedy / `78.3%` sampled, rumor `59.4%`) landed just below the `80% / 65%` target because `rpg_bpb` was still falling cleanly (`0.506 → 0.429 → 0.375 → 0.341`) at step `1,200`; `2,000–2,400` MOPD steps are recommended when distilling `v17`. *(Note: upstream `qwen4-max` blind judge for `v16-mopd` vs `v16-sft-ambient` hit `HTTP 429 Too Many Requests` at concurrency 10, 2, and 1 with 1.5s sleep, so DPO-v2's `blind_judge.json` remains the recorded coherence check.)*

Sources: [`mopd_eval_rpg.json`](./mopd_eval_rpg.json), [`mopd_eval_ambient.json`](./mopd_eval_ambient.json), [`mopd_probe_abl_fw_64k.json`](./mopd_probe_abl_fw_64k.json), [`mopd_probe_abl_epub_64k.json`](./mopd_probe_abl_epub_64k.json), [`mopd_ambient_samples.md`](../samples/v16-mopd/mopd_ambient_samples.md).
