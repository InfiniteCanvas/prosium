# Corpus status

Measured inventory on disk (`data/raw` and `data/processed` symlink to `/media/chaana/Data/prosium/data/`, USB4 ntfs3 ~770 MB/s; `data_v5.py` falls back to `/media/chaana/Data1/prosium/data/processed` for reads). Always run `./tools/collect/check_mount.sh` before writing under `data/` (`[archive/specs/data-collection.md](archive/specs/data-collection.md)`).

## Corpora on Disk

| Corpus | Path | Size / Count | Stage & Status |
| --- | --- | --- | --- |
| Gutenberg (raw / clean) | `data/processed/gutenberg_{docs,clean}.jsonl` | `38,026` docs, `15.1 GB` (`14.87B → 14.86B` chars) | Superseded by normalised |
| **Gutenberg (normalised)** | `data/processed/gutenberg_norm.jsonl` | `38,026` docs, `14.86B` chars (~`3.2B` BPE tok @ `0.2153 tok/B`) | **Pretrain / anneal** |
| **FineWeb-Edu (`10BT` pull)** | `data/processed/fineweb_edu.jsonl` | `9.67M` docs, `45.97 GB` text (`43.7 GiB` jsonl) | **Pretrain** *(see caveats below)* |
| Dialogue — NPC v2 | `data/processed/sft/npc_dialogue_sft.jsonl` | `1,689` convs (`9.3 MB`) | **SFT only** (`"split": "sft_only"`) |
| Dialogue — multi-char | `data/processed/sft/multi_character_dialogue_sft.jsonl` | `13,874` convs (`28.7 MB`) | **SFT only** (`"split": "sft_only"`) |
| RPG / Ambient SFT & DPO | `data/processed/sft/{rpg_npc_sft,ambient_npc_*,ambient_dpo_*}.jsonl` | Generated via `tools/sft/` (54 gold seeds in `tools/sft/data/prosium_ambient_seed_54.jsonl`) | **SFT / DPO only** (`"split": "sft_only"`) |
| Private novels / prefs | `data/private/novels/in/`, `preferences.jsonl` | `0` | Pipeline ready (`ingest_novels.py`) |

- `role-play-bench` is **eval-only and deliberately absent** from disk.
- Pending `~100 GB` Japanese-to-English light novels on an external disconnected drive: if added later, keep strictly in `data/private/`, measure translationese density over ~200 samples first, and treat as late-anneal / SFT only (license + voice risk).

## Gutenberg Cleaning, Typography & Audit (`2026-11-25`)

- **Boilerplate removal:** Upstream `gutenberg_clean_en` stripped `*** START/END ***` envelopes but kept `Produced by ...` headers (`92%`) and `End of the Project Gutenberg EBook ...` trailers (`79%`). `clean_gutenberg.py` stripped headers in `35,944` docs and paragraph-anchored trailers in `29,825` docs (`0` mid-sentence false positives).
- **Typography invariant (`tools/collect/normalise.py`):** Explicit codepoint folding of curly quotes/dashes (`’` `62,016`, `“` `47,529`, `”` `47,302`, `—` `18,672`, `‘` `10,322`, `–` `1,706` in 300-doc sample; `~0.115%` non-ASCII) while preserving `68,640` accented letters. New corpora must pass through the same table (~15 min single-threaded for 15 GB).
- **Audit findings (`38,026` docs):**
  - **False alarms (ordinary English):** `"the following sum"` (`1,265` docs), `"Produced by"` (`172`), `"transcribed from"` (`426`).
  - **Real residual boilerplate:** `552` `"Project Gutenberg"` (`1.45%`), `175` `"Internet Archive"` (`0.46%`), `20` `"COPYRIGHTED Project Gutenberg"` (`0.05%`) = **`0.002%` of chars** (kept; not worth retraining). Also `1.09M` `─` + `0.58M` `│` table borders (`0.011%`) and `0.33M` `©` signs remain.
  - **Mojibake fix (`repair_mojibake`):** Span-by-span repair fixed **`92` double-encoded docs (`0.24%`)** without corrupting valid French `â` (`11,404` docs). Not worth a 5.5 h retrain on existing Gutenberg.

## FineWeb-Edu Audit (`2026-11-27`)

- `fineweb_edu.jsonl` pulled on `2026-11-26` kept **all `9.67M` rows (`9.97B` GPT-2 tokens)** unfiltered (`{id, text}` only; `int_score` was not retained — actual source distribution is `86.8%` score 3, `13.1%` score 4, `0.07%` score 5, so `>=4` would be `~6.25 GB`, not `46 GB`).
- **Not typography-normalised:** `64%` of a `20k`-doc sample (`12,735` docs, `0.26%` chars) contain curly quotes/dashes, whereas `gutenberg_norm.jsonl` is ASCII-normalised. Normalise any new pull or account for the punctuation shift.
- Note: `tools/collect/fetch_dialogue.py` sanitises a lone UTF-16 surrogate (`can\ud8217t`) in `multi-character-dialogue` and preserves explicit multi-speaker turns.

## Commands

```bash
./tools/collect/check_mount.sh                              # required before writes under data/
uv run --no-sync python tools/collect/stream_parquet.py --help
uv run --no-sync python tools/collect/clean_gutenberg.py
uv run --no-sync python tools/collect/normalise.py --in X --out Y
uv run --no-sync python tools/collect/fetch_dialogue.py
uv run --no-sync python tools/collect/ingest_novels.py --dry-run
uv run --no-sync python tools/collect/make_split.py --in X --out Y
```
