# RPG-NPC SFT: prompt format and engine contract

> **Status (`2026-12-21`):** RPG dataset (`runs/v13-step3/rpg_data/` & `data/processed/sft/rpg_npc_sft*.jsonl`) and Ambient 7-teacher `20k` SFT (`data/processed/sft/ambient_npc_15k*.jsonl`) are built and trained (`findings.md` §34, §36, §44, §45). See [`rpg-npc-sft-examples.md`](rpg-npc-sft-examples.md) for sample prompts.

Trains one short, in-character NPC reply carrying a game-supplied fact and intent.

## Prompt Grammar & Contract

Byte-level plain ASCII ending in `### reply:`:

```text
### role: blacksmith
### voice: gruff, terse
### said: "Bring the blade in."
### said: "Sit down. The fire is hot."
### player: Where next?
### intent: quest
### facts: {{quest_place}} | the wheel's been dead a month
### reply:
```

| Field | Contract |
| --- | --- |
| `### role:` | Key from `tools/sft/banks/<role>.json` (18 roles) |
| `### voice:` | 2–3 trait words + role accent tag (`fisher`, `beggar`, `child`, `priest`/`scholar`, `sailor`, `farmer` keep consistent orthography) |
| `### said:` | 0–3 content-neutral style demos (`0`: 15%, `1`: 35%, `2`: 30%, `3`: 20%); no names/numbers/6-gram echoes |
| `### player:` | Generic player prompt for the intent (multi-turn repeats `player/intent/facts/reply`, 65% 1-turn / 35% 2–4-turn) |
| `### intent:` | Game-supplied (`greet`, `quest`, `rumor`, `gossip`, `trade`, `warn`, `refuse`, `farewell`, `none`); last 3 enforce **no-confabulation** (`facts: none`) |
| `### facts:` | `<subject> \| <detail>`, or `<who> \| <where> \| <hearsay>` for `rumor`/`gossip` (recorded in `required`) |

- **Fact modes:** **Slot mode** (15%, literal `{{quest_place}}`/`{{item}}`/`{{rumor_who}}` copied verbatim for engine substitution) vs **paraphrase mode** (85%, free prose).
- **Voice standard (`tools/sft/banks/_SCHEMA.md`):** No LLM rhetoric (antithesis punchlines, chiasmus, triples, decorative archaic adverbs); plain observations one thought per line.
- **Engine inference:** Sample `K = 4–8` candidates, filter against required slots/length (1–3 sentences) and forbidden names/digits, substitute `{{...}}`, and keep JSON wrapping engine-side unless separately trained.

## RPG SFT Generation, Validation & Training Rules

- **Artifacts:** `tools/sft/banks/{_SCHEMA.md,<role>.json}`, `tools/sft/gen_rpg_sft.py` (`8,925` train / `435` eval / `4.07 MB` in `data/processed/sft/rpg_npc_sft*.jsonl`, `0` train/eval leakage; frozen `v13`–`v17` eval split is `9,000`/`540` in `runs/v13-step3/rpg_data/`). Regenerate: `uv run --no-sync python tools/sft/gen_rpg_sft.py --per-role 520 --seed 1337` and `--check-banks`.
- **Validators (~17% resampled):** ASCII, no digits, no unfilled slots, 1–3 sentences (`<= 40` words), exact single subject occurrence, no clause splicing (`{rumor}` never mid-clause), no invented proper nouns or fact leakage in factless intents, and no 6-gram overlap with `### said:`.
- **SFT recipe:** Mask loss to bytes after `### reply:`, low LR (`1e-5`–`6e-5`), mix `--replay-frac 0.15` pretraining data to prevent forgetting, and evaluate grounding separately from NLL.
- **Known limits of template RPG data:** Narrow `18`-role phrased pool (`24` places, `12` rumors, `20` items), fixed/generic player/NPC names, non-JSON format.

## Ambient NPC Dialogue (`gen_prosium_ambient.py`)

Independent stdlib teacher-model pipeline (`ambient_scene`, `single_bark`, `next_turn` across `13` biomes seeded by `tools/sft/data/prosium_ambient_seed_54.jsonl`; emitted rows carry `"split": "sft_only"` — **never pretrain**):

- **Validation invariants (`validate_dialogue` + `run_self_test`):**
  - Hard rules reject bad alternation, non-cast speakers, non-ASCII, bad length, `<=3` scene lines, and high-precision hard slop; `next_turn` checks a single quoted utterance matching the last prompt speaker; soft warnings (`find_soft_warnings`) log only.
  - Titled cast names (`Master Brigg`) accept bare surname aliases (`Brigg:`) normalized back to full title; `word_chain` applies 5-letter check in `find_soft_warnings` due to Python 3.12 regex quirk; `wardwright` avoids commas that break speaker regex.
- **Checks & generation:**
  ```bash
  uv run --no-sync python tools/sft/gen_prosium_ambient.py --seed tools/sft/data/prosium_ambient_seed_54.jsonl --self-test
  uv run --no-sync python tools/sft/test_gen_prosium_ambient.py
  ```
  See `tools/sft/run_ambient_15k_mix.py` and `findings.md` §45 for the 7-teacher `19.8k`-scene corpus.
