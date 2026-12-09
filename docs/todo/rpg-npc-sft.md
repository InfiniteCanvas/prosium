# RPG-NPC SFT: prompt format and engine contract

**Status (2026-11-28):** dataset generated and validated; SFT trainer not written; no
training launched. The pretraining run `prosium-v5-gdn4k` still owns the GPU.

## What this is

A post-training corpus that teaches H-NeNeNet to render **one NPC turn**: a short reply,
in that NPC's role voice, carrying a fact the game supplied. A game engine hands the
model a role, an intent and a fact, and gets back one line of dialogue.

A 107M base model can imitate a short demonstration and follow a rigid prompt.
Holding a long conversation, or knowing things, is out of reach at that size. This
corpus trains the two axes that are within reach: voice, and delivering the fact.

## Prompt grammar

Byte-level, so there is no tokeniser: the format is plain ASCII lines.

```
### role: blacksmith
### voice: gruff, terse
### said: "Bring the blade in."
### said: "Sit down. The fire is hot."
### player: Where next?
### intent: quest
### facts: {{quest_place}} | the wheel's been dead a month
### reply:
```

The model continues after `### reply:`.

| Line | Meaning |
| --- | --- |
| `### role:` | role key from `tools/sft/banks/<role>.json` (18 roles) |
| `### voice:` | 2-3 trait words sampled from the role's traits, plus the accent tag if it has one |
| `### said:` | 0-3 style-only example lines from the role's bank. Shown in 85% of samples (0 shots 15%, 1 shot 35%, 2 shots 30%, 3 shots 20%) so the model does not become dependent on them |
| `### player:` | the player's line, generic per intent |
| `### intent:` | one of `greet quest rumor gossip trade warn refuse farewell none` — **the game sets it, the model never infers it** |
| `### facts:` | the fact to deliver: `<subject> \| <detail>`, or `<who> \| <where> \| <hearsay>` for a rumour; `none` when the game has nothing |

Multi-turn samples repeat the `### player / ### intent / ### facts / ### reply` block
without repeating the header. 65% of samples are single-turn, the rest 2-4 turns.

## Fact delivery: two modes

**slot mode** — the subject is a literal token and the reply must repeat it:

    ### facts: {{quest_place}} | the wheel's been dead a month
    ### reply: Head for {{quest_place}}. The wheel's been dead a month. Go armed.

The engine substitutes the real place name after generation, so the displayed fact is
exact even if the model would have paraphrased it. Tokens: `{{quest_place}}` for
`quest` and `warn`, `{{item}}` for `trade`, `{{rumor_who}}` for `rumor` and `gossip`.
15% of all samples.

**paraphrase mode** — the subject is plain prose and the reply must carry it:

    ### facts: the old mill on the weir | the wheel's been dead a month
    ### reply: The old mill on the weir. The wheel's been dead a month. Go armed.

Used when the fact is free text or when a paraphrase is acceptable. 85% of samples.

Both modes are trained, so the engine can choose per fact: slot when a proper noun must
survive verbatim, paraphrase when the wording may vary.

**Rule the model is trained on: the reply carries what the facts line gave it.** The
detail is context, not an obligation - a reply may echo it ("The wheel's been dead a
month") or use it as flavour. A rumour carries three things and the reply carries
whichever of them the frame uses: who, where, and the hearsay itself:

    ### facts: {{rumor_who}} | the old mill on the weir | They have been seen at the weir after dark.
    ### reply: Word about {{rumor_who}}, at the old mill on the weir. They have been seen at the weir after dark. I did not listen.

Three fields, not two: "the old woman in the lane" and "the chapel on the hill" run
together into nonsense if you join them with "at". Every generated turn records
exactly which values it must carry, in its `required` field, so the corpus is
self-describing and checkable without re-deriving the format.

## Intents

| Intent | Fact carried | Typical use |
| --- | --- | --- |
| `greet` | where this NPC is (optional) | opening a conversation |
| `quest` | the next destination | handing over a quest lead |
| `rumor` | hearsay about a person or event | "have you heard?" |
| `gossip` | town talk about someone | social colour |
| `trade` | a good or service | merchant haggling |
| `warn` | a danger nearby | warning before travel |
| `refuse` | none | the NPC declines; must not invent |
| `farewell` | none | ending the exchange |
| `none` | none | the game has no fact; the NPC must deflect and invent nothing |

`refuse`, `farewell` and `none` exist to prevent the most damaging failure of a small
model: confabulating a location or a name when it has nothing to say. Their frames
carry no fact slot, and the generator rejects any reply that mentions a place, an
entity or an item from the pools.

## Voice, traits, accent

- `traits` are 2-4 behavioural words per role (`gruff`, `terse`), sampled 2-3 per sample.
- `accent` is orthographic and **consistent per role**: fisher drops g's (`goin'`,
  `somethin'`, `the divil`, `nowt`), beggar uses street slang (`ain't`, `'cos`),
  child stutters (`Th-th-the mill?`), priest and scholar use archaic diction,
  sailor uses nautical jargon, farmer uses rural speech. The generator carries the
  accent tag on the `### voice:` line; the orthography is in the frames and sayings.
- `### said:` examples are content-neutral: no names, no towns, no numbers. They
  demonstrate voice only. The generator rejects a reply that echoes a 6-gram from a
  shown example.

**The voice standard.** Every line in the banks was rewritten to strip the
rhetorical scaffolding that makes machine-written dialogue: antithesis punchlines
("Everything has a price, and some things have two"), chiasmus ("Good stock moves
fast. Better stock moves faster"), self-correction for effect, "not X, but Y"
decoration, closing verdicts, proverbs, rhythm triples, and decorative adverbs
("verily", "methinks", "prithee"). NPCs talk about price, place, weather and work,
one thought per line, with uneven sentence lengths. Some lines are dull on purpose.
The rules and before/after pairs are in `tools/sft/banks/_SCHEMA.md`; the generator
enforces the mechanical half of them (banned words, ASCII, word limits, slot
placement) but the rhetorical half is a judgement call, and it is the one that
mattered.

## Engine-side inference (not part of the model)

1. Sample K = 4-8 candidates (short replies, so this is cheap once the decoder cache
   exists — see `docs/v5-train-plan.md` §1k).
2. Verify each candidate: contains the token or the subject phrase when required; no
   forbidden names or numbers; 1-3 sentences; within length bounds.
3. Take the first candidate that passes; optionally re-rank with a per-role heuristic
   (length, presence of the voice tag words).
4. Substitute `{{...}}` tokens with the real values. Optionally JSON-wrap the result
   in the engine. **Do not ask the model to emit JSON**: structure stays the engine's
   job, the model writes language only.

## Files and measured size

| Path | What |
| --- | --- |
| `tools/sft/banks/<role>.json` | 18 authored voice banks, 54-60 frames each (the source of truth) |
| `tools/sft/banks/_SCHEMA.md` | the authoring contract, including the voice rules |
| `tools/sft/gen_rpg_sft.py` | generator + validators (`--check-banks`) |
| `tools/sft/gen_prosium_ambient.py` | second, **teacher-model** generator for ambient NPC dialogue; see "Ambient NPC dialogue" below |
| `tools/sft/data/prosium_ambient_seed_54.jsonl` | 54 authored gold seed rows, 13 biomes, shown to the teacher as few-shot examples |
| `tools/sft/test_gen_prosium_ambient.py` | stdlib `unittest` regression suite for the ambient generator |
| `data/processed/sft/rpg_npc_sft.jsonl` | train split: **8,925 rows** |
| `data/processed/sft/rpg_npc_sft_eval.jsonl` | held-out split: **435 rows** (5%, de-duplicated against train) |
| `data/processed/sft/rpg_npc_sft.manifest.json` | counts and seed |
| `docs/rpg-npc-sft-examples.md` | two prompts per role, for reading |

Measured on the generated files: 18/18 roles in both splits, 93% of train prompts
distinct, 56% of replies distinct (the rest are the same frame over a different fact),
0 rows non-ASCII, 18,699 required values of which 0 missing and 0 duplicated, 0 eval
rows sharing text with train. 4.07 MB of text. 63% of samples are single-turn, the
rest 2-4. Intent mix is close to uniform: rumor 1.1k, greet 1.0k, farewell 1.0k,
warn 1.0k, gossip 1.0k, trade 1.0k, refuse 1.0k, quest 1.0k, none 0.9k.

Regenerate with:

    uv run python tools/sft/gen_rpg_sft.py --per-role 520 --seed 1337
    uv run python tools/sft/gen_rpg_sft.py --check-banks

## Validation performed at generation time

Every generated sample is rejected and resampled unless it passes all of:

- reply is ASCII, no digits, no unfilled slots, 1-3 sentences, <= 40 words,
  leading capital, terminal punctuation;
- the subject appears in the reply, exactly once;
- a clause-valued slot (detail, hearsay) is not spliced into the middle of a clause
  and does not hang off a preposition ("for the last three who went that way did not
  write" is not English);
- no proper noun outside the role's own name (catches invented places and people);
- no place, entity or item from the fact pools appears in a factless intent;
- no 6-gram shared with a shown `### said:` example.

About 17% of draws are rejected and resampled; the rest become samples.

Bank-level checks: required intents, >= 6 frames each, >= 12 sayings, a subject slot
in every fact-bearing frame, both a subject and a hearsay slot in every rumour frame,
`{fact}` absent from the factless intents, ASCII, no digits, no proper nouns in
authored text, no duplicate frames or sayings, no trait word shared by two roles, and
no frame where a word follows `{rumor}` (the hearsay is a whole sentence, so a word
after it splices the sentence in half).

## Ambient NPC dialogue (teacher-model generator, added 2026-12-09)

`tools/sft/gen_prosium_ambient.py` is a **second, independent** generator that produces
ambient NPC data for the same SFT stage: overheard barks, two-speaker scenes and derived
`next_turn` slices. It is not part of the `### role:` grammar above and shares no code with
`gen_rpg_sft.py`.

- **Method.** A scenario card (Scene / Mood / Topic / Cast) is built procedurally from 13
  biome specs, appended to 2-3 few-shot pairs drawn from the 54 gold seeds, and sent to any
  OpenAI-compatible chat endpoint. The teacher's reply is then validated (alternation,
  cast-only speakers, ASCII, length, and an anti-slop pattern list) and only rows that pass
  are written. Rejected rows are counted by reason and dropped, so `--count` is the number
  *accepted*, not the number requested.
- **Dependencies.** Standard library only, so it does not need the torch environment; it
  still runs under the repo rule `uv run python tools/sft/gen_prosium_ambient.py ...`.
- **Output** is engine/SFT data and must go to `data/processed/sft/` (gitignored). Every
  emitted row carries `"split": "sft_only"`, matching the dialogue-set convention.
  **Never pretrain on it.**
- **The teacher model writes the text**, so unlike the hand-authored banks this corpus does
  carry a licence/provenance question for any upstream endpoint.

**Validation.** `validate_dialogue` splits slop rules into **hard** (reject) and **soft**
(warn only, via `find_soft_warnings`). The hard list is deliberately high-precision: the
first version rejected ordinary speech — `not until`, `that old lantern`, `Two silvers? No,
I will walk`, `in the end` — as slop. Regression cases for both directions live in
`run_self_test`, which the script now runs before every invocation (`--self-test` runs it
and exits). It asserts 54/54 gold seeds, all 70 derived `next_turn` rows, 7/7 natural-speech
lines pass and 7/7 slop traps fail.

`next_turn` completions are validated as **one bare quoted utterance** (the prompt already
ends on `<Speaker>:`), with the speaker read from the prompt's last line and checked against
the cast. Before this, all 9 gold `next_turn` rows were rejected (`scene_lines=1`, then
`bad_line_format`).

Titled Cast entries ("Master Brigg") accept an unambiguous bare last-name speaker ("Brigg:")
as an alias, canonicalised back to the full name in the emitted row. Titled names appear in
the seed because the gold rows write the honorific in the spoken line.

Repo-specific behaviour layered on top of the generator:

| Change | Why |
| --- | --- |
| `"split": "sft_only"` on every emitted row | the repo's structural tag for SFT-only data |
| `wardwright` role renamed from `senior wardwright` | a comma in the cast line makes the speaker regex unmatchable, so every card drawing that role was rejected |
| second speaker may share an initial with the first | only an exact repeat breaks the format |

**Known limits, measured and not fixed:**

- `word_chain` reports only chains of **5+ letters**. The bounded form
  `([a-zA-Z]{5,})` misbehaves in this position on Python 3.12.3 as installed here
  (`fullmatch("[a-zA-Z]{5,}", "fear")` returns `None` while `"dread"` matches), so the
  capture is unbounded and the length rule is applied in `find_soft_warnings` instead.
- Soft warnings never reject a row; they are counted per progress line
  (`soft_warns={...}`) during generation and reported on the seed file by `run_self_test`.

    uv run python tools/sft/gen_prosium_ambient.py --seed tools/sft/data/prosium_ambient_seed_54.jsonl --self-test
    uv run python tools/sft/gen_prosium_ambient.py --seed tools/sft/data/prosium_ambient_seed_54.jsonl --dry-run 5
    uv run python tools/sft/test_gen_prosium_ambient.py
    OPENAI_API_KEY=... uv run python tools/sft/gen_prosium_ambient.py \
        --seed tools/sft/data/prosium_ambient_seed_54.jsonl \
        --out data/processed/sft/ambient_npc_5k.jsonl --count 5000 --workers 8 --derive-next-turn

No rows have been generated yet; only the self-test, dry run and stubbed-endpoint tests have run. The 54 gold seed rows were corrected on 2026-12-09 to name titled speakers in full (11 rows); the seed is a fixture and is never trained on.

## How to train on it (not yet done)

- Loss masked to the bytes after `### reply:` only; the prompt (role, voice, examples,
  player line, intent, facts) is context.
- Short schedule, low LR (1e-5 to 5e-5), 1-3 epochs, no new architecture. The base
  model already has the language; this teaches format and role-to-register mapping.
- Mix with a small slice of pretraining data (say 10-20%) to avoid over-fitting the
  narrow reply register, and evaluate held-out bpb on **this** corpus as well as on
  FineWeb/Gutenberg to catch catastrophic narrowing.
- Evaluate three things separately: (a) held-out bpb on this corpus, (b) whether the
  reply carries the fact (string match on the subject), (c) whether the reply sounds
  like the role (human read of 50 samples per role). (b) is the one that matters for
  the game; (a) alone will not tell you much.

## Known limits

- The data is template-generated from authored banks, so it is **voice-consistent but
  linguistically narrow**. It teaches the format, the role-to-register mapping and
  fact delivery; it does not add range. Broader phrasing should come from the
  pretraining corpus, and if the model turns out too stiff, a teacher-model pass over
  the same grammar would add variety.
- The generator's pools (24 places, 12 rumours, 20 items, 6 accented roles) are the
  only world this corpus shows. Expanding them is cheap: extend the lists in
  `tools/sft/gen_rpg_sft.py`.
- `{player}` and `{npc_name}` slots are filled with generic text ("traveler") or a
  fixed name per role, so the corpus does not teach the model to use a supplied
  character name. That needs a second pass with real names.
- No JSON training data, by design. If the engine later wants model-native JSON, use
  grammar-constrained decoding and train a separate small JSON variant rather than
  mixing it into this corpus.
- The corpus is written by hand, not by a model, so it carries no licensing or
  provenance question — but it also carries no synthetic-data diversity. Both are
  worth stating plainly in any write-up.
