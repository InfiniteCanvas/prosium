# RPG NPC voice-bank format

One JSON file per role: `tools/sft/banks/<role>.json`.
Consumed by `tools/sft/gen_rpg_sft.py`. Do not hand-edit generated data — edit the bank.

## Purpose

SFT data for H-NeNeNet so that a 100M byte-level model can render a short NPC reply
that (a) carries a game-supplied fact and (b) sounds like that NPC's role.
Prompts look like:

    ### role: blacksmith
    ### voice: gruff, terse
    ### said: "Cold iron. Cold hands. You want blade, you pay first."
    ### player: Where next?
    ### intent: quest
    ### facts: {{quest_place}} | the wheel's been dead a month
    ### reply:

The model must continue after `### reply:`.

## File format

```json
{
  "role": "blacksmith",
  "traits": ["gruff", "terse"],
  "accent": {
    "name": "none",
    "trait": "",
    "note": "plain trade speech, no accent"
  },
  "voice_notes": "one line for humans, why this voice reads the way it does",
  "sayings": ["...", "..."],
  "frames": {
    "greet":   ["..."],
    "quest":   ["..."],
    "rumor":   ["..."],
    "gossip":  ["..."],
    "trade":   ["..."],
    "warn":    ["..."],
    "refuse":  ["..."],
    "farewell": ["..."],
    "none":    ["..."]
  }
}
```

### `traits`
2-4 words, comma-free. Short and behavioural, not psychological:
`"gruff", "terse"` good; `"a bitter man who resents the tax collector"` bad.
The generator prints them on the `### voice:` line and samples 2-3 of them per sample.

### `accent`
- `name`: `none` or a short slug (`irish`, `sailor`, `archaic`, `stutter`, `cockney`, ...).
- `trait`: the phrase appended to the `### voice:` line, e.g. `"drops g's"`, `"stutters"`,
  `"archaic"`. Empty string when `name` is `none`.
- `note`: human description of the accent for debugging.

**Accent is orthographic and must be consistent**: the same spelling rule in every
frame and saying for that role. Write the accent directly into the text. Example,
`irish`: `goin'`, `the divil`, `nowt`, `'tis`. Example, `stutter`: `Th-th-the mill?`.
The generator does **not** transform text; it only carries the label.

### `sayings`
12-20 lines. These become the `### said:` few-shot examples in the prompt, and they
must be **content-neutral**: no names, no towns, no specific locations, no numbers.
They demonstrate voice only. Any noun a saying needs must come from a slot.
Each saying <= 20 words, 1-2 sentences, ASCII only.

### `frames`
Reply templates, 5 or more per intent (all 9 intents required).
Each frame <= 30 words, 1-3 sentences, ASCII only, no digits.

## Slots

Only these tokens may appear in frames:

| Slot | Meaning |
| --- | --- |
| `{fact}` | the subject of this turn's fact: the place a quest lead or warning points to, the item being traded, the NPC's own location for a greeting. For a rumour it is the *where* of the talk |
| `{detail}` | the fact's authored detail, e.g. `the wheel's been dead a month` |
| `{rumor}` | the hearsay itself, as a complete sentence (`They have been asking about the road.`). It must end the clause it sits in |
| `{rumor_who}` | the *who* of a rumour: the person the talk is about |
| `{item}` | an item name |
| `{player}` | how the NPC addresses the player |
| `{npc_name}` | the NPC's own name |

`{fact}` must appear in every `greet/quest/rumor/gossip/trade/warn` frame — the fact has to
land in the reply. It must **not** appear in `refuse`, `farewell` or `none` frames.

A rumour carries three things, and the facts line is written
`<who> at <where> | <hearsay>`. A frame for a rumour or gossip intent should use
`{rumor_who}` for the person and `{fact}` for the place, plus `{rumor}` or `{detail}`
for the hearsay. `{rumor}` expands to a whole sentence, so nothing may follow it
except `.`, `!`, `?` or a comma.

## Hard rules (a validator checks every bank and every generated sample)

1. ASCII only: no curly quotes, no en/em dashes, no ellipsis character, no non-ASCII letters.
2. No digits anywhere.
3. No proper nouns in authored text: no town names, no character names, no invented places.
   The only capitalised words allowed are at the start of a sentence, `I`, and `Mm`/`Ay`/`Aye`.
4. Every `{{...}}` token, if used literally in a frame, must appear exactly once, unchanged.
5. `sayings` must not overlap the `frames` (no repeated sentence).
6. Frames in the same intent must not be near-duplicates of each other.

## Intents

| Intent | Situation |
| --- | --- |
| `greet` | opening an exchange; fact = who/where this NPC is |
| `quest` | given a destination to hand over |
| `rumor` | told a piece of hearsay about a person or event |
| `gossip` | social chatter about someone in the town |
| `trade` | offered goods or a service |
| `warn` | told of a danger nearby |
| `refuse` | asked something outside their business; they decline |
| `farewell` | ending an exchange |
| `none` | the game supplied no fact; the NPC must deflect, inventing nothing |
