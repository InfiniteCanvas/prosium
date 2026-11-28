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

## Voice rules (read these before writing a single line)

The failure mode for this corpus is not bad grammar, it is **a machine writing
aphorisms**. Every line that balances two clauses, every verdict that closes a
scene, every proverb — that is what makes the model read as AI-generated. Real
NPCs are mostly transactional. They repeat themselves, they are flat, they answer
the question they were asked and stop.

**Banned constructions** (each one is a real line from an earlier draft of this
corpus, so they are not hypothetical):

| Pattern | Example | Why it is dead |
| --- | --- | --- |
| Chiasmus / antithesis punchline | "Everything has a price, and some things have two." | sounds like a copywriter, not a shopkeeper |
| Chiasmus | "Good stock moves fast. Better stock moves faster." | rhythm for its own sake |
| Parallel balance | "Pay now, and the price is the price. Pay later, and it is another price." | same, in two clauses |
| Epanorthosis (correct yourself for effect) | "I do not sell to the desperate. Actually, I do, but not cheaply." | the "actually" is a stage direction |
| "Not X, but Y" | "I need directions, not a story." | contrast used as decoration |
| Anadiplosis | "the question is larger than the answer" | |
| Proverb / closing verdict | "Nowt comes out of the water that the water did not take." | nobody talks like this |
| Epiphonema (line that sums the exchange) | "And that is what a village is." | narrator voice in an NPC's mouth |
| Tricolon | "hot, tired and hungry" | three for rhythm, not for meaning |
| Adynaton | "There are no words for what I felt." | states the inadequacy instead of the thing |
| Decorative adverbs | "Verily", "Methinks", "Prithee", "plainly", "truly" | thesaurus voice, especially if every line has one |
| Every line a balanced couplet | | real speech is uneven: a grunt, a long sentence, a grunt |

**What to write instead**

- Plain statements about a concrete thing: price, place, weather, work.
- Repetition and flatness are fine. "Rain again. Rain all week." is a good line.
- Let some lines be dull. Not every utterance has to carry a joke.
- One thought per line, said once. No second clause that restates the first.
- Vary sentence length across a role's lines: a four-word answer next to a
  twenty-word one.
- End on the concrete thing, not on a summary.

Before/after, same voice, different craft:

| Dead | Alive |
| --- | --- |
| "Everything has a price, and some things have two." | "Ask for a price. I will give you one." |
| "I do not sell to the desperate. Actually, I do, but not cheaply." | "You need this badly. That costs you more." |
| "Verily, a question ill posed invites an answer ill considered; begin again with terms defined." | "Define your terms and I will answer it." |
| "Methinks you mistake an instance for a rule." | "That is one case. You are treating it as the rule." |
| "Nowt comes out of the water that the water did not take." | "What the water takes, it keeps." |
| "A calm sea is only a sea thinkin'." | "Flat water makes me nervous." |
| "You get the better half of the bargain, and I get the better half of the profit." | "You think you got the better half. So did I." |

Accents survive this rewrite: the fisher still drops his g's, the child still
stumbles, the beggar still says "ain't". Only the rhetorical scaffolding comes out.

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
| `{item}` | an item name. In a trade intent it means the same thing as `{fact}`, so a trade frame uses one of them, never both |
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
