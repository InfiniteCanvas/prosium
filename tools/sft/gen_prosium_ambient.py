#!/usr/bin/env python3
"""
Procedural scenario card builder + teacher-LLM generator + anti-slop validator
for prosium ambient NPC dialogues, single barks, and multi-turn exchanges.

Zero external dependencies (stdlib only). Works with any OpenAI-compatible
chat completions endpoint (vLLM, Ollama, llama.cpp, DeepSeek, GLM, MiniMax,
OpenRouter, Gemini OpenAI-compat, etc.).

The 54 gold seed rows live in `tools/sft/data/prosium_ambient_seed_54.jsonl`. They are
shown to the teacher model as few-shot examples and are **never** fed back into training
rows; the generator only emits newly generated completions.

`--self-test` (or any other run: it always runs first) asserts that 54/54 gold seeds,
every derived next_turn row, seven natural-speech lines and seven slop traps validate as
intended, and exits non-zero otherwise.

Examples:
  # 1) Inspect procedural cards & verify seed file without API calls:
  uv run python tools/sft/gen_prosium_ambient.py \
      --seed tools/sft/data/prosium_ambient_seed_54.jsonl --dry-run 5

  # 2) Generate 5,000 rows (plus derived next_turn slices) with 8 workers:
  #    Output goes to data/processed/sft/ (gitignored); it is SFT/engine data, never
  #    pretraining data.
  OPENAI_API_KEY=... uv run python tools/sft/gen_prosium_ambient.py \
      --seed tools/sft/data/prosium_ambient_seed_54.jsonl \
      --out data/processed/sft/ambient_npc_5k.jsonl \
      --base-url https://api.openai.com/v1 \
      --model gpt-4o-mini \
      --count 5000 --workers 8 --derive-next-turn
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# =============================================================================
# 1. Anti-Slop System Prompt (exact user rules + format contract)
# =============================================================================

SYSTEM_PROMPT = """You write grounded, natural spoken ambient dialogue for a dark-leaning, low-to-mid fantasy RPG.
You will receive a compact scene card with Scene, Mood, Topic, and Cast. Output ONLY the spoken dialogue lines.

## output contract
- Format every line strictly as: SpeakerName: "Spoken line."
- Use ONLY the exact speaker names given in Cast. When Cast includes a titled speaker (e.g., Master Brigg, Brother Aldous, Sexton Oswin), write the full name and title exactly as given in Cast.
- Pure spoken dialogue only. Zero narration, zero stage directions, zero asterisks, zero parentheticals outside quotes.
- Pure ASCII punctuation only (use straight quotes " and ', plain hyphens or --).
- Keep lines terse and speakable aloud (1 to 2 sentences per turn).
- Ground the dialogue in concrete facts, names, items, and prices from Topic without parroting the header verbatim.
- When Mood includes archaic or antiquated, use restrained period-flavored cadence and phrasing -- grounded and clear, never theatrical "forsooth/verily" parody.
- For multi-turn ambient scenes, write 5 to 7 alternating turns. For single-bark scenes (1 speaker in Cast), write exactly 1 line.

## anti-slop
goal: I trust our scene to carry its own weight, writing grounded, natural prose without theatrical rhetoric, false retractions, or unearned familiarity.

### sentence craft
- false retractions: I state the true scale immediately ("thousands of lines filled the screen", instead of "hundreds, no, thousands").
- double negatives: I affirm sensations directly ("the touch felt warm", instead of "not unpleasant" or "not unwelcome").
- unearned familiarity: I name sensory details directly, without demonstrative pointers ("a hollow ache pulled behind his ribs", instead of "that familiar ache" or "that specific look").
- word-chaining: I open on a fresh subject or thought, instead of repeating the last sentence's final word ("...felt fear. Fear that...").
- self-answering questions: I narrate events directly, instead of answering my own rhetorical questions ("he returned to settle the debt", instead of "why had he returned? to find closure.").
- gesture commentary: I trust the gesture without labeling it ("a clear sign of shame"); close POV can add what the gesture doesn't tell us.
- adjective stacking: I choose the single most textured word, instead of stacking three parallel adjectives or synonyms.
- indescribability claims: I describe the physical scene directly, instead of declaring that words or language cannot capture the moment.

### cadence and endings
- trailer lines: I cut cheap cliffhangers at paragraph ends ("or so he thought", "little did they know").
- endings: I end a paragraph on what happens in it.
- jokes: a joke lands where the scene leaves room for it.
- turn endings: I conclude turns on a live physical beat, an unanswered line, or a held breath, rather than sweeping thematic summaries ("ultimately, it proved...").
- sentence variety: I vary sentence length with the scene, connecting related beats without repetitive chanting or overloaded chains.
"""

# =============================================================================
# 2. Combinatorial Fantasy Lexicon & Biome Pools (13 Biomes)
# =============================================================================

NAMES = [
    "Maren", "Tovik", "Haldor", "Brenna", "Sela", "Oren", "Jasko", "Nira",
    "Garrik", "Lida", "Pella", "Tomas", "Razi", "Corin", "Durn", "Fen",
    "Yenna", "Kel", "Bram", "Hessa", "Wilem", "Mira", "Rorek", "Talia",
    "Jori", "Petrin", "Eda", "Soren", "Vaelen", "Lyra", "Solen", "Calder",
    "Morra", "Kael", "Tessa", "Marek", "Orval", "Senna", "Ivor", "Daria",
    "Thale", "Nessa", "Ren", "Pip", "Korran", "Vex", "Brigg", "Salka",
    "Tove", "Noll", "Perrin", "Fenna", "Aldric", "Hass", "Miki", "Orla",
    "Dax", "Tamsin", "Rell", "Wren", "Varo", "Kess", "Sabina", "Gant",
    "Drel", "Benni", "Mava", "Joren", "Hal", "Rona", "Bera", "Caelum",
    "Tovin", "Odo", "Lin", "Kade", "Isolde", "Cassian", "Bramwell", "Pike",
    "Dain", "Pipp", "Vora", "Olin", "Kaelin", "Tor", "Cob", "Rowan",
    "Marta", "Yule", "Sani", "Daric", "Skar", "Vella", "Rook", "Tegg",
    "Alric", "Bryn", "Cora", "Davan", "Elke", "Farn", "Gilda", "Hark",
    "Ilsa", "Jarek", "Kira", "Lorn", "Mina", "Nevin", "Oskar", "Pria",
    "Quin", "Rina", "Stig", "Torin", "Ulfa", "Vance", "Willa", "Yorik",
    # Expanded pool (240+ single-word names)
    "Aeliana", "Aldous", "Alwin", "Ansel", "Arden", "Arlen", "Astrid", "Avel",
    "Baird", "Balin", "Bartholomew", "Bastian", "Beatrix", "Bertram", "Bess", "Birgit",
    "Boden", "Boyd", "Brecht", "Brigid", "Caleb", "Carver", "Caspian", "Cedric",
    "Celia", "Chadwick", "Clement", "Clovis", "Colm", "Conrad", "Corwin", "Cuthbert",
    "Cyrus", "Dagmar", "Dalton", "Damian", "Deirdre", "Dempsey", "Denton", "Dorian",
    "Dugal", "Duncan", "Dunstan", "Eamon", "Edith", "Edmund", "Edric", "Egbert",
    "Einar", "Elden", "Eleanor", "Elspeth", "Emlyn", "Emmett", "Enid", "Erich",
    "Erwin", "Ethelwyn", "Ewan", "Fabian", "Falk", "Fenton", "Fergus", "Fletcher",
    "Florian", "Freya", "Gale", "Gareth", "Gavin", "Gideon", "Godwin", "Gower",
    "Gretta", "Griffin", "Grim", "Gudrun", "Gunnar", "Hakon", "Hamish", "Harlan",
    "Hart", "Havel", "Hawke", "Hector", "Hedda", "Helena", "Henrik", "Hilda",
    "Holger", "Hubert", "Hugh", "Humphrey", "Ida", "Ingrid", "Inigo", "Irma",
    "Jasper", "Jocelyn", "Jonas", "Judith", "Julian", "Kendra", "Kenric", "Kestrel",
    "Kettle", "Kieran", "Konrad", "Laird", "Lambert", "Lantern", "Lark", "Laurence",
    "Leif", "Leland", "Lenora", "Leopold", "Linnea", "Lionel", "Lothar", "Lucian",
    "Ludlow", "Lukas", "Mab", "Madge", "Magnus", "Malachi", "Malcolm", "Margery",
    "Marlow", "Martin", "Mathilda", "Maude", "Merle", "Merrick", "Mildred", "Milo",
    "Moira", "Morgan", "Morwen", "Myles", "Naomi", "Ned", "Nestor", "Niamh",
    "Nicodemus", "Nigel", "Nora", "Norbert", "Norman", "Odette", "Olaf", "Orson",
    "Osric", "Oswald", "Oswin", "Otis", "Otto", "Percival", "Peregrine", "Petra",
    "Phineas", "Prudence", "Quentin", "Radulf", "Raff", "Ragnar", "Ralph", "Randal",
    "Ranulf", "Redwald", "Reginald", "Reynard", "Rhodri", "Roderick", "Roland", "Rosamund",
    "Rowena", "Rupert", "Ruth", "Samson", "Seamus", "Sebastien", "Selwyn", "Seren",
    "Sigrid", "Silas", "Simon", "Sorenna", "Stefan", "Swithin", "Sybil", "Sylvester",
    "Thaddeus", "Theobald", "Thomasin", "Thorsten", "Tibalt", "Titus", "Tobias", "Tristan",
    "Ulric", "Una", "Upton", "Ursula", "Valerian", "Vesper", "Victor", "Vitus",
    "Walden", "Walter", "Ward", "Warner", "Wendell", "Werner", "Wilfred", "Wulfric",
    "Wymond", "Xander", "Ygraine", "Yorick", "Ysabel", "Zeph", "Zora",
]

TITLES_BY_BIOME: dict[str, list[str]] = {
    "market_haggling": ["Master", "Mistress", "Goodman", "Goodwife", "Factor", "Alderman"],
    "tavern_gossip": ["Goodman", "Goodwife", "Old", "Sergeant", "Corporal", "Master"],
    "mage_immaterial": ["Magister", "Master", "Mistress", "Archivist", "Elder", "Scribe"],
    "blacksmith": ["Master", "Forgemaster", "Sergeant", "Old", "Goodman", "Warden"],
    "stables": ["Master", "Mistress", "Sir", "Dame", "Goodman", "Captain"],
    "herbalist": ["Goodwife", "Goodman", "Mistress", "Sister", "Old", "Elder"],
    "alchemist": ["Master", "Mistress", "Magister", "Factor", "Elder", "Doctor"],
    "hospital": ["Chirurgeon", "Sister", "Brother", "Father", "Matron", "Captain"],
    "church": ["Brother", "Sister", "Father", "Prior", "Sexton", "Deacon"],
    "noble_district": ["Lady", "Lord", "Dame", "Sir", "Steward", "Factor"],
    "guard_post": ["Sergeant", "Corporal", "Captain", "Warden", "Watchman", "Master"],
    "road_peddler": ["Goodman", "Goodwife", "Old", "Master", "Mistress", "Brother"],
    "road_bandits": ["Captain", "Old", "Sergeant", "Corporal", "Warden", "Black"],
}

PLACES = [
    "Ashford Weir", "Cragpass", "Hollowfen", "Saltmere", "Dunford", "Velmar",
    "Cinderfen", "Tallowgate", "Greywater", "Oakhaven", "Kestbridge",
    "Barrowheath", "Vellen Quay", "Ironford", "Redwick", "Mirewatch",
    "Blackburn Mill", "Coldstone Ford", "Briarhold", "Siltport",
    "Alderwick", "Amberwell", "Barrowdowns", "Bitterwater", "Blackmoor",
    "Bleakspire", "Bramford", "Brinehaven", "Chalkwell", "Cinderbrook",
    "Cloister Reach", "Copperford", "Crowfoot Fen", "Dampier Lock", "Dornish Reach",
    "Duskhollow", "Eastmere", "Elderbridge", "Fallowfield", "Fenwick Cross",
    "Flintlock", "Frostford", "Gallowglass", "Gilded Weir", "Gorsebarrow",
    "Gravesend Lock", "Gravelines", "Harrowgate", "Highmoor", "Houndsditch",
    "Kestrel Crag", "Kilnford", "Lantern Quay", "Larkspur", "Leadenhall",
    "Limekiln", "Longfen", "Lowthwaite", "Marlow Crossing", "Mossvale",
    "Nettleford", "Northpost", "Oakharrow", "Oldhaven", "Osterley",
    "Peatbank", "Pewtergate", "Pikewater", "Quarrybridge", "Rainham",
    "Ravenstone", "Reedwater", "Rimegate", "Rookery End", "Rushford",
    "Ryecombe", "Sablemere", "Sedgewick", "Shingleport", "Silverton",
    "Slateford", "Sootbank", "Southquay", "Spirehold", "Stanton Lock",
    "Stonebridge", "Swallowfen", "Tannery Reach", "Thornbarrow", "Timberwell",
    "Tollbridge", "Vesper Gate", "Wainwrights", "Watchbarrow", "Westweir",
    "Whetstone", "Willowford", "Windermere", "Woadmill", "Yewhollow",
]

TIME_WEATHER = [
    "at dawn, breath pluming in cold air",
    "at dusk, sleet tapping the shutters",
    "at midday, dust hanging in slant sunlight",
    "late evening, rain drumming on slate",
    "under low fog, lanterns haloed in damp",
    "near closing bell, wind rattling the signboard",
    "after a squall, mud glistening on cobbles",
    "in dry winter chill, chimney smoke hanging low",
    "before first light, frost glazing the sill",
    "at mid-morning, gulls wheeling under grey cloud",
    "in heavy drizzle, gutters chattering over stone",
    "at vesper bell, woodsmoke drifting low across the yard",
    "past midnight, frost creaking in the roof timbers",
    "under a bruised sky, gusts snapping canvas ropes",
    "in pale thaw, meltwater trickling down the steps",
    "near high noon, heat wavering off the slate",
    "at lantern-lighting, damp mist rising from the ditch",
    "through biting east wind, shutters latched tight",
    "after market close, ash blowing across empty stalls",
    "in flat grey overcast, bells carrying across the water",
    "before the second watch, drizzle turning to sleet",
    "at the slack tide, brine mist hanging around the pilings",
    "in still autumn air, dead leaves scraping the threshold",
    "under thin winter sun, puddles skimmed with new ice",
    "at curfew horn, torches smoking along the wall",
    "in muggy storm-haze, thunder muttering past the ridge",
    "just past noon, wagon wheels squeaking in dry ruts",
    "at cockcrow, wet straw steaming by the doorway",
    "under steady rain, canvas sagging beneath puddles",
    "in sharp frost, iron latches biting bare fingers",
    "near twilight, crows settling loud in the bare elms",
    "between squalls, pale glare breaking off wet roofs",
    "before matin bell, tallow smoke clinging to the stone",
    "at the turn of afternoon, chill creeping up from the river",
    "in sultry heat, flies buzzing thick around the barrels",
    "under scudding clouds, oil lamps swaying on hooks",
]

SCENE_DETAILS = [
    "a tallow dip sputtering in a draught",
    "tarred rope coiled beside a scarred bench",
    "salt-stained boots scraping grit on the step",
    "an iron kettle muttering over dying coals",
    "chalk tallies smudged across a wooden post",
    "wet wool steaming near the brazier",
    "rusty scales swinging slightly in the breeze",
    "a chipped stoneware jug resting by an elbow",
    "beeswax drippings crusted along the ledger edge",
    "a stray hound nosing an empty sack",
    "cracked crates stacked three-high by the wall",
    "oilcloth flapping loose at one brass grommet",
    "cold tea gone grey in a pewter mug",
    "slate dust smeared across both cuffs",
    "an unlatched shutter knocking at odd intervals",
    "bent nails arranged in neat rows on a cloth",
    "a brass bell-pull tarnished green with damp",
    "shavings of cedar curling around a stool leg",
    "dried mud flaking from a heavy cloak hem",
    "wax seals heaped in a cracked wooden bowl",
    "a soot-blackened lantern hung low on a nail",
    "lead weights clinking softly inside a pouch",
    "stale oatcakes wrapped in stained linen",
    "a leather satchel buckled with twine",
    "water beading dark along freshly oiled oak",
    "dried herbs rustling from the low rafters",
    "a dented copper scoop resting in coarse grain",
    "charcoal smudges along a folded parchment",
]

TRAITS = [
    "blunt", "wary", "impatient", "dry", "thrifty", "proud", "weary",
    "observant", "cynical", "methodical", "curt", "guarded", "shrewd",
    "earnest", "irascible", "pedantic", "fussy", "restless", "stoic",
    "defensive", "calculating", "superstitious", "practical", "hoarse",
    "dour", "sharp-eyed", "tight-lipped", "amiable", "grumbling", "solemn",
    "frugal", "skeptical", "rash", "sardonic", "punctilious", "weathered",
    "quiet", "stubborn", "nervous", "brisk", "resentful", "patient",
    "suspicious", "gruff", "formal", "wry", "plainspoken", "vigilant",
]

ARCHAIC_MOODS = [
    "solemn, archaic",
    "stern, archaic",
    "dry, antiquated",
    "grave, archaic",
    "formal, antiquated",
    "hushed, archaic",
    "austere, archaic",
    "measured, antiquated",
]

ARCHAIC_BIOME_WEIGHT = {
    "church": 0.34,
    "noble_district": 0.30,
    "mage_immaterial": 0.28,
    "hospital": 0.22,
    "guard_post": 0.20,
    "blacksmith": 0.16,
    "alchemist": 0.16,
    "herbalist": 0.14,
    "stables": 0.12,
    "market_haggling": 0.10,
    "tavern_gossip": 0.10,
    "road_peddler": 0.10,
    "road_bandits": 0.08,
}

CURRENCIES = [
    "coppers", "silvers", "pennies", "groats", "shillings", "crowns", "farthings", "marks",
]

BIOME_SPECS: dict[str, dict[str, Any]] = {
    "market_haggling": {
        "scenes": [
            "Crowded fish-market stall under a patched canvas awning",
            "Torchlit curio booth in the lower bazaar",
            "Narrow cloth-dyers' alley with dyed wool hanging overhead",
            "Busy spice cart near the stone fountain",
            "Muddy timber-yard stall outside the east wall",
            "Steep cobbled spice-market below the brass clocktower",
            "Lamplit pawn-booth beside the harbour sluice",
            "Covered salt-shed row where fish-boxes stack beside the quay",
            "Copper-tinker's plank counter under the bridge arch",
            "Corner tallow-and-wax bench facing the leather-workers' court",
            "Sun-bleached linen stall crammed between two grain carts",
            "Cold meat-hook gantry at the edge of the morning shambles",
            "Tinware handcart parked beside the horse-trough",
            "Weigh-house veranda crowded with coopers and flax-sellers",
        ],
        "moods": [
            "brisk, sharp", "blunt, hurried", "playful, shrewd", "defensive, tense",
            "dry, skeptical", "wearied, persistent", "mocking, calculating", "cagey, polite",
        ],
        "roles_a": [
            "fishmonger", "curio dealer", "weaver", "spice peddler", "tinker", "tanner",
            "chandler", "glass-seller", "pelt-broker", "pewterer", "salt-factor", "rope-maker",
        ],
        "roles_b": [
            "carter", "scout", "innkeeper", "cook", "tailor's apprentice", "gambler",
            "sailor", "factor's clerk", "chandler's boy", "housewife", "steward", "riverman",
        ],
        "topics": [
            "Crate of {item}; asking {ask} {currency}, seller floor {floor}, buyer budget {bud}.",
            "Secondhand {item} with a hidden flaw; asking {ask} {currency}, seller floor {floor}, buyer trying to barter {barter} plus coin.",
            "Bundle of {item} claimed to be from {place}; asking {ask} {currency}, seller floor {floor}, buyer doubts the hallmark.",
            "Slightly damp sack of {item} before closing bell; seller starts at {ask} {currency}, buyer offers {bud} take-it-or-leave-it.",
            "Matched pair of {item}; buyer wants one split off for {bud} {currency}, seller insists on {ask} for both.",
            "Dispute over short weight on {item} priced at {ask} {currency}; buyer lays {barter} on the scale as makeweight.",
            "Unclaimed pawn of {item} held since Michaelmas; broker demands {ask} {currency}, customer holds out at {bud}.",
            "Wholesale lot of {item} bound for {place}; asking {ask} {currency} on credit, buyer insists on {floor} cash down.",
        ],
        "items": [
            "salted river-eel", "iron-rimmed bridle", "madder-dyed wool", "Velmar pewter dice cup",
            "bog-oak planks", "black peppercorns", "whale-oil lantern", "silvered belt-buckles",
            "waxed storm-cloaks", "smoked mutton shanks", "tin-lined copper kettle", "tarnished silver signet",
            "pressed tallow candles", "hand-blown inkhorns", "braided hemp tow-rope", "pickled lampreys",
            "flax sailcloth bolts", "horned comb-sets", "glazed stoneware crocks", "wrought iron hinges",
        ],
        "barters": [
            "two blocks of beeswax", "a jar of clover honey", "three dried rabbit pelts", "a pair of bone dice",
            "a bundle of dried sage", "four yards of unbleached ticking", "a stoneware flask of cider",
            "half a wheel of hard goat cheese", "two spare horn spoons", "a coil of brass snare-wire",
            "a pouch of dried apple rings", "three tallow dips", "a tin spice-box", "one cured sheepskin",
        ],
    },
    "tavern_gossip": {
        "scenes": [
            "Smoky corner booth of the Rusty Plough",
            "Long oak bench near the taproom hearth",
            "Dim bar counter at the Broken Oar",
            "Crowded dice table beside the tavern stairs",
            "Warm hearthside table at the Green Stag",
            "Sawdust-strewn snug behind the Three Herrings",
            "Drafty porch bench outside the Ferryman's Rest",
            "Low-raftered cellar taproom at the Copper Tun",
            "Greasy trestle table near the kitchen hatch of the Bell and Flagon",
            "Quiet alcove beneath the stuffed pike at the Black Pike",
            "Bench by the ale-butts in the yard of the Old Maltster",
            "Window settle overlooking the river wharf at the Grey Gull",
            "Narrow galleried landing above the taproom of the Stag's Head",
        ],
        "moods": [
            "hushed, cynical", "boisterous, dry", "eerie, skeptical", "deadpan, gossipy",
            "wary, amused", "sour, conspiratorial", "tired, watchful", "sardonic, guarded",
        ],
        "roles_a": [
            "barmaid", "innkeeper", "wagon-driver", "retired peat-cutter", "cooper", "dockhand",
            "potboy", "ale-wife", "stable-hand", "boat-wright", "cellarman", "fiddler",
        ],
        "roles_b": [
            "off-duty watchman", "ferrywoman", "courier", "bowyer", "drover", "sellsword",
            "barge-mate", "quarryman", "tax-runner", "lamp-lighter", "tanner's journeyman", "pilot",
        ],
        "topics": [
            "Rumor that {rumor} near {place}.",
            "Banter about {mishap} and whether the watch will care.",
            "Hushed warning about {threat} spotted past {place}.",
            "Betting {ask} {currency} on whether the bailiff actually caught whoever was behind {rumor}.",
            "Comparing two conflicting stories about {mishap} outside the gate at {place}.",
            "Arguing over whether {threat} means ferries will stop running after dark.",
            "Grumbling about stale small beer and a peddler who paid in clipped {currency} before vanishing toward {place}.",
            "Low-voiced speculation on who bought silence after {rumor}.",
        ],
        "rumors": [
            "two tax clerks fled with a chest of stamped silver",
            "a guild factor paid a bargehand to hide a sealed crate under barley",
            "the toll-keeper vanished leaving his iron ledger open",
            "a traveling tinker is passing lead coins washed in tin",
            "the harbour master burned three manifests behind the customs shed",
            "a masked rider swapped saddlebags at the water-mill before cockcrow",
            "the prior's steward pawned two altar candlesticks to cover dice debts",
            "smugglers cut the iron river-chain with salt-acid three nights running",
            "an alderman's nephew bribed the gaoler with foreign gold",
            "the grain-factor hid mouldy oats under fresh barley sacks",
            "three river-pilots quit on the same morning without drawing pay",
            "the bell-founder's apprentice skipped town with the church copper",
            "a stranger bought every map of the upper fens in one afternoon",
            "a sheriff's warrant arrived sealed in black wax at dusk",
        ],
        "mishaps": [
            "a spooked pack-mule kicking over three sacks of rye flour",
            "a drunken knight challenging a barrel-maker to a wooden-sword bout",
            "a hedge-mage accidentally freezing the well-chain solid",
            "a brewer's dray losing a rear wheel right across the bridge tollgate",
            "the night-watch locking the bailiff inside his own woodshed",
            "two rival fishwives tipping a tub of live eels down the cellar steps",
            "an apprentice baker dropping forty loaves into the horse-trough",
            "the chimney sweep getting wedged halfway up the guildhall flue",
            "a goat eating half the tax-collector's parchment roll",
            "someone greasing the footbridge planks before the market rush",
            "an overloaded cider-butt bursting in the middle of the taproom",
            "the town crier losing his voice before reading the curfew notice",
        ],
        "threats": [
            "pale green marsh-lights drifting over drowned willows",
            "ridge-wolves stalking the salt-road caravans",
            "unmarked flatboats slipping past the river chain at night",
            "sinkholes opening along the old causeway after the rain",
            "pale hounds running mute along the dike wall before dawn",
            "rotting timbers under the east sluice groaning under high water",
            "strangers asking after old grave-stones near the crossroads",
            "grey river-fog that muffles bells within twenty paces",
            "robbers wearing stolen watch-tabards past the mile-post",
            "swamp-fever breaking out in the peat-cutters' huts",
            "broken ice jamming above the timber weir",
            "stray sparks drifting from the burning charcoal kilns",
        ],
    },
    "mage_immaterial": {
        "scenes": [
            "Chalk-dusted cloister bench outside the tower library",
            "Damp stone cellar with a cooling brass astrolabe",
            "Rooftop observatory with ink freezing in a small pot",
            "Quiet archive alcove smelling of vellum and ozone",
            "Ruined courtyard with frost forming inside a carved stone ring",
            "Vaulted scriptorium beneath an iron-framed skylight",
            "Octagonal threshold chamber lined with lead-glass jars",
            "Narrow timber balcony overlooking a silent tide-pool of ink",
            "Sunken stone cistern used for still-water scrying",
            "Slate-floored charting room cluttered with plumb-lines",
            "Drafty bell-loft housing cracked copper tuning forks",
            "Candle-lit study cramped with bound wax-tablets and brass dividers",
            "Moss-rimmed boundary stone beyond the collegiate wall",
        ],
        "moods": [
            "dry, empirical", "eerie, testy", "sharp, austere", "curious, wary",
            "methodical, impatient", "hushed, unsettled", "pedantic, guarded", "skeptical, calm",
        ],
        # No comma in a role: the validator's speaker pattern excludes commas.
        "roles_a": [
            "wardwright", "hedge-arcanist", "archivist", "chronomancer", "mortuary-mage",
            "astrolabist", "sigil-carver", "veil-watcher", "bound-clerk", "bell-cantor",
        ],
        "roles_b": [
            "apprentice theoretician", "collegiate scholar", "spirit-binder", "retired battle-mage",
            "junior scribe", "lantern-bearer", "tide-reader", "cartographer", "novice cantor", "glass-blower",
        ],
        "topics": [
            "Debating whether {phenomenon} comes from caster intent or simple phase tension in the immaterial.",
            "Arguing why {phenomenon} behaved strangely near {place} after the last storm.",
            "Disagreeing over whether {artifact} can anchor the immaterial or merely steady the caster's mind.",
            "Settling an overdue fee of {ask} {currency} for borrowing {artifact} without signing the vault ledger.",
            "Testing if {phenomenon} responds differently when measured beside iron rather than cold copper.",
            "Comparing field notes on {phenomenon} observed along the boundary stones at {place}.",
            "Warning against pairing {artifact} with wet slate during a new moon.",
            "Reviewing an apprentice's botched ward diagram that triggered {phenomenon}.",
        ],
        "phenomena": [
            "a soured threshold ward", "distorted reflections when scrying across running water",
            "thin seams leaking into mundane sleep", "unequal time-drift inside the veil",
            "a cold-flame lantern sipping from a ley-eddy",
            "compass needles spinning twelve degrees west before midnight",
            "frost tracing backwards along inked margin notes",
            "echoes arriving half a breath before the spoken word",
            "silver coin tarnishing black inside a sealed oak drawer",
            "shadow angles refusing to match the candle flame",
            "salt crystals growing upward out of dry porcelain",
            "a dead bell humming softly whenever iron passes the lintel",
            "milk curdling on the sill whenever a crossing bell rings",
            "smoke sinking flat across the flagstones instead of rising",
        ],
        "artifacts": [
            "Third-Age true-name lexicons", "cold-iron threshold pins",
            "sealed glass spirit-scales", "copper grounding rods",
            "quartz plumb-bobs from Velmar", "bone-inlaid astrolabe rings",
            "leaden prayer-scrolls", "cracked obsidian scrying-dishes",
            "silvered tuning forks", "wax-sealed boundary charters",
            "etched brass sight-vanes", "ashwood divining calipers",
            "chalk-inlaid slate tablets", "hollow glass wind-bulbs",
        ],
    },
    "blacksmith": {
        "scenes": [
            "Open smithy beside the tannery ditch, coke-fire roaring",
            "Back anvil of a guild forge, hammer-scale glittering on packed earth",
            "Low stone forge smelling of hot scale and burnt horn",
            "Soot-darkened shoeing shed facing the wagon-yard",
            "Bellows loft above a banked charcoal hearth",
            "Water-powered trip-hammer shed beside the millrace",
            "Cramped armourer's bench littered with shears and tin rivets",
            "Slag-heaped yard behind the guild ironmonger's gate",
            "Timber-framed farrier's bay warmed by two iron braziers",
            "Quench-trough corner thick with steam and oil-smoke",
            "Stone-walled bladesmith's shop hung with ash handles",
            "Grindstone lean-to beside the charcoal bin",
        ],
        "moods": [
            "focused, blunt", "tense, skeptical", "grumpy, hurried", "weary, exacting",
            "proud, prickly", "practical, terse", "gruff, amused", "guarded, steady",
        ],
        "roles_a": [
            "armorer", "weaponsmith", "forgemaster", "master smith", "farrier",
            "bladesmith", "locksmith", "nailsmith", "ironmonger", "kettle-mender",
        ],
        "roles_b": [
            "huntsman", "crossbowman", "caravan guard", "woodcutter", "militia sergeant",
            "watchman", "sellsword", "quarry foreman", "bailiff's man", "boat-builder",
        ],
        "topics": [
            "Re-forging {gear} using {metal}; smith quotes {ask} {currency}, buyer needs it before riding to {place}.",
            "Arguing whether {metal} will hold an edge against {foe} or snap in winter frost.",
            "Haggling over urgent overnight repairs to {gear}; smith demands {ask} {currency}, floor {floor}, buyer offers {bud}.",
            "Inspecting a cheap batch of {gear} brittle from cold-hammering and overheated quench oil.",
            "Trading old scrap iron and {ask} {currency} for fresh-tempered {gear} stamped with the guild mark.",
            "Diagnosing why {metal} cracked at the tang during the last tempering heat.",
            "Refusing to forge outlawed spiked {gear} without a watch captain's sealed tally.",
        ],
        "gear": [
            "a notched boar-spear", "twenty heavy bodkin arrows", "a split lamellar shoulder-plate",
            "a chipped woodsman's axe", "a cracked halberd socket", "a sprung crossbow prod",
            "a bent kettle-helm rim", "two wagon-axle linchpins", "a dented breastplate gusset",
            "a broken billhook tang", "three dozen horse-shoe nails", "a snapped iron grapple",
            "a rust-pitted buckler boss", "a pair of riveted gauntlets", "a sheared harrow-tine",
        ],
        "metals": [
            "dwarf-slag steel", "inlaid silver wire", "cold-iron rod",
            "fold-tempered bog-iron", "star-iron shavings", "charcoal-smelted shear steel",
            "crucible blister-bar", "layered iron-and-steel", "bog-ore pig iron",
            "hammer-welded hoop iron", "raw mountain bloom", "recycled wagon-tire iron",
        ],
        "foes": [
            "bog-wights", "ridge-tuskers", "armored brigands", "river-trolls",
            "mire-hounds", "iron-plated borderers", "marsh-boars", "cliff-harriers",
            "heavy pike-men", "frost-bears", "stone-crabs", "night-stalkers",
        ],
    },
    "stables": {
        "scenes": [
            "Timber coaching stable near the north postern, wet straw steaming",
            "Tack room smelling of tallow grease and saddle soap",
            "Cobblestone stable yard beside the water trough",
            "Hayloft landing overlooking six draught stalls",
            "Muddy paddock fence where two pack-mules stand hobbled",
            "Low-beamed carriage house cluttered with spare shafts",
            "Lantern-lit relay stable along the king's post road",
            "Dry bedding shed smelling of sweet clover and hoof oil",
            "Iron-ringed hitching wall outside the guild posting-house",
            "Shoeing stall near the manure heap and lime pit",
            "Slate-roofed mule-barn behind the grain factor's yard",
            "Drafty harness gallery lined with oiled bridles",
        ],
        "moods": [
            "wary, brisk", "dry, amused", "urgent, irritated", "patient, gruff",
            "skeptical, practical", "weary, observant", "sharp, watchful", "guarded, steady",
        ],
        "roles_a": [
            "ostler", "farrier", "head groom", "stable-mistress", "harness-mender",
            "muleteer", "post-master", "wagon-wright", "horse-leech", "straw-bailiff",
        ],
        "roles_b": [
            "king's courier", "junior knight", "caravan drover", "out-rider", "tax-bailiff",
            "merchant factor", "messenger", "border scout", "coach-guard", "travelling clerk",
        ],
        "topics": [
            "Choosing between a tall gelding and a dun ridge-pony for {place} after {omen}.",
            "Inspecting {tack} bought from a crossroad peddler that is about to lame a mount.",
            "Settling stallage and oats for three days at {ask} {currency}; rider wants it cut to {bud}.",
            "Arguing whether a wind-broken mare can make {place} before nightfall.",
            "Treating thrush and split hooves caused by rotten bedding and {tack}.",
            "Hiring a fresh remount at {ask} {currency} deposit after {omen} spooked the post-horses.",
            "Checking brand marks on a stray roan brought in from near {place}.",
        ],
        "omens": [
            "a wyvern shadow crossed the valley", "wolves howled past the toll-arch",
            "sleet glazed the switchbacks", "lantern-lights bobbed across the flooded ford",
            "two ravens fought over the mile-stone", "marsh-gas flared beside the dike",
            "the bridge bells rang without wind", "a dead stag washed against the weir",
            "wild dogs cornered a mail-bagger near dusk", "ice cracked loud along the mill-pond",
            "smoke rose black from the charcoal ridges", "frogs fell silent all along the ditch",
        ],
        "tack": [
            "fake wind-charmed horseshoes", "a dry-rotted girth strap",
            "crooked winter caulks", "lead-weighted bit rings", "twisted curb chains",
            "worm-eaten saddle trees", "cheap brass stirrup irons", "split collar hames",
            "patched linen saddle-pads", "rust-seized harness buckles", "raw-edge hemp halters",
            "soft iron shoe-nails", "uneven wooden pack-frames", "mould-stiffened reins",
        ],
    },
    "herbalist": {
        "scenes": [
            "Low-ceilinged drying shed hung with duskroot and silvermoss",
            "Garden stall behind the apothecary wall, bees humming over witch-thyme",
            "Crowded herb counter smelling of crushed mint and bitter rue",
            "Stone cellar racks lined with earthenware salve-jars",
            "Timber-framed still-house misted with boiled willow-bark steam",
            "Mossy courtyard planter beds beside an iron cistern",
            "Root-seller's awning crammed with string-tied bundles",
            "Loft rafters strung thick with dried yarrow and bog-myrtle",
            "Narrow dispensary window overlooking the abbey kitchen garden",
            "Slate potting bench covered in damp loam and linen wraps",
            "Lime-washed drying room heated by a slow peat stove",
            "Shady herb-walk fenced with hurdles against stray goats",
        ],
        "moods": [
            "calm, cautious", "curious, guarded", "mildly exasperated", "dry, methodical",
            "gentle, skeptical", "fussy, observant", "wary, practical", "weathered, patient",
        ],
        "roles_a": [
            "herbalist", "apothecary", "hedge-healer", "root-mistress", "simpler",
            "herb-wife", "still-keeper", "seed-woman", "salve-maker", "wort-culler",
        ],
        "roles_b": [
            "mire-trapper", "root-digger", "charcoal-burner", "hunter", "peat-cutter",
            "shepherd", "wood-ward", "midwife's girl", "tanner", "ditcher",
        ],
        "topics": [
            "Buying {herb} for {ailment}; herbalist warns against mixing it with strong spirits.",
            "A forager trying to sell wild {herb} picked off barrow-turf near {place} for {ask} {currency}.",
            "Debating dosage of {herb} when {ailment} worsens during wet weather; price quoted at {ask} {currency}.",
            "Rejecting mislabeled swamp-weed passed off as true {herb} from {place}.",
            "Trading clean tallow pots and {bud} {currency} for fresh-pressed {herb}.",
            "Explaining why picking {herb} after frost ruins its strength against {ailment}.",
            "Preparing an urgent poultice of {herb} for a drover bitten on the road to {place}.",
        ],
        "herbs": [
            "ghost-nettle salve", "moon-dew blossoms", "dried basilisk-leaf",
            "bog-saffron paste", "silvermoss poultice", "bitter willow-bark",
            "crushed elder-berry syrup", "fen-mint tincture", "dried comfrey root",
            "witch-thyme oil", "black hellebore powder", "cold-pressed flax balm",
            "smoked juniper pitch", "marsh-mallow draught", "henbane sleep-plaster",
        ],
        "ailments": [
            "bog-canker", "marsh-shakes", "frost-bite itch", "night-cough",
            "weaver's cramp", "swamp-ague", "stone-cutter's wheeze", "trench-foot rot",
            "gutter-fever", "milk-leg swelling", "blood-poisoned splinter", "winter chilblains",
            "quarry-dust lung", "bad tooth-abscess", "shaking palsy",
        ],
    },
    "alchemist": {
        "scenes": [
            "Soot-stained cellar workshop, glass retorts ticking over blue spirit-lamps",
            "Narrow apothecary backroom behind an iron lattice",
            "Cramped tower attic smelling of brimstone and boiled vinegar",
            "Lead-lined assay bench beside a charcoal cupelling furnace",
            "Vaulted storeroom stacked with wicker carboys and clay crucibles",
            "Timber-shored dye-lab stained yellow with saffron and alum",
            "Stone-hooded distillation alcove thick with sour turpentine vapour",
            "Glass-blower's annex cluttered with cooling annealing trays",
            "Cellar vault lit by three green copper-flame burners",
            "Paved wash-yard strewn with broken stoneware and lime-wash",
            "Lockable reagent cabinet room off the guild assay-hall",
            "Drafty garret lined with sealed stone flagons and chalk notes",
        ],
        "moods": [
            "edgy, pedantic", "suspicious, transactional", "alarmed, curt", "obsessive, sharp",
            "cynical, careful", "irritable, methodical", "guarded, calculating", "weary, exacting",
        ],
        "roles_a": [
            "master alchemist", "distiller", "guild tincturer", "assayer", "crucible-wright",
            "salt-boiler", "varnish-maker", "phosphor-clerk", "acid-refiner", "glass-alchemist",
        ],
        "roles_b": [
            "journeyman", "night-scout", "apprentice", "relic-broker", "powder-runner",
            "coin-clipper", "miner's factor", "printer's devil", "smuggler", "guild inspector",
        ],
        "topics": [
            "Troubleshooting a cloudy batch of {concoction} ruined by cut {reagent}.",
            "Haggling quietly over three vials of {concoction} without a guild wax stamp; asking {ask} {currency}.",
            "Testing suspect {reagent} brought from {place} before pouring it into a live batch of {concoction}.",
            "Negotiating {ask} {currency} down to {bud} for stabilizing {concoction} before seal inspection.",
            "Arguing over who left unstoppered {reagent} next to the open spirit-lamp.",
            "Replacing corroded brass stoppers ruined by fumes from {concoction} and {reagent}.",
            "Arranging discreet delivery of {concoction} to {place} wrapped against frost and spark.",
        ],
        "concoctions": [
            "bottled ember", "winter-tallow frost-oil", "quicksilver varnish",
            "flash-chalk slurry", "ether-salt distillate", "copper-green flux",
            "waterproof pitch-lacquer", "smokeless wick-spirit", "etching aqua-fortis",
            "cold-luminescent brine", "iron-gall ink concentrate", "alum mordant liquor",
            "sulfur match-paste", "amber oil-glaze", "volatile spirit of hartshorn",
        ],
        "reagents": [
            "salamander ash", "kiln-lime", "crude vitriol", "bog-sulfur",
            "potash lye", "crushed antimony", "saltpetre sweepings", "calcined bone-dust",
            "rock alum", "verdigris scrapings", "roasted cinnabar", "birch-tar pitch",
            "nitre crust", "charred kelp ash", "powdered galena",
        ],
    },
    "hospital": {
        "scenes": [
            "Whitewashed chirurgeon's ward smelling of lye soap and boiled cloves",
            "Quarantine porch outside the plague-ward, vinegar braziers smoking",
            "Infirmary hallway lit by low tallow sconces",
            "Long timber sick-hall lined with clean straw pallets",
            "Triage bench under the abbey gatehouse arch",
            "Linen-boiling yard steaming behind the charity hospice",
            "Apothecary-closet off the bone-setting room",
            "Shutter-darkened fever chamber overlooking the cloister herb-bed",
            "Cold stone mortuary steps beside the lime-barrel",
            "Lantern-lit ambulance cart parked at the infirmary door",
            "Convalescent gallery overlooking the sunny south wall",
            "Bandage-rolling table beside an iron laundry copper",
        ],
        "moods": [
            "weary, steady", "hushed, urgent", "firm, tired", "compassionate, brisk",
            "grim, practical", "guarded, exhausted", "calm, unyielding", "solemn, direct",
        ],
        "roles_a": [
            "ward-healer", "chirurgeon", "abbey physick", "bone-setter", "sister infirmarian",
            "pest-warden", "leech-keeper", "linen-matron", "triage-clerk", "sawbones",
        ],
        "roles_b": [
            "orderly", "caravan captain", "wounded sellsword", "watch corporal", "quarry foreman",
            "ferryman", "barge-captain", "porter", "panicked kin", "parish beadle",
        ],
        "topics": [
            "Rationing the last pot of {supply} after the supply cart missed the ford at {place}.",
            "Testing whether a feverish traveler has plain swamp-ague or the {curse} using a silver coin.",
            "Arguing over an unpaid ward bill of {ask} {currency} while refusing to discharge an injured carter early.",
            "Demanding fresh {supply} before the frost locks the lanes into {place}.",
            "Keeping panicking onlookers off the porch while isolating signs of {curse}.",
            "Paying {ask} {currency} out of pocket to buy clean {supply} from a passing chandler.",
            "Debating whether to burn soiled bedding or boil it twice against {curse}.",
        ],
        "supplies": [
            "bone-knitting salve", "clean alder splints", "poppy-milk draught",
            "boiled wound-linen", "oil of cloves", "turpentine wash",
            "carbolized pine pitch", "clean pewter lancets", "fresh leech-jars",
            "strong vinegar sponges", "waxed suture silk", "clean oat-gruel",
            "alum styptic powder", "willow-bark fever tea", "fresh goose-grease",
        ],
        "curses": [
            "grey-blight", "hollow-fever", "cold-shiver curse",
            "spotted ditch-pox", "black-tongue rot", "red marsh-sweat",
            "blood-flux", "winter bone-rot", "wasting ague", "salt-lung blight",
        ],
    },
    "church": {
        "scenes": [
            "Cold nave of Saint Orla's Abbey, beeswax candles guttering near the alms-box",
            "Under-crypt reliquary behind an iron grille, air smelling of myrrh",
            "Temple stone steps muffled by heavy oak doors",
            "Lichen-crusted lychgate beside an ancient stone abbey",
            "Wind-scoured abbey cloister under iron-grey cloud",
            "Timber vestry crammed with ironbound parish chests",
            "Bell-tower stair landing echoing with pigeon wings",
            "Flagged chapter-house passage outside the prior's parlour",
            "Frost-rimmed churchyard path beside the bone-house",
            "Candle-rack corner beneath a flaking painted rood",
            "Alms-porch stone bench sheltered from the north drizzle",
            "Choir-loft organ bench smelling of old tallow and parchment",
        ],
        "moods": [
            "quiet, dry", "solemn, uneasy", "guarded, polite", "austere, watchful",
            "stern, formal", "weary, devout", "suspicious, hushed", "measured, grave",
        ],
        "roles_a": [
            "sacristan", "prelate", "door-warden", "abbey deacon", "cantor",
            "almoner", "bell-ringer", "prior's clerk", "chapter-scribe", "shrine-keeper",
        ],
        "roles_b": [
            "novice", "aged sexton", "weary traveler", "guild merchant", "mason",
            "widow", "pilgrim", "parish beadle", "grave-digger", "chandler",
        ],
        "topics": [
            "Checking a cracked wax seal on {relic} after the watch hounds bayed at the third bell.",
            "Arguing over a stingy merchant offering mutton-tallow instead of beeswax for a blessing to {place}.",
            "Questioning a dusty stranger asking sanctuary before frost settles over {place}.",
            "Auditing parish alms short by {ask} {currency} and tracing who held the brass key to {relic}.",
            "Ordering loiterers away from the sanctum steps before midnight matins.",
            "Arranging winter burial dues of {bud} {currency} for an unnamed river-man pulled ashore near {place}.",
            "Noticing damp creeping along the wall behind {relic} after three weeks of rain.",
        ],
        "relics": [
            "a saint's bone-casket", "the brass sanctuary bell-rope", "an old penance-ledger",
            "the south-yard reliquary", "a silvered chrism-flagon", "the ironbound parish charter",
            "Saint Orla's lantern-chain", "a cedar altar-cross", "the cracked baptismal font-cover",
            "an amber-studded missal clasp", "the lead coffin-plate", "three silvered sanctus bells",
            "the vestry alms-chest", "a carved ivory pax-board",
        ],
    },
    "noble_district": {
        "scenes": [
            "Stone terrace above the canal gardens, glass lanterns behind wrought iron",
            "Service alley behind a marble townhouse, sedan chair waiting by the gate",
            "Wide flagstone avenue lined with warded street-lamps",
            "Paved carriage court echoing behind tall gilded iron gates",
            "Conservatory steps smelling of wet stone and winter laurel",
            "Book-lined ante-chamber outside the charter-judge's study",
            "Tradesmen's postern beside a walled herb-parterre",
            "Balustrade overlooking the canal lock and livery barges",
            "Portico of the Velvet Exchange at lamp-lighting",
            "Quiet steward's counting-room off the main courtyard",
            "Walled garden walk bordered by clipped yew hedges",
            "Slate-roofed stables gallery belonging to a merchant-baron's house",
        ],
        "moods": [
            "polished, biting", "hushed, impatient", "aloof, annoyed", "clipped, condescending",
            "civil, venomous", "formal, calculating", "weary, sardonic", "guarded, icy",
        ],
        "roles_a": [
            "lesser lady", "house steward", "charter-factor", "seneschal", "chamberlain",
            "ward-heir", "magistrate's wife", "estate-bailiff", "herald-clerk", "dowager",
        ],
        "roles_b": [
            "young lord", "cynical valet", "rival noble", "guild envoy", "portrait-painter",
            "silk-mercer", "notary", "fencing-master", "livery coachman", "creditor's clerk",
        ],
        "topics": [
            "Trading veiled barbs about {scandal} before the {charter} renews in spring.",
            "Complaining in whispers about sourcing {luxury} and bribing witnesses after a duel.",
            "Quietly trimming a creditor's demand from {ask} {currency} to {bud} without losing face.",
            "Discussing whether the bailiff's inquiry near {place} threatens the {charter}.",
            "Returning damaged {luxury} and demanding full restitution of {ask} {currency} before the banquet.",
            "Warning a loose-tongued servant that repeating {scandal} ends in dismissal without a reference.",
            "Negotiating a quiet seat on the guild board ahead of next week's {charter} vote.",
        ],
        "scandals": [
            "selling off winter carriage-horses to pay debts", "a cancelled betrothal",
            "unpaid wine bills since Michaelmas", "pawning the family silver plate to a harbour broker",
            "losing two canal barges in a crooked card game", "secretly mortgaging the orchards at {place}",
            "forging a cousin's signature on a grain-warrant", "bribing the harbor assay clerk",
            "hiring cut-rate sellswords after the livery guard walked out", "eloping with a factor's clerk",
            "quarrelling publicly over an entailed orchard", "hiding a smuggling cousin in the carriage-house",
        ],
        "charters": [
            "salt-charter", "harbor-berth lease", "river-toll patent",
            "wool-staple monopoly", "ferry-bridge franchise", "timber-rafting licence",
            "wax-seal assay warrant", "guildhall market-stall patent", "alum-import privilege",
            "granary-weighing concession",
        ],
        "luxuries": [
            "twelve glasshouse frost-orchids", "Velmar lace cuffs", "imported amber wine",
            "gilded venetian snuff-boxes", "crimson damask table-runners", "spiced peacock pasties",
            "silvered pocket sun-dials", "painted silk fans from Siltport", "ivory-hilted dress rapiers",
            "perfumed Spanish glove-leather", "cut-crystal claret decanters", "ermine-trimmed winter capes",
        ],
    },
    "guard_post": {
        "scenes": [
            "East gatehouse brazier, sleet hissing on hot coals, portcullis chains creaking",
            "Checkpoint bar across the river bridge, mist rising off dark water",
            "Watchtower landing overlooking the outer culvert ditch",
            "Timber guard-hut beside the turnpike barrier",
            "Sally-port arch lit by a smoky pitch-basket",
            "Customs weigh-beam beneath the harbour chain-house",
            "Rain-slicked rampart walk above the south ditch",
            "Warm guardroom doorway smelling of damp wool and tallow grease",
            "Crossroads watch-box overlooking three muddy lanes",
            "River-gate archway where empty barges queue at dusk",
            "Palisade lantern-post outside the stockyard gate",
            "Stone toll-house porch beside an iron-bound lockbox",
        ],
        "moods": [
            "bored, watchful", "stern, suspicious", "tense, curt", "blunt, cynical",
            "tired, unyielding", "dry, observant", "hostile, procedural", "wary, grumpy",
        ],
        "roles_a": [
            "watch corporal", "gate sergeant", "tower sentry", "toll-warden", "harbour watchman",
            "bridge-guard", "customs clerk", "lock-keeper", "picket leader", "turnpike bailiff",
        ],
        "roles_b": [
            "young watchman", "sweating teamster", "night lookout", "caravan clerk", "courier",
            "late peddler", "charcoal-carter", "ferry-boy", "off-duty pikeman", "fish-carrier",
        ],
        "topics": [
            "Inspecting a wagon from {place} whose manifest lists dried ginger while smelling of {contraband}.",
            "Comparing notes on forged transit seals and rumored {danger} near {place}.",
            "Demanding a toll surcharge of {ask} {currency} on an unweighed axle-load; carter claims {bud} is the lawful rate.",
            "Challenging a late passerby carrying no lantern after the second curfew bell.",
            "Arguing whether to log a minor scuffle or haul both suspects into the cold cells till dawn.",
            "Spotting fresh bootprints along the culvert beneath {danger} signs.",
            "Rejecting a crumpled wax transit pass dated three months back from {place}.",
        ],
        "contraband": [
            "smuggled ember-dust", "brimstone kegs", "unstamped frost-oil",
            "tax-free silver bars", "unlicensed crossbow bolts", "fermented bog-spirit",
            "stamped guild salt in plain sacks", "clipped copper blanks", "stolen abbey lead",
            "untaxed black pepper", "banned hedge-charms", "cut-rate mercury flasks",
        ],
        "dangers": [
            "bridge-troll spoor", "unlit smuggler flatboats", "cutpurses working the toll-line",
            "undermined dike pilings", "escaped quarry-dogs running in packs", "deserters stripping lone carts",
            "ice-floes piling hard against the timber piers", "arsonists hitting empty haybarns",
            "sinkholes widening by the mile-stone", "forged watch-lantern signals on the bank",
        ],
    },
    "road_peddler": {
        "scenes": [
            "Mud-rutted king's road beside a weathered mile-stone, tin pans clattering",
            "Steep gravel switchback with one wooden wheel wedged in a washout",
            "Crossroads camp under three dead pines, kettle hissing over twigs",
            "Sunken hollow lane sheltered by hawthorn hedges",
            "Old stone ford where water runs ankle-deep over flat cobbles",
            "Timber way-shrine bench half a league past the toll-gate",
            "Wind-bent oak by the junction marker to {place}",
            "Abandoned lime-kiln arch offering dry footing out of the drizzle",
            "Grassy verge beside a broken stone boundary pillar",
            "Canal towpath where a handcart rests beside a mooring post",
            "Low stone bridge parapet overlooking brown floodwater",
            "Turnpike pull-off near a stacked cord of firewood",
        ],
        "moods": [
            "chatty, shrewd", "stressed, practical", "cautious, polite", "weary, guarded",
            "dry, neighborly", "impatient, frugal", "skeptical, brisk", "observant, quiet",
        ],
        "roles_a": [
            "tinker-peddler", "cloth-peddler", "pot-seller", "salt-hawker", "chapman",
            "knife-grinder", "tin-mender", "button-vendor", "almanac-seller", "ribbon-peddler",
        ],
        "roles_b": [
            "dusty wayfarer", "rival peddler", "armed scout", "drover", "pilgrim",
            "mason's apprentice", "post-rider", "charcoal-carter", "shepherd", "hedge-smith",
        ],
        "topics": [
            "Trading road-news about the broken ferry at {place} and a {trinket} for {trade}.",
            "Arguing while levering a stuck wheel out of a rut before nightfall brings ridge-wolves.",
            "Pricing a {trinket} at {ask} {currency} beside the mile-stone; traveler offers {trade} or {bud} coin.",
            "Warning which tavern outside {place} waters its oats and pads its stable-bills.",
            "Splitting a cold campfire and comparing rumours of washouts along the lower road.",
            "Checking whether a wheel-spoke will hold another four miles into {place}.",
            "Bartering {trade} for salt and dry kindling before the squall hits.",
        ],
        "trinkets": [
            "brass-washed cold-iron pin", "waxed tinder-tube", "cracked copper ladle",
            "hedge-blessed salt charm", "folding horn-handled knife", "tin candle-snuffer",
            "pair of oiled boot-laces", "bone sewing-needle case", "pocket whetstone",
            "tin-plated drinking cup", "wooden salt-cellar", "leather belt-purse",
            "small brass compass needle", "iron flint-and-striker",
        ],
        "trades": [
            "two dry flints", "a strip of trail-jerky", "half a loaf of oat-bread",
            "four coppers", "a horn cup of small beer", "two spare tallow candles",
            "a fistful of dry birch-bark", "three pickled eggs", "a lump of hard cheese",
            "a yard of waxed twine", "two clean linen rags", "a handful of walnuts",
        ],
    },
    "road_bandits": {
        "scenes": [
            "Mossy ravine above a sunken cart-track, twilight mist in the brambles",
            "Cold ash pit inside a ruined toll-house off the turnpike",
            "Narrow birch-lined track with a felled log across the ruts",
            "Overgrown quarry rim looking down on a gravel bend",
            "Hollow oak thicket forty paces off the king's post road",
            "Damp stone culvert under an old masonry bridge",
            "Charred barn-shell half-hidden by willow scrub",
            "Muddy cattle-drove cutting behind the ridge line",
            "Rain-soaked lean-to tucked under a slate overhang",
            "Broken milestone ditch beside thick gorse bushes",
            "Abandoned charcoal-burner's hut smelling of damp soot",
            "Fogged river-bend sandbar behind tangled alder roots",
        ],
        "moods": [
            "tense, irritable", "paranoid, sharp", "low, threatening", "jumpy, bitter",
            "cynical, impatient", "guarded, sour", "hostile, hushed", "weary, calculating",
        ],
        "roles_a": [
            "highwayman", "bandit lead", "cutpurse", "poacher", "turnpike-robber",
            "hedge-thief", "river-raider", "footpad", "renegade scout", "fence",
        ],
        "roles_b": [
            "cautious archer", "jumpy lookout", "deserter", "young pickpocket", "horse-holder",
            "grumbling bruiser", "former carter", "watch-dodger", "smuggler's runner", "scout",
        ],
        "topics": [
            "Arguing over whether to ambush a lone carriage from {place} carrying {ward}.",
            "Splitting stolen coin and discovering {hot_loot} that could draw mage-hounds.",
            "Fighting over shares of {ask} {currency} lifted from a tax-runner before splitting ways.",
            "Debating whether the distant lantern signal means a decoy cart or {ward}.",
            "Dumping {hot_loot} in a dry hollow before the watch patrols reach {place}.",
            "Blaming the lookout for missing the mail-rider while arguing over stale rations.",
            "Planning how to fence {hot_loot} at {place} without alerting the customs clerk.",
        ],
        "wards": [
            "brass ward-chimes swaying in dead air", "a tower-sealed dispatch tube",
            "two silver-inlaid outrider lanterns", "chalked iron wheel-rims",
            "a lead-lined messenger satchel", "copper bell-collars on the lead mules",
            "black-waxed guild crests on both doors", "an armed bailiff riding box-guard",
            "fresh-painted watch sigils under mud", "a whistling silver hound-call",
        ],
        "hot_loot": [
            "a warm lead box with a three-ring tower seal", "a guildmaster's gold signet",
            "a humming glass vial", "a bundle of stamped blank harbour warrants",
            "a velvet pouch of numbered silver ingots", "an ivory cipher-cylinder",
            "a bloodstained parish register", "three sealed couriers' wax-tubes",
            "a blackened brass astrolabe plate", "a purse of freshly minted foreign crowns",
        ],
    },
}


def _pick_price_triple(rng: random.Random) -> tuple[int, int, int, str]:
    tier = rng.choices(["low", "mid", "high"], weights=[0.40, 0.40, 0.20], k=1)[0]
    if tier == "low":
        ask = rng.randint(4, 15)
        floor = max(2, ask - rng.randint(1, 4))
        bud = max(1, floor + rng.randint(-2, 2))
    elif tier == "mid":
        ask = rng.randint(16, 45)
        floor = max(8, ask - rng.randint(3, 10))
        bud = max(5, floor + rng.randint(-3, 4))
    else:
        ask = rng.randint(48, 140)
        floor = max(30, ask - rng.randint(8, 28))
        bud = max(20, floor + rng.randint(-8, 10))
    currency = rng.choice(CURRENCIES)
    return ask, floor, bud, currency


def build_scenario_card(rng: random.Random, biome: str, single_bark: bool = False) -> dict[str, Any]:
    spec = BIOME_SPECS[biome]
    place = rng.choice(PLACES)
    raw_scene = spec["scenes"][rng.randrange(len(spec["scenes"]))].format(place=place)
    tw = rng.choice(TIME_WEATHER)
    if rng.random() < 0.72:
        detail = rng.choice(SCENE_DETAILS)
        scene = f"{raw_scene}, {tw}, {detail}."
    else:
        scene = f"{raw_scene}, {tw}."

    archaic_p = ARCHAIC_BIOME_WEIGHT.get(biome, 0.10)
    if rng.random() < archaic_p:
        mood = rng.choice(ARCHAIC_MOODS)
        register = "archaic"
    else:
        mood = rng.choice(spec["moods"])
        register = "standard"

    ask, floor, bud, currency = _pick_price_triple(rng)

    # Fill template slots safely
    tpl = rng.choice(spec["topics"])
    fmt_vals = {
        "place": place,
        "ask": ask,
        "floor": floor,
        "bud": bud,
        "currency": currency,
        "item": rng.choice(spec.get("items", ["iron lantern"])),
        "barter": rng.choice(spec.get("barters", ["beeswax"])),
        "rumor": rng.choice(spec.get("rumors", ["missing silver"])),
        "mishap": rng.choice(spec.get("mishaps", ["spilled flour"])),
        "threat": rng.choice(spec.get("threats", ["marsh-lights"])),
        "phenomenon": rng.choice(spec.get("phenomena", ["ward drift"])),
        "artifact": rng.choice(spec.get("artifacts", ["iron pins"])),
        "gear": rng.choice(spec.get("gear", ["boar-spear"])),
        "metal": rng.choice(spec.get("metals", ["dwarf-slag steel"])),
        "foe": rng.choice(spec.get("foes", ["bog-wights"])),
        "omen": rng.choice(spec.get("omens", ["a wyvern shadow"])),
        "tack": rng.choice(spec.get("tack", ["crooked shoes"])),
        "herb": rng.choice(spec.get("herbs", ["ghost-nettle"])),
        "ailment": rng.choice(spec.get("ailments", ["bog-canker"])),
        "concoction": rng.choice(spec.get("concoctions", ["frost-oil"])),
        "reagent": rng.choice(spec.get("reagents", ["salamander ash"])),
        "supply": rng.choice(spec.get("supplies", ["bone-knit salve"])),
        "curse": rng.choice(spec.get("curses", ["grey-blight"])),
        "relic": rng.choice(spec.get("relics", ["bone-casket"])),
        "scandal": rng.choice(spec.get("scandals", ["unpaid debt"])).format(place=place),
        "charter": rng.choice(spec.get("charters", ["salt-charter"])),
        "luxury": rng.choice(spec.get("luxuries", ["frost-orchids"])),
        "contraband": rng.choice(spec.get("contraband", ["ember-dust"])),
        "danger": rng.choice(spec.get("dangers", ["troll spoor"])),
        "trinket": rng.choice(spec.get("trinkets", ["brass pin"])),
        "trade": rng.choice(spec.get("trades", ["dry flint"])),
        "ward": rng.choice(spec.get("wards", ["brass ward-chimes"])),
        "hot_loot": rng.choice(spec.get("hot_loot", ["sealed lead box"])),
    }
    topic = tpl.format(**fmt_vals)

    # Pick distinct speaker names with distinct starting letters and optional biome titles
    n1 = rng.choice(NAMES)
    n2 = rng.choice([n for n in NAMES if n != n1 and n[0] != n1[0]])
    titles = TITLES_BY_BIOME.get(biome, ["Master", "Mistress", "Goodman", "Goodwife"])
    if rng.random() < 0.18:
        title1 = rng.choice(titles)
        spk1 = f"{title1} {n1}"
    else:
        title1 = ""
        spk1 = n1

    if rng.random() < 0.18:
        title_pool2 = [t for t in titles if t != title1] or titles
        spk2 = f"{rng.choice(title_pool2)} {n2}"
    else:
        spk2 = n2

    t1 = rng.sample(TRAITS, 2)
    t2 = rng.sample(TRAITS, 2)
    r1 = rng.choice(spec["roles_a"])
    r2 = rng.choice(spec["roles_b"])

    if single_bark:
        cast_names = [spk1]
        cast_block = f"- {spk1} ({r1}, {t1[0]}, {t1[1]})"
        mode = "single_bark"
        biome_detail_opts = [
            fmt_vals.get(k)
            for k in (
                "item", "rumor", "mishap", "threat", "phenomenon", "gear",
                "herb", "concoction", "supply", "relic", "scandal",
                "contraband", "trinket", "hot_loot",
            )
            if k in spec
        ]
        detail_phrase = rng.choice(biome_detail_opts) if biome_detail_opts else biome.replace("_", " ")
        bark_templates = [
            f"Short ambient bark commenting on {place} and a local annoyance.",
            f"Short spoken warning to a passerby about {rng.choice(['the weather', 'bad coin', 'curfew', 'slick cobbles', 'a local hazard', 'loose shutters'])} near {place}.",
            f"Short overheard grumble while working as a {r1} about rising tolls or sloppy craft.",
            f"Short dry remark muttering about {detail_phrase} while tending the {biome.replace('_', ' ')} work.",
            f"Brief impatient mutter counting {ask} {currency} and complaining about short weight from {place}.",
            f"Short warning telling loiterers to clear the doorway before {rng.choice(['frost settles', 'the watch passes', 'rain ruins the stock', 'curfew rings'])}.",
            f"Brief cynical remark upon spotting bad news arriving down the road from {place}.",
            f"Short muttered complaint about dampness ruining {detail_phrase} before dusk.",
            f"Brief spoken aside questioning why anybody still trusts goods stamped in {place}.",
            f"Short warning to watch one's step by the steps because of {rng.choice(['black ice', 'grease', 'cracked flagstones', 'wet straw', 'loose timber'])}.",
            f"Brief weary sigh aloud over long hours and paltry wages of {bud} {currency}.",
            f"Short terse admonition to keep voices low and hands away from {detail_phrase}.",
        ]
        if register == "archaic":
            bark_templates.extend([
                f"Short archaic warning bidding loiterers quit the threshold before midnight matins.",
                f"Brief antiquated grumble cursing shoddy wares brought up from {place} and praising older custom.",
                f"Short solemn mutter calling blessing or heed upon travelers bound through {place} before frost.",
            ])
        topic = rng.choice(bark_templates)
    else:
        cast_names = [spk1, spk2]
        cast_block = (
            f"- {spk1} ({r1}, {t1[0]}, {t1[1]})\n"
            f"- {spk2} ({r2}, {t2[0]}, {t2[1]})"
        )
        mode = "ambient_scene"

    prompt = (
        f"Scene: {scene}\n"
        f"Mood: {mood}\n"
        f"Topic: {topic}\n"
        f"Cast:\n"
        f"{cast_block}\n"
        f"Dialogue:\n"
    )
    return {
        "biome": biome,
        "mode": mode,
        "mood": mood,
        "register": register,
        "cast": cast_names,
        "place": place,
        "prompt": prompt,
    }


# =============================================================================
# 3. Anti-Slop & Format Validator (dialogue-safe; tested against gold seeds)
# =============================================================================

# Hard rejects: high-precision rules that catch genuine LLM slop without
# false-positiving on normal spoken dialogue ("not until", "not unless",
# "that old lantern", "Two silvers? No, I'll walk.", "in the end").
HARD_SLOP_PATTERNS = [
    ("false_retraction", re.compile(r"\b(?:hundreds|thousands|dozens|days|weeks|years|silver|copper|gold|ten|twenty),\s*no,\s*", re.I)),
    ("litotes_slop", re.compile(r"\bnot\s+(?:entirely\s+|altogether\s+)?(?:unpleasant|unwelcome|unkind|ungrateful|unfamiliar|unmoved|uncommon|unattractive)\b", re.I)),
    ("unearned_familiarity", re.compile(r"\bthat\s+(?:familiar\s+(?:ache|weight|chill|feeling|smile|look|glint|pull|tightness|hollow)|(?:specific|particular)\s+(?:look|tone|kind\s+of|weight|silence))\b", re.I)),
    ("trailer_line", re.compile(r"\b(?:or so (?:he|she|they) thought|little did (?:he|she|they) know|only time would tell)\b", re.I)),
    ("indescribable", re.compile(r"\b(?:beyond words|words cannot|indescribable|impossible to describe|defies description)\b", re.I)),
    ("thematic_summary", re.compile(r"\b(?:ultimately,\s*it|it all proved|such is the way of|after all,\s*we are all)\b", re.I)),
    ("rhetorical_self_answer", re.compile(r"\b(?:why|what)\s+(?:had|did)\s+(?:he|she|they|i)\s+[^?]{3,50}\?\s+(?:to\s+\w+|because\s+\w+|nothing\.)", re.I)),
    ("llm_cliche", re.compile(r"\b(?:ah,\s*traveler|tapestry|whispers of the|chuckles darkly|indeed,\s*my friend|a testament to|my dear friend|alas)\b", re.I)),
    ("stage_direction", re.compile(r"\*[^*]+\*|\([^)]+\)")),
]

# Soft warnings: logged for monitoring without silently discarding good spoken lines.
SOFT_SLOP_PATTERNS = [
    # The capture is deliberately unbounded and the five-letter rule lives in
    # `find_soft_warnings`, because `([a-zA-Z]{5,})` in this position does not behave as
    # documented here (measured under both the system python and .venv python, 3.12.3:
    # fullmatch "[a-zA-Z]{5,}" against "fear" returns None while "dread" matches).
    # Known limit: chains of 4 letters or fewer are not reported.
    ("word_chain", re.compile(r"\b([a-zA-Z]+)[.!?]\s+\1\b", re.I)),
    ("adj_stack_3", re.compile(r"\b[a-z]+,\s+[a-z]+,\s+(?:and\s+)?[a-z]+\s+(?:stone|air|wood|eyes|voice|road|night|wind|fog|mist|hall|room)\b", re.I)),
]


def normalize_ascii(text: str) -> str:
    reps = {
        "\u2014": " -- ",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
    }
    for k, v in reps.items():
        text = text.replace(k, v)
    text = re.sub(r"[ ]{2,}", " ", text)
    return text.strip()


def extract_cast_from_prompt(prompt: str) -> list[str]:
    cast: list[str] = []
    in_cast = False
    for line in prompt.splitlines():
        if line.startswith("Cast:"):
            in_cast = True
            continue
        if line.startswith("Dialogue:"):
            break
        if in_cast and line.startswith("- "):
            cast.append(line[2:].split(" (", 1)[0].strip())
    return cast


def _build_speaker_canonicalizer(cast: list[str]) -> dict[str, str]:
    mapping = {name: name for name in cast}
    # Allow unambiguous bare last-name alias (e.g., "Brigg" -> "Master Brigg")
    # so titled Cast entries normalize cleanly instead of false-rejecting.
    last_counts: Counter[str] = Counter()
    last_to_full: dict[str, str] = {}
    for name in cast:
        parts = name.split()
        if len(parts) > 1:
            last_counts[parts[-1]] += 1
            last_to_full[parts[-1]] = name
    for short, full in last_to_full.items():
        if last_counts[short] == 1 and short not in mapping:
            mapping[short] = full
    return mapping


def find_soft_warnings(text: str) -> list[str]:
    hits: list[str] = []
    for name, pat in SOFT_SLOP_PATTERNS:
        if name == "word_chain":
            # The pattern backreferences an unbounded group; apply the 5-letter rule here.
            if any(len(m.group(1)) >= 5 for m in pat.finditer(text)):
                hits.append(name)
            continue
        if pat.search(text):
            hits.append(name)
    return hits


def validate_dialogue(card: dict[str, Any], raw_completion: str) -> tuple[bool, str, str]:
    # Preserve leading space for next_turn completions (" "..."")
    is_next_turn = card["mode"] == "next_turn"
    comp = normalize_ascii(raw_completion)
    if comp.startswith("```"):
        comp = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", comp).strip()

    if is_next_turn:
        comp_check = comp.strip()
        if not re.match(r'^"[^"]+"$', comp_check):
            return False, "bad_next_turn_format", comp
        utt = comp_check[1:-1]
        if len(utt) < 12 or len(utt) > 300:
            return False, "utterance_len", comp
        comp_clean = " " + comp_check
        full = card["prompt"] + comp_clean
        if not full.isascii():
            return False, "non_ascii", comp_clean
        if len(full.encode("utf-8")) > 1900:
            return False, "too_long_bytes", comp_clean
        for name, pat in HARD_SLOP_PATTERNS:
            if pat.search(utt):
                return False, f"slop:{name}", comp_clean
        return True, "ok", comp_clean

    full = card["prompt"] + comp
    if not full.isascii():
        return False, "non_ascii", comp
    if len(full.encode("utf-8")) > 1900:
        return False, "too_long_bytes", comp

    lines = [ln.strip() for ln in comp.split("\n") if ln.strip()]
    if card["mode"] == "single_bark":
        if len(lines) != 1:
            return False, f"single_bark_lines={len(lines)}", comp
    else:
        if not (4 <= len(lines) <= 8):
            return False, f"scene_lines={len(lines)}", comp

    canon = _build_speaker_canonicalizer(card["cast"])
    seen_speakers = set()
    prev_speaker = None
    norm_lines: list[str] = []
    for ln in lines:
        m = re.match(r'^([A-Za-z][A-Za-z \'-]+): "([^"]+)"$', ln)
        if not m:
            return False, "bad_line_format", comp
        raw_spk, utt = m.group(1), m.group(2)
        if raw_spk not in canon:
            return False, f"unknown_speaker:{raw_spk}", comp
        spk = canon[raw_spk]
        if spk == prev_speaker:
            return False, "consecutive_same_speaker", comp
        prev_speaker = spk
        seen_speakers.add(spk)
        if len(utt) < 12 or len(utt) > 300:
            return False, "utterance_len", comp
        norm_lines.append(f'{spk}: "{utt}"')

    if card["mode"] == "ambient_scene" and len(seen_speakers) < 2:
        return False, "missing_second_speaker", comp

    comp_clean = "\n".join(norm_lines)
    for name, pat in HARD_SLOP_PATTERNS:
        if pat.search(comp_clean):
            return False, f"slop:{name}", comp_clean

    return True, "ok", comp_clean


def run_self_test(all_seeds: list[dict[str, Any]]) -> None:
    """Assert 100% of gold seeds + derived next_turn rows pass, and verify slop/non-slop regression tests."""
    failures = []
    soft_counts: Counter[str] = Counter()
    nt_checked = 0
    rng = random.Random(0)
    for s in all_seeds:
        card = {
            "biome": s["biome"],
            "mode": s["mode"],
            "mood": s["mood"],
            "cast": extract_cast_from_prompt(s["prompt"]),
            "prompt": s["prompt"],
        }
        ok, reason, _ = validate_dialogue(card, s["completion"])
        if not ok:
            failures.append((s["id"], reason))
        for w in find_soft_warnings(s["completion"]):
            soft_counts[w] += 1
        for nt in derive_next_turn_rows(s, rng):
            nt_card = {
                "biome": nt["biome"],
                "mode": "next_turn",
                "mood": nt["mood"],
                "cast": card["cast"],
                "prompt": nt["prompt"],
            }
            ok_nt, reason_nt, _ = validate_dialogue(nt_card, nt["completion"])
            nt_checked += 1
            if not ok_nt:
                failures.append((nt["id"], reason_nt))

    # Regression suite: natural speech must PASS; genuine slop must FAIL
    natural_pass = [
        ' "Not until the ferry cable is spliced back together."',
        ' "Not unless you drop it to ten coppers, friend."',
        ' "Not under my roof, and not bad for bog-iron either."',
        ' "You still carrying that old lantern from Saltmere?"',
        ' "Two silvers? No, I will walk to the mill before paying that."',
        ' "Going to Dunford? Yes, if the bridge holds till dusk."',
        ' "Paid four silvers in the end and kept my boots dry."',
    ]
    slop_fail = [
        (' "Keep it. The ale is not unpleasant tonight."', "slop:litotes_slop"),
        (' "Hundreds, no, thousands of crows circled the fen."', "slop:false_retraction"),
        (' "That familiar ache settled behind my ribs again."', "slop:unearned_familiarity"),
        (' "He left without a word -- or so he thought."', "slop:trailer_line"),
        (' "Ah, traveler, behold the tapestry of fate!"', "slop:llm_cliche"),
        (' "Why had he returned? To find closure at the mill."', "slop:rhetorical_self_answer"),
        (' "Fine, twelve coppers." *chuckles darkly*', "bad_line_format"),
    ]
    dummy_nt = {"biome": "test", "mode": "next_turn", "mood": "dry", "cast": ["A", "B"], "prompt": "A:"}
    for utt in natural_pass:
        ok, reason, _ = validate_dialogue(dummy_nt, utt)
        if not ok:
            failures.append(("natural_speech_false_positive", f"{reason} on {utt!r}"))
    for utt, expected in slop_fail:
        ok, reason, _ = validate_dialogue(dummy_nt, utt)
        if ok:
            failures.append(("slop_missed", f"passed {utt!r}, expected {expected}"))

    if failures:
        msg = "\n".join(f"  - {fid}: {why}" for fid, why in failures)
        raise SystemExit(f"Validator self-test FAILED ({len(failures)} issues):\n{msg}")
    print(
        f"Self-test PASSED: {len(all_seeds)}/{len(all_seeds)} gold seeds, "
        f"{nt_checked}/{nt_checked} derived next_turn rows, "
        f"{len(natural_pass)}/{len(natural_pass)} natural-speech checks, "
        f"{len(slop_fail)}/{len(slop_fail)} slop traps caught. "
        f"Soft warnings on seeds: {dict(soft_counts)}"
    )


def derive_next_turn_rows(row: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    if row["mode"] != "ambient_scene":
        return []
    lines = row["completion"].split("\n")
    if len(lines) < 4:
        return []
    # Pick 1 or 2 cut points (e.g., turn index 2 and turn index 4)
    cuts = [2]
    if len(lines) >= 6:
        cuts.append(4)
    out = []
    for ci, cut in enumerate(cuts):
        target = lines[cut]
        spk, rest = target.split(":", 1)
        new_prompt = row["prompt"] + "\n".join(lines[:cut]) + f"\n{spk}:"
        new_comp = rest  # starts with leading space + quote
        full = new_prompt + new_comp
        nt_row: dict[str, Any] = {
            "id": f"{row['id']}_nt{ci+1}",
            "split": "sft_only",
            "biome": row["biome"],
            "mode": "next_turn",
            "mood": row["mood"],
            "prompt": new_prompt,
            "completion": new_comp,
            "prompt_bytes": len(new_prompt.encode("utf-8")),
            "completion_bytes": len(new_comp.encode("utf-8")),
            "total_bytes": len(full.encode("utf-8")),
            "text": full,
        }
        if "teacher_model" in row:
            nt_row["teacher_model"] = row["teacher_model"]
        if "register" in row:
            nt_row["register"] = row["register"]
        out.append(nt_row)
    return out


# =============================================================================
# 4. OpenAI-Compatible API Client (stdlib only)
# =============================================================================

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.I | re.S)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", re.I | re.S)


def strip_thinking_tags(text: str) -> str:
    """Remove any <think>...</think> (or unclosed <think>) reasoning blocks."""
    cleaned = _THINK_CLOSED_RE.sub("", text)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    return cleaned.strip()


def call_teacher(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.85,
    max_tokens: int = 420,
    timeout: int = 60,
    no_thinking: bool = False,
    reasoning_effort: str | None = None,
    thinking_enabled: bool = False,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if no_thinking:
        body["enable_thinking"] = False
    elif thinking_enabled:
        body["thinking"] = {"type": "enabled"}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_content = data["choices"][0]["message"].get("content") or ""
            return strip_thinking_tags(raw_content)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 429 or 500 <= exc.code < 600:
                if attempt < 3:
                    time.sleep(min(30, 2 ** attempt))
                    continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(min(30, 2 ** attempt))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def build_messages(card: dict[str, Any], seeds_by_biome: dict[str, list[dict]], all_seeds: list[dict], rng: random.Random) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    pool = [s for s in seeds_by_biome.get(card["biome"], []) if s["mode"] == card["mode"]]
    if not pool:
        pool = seeds_by_biome.get(card["biome"], all_seeds)
    chosen = rng.sample(pool, k=min(2, len(pool)))
    other = [s for s in all_seeds if s["biome"] != card["biome"] and s["mode"] == card["mode"]]
    if other:
        chosen.append(rng.choice(other))
    for s in chosen:
        msgs.append({"role": "user", "content": s["prompt"]})
        msgs.append({"role": "assistant", "content": s["completion"]})
    msgs.append({"role": "user", "content": card["prompt"]})
    return msgs


# =============================================================================
# 5. CLI Entrypoint
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=Path, required=True, help="Gold seed JSONL (e.g., prosium_ambient_seed_54.jsonl)")
    ap.add_argument("--out", type=Path, default=Path("ambient_npc_generated.jsonl"))
    ap.add_argument("--base-url", type=str, default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--model", type=str, default="gpt-4o-mini")
    ap.add_argument("--count", type=int, default=100, help="Target number of primary generated examples")
    ap.add_argument("--single-bark-frac", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--max-tokens", type=int, default=420, help="Max completion tokens (raise for forced-thinking models)")
    ap.add_argument("--derive-next-turn", action="store_true", help="Also emit next_turn slices from each valid scene")
    ap.add_argument("--no-thinking", action="store_true", help="Send enable_thinking=False in chat completion payload")
    ap.add_argument("--thinking-enabled", action="store_true", help="Send thinking={'type':'enabled'} in payload")
    ap.add_argument("--reasoning-effort", type=str, default="", help="Optional reasoning_effort (e.g., 'low') for forced-thinking models")
    ap.add_argument("--id-prefix", type=str, default="gen", help="Row ID prefix for multi-teacher sharding (e.g. 'mm4')")
    ap.add_argument("--max-consecutive-api-errors", type=int, default=40, help="Abort cleanly after N consecutive pure API failures (0=disable)")
    ap.add_argument("--resume", action="store_true", help="Resume appending to existing --out without duplicating job IDs")
    ap.add_argument("--seed-rng", type=int, default=1337)
    ap.add_argument("--dry-run", type=int, default=0, help="Print N sample scenario cards & validate seed file without API calls")
    ap.add_argument("--self-test", action="store_true", help="Run validator self-test against all gold seeds and regression cases, then exit")
    args = ap.parse_args()

    all_seeds = [json.loads(line) for line in args.seed.read_text(encoding="utf-8").splitlines() if line.strip()]
    seeds_by_biome: dict[str, list[dict]] = defaultdict(list)
    for s in all_seeds:
        seeds_by_biome[s["biome"]].append(s)

    run_self_test(all_seeds)
    if args.self_test:
        return

    biomes = list(BIOME_SPECS.keys())
    rng = random.Random(args.seed_rng)

    if args.dry_run > 0:
        print(f"Loaded {len(all_seeds)} seeds across {len(seeds_by_biome)} biomes.")
        for i in range(args.dry_run):
            b = biomes[i % len(biomes)]
            card = build_scenario_card(rng, b, single_bark=(i == args.dry_run - 1))
            print(f"\n--- DRY RUN CARD {i+1} ({card['biome']} / {card['mode']} / {card['register']}) ---")
            print(card["prompt"].rstrip())
        return

    if not args.api_key:
        sys.exit("Error: set --api-key or OPENAI_API_KEY (or use --dry-run N).")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    accepted = 0
    rejects: Counter[str] = Counter()
    soft_warns: Counter[str] = Counter()
    idx_counter = 0
    consec_api_errors = 0

    if args.out.exists() and args.out.stat().st_size > 0:
        if not args.resume:
            sys.exit(
                f"Error: output file {args.out} already exists and is non-empty. "
                f"Pass --resume to continue or remove it first."
            )
        max_job_idx = -1
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("mode") != "next_turn":
                accepted += 1
            m_id = re.search(r"_(\d{6})$", r.get("id", ""))
            if m_id:
                max_job_idx = max(max_job_idx, int(m_id.group(1)))
        idx_counter = max_job_idx + 1 if max_job_idx >= 0 else accepted
        print(f"Resuming {args.out}: accepted={accepted}/{args.count}, next idx_counter={idx_counter}", flush=True)
        if accepted >= args.count:
            print("Target count already reached.", flush=True)
            return

    def worker(job_idx: int) -> tuple[dict[str, Any] | None, str]:
        local_rng = random.Random(args.seed_rng + job_idx * 9973)
        biome = biomes[job_idx % len(biomes)]
        is_bark = local_rng.random() < args.single_bark_frac
        card = build_scenario_card(local_rng, biome, single_bark=is_bark)
        msgs = build_messages(card, seeds_by_biome, all_seeds, local_rng)
        try:
            raw = call_teacher(
                args.base_url,
                args.api_key,
                args.model,
                msgs,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                no_thinking=args.no_thinking,
                reasoning_effort=args.reasoning_effort or None,
                thinking_enabled=args.thinking_enabled,
            )
        except urllib.error.HTTPError as exc:
            return None, f"api_error:HTTP{exc.code}"
        except Exception as exc:
            return None, f"api_error:{type(exc).__name__}"
        ok, reason, clean_comp = validate_dialogue(card, raw)
        if not ok:
            return None, reason
        full = card["prompt"] + clean_comp
        row = {
            "id": f"{args.id_prefix}_{biome[:3]}_{job_idx:06d}",
            "split": "sft_only",
            "biome": biome,
            "mode": card["mode"],
            "mood": card["mood"],
            "register": card.get("register", "standard"),
            "teacher_model": args.model,
            "prompt": card["prompt"],
            "completion": clean_comp,
            "prompt_bytes": len(card["prompt"].encode("utf-8")),
            "completion_bytes": len(clean_comp.encode("utf-8")),
            "total_bytes": len(full.encode("utf-8")),
            "text": full,
        }
        return row, "ok"

    t0 = time.time()
    with args.out.open("a", encoding="utf-8") as fout, concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        while accepted < args.count:
            batch_size = min(args.workers * 4, (args.count - accepted) * 2)
            futs = [ex.submit(worker, idx_counter + i) for i in range(batch_size)]
            idx_counter += batch_size
            for fut in concurrent.futures.as_completed(futs):
                row, reason = fut.result()
                if row is None:
                    rejects[reason] += 1
                    if reason.startswith("api_error:"):
                        consec_api_errors += 1
                    else:
                        consec_api_errors = 0
                    continue
                consec_api_errors = 0
                if accepted >= args.count:
                    continue
                fout.write(json.dumps(row, ensure_ascii=True) + "\n")
                for w in find_soft_warnings(row["completion"]):
                    soft_warns[w] += 1
                accepted += 1
                if args.derive_next_turn:
                    for nt in derive_next_turn_rows(row, rng):
                        fout.write(json.dumps(nt, ensure_ascii=True) + "\n")
            fout.flush()
            dt = time.time() - t0
            print(
                f"[{dt:6.1f}s] accepted={accepted}/{args.count} rejects={dict(rejects)} "
                f"soft_warns={dict(soft_warns)}",
                flush=True,
            )
            if args.max_consecutive_api_errors > 0 and consec_api_errors >= args.max_consecutive_api_errors:
                sys.exit(
                    f"Aborting cleanly after {consec_api_errors} consecutive API errors "
                    f"(accepted={accepted}/{args.count}): rejects={dict(rejects)}"
                )


if __name__ == "__main__":
    main()
