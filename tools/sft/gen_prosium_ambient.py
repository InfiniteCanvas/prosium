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
- Use ONLY the exact speaker names given in Cast.
- Pure spoken dialogue only. Zero narration, zero stage directions, zero asterisks, zero parentheticals outside quotes.
- Pure ASCII punctuation only (use straight quotes " and ', plain hyphens or --).
- Keep lines terse and speakable aloud (1 to 2 sentences per turn).
- Ground the dialogue in concrete facts, names, items, and prices from Topic without parroting the header verbatim.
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
]

PLACES = [
    "Ashford Weir", "Cragpass", "Hollowfen", "Saltmere", "Dunford", "Velmar",
    "Cinderfen", "Tallowgate", "Greywater", "Oakhaven", "Kestbridge",
    "Barrowheath", "Vellen Quay", "Ironford", "Redwick", "Mirewatch",
    "Blackburn Mill", "Coldstone Ford", "Briarhold", "Siltport",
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
]

TRAITS = [
    "blunt", "wary", "impatient", "dry", "thrifty", "proud", "weary",
    "observant", "cynical", "methodical", "curt", "guarded", "shrewd",
    "earnest", "irascible", "pedantic", "fussy", "restless", "stoic",
    "defensive", "calculating", "superstitious", "practical", "hoarse",
]

BIOME_SPECS: dict[str, dict[str, Any]] = {
    "market_haggling": {
        "scenes": [
            "Crowded fish-market stall under a patched canvas awning",
            "Torchlit curio booth in the lower bazaar",
            "Narrow cloth-dyers' alley with dyed wool hanging overhead",
            "Busy spice cart near the stone fountain",
            "Muddy timber-yard stall outside the east wall",
        ],
        "moods": ["brisk, sharp", "blunt, hurried", "playful, shrewd", "defensive, tense"],
        "roles_a": ["fishmonger", "curio dealer", "weaver", "spice peddler", "tinker", "tanner"],
        "roles_b": ["carter", "scout", "innkeeper", "cook", "tailor's apprentice", "gambler"],
        "topics": [
            "Crate of {item}; asking {ask} coppers, seller floor {floor}, buyer budget {bud}.",
            "Secondhand {item} with a hidden flaw; asking {ask} silvers, seller floor {floor}, buyer trying to barter {barter} plus coin.",
            "Bundle of {item} claimed to be from {place}; asking {ask} silvers, seller floor {floor}, buyer doubts the hallmark.",
        ],
        "items": [
            "salted river-eel", "iron-rimmed bridle", "madder-dyed wool", "Velmar pewter dice cup",
            "bog-oak planks", "black peppercorns", "whale-oil lantern", "silvered belt-buckles",
            "waxed storm-cloaks", "smoked mutton shanks",
        ],
        "barters": ["two blocks of beeswax", "a jar of clover honey", "three dried rabbit pelts", "a pair of bone dice"],
    },
    "tavern_gossip": {
        "scenes": [
            "Smoky corner booth of the Rusty Plough",
            "Long oak bench near the taproom hearth",
            "Dim bar counter at the Broken Oar",
            "Crowded dice table beside the tavern stairs",
            "Warm hearthside table at the Green Stag",
        ],
        "moods": ["hushed, cynical", "boisterous, dry", "eerie, skeptical", "deadpan, gossipy"],
        "roles_a": ["barmaid", "innkeeper", "wagon-driver", "retired peat-cutter", "cooper", "dockhand"],
        "roles_b": ["off-duty watchman", "ferrywoman", "courier", "bowyer", "drover", "sellsword"],
        "topics": [
            "Rumor that {rumor} near {place}.",
            "Banter about {mishap} and whether the watch will care.",
            "Hushed warning about {threat} spotted past {place}.",
        ],
        "rumors": [
            "two tax clerks fled with a chest of stamped silver",
            "a guild factor paid a bargehand to hide a sealed crate under barley",
            "the toll-keeper vanished leaving his iron ledger open",
            "a traveling tinker is passing lead coins washed in tin",
        ],
        "mishaps": [
            "a spooked pack-mule kicking over three sacks of rye flour",
            "a drunken knight challenging a barrel-maker to a wooden-sword bout",
            "a hedge-mage accidentally freezing the well-chain solid",
        ],
        "threats": [
            "pale green marsh-lights drifting over drowned willows",
            "ridge-wolves stalking the salt-road caravans",
            "unmarked flatboats slipping past the river chain at night",
        ],
    },
    "mage_immaterial": {
        "scenes": [
            "Chalk-dusted cloister bench outside the tower library",
            "Damp stone cellar with a cooling brass astrolabe",
            "Rooftop observatory with ink freezing in a small pot",
            "Quiet archive alcove smelling of vellum and ozone",
            "Ruined courtyard with frost forming inside a carved stone ring",
        ],
        "moods": ["dry, empirical", "eerie, testy", "sharp, austere", "curious, wary"],
        # No comma in a role: the validator's speaker pattern excludes commas, so a
        # comma here makes every card that draws this role unmatchable.
        "roles_a": ["wardwright", "hedge-arcanist", "archivist", "chronomancer", "mortuary-mage"],
        "roles_b": ["apprentice theoretician", "collegiate scholar", "spirit-binder", "retired battle-mage", "junior scribe"],
        "topics": [
            "Debating whether {phenomenon} comes from caster intent or simple phase tension in the immaterial.",
            "Arguing why {phenomenon} behaved strangely near {place} after the last storm.",
            "Disagreeing over whether {artifact} can anchor the immaterial or merely steady the caster's mind.",
        ],
        "phenomena": [
            "a soured threshold ward", "distorted reflections when scrying across running water",
            "thin seams leaking into mundane sleep", "unequal time-drift inside the veil",
            "a cold-flame lantern sipping from a ley-eddy",
        ],
        "artifacts": [
            "Third-Age true-name lexicons", "cold-iron threshold pins",
            "sealed glass spirit-scales", "copper grounding rods",
        ],
    },
    "blacksmith": {
        "scenes": [
            "Open smithy beside the tannery ditch, coke-fire roaring",
            "Back anvil of a guild forge, hammer-scale glittering on packed earth",
            "Low stone forge smelling of hot scale and burnt horn",
        ],
        "moods": ["focused, blunt", "tense, skeptical", "grumpy, hurried"],
        "roles_a": ["armorer", "weaponsmith", "forgemaster", "master smith"],
        "roles_b": ["huntsman", "crossbowman", "caravan guard", "woodcutter", "militia sergeant"],
        "topics": [
            "Re-forging {gear} using {metal}; smith quotes {ask} silvers, buyer needs it before riding to {place}.",
            "Arguing whether {metal} will hold an edge against {foe} or snap in winter frost.",
        ],
        "gear": ["a notched boar-spear", "twenty heavy bodkin arrows", "a split lamellar shoulder-plate", "a chipped woodsman's axe", "a cracked halberd socket"],
        "metals": ["dwarf-slag steel", "inlaid silver wire", "cold-iron rod", "fold-tempered bog-iron", "star-iron shavings"],
        "foes": ["bog-wights", "ridge-tuskers", "armored brigands", "river-trolls"],
    },
    "stables": {
        "scenes": [
            "Timber coaching stable near the north postern, wet straw steaming",
            "Tack room smelling of tallow grease and saddle soap",
            "Cobblestone stable yard beside the water trough",
        ],
        "moods": ["wary, brisk", "dry, amused", "urgent, irritated"],
        "roles_a": ["ostler", "farrier", "head groom", "stable-mistress"],
        "roles_b": ["king's courier", "junior knight", "caravan drover", "out-rider"],
        "topics": [
            "Choosing between a tall gelding and a dun ridge-pony for {place} after {omen}.",
            "Inspecting {tack} bought from a crossroad peddler that is about to lame a mount.",
        ],
        "omens": ["a wyvern shadow crossed the valley", "wolves howled past the toll-arch", "sleet glazed the switchbacks"],
        "tack": ["fake wind-charmed horseshoes", "a dry-rotted girth strap", "crooked winter caulks", "lead-weighted bit rings"],
    },
    "herbalist": {
        "scenes": [
            "Low-ceilinged drying shed hung with duskroot and silvermoss",
            "Garden stall behind the apothecary wall, bees humming over witch-thyme",
            "Crowded herb counter smelling of crushed mint and bitter rue",
        ],
        "moods": ["calm, cautious", "curious, guarded", "mildly exasperated"],
        "roles_a": ["herbalist", "apothecary", "hedge-healer", "root-mistress"],
        "roles_b": ["mire-trapper", "root-digger", "charcoal-burner", "hunter"],
        "topics": [
            "Buying {herb} for {ailment}; herbalist warns against mixing it with strong spirits.",
            "A forager trying to sell wild {herb} picked off barrow-turf near {place} for {ask} silvers.",
        ],
        "herbs": ["ghost-nettle salve", "moon-dew blossoms", "dried basilisk-leaf", "bog-saffron paste", "silvermoss poultice"],
        "ailments": ["bog-canker", "marsh-shakes", "frost-bite itch", "night-cough"],
    },
    "alchemist": {
        "scenes": [
            "Soot-stained cellar workshop, glass retorts ticking over blue spirit-lamps",
            "Narrow apothecary backroom behind an iron lattice",
            "Cramped tower attic smelling of brimstone and boiled vinegar",
        ],
        "moods": ["edgy, pedantic", "suspicious, transactional", "alarmed, curt"],
        "roles_a": ["master alchemist", "distiller", "guild tincturer"],
        "roles_b": ["journeyman", "night-scout", "apprentice", "relic-broker"],
        "topics": [
            "Troubleshooting a cloudy batch of {concoction} ruined by cut {reagent}.",
            "Haggling quietly over three vials of {concoction} without a guild wax stamp; asking {ask} silvers.",
        ],
        "concoctions": ["bottled ember", "winter-tallow frost-oil", "quicksilver varnish", "flash-chalk slurry", "ether-salt distillate"],
        "reagents": ["salamander ash", "kiln-lime", "crude vitriol", "bog-sulfur"],
    },
    "hospital": {
        "scenes": [
            "Whitewashed chirurgeon's ward smelling of lye soap and boiled cloves",
            "Quarantine porch outside the plague-ward, vinegar braziers smoking",
            "Infirmary hallway lit by low tallow sconces",
        ],
        "moods": ["weary, steady", "hushed, urgent", "firm, tired"],
        "roles_a": ["ward-healer", "chirurgeon", "abbey physick"],
        "roles_b": ["orderly", "caravan captain", "wounded sellsword", "watch corporal"],
        "topics": [
            "Rationing the last pot of {supply} after the supply cart missed the ford at {place}.",
            "Testing whether a feverish traveler has plain swamp-ague or the {curse} using a silver coin.",
        ],
        "supplies": ["bone-knitting salve", "clean alder splints", "poppy-milk draught", "boiled wound-linen"],
        "curses": ["grey-blight", "hollow-fever", "cold-shiver curse"],
    },
    "church": {
        "scenes": [
            "Cold nave of Saint Orla's Abbey, beeswax candles guttering near the alms-box",
            "Under-crypt reliquary behind an iron grille, air smelling of myrrh",
            "Temple stone steps muffled by heavy oak doors",
        ],
        "moods": ["quiet, dry", "solemn, uneasy", "guarded, polite"],
        "roles_a": ["sacristan", "prelate", "door-warden", "abbey deacon"],
        "roles_b": ["novice", "aged sexton", "weary traveler", "guild merchant"],
        "topics": [
            "Checking a cracked wax seal on {relic} after the watch hounds bayed at the third bell.",
            "Arguing over a stingy merchant offering mutton-tallow instead of beeswax for a blessing to {place}.",
        ],
        "relics": ["a saint's bone-casket", "the brass sanctuary bell-rope", "an old penance-ledger", "the south-yard reliquary"],
    },
    "noble_district": {
        "scenes": [
            "Stone terrace above the canal gardens, glass lanterns behind wrought iron",
            "Service alley behind a marble townhouse, sedan chair waiting by the gate",
            "Wide flagstone avenue lined with warded street-lamps",
        ],
        "moods": ["polished, biting", "hushed, impatient", "aloof, annoyed"],
        "roles_a": ["lesser lady", "house steward", "charter-factor", "seneschal"],
        "roles_b": ["young lord", "cynical valet", "rival noble", "guild envoy"],
        "topics": [
            "Trading veiled barbs about {scandal} before the {charter} renews in spring.",
            "Complaining in whispers about sourcing {luxury} and bribing witnesses after a duel.",
        ],
        "scandals": ["selling off winter carriage-horses to pay debts", "a cancelled betrothal", "unpaid wine bills since Michaelmas"],
        "charters": ["salt-charter", "harbor-berth lease", "river-toll patent"],
        "luxuries": ["twelve glasshouse frost-orchids", "Velmar lace cuffs", "imported amber wine"],
    },
    "guard_post": {
        "scenes": [
            "East gatehouse brazier, sleet hissing on hot coals, portcullis chains creaking",
            "Checkpoint bar across the river bridge, mist rising off dark water",
            "Watchtower landing overlooking the outer culvert ditch",
        ],
        "moods": ["bored, watchful", "stern, suspicious", "tense, curt"],
        "roles_a": ["watch corporal", "gate sergeant", "tower sentry"],
        "roles_b": ["young watchman", "sweating teamster", "night lookout", "caravan clerk"],
        "topics": [
            "Inspecting a wagon from {place} whose manifest lists dried ginger while smelling of {contraband}.",
            "Comparing notes on forged transit seals and rumored {danger} near {place}.",
        ],
        "contraband": ["smuggled ember-dust", "brimstone kegs", "unstamped frost-oil", "tax-free silver bars"],
        "dangers": ["bridge-troll spoor", "unlit smuggler flatboats", "cutpurses working the toll-line"],
    },
    "road_peddler": {
        "scenes": [
            "Mud-rutted king's road beside a weathered mile-stone, tin pans clattering",
            "Steep gravel switchback with one wooden wheel wedged in a washout",
            "Crossroads camp under three dead pines, kettle hissing over twigs",
        ],
        "moods": ["chatty, shrewd", "stressed, practical", "cautious, polite"],
        "roles_a": ["tinker-peddler", "cloth-peddler", "pot-seller", "salt-hawker"],
        "roles_b": ["dusty wayfarer", "rival peddler", "armed scout", "drover"],
        "topics": [
            "Trading road-news about the broken ferry at {place} and a {trinket} for {trade}.",
            "Arguing while levering a stuck wheel out of a rut before nightfall brings ridge-wolves.",
        ],
        "trinkets": ["brass-washed cold-iron pin", "waxed tinder-tube", "cracked copper ladle", "hedge-blessed salt charm"],
        "trades": ["two dry flints", "a strip of trail-jerky", "half a loaf of oat-bread", "four coppers"],
    },
    "road_bandits": {
        "scenes": [
            "Mossy ravine above a sunken cart-track, twilight mist in the brambles",
            "Cold ash pit inside a ruined toll-house off the turnpike",
            "Narrow birch-lined track with a felled log across the ruts",
        ],
        "moods": ["tense, irritable", "paranoid, sharp", "low, threatening"],
        "roles_a": ["highwayman", "bandit lead", "cutpurse"],
        "roles_b": ["cautious archer", "jumpy lookout", "deserter"],
        "topics": [
            "Arguing over whether to ambush a lone carriage from {place} carrying {ward}.",
            "Splitting stolen coin and discovering {hot_loot} that could draw mage-hounds.",
        ],
        "wards": ["brass ward-chimes swaying in dead air", "a tower-sealed dispatch tube", "two silver-inlaid outrider lanterns"],
        "hot_loot": ["a warm lead box with a three-ring tower seal", "a guildmaster's gold signet", "a humming glass vial"],
    },
}


def build_scenario_card(rng: random.Random, biome: str, single_bark: bool = False) -> dict[str, Any]:
    spec = BIOME_SPECS[biome]
    scene = f"{rng.choice(spec['scenes'])}, {rng.choice(TIME_WEATHER)}."
    mood = rng.choice(spec["moods"])
    place = rng.choice(PLACES)

    ask = rng.randint(6, 24)
    floor = max(3, ask - rng.randint(2, 5))
    bud = max(2, floor + rng.randint(-1, 2))

    # Fill template slots safely
    tpl = rng.choice(spec["topics"])
    fmt_vals = {
        "place": place,
        "ask": ask,
        "floor": floor,
        "bud": bud,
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
        "scandal": rng.choice(spec.get("scandals", ["unpaid debt"])),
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

    # Pick distinct speaker names with distinct starting letters
    n1 = rng.choice(NAMES)
    n2 = rng.choice([n for n in NAMES if n != n1 and n[0] != n1[0]])
    t1 = rng.sample(TRAITS, 2)
    t2 = rng.sample(TRAITS, 2)
    r1 = rng.choice(spec["roles_a"])
    r2 = rng.choice(spec["roles_b"])

    if single_bark:
        cast_names = [n1]
        cast_block = f"- {n1} ({r1}, {t1[0]}, {t1[1]})"
        mode = "single_bark"
        topic = rng.choice([
            f"Short ambient bark commenting on {fmt_vals['place']} and a local annoyance.",
            f"Short spoken warning to a passerby about {rng.choice(['the weather', 'bad coin', 'curfew', 'slick cobbles', 'a local hazard'])} near {fmt_vals['place']}.",
            f"Short overheard grumble while working at the {biome.replace('_', ' ')} about rising tolls or sloppy craft.",
        ])
    else:
        cast_names = [n1, n2]
        cast_block = (
            f"- {n1} ({r1}, {t1[0]}, {t1[1]})\n"
            f"- {n2} ({r2}, {t2[0]}, {t2[1]})"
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
        out.append({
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
        })
    return out


# =============================================================================
# 4. OpenAI-Compatible API Client (stdlib only)
# =============================================================================

def call_teacher(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.85,
    max_tokens: int = 420,
    timeout: int = 60,
    no_thinking: bool = False,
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
            return data["choices"][0]["message"].get("content") or ""
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 429 or 500 <= exc.code < 600:
                if attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(2 ** attempt)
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
    ap.add_argument("--derive-next-turn", action="store_true", help="Also emit next_turn slices from each valid scene")
    ap.add_argument("--no-thinking", action="store_true", help="Send enable_thinking=False in chat completion payload")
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
            print(f"\n--- DRY RUN CARD {i+1} ({card['biome']} / {card['mode']}) ---")
            print(card["prompt"].rstrip())
        return

    if not args.api_key:
        sys.exit("Error: set --api-key or OPENAI_API_KEY (or use --dry-run N).")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    accepted = 0
    rejects: Counter[str] = Counter()
    soft_warns: Counter[str] = Counter()
    idx_counter = 0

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
                no_thinking=args.no_thinking,
            )
        except Exception as exc:
            return None, f"api_error:{type(exc).__name__}"
        ok, reason, clean_comp = validate_dialogue(card, raw)
        if not ok:
            return None, reason
        full = card["prompt"] + clean_comp
        row = {
            "id": f"gen_{biome[:3]}_{job_idx:06d}",
            "split": "sft_only",
            "biome": biome,
            "mode": card["mode"],
            "mood": card["mood"],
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
                    continue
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


if __name__ == "__main__":
    main()
