#!/usr/bin/env python3
"""Generate the RPG-NPC SFT dataset from role voice banks.

The dataset teaches a small byte-level LM to render one NPC turn: a short reply in
that NPC's role voice that carries a fact the game supplied. Prompt grammar (see
docs/rpg-npc-sft.md):

    ### role: blacksmith
    ### voice: gruff, terse
    ### said: "Cold iron. Cold hands. You want blade, you pay first."
    ### player: Where next?
    ### intent: quest
    ### facts: {{quest_place}} | the wheel's been dead a month
    ### reply: Head for {{quest_place}}. The wheel's been dead a month. Go armed.

Fact modes:
  slot       the facts line carries a literal token ({{quest_place}}, {{rumor_who}},
             {{item}}) that the reply must repeat, so the engine can substitute the
             exact proper noun after generation.
  paraphrase the facts line carries plain prose; the reply must carry the same
             subject and detail in its own words.

Usage:
    uv run python tools/sft/gen_rpg_sft.py --check-banks
    uv run python tools/sft/gen_rpg_sft.py --per-role 520 --seed 1337
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "collect"))
from normalise import normalise  # noqa: E402

BANKS_DIR = ROOT / "tools" / "sft" / "banks"
OUT_DIR = ROOT / "data" / "processed" / "sft"

INTENTS = ["greet", "quest", "rumor", "gossip", "trade", "warn", "refuse", "farewell", "none"]
FACT_INTENTS = ["greet", "quest", "rumor", "gossip", "trade", "warn"]
RUMOR_INTENTS = ["rumor", "gossip"]
SLOT_INTENTS = ["quest", "rumor", "gossip", "trade", "warn"]
TOKENS = ("{{quest_place}}", "{{rumor_who}}", "{{item}}")

# Slots an authored frame may use.
SLOTS = {"fact", "detail", "rumor", "rumor_who", "item", "player", "npc_name"}

# Which slots carry the fact subject, and which carry the hearsay, per intent.
# Slot names, without braces.
SUBJECT_SLOTS = {i: {"fact"} for i in FACT_INTENTS}
SUBJECT_SLOTS.update({"rumor": {"fact", "rumor_who"}, "gossip": {"fact", "rumor_who"}})
HEARSAY_SLOTS = {"rumor": {"rumor", "detail"}, "gossip": {"rumor", "detail"}}
# A greeting may name where the NPC is, but need not: it is scene-setting, not a
# quest fact. Frames without a subject slot are still usable for these intents.
OPTIONAL_FACT_INTENTS = {"greet"}

# ---------------------------------------------------------------- shared pools

ROLE_HOME = {
    "blacksmith": "the smithy", "herbalist": "the herb stall", "innkeeper": "the common room",
    "guard": "the gate", "merchant": "the shop", "priest": "the chapel",
    "hunter": "the forest edge", "fisher": "the boat shed", "noble": "the hall",
    "beggar": "the corner by the well", "scholar": "the scriptorium", "child": "the yard",
    "bandit": "the woods", "bard": "the square", "wizard": "the tower",
    "sailor": "the quay", "farmer": "the field gate", "gravedigger": "the churchyard",
}

# The model is asked to handle a name; these are the only names that may appear.
ROLE_NAMES = {
    "blacksmith": "Varr", "herbalist": "Maelin", "innkeeper": "Berta", "guard": "Corin",
    "merchant": "Halder", "priest": "Sister Anwen", "hunter": "Rusk", "fisher": "Old Tam",
    "noble": "Lady Iselde", "beggar": "Pike", "scholar": "Doctor Vess", "child": "Nim",
    "bandit": "Grull", "bard": "Lys", "wizard": "Magister Ourn", "sailor": "Kell",
    "farmer": "Bram", "gravedigger": "Sib",
}

PLACES = [
    ("the old mill on the weir", "the wheel's been dead a month"),
    ("the smithy at the crossroads", "the forge has gone cold"),
    ("the chapel on the hill", "nobody's been up there since the fever"),
    ("the tollhouse on the north road", "the gate's been barred from the inside"),
    ("the drowned quarry", "the water's still rising"),
    ("the burnt granary", "the roof came down in the storm"),
    ("the watchtower past the pines", "the keeper won't talk to anyone"),
    ("the tanner's row", "there's a light in the window at night"),
    ("the bridge with the broken span", "the door's been open since the feast"),
    ("the cave behind the waterfall", "the stones are all moved"),
    ("the old monastery", "the bells stopped ringing"),
    ("the shepherd's hut on the ridge", "someone's been paying for the room"),
    ("the salt road depot", "the cart track's washed out"),
    ("the cellar under the tavern", "it's flooded to the second step"),
    ("the signal tower", "the watch keeps turning up missing"),
    ("the camp at the ford", "the horses won't go near it"),
    ("the windmill on the moor", "the sign's been taken down"),
    ("the fish market", "the smoke comes out wrong"),
    ("the toll gate", "there's a debt on the name"),
    ("the hunting lodge", "the road's blocked past the bend"),
    ("the weir keeper's cottage", "the shutters stay shut all day"),
    ("the chalk pit", "the carts go down and don't come up"),
    ("the sunken barge", "there's rope still tied to the rail"),
    ("the shrine in the hollow", "the offerings are all fresh"),
]

GENERIC_TRAVEL = [
    "you'll want daylight for it", "nobody goes there after dark",
    "the road's rough past it", "take someone with you",
    "don't linger once you're there", "the road's closed past that point",
    "the way there is not safe at night", "people avoid it, and not saying why",
    "it's a cold walk and longer than it looks", "ask again when the weather turns",
]

# (entity, hearsay sentence)
RUMORS = [
    ("a red-haired stranger", "They have been seen at the weir after dark."),
    ("the miller's boy", "They have not been seen in three days."),
    ("the peddler in the green coat", "They have been asking about the road."),
    ("the reeve's daughter", "They are to be married and nobody's happy."),
    ("the courier from the coast", "They brought news and left no word."),
    ("the old woman in the lane", "They have been paid for silence."),
    ("the tax collector", "They were seen at the smithy before dawn."),
    ("the blacksmith's apprentice", "They have been asking after work."),
    ("the hunting party", "They came back one horse short."),
    ("the ferryman", "They have not taken the crossing in three nights."),
    ("the company of soldiers", "They are billeted at the tollhouse."),
    ("the girl with the cough", "They have been asking for herbs."),
]

RUMOR_HEDGES = [
    "that's what the road says", "you'll want to check it yourself",
    "make of it what you like", "I heard it from someone who heard it",
    "don't ask me how I know", "no one says it twice",
]

ITEMS = [
    ("a whetstone", "it's honest stone, no grit"),
    ("a bundle of salt-iron nails", "they'll hold in wet wood"),
    ("a bundle of dried herbs", "it'll keep a season in a dry room"),
    ("a waxed cord", "it won't tangle if you coil it right"),
    ("a tin of lamp oil", "it burns clean and long"),
    ("a patched travelling cloak", "it keeps the rain off"),
    ("a sack of meal", "it's ground coarse, but it's meal"),
    ("a hand lamp", "the wick is trimmed and ready"),
    ("a stoppered flask", "the cork is sound"),
    ("a roll of waxed canvas", "it folds to nothing and holds water"),
    ("a bridle strap", "the stitching is doubled where it matters"),
    ("a bundle of kindling", "it's dry and it catches fast"),
    ("a borrowed ledger", "you'll want to give it back"),
    ("a map of the north road", "the ink's faded but the road's the road"),
    ("a repair kit for a pack", "everything in it fits one slot"),
    ("a pot of tar", "it seals a seam in one coat"),
    ("a coil of rope", "it's good hemp, not hemp-fibre"),
    ("a sharpened stake", "the point is dressed properly"),
    ("a good knife", "the edge holds a hair's breadth"),
    ("a hooded lantern", "the hood cuts the wind off the flame"),
]

TRADE_DETAILS = [
    "the price is fixed", "I don't haggle on that", "you can look it over first",
    "it's paid for, not given", "no credit, no exceptions",
    "it'll outlast the thing you're buying it for", "there's stock behind it",
    "I've only the one",
]

WARN_DETAILS = [
    "the road is not safe after dark", "there have been disappearances on that stretch",
    "the river took two men there last week", "wolves have been coming down off the ridge",
    "they've been asking questions and taking answers", "the bridge is out and the ford is deep",
    "the water rises faster than you'd think", "something has been moving on that path",
    "keep to the marked stones and no further", "the last three who went that way did not write",
]

WARN_GENERIC = [
    "the road is not safe after dark", "there have been disappearances on that stretch",
    "the river is high and swift there", "wolves come down off the ridge in bad weather",
    "they have been asking questions on that road", "the water rises faster than you'd think",
    "keep to the marked stones and no further", "something moves on that path and it moves often",
]

GREET_DETAILS = [
    "been here long enough to know the faces", "always open, more or less",
    "come in out of the weather", "the door's never shut for someone with a question",
    "you'll have to forgive the mess", "mind the step, it's worn",
]

PLAYER_LINES = {
    "greet": ["Morning.", "Hello.", "You busy?", "Got a minute?", "Any work?",
              "Hello there.", "Say, you look lost.", "Any news?", "Looking for work.",
              "Evening.", "I need to ask you something.", "Cold out, isn't it.",
              "Long road today.", "Is this the right place for that?"],
    "quest": ["Where next?", "Point me somewhere.", "Got a task?", "I need a place to go.",
              "Where should I head?", "Any work going?", "What's next?",
              "Who wants something done?", "Give me a job.", "Where is it worth going?",
              "I need a lead.", "Where do I go?", "Anything you need doing?"],
    "rumor": ["Heard anything?", "Any word on the road?", "Seen anything odd?",
              "What are people saying?", "Anything worth knowing?", "You heard anything?",
              "Is there anything I should have heard?", "What's the news?",
              "Anyone been asking about it?", "Has anyone come through with news?",
              "Talk?"],
    "gossip": ["How's the town?", "Who should I watch out for?", "Any trouble?",
               "What's the mood here?", "Who's got trouble?", "Who's been talking?",
               "Who's in a mess?", "Who do people avoid?",
               "Anyone quarrelling?", "Who's been asking after who?"],
    "trade": ["What do you have?", "I need supplies.", "How much for that?",
              "Got anything useful?", "What do you charge?", "I need it today.",
              "What have you got?", "Can you do this cheaper?", "I need it to last.",
              "Do you have anything in stock?", "How much for the small one?"],
    "warn": ["Is it safe out there?", "Any trouble ahead?", "What should I avoid?",
             "Anything dangerous?", "Is that road worth it?", "Should I worry?",
             "What's the trouble out there?", "Am I walking into something?",
             "Tell me what to watch for.", "Has anyone come back from that way?"],
    "refuse": ["Tell me everything you know.", "I need the truth.", "Don't hold back.",
               "You know more than you're saying.", "Come on, all of it.",
               "I've earned that much.", "What aren't you telling me?",
               "Just the facts.", "Is it bad?", "You've heard something."],
    "farewell": ["Thanks, that's all.", "Right, I'll be off.", "I'll leave you to it.",
                 "Goodbye.", "That's enough for now.", "I'll not keep you.",
                 "Right you are.", "Off I go.", "Cheers.", "I'll come back later.",
                 "That's me for now.", "Right. I'll be going."],
    "none": ["What's going on here?", "Anything to report?", "Tell me something.",
             "You seen anything?", "What's new?", "Give me a line.",
             "Has anything happened?", "Any movement?", "What's the talk?",
             "Nothing to tell me?"],
}

FOLLOW_UP_INTENTS = ["quest", "rumor", "gossip", "warn", "greet", "trade", "farewell"]

# ------------------------------------------------------------------ text utils

ALLOWED_CAPS = {"i", "aye", "ay", "mm", "oh", "ah", "eh", "hmm"}
# Capitalised common nouns a bard may use. Not proper nouns: they name nothing
# specific, they are style.
POETIC_NOUNS = {"road", "moon", "sun", "sea", "song", "songs", "stage", "sky", "star",
                 "stars", "wind", "bard", "game", "god", "lord"}
SLOT_RE = re.compile(r"\{([a-z_]+)\}")
TOKEN_RE = re.compile(r"\{\{(?:quest_place|rumor_who|item)\}\}")


def strip_tokens(text: str) -> str:
    return TOKEN_RE.sub(" ", text)


def proper_nouns(text: str) -> list[str]:
    """Capitalised words that are neither clause-initial nor contractions."""
    found = []
    for sent in re.split(r"(?<=[.!?;:])\s+", text.strip()):
        words = sent.split()
        for word in words[1:] if words else []:
            bare = word.strip(".,!?;:\"'")
            if not bare or "'" in bare or len(bare) < 3:
                continue
            if bare[0].isupper() and bare.lower() not in ALLOWED_CAPS and bare.lower() not in POETIC_NOUNS:
                found.append(bare)
    return found


def ngrams(words: list[str], n: int) -> set[tuple]:
    return {tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def sentence_capitalise(text: str) -> str:
    """Capitalise the first letter of every sentence (details are stored lowercase)."""
    def up(match: re.Match) -> str:
        return match.group(1) + match.group(2).upper()
    return re.sub(r"(^|[.!?]\s+)([a-z])", up, text)


# ------------------------------------------------------------------- bank load

REQUIRED_INTENTS = set(INTENTS)


def load_banks(banks_dir: Path) -> dict:
    banks = {}
    for path in sorted(banks_dir.glob("*.json")):
        if path.name.startswith("_"):
            continue
        with path.open() as fh:
            bank = json.load(fh)
        banks[bank["role"]] = bank
    return banks


def check_text(text: str, kind: str) -> list[str]:
    problems = []
    if not text.strip():
        return [f"empty {kind}"]
    if not text.isascii():
        problems.append(f"non-ascii {kind}: {text!r}")
    if re.search(r"\d", text):
        problems.append(f"digit in {kind}: {text!r}")
    for name in SLOT_RE.findall(strip_tokens(text)):
        if name not in SLOTS:
            problems.append(f"unknown slot {{{name}}} in {kind}: {text!r}")
    # A slot value ends a clause, so a capital after a slot starts a sentence.
    masked = re.sub(r"\{[a-z_]+\}", ". ", text)
    for word in proper_nouns(masked):
        problems.append(f"proper noun {word!r} in {kind}: {text!r}")
    n = len(text.split())
    limit = 30 if kind == "frame" else 20
    if n > limit:
        problems.append(f"{kind} too long ({n} words): {text!r}")
    return problems


def check_bank(bank: dict) -> list[str]:
    problems = []
    role = bank.get("role", "<missing>")
    traits = bank.get("traits") or []
    if not (2 <= len(traits) <= 4):
        problems.append(f"{role}: traits must be 2-4, got {len(traits)}")
    for t in traits:
        if not re.fullmatch(r"[a-z][a-z'-]*( [a-z][a-z'-]*)*", t):
            problems.append(f"{role}: trait {t!r} is not lowercase words")
    accent = bank.get("accent") or {}
    if "name" not in accent or "note" not in accent:
        problems.append(f"{role}: accent needs name and note")
    sayings = bank.get("sayings") or []
    if len(sayings) < 12:
        problems.append(f"{role}: needs >=12 sayings, got {len(sayings)}")
    frames = bank.get("frames") or {}
    missing = REQUIRED_INTENTS - set(frames)
    if missing:
        problems.append(f"{role}: missing intents {sorted(missing)}")
    extra = set(frames) - REQUIRED_INTENTS
    if extra:
        problems.append(f"{role}: unknown intents {sorted(extra)}")
    seen = set()
    for intent in sorted(set(frames) & REQUIRED_INTENTS):
        fl = frames[intent]
        if len(fl) < 6:
            problems.append(f"{role}/{intent}: needs >=6 frames, got {len(fl)}")
        for fr in fl:
            problems.extend(f"{role}/{intent}: {p}" for p in check_text(fr, "frame"))
            if intent in FACT_INTENTS:
                slots = set(SLOT_RE.findall(fr))
                if intent not in OPTIONAL_FACT_INTENTS and not (SUBJECT_SLOTS[intent] & slots):
                    problems.append(f"{role}/{intent}: frame lacks a subject slot: {fr!r}")
            elif "{fact}" in fr:
                problems.append(f"{role}/{intent}: frame must not use {{fact}}: {fr!r}")
            key = fr.strip().lower()
            if key in seen:
                problems.append(f"{role}: duplicate frame {fr!r}")
            seen.add(key)
    for s in sayings:
        problems.extend(f"{role}/saying: {p}" for p in check_text(s, "saying"))
        if s.strip().lower() in seen:
            problems.append(f"{role}: saying duplicates a frame: {s!r}")
    for intent in RUMOR_INTENTS:
        usable = eligible_frames(bank, intent)
        if len(usable) < 3:
            problems.append(
                f"{role}/{intent}: only {len(usable)} frames can carry both subject and hearsay")
    return problems


def eligible_frames(bank: dict, intent: str) -> list[str]:
    """Frames that can carry the fact.

    For rumours that means a subject slot ({fact} is the where, {rumor_who} the
    who) AND a hearsay slot ({rumor} or {detail}). A frame may use both subject
    slots: they name different things now, so it says the subject once.
    """
    frames = bank["frames"][intent]
    if intent not in HEARSAY_SLOTS:
        return frames
    good = []
    for f in frames:
        slots = set(SLOT_RE.findall(f))
        if not (slots & SUBJECT_SLOTS[intent]):
            continue
        if not (slots & HEARSAY_SLOTS[intent]):
            continue
        good.append(f)
    return good


# ------------------------------------------------------------------- sampling

class Fact:
    """What a turn carries: the subject, the detail, and how they must appear."""

    def __init__(self, subject: str, detail: str, facts_line: str,
                 rumor: str = "", rumor_who: str = "", item: str = "",
                 mode: str = "paraphrase"):
        self.subject = subject
        self.detail = detail
        self.facts_line = facts_line
        self.rumor = rumor
        self.rumor_who = rumor_who
        self.item = item
        self.mode = mode

    def value_for(self, slot: str) -> str:
        return {
            "fact": self.subject,
            "detail": self.detail,
            "rumor": self.rumor,
            "rumor_who": self.rumor_who,
            "item": self.item,
        }.get(slot, "")


def required_for(frame: str, fact: Fact) -> list[tuple[str, str]]:
    """(slot, value) pairs the reply must contain: what the frame claims to carry."""
    req = []
    for slot in set(SLOT_RE.findall(frame)):
        value = fact.value_for(slot)
        if value:
            req.append((slot, value))
    return req


def build_fact(intent: str, mode: str, role: str, rng: random.Random) -> Fact:
    if intent == "greet":
        home = ROLE_HOME.get(role, "here")
        detail = rng.choice(GREET_DETAILS)
        return Fact(home, detail, f"{home} | {detail}")
    if intent == "quest":
        place, det = rng.choice(PLACES)
        if mode == "slot":
            detail = rng.choice(GENERIC_TRAVEL)
            return Fact("{{quest_place}}", detail, f"{{{{quest_place}}}} | {detail}", mode=mode)
        return Fact(place, det, f"{place} | {det}")
    if intent == "warn":
        place, _ = rng.choice(PLACES)
        if mode == "slot":
            detail = rng.choice(WARN_GENERIC)
            return Fact("{{quest_place}}", detail, f"{{{{quest_place}}}} | {detail}", mode=mode)
        detail = rng.choice(WARN_DETAILS)
        return Fact(place, detail, f"{place} | {detail}")
    if intent == "trade":
        item, det = rng.choice(ITEMS)
        if mode == "slot":
            detail = rng.choice(TRADE_DETAILS)
            return Fact("{{item}}", detail, f"{{{{item}}}} | {detail}", item="{{item}}", mode=mode)
        return Fact(item, det, f"{item} | {det}", item=item)
    if intent in RUMOR_INTENTS:
        # A rumour has a who and a where. {fact} is the where, {rumor_who} the who.
        # Three fields, so "the old woman in the lane" and "the chapel on the
        # hill" do not run together into one phrase.
        ent, hearsay = rng.choice(RUMORS)
        place, _ = rng.choice(PLACES)
        who = "{{rumor_who}}" if mode == "slot" else ent
        return Fact(place, hearsay, f"{who} | {place} | {hearsay}",
                    rumor=hearsay, rumor_who=who, mode=mode)
    return Fact("", "", "none")


KEEP_CASE_SLOTS = {"npc_name", "player"}
# A clause-valued slot (detail, hearsay) must not sit after a preposition:
# "for the last three who went that way did not write" is not English.
PREPOSITIONS = {"for", "about", "with", "at", "to", "from", "in", "on", "of", "by",
                "against", "concerning", "regarding", "into", "onto", "over", "under",
                "near", "behind", "beside", "without", "like", "through", "past"}


def fill(frame: str, fact: Fact, npc_name: str) -> str:
    values = {
        "fact": fact.subject,
        "detail": fact.detail,
        "rumor": fact.rumor,
        "rumor_who": fact.rumor_who,
        "item": fact.item,
        "player": "traveler",
        "npc_name": npc_name,
    }
    # One pass, left to right: a replaced value is never rescanned, so a
    # token-valued slot ({{rumor_who}}) cannot be rewritten by a later
    # {{...}} substitution. A value inserted mid-clause is lowercased so it
    # reads as part of that clause; sentence_capitalise restores the capital
    # when the value lands at a sentence start.
    pieces = []
    pos = 0
    for match in SLOT_RE.finditer(frame):
        pieces.append(frame[pos:match.start()])
        name = match.group(1)
        value = values.get(name, match.group(0))
        prefix = "".join(pieces).rstrip()
        if (name not in KEEP_CASE_SLOTS and prefix
                and prefix[-1] not in ".!?:;\"'" and value[:1].isupper()
                and not any(c.isupper() for c in value[1:])):
            value = value.lower()
        # A value that ends a sentence and is followed by a comma keeps the
        # comma: "... at the weir after dark, and no more."
        after = frame[match.end():].lstrip()
        if value.endswith(".") and after.startswith(","):
            value = value[:-1]
        pieces.append(value)
        pos = match.end()
    pieces.append(frame[pos:])
    out = "".join(pieces)
    out = re.sub(r"\s+", " ", out).strip()
    out = re.sub(r"\s+([.,!?])", r"\1", out)
    out = re.sub(r"\.{2,}", ".", out)
    out = re.sub(r"\.\s*\.", ".", out)
    out = re.sub(r",\s*\.", ".", out)
    out = re.sub(r"^[^A-Za-z{]+", "", out)     # a reply never starts with a stray dot
    if out and out[-1] not in ".!?":
        out += "."
    out = sentence_capitalise(out)
    return out


# --------------------------------------------------------------- reply checks

def check_reply(reply: str, fact: Fact, intent: str, shown: list[str],
                allow_names: set[str], required: list[str]) -> str:
    """Return "" if the reply is acceptable, else a short reason."""
    if not reply or not reply.strip():
        return "empty"
    if not reply.isascii():
        return "non-ascii"
    if re.search(r"\d", reply):
        return "digit"
    if SLOT_RE.search(strip_tokens(reply)):
        return "unfilled slot"
    if not reply.startswith("{{"):
        first_alpha = next((c for c in reply if c.isalpha()), "")
        if not first_alpha.isupper():
            return "no leading capital"
    if reply[-1] not in ".!?":
        return "no terminal punctuation"
    n_words = len(reply.split())
    if n_words > 40:
        return f"too long ({n_words} words)"
    if not (1 <= len(sentences(reply)) <= 3):
        return "sentence count"
    for sent in sentences(reply):
        if sent and sent[0].islower():
            return "sentence not capitalised"
    # What the frame claims to carry must appear in the reply, once per slot
    # that carries it. Two slots may carry the same value (trade uses {fact}
    # and {item} for the same goods); the reply then says it twice, which is
    # what the frame asked for.
    token_counts: dict[str, int] = {}
    prose_counts: dict[str, int] = {}
    for _slot, value in required:
        if value.startswith("{{"):
            token_counts[value] = token_counts.get(value, 0) + 1
        else:
            key = value.lower()
            prose_counts[key] = prose_counts.get(key, 0) + 1
    for token, want in token_counts.items():
        got = reply.count(token)
        if got < want:
            return "fact not carried"
        if got > want:
            return "subject repeated"
    low_reply = reply.lower()
    for key, want in prose_counts.items():
        got = low_reply.count(key)
        if got < want:
            return "fact not carried"
        if got > want:
            return "subject repeated"
    # A clause-valued slot must end its clause and must not hang off a
    # preposition ("for the last three who went that way did not write").
    for clause in (fact.detail, fact.rumor):
        if not clause or len(clause.split()) < 4:
            continue
        probe = clause.lower().rstrip(".")
        idx = low_reply.find(probe)
        while idx >= 0:
            before = reply[:idx].rstrip().split()
            after = reply[idx + len(probe):].lstrip()
            before_word = before[-1].lower().strip(".,!?;:") if before else ""
            if before_word in PREPOSITIONS:
                return "clause misplaced"
            if after and after[0] not in ".!?:;,":
                return "clause spliced"
            idx = low_reply.find(probe, idx + 1)
    if intent not in FACT_INTENTS:
        low = reply.lower()
        for place, _ in PLACES:
            if place.lower() in low:
                return "invented a place"
        for ent, _ in RUMORS:
            if ent.lower() in low:
                return "invented an entity"
        for item, _ in ITEMS:
            if item.lower() in low:
                return "invented an item"
    for word in proper_nouns(reply):
        if word in allow_names or word.lower() in ALLOWED_CAPS:
            continue
        return f"proper noun {word!r}"
    reply_words = [w.lower().strip(".,!?\"'") for w in reply.split()]
    for ex in shown:
        ex_words = [w.lower().strip(".,!?\"'") for w in ex.split()]
        if ngrams(reply_words, 6) & ngrams(ex_words, 6):
            return "echoes an example"
    return ""


# ------------------------------------------------------------------ assembly

def make_sample(role: str, bank: dict, intent: str, rng: random.Random) -> dict | None:
    frames = eligible_frames(bank, intent)
    if intent in SLOT_INTENTS and rng.random() < 0.4:
        mode = "slot"
    else:
        mode = "paraphrase"

    trait_pool = list(bank["traits"])
    accent = bank.get("accent") or {}
    if accent.get("trait"):
        trait_pool.append(accent["trait"])
    rng.shuffle(trait_pool)
    traits = trait_pool[: rng.choice([2, 2, 3])]

    n_shots = rng.choices([0, 1, 2, 3], weights=[0.15, 0.35, 0.30, 0.20])[0]
    shots = rng.sample(bank["sayings"], n_shots) if n_shots else []

    n_turns = rng.choices([1, 2, 3, 4], weights=[0.62, 0.22, 0.11, 0.05])[0]
    intents = [intent]
    pool = [i for i in FOLLOW_UP_INTENTS if i != intent]
    while len(intents) < n_turns:
        intents.append(rng.choice(pool))

    npc_name = ROLE_NAMES.get(role, "")
    allow_names = set(npc_name.split()) if npc_name else set()

    turns = []
    for t_intent in intents:
        turn_frames = eligible_frames(bank, t_intent)
        if mode == "slot" and t_intent in RUMOR_INTENTS:
            # In slot mode the name is a token the engine substitutes, so the
            # frame has to carry the {rumor_who} slot for the token to land.
            turn_frames = [f for f in turn_frames if "rumor_who" in SLOT_RE.findall(f)]
        if not turn_frames:
            return None
        accepted = None
        for _ in range(12):
            candidate = build_fact(t_intent, mode, role, rng)
            frame = rng.choice(turn_frames)
            reply = fill(frame, candidate, npc_name)
            req = required_for(frame, candidate)
            reason = check_reply(reply, candidate, t_intent, shots, allow_names, req)
            if not reason:
                accepted = (candidate, reply, req)
                break
        if accepted is None:
            return None
        candidate, reply, req = accepted
        player_line = rng.choice(PLAYER_LINES[t_intent])
        turns.append({
            "player": player_line,
            "intent": t_intent,
            "facts": candidate.facts_line,
            "reply": reply,
            "mode": candidate.mode,
            "required": req,
        })

    header = [f"### role: {role}", f"### voice: {', '.join(traits)}"]
    header += [f'### said: "{s}"' for s in shots]
    blocks = [
        f"### player: {t['player']}\n### intent: {t['intent']}\n"
        f"### facts: {t['facts']}\n### reply: {t['reply']}"
        for t in turns
    ]
    prompt = "\n".join(header) + "\n" + "\n".join(blocks[:-1]) + "\n### reply:"
    return {
        "source": "prosium/synthetic-rpg-npc",
        "split": "sft_only",
        "role": role,
        "traits": traits,
        "accent": accent.get("name", "none"),
        "n_shots": n_shots,
        "intent": intent,
        "mode": mode,
        "turns": turns,
        "prompt": prompt,
        "target": turns[-1]["reply"],
        "text": "\n".join(header) + "\n" + "\n".join(blocks),
    }


def write_examples_doc(rows: list[dict], path: Path) -> None:
    """A human-readable sheet: two prompts per role, for review."""
    by_role: dict[str, list[dict]] = {}
    for row in rows:
        by_role.setdefault(row["role"], []).append(row)
    lines = [
        "# RPG-NPC SFT: sample prompts",
        "",
        "Generated by `tools/sft/gen_rpg_sft.py` (seed 1337). Two prompts per role,",
        "taken from the generated corpus, so the voices can be reviewed by eye.",
        "The reply is the training target; everything above it is the prompt.",
        "",
    ]
    for role in sorted(by_role):
        samples = by_role[role]
        slot = next((s for s in samples if s["mode"] == "slot"), None)
        para = next((s for s in samples if s["mode"] == "paraphrase"), None)
        chosen = [s for s in (slot, para) if s]
        if len(chosen) < 2:
            chosen = samples[:2]
        lines.append(f"## {role}")
        lines.append("")
        for sample in chosen:
            lines.append("```")
            lines.append(sample["text"])
            lines.append("```")
            lines.append("")
    path.write_text("\n".join(lines))


# ---------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banks", default=str(BANKS_DIR))
    ap.add_argument("--out", default=str(OUT_DIR / "rpg_npc_sft.jsonl"))
    ap.add_argument("--eval-out", default=str(OUT_DIR / "rpg_npc_sft_eval.jsonl"))
    ap.add_argument("--per-role", type=int, default=520)
    ap.add_argument("--eval-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--check-banks", action="store_true")
    args = ap.parse_args()

    banks = load_banks(Path(args.banks))
    if not banks:
        print(f"no banks found in {args.banks}", file=sys.stderr)
        return 1
    print(f"{len(banks)} banks: {', '.join(sorted(banks))}")

    problems = []
    for role, bank in sorted(banks.items()):
        problems.extend(check_bank(bank))
    # A trait shared by two roles makes the ### voice: line ambiguous.
    trait_owners: dict[str, list[str]] = {}
    for role, bank in banks.items():
        for trait in bank.get("traits") or []:
            trait_owners.setdefault(trait, []).append(role)
    for trait, owners in sorted(trait_owners.items()):
        if len(owners) > 1:
            problems.append(f"trait {trait!r} shared by roles {sorted(owners)}")
    if problems:
        print(f"\n{len(problems)} bank problems:", file=sys.stderr)
        for p in problems[:80]:
            print("  " + p, file=sys.stderr)
        if args.check_banks:
            return 1
    else:
        print("banks OK")
    if args.check_banks:
        return 0

    rng = random.Random(args.seed)
    out_rows, eval_rows, failures = [], [], 0

    def normalise_row(row: dict) -> dict:
        """Repo rule: every corpus goes through the shared typography table."""
        row["text"] = normalise(row["text"])
        row["prompt"] = normalise(row["prompt"])
        row["target"] = normalise(row["target"])
        for turn in row["turns"]:
            turn["reply"] = normalise(turn["reply"])
            turn["facts"] = normalise(turn["facts"])
        return row

    for role in sorted(banks):
        bank = banks[role]
        usable = [i for i in INTENTS if eligible_frames(bank, i)]
        if not usable:
            print(f"  {role}: no usable intents, skipped")
            continue
        made, attempts = 0, 0
        while made < args.per_role and attempts < args.per_role * 25:
            attempts += 1
            intent = rng.choice(usable)
            sample = make_sample(role, bank, intent, rng)
            if sample is None:
                failures += 1
                continue
            made += 1
            (eval_rows if rng.random() < args.eval_frac else out_rows).append(sample)
        print(f"  {role}: {made} samples (attempts {attempts})")

    out_rows = [normalise_row(r) for r in out_rows]
    eval_rows = [normalise_row(r) for r in eval_rows]
    # The held-out split must not share a sample with train.
    train_texts = {r["text"] for r in out_rows}
    before = len(eval_rows)
    eval_rows = [r for r in eval_rows if r["text"] not in train_texts]
    print(f"eval rows dropped as train duplicates: {before - len(eval_rows)}")

    out_path = Path(args.out)
    eval_path = Path(args.eval_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for path, rows in ((out_path, out_rows), (eval_path, eval_rows)):
        with path.open("w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")

    manifest = {
        "generator": "tools/sft/gen_rpg_sft.py",
        "seed": args.seed,
        "per_role": args.per_role,
        "roles": sorted(banks),
        "train_rows": len(out_rows),
        "eval_rows": len(eval_rows),
        "failed_attempts": failures,
        "train_file": str(out_path.relative_to(ROOT)),
        "eval_file": str(eval_path.relative_to(ROOT)),
    }
    with out_path.with_suffix(".manifest.json").open("w") as fh:
        json.dump(manifest, fh, indent=2)

    write_examples_doc(out_rows, ROOT / "docs" / "rpg-npc-sft-examples.md")

    print(f"\ntrain {len(out_rows)} -> {out_path}")
    print(f"eval  {len(eval_rows)} -> {eval_path}")
    print(f"failed attempts: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
