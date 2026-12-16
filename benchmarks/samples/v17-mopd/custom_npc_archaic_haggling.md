# `v17-mopd` Custom NPC, Archaic-Register & Market-Haggling Samples (`runs/v17-mopd/ckpt_best.pt` @ step `2400`)

Generated with `StaticV16Decoder(mode="compile_inner_cudagraph")`, `temperature=0.72`, `min_p=0.06`, `dry_mult=0.8`, `dry_min_len=10` (and `T=0.70, top_p=0.90` for structured RPG barks).

## 1. Market Haggling (Turn-by-Turn 6-Turn & One-Shot)

### market_copper_kettle
```text
Scene: Steep cobbled spice-market below the brass clocktower, wet canvas awnings dripping, charcoal braziers hissing.
Mood: sharp, playful
Topic: Tin-lined copper kettle with a dented spout; tinker asking 14 coppers, cook offering 8 plus a bundle of dried sage.
Cast:
- Corwin (tinker, boastful, shrewd)
- Nessa (cook, blunt, thrifty)
Dialogue:
```

**6-turn rollout (`305.8` B/s):**
```text
Corwin: "Twenty-one for the town, and the kettle splits when I try to pull the lid."
Nessa: "Seven coppers. The sage's bowl is still standing."
Corwin: "I can't hang two sides on my own handle. Twenty-one."
Nessa: "It'll snap if you dry it too long. Seven, and I'll tell you which parts he wants held out."
Corwin: "He wants them set separate so the water doesn't flow together."
Nessa: "Then set the bowl on the almswork and I'll have it wrapped in soiled cloth."
```

**One-shot scene (`eos=True`, `380.0` B/s):**
```text
Nessa: "Twenty-one silvers for the kettle. The spout's down to the third hand, so you've got the whole bellows."
Corwin: "Third hand buys me steep sleeves and a steady hand. Twenty-one for the kettlings, and you carry them out of this corward fire with your corpse under the armpit."
Nessa: "I'll carry them. Twenty-two and you tell me what the spout does to my axle splitting."
```

### market_silver_signet
```text
Scene: Lamplit pawn-booth beside the harbour sluice, fog curling over crates of salted herring.
Mood: guarded, calculating
Topic: Tarnished silver signet ring missing its sea-glass stone; seller wants 30 silvers, broker offers 19 and asks no questions.
Cast:
- Vane (broker, calm, skeptical)
- Dora (sailor, desperate, proud)
Dialogue:
```

**6-turn rollout (`320.0` B/s):**
```text
Vane: "Twenty-one silvers for the linen. The stone held a weather-charter and it's been sounding since the fog."
Dora: "Then I'll take the silver and burn it at the step below."
Vane: "Burn it before the light sets. The sea-glass stone comes up thick."
Dora: "It's two silvers the weight, and the sea-glass's worth four to any boatman."
Vane: "Then we burn it at twenty. The sluice's dry and the channel crooked -- me with the burning too."
Dora: "Twenty for the silver. And I'll tell the smith to watch the cargo carts before they light the stone."
```

**One-shot scene (`eos=True`, `384.4` B/s):**
```text
Dora: "Twenty-one silvers for the stone. The stone costs me nine at the market, and I won't have it at the bottom."
Vane: "Twenty for silvers. The sluice wouldn't hold salt water again."
Dora: "Salt water burns the chalk off the coat and leaves the grey tattoo. Thirteen silvers."
```

## 2. Archaic-Register NPC Scenes, Barks & Prose

### archaic_chapel_watch
```text
Scene: Lichen-crusted lychgate beside an ancient stone abbey, owl-light falling, vesper bell tolling.
Mood: solemn, foreboding
Topic: Heavy-cloaked wayfarer asking shelter before the frost moon rises and the fen-lanterns awaken.
Cast:
- Brother Aldous (porter, archaic, grave)
- Dame Ethelwyn (pilgrim, resolute, weary)
Dialogue:
```

**4-turn rollout (`339.9` B/s):**
```text
Brother Aldous: "The frost moon's already coming down on the abbey towns. I want to see it."
Dame Ethelwyn: "Then I go to the lanterns. The road tonight is dry -- I'll want the porter's belt by dusk."
Brother Aldous: "He's already on the stone below. The second bell won't ring before then."
Dame Ethelwyn: "He sleeps on the same stone. The fen-lanterns won't light when the lamps go out."
```

### archaic_bellman_bark (`eos=True`, `365.8` B/s)
```text
Scene: Wind-scoured abbey cloister under iron-grey cloud, rain drumming on leaden eaves.
Mood: stern, archaic
Topic: Short archaic warning to loiterers near the sanctum steps before midnight matins.
Cast:
- Sexton Oswin (bell-ringer, dour, formal)
Dialogue:
Sexton: "Keep to the marked step and don't stop to count the mariners who walk the columns before dawn."
```

### archaic_apothecary_bark (`eos=True`, `404.7` B/s)
```text
Scene: Narrow oak-timbered apothecary cramped with dried mandrake, brass scales, and tallow smoke.
Mood: dry, antiquated
Topic: Short ambient remark grumbling over adulterated myrrh and idle apprentices.
Cast:
- Master Bartholomew (apothecary, pedantic, irritable)
Dialogue:
Master: "The brass scale on the lantern's tip is already split clean. Say that slower and I'll be setting it up myself as well."
```

### gutenberg_chronicle (open archaic prose, `245.0` B/s)
```text
Thou knowest well, my good lord, that no watchman upon the outer wall can possibly be concealed from thee by the old baron of Galway."
```

### gutenberg_letter (open archaic prose, `421.4` B/s)
```text
Madam, I beseech you pardon the boldness of this hasty epistle; for since the day of my birth, you have never attended me in the den, and I would that you had not seen me as you have. But when I tell you the reason, I must owe you a humble acknowledgment. There is nothing in the world I can tell you, and nothing
```

## 3. Structured RPG NPC Barks (`### reply:`)

### rpg_merchant_trade (`eos=True`, `369.3` B/s)
```text
### role: merchant
### voice: shrewd, polite
### player: What have you got for sale?
### intent: trade
### facts: rusted astrolabe | twelve silvers | the south quay
### reply: Look at the price of rusted astrolabe before you buy. It came up for salutary consideration.
```

### rpg_guard_rumor (`eos=True`, `387.2` B/s)
```text
### role: guard
### voice: curt, suspicious
### player: Any trouble by the gates?
### intent: warn
### facts: the salt-merchant's clerk | the east postern | Two sealed casks vanished before dawn.
### reply: The salt-merchant's clerk is the name in it. The east postern is where it happened.
```

### rpg_scholar_quest (`eos=True`, `405.0` B/s)
```text
### role: scholar
### voice: formal, anxious
### player: Need anything fetched?
### intent: quest
### facts: the sunken archive | brass cipher-wheel | fifty coppers
### reply: The destination is the sunken archive. Brass cipher-wheel is the name given to the destination. I have nothing more to add.
```

### rpg_sailor_greet (`eos=True`, `341.4` B/s)
```text
### role: sailor
### accent: clipped, nautical
### voice: jovial, loud
### player: Quiet evening by the docks.
### intent: greet
### facts: the grey brigantine | black fog
### reply: You found the grey brigantine. Few come this way.
```

### rpg_beggar_gossip (`eos=True`, `403.0` B/s)
```text
### role: beggar
### accent: raspy
### voice: wary, sly
### player: Who slips through here after curfew?
### intent: gossip
### facts: the lantern-maker's boy | the collapsed well | He carries copper keys in a waxed rag.
### reply: The lantern-maker's boy was at the collapsed well. I have seen him since then. He was at the collapsed well last week.
```
