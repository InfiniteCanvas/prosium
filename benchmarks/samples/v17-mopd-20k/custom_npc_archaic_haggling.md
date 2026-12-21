# `v17-mopd-20k` Custom NPC, Archaic-Register & Market-Haggling Samples (`runs/v17-mopd-20k/ckpt_best.pt` @ step `2400`)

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

**6-turn rollout (`306.1` B/s):**
```text
Corwin: "Fourteen coppers for the tinker, and I'll not haggle past the third bell."
Nessa: "Fourteen, and you carry the kettle yourself -- the spout's dented, so the corward is lined."
Corwin: "It was sealed when I came in. Eighteen coppers, and you care what the copper says."
Nessa: "I care what you say. Seven plus the bundle of sage and I'll carry it out myself."
Corwin: "Seven and the sage, and I take the coppers with the sage on them."
Nessa: "Then the sage goes with you. Eighteen and the copper, and I set the bundle down myself."
```

**One-shot scene (`eos=True`, `389.8` B/s):**
```text
Nessa: "Fourteen coppers for the tinker, and I'll thank you not to count the sage again."
Corwin: "It's tinkering the copper. Eleven plus the sage, and I want the sage's seal on it."
Nessa: "The seal's for the canvas. This one's for the alms barrel, and the canvas's dented."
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

**6-turn rollout (`362.1` B/s):**
```text
Vane: "Thirty-two silvers for the silver ring, and I'll not haggle past the ford."
Dora: "The silver's stamped with the saint's mark, and the signet is mine. The stone is yours."
Vane: "The stone's worth more than your price. Nineteen and the ring, and I carry it out myself."
Dora: "Nineteen. The ring stays in my pocket until the silvers are properly checked."
Vane: "Then the silvers' worth is my price. Take the ring and the two coppers before the fog lifts."
Dora: "The silver's worth eighteen. The rest is yours."
```

**One-shot scene (`eos=True`, `411.3` B/s):**
```text
Vane: "Thirty-one silvers, and the signet is still whole. I want it back before the fog thickens."
Dora: "It's stained green and the seal's minced. You can see the brim through the gap."
Vane: "It came off the salt clerk's ship. The stone's gone green, and the glass was still wet."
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

**4-turn rollout (`304.0` B/s):**
```text
Brother Aldous: "The fen-lantern is lit, Dame Ethelwyn. The chapel is warm enough for a shower before then."
Dame Ethelwyn: "The chapel holds water and a bed. I am not here to settle the coins on your altar."
Brother Aldous: .
Dame Ethelwyn: 
```

### archaic_bellman_bark (`eos=True`, `401.5` B/s)
```text
Scene: Wind-scoured abbey cloister under iron-grey cloud, rain drumming on leaden eaves.
Mood: stern, archaic
Topic: Short archaic warning to loiterers near the sanctum steps before midnight matins.
Cast:
- Sexton Oswin (bell-ringer, dour, formal)
Dialogue:
Sexton Oswin: "Mind the sanctum bells, man of the sexton -- the sanctum does not wait on midnight midnight, and matins come at matins."
```

### archaic_apothecary_bark (`eos=True`, `435.6` B/s)
```text
Scene: Narrow oak-timbered apothecary cramped with dried mandrake, brass scales, and tallow smoke.
Mood: dry, antiquated
Topic: Short ambient remark grumbling over adulterated myrrh and idle apprentices.
Cast:
- Master Bartholomew (apothecary, pedantic, irritable)
Dialogue:
Master Barthologe: "Three silvers for the myrrh salve, and the idle apprentary swears his master can provide for his customers by the day of his coming."
```

### gutenberg_chronicle (open archaic prose, `436.2` B/s)
```text
Thou knowest well, O God, that in the beginning they had all the animals and birds that were in the world to help them, and they have been living amongst us as well as we have been, and they were so
```

### gutenberg_letter (open archaic prose, `406.0` B/s)
```text
Madam, I beseech you , beside my son's promise, that you will take care to answer them with the utmost courtesy.
```

## 3. Structured RPG NPC Barks (`### reply:`)

### rpg_merchant_trade (`eos=True`, `370.7` B/s)
```text
### role: merchant
### voice: shrewd, polite
### player: What have you got for sale?
### intent: trade
### facts: rusted astrolabe | twelve silvers | the south quay
### reply: Look at this to see what one of those bills costs. I have one of those, and the price is the same as last time.
```

### rpg_guard_rumor (`eos=True`, `333.3` B/s)
```text
### role: guard
### voice: curt, suspicious
### player: Any trouble by the gates?
### intent: warn
### facts: the salt-merchant's clerk | the east postern | Two sealed casks vanished before dawn.
### reply: The east postern. Keep to the marked road and do not stop.
```

### rpg_scholar_quest (`eos=True`, `399.9` B/s)
```text
### role: scholar
### voice: formal, anxious
### player: Need anything fetched?
### intent: quest
### facts: the sunken archive | brass cipher-wheel | fifty coppers
### reply: The errand goes to the sunken archive. Brass cipher-wheel is where it happened. I will mark it down before thou go.
```

### rpg_sailor_greet (`eos=True`, `365.0` B/s)
```text
### role: sailor
### accent: clipped, nautical
### voice: jovial, loud
### player: Quiet evening by the docks.
### intent: greet
### facts: the grey brigantine | black fog
### reply: The grey brigantine. Come aboard, if your books are down.
```

### rpg_beggar_gossip (`eos=True`, `397.0` B/s)
```text
### role: beggar
### accent: raspy
### voice: wary, sly
### player: Who slips through here after curfew?
### intent: gossip
### facts: the lantern-maker's boy | the collapsed well | He carries copper keys in a waxed rag.
### reply: They say the lantern-maker's boy is in trouble at the collapsed well. I feel bad about it, 'cos I know the family well. He carries copper keys in a waxed rag.
```
