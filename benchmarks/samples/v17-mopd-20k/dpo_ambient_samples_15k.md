# v16 Ambient NPC SFT Samples (`runs/v17-dpo-ambient-20k/ckpt_best.pt`)

## Held-Out NLL & Validation Summary
- **eval_gen NLL:** `1.0385` bpb (`{'ambient_scene': {'n': 220, 'weighted_bpb': 1.0167, 'mean_bpb': 1.01096}, 'next_turn': {'n': 423, 'weighted_bpb': 1.12572, 'mean_bpb': 1.12058}, 'single_bark': {'n': 40, 'weighted_bpb': 0.9801, 'mean_bpb': 0.96857}}`)
- **eval_gold NLL:** `1.2516` bpb (`{'ambient_scene': {'n': 38, 'weighted_bpb': 1.21147, 'mean_bpb': 1.21278}, 'next_turn': {'n': 79, 'weighted_bpb': 1.38701, 'mean_bpb': 1.38554}, 'single_bark': {'n': 7, 'weighted_bpb': 1.19829, 'mean_bpb': 1.20017}}`)
- **Gold greedy pass:** `76/124` (`61.3%`), EOS `100.0%`, `290` B/s
- **Gold sampled pass:** `60/124` (`48.4%`), EOS `96.0%`, `rep-3=0.0565`, `distinct-2=0.7615`
- **Gen-eval sampled pass:** `411/683` (`60.2%`), EOS `96.6%`, `rep-3=0.0571`

## Live Interactive 6-Turn Rollouts & One-Shot Scenes

### live_market_haggle (`market_haggling`)
```text
Scene: Crowded lantern-lit canvas stall beside the weigh-house, wet cobbles, dusk bell tolling.
Mood: shrewd, impatient
Topic: Secondhand brass astrolabe with a hairline crack on the horizon ring; seller asking 24 silvers, buyer offering 16 plus a waxed wolfskin.
Cast:
- Garrick (tinker, shrewd, hurried)
- Sera (surveyor, blunt, thrifty)
Dialogue:
```
**Turn-by-turn 6-turn rollout (`ok=True`, `ok`):**
```text
Garrick: "Twenty-four silvers for the brass astrology, Sera. The hairline's cracked clean through and still smells of candle-flame."
Sera: "It's hairline brass, Garrick. It's cracked at the horizon, and the crack runs at the flank of the astrologer's hair."
Garrick: "So the wax's cracked. I need twenty-six and a single silver."
Sera: "Seventeen, and you take the wolfskin with it. I've a waxed box in the cart with the tin strap."
Garrick: "Twenty-five, and you carry it yourself. I'll not have my name on the table."
Sera: "Twenty-six. I'll write it in my ledger so you can read it after."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Sera: "Twenty-four silvers for the astrolabe, Garrick. The hairline's cracked an inch and the horizon's still swinging."
Garrick: "The hairline is sound and the wick is still holding. Seventeen silvers, and I carry it myself."
Sera: "Seventeen? I've got sixteen in my purse and I can spare the wolfskin."
```

### live_tavern_gossip (`tavern_gossip`)
```text
Scene: Low-beamed taproom near the dry-dock gate, peat smoke stinging the eyes, rain on shutters.
Mood: guarded, gossipy
Topic: Customs barge anchored since midnight with shuttered lantern ports and armed toll-clerks on the jetty.
Cast:
- Bram (caulker, observant, wary)
- Mirek (carter, restless, blunt)
Dialogue:
```
**Turn-by-turn 6-turn rollout (`ok=True`, `ok`):**
```text
Bram: "Three barges, all heading toward the jetty. Set the barge down and keep your boots off the stone."
Mirek: "They've been standing in the rain since the lantern port shut. What's the toll-clerk counting out the coppers for?"
Bram: "Two coppers each, and he can say who paid the toll at dawn."
Mirek: "One copper for the clerk, one for the smugglers. I'm not signing for the lot twice."
Bram: "Then sign too. I want the toll-man who stood at the port gate till the rain died."
Mirek: "I'll sign for the barge besides. Mind the pan -- it's been sitting sideways since the last cart left."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Mirek: "The barge's at the stone piling. Two carts, one dry pole, and nobody crosses until I'm seen walking the door."
Bram: "Then you'll walk the door and call it settled. The lantern's still lit, and the port's shuttered tonight."
Mirek: "There's a clerk on the jetty row who says the water's forgotten. Signed for the captain's office before the bell."
```

### live_guard_post (`guard_post`)
```text
Scene: North gatehouse archway under dripping arrow-slits, brazier crusted in grey ash, curfew horn faded.
Mood: weary, suspicious
Topic: Two peat-carts queued outside the portcullis with forged salt-ward stamps on mismatched hides.
Cast:
- Sergeant Hale (watch officer, blunt, cynical)
- Otta (pikeman, nervous, dutiful)
Dialogue:
```
**Turn-by-turn 6-turn rollout (`ok=False`, `bad_line_format`):**
```text
Sergeant Hale: "Two peat-cart slips out of the portculliSerge. Two stamps on the salt-ward hides, and the ward-master wants the mark sealed before the cart leaves."
Otta: "Sealed is not stamped. Seal the hides and let me see the coin before I speak."
Sergeant Hale: 
Otta: "Then we set the salt in the sealed store, and you watch the porch while I work."
Sergeant Hale: 
Otta: 
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Sergeant Hale: "Two carts quit the portculli at dusk. The salt-wards cracked on the first settlement, and the market watch wants the tally before the bell."
Otta: "Then the warden can weigh the stamps and see who signed for them."
Sergeant Hale's fingers trembled as he read the stamps. "The ward was repaired after the flood. The carts are closed and the pikes are written."
```

### live_mage_immaterial (`mage_immaterial`)
```text
Scene: Chalk-scored cellar vault under the bell-foundry, copper condensers sweating, frost on the cistern rim.
Mood: dry, focused
Topic: Whether a humming cold-silver ward-pin is bleeding resonance from a buried conduit or simply mis-grounded.
Cast:
- Vesper (ward-wright, methodical, skeptical)
- Kael (apprentice, eager, superstitious)
Dialogue:
```
**Turn-by-turn 6-turn rollout (`ok=True`, `ok`):**
```text
Vesper: "Third time this week, the conduit has been carried cold since the last bell. I counted the silver before the conduit."
Kael: "Then it's bleeding. The pin has been short three naught moments, and the silver's sweating through the ground."
Vesper: "I scraped the ground when I took it off the cistern. It was full of mortar."
Kael: "Mortar doesn't carry a chalk stamp like a serial number. That conduit is sinking, and I've looked at it."
Vesper: "So the ward-conduit isn't reacting. It sits in the chalk and the ward-pin sinks the moment it shifts in the air."
Kael: "Then we burn the pin. I'll write the ward-pin's name and we'll see whose conduit the sinking is."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Vesper: "The pin's gone green at the rim. That conduit was still grey when I lifted it."
Kael: "Grounded conduit, aye, but the silver sweats like rot. Cold-silver doesn't run a humming pin like that."
Vesper: "Then some dead carter mis-grounding the conduit. Someone must have been drawing the silver out to make it climb."
```

## Custom Single Barks

### bark_market (`market_haggling`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Rain-slicked spice stall by the canal steps, awnings sagging with puddle weight.
Mood: annoyed, blunt
Topic: Short ambient bark scolding browsers for handling dry saffron bags with wet gloves.
Cast:
- Yorik (merchant, testy, stingy)
Dialogue:
Yorik: "Mind the saffron bag, it's been sitting in the dry steps since the last bag."
```

### bark_blacksmith (`blacksmith`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Charcoal smithy beside the horse-pond, slack-tub hissing, bellows wheezing.
Mood: tired, grumpy
Topic: Short overheard grumble while straightening a bent wagon-tire in bad light.
Cast:
- Dora (farrier, blunt, weary)
Dialogue:
Dora: "This tire snapped clean at the tip -- the whole wagon should be stiff by morning. I'll be stiff when the light goes down."
```

### bark_guard (`guard_post`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Timber toll-bar on the causeway before dawn, marsh fog knee-deep on the planks.
Mood: cold, suspicious
Topic: Short spoken warning to a passerby about curfew patrols and slick bridge-timber.
Cast:
- Rulf (toll-guard, dry, watchful)
Dialogue:
Rulf: "Best walk the curfew road after dark, friend -- the bridge gate shuts at the second bell, and nobody's passed the shed since."
```

### bark_bandits (`road_bandits`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Sunken cart-track beneath wind-twisted pines, bruised cloud rolling over the ridge.
Mood: tense, irritable
Topic: Short ambient bark complaining about damp bowstrings and late scouts.
Cast:
- Tarn (highwayman, impatient, sharp)
Dialogue:
Tarn: "Three coppers at the bridge for the late scouts, and the bowstrings' worth more than the riders' wages."
```

## Sampled Held-Out Gold Prompts (Market, Tavern, Blacksmith, Mage, Guards)

### mkt_01 (market_haggling / ambient_scene, `ok=False`, `scene_lines=3`)
```text
Scene: Rainy fish-market stall at dusk, lanterns smoking.
Mood: blunt, hurried
Topic: Crate of salted herring; asking 14 coppers, seller floor 10, buyer budget 11.
Cast:
- Maren (fishmonger, blunt, eager to pack up before the storm worsens)
- Tovik (carter, thrifty, suspicious of soft salt-fish)
Dialogue:
Maren: "Fourteen coppers, and I'll throw in the salted crate -- the salt's sound as it sits."
Tovik: "Thirteen. The crate is sealed, and the stall keeps its salt."
Maren: "Then you can have the stall and a half-crate of honey. Ten coppers, counted now."
```

### mkt_02 (market_haggling / ambient_scene, `ok=False`, `scene_lines=3`)
```text
Scene: Crowded horse-fair near the south gate, midday dust.
Mood: sharp, defensive
Topic: Secondhand iron bridle with a cracked cheek-ring; asking 3 silvers, seller floor 2 silvers, buyer wants it for 1 silver and 6 coppers.
Cast:
- Haldor (tinker, chatty, defensive about his metalwork)
- Brenna (scout, sharp-eyed, in a hurry)
Dialogue:
Brenna: "The bridle was sound when I bought it. Three silvers and the cracked crack, Haldor."
Haldor: "Sound iron, no split at the corner. Two silvers, and I throw in the cheek-ring beneath the socket."
Brenna: "Silver with a cracked socket still stands until it cracks at the heel. Two silver, and I take it for two silvers."
```

### mkt_03 (market_haggling / ambient_scene, `ok=False`, `scene_lines=3`)
```text
Scene: Quiet apothecary booth under a striped awning, morning breeze.
Mood: calm, neighbourly
Topic: Two vials of feverfew oil; asking 22 coppers each, seller floor 36 for both, buyer trying to trade beeswax plus coin.
Cast:
- Sela (herbalist, calm, proud of clean distillations)
- Oren (apiarist, polite, short on silver this week)
Dialogue:
Sela: "Twenty-two coppers, Oren. The feverfew vials are worth more than the oil in them."
Oren: "The bottle is still short, so it's your ledger. The wax is plugged in."
Sela: "The wax is clean. The oil is whole, and the bottle has not left my shelf."
```

### mkt_04 (market_haggling / ambient_scene, `ok=False`, `scene_lines=3`)
```text
Scene: Torchlit night bazaar in the lower quarter, loud drums nearby.
Mood: dry, playful
Topic: Silver-inlaid dice cup claimed to be from Velmar; asking 8 silvers, seller floor 5, buyer knows the hallmark is forged.
Cast:
- Jasko (curio dealer, theatrical, evasive)
- Nira (gambler, dry, amused)
Dialogue:
Nira: "Eight silvers for the cup, and I'll not haggle past the cut."
Jasko: "Velmar wants it in a bond before the second bell. Eight is a robbery, and I'll want the warrant before I touch the cup."
Nira: "Five silvers is robbery. I've seen the factor work his cup twice."
```

### mkt_05 (market_haggling / ambient_scene, `ok=False`, `scene_lines=3`)
```text
Scene: Muddy lumber yard outside the east wall, smell of wet pine.
Mood: gruff, brisk
Topic: Twelve seasoned oak planks; asking 5 silvers total, seller floor 4 silvers 2 coppers, buyer needs them before roof-mending tomorrow.
Cast:
- Garrik (sawyer, gruff, unhurried)
- Lida (innkeeper, brisk, stressed about a leaking loft)
Dialogue:
Garrik: "Three planks of oak, already seasoned. Five silvers the tall, and I'll not haggle past dusk."
Lida: "The seasoned leaves are sound enough to stop a fair heave. Three silvers, and I carry them myself."
Garrik: "Fair to start a heavy one with a wet hand. The other two come off my bench at market."
```

### mkt_06 (market_haggling / ambient_scene, `ok=False`, `scene_lines=3`)
```text
Scene: Narrow cloth-dyers' alley, bolts of wool hanging overhead.
Mood: nervous, proud
Topic: Bolt of madder-red wool; asking 6 silvers, seller floor 5, buyer comparing prices with the guild hall.
Cast:
- Pella (weaver, brisk, proud)
- Tomas (tailor's apprentice, nervous, watching his master's purse)
Dialogue:
Tomas: "Six silvers, and you'll want it before I take the lot."
Pella: "Six is robbery for a bolt that smells of madder. Five silvers, and I'll throw in the waxed linen on the bottom strap."
Tomas: "The wax is the guild seal. It's yours to mark."
```

### tav_01 (tavern_gossip / ambient_scene, `ok=False`, `scene_lines=3`)
```text
Scene: Smoky corner booth of the Rusty Plough, late evening, rain on shutters.
Mood: cynical, hushed
Topic: Rumor that Bailiff Drelm dismissed two tax clerks after silver went missing from Ashford Weir.
Cast:
- Yenna (barmaid, observant, cynical about officials)
- Kel (off-duty watchman, tired, careful what he confirms)
Dialogue:
Yenna: "Bailiff's been dismissed at the weir gate twice, and the toll-clerk still says he stood in the rain."
Kel: "Then the tax clerk can take his claim. The weir men have already told the toll-keeper."
Yenna: "Tell him the clerks went missing after the silver went missing. He will want to know why the straw was so full."
```

### tav_02 (tavern_gossip / ambient_scene, `ok=False`, `scene_lines=3`)
```text
Scene: Long oak bench near the hearth, grease-stained trenchers, loud laughter nearby.
Mood: boisterous, dry
Topic: Banter about a mule that kicked over the baker's flour cart on Tallowgate Hill.
Cast:
- Bram (wagon-driver, boisterous, exaggerates everything)
- Hessa (ferrywoman, dry, enjoys puncturing Bram's stories)
Dialogue:
Bram: "The mule split light at the first stone, and the baker says the cart sat over the hill till the ferry rope."
Hessa: "Says whose bread? Mules are the same in Tallowgate."
Bram: "Tallowgate, mules don't carry flour. The horse said the cart had a cracked hoof and would turn back by noon."
```

### tav_03 (tavern_gossip / ambient_scene, `ok=False`, `scene_lines=3`)
```text
Scene: Dim taproom at the Broken Oar, midday lull, floorboards creaking.
Mood: eerie, skeptical
Topic: Rumor that lantern lights were seen drifting over Cinderfen where no barge has passed in ten years.
Cast:
- Old Wilem (retired peat-cutter, superstitious, slow-spoken)
- Mira (courier, practical, mud-splattered)
Dialogue:
Mira: "That lantern's been lit at Cinderfen, Wilem. Someone came in at dusk with nothing but a lantern."
Old Wilem: "Then somebody lights a lantern to pretend it's only a courier. The water's gone soft as a bowstring."
Mira: "Soft as a bow. They've been doing it since the frost broke, and the watch still sent word."
```

### tav_04 (tavern_gossip / ambient_scene, `ok=False`, `scene_lines=3`)
```text
Scene: Crowded dice table by the tavern stairs, ale spilled on the wood.
Mood: rowdy, teasing
Topic: Friendly trash-talk over a losing streak and gossip about a mercenary captain hiring guards for the salt road.
Cast:
- Rorek (sellsword, loud, down four coppers)
- Talia (bowyer, sharp, winning)
Dialogue:
Rorek: "That salt road's gone under the ferry tomorrow, and the mercenary's already paid my ferryman two coppers a head."
Talia: "Two coppers for a bucket of salt the road's been hiding. That's a weight off my purse, Rorek."
Rorek: "You'd split it with a man who counts credits."
```

### tav_05 (tavern_gossip / ambient_scene, `ok=False`, `scene_lines=3`)
```text
Scene: Quiet bar counter near closing time, tallow stubs guttering.
Mood: deadpan, gossipy
Topic: Rumor that the miller's son secretly bought passage on a grain barge to escape an arranged marriage.
Cast:
- Jori (innkeeper, deadpan, hears everything)
- Petrin (cooper, nosey, nursing his last mug)
Dialogue:
Jori: "Three strangers saw the miller out past the ford. Not the son, not the barge, not the cargo."
Petrin: "The miller's boy was told the miller's. He said the marriage was arranged before the barge left the harbor."
Jori: "Then the barge was lost. The marriage between a man and a woman is a matter for the county clerk."
```

### tav_06 (tavern_gossip / ambient_scene, `ok=False`, `scene_lines=3`)
```text
Scene: Warm hearthside table at the Green Stag, snow blowing outside the door.
Mood: gloomy, practical
Topic: Complaint about the new grain levy and rumor of a traveling tinker selling counterfeit copper.
Cast:
- Eda (farmer, blunt, cold-cheeked)
- Soren (drover, gloomy, warming his hands)
Dialogue:
Eda: "Three crowns for the tinker's copper, and the tally says the seller's charging me for the season."
Soren: "Copper doesn't sit here in a tinker's purse. He'll sell you the copper and call it coin."
Eda: "Can you say the tinker knows who paid him?"
```

