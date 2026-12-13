# v16 Ambient NPC SFT Samples (`runs/v16-dpo-ambient-v2/ckpt_best.pt`)

## Held-Out NLL & Validation Summary
- **eval_gen NLL:** `1.1335` bpb (`{'ambient_scene': {'n': 108, 'weighted_bpb': 1.09905, 'mean_bpb': 1.0924}, 'next_turn': {'n': 214, 'weighted_bpb': 1.2656, 'mean_bpb': 1.26535}, 'single_bark': {'n': 22, 'weighted_bpb': 1.08563, 'mean_bpb': 1.07937}}`)
- **eval_gold NLL:** `1.4294` bpb (`{'ambient_scene': {'n': 38, 'weighted_bpb': 1.37692, 'mean_bpb': 1.38013}, 'next_turn': {'n': 79, 'weighted_bpb': 1.59481, 'mean_bpb': 1.59742}, 'single_bark': {'n': 7, 'weighted_bpb': 1.43957, 'mean_bpb': 1.43533}}`)
- **Gold greedy pass:** `73/124` (`58.9%`), EOS `99.2%`, `478` B/s
- **Gold sampled pass:** `67/124` (`54.0%`), EOS `96.8%`, `rep-3=0.0484`, `distinct-2=0.794`
- **Gen-eval sampled pass:** `227/344` (`66.0%`), EOS `95.9%`, `rep-3=0.0349`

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
Garrick: "Twenty-one silvers for a bed of painted beads, and the crack stays whole under the horizon."
Sera: "The ring stays crooked. I need a waxed waxed bed of brass, not a chandle and a barge."
Garrick: "Crown silver through hearth. That's the whole purse in this case."
Sera: "Crown is four silvers. The ring came off a south-wind rut."
Garrick: "South wind doesn't turn a horn in a crock like that. Twelve, and I'm being generous."
Sera: "Fifteen, and you set the waxed brass on the horizon ring yourself. There's a brass crier in the background that's never lifted a crack."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Sera: "Twenty-one silvers for a bedroll astrolabe? The hairline ring's cracked clean through the gently sliding culvert."
Garrick: "The ring has a seam under the ring. Seam means the ring balances around itself."
Sera: "The hairline's cheap. Count it again before you hand it back out."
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
Bram: "The ports stay shut till dawn. I've a shutter to seat before the closing ceremony -- you know the toll-clerk pays for a center lamp."
Mirek: "He says the arch cart cracked in the frost. Drivers can see it, but the whole stretch burns hot there."
Bram: "He'll want the gate. Whatever's inside is watching the whole thing."
Mirek: "Then he can watch it and settle it. A strongbox inside means nobody carries wet canvas to the road."
Bram: "The gate is locked, Mirek. And the closing ceremony isn't held until the second bell."
Mirek: "I'll hold it. If the closing decision comes from the mayor himself, I'm not counting the water."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Mirek: "Keep your voice down. The water inside is chalked to rock barrels -- nobody walks past the culvert without a seat."
Bram: "I've settled this one past the jetty. I've been passing the bridge and the wardens are already setting the drivers."
Mirek: "Then drivers dry their gloves and stand at the front of the pack. Drive wardens do that."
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
**Turn-by-turn 6-turn rollout (`ok=True`, `ok`):**
```text
Sergeant Hale: "Two peat-carters out of the portculle wagon and the salt-ward statues stamped side by side. Six silvers, and the hides are missing."
Otta: "Six won't cover a driver's salt training. The portculles are fresh tallow paste, not what's in these cots."
Sergeant Hale: "Then why does the ward-wax have one? The stamps are missing, not reserved."
Otta: "The wax is under the ash and I'd rather not pour it onto a lamp in the dark."
Sergeant Hale: "You'd rather not. I can see the rest of them in the grain."
Otta: "Bring me the stamps. They'll come up shiny if they see my face in the training."
```
**One-shot multi-turn scene (`ok=False`, `unknown_speaker:Sergeant`, `eos=True`):**
```text
Sergeant: "Two peat-cars outside the horse stable with the same salt-ward. The crown prince was hauling water through the fish."
Otta: "The crown print is missing. The salt-ward holes are cracked open in the root rot."
Sergeant: "Rot one here. And the hides on the stamps are missing -- grave-clay cut into the far cry."
Otta: "Clay doesn't care what you sell it. There's a lamp in the corner and the crown pring still on."
Sergeant: "The price does care where the price is located. Two each, one closer."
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
Vesper: "Cold-silver silver, the ward-pin still bleeding. My face is gone and the pin still won't budge."
Kael: "Miss Wells took it out of the break room and climbed it herself. I'd be so grateful if you could count the time."
Vesper: "Nine coppers. And I want the conduit stamped so the flue doesn't split in the water."
Kael: "Then why is it burning soft? You're granting me a divine pure coin."
Vesper: "Because you count it then. Copper coin burns resonance, nothing more."
Kael: "You count it again. The coin is still in the conduit, and I'm not paying for a roof pull."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Vesper: "The pin's chilled to the kettle. Something in the cellar is rubbing it."
Kael: "It isn't cold-silver. It's buried under the conduit and the ward-pin's gone to the wrought."
Vesper: "Cold metal burns hot. It shrinks and stinks when the frost comes."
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
Yorik: "Three coppers of dry saffron, and the bags stay shut for a month. I want the road to slope before the thaw."
```

### bark_blacksmith (`blacksmith`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Charcoal smithy beside the horse-pond, slack-tub hissing, bellows wheezing.
Mood: tired, grumpy
Topic: Short overheard grumble while straightening a bent wagon-tire in bad light.
Cast:
- Dora (farrier, blunt, weary)
Dialogue:
Dora: "Three coppers a wheel at the ford now, and the clerk still can't tell a tire from a coin. I want the diesel burn before the smoke goes out."
```

### bark_guard (`guard_post`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Timber toll-bar on the causeway before dawn, marsh fog knee-deep on the planks.
Mood: cold, suspicious
Topic: Short spoken warning to a passerby about curfew patrols and slick bridge-timber.
Cast:
- Rulf (toll-guard, dry, watchful)
Dialogue:
Rulf: "Keep your voice down. The curfew patrol comes through at dawn -- two coppers a mule at the bridge, not a tally."
```

### bark_bandits (`road_bandits`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Sunken cart-track beneath wind-twisted pines, bruised cloud rolling over the ridge.
Mood: tense, irritable
Topic: Short ambient bark complaining about damp bowstrings and late scouts.
Cast:
- Tarn (highwayman, impatient, sharp)
Dialogue:
Tarn: "Three bowstrings loose on the low side and the rest on the high side. The ridge took the thinning out of the strong trace."
```

## Sampled Held-Out Gold Prompts (Market, Tavern, Blacksmith, Mage, Guards)

### mkt_01 (market_haggling / ambient_scene, `ok=True`, `ok`)
```text
Scene: Rainy fish-market stall at dusk, lanterns smoking.
Mood: blunt, hurried
Topic: Crate of salted herring; asking 14 coppers, seller floor 10, buyer budget 11.
Cast:
- Maren (fishmonger, blunt, eager to pack up before the storm worsens)
- Tovik (carter, thrifty, suspicious of soft salt-fish)
Dialogue:
Maren: "Twelve coppers for the crate of herring? The salt's sour as glass."
Tovik: "The salt is salt-grit and it is slow coming back to your table. Twelve."
Maren: "Twenty. And I'm not paying for a boat that can't carry three passengers off the river."
Tovik: "Sixteen. The stamp cost thirty coppers at the quay stall."
Maren: "Fourteen, and I take the crate as you come up the trade."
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
Brenna: "The brenna was cracked under the rim. Could be a strap or a belt."
Haldor: "Cheek-ring's been scraped off the side of the head. That's what you get for the ink."
Brenna: "Seven, and I'm being generous."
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
Sela: "Twenty-three coppers for two vials, and no coin while you're at it. That's well-wish in my hand."
Oren: "I want the three as well. The stripe is three coppers, not four."
Sela: "Three flat. And I'm not walking that road at dusk -- the customs clerk wants two at the chandler's office."
```

### mkt_04 (market_haggling / ambient_scene, `ok=True`, `ok`)
```text
Scene: Torchlit night bazaar in the lower quarter, loud drums nearby.
Mood: dry, playful
Topic: Silver-inlaid dice cup claimed to be from Velmar; asking 8 silvers, seller floor 5, buyer knows the hallmark is forged.
Cast:
- Jasko (curio dealer, theatrical, evasive)
- Nira (gambler, dry, amused)
Dialogue:
Nira: "Seventeen silvers for a silver cup of Velmar dice. I want to see the file before I pay for the ink."
Jasko: "The Velmar chapel buried the mark. I've seen the ward hammers before."
Nira: "Velmar hammers have been paid in copper for nearly two decades. The edge is stamped."
Jasko: "Stamped is something the clerk can then mark. Eighteen silvers, and I'll take the crown principle anyway."
Nira: "Eighteen is stamped change. The tanner's charge is four."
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
Garrik: "Thirteen silvers for oak planks? The roof-mending's been dry since the frost."
Lida: "Dry oak splits and sours the cord when the wet clay gets in the wet. Thirteen is still fair."
Garrik: "Fair means someone else will stamp the whole bench. Two coppers each, and I'm not paying for another roof-mending tomorrow."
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
Tomas: "Six silvers for the bundle. Madder-red, and the weld's gone mild."
Pella: "The guild hall buys salt collars for free. Sixteen, and I'm not standing in the ditch for a count."
Tomas: "Seven. My master counts work at the dyers' row."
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
Yenna: "Bailiff's driver driven silver out of Ashford Weir after the tax clerk paid him to keep his mouth. Twelve silvers, and the weir clerk drew the tenth crown on the roll."
Kel: "Then he can have the silver he liked. I count the street clerk and his men in the salt barrel where the driver wore nothing."
Yenna: "He wore nothing at all. Silver doesn't cut in hair."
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
Bram: "Mule came over Tallowgate HI on the flour cart. Two pounds of flour and it's still standing at the crossroads."
Hessa: "I can't break a mule in a fog. The baker paid for a stall and I'm not standing here walking the high road in this damp."
Bram: "Then you're standing in the damp. Mule would have knocked over his coats by now."
```

### tav_03 (tavern_gossip / ambient_scene, `ok=False`, `scene_lines=2`)
```text
Scene: Dim taproom at the Broken Oar, midday lull, floorboards creaking.
Mood: eerie, skeptical
Topic: Rumor that lantern lights were seen drifting over Cinderfen where no barge has passed in ten years.
Cast:
- Old Wilem (retired peat-cutter, superstitious, slow-spoken)
- Mira (courier, practical, mud-splattered)
Dialogue:
Mira: "Lantern light drifts over Cinderfeit in ten years, and the Cinderfen river belongs to the harbor."
Mira: "Harbor was so close that the lights went out south of the cutthroat in daylight."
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
Rorek: "Your talia carried trash to the river gate. I've a sealed stall and a wet ledger with the whole coppers between us."
Talia: "The captain took something at the river guild last week. I was walking it through the scree."
Rorek: "Screen was water. Watch the robe costing the ford at the birch bend."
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
Petrin: "The son bought passage. Passed the barge at the south gate, so he wouldn't touch grain."
Jori: "A southern grain factor counted the whole string in a bundle like a bell."
Petrin: "A bell doesn't carry onto a cart with your marriage on a grain barge."
```

### tav_06 (tavern_gossip / ambient_scene, `ok=True`, `ok`)
```text
Scene: Warm hearthside table at the Green Stag, snow blowing outside the door.
Mood: gloomy, practical
Topic: Complaint about the new grain levy and rumor of a traveling tinker selling counterfeit copper.
Cast:
- Eda (farmer, blunt, cold-cheeked)
- Soren (drover, gloomy, warming his hands)
Dialogue:
Eda: "The clerk at the ford swore it was the grain cart that should be pulling the traveling man."
Soren: "Pulling copper. Does he read a copper crew member's statement and tell the whole story?"
Eda: "He reads everything from the same ledger. Copper goes black and white, and the crew won't touch the transaction before the thaw."
Soren: "Then he'll be holding his laundry for the rest of the walk."
Eda: "He'll be holdin' his laundry. I've talked him out of three broken coppers this month."
```

