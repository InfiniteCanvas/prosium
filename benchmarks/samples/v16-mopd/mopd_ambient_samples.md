# v16 Ambient NPC SFT Samples (`runs/v16-mopd/ckpt_best.pt`)

## Held-Out NLL & Validation Summary
- **eval_gen NLL:** `1.2283` bpb (`{'ambient_scene': {'n': 108, 'weighted_bpb': 1.20667, 'mean_bpb': 1.20044}, 'next_turn': {'n': 214, 'weighted_bpb': 1.31062, 'mean_bpb': 1.30627}, 'single_bark': {'n': 22, 'weighted_bpb': 1.20332, 'mean_bpb': 1.19975}}`)
- **eval_gold NLL:** `1.4709` bpb (`{'ambient_scene': {'n': 38, 'weighted_bpb': 1.43208, 'mean_bpb': 1.43433}, 'next_turn': {'n': 79, 'weighted_bpb': 1.59545, 'mean_bpb': 1.58712}, 'single_bark': {'n': 7, 'weighted_bpb': 1.46289, 'mean_bpb': 1.45932}}`)
- **Gold greedy pass:** `71/124` (`57.3%`), EOS `96.8%`, `487` B/s
- **Gold sampled pass:** `55/124` (`44.4%`), EOS `91.9%`, `rep-3=0.0645`, `distinct-2=0.7694`
- **Gen-eval sampled pass:** `213/344` (`61.9%`), EOS `90.1%`, `rep-3=0.0814`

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
Garrick: "Twenty-one silvers for the hairline. The horizon's out of the ring -- something under the ring has gotten buried."
Sera: "Then strip it with a waxed waxed wrap. I'm not walking the road to Kellogg with a stair hand on the first clip."
Garrick: "Kellogg's half the ring. The hair on the ring is sound and the second half is hard."
Sera: "Sound and hard. I've seen a hair crack that hard before the third brass."
Garrick: "Third brass takes the wolfskin. He can have it done at the shop and you can sing with him."
Sera: "Nineteen. The ring is warden marks and I'll have the wall cut by the third place."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Sera: "This plate's cut from the same shale as the one from the third post. The hairline ring is cut off the axis."
Garrick: "I set it on the wax table. House secret is still here."
Sera: "Then sell it to the second postmaster at the ford and have him paid for the wax. Twelve silvers, and I want the wax back by morning."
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
Bram: "The ports stay open till dawn. Move the lantern over and let them drink."
Mirek: "Shuttered lanter doesn't close when the clerk comes in. The clerk wants a flag and a copper stamp by noon."
Bram: "Then let's move them and the ports on forty. The armed toll-keeper told me they were heavy when the lanterns went out."
Mirek: "They were heavier when the lamps went out. Bring the lamp and we'll be on the stairs together."
Bram: "Those clerks are standing in this dark and wanting something for their tally."
Mirek: "I'm taking the coal tally. The clerk's behind the whole line, broke."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Mirek: "The armed clerk on the jetty wants the barge by midnight. Pat stood there with a lantern behind him and asked why the clerks don't touch the ports."
Bram: "The lantern goes shut where the clerk could see it. The gate clerk has no chain running the ferry house to start with."
Mirek: "Then why does the jetty have toll-clerks? The lantern's been burning since the thaw."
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
Sergeant Hale: "Two peat-cars outside the hook, and the ward doesn't read anything off any hides."
Otta: "Salt ward stamps. The reel is broken in the third hook, and someone's carrying the same batch again."
Sergeant Hale: 
Otta: "Then why did the road turn over like that? I can walk the corner while the watch's off the road."
Sergeant Hale: 
Otta: 
```
**One-shot multi-turn scene (`ok=False`, `unknown_speaker:Sergeant`, `eos=True`):**
```text
Otta: "The two peat-cars outside the hook are both missing. My master left him on the ford seal."
Sergeant: "He went off the ferry cable and only left a few steps. I want the stamps before the curfew clerks."
Otta: "They were wrapped in ruts. Was the cable rotten?"
Sergeant: "Not at all. Rotted to the knot where they cracked on the first crimson."
Otta: "Then we sit at the hearth and dig three more. Show me the three stamps beforEach one has a color in it."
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
Vesper: "This conduit hums between two hot pots. I pulled this way in Wheeler County."
Kael: "Then it's bleeding. Conduit pins are open to the public, and they're paid for by the factors."
Vesper: "I paid for a conduit that hums when the frost comes up. It burns so hot it seems to rise again."
Kael: "Your ward-pin has a fair charge on it. That's why the press doesn't read it."
Vesper: "Then why is it bleeding where it should?"
Kael: "Because the cold stops in the conduit. It's not your hand that's wet."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Vesper: "This conduit is burning black. Conduit buried in the cold-silver, no word about the cold-ward-pin."
Kael: "It is buried. The cold-ward pin has been patched with a wool root since the 17th century."
Vesper: "Word goes around the cold-water stack. It splits on the first crack and then splits again."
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
Yorik: "Two coppers a silver bag for the saffron bar today, and the gloves are still working at the bark. I've got two coppers to look at."
```

### bark_blacksmith (`blacksmith`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Charcoal smithy beside the horse-pond, slack-tub hissing, bellows wheezing.
Mood: tired, grumpy
Topic: Short overheard grumble while straightening a bent wagon-tire in bad light.
Cast:
- Dora (farrier, blunt, weary)
Dialogue:
Dora: "Three coppers a horse at the slack-turn, and the water came out sliced off the ridge. Was it a horse's heart?"
```

### bark_guard (`guard_post`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Timber toll-bar on the causeway before dawn, marsh fog knee-deep on the planks.
Mood: cold, suspicious
Topic: Short spoken warning to a passerby about curfew patrols and slick bridge-timber.
Cast:
- Rulf (toll-guard, dry, watchful)
Dialogue:
Rulf: "Keep your voice down at the curfew patrol -- the marsh flooding at the bend. Say it drastically."
```

### bark_bandits (`road_bandits`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Sunken cart-track beneath wind-twisted pines, bruised cloud rolling over the ridge.
Mood: tense, irritable
Topic: Short ambient bark complaining about damp bowstrings and late scouts.
Cast:
- Tarn (highwayman, impatient, sharp)
Dialogue:
Tarn: "Three bowstrings in the ditch last night and I can't see my axle slide."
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
Maren: "Three coppers for the crate? The herring is silver and I need to wait for the frost to pass."
Tovik: "Sixteen coppers. That's enough to coppers on your tray and I'll throw in a lid of beer."
Maren: "Seventeen for the salt. The floor's soft as a rain and I'd rather not charge you for it."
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
Brenna: "The second silver costs four silvers and the ring is cracked open. You've got two coppers a seat, and I'm not walking down the stairs to the back room."
Haldor: "The ridle is made with green leather and no chandle -- the crack is green."
Brenna: "Green means the work is done correctly. Sixteen silvers, and I'll take the crack."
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
Sela: "Twenty-three coppers for the three, and you keep the second one."
Oren: "Three vials of fewer for the two. That's the whole point."
Sela: "The whole point is that you've been selecting beeswax for six weeks."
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
Jasko: "The first silver is a silver-plated cup. Is it collected from Velmar?"
Nira: "Collected from. The Velmar seam has been painted with striped river stripe."
Jasko: "Striped? You were paid for the thing."
Nira: "Paid for what? I paid four for the stripe and I've been paid for a while now."
Jasko: "Four silvers. The stripe's what makes a bowl spin past the first bar."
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
Garrik: "Twelve seasones off the oak planks. Nine coppers, then six."
Lida: "Six is the load off the seasoned planks, and I've set them as clean as I can."
Garrik: "Nine. That was a road through."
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
Pella: "Seven silvers for the bolt? The guild hall sells for three coppers a pound."
Tomas: "The guild has four coppers a poultry. I can see the state-sanctioned lime trade."
Pella: "Lime is the worst metal in the bunk. Six silvers, and I have the dyers behind the cloth coming in from the front door."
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
Yenna: "Your barrel's sitting on the river desk. The clerk in the collar reads a book he'd start chasing after weirdos."
Yenna: "I've heard worse. He sent a ransom sealed at the county and started paying silver to the warden."
Yenna: "Silver doesn't cut iron. I watched the clerk stand there and said nothing."
```

### tav_02 (tavern_gossip / ambient_scene, `ok=True`, `ok`)
```text
Scene: Long oak bench near the hearth, grease-stained trenchers, loud laughter nearby.
Mood: boisterous, dry
Topic: Banter about a mule that kicked over the baker's flour cart on Tallowgate Hill.
Cast:
- Bram (wagon-driver, boisterous, exaggerates everything)
- Hessa (ferrywoman, dry, enjoys puncturing Bram's stories)
Dialogue:
Hessa: "Mule came out of the tallowgate hill. Flour cart, steady on the stretch of road."
Bram: "That's the mule you're talking about. Watch the cart's rot and it's coming back from the river."
Hessa: "Rot? It was this mule that came through the gate."
Bram: "Tripped him on the hearth. Said he was behind the wheel and he was still talking."
Hessa: "He was talking about the mule. I've heard it always."
```

### tav_03 (tavern_gossip / ambient_scene, `ok=False`, `unknown_speaker:Old`)
```text
Scene: Dim taproom at the Broken Oar, midday lull, floorboards creaking.
Mood: eerie, skeptical
Topic: Rumor that lantern lights were seen drifting over Cinderfen where no barge has passed in ten years.
Cast:
- Old Wilem (retired peat-cutter, superstitious, slow-spoken)
- Mira (courier, practical, mud-splattered)
Dialogue:
Mira: "Lantern light stays down at the barge in Cinderfen. The retired coal mind starts to crack."
Old: "Counted the coarse and sat on the fen to see if the light was running over the fire."
Mira: "No fire there. The whole city starved to death."
Old: "Then someone paid for the road. The light fights with the wind."
Mira: "The wind doesn't bleed the carts. That's what the barge-maintenance team says."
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
Rorek: "Two coppers a head as a guard at the salt road, and the captain let a mercenary's seal slide through his cloth."
Talia: "The salt road is where the shopkeepers buy cooked meat. There's a warden who can't walk a stone with his back to the mill."
Rorek: "Warden sold him coppers. He was out his feet standing there with a basket in his hands."
```

### tav_05 (tavern_gossip / ambient_scene, `ok=True`, `ok`)
```text
Scene: Quiet bar counter near closing time, tallow stubs guttering.
Mood: deadpan, gossipy
Topic: Rumor that the miller's son secretly bought passage on a grain barge to escape an arranged marriage.
Cast:
- Jori (innkeeper, deadpan, hears everything)
- Petrin (cooper, nosey, nursing his last mug)
Dialogue:
Petrin: "The miller's anger goes dry if he senses anything. Show me the ledger and I'll tell you where the barge stopped."
Jori: "The barge was still running. Nothing to worry about."
Petrin: "An arrangement like that won't carry a marriage through."
Jori: "Well, an arrangement's a little tougher. I need to see his belongings before I forget."
Petrin: "Your belongings are yours. Bring me the cart and I'll have the driver carrying the letter out of the water."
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
Eda: "The crown prince has a stern look in his eyes. He wants the traveling chef to tell him what he's selling and where he came from."
Soren: "Then someone paid for counterfeit. Something was at the crossroads who couldn't get a taste of the rumor."
Eda: "The rumor's from the crown print. Counterfeit copper doesn't taste like a crown prince's coin."
```

