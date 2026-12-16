# v16 Ambient NPC SFT Samples (`runs/v17-dpo-ambient/ckpt_best.pt`)

## Held-Out NLL & Validation Summary
- **eval_gen NLL:** `1.0681` bpb (`{'ambient_scene': {'n': 108, 'weighted_bpb': 1.05032, 'mean_bpb': 1.04418}, 'next_turn': {'n': 214, 'weighted_bpb': 1.12745, 'mean_bpb': 1.12809}, 'single_bark': {'n': 22, 'weighted_bpb': 1.09556, 'mean_bpb': 1.08992}}`)
- **eval_gold NLL:** `1.3251` bpb (`{'ambient_scene': {'n': 38, 'weighted_bpb': 1.29255, 'mean_bpb': 1.29437}, 'next_turn': {'n': 79, 'weighted_bpb': 1.41974, 'mean_bpb': 1.41868}, 'single_bark': {'n': 7, 'weighted_bpb': 1.38603, 'mean_bpb': 1.38694}}`)
- **Gold greedy pass:** `75/124` (`60.5%`), EOS `99.2%`, `284` B/s
- **Gold sampled pass:** `57/124` (`46.0%`), EOS `98.4%`, `rep-3=0.0403`, `distinct-2=0.7572`
- **Gen-eval sampled pass:** `230/344` (`66.9%`), EOS `97.4%`, `rep-3=0.0407`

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
Garrick: "Twenty-one silvers for a brass astronaut? The horse can wait until the thaw."
Sera: "Then harness it free and let me take it to the college hall. Twenty-one."
Garrick: "Fourteen is a full silver for the whole patch. Two coppers a plate, and you carry it yourself -- I'll pay four at the audit box."
Sera: "Four is half of the stall and no one touches it. Sixteen, and you tell me which hour of the day the ring starts."
Garrick: "Sixteen. And I want the wolfskin burning before the bell rings -- I'll be home by second bell...bell."
Sera: "Nineteen, and I want it wrapped in linen. Wrap it twice before the clock strikes three."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Sera: "Twenty-one silvers for a brass astrological astrologist? The horizon's running a half hour slow for that crack."
Garrick: "The horrible crack was my brass and it split the cobbles in the blade belly last spring. Sixteen silvers, and I keep the whole head."
Sera: "Seven, and you carry it yourself -- I'd rather not want to set it on the wall."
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
Bram: "Three coppers to carry the lantern back to the crossing and no one opens the door."
Mirek: "Second cart after dark. The lanterns still burn on the steps."
Bram: "Then it comes through the toll-crossing at first light. My grandmother swore it was shut by the second horse."
Mirek: "Your grandmother's stamped for shipments. And the shutters were welded too -- nobody's burning stone tonight."
Bram: "Nobody burns stone anyway. And the men who walked this jetty were all drunk with the lamps."
Mirek: "Drunk men carry them under their own cloaks. They were too wet to tell the whole jetty."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Mirek: "The bog guard came through with his lantern. Said the lantern port is under watch, but he's not coming back."
Bram: "Then he'll see the shutters and let the rain shove them shut. Hold the lantern."
Mirek: "I washed the bog on the dry belt. He won't cross the threshold with me."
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
Sergeant Hale: "One copper for the lot, and no stamps on the stamps. That's what the drivers were saying to the whole crowd."
Otta: "Then your brazier driver likes the pair. Six coppers a cart, and the stamps are still wet."
Sergeant Hale: "Wet was what I said. Set the salt-ward on the portcullis and you'll see what comes out of there."
Otta: "I'll see what's out. Wait here a moment, the crowd will come through the walls in ford."
Sergeant Hale: Hale: "Wait a minute. I'll haul these stamps to the toll-man before the coals fill the pile."
Otta: "Hale -- there, I'm shaving my own coals for the salt men. Take the stair and leave your board here."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Sergeant: "Two peat-cart slips out of the portculliSergeant. No salt-ward on them."
Otta: "The portculling office carries that. They carry their coin back in the train and call it stamped clean off their cords."
Sergeant: "Salt wards out the missing stamps. Somebody sell the stamps to the brazier and let the train pass."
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
Vesper: "The conduit sunk to the watchman's knees. Cold silver won't hold a shake on it."
Kael: "Then it goes under the bell-foundry and breaks the ward-pin's grip. I can't pull it off a conduit with a man walking out to look."
Vesper: "It came off a stone wall, not a lantern. Same as what the grip was driving into."
Kael: "Same wire as the burial cross. Ward-pins don't care about warding."
Vesper: "Then ward-sing it and I'll send the second back."
Kael: "Bar the conduit for the next shake. And keep the black stone out of the water -- the seam goes cold and I want the bell out before it does."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Vesper: "The pin's cracked at the rim. Someone pulled it out at the second hollow."
Kael: "Then somebody was spooked by the humming. Conduct a ferrule under the collection wagon."
Vesper: "Nobody's looking at it. Cold-silver doesn't see it."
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
Yorik: "Three coppers for the saffron bag, and the sheep carcass was still short."
```

### bark_blacksmith (`blacksmith`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Charcoal smithy beside the horse-pond, slack-tub hissing, bellows wheezing.
Mood: tired, grumpy
Topic: Short overheard grumble while straightening a bent wagon-tire in bad light.
Cast:
- Dora (farrier, blunt, weary)
Dialogue:
Dora: "The wagon-tire's still spitting in the back of my pouch. I can see the stair before the light goes."
```

### bark_guard (`guard_post`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Timber toll-bar on the causeway before dawn, marsh fog knee-deep on the planks.
Mood: cold, suspicious
Topic: Short spoken warning to a passerby about curfew patrols and slick bridge-timber.
Cast:
- Rulf (toll-guard, dry, watchful)
Dialogue:
Rulf: "Keep your voice down -- the curfew patrons at the west gate are already showing up. We should be down there by noon."
```

### bark_bandits (`road_bandits`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Sunken cart-track beneath wind-twisted pines, bruised cloud rolling over the ridge.
Mood: tense, irritable
Topic: Short ambient bark complaining about damp bowstrings and late scouts.
Cast:
- Tarn (highwayman, impatient, sharp)
Dialogue:
Tarn: "Three coppers a head for the damp bowstrin's bowed over the track. I'm not paying two silvers for a stranger's silence."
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
Maren: "Twenty-two for a crate of salted? The river's flat as a cart boat."
Tovik: "Crate doesn't tear the fish out of a crate. Eight coppers, and you're washing your hands at it."
Maren: "I re-set the cart at the mill stalls. Eleven, and you tell me where the salt came from."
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
Brenna: "Three silvers for a bringer with a crack in the cheek. Two silvers, and I'll tell you which stretcher to buy."
Haldor: "Two stretches now. The short one's still bright after a batch."
Brenna: "Bright as scrap grade. Two silvers and this cracked cheek ring, or I want it by dusk."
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
Sela: "Twenty-three coppers for the two. The wax is clear as dust."
Oren: "Clear wax means you still need it. The oil here is flat, the feverfew is wax, and I don't care who sold it."
Sela: "The beeswax was honest at four apiece. Never seen my hands go numb."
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
Jasko: "Eight silvers for a silver cup with a Velmar crest? That's Velmar stamp."
Nira: "Velmar stamps the seal with a wax file. The colour stays the same."
Jasko: "Seven buys me a new cup that stands out from the rest."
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
Garrik: "Three silvers for the two planks. The roof-mending's charged me nine apiece, so don't walk to the barn for them."
Lida: "The barn can't handle the wet pine. Six silvers, and you tell me which stone to set aside."
Garrik: "Six. The planks are still soft -- they'll hold a flagstone if you dry them past the second bend."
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
Tomas: "Seven silvers for a bolt of madder red? The guild hall has a stamp on the door and all the wool is on it."
Pella: "Then the hall hasn't been stamped in a long time. Eight silvers and the wool rolls off the bolt."
Tomas: "Eight buys me nothing but the third bolt. Two silvers, and I want it on my bench before the bell rings."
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
Kel: "The silver clerk came to my door at first light. He said the town's been pacing the streets since the barge left this road."
Yenna: "Pacing the stream doesn't care what he says. The tax clerk wanted two coppers a day to keep the warehouses closed, and he wants them stayed closed too."
Kel: "Then he can wait for a ward-inspector who looks like a man who breathes on the same charter."
```

### tav_02 (tavern_gossip / ambient_scene, `ok=False`, `scene_lines=2`)
```text
Scene: Long oak bench near the hearth, grease-stained trenchers, loud laughter nearby.
Mood: boisterous, dry
Topic: Banter about a mule that kicked over the baker's flour cart on Tallowgate Hill.
Cast:
- Bram (wagon-driver, boisterous, exaggerates everything)
- Hessa (ferrywoman, dry, enjoys puncturing Bram's stories)
Dialogue:
Bram: "The cart stopped on the Tallowgate road and the mule stopped when the barge dropped the floor off the road."
Hessa: "Then the mule's counting the floor instead of the ground. Fine -- somebody was carrying floor stuff before the track came."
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
Mira: "Lantern went out at dusk. No lantern on the Cinderfen road, no barge leading the way."
Mira: "Then someone lighted it on a cart and called it a dream. The sea's thick as that."
Mira: "Peat couldn't wait for the sun. So the road's been open all week."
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
Rorek: "Three copper stamps stamped at the gate now, and the captain wants two silvers a straw before the salt crater leaks."
Talia: "Then buy the straw and hold it before the lamps go out. I'll want the guards drinking cold ale before they reach for the bowl."
Rorek: "The master sword was worth two silvers. He wants two and a copper on the table."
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
Jori: "The miller's wife came down with a ledger paper for the crossing. Said he was working the grain barge."
Petrin: "He sold the name at two coppers a barge. Nobody passed it along the river."
Jori: "Nobody passes grain over a barge. A man who held so much money couldn't get a second cart under his belt."
```

### tav_06 (tavern_gossip / ambient_scene, `ok=False`, `scene_lines=2`)
```text
Scene: Warm hearthside table at the Green Stag, snow blowing outside the door.
Mood: gloomy, practical
Topic: Complaint about the new grain levy and rumor of a traveling tinker selling counterfeit copper.
Cast:
- Eda (farmer, blunt, cold-cheeked)
- Soren (drover, gloomy, warming his hands)
Dialogue:
Eda: "Three coppers for the copper pouch the guild sets on the counterfeit. The stall wall takes the smoke and sweeps the whole thing."
Soren: "Then sell it to the mason who buys it at four silvers a pound. Half the farmers' wives say the copper goes to the tinker at the gate."
```

