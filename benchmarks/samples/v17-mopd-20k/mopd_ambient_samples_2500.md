# v16 Ambient NPC SFT Samples (`runs/v17-mopd-20k/ckpt_best.pt`)

## Held-Out NLL & Validation Summary
- **eval_gen NLL:** `1.1532` bpb (`{'ambient_scene': {'n': 108, 'weighted_bpb': 1.13595, 'mean_bpb': 1.13086}, 'next_turn': {'n': 214, 'weighted_bpb': 1.21634, 'mean_bpb': 1.21457}, 'single_bark': {'n': 22, 'weighted_bpb': 1.14681, 'mean_bpb': 1.1402}}`)
- **eval_gold NLL:** `1.3429` bpb (`{'ambient_scene': {'n': 38, 'weighted_bpb': 1.3041, 'mean_bpb': 1.30652}, 'next_turn': {'n': 79, 'weighted_bpb': 1.47535, 'mean_bpb': 1.47115}, 'single_bark': {'n': 7, 'weighted_bpb': 1.27988, 'mean_bpb': 1.28285}}`)
- **Gold greedy pass:** `74/124` (`59.7%`), EOS `99.2%`, `294` B/s
- **Gold sampled pass:** `55/124` (`44.4%`), EOS `86.3%`, `rep-3=0.0726`, `distinct-2=0.735`
- **Gen-eval sampled pass:** `217/344` (`63.1%`), EOS `95.3%`, `rep-3=0.0669`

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
Garrick: "Twenty-six silvers for the astrolabe, and the horse can keep his head under the roof."
Sera: "The horse can handle the wind. It's the third roof that cracked the month the roof was left."
Garrick: "Lantern light from the bank burns past the third bell. I can see the crack."
Sera: "Set it on the side of the canvas and we'll see who comes up third."
Garrick: "Seventy-six and a waxed wolfskin. That's the whole of it."
Sera: "Seventy-two, and I take the astrolabe before the bell stops."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Sera: "Twenty-six silvers for the astrolabe, and the hairline cracK still spins clean across the horizon."
Garrick: "The horse started when I was tied it in a straw cask. Sixty-two and the crack."
Sera: "The crack's the weigh-house's matter. Every brass in this stall has a hairline crawling across the cold."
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
Bram: "Three carts sit here with the port's shutter still dry. The master wants the barge's stamp on the tally."
Mirek: "Stamp's not a clerk's business. The master's been carrying it since the rain started."
Bram: "Then he can speak to the toll-clerk. The lantern's already lit."
Mirek: "The lantern was still lit. What do you want for it?"
Bram: "Three. The shutters are shut, and the port's already closed."
Mirek: "I'll take the cart before the rain takes the jetty."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Mirek: "The barge's anchored at the gate. Nobody's come through this ward since dawn."
Bram: "Then the clerks walked the jetty together. Set the port lantern and hear the bram -- he's cleared the crossing."
Mirek: "He says the barge hasn't reached the customs yard yet."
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
Sergeant Hale: "One cart out of the portcullin, and the ward stamp is still whose hand is up."
Otta: "Then the stamp is what you want. Stamp better than a stamp I can't read."
Sergeant Hale: 
Otta: "The stamps are whole. The hides are missing from the curfew horn."
Sergeant Hale: 
Otta: 
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Sergeant Hale: "Two carts outside the last portcullis, one sealed with the salt-ward mark. You want them counted against the ledger?"
Otta: "I'd count against them. The seal's clean -- one seal on the lower cross and the other on the wrong."
Sergeant Hale. "Then seal the wrong second. Seal's on the second hide, and your stamp's cracked behind the seal."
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
Vesper: "This conduit has been since the bell. It has grown cold enough to wet the pin."
Kael: "Then it is the silver that is bleeding, not the conduit. It is the vault ward, not the pin itself."
Vesper: "It is the ward that still holds. It holds when I want to read the leaf to the ward."
Kael: "Your ward holds the ward. The pin holds it. The conduit holds it."
Vesper: "And if the pin bleeds because the cold sits in the cold?"
Kael: "The conduit may bury it, but it will not the ward. I have seen the burial of a ward that has not yet blessed it."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Vesper: "The pin's grown long enough to hold a copper spoon with a bare hand. I'll not put it in a conduit with a chipped chest."
Kael: "It was struck cold and set before you were done. That's cold-silver to the cork, not a buried pin."
Vesper: "It was hummed because the ward was sound. This silver is sound, and it burns from the inside."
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
Yorik: "Mind the saffron bark -- the wet gloves go in the bags and the gloves go on the shelf."
```

### bark_blacksmith (`blacksmith`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Charcoal smithy beside the horse-pond, slack-tub hissing, bellows wheezing.
Mood: tired, grumpy
Topic: Short overheard grumble while straightening a bent wagon-tire in bad light.
Cast:
- Dora (farrier, blunt, weary)
Dialogue:
Dora: "That's the landing-mark off the tire, and the horse still can't stop touching it. I'll have the wagon straightened before the light goes out."
```

### bark_guard (`guard_post`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Timber toll-bar on the causeway before dawn, marsh fog knee-deep on the planks.
Mood: cold, suspicious
Topic: Short spoken warning to a passerby about curfew patrols and slick bridge-timber.
Cast:
- Rulf (toll-guard, dry, watchful)
Dialogue:
Rulf: "Mind the bridge-timber patrols at the ford, and keep your hands off the bridge post."
```

### bark_bandits (`road_bandits`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Sunken cart-track beneath wind-twisted pines, bruised cloud rolling over the ridge.
Mood: tense, irritable
Topic: Short ambient bark complaining about damp bowstrings and late scouts.
Cast:
- Tarn (highwayman, impatient, sharp)
Dialogue:
Tarn: "Three coppers a head for a damp bowstring and the cart still shoves the riders off the mill."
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
Maren: "Fourteen coppers, and I'll throw in the salt for the crate."
Tovik: "The crate's set in the first row, Tovik. The seal says the crate was set in warm water."
Maren: "Then it isn't water. I'll take the crate, and you can explain why your fish should be stored on the stall."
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
Haldor: "The bridle is sound, Brenna. Three silvers for the horse and no crack in it."
Brenna: "Silver sits cracked this week, and the ring's still sound. Two silvers, and I carry it myself."
Haldor: "Count it out before the dust settles. Three silver and the cracked crack."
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
Sela: "Twenty-two coppers, Oren. The feverfew vials are twenty-one and I want them both by morning."
Oren: "They are still warm. They have been sitting in this awning since the bell."
Sela: "Then they are warm and the man who sold you the lot is already at the gate."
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
Jasko: "Eight silvers for the cup, and the dice cup's still warm. Velmar's forge still costs me three."
Nira: "Velmar's cup is sound, but its color is still grey. Two silvers, and I won't sell it to the poor."
Jasko: "Then you can buy it from the river man at eleven silvers. I'll give you three and not one silver."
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
Garrik: "Three planks of oak, all of them soft. Twelve silvers the posted plan."
Lida: "The posted one is half soaked through and you'll need roof-mending. That's forty silvers."
Garrik: "Forty is steep for one plank. The posted one's been in the barn all night and I've never seen it move."
```

### mkt_06 (market_haggling / ambient_scene, `ok=True`, `ok`)
```text
Scene: Narrow cloth-dyers' alley, bolts of wool hanging overhead.
Mood: nervous, proud
Topic: Bolt of madder-red wool; asking 6 silvers, seller floor 5, buyer comparing prices with the guild hall.
Cast:
- Pella (weaver, brisk, proud)
- Tomas (tailor's apprentice, nervous, watching his master's purse)
Dialogue:
Tomas: "Six silvers, Pella. The bolt's red, and the wool's red at the bottom."
Pella: "My master's selling his boy a madder bolt. The hall was near the bar, and I'm standing on the last bar."
Tomas: "Then you're standing in the willow wool, not the dyers' hall. Five."
Pella: "Three, and I'll throw in a fever stone. The bottom one's warm and the warm's still there."
Tomas: "Five, and I'll carry it up myself. The bottom's sound."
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
Yenna: "Bailiff's dismissed three men after silver, and the regulars still call him 'the strapped dragoon.'"
Kel: "Then why did the Rusty Plough clerk send him to Ashford Weir the night before the tax clerks came in?"
Yenna: "He came to ask after the weir's master. The weir's stall was open the whole week."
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
Bram: "The mule swung like a hammer, and the baron says the baron took him off the barge."
Hessa: "He took him off, no, and the baker's boy counts his coin. The flour cart's gone soft."
Bram: "He said the cart's a greased cart. The mule was smelling of the harbor stores."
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
Mira: "Lantern lit at Cinderfen, and nobody has passed since the thaw. Somebody's been lighting the water."
Old Wilem: "Then it was the lantern that lighted the shore. The barge's been waiting for somebody to come and see what's happening."
Mira: "Somebody came and set the whistle on the floor. Nobody says what they say."
```

### tav_04 (tavern_gossip / ambient_scene, `ok=True`, `ok`)
```text
Scene: Crowded dice table by the tavern stairs, ale spilled on the wood.
Mood: rowdy, teasing
Topic: Friendly trash-talk over a losing streak and gossip about a mercenary captain hiring guards for the salt road.
Cast:
- Rorek (sellsword, loud, down four coppers)
- Talia (bowyer, sharp, winning)
Dialogue:
Rorek: "The salt road's gone sour again, and the captain wants two coppers for the talk. What do you want from me?"
Talia: "Two coppers, and the salt's worth more than the captain's price. That salt road is a river crossing."
Rorek: "A river crossin's a strange thing to hear. The salt came off the barge that was at the toll-house."
Talia: "Sound enough, then. Which way did you come from?"
Rorek: "The toll-house was open. The captain asked who the guards were hiring for."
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
Jori: "The miller's soN's son sold me passage on the grain barge. Nobody told me the whole of it."
Petrin: "Then somebody wanted to know who the son's boy was. Couldn't tell you at first."
Jori: "So what did he want? A gutter?"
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
Eda: "Three coppers for the grain and no talk of the tinker. That is the whole of it, and the tinker sells it at fifteen a bundle."
Soren: "Then we take the whole bundle and buy the whole crate. The tinker won't blame me for the loss."
Eda: "The tinker already bought the barrels and charged the salt farmer for the lot. He won't let a copper buy his barrels."
```

