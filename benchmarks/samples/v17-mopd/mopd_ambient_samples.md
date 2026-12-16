# v16 Ambient NPC SFT Samples (`runs/v17-mopd/ckpt_best.pt`)

## Held-Out NLL & Validation Summary
- **eval_gen NLL:** `1.1072` bpb (`{'ambient_scene': {'n': 108, 'weighted_bpb': 1.09025, 'mean_bpb': 1.08421}, 'next_turn': {'n': 214, 'weighted_bpb': 1.16572, 'mean_bpb': 1.16489}, 'single_bark': {'n': 22, 'weighted_bpb': 1.12152, 'mean_bpb': 1.11396}}`)
- **eval_gold NLL:** `1.3425` bpb (`{'ambient_scene': {'n': 38, 'weighted_bpb': 1.30828, 'mean_bpb': 1.31053}, 'next_turn': {'n': 79, 'weighted_bpb': 1.44734, 'mean_bpb': 1.44648}, 'single_bark': {'n': 7, 'weighted_bpb': 1.36952, 'mean_bpb': 1.37035}}`)
- **Gold greedy pass:** `74/124` (`59.7%`), EOS `100.0%`, `292` B/s
- **Gold sampled pass:** `54/124` (`43.5%`), EOS `99.2%`, `rep-3=0.0403`, `distinct-2=0.7817`
- **Gen-eval sampled pass:** `230/344` (`66.9%`), EOS `99.1%`, `rep-3=0.0378`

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
Garrick: "Twenty-one silvers for a wolfskin astrolabe? The house carries this round with me."
Sera: "Then buy it and stay off the weigh-house. The ring crack on the collar is stapled."
Garrick: "Stapled crack means I pay three silvers a string and a paper clerk's shilling at the garden house."
Sera: "You're paying two silvers and no payment at all. The ring's got three cold holds and two leather collars strapped to the angle."
Garrick: "Twenty-one, then. I've got three whole silvers in my purse and no money to spare."
Sera: "Three silvers, and I want the astrolabe stamped before I hand it over."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Sera: "Twenty-one silvers for a wolfskin astrolabe? The ring split on the third cart last week."
Garrick: "The rickshaw's still standing on the far bank. Twenty-one for one astrolabe."
Sera: "The shrink is still soft on the head. This crack's worn a row of teeth in three weeks."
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
Bram: "Three barges at the ford now, and nobody's stopped me on the jetty step. A lantern's been lit at the crossroad and the docks are down to the river bank."
Mirek: "Steam boy at the ford. And the toll-clerk still wants four coppers a day to keep his copper handle off."
Bram: "He'll want two at the ford-man's door. Mine are being dragged back to the boat."
Mirek: "Then hang him the pole and let them go. See the birch bend over the bread? What's his name in the ledger?"
Bram: "Three. And I'll want him at the ford before the rain carries him off the scullery."
Mirek: "Four, and you carry the bead yourself -- the clerk's already shouting at the same hour."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Mirek: "Four crates of water out of the well -- left three of them on the rim."
Bram: "Set your lantern on the port side. I'll pay the ferryman two coppers a crate if the shutters close."
Mirek: "Then I'll pay him a week of straw and a flask of blackthorn. I'll hold the stamp where the lantern can see it."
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
Sergeant Hale: "Two carts out of the portculliSergeant -- two stamps, one weave."
Otta: "The warden took two of them at the ford. Same as your men would take a scullery pole."
Sergeant Hale: 
Otta: "Then we sell the stamps at the fence stalls. Nobody hears what we say at the stairs."
Sergeant Hale: 
Otta: 
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Sergeant: "Two peat-cart slates outside the second portcullis. Third one's cunning and the second's been wrong."
Otta: "Salt wards charge for that ward. The two passengers came off the crossing on foot."
Sergeant: "Salt doesn't stay with the man who scraped it. Four coppers the stamp, and the crown stopped the carts."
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
Vesper: "The conduit sunk below the rim. Same side, same hour, and it hums whether the conduit is under the corner or under the bell."
Kael: "Then it's a last hour, and I'm not standing here while it shakes."
Vesper: "It shakes because your pin is soft. This cold silver hums when you hum it against something, and the corners of the chalk hang low on the inside wall."
Kael: "So I walk below and keep the corner."
Vesper: "You'll walk below if the ward-pin splits at the crown. Two leagues up -- the pin has fallen from the side and I'm walking at the top of the stair."
Kael: "Two leagues. Hold the lantern steady."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Vesper: "The pin's cold again. I paid four silvers for the second."
Kael: "The cold hasn't hit the floor since the floor. Perhaps it's a cord from the shallows or something off the slate."
Vesper: "Somebody paid for the dirt. I lifted it with my hand and saw the ground rise."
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
Yorik: "Three coppers off the saffron stall now, and the barrels still have soil on the tailboard. Give me the wool bags I broke at the ford when the canal cracked."
```

### bark_blacksmith (`blacksmith`, `ok=False`, `bad_line_format`, `eos=False`)
```text
Scene: Charcoal smithy beside the horse-pond, slack-tub hissing, bellows wheezing.
Mood: tired, grumpy
Topic: Short overheard grumble while straightening a bent wagon-tire in bad light.
Cast:
- Dora (farrier, blunt, weary)
Dialogue:
Dora: "Three coppers a wheel at the ford now, and the mud's still clinging to the roots. I'll be paying three for the water by morning -- cut the string and stop coming up there with my bare hands and the roots on the ru
```

### bark_guard (`guard_post`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Timber toll-bar on the causeway before dawn, marsh fog knee-deep on the planks.
Mood: cold, suspicious
Topic: Short spoken warning to a passerby about curfew patrols and slick bridge-timber.
Cast:
- Rulf (toll-guard, dry, watchful)
Dialogue:
Rulf: "Keep your voice down -- the current runs past the ford at dusk. The fog's still down to the river bottom, and the shell-man won't hold a board."
```

### bark_bandits (`road_bandits`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Sunken cart-track beneath wind-twisted pines, bruised cloud rolling over the ridge.
Mood: tense, irritable
Topic: Short ambient bark complaining about damp bowstrings and late scouts.
Cast:
- Tarn (highwayman, impatient, sharp)
Dialogue:
Tarn: "Three coppers at the ford now, and the bowstring still stays in the round. I've got no pot left to buy."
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
Maren: "Twenty-three coppers for the crate. Salted here, salted here."
Tovik: "Salted here means you burn it over a loaf of bread."
Maren: "I've got six coppers left. Thirteen if you stay out of the lanterns."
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
Brenna: "Three silvers for a brine bundle with a crooked crown? The ring's straight at the bottom."
Haldor: "The cheek-ring cracked at the ford where it holds. Three silvers, and you keep your purse off."
Brenna: "I've got a bundle of rope that cracked on the second walk. Four coppers."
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
Sela: "Twenty-three coppers for the two. The wax is still wet -- I want the cold out of the awning."
Oren: "Thirty-three for one vial? I paid six for the same last week."
Sela: "Six for one vial. Feverfew oil and coin together will hold you steady."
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
Jasko: "Eight silvers for a silver cup of Velmar cold water?"
Nira: "Velmar dice cups are soft. They sit on the porch and won't stink of the trough."
Jasko: "Then we buy the cup and stand where I can see your hands."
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
Garrik: "Thirteen silvers for the loft. The planks are worn through the wall -- I've a flat roof to pay for."
Lida: "Thirteen, and you carry them in your coat."
Garrik: "Twelve is straight planks from the clerk's office. The other two are fine."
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
Pella: "Seven silvers for a bolt of madder red? The guild hall has a stamp on the door and all the wool is on the door."
Tomas: "The hall has silver wool. The hall hasn't been opened since the ford camp and the watch hasn't come through the gate."
Pella: "Then you've come through. Eight silvers and I want the bolts off before they settle in your barn."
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
Yenna: "Silver came up at Ashford Weir two days back, and they still haven't repaid their silver coin yet."
Kel: "The tax clerk who walked the street at dawn was already out with his stamp. Nobody's got a stamp to repair."
Yenna: "Then he was left out with the silver for a week. What did he say?"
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
Bram: "The cart stopped on the Tallowgate road and the baker wants two coppers a head to row it."
Hessa: "Two coppers buys a whole lot of snow on this road. The farrier swore it was a snow driver."
Bram: "He sold his bram a bram from the crown. Walk out of the bram's house and see him."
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
Mira: "Lantern went off in Cinderfen, not the well. Someone packed it up and left the gate open."
Wilem: "Peat-cutter doesn't swear loud enough to cross the threshold. Half the toll-men won't hang one up to a ward-master at dawn."
Mira: "Then someone stayed in the barge and left something to pay for luck."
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
Rorek: "Three copper a dice from the salt carts, and the guards still haven't found the boy who wants the seal on the ledge."
Talia: "Then they'll think you were hiring for a ledger. Six coppers, and they say the ledger counts as salt to the count."
Rorek: "Six counts as a ledger would buy me silver from the well behind the burned mill."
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
Jori: "The miller's sold his barge to the person who paid for it. Lady Flewa came to the cart and said she wouldn't go back with it."
Petrin: "Lady Flewa stays in the toll-house. She can't leave her stubs in the gutter and come back with her hands in her mouth."
Jori: "Then who's in the toll house with her?"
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
Eda: "Three coppers for the copper penny the Green StaG left on the table. I paid nine for the second pound."
Soren: "Nine was six when it was pounded. The tinker wants four each and the whole farm carries the counterfeit."
Eda: "He wants the rub that matters besides. The best he could do was throw in his own copper."
```

