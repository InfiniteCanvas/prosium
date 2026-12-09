# v16 Ambient NPC SFT Samples (`runs/v16-sft-ambient/ckpt_best.pt`)

## Held-Out NLL & Validation Summary
- **eval_gen NLL:** `1.0725` bpb (`{'ambient_scene': {'n': 108, 'weighted_bpb': 1.0463, 'mean_bpb': 1.04}, 'next_turn': {'n': 214, 'weighted_bpb': 1.16999, 'mean_bpb': 1.17223}, 'single_bark': {'n': 22, 'weighted_bpb': 1.05449, 'mean_bpb': 1.05031}}`)
- **eval_gold NLL:** `1.3485` bpb (`{'ambient_scene': {'n': 38, 'weighted_bpb': 1.30382, 'mean_bpb': 1.30661}, 'next_turn': {'n': 79, 'weighted_bpb': 1.48836, 'mean_bpb': 1.48858}, 'single_bark': {'n': 7, 'weighted_bpb': 1.36477, 'mean_bpb': 1.36171}}`)
- **Gold greedy pass:** `60/124` (`48.4%`), EOS `87.1%`, `501` B/s
- **Gold sampled pass:** `62/124` (`50.0%`), EOS `87.1%`, `rep-3=0.0726`, `distinct-2=0.7815`
- **Gen-eval sampled pass:** `219/344` (`63.7%`), EOS `85.8%`, `rep-3=0.0552`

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
Garrick: "Horizon ring sits clean on the horizos side. I want the crack by dusk, not the mud."
Sera: "The whole crack smeared over by the wind. Set it down slow and stand where I can see your hands."
Garrick: "Crack's already crowned. I can see the lamp-wash in the wax."
Sera: "Bell's rung a fourth cut and it came off cut straight. Seventeen silvers, and I'm bored till the light goes."
Garrick: "Seventeen buys a whole new hairline at the north gate. Sixteen silver, and I'll take the wax straight to the house myself."
Sera: "Sixteen, but you still carry your own secondhand brass. I've got nothing but the tin scraping this crack."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Sera: "Twenty-one silvers for a bedroll astrolabe? The hairline ring's opened an inch in front of the secondhand."
Garrick: "It stayed open. The crack is still great -- small holes brazed by a light swing."
Sera: "It brazed the wolf-scar. A waxed wolf handles a horse's hind leg. Twenty-one."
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
Bram: "The ports stay shut till dawn. I've a shutter to seat before the closing ceremony -- you go past the causeway and keep your lantern under your cloth."
Mirek: "Shut when the clerk turned back. That's clever, Bram."
Bram: "Clever's clear anyway. The lantern on this port behind you is breathing into it, not shaking it."
Mirek: "Then don't tell the clever anything. Ask him what he paid for the ledger."
Bram: "The ledger's from the sealed peat bucket. Somebody sold it to somebody."
Mirek: "I'm not selling it to someone who'd get a cart off the jetty. Take the port before the clink furrows."
```
**One-shot multi-turn scene (`ok=False`, `scene_lines=3`, `eos=True`):**
```text
Mirek: "The armed clerk on the jetty runs a lantern over this arm and stops till the ford shuts. Shut the ports and the clerks don't take a lantern."
Bram: "The clerks take a lanter. You mean the clerk who burned a harbor tax in midnight?"
Mirek: "He was shutting the jetty from the ford. The ports were filled and the price does not change."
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
Sergeant Hale: "Two peat-cart outside the hook, one on each side. The hides are missing past the second milestone."
Otta: "Sergeant Hall sold the cellar bottoms at three silvers a cart. It was clean and proper, not brittle."
Sergeant Hale: "British salt carts shut at the chandlers in the spring. They were made before the rains came on."
Otta: "Then what happened to the hides? The watchman took the reins off his boot-wardens and started walking the rails."
Sergeant Hale: "He stopped and went stiff. Clean as a boot on a warden, and he still showed me the wax."
Otta: "Salt drags in the piles. You'd want to see the corpses whose faces went brittle by noon."
```
**One-shot multi-turn scene (`ok=False`, `unknown_speaker:Sergeant`, `eos=True`):**
```text
Sergeant: "Two peat-cars outside the horse stable with the same salt-ward. The crates are still half missing."
Otta: "Half missing carts have been warded by the ledger. Anyone can stamp the hides by their own pace."
Sergeant: "Half mismatches and no stamp. Who's buried in this alley?"
Otta: "The runners with the lamp cracked into the steps. The tax collector can't read a half-mismatch."
Sergeant: "Then we bury them under the hides. Ask the rest of the group."
Otta: "I'd rather not ask anyone who wasn't barging. Two peat-carts lost their wheels on the brazier and the forge started twice."
Sergeant: "Four men were killed while the portcullis was behind. Whoever pulled them down the argon box pulled the strips out first."
Otta: "Find the posttest and start your rail. The ward-line already clears its mud contracts."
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
Vesper: "Cold-silver silver, the ward-pin's gone clean through the gutter. I've tried it once on the silver chalk."
Kael: "Then it's bleeding, and the cold-silver's been holding it through worse than this."
Vesper: "It hums like a fire when I lift it. Wonderful, Kael."
Kael: "Your wind pulls the frost out of the conduit. I can see the lip getting dry."
Vesper: "Dry. Does that mean the conduit is clean as paper?"
Kael: "Clean ward or no ward. Put it in the story and we'll have your silence twice."
```
**One-shot multi-turn scene (`ok=True`, `ok`, `eos=True`):**
```text
Vesper: "Cold silver in the chest pin. Someone cut it with a knife instead of a fire."
Kael: "Then it's a buried pin. The copper bends and the frost stops at the cold-strike."
Vesper: "Frost doesn't carry a pin up a striker's assAs long as the conduit remains bright."
Kael: "It carries a hum when the ward bends. Cold-silver does that to iron in a case where the hum carries to the bottom of the coin."
Vesper: "The conduit's gone. Bring me the wax seal and I'll pay the third one."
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
Yorik: "Mind the bags on the shelf -- they get laid with pine sap and dried out. Pine sap dries in the hands and takes the forget with it."
```

### bark_blacksmith (`blacksmith`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Charcoal smithy beside the horse-pond, slack-tub hissing, bellows wheezing.
Mood: tired, grumpy
Topic: Short overheard grumble while straightening a bent wagon-tire in bad light.
Cast:
- Dora (farrier, blunt, weary)
Dialogue:
Dora: "Three coppers a wheel at the south gate, and the cart still wants a crossing before the light goes."
```

### bark_guard (`guard_post`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Timber toll-bar on the causeway before dawn, marsh fog knee-deep on the planks.
Mood: cold, suspicious
Topic: Short spoken warning to a passerby about curfew patrols and slick bridge-timber.
Cast:
- Rulf (toll-guard, dry, watchful)
Dialogue:
Rulf: "Keep your voice down at the curfew -- the gate-guard has the river stamped already. Patrol with the saddlebag under the lantern, not the boy."
```

### bark_bandits (`road_bandits`, `ok=True`, `ok`, `eos=True`)
```text
Scene: Sunken cart-track beneath wind-twisted pines, bruised cloud rolling over the ridge.
Mood: tense, irritable
Topic: Short ambient bark complaining about damp bowstrings and late scouts.
Cast:
- Tarn (highwayman, impatient, sharp)
Dialogue:
Tarn: "Three bowstrings loose on the low side and the rest on the high side. The ridge along the ford is sloppy and the carters won't come down."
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
Maren: "Twelve coppers for the crate of herring, and you want the salt on it?"
Tovik: "Twelve, and I boil it over what you counted. I want the herring to bring the cold off a draw and not the loose bone that came off the fish."
Maren: "The cold is for the skin. I can smell the bitter of it."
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
Brenna: "The brenna was cracked under a tempest on the toll road and I want it for the cracked ring. Twenty-four silvers."
Haldor: "Twenty-four? You cheaper than a night bill."
Brenna: "I cheer for the mild wind, not the south gate. Twenty-two, and I'm being generous."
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
Sela: "Twenty-three coppers for two vials, and no coin while you're at it. That's worth something."
Oren: "The pendulum was still ringing. Fewer coppers means I've got a lot of stubs to solve before the awning comes to an end."
Sela: "The awning costs me nothing. That's my fewer coppers, not an awning."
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
Nira: "Seventeen silvers for a silver cup of Velmar dice and a pretty little purse. That's a night off the beaten path, and it cost me nothing."
Jasko: "The gambler's mark is in the mark of a Velmar soldier. I can smell the seams in it."
Nira: "Seals are passed down from generation. Six silvers, clean dice, no pretty knots in it."
Jasko: "Seventeen. I paid eleven for that cup before I was coming to this race."
Nira: "The clean one is eleven, that's what the game lets you cut. Two silvers, and I'll take the purse myself so nothing drags into your shop."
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
Garrik: "Twelve silvers to the oak planks, four planks, and a copper. Your lumber's forged from work that needs fine weight."
Lida: "Fine. But I want the copper tomorrow -- and the work cost me nothing. Twelve."
Garrik: "Fourteen. That's more than you counted. The copper's cheaper than what's in my purse."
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
Tomas: "Six silvers for the bundle. Madder, bundle of wool on the far side -- that red wool is still good."
Pella: "The guild hall charges four for the blade. The red ones are four and a half."
Tomas: "Four and a hall means there's a restaurant waiting on us. Two silvers, and you're bound for the guild market."
Pella: "I've got a market to buy the red wool. Five silvers, and, you know, I'll send a fence-boy for the fence."
Tomas: "Seven. My master pays four in coin and a purse of cloth."
```

### tav_01 (tavern_gossip / ambient_scene, `ok=True`, `ok`)
```text
Scene: Smoky corner booth of the Rusty Plough, late evening, rain on shutters.
Mood: cynical, hushed
Topic: Rumor that Bailiff Drelm dismissed two tax clerks after silver went missing from Ashford Weir.
Cast:
- Yenna (barmaid, observant, cynical about officials)
- Kel (off-duty watchman, tired, careful what he confirms)
Dialogue:
Yenna: "Bailiff's drink in the crown office, still still crowned. Nobody reads a book that says silver missed."
Kel: "The driver said a clerk draws from the candle seal. Cost a copper to six coppers."
Yenna: "Cost nothing. The silver seal was what proved his heronical nature, and he wanted the drelm dredged up before he left."
Kel: "Drelm didn't do that. He sat in the weir talking to a few men and then left."
Yenna: "Wait -- the clerks at the ford are all here, watching us do it. I'm not listening to a story that bogs down by morning."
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
Hessa: "Mule came out of Tallowgate hill at dusk and kicked over a baker's flour. Mule kicked over his own purse."
Bram: "I've seen that mule twice in a row. Nineteen coppers a head, sold to the gate-boy."
Hessa: "Then she's half from the south part. Half of her grain goes to waste in the wood bucket."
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
Mira: "Lantern light drifts over Cinderfeit in ten years, and the chandlers were buried under the Cinderfen."
Old: "The fen house closed in 1935. Closing is where the word breaks and the word goes out before the door clock."
Mira: "Then what's inside it?"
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
Rorek: "Your salt-cart's gone rice from the rice factor. My cart bought a bung of leg grease off your pack on the road."
Talia: "The rice factor sells green honey to everyone who loses a day. My wife can't buy a work day off a man who can't reach the string."
Rorek: "The factor's settled now. My grandmother swore by when she pulled the string for the road."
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
Petrin: "The son bought passaging from a factor that pays a crown on its own cost. Frost came off the barge, and I want the wax to be black and slick."
Jori: "Black wax doesn't stick to a factor's finger. It doesn't stop when a man walks out and says he didn't pull the trigger."
Petrin: "It doesn't stir when a man drinks from a cooper. A man who drinks from his wife is a man who drinkers."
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
Eda: "The clerk at the ford swore it was the grain cart that should get the credit."
Soren: "The cart had something in it, and I'd want it sent by work before the weight has full effect."
Eda: "He charged you nine crowns a season for a new grain levy that's supposed to crack the season."
Soren: "Cracked season doesn't cut the cart with fish. Feed the fish and you'll be walking the street at full weight."
Eda: "I'm not feeding fish. I was talking about copper and counting honey."
```

