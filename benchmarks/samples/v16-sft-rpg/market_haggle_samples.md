# v16-sft-rpg Market Barks & 3-Turn Haggling Rollouts

- **Checkpoint:** `runs/v16-sft-rpg/ckpt_best.pt` (step `1700`, eval `bark_bpb=0.05806`, `66,113,744` params)
- **Decoding:** `max_new_bytes=220`, stop on `\n`; sampled `temp=0.7, top_p=0.9`, greedy `temp=0.0`

## 1. Custom Market NPC Barks

### `market_merchant_saffron` (`merchant` | `trade`)
- **Voice:** `shrewd, transactional, calculating`
- **Player:** How much for that saffron?
- **Facts:** `a sack of saffron | the price is fixed`
- **Sampled** (`eos=True`): `A sack of saffron. Half now, half when it is delivered.`
- **Greedy** (`eos=True`): `A sack of saffron. I can do that price for cash.`

### `market_guard_cutpurses` (`guard` | `warn`)
- **Voice:** `stern, watchful, curt`
- **Player:** Any trouble around the square today?
- **Facts:** `the spice market | cutpurses have been working the noon crowd`
- **Sampled** (`eos=True`): `The spice market. Keep to the market for a few minutes, then go past that.`
- **Greedy** (`eos=True`): `The spice market. Keep to the market for a few more minutes.`

### `market_fisher_catch` (`fisher` | `greet`)
- **Voice:** `gruff, blunt, salt-tongued`
- **Player:** Morning. What did you bring in?
- **Facts:** `the fish market | the morning catch is fresh off the boat`
- **Sampled** (`eos=True`): `You found me at the fish market. Och, the tide is out, so go easy on the ground.`
- **Greedy** (`eos=True`): `You found me at the fish market. Och, the tide is out, so go easy on the ground.`

### `market_beggar_dues` (`beggar` | `rumor`)
- **Voice:** `cryptic, streetwise, sly`
- **Player:** Heard anything useful around the stalls?
- **Facts:** `the tax collector | the spice market | They are raising stall dues before dusk.`
- **Sampled** (`eos=True`): `They are raising stall duds before duds. That came from the spice market, and it is about the tax collector.`
- **Greedy** (`eos=True`): `They are raising stall duds before duds. That came from the spice market, and it is about the tax collector.`

### `market_bard_cloak_gossip` (`bard` | `gossip`)
- **Voice:** `florid, performative, playful`
- **Player:** What's the talk in the market today?
- **Facts:** `the clothier's apprentice | the market square | They sold the guildmaster's cloak by mistake.`
- **Sampled** (`eos=True`): `I heard the clothier's apprentice was at the market square. They sold the guildmaster's clothier clothier. I write down most of what I hear.`
- **Greedy** (`eos=True`): `They say the clothier's apprentice is in trouble at the market square. They sold the guildmaster's clothier clothier clothier. I feel bad about it.`

### `market_blacksmith_refuse` (`blacksmith` | `refuse`)
- **Voice:** `gruff, terse, proud`
- **Player:** Give me half off that blade.
- **Facts:** `none`
- **Sampled** (`eos=True`): `I do not do that work.`
- **Greedy** (`eos=True`): `I only work in metal.`

## 2. Live 3-Turn Market Haggling Back-and-Forths

### Cloak Haggle (Merchant) (`shrewd, calculating, transactional`)

**Sampled live rollout (`temp=0.7, top_p=0.9`):**
```text
### role: merchant
### voice: shrewd, calculating, transactional
### player: How much for that wool cloak?
### intent: trade
### facts: a heavy wool cloak | twelve silver, not a copper less
### reply: A heavy wool cloak. I can do that price for cash.
### player: Seven silver. It's moth-chewed at the hem.
### intent: trade
### facts: a heavy wool cloak | ten silver, final offer
### reply: A heavy wool cloak. That is the price for today.
### player: Eight silver, take it or leave it.
### intent: refuse
### facts: none
### reply: I will not take that on.
```

**Greedy live rollout (`temp=0.0`):**
```text
### role: merchant
### voice: shrewd, calculating, transactional
### player: How much for that wool cloak?
### intent: trade
### facts: a heavy wool cloak | twelve silver, not a copper less
### reply: A heavy wool cloak. I can do that price for cash.
### player: Seven silver. It's moth-chewed at the hem.
### intent: trade
### facts: a heavy wool cloak | ten silver, final offer
### reply: A heavy wool cloak. That is the price for today.
### player: Eight silver, take it or leave it.
### intent: refuse
### facts: none
### reply: That is outside my trade.
```

### Dagger Haggle (Blacksmith) (`gruff, terse, proud`)

**Sampled live rollout (`temp=0.7, top_p=0.9`):**
```text
### role: blacksmith
### voice: gruff, terse, proud
### player: What do you want for the steel dagger?
### intent: trade
### facts: a notched steel dagger | eight silver and worth every coin
### reply: For a notched steel dagger, bring the metal and I will look at it.
### player: There's rust in the fuller. Four silver.
### intent: trade
### facts: a notched steel dagger | I don't haggle on my iron
### reply: For a notched steel dagger, the price is by the weight. I will put it on the scale.
### player: Five silver and I'll walk.
### intent: refuse
### facts: none
### reply: That is a different trade. Ask the carpenter.
```

**Greedy live rollout (`temp=0.0`):**
```text
### role: blacksmith
### voice: gruff, terse, proud
### player: What do you want for the steel dagger?
### intent: trade
### facts: a notched steel dagger | eight silver and worth every coin
### reply: A notched steel dagger. I can make that. When do you want it?
### player: There's rust in the fuller. Four silver.
### intent: trade
### facts: a notched steel dagger | I don't haggle on my iron
### reply: A notched steel dagger. I will do it, and I will tell you the cost first.
### player: Five silver and I'll walk.
### intent: refuse
### facts: none
### reply: I do not do that work.
```

### Night-Market Fence Exchange (Bandit) (`coarse, mercenary, sly`)

**Sampled live rollout (`temp=0.7, top_p=0.9`):**
```text
### role: bandit
### voice: coarse, mercenary, sly
### player: Any trouble in the market tonight?
### intent: rumor
### facts: the watch captain | the night market | They are sweeping the stalls after bell-ring.
### reply: Ask at the night market about the watch captain and you will get they are sweeping the stalls after bell-ring. I am not the only one selling it.
### player: Got anything quiet to sell before they arrive?
### intent: trade
### facts: a hooded lantern | half now, half in the alley
### reply: You want a hooded lantern? That is what I have. Name a number, and do not insult me.
### player: Deal. I'll take it.
### intent: farewell
### facts: none
### reply: Go on. Close the door.
```

**Greedy live rollout (`temp=0.0`):**
```text
### role: bandit
### voice: coarse, mercenary, sly
### player: Any trouble in the market tonight?
### intent: rumor
### facts: the watch captain | the night market | They are sweeping the stalls after bell-ring.
### reply: They were talking about the watch captain at the night market that evening. They are sweeping the stalls after bell-ring. That is worth something.
### player: Got anything quiet to sell before they arrive?
### intent: trade
### facts: a hooded lantern | half now, half in the alley
### reply: I set the price for a hooded lantern. Ask what fair means.
### player: Deal. I'll take it.
### intent: farewell
### facts: none
### reply: Go on. Close the door.
```
