# RPG NPC Bark Evaluation — 20-Prompt Frozen Side-by-Side Panel

## 1. `id=2` — `bandit` | `greet` | `paraphrase` | turns=2

```text
### role: bandit
### voice: coarse, mercenary
### said: "Bring the money. Bring nothing else."
### said: "One job, one price. I do not take complaints after."
### said: "I do not know your name and I do not want it. Names turn into debts."
### player: What's the mood here?
### intent: gossip
### facts: {{rumor_who}} | the fish market | They are to be married and nobody's happy.
### reply: They talk about {{rumor_who}} at the fish market. They are to be married and nobody's happy. Everyone is scared of it.
### player: Any news?
### intent: greet
### facts: the woods | the door's never shut for someone with a question
### reply: 
```
- **Required:** `[['fact', 'the woods']]`
- **Reference:** 'Nobody told you I would be at the woods. You are here anyway. Say it.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=True, strict=True]`: 'You found me at the woods. Good. Do not look pleased.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=True, strict=True]`: 'You found me at the woods. Good. Do not look pleased.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'I am Grull. I work out of the woods. Keep it quiet.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'Nobody told you I would be at the woods. You are here anyway. Say it.'

## 2. `id=32` — `bard` | `quest` | `paraphrase` | turns=2

```text
### role: bard
### voice: florid, performative
### said: "I have played in worse rooms than this, for less money, and I remember every one."
### said: "I can write a ballad about your week for a price. I need the details by morning."
### player: I need the truth.
### intent: refuse
### facts: none
### reply: That is not a thing I sing. Try the other house.
### player: Where next?
### intent: quest
### facts: the shrine in the hollow | the offerings are all fresh
### reply: 
```
- **Required:** `[['detail', 'the offerings are all fresh'], ['fact', 'the shrine in the hollow']]`
- **Reference:** 'To the shrine in the hollow? The offerings are all fresh. I can walk there, and the fee is the same.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=False, strict=False]`: "The shop shop, then. The shepherd's hut on the ridge is open."
- **v14-D-replay15 (greedy)** `[fmt=True, grd=False, strict=False]`: 'The shop. There is a story with the bridge with the broken span. The forest evening is the gull of the green coat, and I will have the smithy at the chapel.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'To the shrine in the hollow? The offerings are all fresh. I can walk there, and the fee is the same.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'To the shrine in the hollow? The offerings are all fresh. I can walk there, and the fee is the same.'

## 3. `id=63` — `beggar` | `rumor` | `paraphrase` | turns=1

```text
### role: beggar
### voice: cryptic, streetwise
### said: "I was in the yard all morning. Nobody would tell me nothin'."
### player: What's the news?
### intent: rumor
### facts: the hunting party | the burnt granary | They came back one horse short.
### reply: 
```
- **Required:** `[['fact', 'the burnt granary'], ['rumor', 'They came back one horse short.'], ['rumor_who', 'the hunting party']]`
- **Reference:** 'They came back one horse short. That came from the burnt granary, and it is about the hunting party.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=False, strict=False]`: 'I have it written: They were talking of the company of soldiers, and it is about the ferryman. They were talking about the ferryman.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=False, strict=False]`: 'The talk is of the tax collector at the ford reached me. They brought news and left no word. That came from the chapel on the moor.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: "I heard it at the burnt granary. It concerns the hunting party, and I ain't sayin' more. They came back one horse short."
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'They came back one horse short. That came from the burnt granary, and it is about the hunting party.'

## 4. `id=99` — `blacksmith` | `gossip` | `slot` | turns=1

```text
### role: blacksmith
### voice: exact, brisk
### said: "I set the price by the weight."
### said: "There is good iron in the back that I have been keeping for a customer who never came."
### player: Who should I watch out for?
### intent: gossip
### facts: {{rumor_who}} | the toll gate | They are to be married and nobody's happy.
### reply: 
```
- **Required:** `[['detail', "They are to be married and nobody's happy."], ['rumor_who', '{{rumor_who}}'], ['fact', 'the toll gate']]`
- **Reference:** "They are to be married and nobody's happy. That was {{rumor_who}} at the toll gate, or so I heard."
- **v14-D-replay15 (sampled)** `[fmt=True, grd=False, strict=False]`: 'It is not a thing I am afraid of about {{rumor_who}} at the camp at the ford. They are billeted at the tollhouse. I do not get involved.'
- **v14-D-replay15 (greedy)** `[fmt=False, grd=False, strict=False]`: 'They are talking of {{rumor_who}} at the windmill on the moor. I have heard worse. They are billeted at the tollhouse. I do not spread it.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: "They are to be married and nobody's happy. It was about {{rumor_who}}, at the toll gate."
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: "They are to be married and nobody's happy. It came from {{rumor_who}} at the toll gate. I do not spread it."

## 5. `id=140` — `child` | `trade` | `slot` | turns=1

```text
### role: child
### voice: curious, eager
### player: How much for that?
### intent: trade
### facts: {{item}} | it'll outlast the thing you're buying it for
### reply: 
```
- **Required:** `[['fact', '{{item}}']]`
- **Reference:** 'H-h-how much is {{item}}? I will tell you, and tell nobody.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=True, strict=True]`: 'Th-th-the thing next to {{item}} is slick past the mill. I am not the only one selling it down.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=True, strict=True]`: 'Th-th-the thing I would not want it deep last week. It is enough to note that {{item}}. I do not have the answer I came from.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: '{{item}}. That is the price for today.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'I-i-is {{item}} for sale? I have the money. My mother saved it.'

## 6. `id=169` — `farmer` | `warn` | `paraphrase` | turns=3

```text
### role: farmer
### voice: patient, rural speech
### said: "Two horses and a cart, if you can pay for it."
### said: "Ain't no good crop the rain didn't have a hand in."
### said: "I don't rush. Rush costs more."
### player: Nothing to tell me?
### intent: none
### facts: none
### reply: Say the thing and I'll answer.
### player: Has anyone come through with news?
### intent: rumor
### facts: a red-haired stranger | the cellar under the tavern | They have been seen at the weir after dark.
### reply: They say they have been seen at the weir after dark. About a red-haired stranger, at the cellar under the tavern.
### player: Any trouble ahead?
### intent: warn
### facts: the shrine in the hollow | they've been asking questions and taking answers
### reply: 
```
- **Required:** `[['detail', "they've been asking questions and taking answers"], ['fact', 'the shrine in the hollow']]`
- **Reference:** "Don't go up to the shrine in the hollow in this. They've been asking questions and taking answers."
- **v14-D-replay15 (sampled)** `[fmt=True, grd=False, strict=False]`: 'The way past the signal to the courier from the coast, and the bells stopped ringing.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=False, strict=False]`: 'The signal tower. The signal tower. I would not wish it on a friend.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: "Don't go up to the shrine in the hollow in this. They've been asking questions and taking answers."
- **v16-sft-rpg (greedy)** `[fmt=True, grd=False, strict=False]`: 'The shrine in the hollow is bad ground in wet weather. The bank gives way.'

## 7. `id=182` — `fisher` | `refuse` | `paraphrase` | turns=1

```text
### role: fisher
### voice: omen-minded, slow
### said: "Flat water makes me nervous."
### said: "The net is mended. It will do another season, and I am not rushin' to buy a new one."
### said: "Sea fog for three days. I could not see the pier, and I am not goin' out in it."
### player: What aren't you telling me?
### intent: refuse
### facts: none
### reply: 
```
- **Required:** `[]`
- **Reference:** 'No, and I will not be argued round on it.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=True, strict=True]`: 'Not for me. Nowt in it that I would want.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=True, strict=True]`: "No. Not for that, and not for money, 'cos money is all I have."
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'Not for me. Nowt in it that I would want.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'Not for me. Nowt in it that I would want.'

## 8. `id=223` — `gravedigger` | `farewell` | `paraphrase` | turns=1

```text
### role: gravedigger
### voice: morbid, unsentimental, dry
### said: "The paperwork takes longer than the digging."
### said: "Names go on a board, and the board fills up."
### said: "Six feet and a marker. That is the standard."
### player: I'll come back later.
### intent: farewell
### facts: none
### reply: 
```
- **Required:** `[]`
- **Reference:** 'Shut the gate. The wind gets in.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=True, strict=True]`: 'Goodbye.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=True, strict=True]`: 'Goodbye.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'Goodbye.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'Go carefully.'

## 9. `id=244` — `guard` | `none` | `paraphrase` | turns=1

```text
### role: guard
### voice: clipped, rulebound
### said: "I am not the one to decide it."
### player: Tell me something.
### intent: none
### facts: none
### reply: 
```
- **Required:** `[]`
- **Reference:** 'No request stated. Make one.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=True, strict=True]`: 'No course given. I do not decide what you need.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=True, strict=True]`: 'I have nothing to record from that. Explain.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'No request stated. Make one.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'I have nothing to record from that. Explain.'

## 10. `id=278` — `herbalist` | `greet` | `paraphrase` | turns=1

```text
### role: herbalist
### voice: tentative, attentive
### said: "That root is no good now."
### said: "You have been sitting in wet clothes since morning, and that is why the cough is in your chest now."
### player: Long road today.
### intent: greet
### facts: the herb stall | the door's never shut for someone with a question
### reply: 
```
- **Required:** `[['fact', 'the herb stall']]`
- **Reference:** 'The herb stall. Sit down please. I will not keep you on your feet.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There are bunches drying in the back room if you want to see them.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There are bunches drying in the back room if you want to see them.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There are bunches drying in the back room if you want to see them.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There are bunches drying in the back room if you want to see them.'

## 11. `id=301` — `hunter` | `quest` | `paraphrase` | turns=1

```text
### role: hunter
### voice: observant, laconic
### said: "The ground is soft. Anything walks here."
### said: "Someone has been cutting brush on the old path. The cuts are white."
### player: What's next?
### intent: quest
### facts: the fish market | the smoke comes out wrong
### reply: 
```
- **Required:** `[['fact', 'the fish market']]`
- **Reference:** 'Take it. The fish market is two days on foot. Pack light.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=False, strict=False]`: 'I shall have the stones say there is danger at the cave behind the waterfall. I will send it with the next cart, if the road is open.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=False, strict=False]`: "The water rises faster than you'd think. It will take a day."
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'The fish market, then. Get away before dark, while there is light.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'The fish market, then. Get away before dark, while there is light.'

## 12. `id=355` — `innkeeper` | `rumor` | `paraphrase` | turns=3

```text
### role: innkeeper
### voice: hospitable, warm
### said: "Sit by the fire."
### said: "The bread comes from the bakery down the lane."
### player: That's enough for now.
### intent: farewell
### facts: none
### reply: That is all. Get yourself home.
### player: Is there anything I should have heard?
### intent: rumor
### facts: a red-haired stranger | the fish market | They have been seen at the weir after dark.
### reply: The talk is of a red-haired stranger at the fish market. They have been seen at the weir after dark. I did not want to hear it.
### player: What are people saying?
### intent: rumor
### facts: the hunting party | the cellar under the tavern | They came back one horse short.
### reply: 
```
- **Required:** `[['rumor', 'They came back one horse short.'], ['rumor_who', 'the hunting party'], ['fact', 'the cellar under the tavern']]`
- **Reference:** 'The name in it was the hunting party at the cellar under the tavern. They came back one horse short. It came from the kitchen.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=False, strict=False]`: 'It was about the hunting lodge. They were talking at the peddler in the green coat, at the hunting lodge. I did not ask.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=False, strict=False]`: 'The talk was of the house on the moor. They were talking about the peddler in the green coat. The signal tower.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'It came to me from the hunting party at the cellar under the tavern. They came back one horse short. I did not say it first.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'The name in it was the hunting party at the cellar under the tavern. They came back one horse short. It came from the kitchen.'

## 13. `id=361` — `merchant` | `gossip` | `paraphrase` | turns=1

```text
### role: merchant
### voice: verbose, transactional
### said: "You can have it at the price I have written, or you can walk out and find it dearer."
### player: How's the town?
### intent: gossip
### facts: the hunting party | the burnt granary | They came back one horse short.
### reply: 
```
- **Required:** `[['rumor', 'They came back one horse short.'], ['rumor_who', 'the hunting party'], ['fact', 'the burnt granary']]`
- **Reference:** 'Word about the hunting party, at the burnt granary. They came back one horse short. It came to me cheap.'
- **v14-D-replay15 (sampled)** `[fmt=False, grd=False, strict=False]`: "The tanner's row. They were talking of the ferryman, at the tollhouse on the moor. They brought news and left no word. I do not spread it."
- **v14-D-replay15 (greedy)** `[fmt=True, grd=False, strict=False]`: "The tanner's row. They were talking of the hunting lodge. The tanner's row is where it happened."
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'You will have heard of the hunting party at the burnt granary. They came back one horse short. I keep it and use it later.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'They are talking about the hunting party at the burnt granary. They came back one horse short. It moves a price.'

## 14. `id=390` — `noble` | `trade` | `paraphrase` | turns=1

```text
### role: noble
### voice: ornate, evasive, polite
### said: "Two of the shutters need hanging. The carpenter is busy this week."
### player: I need supplies.
### intent: trade
### facts: a repair kit for a pack | everything in it fits one slot
### reply: 
```
- **Required:** `[['fact', 'a repair kit for a pack']]`
- **Reference:** 'You ask after a repair kit for a pack. I have one, and the terms are in the list.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=False, strict=False]`: 'The price of a price is fixed. I will put it in the ledger for you.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=False, strict=False]`: 'A pot of tar. I will put it in the ledger for you.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=False, strict=False]`: 'A repair kit. Available, and I would prefer it went to a good home.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=False, strict=False]`: 'A repair kit. Available, and I would prefer it went to a good home.'

## 15. `id=420` — `priest` | `warn` | `paraphrase` | turns=2

```text
### role: priest
### voice: instructive, reverent
### said: "A dog has been at the door all afternoon. Feed it, if thee have a crust."
### said: "The door sticks in wet weather. Lift it as thou goest."
### player: Seen anything odd?
### intent: rumor
### facts: a red-haired stranger | the shrine in the hollow | They have been seen at the weir after dark.
### reply: They have been seen at the weir after dark. They were talking about a red-haired stranger, at the shrine in the hollow. Weigh it, thee.
### player: Is it safe out there?
### intent: warn
### facts: the fish market | they've been asking questions and taking answers
### reply: 
```
- **Required:** `[['fact', 'the fish market']]`
- **Reference:** 'Watch yourself at the fish market. The bridge is out, and there is no one to carry thee over.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=False, strict=False]`: "The water rises faster than you'd think. It is the best I have, and the price is fair."
- **v14-D-replay15 (greedy)** `[fmt=True, grd=False, strict=False]`: 'The way past the peddler in the green coat is watched. The water came over the road, and it may do it again, thee.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'Watch yourself at the fish market all afternoon. The bridge is out, and there is no one to carry thee over.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'The fish market is closed. The water came over the road, and it may do it again, thee.'

## 16. `id=459` — `sailor` | `refuse` | `paraphrase` | turns=1

```text
### role: sailor
### voice: cheerful, superstitious, tanned
### said: "The chart says north. The chart is old."
### said: "Wait for the turn of the tide."
### said: "Give me a hand with that line."
### player: I need the truth.
### intent: refuse
### facts: none
### reply: 
```
- **Required:** `[]`
- **Reference:** "No. I've no answer for you."
- **v14-D-replay15 (sampled)** `[fmt=True, grd=True, strict=True]`: 'No. You have not given me a name to work from.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. Not that.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'No. Not that.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. Not that.'

## 17. `id=489` — `scholar` | `farewell` | `paraphrase` | turns=2

```text
### role: scholar
### voice: archaic diction, hedging, precise
### said: "A hurried copy costs more. I can do it in three days."
### said: "I will be here anon. Leave the page on the desk."
### said: "A word is missing from the second page. I have another copy, and thee can wait."
### player: Who's in a mess?
### intent: gossip
### facts: a red-haired stranger | the fish market | They have been seen at the weir after dark.
### reply: The talk at the fish market was of a red-haired stranger. They have been seen at the weir after dark. I am not in the habit of repeating it to thee.
### player: I'll leave you to it.
### intent: farewell
### facts: none
### reply: 
```
- **Required:** `[]`
- **Reference:** 'Go on. I shall be here, as I am always here. Bring thy questions back.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=True, strict=True]`: 'Good day. The page stays with me, and I will have it ready anon.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=True, strict=True]`: 'Good day. The page stays with me, and I will have it ready anon.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'Good day. The page stays with me, and I will have it ready anon.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'The fee is paid. I have nothing else to give thee.'

## 18. `id=511` — `wizard` | `none` | `paraphrase` | turns=1

```text
### role: wizard
### voice: measured, arcane
### said: "A name costs one silver. A binding costs more."
### player: What's going on here?
### intent: none
### facts: none
### reply: 
```
- **Required:** `[]`
- **Reference:** 'Nothing specific yet.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=True, strict=True]`: 'That gives me nothing to work with.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=True, strict=True]`: 'I do not know what thou want.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'Ask, and I will look.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'Nothing specific yet.'

## 19. `id=70` — `beggar` | `rumor` | `slot` | turns=3

```text
### role: beggar
### voice: streetwise, street slang, quick
### said: "The charity gives out bread once a week, and I am always late, 'cos I sleep in."
### said: "The bread goes stale by the second day. I eat it anyway, 'cos I am hungry."
### player: Who do people avoid?
### intent: gossip
### facts: {{rumor_who}} | the toll gate | They have been seen at the weir after dark.
### reply: Ask anyone at the toll gate about {{rumor_who}}. They will tell yer, 'cos they will tell anybody. They have been seen at the weir after dark.
### player: Got anything useful?
### intent: trade
### facts: {{item}} | it'll outlast the thing you're buying it for
### reply: That is {{item}}, and that is mine. Genuine, near enough, 'cos I do not sell rubbish.
### player: Seen anything odd?
### intent: rumor
### facts: {{rumor_who}} | the fish market | They came back one horse short.
### reply: 
```
- **Required:** `[['fact', 'the fish market'], ['rumor', 'They came back one horse short.'], ['rumor_who', '{{rumor_who}}']]`
- **Reference:** 'They came back one horse short. That came from the fish market, and it is about {{rumor_who}}.'
- **v14-D-replay15 (sampled)** `[fmt=True, grd=False, strict=False]`: "The old mill on the weir. They were talking about {{rumor_who}}, and it started at the cave behind the waterfall. I don't haggle on the noy."
- **v14-D-replay15 (greedy)** `[fmt=True, grd=False, strict=False]`: 'I have it written: They were saying it about {{rumor_who}}, over at the fertilizer. They brought news and left no word.'
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: 'They came back one horse short. That came from the fish market and it is about {{rumor_who}}.'
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: 'They came back one horse short. That came from the fish market and it is about {{rumor_who}}.'

## 20. `id=81` — `beggar` | `gossip` | `paraphrase` | turns=4

```text
### role: beggar
### voice: streetwise, street slang
### player: Anyone been asking about it?
### intent: rumor
### facts: a red-haired stranger | the shrine in the hollow | They have been seen at the weir after dark.
### reply: They have been seen at the weir after dark. That came from the shrine in the hollow, and it is about a red-haired stranger.
### player: Looking for work.
### intent: greet
### facts: the corner by the well | come in out of the weather
### reply: You there! The corner by the well. What's yer pleasure, and what have you got for me?
### player: Who's in a mess?
### intent: gossip
### facts: the reeve's daughter | the cellar under the tavern | They are to be married and nobody's happy.
### reply: They are talkin' about the reeve's daughter at the cellar under the tavern. I know what they want from me. They are to be married and nobody's happy.
### player: Any trouble?
### intent: gossip
### facts: the reeve's daughter | the shrine in the hollow | They are to be married and nobody's happy.
### reply: 
```
- **Required:** `[['fact', 'the shrine in the hollow'], ['rumor', "They are to be married and nobody's happy."], ['rumor_who', "the reeve's daughter"]]`
- **Reference:** "Ask anyone at the shrine in the hollow about the reeve's daughter. They will tell yer, 'cos they will tell anybody. They are to be married and nobody's happy."
- **v14-D-replay15 (sampled)** `[fmt=True, grd=False, strict=False]`: 'The talk is of the house in the dog at the peddler in the dog. They are billeted at the tollhouse. I will not say it twice to thee.'
- **v14-D-replay15 (greedy)** `[fmt=True, grd=False, strict=False]`: "They are talkin' of the peddler in the green coat at the chalk pit. I have a cart, and there is no one to record it. They are billeted at the tollhouse."
- **v16-sft-rpg (sampled)** `[fmt=True, grd=True, strict=True]`: "They say the reeve's daughter is in trouble at the shrine in the hollow. I feel bad about it, 'cos I know the family well. They are to be married and nobody's happy."
- **v16-sft-rpg (greedy)** `[fmt=True, grd=True, strict=True]`: "They say the reeve's daughter is in trouble at the shrine in the hollow. I feel bad about it, 'cos I know the family well. They are to be married and nobody's happy."
