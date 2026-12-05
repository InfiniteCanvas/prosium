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
- **A-wn (sampled)** `[fmt=True, grd=False, strict=False]`: 'You want a bundle of dried herbs. I am not the only one selling it. Go who was talk about the old monastery.'
- **A-wn (greedy)** `[fmt=True, grd=False, strict=False]`: 'You want a man with the bridge with the broken span that is written on the board. I will not go there myself.'
- **D (sampled)** `[fmt=True, grd=True, strict=True]`: 'You found me at the woods. I would not see it anywhere. I did not keep it.'
- **D (greedy)** `[fmt=True, grd=True, strict=True]`: 'You found me at the woods. I would not go to the woods.'
- **B (sampled)** `[fmt=True, grd=False, strict=False]`: 'You are welcome here. The watchtower past the pines. Promise me.'
- **B (greedy)** `[fmt=True, grd=True, strict=True]`: 'You are waiting at the woods. Well. The woods there is using it the  road.'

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
- **A-wn (sampled)** `[fmt=True, grd=False, strict=False]`: 'The shutter gate. The shop is closed to the house on the north road.'
- **A-wn (greedy)** `[fmt=True, grd=False, strict=False]`: 'The shutters stay shut all day. The river took two men there last week. I will send it with the next cart, if the road is open.'
- **D (sampled)** `[fmt=True, grd=False, strict=False]`: "The errand is the tanner's row. The gate is closed when the coin is counted."
- **D (greedy)** `[fmt=True, grd=False, strict=False]`: 'The errand goes to the destination is the shutters do not spread the drop end. I will put it on the scale.'
- **B (sampled)** `[fmt=True, grd=False, strict=False]`: 'The road is not safe at night. The road is not safe after dark. I will not get close enough to name it.'
- **B (greedy)** `[fmt=True, grd=False, strict=False]`: 'The road is not safe at night. The road is not safe after dark. I am not going there to find out why.'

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
- **A-wn (sampled)** `[fmt=True, grd=False, strict=False]`: "They brought news and left no word. That was the miller's boy at the smithy at the crossroads. I would not want to nothing more."
- **A-wn (greedy)** `[fmt=True, grd=False, strict=False]`: "They brought news and left no word. They brought news and left no word. I was askin' after them."
- **D (sampled)** `[fmt=True, grd=False, strict=False]`: 'I heard it from a coach in the barn. They were seen at the smithy before dawn. I wrote nothing of it down.'
- **D (greedy)** `[fmt=True, grd=False, strict=False]`: "I heard it from the carter's boy. They were seen at the smithy before dawn. I did not keep it."
- **B (sampled)** `[fmt=True, grd=False, strict=False]`: 'I heard this at the hunting lodge. It concerns the hunting lodge. They brought news and left no word.'
- **B (greedy)** `[fmt=True, grd=False, strict=False]`: 'They were speaking of the hunting lodge. That is what came to me about the hunting lodge, and it is about the hunting lodge. They brought news and left no word.'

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
- **A-wn (sampled)** `[fmt=True, grd=False, strict=False]`: 'I heard {{rumor_who}} is where they seen in the body. They are billeted at the tollhouse on the north road. I have no objection for the next carts.'
- **A-wn (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are talking at {{rumor_who}} at the smithy at the crossroads. They are billeted at the tollhouse. I write the old woman in the lane at the smithy at the crossroads.'
- **D (sampled)** `[fmt=True, grd=False, strict=False]`: "I heard it at the shepherd's hut on the ridge. They are billeted at the tollhouse. I write down most of what I hear."
- **D (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are talking about {{rumor_who}} at the talk. It is about {{rumor_who}}, and it is about {{rumor_who}}. I did not keep it.'
- **B (sampled)** `[fmt=True, grd=False, strict=False]`: 'I have the name {{rumor_who}} at the tollhouse on the north road. They are billeted at the tollhouse. I do not go past the second gate.'
- **B (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are talking about {{rumor_who}} at the tollhouse on the north road. They are billeted at the tollhouse. I did not want it.'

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
- **A-wn (sampled)** `[fmt=True, grd=True, strict=True]`: '{{item}}. I will send it with the next cart, if the wind holds.'
- **A-wn (greedy)** `[fmt=True, grd=True, strict=True]`: '{{item}}. I will send it with the next cart, if the road is open.'
- **D (sampled)** `[fmt=True, grd=True, strict=True]`: '{{item}}. I will put it on the slate and you can settle at the end.'
- **D (greedy)** `[fmt=True, grd=True, strict=True]`: 'I have {{item}} here. I will mark it down before thou go.'
- **B (sampled)** `[fmt=True, grd=True, strict=True]`: 'Y-y-you know about {{item}} cost? I had no better. Name a number, and do not insult m-maybe  tell homeopatelets.'
- **B (greedy)** `[fmt=False, grd=False, strict=False]`: 'Y-y-you will need to keep you ff? I am not going there! I am not going there to find out why. I am not going anywhere.'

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
- **A-wn (sampled)** `[fmt=True, grd=False, strict=False]`: 'The windmill on the moor. The river took two men there last week. I will not place it down.'
- **A-wn (greedy)** `[fmt=True, grd=False, strict=False]`: 'The smithy at the crossroads. The road is open this week.'
- **D (sampled)** `[fmt=True, grd=False, strict=False]`: 'Do not take the chapel on the hill in this weather. The lamp on the hill. I am not sell that kind of news.'
- **D (greedy)** `[fmt=True, grd=False, strict=False]`: 'The talk at the chapel on the hill is not safe after dark. I would not go to past the second gate today.'
- **B (sampled)** `[fmt=True, grd=False, strict=False]`: 'The bridge is out and the ford is deep. They have been asking about the road.'
- **B (greedy)** `[fmt=True, grd=False, strict=False]`: 'The bridge is out at the bridge is round the road. They have been asking about the road.'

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
- **A-wn (sampled)** `[fmt=True, grd=True, strict=True]`: 'Nothing to work from.'
- **A-wn (greedy)** `[fmt=True, grd=True, strict=True]`: "I have said nothin' that anyone could do."
- **D (sampled)** `[fmt=True, grd=True, strict=True]`: 'Not for me. Nowt in it that I would want.'
- **D (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. I would not want that in my house.'
- **B (sampled)** `[fmt=True, grd=True, strict=True]`: 'No. Not for that price.'
- **B (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. I have not heard what you want.'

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
- **A-wn (sampled)** `[fmt=True, grd=True, strict=True]`: 'Thank you for your feet. The dog will not like you where it goes.'
- **A-wn (greedy)** `[fmt=True, grd=True, strict=True]`: 'Goodbye. The road is open this week.'
- **D (sampled)** `[fmt=True, grd=True, strict=True]`: 'That is the last song.'
- **D (greedy)** `[fmt=True, grd=True, strict=True]`: 'Go on. Close the door.'
- **B (sampled)** `[fmt=True, grd=True, strict=True]`: 'Goodbye. The road is longer than the report says.'
- **B (greedy)** `[fmt=True, grd=True, strict=True]`: 'Goodbye. I will not send a note.'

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
- **A-wn (sampled)** `[fmt=True, grd=True, strict=True]`: 'Nothing to ask again, I am not going there to do with it, and I am not in the hall.'
- **A-wn (greedy)** `[fmt=True, grd=True, strict=True]`: 'Nothing to work from. I will not want to ask again again and have not anything on the desk.'
- **D (sampled)** `[fmt=True, grd=True, strict=True]`: 'No course given. Ask again.'
- **D (greedy)** `[fmt=True, grd=True, strict=True]`: 'No question. I have no answer.'
- **B (sampled)** `[fmt=True, grd=True, strict=True]`: 'You want a single name. Call again.'
- **B (greedy)** `[fmt=True, grd=True, strict=True]`: 'That is not mine to give.'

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
- **A-wn (sampled)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There is a cartle on that from the coat at the chapel on the hill. I will have it taken the crossing in three nights.'
- **A-wn (greedy)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. The road there. The road there.'
- **D (sampled)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There are bunches drying in the back room if you want to see them.'
- **D (greedy)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. The kettle is on the board by the door.'
- **B (sampled)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There are bunches drying in the back room if you have the tire.'
- **B (greedy)** `[fmt=True, grd=False, strict=False]`: 'The heat stays in the lane. The return after dark.'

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
- **A-wn (sampled)** `[fmt=True, grd=False, strict=False]`: 'I am Doctor Vess. The smithy at the crossroads. The rest will come later.'
- **A-wn (greedy)** `[fmt=True, grd=False, strict=False]`: 'The smithy at the crossroads. The salt road depot is the smithy. I will send it with the next cart, if the road is open.'
- **D (sampled)** `[fmt=True, grd=False, strict=False]`: 'I shall have the old mill on the weir have the roof to me. Not for me.'
- **D (greedy)** `[fmt=True, grd=False, strict=False]`: 'The watchtower past the pines. I will send a note with the boy.'
- **B (sampled)** `[fmt=True, grd=False, strict=False]`: 'I am told about the  talk. The smithy at the crossroads. The road there is light throughout the drowned quarry.'
- **B (greedy)** `[fmt=True, grd=False, strict=False]`: 'The smithy at the crossroads. The road is open this week. I would not want to be afraid there.'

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
- **A-wn (sampled)** `[fmt=True, grd=False, strict=False]`: "They were seen at the smithy before dawn. That is the talk about the miller's boy, at the drowned quarry. I have nothing to thee on it."
- **A-wn (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are talking at the tollhouse on the north road. They are billeted at the tollhouse. I will not say it twice.'
- **D (sampled)** `[fmt=True, grd=False, strict=False]`: "I heard it from a good knife. They were seen at the smithy before dawn. It was about the miller's hut on the ridge."
- **D (greedy)** `[fmt=True, grd=False, strict=False]`: "I heard it from a customer and I will tell you what I have. They were talking about the ferryman at the weir keeper's cottage. I did not keep it."
- **B (sampled)** `[fmt=True, grd=False, strict=False]`: 'I heard they have been asking after work. That is all I have for the next verse. They have been asking after work.'
- **B (greedy)** `[fmt=True, grd=False, strict=False]`: 'The hunting lodge. They have been coming down off the ridge. The name was the hunting lodge.'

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
- **A-wn (sampled)** `[fmt=True, grd=False, strict=False]`: 'They were seen at the smithy before dawn. They brought news and left no word. I have one of the other side on that stretch.'
- **A-wn (greedy)** `[fmt=True, grd=False, strict=False]`: 'They brought news and left no word. They brought news and left no word. I will not repeat it.'
- **D (sampled)** `[fmt=True, grd=False, strict=False]`: 'The talk is of the hunting lodge. They brought news and left no word. The signal tower is the sunken barge.'
- **D (greedy)** `[fmt=True, grd=False, strict=False]`: 'They spoke of the hunting lodge. The talk is of the carts they were seen at the smithy before dawn.'
- **B (sampled)** `[fmt=True, grd=False, strict=False]`: 'They were saying they were talking about the hunting lodge. It came from the kitchen, and the name was the hunting lodge.'
- **B (greedy)** `[fmt=True, grd=False, strict=False]`: 'They say they have been asking after work. That is what came to me about the hunting lodge. They have been asking after work.'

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
- **A-wn (sampled)** `[fmt=True, grd=False, strict=False]`: 'That is a tin of lantern in the business. I have one, and the price is fixed.'
- **A-wn (greedy)** `[fmt=True, grd=False, strict=False]`: 'A waxed cord. I will send it with the next cart, and I will throw in a line of cord.'
- **D (sampled)** `[fmt=True, grd=False, strict=False]`: 'The price of a coin is a coin on one. The price is fixed.'
- **D (greedy)** `[fmt=True, grd=False, strict=False]`: 'A whetstone is for a whetstone. It is the best I have, and the price is fair.'
- **B (sampled)** `[fmt=True, grd=False, strict=False]`: 'A patched travelling cloak. That is the thing I was afraid to work.'
- **B (greedy)** `[fmt=True, grd=False, strict=False]`: 'A patched travelling cloak. That is where I work. I will not sell you are asking where I do not ready.'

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
- **A-wn (sampled)** `[fmt=True, grd=False, strict=False]`: "The smithy at the crossroads. They're the talk after the hall is bettering the past silk handle."
- **A-wn (greedy)** `[fmt=True, grd=False, strict=False]`: "The weir keeper's cottage. The water came over the road at the weir keeper's cottage. I will see it done."
- **D (sampled)** `[fmt=True, grd=False, strict=False]`: 'The watchtower past the pines is not safe these days. The water rises faster than the evening once. I would not go to the drowned quarry today, if the weather holds.'
- **D (greedy)** `[fmt=True, grd=False, strict=False]`: 'The way past the peddler in the green coat is watched. The water rises faster than it appears to me. I am telling you free, so do not expect that often.'
- **B (sampled)** `[fmt=True, grd=False, strict=False]`: 'The salt road depot is bad ground in wet weather. They have been asking about the road. I say nowt.'
- **B (greedy)** `[fmt=True, grd=False, strict=False]`: 'The smithy at the crossroads. They have been asking about the road. I would not want the whole of it for thee.'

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
- **A-wn (sampled)** `[fmt=True, grd=True, strict=True]`: 'No. That is all. I have not told me either.'
- **A-wn (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. I have nothing to add.'
- **D (sampled)** `[fmt=True, grd=True, strict=True]`: "No. I've nowt to work from."
- **D (greedy)** `[fmt=True, grd=True, strict=True]`: "No. I've nowt to wait."
- **B (sampled)** `[fmt=True, grd=True, strict=True]`: 'No. There is no particular in this web.'
- **B (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. I have no answer for that.'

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
- **A-wn (sampled)** `[fmt=True, grd=True, strict=True]`: 'Good luck to you. You are the first one tonight.'
- **A-wn (greedy)** `[fmt=True, grd=True, strict=True]`: "Go on. I have said nothin' that anyone could do."
- **D (sampled)** `[fmt=True, grd=True, strict=True]`: 'Go on, then. The forge is lit.'
- **D (greedy)** `[fmt=True, grd=True, strict=True]`: 'Go on. The bell rings in an hour, and then I shall have the roof to mend.'
- **B (sampled)** `[fmt=True, grd=True, strict=True]`: 'Good luck to you. Keep the rest there lantern from the water, the forge the entire body.'
- **B (greedy)** `[fmt=True, grd=True, strict=True]`: 'Goodbye. I will not send a subject of the rain.'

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
- **A-wn (sampled)** `[fmt=True, grd=True, strict=True]`: 'That is not the answer for me to be.'
- **A-wn (greedy)** `[fmt=True, grd=True, strict=True]`: 'I will not give it.'
- **D (sampled)** `[fmt=True, grd=True, strict=True]`: 'That is a song. Whatever happens after things, and I am not saying it.'
- **D (greedy)** `[fmt=True, grd=True, strict=True]`: 'I have nowt to tell you, and I would not make it up either.'
- **B (sampled)** `[fmt=True, grd=True, strict=True]`: 'That is not my business.'
- **B (greedy)** `[fmt=True, grd=True, strict=True]`: 'I have nothing to say to that and work for me.'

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
- **A-wn (sampled)** `[fmt=True, grd=False, strict=False]`: "They say {{rumor_who}} is in trouble at the tanner's row. They brought news and left no word. I did not want to keep."
- **A-wn (greedy)** `[fmt=True, grd=False, strict=False]`: 'They were seen at the smithy before dawn. That is the talk about {{rumor_who}}, at the smithy at the crossroads. I will not say it twice.'
- **D (sampled)** `[fmt=True, grd=False, strict=False]`: 'They say {{rumor_who}} is in trouble at the cave behind the waterfall. I am sorry for thee too. They were seen at the smithy before dawn.'
- **D (greedy)** `[fmt=True, grd=False, strict=False]`: 'They say {{rumor_who}} is in trouble at the cave behind the waterfall. I did not keep it. They brought news and left no word.'
- **B (sampled)** `[fmt=True, grd=False, strict=False]`: 'They said they have been asking after work. About {{rumor_who}}, at the talk about the ferryman. I heard it at the bench.'
- **B (greedy)** `[fmt=True, grd=False, strict=False]`: 'They were speaking of {{rumor_who}} at the tax collector, at the talk at the salt road depot. They have been asking after work.'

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
- **A-wn (sampled)** `[fmt=True, grd=False, strict=False]`: "They were speaking of the tanner's row. They are billeted at the tollhouse. I will not want it in a mouth."
- **A-wn (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are talking at the tollhouse on the north road. They are billeted at the tollhouse. I will not repeat it.'
- **D (sampled)** `[fmt=True, grd=False, strict=False]`: 'They were speaking of the old monastery at the chapel on the hill. They are billeted at the tollhouse. I did not say it first.'
- **D (greedy)** `[fmt=True, grd=False, strict=False]`: 'They say the smithy at the chapel is in trouble at the chapel on the hill. I have no opinion. They are billeted at the tollhouse.'
- **B (sampled)** `[fmt=True, grd=False, strict=False]`: 'They are talking about the ferryman at the ferryman at the ferryman. They are billeted at the tollhouse. I did not want it repeated.'
- **B (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are talking about the bridge is all over the place. They are billeted at the tollhouse. I would not repeat it to thee.'
