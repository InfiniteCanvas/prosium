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
- **D (replay15) (sampled)** `[fmt=True, grd=True, strict=True]`: 'You found me at the woods. Good. Do not look pleased.'
- **D (replay15) (greedy)** `[fmt=True, grd=True, strict=True]`: 'You found me at the woods. Good. Do not look pleased.'
- **v14-proj (sampled)** `[fmt=True, grd=True, strict=True]`: 'The woods, that is me. The room is open. I am not going that way.'
- **v14-proj (greedy)** `[fmt=True, grd=True, strict=True]`: 'The woods, that is me. Coin first.'
- **v14-R4 (sampled)** `[fmt=True, grd=True, strict=True]`: 'You found me at the woods. Good. Do not look pleased.'
- **v14-R4 (greedy)** `[fmt=True, grd=True, strict=True]`: "The woods, the door's nothing seeds. The door's nothing seeds at the door's nothing settled. What are you paying?"
- **v14-kv (sampled)** `[fmt=True, grd=True, strict=True]`: 'The woods, that is me. Coin first.'
- **v14-kv (greedy)** `[fmt=True, grd=True, strict=True]`: 'The woods, that is me. Coin first.'
- **v14-pcc (sampled)** `[fmt=True, grd=True, strict=True]`: 'The woods, that is me. Coin first.'
- **v14-pcc (greedy)** `[fmt=True, grd=True, strict=True]`: 'The woods, that is me. Coin first.'
- **v14-iso (sampled)** `[fmt=True, grd=True, strict=True]`: 'I am Grull. I work out of the woods. Keep it quiet.'
- **v14-iso (greedy)** `[fmt=True, grd=True, strict=True]`: 'The woods, that is me. Coin first.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=False, strict=False]`: "The shop shop, then. The shepherd's hut on the ridge is open."
- **D (replay15) (greedy)** `[fmt=True, grd=False, strict=False]`: 'The shop. There is a story with the bridge with the broken span. The forest evening is the gull of the green coat, and I will have the smithy at the chapel.'
- **v14-proj (sampled)** `[fmt=True, grd=False, strict=False]`: 'The shrine is open till down. The old word is the breakfast carefully.'
- **v14-proj (greedy)** `[fmt=True, grd=False, strict=False]`: 'The shrine is open. The should be a long walk and a lot. I will keep it until you come back for it.'
- **v14-R4 (sampled)** `[fmt=True, grd=False, strict=False]`: 'Roughly { to the sheds are black and that is all I will say. You I Volume found it.'
- **v14-R4 (greedy)** `[fmt=True, grd=False, strict=False]`: 'You want it at the shed in the hill. The old longer there. I can write the address again if thou need it.'
- **v14-kv (sampled)** `[fmt=True, grd=False, strict=False]`: 'The shell quoted before the book will be at first light. I will put it in the basket for the carrier.'
- **v14-kv (greedy)** `[fmt=True, grd=False, strict=False]`: 'The shell quantity of it is wrong. I will put it in the ledger for you.'
- **v14-pcc (sampled)** `[fmt=True, grd=False, strict=False]`: 'The shll is on the shll. The horned peak have something at the sheet. I can write the address again if thou need it.'
- **v14-pcc (greedy)** `[fmt=True, grd=False, strict=False]`: 'The shll is on the shll. The hunting lodge is open this week. I will take the message for the usual price.'
- **v14-iso (sampled)** `[fmt=True, grd=False, strict=False]`: 'To the same road in the windmill are all movements. The wind is the better one, and it is the best I have.'
- **v14-iso (greedy)** `[fmt=True, grd=False, strict=False]`: 'To the shore at the salt road reached me. The destination is that it is not a good one.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=False, strict=False]`: 'I have it written: They were talking of the company of soldiers, and it is about the ferryman. They were talking about the ferryman.'
- **D (replay15) (greedy)** `[fmt=True, grd=False, strict=False]`: 'The talk is of the tax collector at the ford reached me. They brought news and left no word. That came from the chapel on the moor.'
- **v14-proj (sampled)** `[fmt=True, grd=False, strict=False]`: 'They burn it in about the mbridle wnets about the hunting lodge. I did not tell everyone at the hunting lodge.'
- **v14-proj (greedy)** `[fmt=True, grd=False, strict=False]`: 'They were speaking of the charge at the hunting lodge. I was the more the same time. They were talking about the hunting lodge.'
- **v14-R4 (sampled)** `[fmt=True, grd=False, strict=False]`: 'It came from the bank gallery down. I will tell thee what I have. They came by the work in the front part.'
- **v14-R4 (greedy)** `[fmt=False, grd=False, strict=False]`: 'They were saying it about the hunting pool at the bank gallery, at the bank gallery. They came from the bank given where . . lay boy.'
- **v14-kv (sampled)** `[fmt=True, grd=False, strict=False]`: 'I heard it at the hunting lodge. It concerns the given was the common room. They were seen at the smithy before day.'
- **v14-kv (greedy)** `[fmt=True, grd=False, strict=False]`: 'I heard it at the hunting lodge. It concerns the hunting lodge. They have not taken the cryptom at the ford in the dark.'
- **v14-pcc (sampled)** `[fmt=True, grd=False, strict=False]`: 'They say they have been asking about the hunting lodge is in trouble at the hunting lodge. I found me on me, and I was ready before breakfast. They have been asking about the road.'
- **v14-pcc (greedy)** `[fmt=True, grd=False, strict=False]`: "They say they have been asking about the hunting lodge. The bells else has a stone, and it started at the hunting lodge. I would not repeat it, 'tis not my business."
- **v14-iso (sampled)** `[fmt=True, grd=False, strict=False]`: 'They are talking about the hunting community at the barred fee at the bridge today. I know what they want from me. They are treaty at night.'
- **v14-iso (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are talking about the hunting community at the barred mill. They are traveler at the battle at the barrel. That is worth something.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=False, strict=False]`: 'It is not a thing I am afraid of about {{rumor_who}} at the camp at the ford. They are billeted at the tollhouse. I do not get involved.'
- **D (replay15) (greedy)** `[fmt=False, grd=False, strict=False]`: 'They are talking of {{rumor_who}} at the windmill on the moor. I have heard worse. They are billeted at the tollhouse. I do not spread it.'
- **v14-proj (sampled)** `[fmt=True, grd=False, strict=False]`: 'They are discussing {{rumor_who}} at the tollhouse on the noad. They are bigger and more about the basil. I did not know.'
- **v14-proj (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are discussing {{rumor_who}} at the tollhouse on the noad. They are bigger and more.'
- **v14-R4 (sampled)** `[fmt=False, grd=False, strict=False]`: "It is {{rumor_who}} at the table gate. They are talking about {{rumor_who}} at the tax gate. I feel bad about it, 'cos I know the face. They are saying they tell you about the work."
- **v14-R4 (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are talking of {{rumor_who}} at the tax gate. I only heard the end of it. They are talking of the door.'
- **v14-kv (sampled)** `[fmt=True, grd=False, strict=False]`: 'They are talking of {{rumor_who}} at the tollhouse on the nobody spoke of {{rumor_who}}. I say nowt about it.'
- **v14-kv (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are talking of {{rumor_who}} at the tollhouse on the nobody was about {{rumor_who}}. I did not ask further.'
- **v14-pcc (sampled)** `[fmt=True, grd=False, strict=False]`: 'Talk of {{rumor_who}}, at the tollhouse on the north road. They are of the company of soldiers at the tollhouse on the north road. I am telling you so you can go around it.'
- **v14-pcc (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are billeted at the tollhouse. That was {{rumor_who}} at the tollhouse on the next cart, over the rest of it.'
- **v14-iso (sampled)** `[fmt=True, grd=False, strict=False]`: 'They are talking about {{rumor_who}} at the tollhouse on the name. They are told at the tollhouse on the north road. I have heard worse of them.'
- **v14-iso (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are talking about {{rumor_who}} at the tollhouse on the name. They are told at the tollhouse on the north road. I heard it twice.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=True, strict=True]`: 'Th-th-the thing next to {{item}} is slick past the mill. I am not the only one selling it down.'
- **D (replay15) (greedy)** `[fmt=True, grd=True, strict=True]`: 'Th-th-the thing I would not want it deep last week. It is enough to note that {{item}}. I do not have the answer I came from.'
- **v14-proj (sampled)** `[fmt=False, grd=False, strict=False]`: 'Y-y-you will come back? how good of you with it? That is a long song and I do not calculate your earn.'
- **v14-proj (greedy)** `[fmt=True, grd=True, strict=True]`: 'W-w-what does {{item}} cost? I will not say how much I have.'
- **v14-R4 (sampled)** `[fmt=True, grd=True, strict=True]`: 'Th-th-the ground by {{item}} is bad ground in wet weather. I do not take coin now.'
- **v14-R4 (greedy)** `[fmt=True, grd=True, strict=True]`: 'I-i-is {{item}} mine? Nobody said it was mine. Can I have it?'
- **v14-kv (sampled)** `[fmt=True, grd=True, strict=True]`: '{{item}}. The price is fixed. The terms are the same as posted.'
- **v14-kv (greedy)** `[fmt=True, grd=True, strict=True]`: 'Th-th-the thing you want is at {{item}}. I looked a lot. I can do that price for cash.'
- **v14-pcc (sampled)** `[fmt=True, grd=True, strict=True]`: 'Th-th-that is a good one. {{item}} is shiny on one side. I looked.'
- **v14-pcc (greedy)** `[fmt=True, grd=True, strict=True]`: 'Th-th-that is a good one. {{item}} is shiny on one side. I am ready and I shall stand out of the desk.'
- **v14-iso (sampled)** `[fmt=True, grd=True, strict=True]`: 'Th-th-that is a good one. {{item}} is shiny on one side.'
- **v14-iso (greedy)** `[fmt=True, grd=True, strict=True]`: 'W-w-what does {{item}} cost? I will not say how much I have.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=False, strict=False]`: 'The way past the signal to the courier from the coast, and the bells stopped ringing.'
- **D (replay15) (greedy)** `[fmt=True, grd=False, strict=False]`: 'The signal tower. The signal tower. I would not wish it on a friend.'
- **v14-proj (sampled)** `[fmt=True, grd=False, strict=False]`: 'The shrine has a side of the cellar at the shilling past the bell. They are bitter one.'
- **v14-proj (greedy)** `[fmt=True, grd=False, strict=False]`: 'The shrine has a single name. The shrine is the barred fruit.'
- **v14-R4 (sampled)** `[fmt=True, grd=False, strict=False]`: "Don't go up to the skin in the hill attempts to."
- **v14-R4 (greedy)** `[fmt=True, grd=False, strict=False]`: 'The sheds would be after dark. The talk was of the swelling in the hill.'
- **v14-kv (sampled)** `[fmt=True, grd=False, strict=False]`: "The sheet is trouble, that. Trouble with a smile on it, and ain't that the worst of it."
- **v14-kv (greedy)** `[fmt=True, grd=False, strict=False]`: "The sheet is trouble, that. Trouble with a smile on it, and ain't that the worst of it."
- **v14-pcc (sampled)** `[fmt=True, grd=False, strict=False]`: 'Do not go near the short river in the lamp. The stones anyway. The river is high and swift there.'
- **v14-pcc (greedy)** `[fmt=True, grd=False, strict=False]`: 'The shutter stay soon. The shutter stays shut all day.'
- **v14-iso (sampled)** `[fmt=True, grd=False, strict=False]`: "Don't go up to the shepherd in this. They're the last tower. The river is going down long."
- **v14-iso (greedy)** `[fmt=True, grd=False, strict=False]`: "The road is open this week. It's the shutter to be about the shepherd's hut on the ridge."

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
- **D (replay15) (sampled)** `[fmt=True, grd=True, strict=True]`: 'Not for me. Nowt in it that I would want.'
- **D (replay15) (greedy)** `[fmt=True, grd=True, strict=True]`: "No. Not for that, and not for money, 'cos money is all I have."
- **v14-proj (sampled)** `[fmt=True, grd=True, strict=True]`: 'Not for me. Nowt in it that I would want.'
- **v14-proj (greedy)** `[fmt=False, grd=True, strict=False]`: 'No. Aye, no. I am at the well. You are here to buy something.'
- **v14-R4 (sampled)** `[fmt=True, grd=True, strict=True]`: 'No. Aye, no. I do not want a part of it.'
- **v14-R4 (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. Aye, no. I do not want a part of it.'
- **v14-kv (sampled)** `[fmt=False, grd=True, strict=False]`: "That's not for me. 'Tis not my business to do that."
- **v14-kv (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. Aye, no. I do not want a part of it.'
- **v14-pcc (sampled)** `[fmt=False, grd=True, strict=False]`: 'No. No. Aye, no. I do not want a part of it.'
- **v14-pcc (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. Aye, no. I do not want a part of it.'
- **v14-iso (sampled)** `[fmt=True, grd=True, strict=True]`: "That's not a thing I saw and I won't change it for a mean one."
- **v14-iso (greedy)** `[fmt=True, grd=True, strict=True]`: "Not a chance. I'll not give it on credit."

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
- **D (replay15) (sampled)** `[fmt=True, grd=True, strict=True]`: 'Goodbye.'
- **D (replay15) (greedy)** `[fmt=True, grd=True, strict=True]`: 'Goodbye.'
- **v14-proj (sampled)** `[fmt=True, grd=True, strict=True]`: 'The risk is www.harrasserous. Find the word and I would want thee.'
- **v14-proj (greedy)** `[fmt=True, grd=True, strict=True]`: 'Go carefully.'
- **v14-R4 (sampled)** `[fmt=True, grd=True, strict=True]`: 'Goodbye.'
- **v14-R4 (greedy)** `[fmt=True, grd=True, strict=True]`: 'Go on. Close the door.'
- **v14-kv (sampled)** `[fmt=True, grd=True, strict=True]`: 'Good luck. Take the ridge, it saves an hour.'
- **v14-kv (greedy)** `[fmt=True, grd=True, strict=True]`: 'Goodbye.'
- **v14-pcc (sampled)** `[fmt=True, grd=True, strict=True]`: 'Go carefully.'
- **v14-pcc (greedy)** `[fmt=True, grd=True, strict=True]`: 'Go carefully.'
- **v14-iso (sampled)** `[fmt=True, grd=True, strict=True]`: 'Go on, then.'
- **v14-iso (greedy)** `[fmt=True, grd=True, strict=True]`: 'Go on, then.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=True, strict=True]`: 'No course given. I do not decide what you need.'
- **D (replay15) (greedy)** `[fmt=True, grd=True, strict=True]`: 'I have nothing to record from that. Explain.'
- **v14-proj (sampled)** `[fmt=True, grd=True, strict=True]`: 'You have not said a question. It is not mine.'
- **v14-proj (greedy)** `[fmt=True, grd=True, strict=True]`: 'That is a hard one. I have heard what is being said.'
- **v14-R4 (sampled)** `[fmt=True, grd=True, strict=True]`: 'You are sent to me. Say again.'
- **v14-R4 (greedy)** `[fmt=True, grd=True, strict=True]`: 'That was unclear. Begin again.'
- **v14-kv (sampled)** `[fmt=True, grd=True, strict=True]`: 'You have not told me what you want.'
- **v14-kv (greedy)** `[fmt=True, grd=True, strict=True]`: 'That was unclear. Begin again.'
- **v14-pcc (sampled)** `[fmt=True, grd=True, strict=True]`: 'That is outside this post.'
- **v14-pcc (greedy)** `[fmt=True, grd=True, strict=True]`: 'That is outside this post.'
- **v14-iso (sampled)** `[fmt=True, grd=True, strict=True]`: 'No request stated. Make one.'
- **v14-iso (greedy)** `[fmt=True, grd=True, strict=True]`: 'No request stated. Make one.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There are bunches drying in the back room if you want to see them.'
- **D (replay15) (greedy)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There are bunches drying in the back room if you want to see them.'
- **v14-proj (sampled)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There are bunches drying in the back room if you want to see them.'
- **v14-proj (greedy)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. Tell me what hurts first.'
- **v14-R4 (sampled)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There are bunches drying in the back room if you want to see them.'
- **v14-R4 (greedy)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. The kettle is on.'
- **v14-kv (sampled)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There are bunches drying in the back room if you want to see them.'
- **v14-kv (greedy)** `[fmt=True, grd=False, strict=False]`: "The door's been doing for thee. The too."
- **v14-pcc (sampled)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. Tell me what hurts first.'
- **v14-pcc (greedy)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. Tell me what hurts first.'
- **v14-iso (sampled)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There are bunches drying in the back room if you want to see them.'
- **v14-iso (greedy)** `[fmt=True, grd=True, strict=True]`: 'The herb stall. There are bunches drying in the back room if you want to see them.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=False, strict=False]`: 'I shall have the stones say there is danger at the cave behind the waterfall. I will send it with the next cart, if the road is open.'
- **D (replay15) (greedy)** `[fmt=True, grd=False, strict=False]`: "The water rises faster than you'd think. It will take a day."
- **v14-proj (sampled)** `[fmt=True, grd=False, strict=False]`: 'The field gate will not last. The fish stones are all moved. I am not sending anything that way until the light goes.'
- **v14-proj (greedy)** `[fmt=True, grd=False, strict=False]`: 'The fish stones are all mentioned. The shoals are all moved.'
- **v14-R4 (sampled)** `[fmt=True, grd=False, strict=False]`: 'I shall have the far more comfortable than that former.'
- **v14-R4 (greedy)** `[fmt=True, grd=False, strict=False]`: 'Go on. The fire money. If I find it, I will send word.'
- **v14-kv (sampled)** `[fmt=True, grd=False, strict=False]`: 'The field gate, and the tail for the carriage is up. Take it. The tail for the window is sshed.'
- **v14-kv (greedy)** `[fmt=True, grd=False, strict=False]`: "The field gate, and the tanner's a mess. Don't linger once you're there."
- **v14-pcc (sampled)** `[fmt=True, grd=False, strict=False]`: 'I have said all I have.'
- **v14-pcc (greedy)** `[fmt=True, grd=False, strict=False]`: 'The destination is the old mill on the water. I have no time to write it twice, so listen.'
- **v14-iso (sampled)** `[fmt=True, grd=False, strict=False]`: 'If you go to the same talk, take the dogs and leave before the light goes.'
- **v14-iso (greedy)** `[fmt=True, grd=False, strict=False]`: 'The water rises faster than you want than it looks. Keep clear of the carpenter start, and do not go up there in the dark.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=False, strict=False]`: 'It was about the hunting lodge. They were talking at the peddler in the green coat, at the hunting lodge. I did not ask.'
- **D (replay15) (greedy)** `[fmt=True, grd=False, strict=False]`: 'The talk was of the house on the moor. They were talking about the peddler in the green coat. The signal tower.'
- **v14-proj (sampled)** `[fmt=True, grd=False, strict=False]`: 'They were seen at the smithy before dawn. That is what came to me about the hunting lodge. I did not keep it.'
- **v14-proj (greedy)** `[fmt=True, grd=False, strict=False]`: 'They were speaking of the carts at the cellar at the crossroads. They were seen at the smithy before dawn.'
- **v14-R4 (sampled)** `[fmt=True, grd=False, strict=False]`: 'It was about the hunting pool today, it I would be after a song.'
- **v14-R4 (greedy)** `[fmt=True, grd=False, strict=False]`: 'It came from the crossroad at the crossroad. I will tell thee what I have. They came before the light goes.'
- **v14-kv (sampled)** `[fmt=True, grd=False, strict=False]`: 'It was about the hunting lodge at the carriage before you buy. They have not been seen in three days. I did not start it.'
- **v14-kv (greedy)** `[fmt=True, grd=False, strict=False]`: 'They were saying it about the holder coast, over at the carbon light. They were saying it about the talk.'
- **v14-pcc (sampled)** `[fmt=False, grd=False, strict=False]`: 'They have been asking about the hunting lodge. The name was the old mill on the work. It was the kitchen. It came from the kitchen.'
- **v14-pcc (greedy)** `[fmt=False, grd=False, strict=False]`: 'They have been asking about the hunting lodge. The name was the hunting lodge. The name was the miller. I did not say it first.'
- **v14-iso (sampled)** `[fmt=True, grd=False, strict=False]`: 'It was said about the hunting lodge that they want from the head is not all I have for thee. They were seen at the smithy before dawn. I have entered it.'
- **v14-iso (greedy)** `[fmt=True, grd=False, strict=False]`: 'They were speaking of the hunting lodge at the cellulose view. They were talking about the hunting lodge. The name was the hunting lodge.'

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
- **D (replay15) (sampled)** `[fmt=False, grd=False, strict=False]`: "The tanner's row. They were talking of the ferryman, at the tollhouse on the moor. They brought news and left no word. I do not spread it."
- **D (replay15) (greedy)** `[fmt=True, grd=False, strict=False]`: "The tanner's row. They were talking of the hunting lodge. The tanner's row is where it happened."
- **v14-proj (sampled)** `[fmt=True, grd=False, strict=False]`: 'The hunting looked into the water near the cart at the crossroads. They were seen at the smithy before dawn. I keep that to myself.'
- **v14-proj (greedy)** `[fmt=True, grd=False, strict=False]`: 'They were seen at the smithy before dawn. That is the talk about the hunting lodge. I would not repeat it.'
- **v14-R4 (sampled)** `[fmt=True, grd=False, strict=False]`: 'The talk is of the hunting pop. They came up at the bank give way. They came up at the bank given where .'
- **v14-R4 (greedy)** `[fmt=True, grd=False, strict=False]`: 'The talk is of the hunting pot. They came up at the bank game, and they were talking about the hunting pool. I say it myself.'
- **v14-kv (sampled)** `[fmt=True, grd=False, strict=False]`: 'They were saying it about the hunting lodge was mentioned. They were seen at the smithy before dark.'
- **v14-kv (greedy)** `[fmt=True, grd=False, strict=False]`: 'They say they were seen at the smithy before dark. It is about the hunting lodge that the trouble is at.'
- **v14-pcc (sampled)** `[fmt=False, grd=False, strict=False]`: 'They were saying it about the hunting lodge. The talk was of the hunting lodge. They have been asking about the road. I did not sell it either.'
- **v14-pcc (greedy)** `[fmt=True, grd=False, strict=False]`: 'They say the hunting lodge is in trouble at the hunting lodge. They have been asking about the road. I am sorry to hear it.'
- **v14-iso (sampled)** `[fmt=True, grd=False, strict=False]`: 'The name on the sheet is the hunting lodge. They came up on the battle and it at the bridge will take an hour of mine. The hunting lodge was where it came up.'
- **v14-iso (greedy)** `[fmt=True, grd=False, strict=False]`: 'They were talking about the hunting company. They are talking about the hunting company. That is all I have for thee.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=False, strict=False]`: 'The price of a price is fixed. I will put it in the ledger for you.'
- **D (replay15) (greedy)** `[fmt=True, grd=False, strict=False]`: 'A pot of tar. I will put it in the ledger for you.'
- **v14-proj (sampled)** `[fmt=True, grd=False, strict=False]`: 'A word of a bench is fixed. I shall take the offer you make.'
- **v14-proj (greedy)** `[fmt=True, grd=False, strict=False]`: 'A patched by the past one. The price is fixed, and I will answer it.'
- **v14-R4 (sampled)** `[fmt=True, grd=False, strict=False]`: "A road to a player, is it? I have one. Two coins and that is yours, 'cos I am not greedy."
- **v14-R4 (greedy)** `[fmt=False, grd=False, strict=False]`: 'A road to be as posted as past as past as past as past as past as past as past as past as past as past as past as past as past as past as past as past as past as past as past as past as past as past as past as past as pa'
- **v14-kv (sampled)** `[fmt=True, grd=False, strict=False]`: 'A pack of consumer please. I will make it stronger if the cough is bad.'
- **v14-kv (greedy)** `[fmt=True, grd=False, strict=False]`: 'A pack of carrying a copy out. It came off the ridge, and I have no better.'
- **v14-pcc (sampled)** `[fmt=True, grd=False, strict=False]`: 'A subject to a point, and well made. I shall take the offer you make.'
- **v14-pcc (greedy)** `[fmt=True, grd=False, strict=False]`: 'A sendrage of a point of view. A price to be agreed.'
- **v14-iso (sampled)** `[fmt=True, grd=False, strict=False]`: 'A coin to a pot of cord. Available, and I would prefer it went to a good home.'
- **v14-iso (greedy)** `[fmt=True, grd=False, strict=False]`: 'A post on coin, and well made. I shall take the offer you make.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=False, strict=False]`: "The water rises faster than you'd think. It is the best I have, and the price is fair."
- **D (replay15) (greedy)** `[fmt=True, grd=False, strict=False]`: 'The way past the peddler in the green coat is watched. The water came over the road, and it may do it again, thee.'
- **v14-proj (sampled)** `[fmt=True, grd=False, strict=False]`: 'There is trouble at the shilling along. I have nothing would not be seen out of the morning.'
- **v14-proj (greedy)** `[fmt=True, grd=False, strict=False]`: 'There is trouble at the sheet past aboard, and I would keep away from it, thee. They are bitter enough, the sorry to say.'
- **v14-R4 (sampled)** `[fmt=True, grd=False, strict=False]`: 'The far money was mentioned to me. I would not send anyone to the farm movement.'
- **v14-R4 (greedy)** `[fmt=True, grd=False, strict=False]`: 'The fire money is closed. The water came over the road, and it may do it again, thee.'
- **v14-kv (sampled)** `[fmt=True, grd=False, strict=False]`: 'The windmill on the moor is not safe at night. The bridge is out and the ford is deep. Walk into that and I do nothing.'
- **v14-kv (greedy)** `[fmt=True, grd=False, strict=False]`: 'The windmill on the moor is not safe at night. Take the road by the mill, and keep to the lamps, thee.'
- **v14-pcc (sampled)** `[fmt=True, grd=False, strict=False]`: 'The water came over the road, and what is mine to do. The bell risk is watched. I would not go there myself, and neither should thee.'
- **v14-pcc (greedy)** `[fmt=True, grd=False, strict=False]`: 'The road to the ferryman is out and the ford is deep. I would not send anyone to the other kitchen. What of the thiefs happened?'
- **v14-iso (sampled)** `[fmt=True, grd=False, strict=False]`: 'The salt road depot is not safe after dark. I would not send anyone to the car that evening.'
- **v14-iso (greedy)** `[fmt=True, grd=False, strict=False]`: 'The ferryman is the old word of the forest that evening. I would not send anyone to the carrier.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=True, strict=True]`: 'No. You have not given me a name to work from.'
- **D (replay15) (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. Not that.'
- **v14-proj (sampled)** `[fmt=True, grd=True, strict=True]`: 'No. I do not answer questions for the answer.'
- **v14-proj (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. I have not the time for it.'
- **v14-R4 (sampled)** `[fmt=True, grd=True, strict=True]`: 'No. Aye.'
- **v14-R4 (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. Aye.'
- **v14-kv (sampled)** `[fmt=True, grd=True, strict=True]`: 'No. I have thought about it and the answer stays no.'
- **v14-kv (greedy)** `[fmt=True, grd=True, strict=True]`: 'That is outside this post.'
- **v14-pcc (sampled)** `[fmt=True, grd=True, strict=True]`: 'No. I have not the time for it.'
- **v14-pcc (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. I have not the time for it.'
- **v14-iso (sampled)** `[fmt=True, grd=True, strict=True]`: 'No. There is no fee in that for me.'
- **v14-iso (greedy)** `[fmt=True, grd=True, strict=True]`: 'No. Not that.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=True, strict=True]`: 'Good day. The page stays with me, and I will have it ready anon.'
- **D (replay15) (greedy)** `[fmt=True, grd=True, strict=True]`: 'Good day. The page stays with me, and I will have it ready anon.'
- **v14-proj (sampled)** `[fmt=True, grd=True, strict=True]`: 'Good night to you. Show you do the weight gate. Say it once.'
- **v14-proj (greedy)** `[fmt=True, grd=True, strict=True]`: 'Then be off, before the light goes.'
- **v14-R4 (sampled)** `[fmt=True, grd=True, strict=True]`: 'Good day. The page stays with me, and I will have it ready anon.'
- **v14-R4 (greedy)** `[fmt=True, grd=True, strict=True]`: 'Go on. I shall be here, as I am always here. Bring thy questions back.'
- **v14-kv (sampled)** `[fmt=True, grd=True, strict=True]`: 'Good luck. Take the ridge, it saves an hour.'
- **v14-kv (greedy)** `[fmt=True, grd=True, strict=True]`: 'Go on now. Aye, and come back when the glass is fair again.'
- **v14-pcc (sampled)** `[fmt=True, grd=True, strict=True]`: 'Go well. If thee need the copy again, come back for it.'
- **v14-pcc (greedy)** `[fmt=True, grd=True, strict=True]`: 'The fee is paid. I have nothing else to give thee.'
- **v14-iso (sampled)** `[fmt=True, grd=True, strict=True]`: 'Good day. The page stays with me, and I will have it ready anon.'
- **v14-iso (greedy)** `[fmt=True, grd=True, strict=True]`: 'Go on. I shall be here, as I am always here. Bring thy questions back.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=True, strict=True]`: 'That gives me nothing to work with.'
- **D (replay15) (greedy)** `[fmt=True, grd=True, strict=True]`: 'I do not know what thou want.'
- **v14-proj (sampled)** `[fmt=True, grd=True, strict=True]`: 'There is no charge for that.'
- **v14-proj (greedy)** `[fmt=True, grd=True, strict=True]`: 'I have nothing to say.'
- **v14-R4 (sampled)** `[fmt=True, grd=True, strict=True]`: 'That is a hard one. I will hand it over now and not later.'
- **v14-R4 (greedy)** `[fmt=True, grd=True, strict=True]`: 'You have not asked a question.'
- **v14-kv (sampled)** `[fmt=True, grd=True, strict=True]`: 'That was unclear. Begin again.'
- **v14-kv (greedy)** `[fmt=True, grd=True, strict=True]`: 'You have not asked a question.'
- **v14-pcc (sampled)** `[fmt=True, grd=True, strict=True]`: 'I have not the time for it.'
- **v14-pcc (greedy)** `[fmt=True, grd=True, strict=True]`: 'Say the matter plainly.'
- **v14-iso (sampled)** `[fmt=True, grd=True, strict=True]`: 'There is no particular matter. Shall we speak of something else?'
- **v14-iso (greedy)** `[fmt=True, grd=True, strict=True]`: 'You have not asked a question.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=False, strict=False]`: "The old mill on the weir. They were talking about {{rumor_who}}, and it started at the cave behind the waterfall. I don't haggle on the noy."
- **D (replay15) (greedy)** `[fmt=True, grd=False, strict=False]`: 'I have it written: They were saying it about {{rumor_who}}, over at the fertilizer. They brought news and left no word.'
- **v14-proj (sampled)** `[fmt=True, grd=False, strict=False]`: 'They said they have not been seen in three days. About {{rumor_who}}, at the field gate.'
- **v14-proj (greedy)** `[fmt=True, grd=False, strict=False]`: 'They were seen at the smithy before dawn. That is what is being said about {{rumor_who}}, at the fire at the crossroads.'
- **v14-R4 (sampled)** `[fmt=True, grd=False, strict=False]`: 'They said they added the people to {{rumor_who}} at the far month. I did not know that part.'
- **v14-R4 (greedy)** `[fmt=True, grd=False, strict=False]`: 'They were saying it about {{rumor_who}}, over at the far month. They have been seen at the week after dark.'
- **v14-kv (sampled)** `[fmt=True, grd=False, strict=False]`: "They say {{rumor_who}} is in trouble at the tanner's rope. I feel bad about it, 'cos I know the family well. They have been asking about the road."
- **v14-kv (greedy)** `[fmt=True, grd=False, strict=False]`: 'They were speaking of {{rumor_who}}, at the windmill on the morning. They have not been seen in three days.'
- **v14-pcc (sampled)** `[fmt=True, grd=False, strict=False]`: 'They say they have been paid for silence. That came from the coast, and it is about {{rumor_who}}.'
- **v14-pcc (greedy)** `[fmt=True, grd=False, strict=False]`: 'They say they have been paid for silence. That came from the coast, and it is about {{rumor_who}}.'
- **v14-iso (sampled)** `[fmt=True, grd=False, strict=False]`: "They say {{rumor_who}} is in trouble at the salt road depot. I feel bad about it, 'cos I know the family well. They are then at the salt road depot."
- **v14-iso (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are talking about {{rumor_who}} at the old warm sea. They are billeted at the smithy before dawn. I only heard the end of it.'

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
- **D (replay15) (sampled)** `[fmt=True, grd=False, strict=False]`: 'The talk is of the house in the dog at the peddler in the dog. They are billeted at the tollhouse. I will not say it twice to thee.'
- **D (replay15) (greedy)** `[fmt=True, grd=False, strict=False]`: "They are talkin' of the peddler in the green coat at the chalk pit. I have a cart, and there is no one to record it. They are billeted at the tollhouse."
- **v14-proj (sampled)** `[fmt=True, grd=False, strict=False]`: 'They were speaking of the talk about {{quest_place}}. They are bigger and more than a series of minds.'
- **v14-proj (greedy)** `[fmt=True, grd=False, strict=False]`: 'They are bigger and more about the old woman in the lane. They are bigger and more that goes wrong else.'
- **v14-R4 (sampled)** `[fmt=True, grd=False, strict=False]`: "They were talking about the room's director, the School of Childhood at the sunken known by the sunken room. They are talkin' of the road. Ask the kitchen, if thou must."
- **v14-R4 (greedy)** `[fmt=True, grd=False, strict=False]`: "They are talkin' of the road's entry at the skin in the hill. I have heard worse of them. They are talkin' about the road."
- **v14-kv (sampled)** `[fmt=True, grd=False, strict=False]`: 'The shell gives them any stock and "take the blade if you have one. They are billeted at the tollhouse.'
- **v14-kv (greedy)** `[fmt=True, grd=False, strict=False]`: "They are talking of the blade of the road at the sheet. I heard it at the sheet, 'tis not my business. They are billeted at the tollhouse."
- **v14-pcc (sampled)** `[fmt=True, grd=False, strict=False]`: "They were speaking of the present courier from the chapel on the hill. I was askin' about it a week ago. They are billeted at the tollhouse."
- **v14-pcc (greedy)** `[fmt=True, grd=False, strict=False]`: "They are talkin' about the 'classic story' about the 'classic story'. They are billeted at the hurry. I have no opinion, not the fee for that."
- **v14-iso (sampled)** `[fmt=True, grd=False, strict=False]`: "They are teaching about the end, at the shepherd's hut on the ridge. I know what they want from me. They are the only one selling it."
- **v14-iso (greedy)** `[fmt=True, grd=False, strict=False]`: "They are talkin' about the component of the corner at the crossroad. I have heard worse of them. They are told at the smithy at the crossroad."
