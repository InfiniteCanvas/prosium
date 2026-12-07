# Inference Sample Panel — prosium_prose_panel_v1

- **Params:** `n_bytes=200`, `temp=0.68`, `top_p=1.0`, `seed=1337`

## Summary Diversity Stats

| Model | Step | Params | Greedy `distinct-2` / `rep-3` | Sampled `distinct-2` / `rep-3` |
| --- | ---: | ---: | --- | --- |
| **S0-GDN-Hyb** | 15000 | 5,507,728 | `0.543` / `0.917` | `0.879` / `0.167` |
| **E1-Stage0** | 15000 | 14,035,920 | `0.562` / `0.917` | `0.856` / `0.250` |
| **HC4-mHC** | 15000 | 14,128,630 | `0.529` / `1.000` | `0.872` / `0.250` |

## 1. `dialogue_1` (`dialogue`)

**Prompt:**
```text
"You shouldn't have come back here," she said, setting the lantern down on the wet stone. "They're still watching the gate."
"
```

- **S0-GDN-Hyb (sampled):** 'It\'s been a good story to the reader that is concerning the reading problem," she said. "It\'s also a short amount of time for the stone to take a hunt. It\'s because the problem is a very small enough '
- **S0-GDN-Hyb (greedy):** 'I think the stone is a good stone for the stone and the stone is the stone with a stone with a large stone with a color and a stone with an arm of stone with a bathroom and a stone which is a stone wi'
- **E1-Stage0 (sampled):** 'It\'s because the stone is almost always a good place to get the best results from the paper for the wet stone."\n"The problem is that it is too much for the wet stone to be stoned and broken over the s'
- **E1-Stage0 (greedy):** 'I think the gate is a good story for the gate that is still a gate that is a gate that can be seen as a gate that is composed of a gate that is below the gate that can come to the gate that stops the '
- **HC4-mHC (sampled):** 'It\'s a complete tradition," she said. "I\'m sorry that\'s going on."\nIf you are trying to see what is wrong with the case, then the spelling to the reader is very common. Some students will record the a'
- **HC4-mHC (greedy):** "I think the gate is a star that is a star that's a star that can be seen in the star of the star. The star is a star that has a star that sees a star that isn't a star that is star that is an architec"

## 2. `dialogue_2` (`dialogue`)

**Prompt:**
```text
The smith didn't look up from the anvil. "If you want it by morning, it costs twice as much. If you want it sharp, leave it till noon." He spat into the bucket. "
```

- **S0-GDN-Hyb (sampled):** 'All of the flowers are a very different place for me to have a break on the noon with the body so I can all be there in the noon then I can make the flower and any other breakfast. I want to make this'
- **S0-GDN-Hyb (greedy):** 'I want to start the star and the star is a good star."\nThe star is a star that is a star that can be used to star that is star that is the star that is used to star. The star is a strand of star that '
- **E1-Stage0 (sampled):** 'All of the buckets were possible for the bucket. I can leave off the stores of the buckets."\nThe bucket also started with a gold plant. The buckets were holding the ship with a series of ships on the '
- **E1-Stage0 (greedy):** 'I don\'t want to go to the store and the store will be a store for the store." The store was a store for the bucket. The store was the store was stored in the store. The store was completed and the sto'
- **HC4-mHC (sampled):** 'All of the flowers are all suited for it," he said. "The flowers can still be seen as seeds."\nThe flowers were the sunset bones that were planted in a tree for a long time. The seeds were distinct fro'
- **HC4-mHC (greedy):** 'I want to spare the spark and the spark is the spark of the spark." The spark was the spark of a spark of the spirit of the spark of their spark. The spark of the Spark was the sparse spark of the spo'

## 3. `fantasy_entity_1` (`fantasy_entity`)

**Prompt:**
```text
Vaelthorn checked the strap on his pack before stepping onto the bridge. Everyone in the valley knew Vaelthorn never crossed the river without
```

- **S0-GDN-Hyb (sampled):** ' strapping the mountains. The town was at the top of the strap on the strap with the caste of the strap. The forest was also used to stand up a garden and a beautiful strap that was set up in the stra'
- **S0-GDN-Hyb (greedy):** ' the strange strange strands of the strand. The strand was a strand of strand which was a strand which is a strand of a strand which can be seen as a strand of particles and a strand of structure that'
- **E1-Stage0 (sampled):** ' strapping the mountain entry to the strap. He was not allowed to add a mark of the temperature of the entry for the port to watch the strap but had no exception to the destruction of the cross of the'
- **E1-Stage0 (greedy):** ' a strap or a strap on the strap on the river. The strap on the bridge was strapped and the strap on their own was strapped. The strap on this strap was strapped in the strap on a strap on the cross a'
- **HC4-mHC (sampled):** ' strategy of making it a commercial trap to a crowd. Some of the same stepping hats were described as feminine with a problem with the ambiguous value of a painting painting. What caused the distance '
- **HC4-mHC (greedy):** ' a strange strap. The strap was a strap that was a strap of the strap and was a strap on the strap of the river. The strap was the strap of their strap and the strap was then the strap of that strap. '

## 4. `fantasy_entity_2` (`fantasy_entity`)

**Prompt:**
```text
Mirielle opened the ledger to the last page, where Kaelorrow's mark had been scratched out in red ink. "Mirielle," the clerk whispered, "
```

- **S0-GDN-Hyb (sampled):** 'murdered him."\nLearning the environment in the school site for the details of the students served the time to explore the above records. The school state student then said that "all of the students, a'
- **S0-GDN-Hyb (greedy):** 'the story of the last page is the story of the story." The story was a story of the page of the story of this page. The story was the first page of the page that was published in the 19th century. The'
- **E1-Stage0 (sampled):** 'marked the dirt on the streets with hard on the mouth and toes of the skulls."\nAt the beginning, the Kaelorrow disparity was in recent years, which followed the courthouse of Philosopher Elizabeth Ara'
- **E1-Stage0 (greedy):** 'and the last thing that was the same as the scratch is the scratch in the scratch is a strange scratch in the ledge." The scratch is still a strange scratch, and the scratch is not a strange scratch. '
- **HC4-mHC (sampled):** 'marketed a mirror mirror. Mirilling had a place for the late summer to walk there, the last thing they could have had in the form of a big political park." The Latin American Prime Minister for the Pa'
- **HC4-mHC (greedy):** 'and the marine life was still straight to the streets of the country." The marine life of the clergy was a strange stranger to the clergy. The clergy was the first to start the clergy in the clergy an'

## 5. `description_1` (`description`)

**Prompt:**
```text
By dusk the wind had shifted off the marsh, bringing the smell of peat smoke and cold mud across the road. Along the ditch, the reeds
```

- **S0-GDN-Hyb (sampled):** ' were shocked and the mud was slept in the back of the bridge. It was not only the record of the the city, but the boat and hand of the home were the only ones to deal with.\nStarting in the 19th centu'
- **S0-GDN-Hyb (greedy):** ' were still starting to start the smoke and the smoke was still starting. The smoke was also still starting in the smoke and started to start the reed and the smoke and was still still a smoke and the'
- **E1-Stage0 (sampled):** ' were sunk up through the pack on the walls and the road is not closed slowly to the road. The road was roaded into the sea and the smoke was plummeted by the cutting of the smoke and water on the sea'
- **E1-Stage0 (greedy):** " were still stripped of the smoke and the smoke was still stripped. The smoke was then stripped of the road and the smoke could be stripped of the wind. The smoke wasn't stripped of the marsh and the "
- **HC4-mHC (sampled):** ' of the tide were breaking down the river to a start of wind to cut the rest of the road and look at the road to a bomb and can produce a stick of holes over the road.\nThe beating of the road was one '
- **HC4-mHC (greedy):** ' were still still still in the summer and the summer was a strong state of the summer month. The summer was still a strong summer month and the summer months were still a strong problem. The summer mo'

## 6. `description_2` (`description`)

**Prompt:**
```text
Inside the workshop, rows of brass gauges and cracked glass jars lined the crooked shelves. Beneath the counter sat a heavy iron box with
```

- **S0-GDN-Hyb (sampled):** ' the neck of a sound containing a distance of much more complex stands. The second accomplishment of the second accommodation in the United States was a triangular section of the crooked and largely r'
- **S0-GDN-Hyb (greedy):** ' a short strip of shelves and a shelve of the shelves of the shelves. The shelves were shelves of a shelve of a shelve shelve of a sheep and a shelves of a few shelves of a brass of a shelves of the f'
- **E1-Stage0 (sampled):** ' the non-addressed and pointed counter soles of the mixture with the face and warrior grandeur in the crooked cart. The crooked crooked crooked, brass bears, and canned crooked crooked little crooked '
- **E1-Stage0 (greedy):** ' a straight shell of the shell and a shell of the brass glass glass glass. The brass glass grass glass glass, and the shell glass glass glass were also considered a shell glass glass.\nThe brass glass '
- **HC4-mHC (sampled):** ' the pole of bulls and boxes. The doors of the cross started in the last few weeks after the locked chain of burnt glass tourism was abandoned. The crocks can be called a brick pole or bundle. The cro'
- **HC4-mHC (greedy):** ' a straw shape and a straw shape, the box was a straw shape. The box was a box with a shape that was a straw shaping the shape of the box. The box was the box with a strip of box with a stream of box '

## 7. `action_1` (`action`)

**Prompt:**
```text
The shutter slammed back against the wall as boots hit the stairs two at a time. He grabbed the ledger off the desk, blew out the candle, and
```

- **S0-GDN-Hyb (sampled):** ' all the trips were still deep in the right track. When the country was good and disturbed, the stairs were wearing a radio stone and light were all in the stairs. The tracker was like a wall and a ha'
- **S0-GDN-Hyb (greedy):** ' started to slamm the slammed back to the slammed back. The slammed back on the slammed back, and the slammed backs of the slammed backwards and the slammed. The slammed bacteria were still starting t'
- **E1-Stage0 (sampled):** ' all the trips to the wall were all shaken on the hand. The continuing time was to make the progress of the wall well. The wall was pulled out by the stairs and the building was moved out of the conti'
- **E1-Stage0 (greedy):** ' stairs the stairs to the stairs. The stairs were stairs and the stairs were burned and the stairs stairs were completely stairs. The stains were stairs that were stairs and stairs were then stairs an'
- **HC4-mHC (sampled):** ' all the trees faced the catch of the right clamor because it was not the only state of the program he finished his part in the first place when he was the soldier of the other clammed.\nIn the case of'
- **HC4-mHC (greedy):** ' started the start of the start. The start was still a starting point for the start of this start. The starting point was the start of the wall and the start of that start was the starting point. The '

## 8. `interior_1` (`interior`)

**Prompt:**
```text
For three days she had told herself the silence meant nothing—only that the courier had taken the lower road around the flooded ford. Yet
```

- **S0-GDN-Hyb (sampled):** ' in this age she could not keep in the room and the sheer left behind. The sheer route that the battle should take for the battle is no small will. It is not possible that she would not be able to rec'
- **S0-GDN-Hyb (greedy):** ' the flooded flooded flooded, and the flooded floor was still a strong start of the war. The flooded flood was also a strong strange strange strand of flooded flooded. The flooded flowers were also st'
- **E1-Stage0 (sampled):** ', as the lower road, the great death was that it would be left behind. The silence was probably the courier that could not be assigned to the courier. She had to meet the left wing with the great grea'
- **E1-Stage0 (greedy):** ' the ford was a silent silence and the ford was still a silent silencing of the ford which was the first to see the ford which she had been seen as a silent silent silence. The ford was a ford which w'
- **HC4-mHC (sampled):** ', as the lower road, the greater the course of the silver road, the grease was too long to happen. According to the draft report, the greater this portion of the silver is still heated to the silver r'
- **HC4-mHC (greedy):** ' the silence was not the same as the silence was. The silence was the silence of the silence and the silence was a silence that was the silence. The silence was, as the silence the silence was, the si'

## 9. `multichar_1` (`multichar`)

**Prompt:**
```text
Corin leaned against the doorframe while Berta counted the coins on the table. "That's short by four," Berta said flatly. Corin shrugged. "Ask
```

- **S0-GDN-Hyb (sampled):** 'ing the biggest question is what will happen."\nThe principal problem was the law and state of the faithful decision making of the corporate attack in 1886, the minister of the principal decision makin'
- **S0-GDN-Hyb (greedy):** ' your children to see the door and the door will be a good thing."\nThe door was a strong strange strange strand of strand of strand. The door was the door which was a strand of strands and a strand of'
- **E1-Stage0 (sampled):** ' yourself that is the entire battery in the same way that the property is coring the battery." This is not a case that all the batteries are simply burning the batteries for a short time.\nThe Berta ca'
- **E1-Stage0 (greedy):** ' the story of the story of this story."\nThe story of the door was a story of the coring of the story. The story was a story that was a story of a story that had been composed of a story of the world. '
- **HC4-mHC (sampled):** ' yourself that it\'s an easy answer to the instrument to make a complete fire."\nThe complete complete contents are a major decision to follow the strength of the complete complicated completion to prov'
- **HC4-mHC (greedy):** ' the coring station to see the coring standard of the coring statement."\nThe coring stations were able to see the corings of the corings and the corings were seen as a sign of the coring corings. The '

## 10. `fineweb_tech_1` (`fineweb_tech`)

**Prompt:**
```text
When designing a caching layer for a distributed database, engineers must balance read latency against consistency guarantees. A write-through cache
```

- **S0-GDN-Hyb (sampled):** ' will provide the second data on the ability to conduct the data analysis but will conduct a data set to consider whether the data is appropriate for a database or a database.\nDatabase modeling also i'
- **S0-GDN-Hyb (greedy):** ' cache cache can be used to design a cache cache caching system that can be used to connect to a cache cache. The cache cache caches can be used to make a cache cache connected to a cache cache called'
- **E1-Stage0 (sampled):** ' is used to provide a connection between the following points:\n- A portable manner connected to a manner of work that may be used for a specific area of a portable manner.\n- A connected manner that is'
- **E1-Stage0 (greedy):** ' is a complete set of content that is a set of contents that are consistent with the content of the content that a content that can be used to content the content to a content that is content that is '
- **HC4-mHC (sampled):** ' will provide the second data on a cache in a second database, and a cache will enable cache to communicate with the database with a cache second database.\nThe second databasing layer will also contai'
- **HC4-mHC (greedy):** ' is a strong process that can be used to control the data and the data is a complex and complex system. The data is a strong and complex database that can be used, and the database is a strong databas'

## 11. `fineweb_hist_1` (`fineweb_hist`)

**Prompt:**
```text
During the late nineteenth century, the expansion of railway networks transformed regional grain markets by reducing transport costs and
```

- **S0-GDN-Hyb (sampled):** ' preserving the market by reducing costs for the mining and mining industries. The development of the region became discredited by the regional and state governments. The mining project was also extre'
- **S0-GDN-Hyb (greedy):** ' ensuring that the expansion offers a strong and effective way to reduce the expansion of the expansion process. The expansion of expansion of reduced expansion of renewable energy in the United State'
- **E1-Stage0 (sampled):** ' promoting the economic development of the country. The annual difference of railway networK in the early 2000s has increased since the end of 2005. The proportion of the market network is subject to '
- **E1-Stage0 (greedy):** ' reducing the number of products that were produced by the community. The community has been able to provide a sustainable and environmentally friendly society for the purpose of the environment. The '
- **HC4-mHC (sampled):** ' promoting the emergence of railway infrastructure in the region. In the main region, the cost of the railway expansion has increased dramatically in the 19th century, when the transition from railway'
- **HC4-mHC (greedy):** ' reducing the number of people in the United States. The reduction of the reduction in the reduction of reduction in these reductions in the United Stanley Region was a considerable problem in the Uni'

## 12. `fineweb_sci_1` (`fineweb_sci`)

**Prompt:**
```text
Coastal wetlands absorb storm surge energy by slowing incoming waves through dense vegetation and shallow sediment beds. When these marshes are
```

- **S0-GDN-Hyb (sampled):** ' placed in the water source when the water covers the particles that are not recycled or water should be made for the water supply. The tree produces the carbon channel which is common in the soil and'
- **S0-GDN-Hyb (greedy):** ' stored in the surge of the surge energy, the surge energies are stored at the surge energetic storm that can be stored in the water surge energy system. The surge energy is also a surge energy energy'
- **E1-Stage0 (sampled):** ' planted by food production storms it can be found to be recommended for most of the marshes and marshes of the season. In fact, the season is somewhat larger in the wild and is surrounded by some cro'
- **E1-Stage0 (greedy):** ' stored in the surface of the surface they are stored in a strand of storm surge that can be seen as a storm surge in the surface. The surface temperature of the surface is also called a surface tempe'
- **HC4-mHC (sampled):** ' present in a closed southern part of the water source, they can be found on the eastern part of the ground through the south side of the eastern part. In addition, the waters are also produced by the'
- **HC4-mHC (greedy):** ' stored in the surface, the waves are stored and the waves are connected to the surface and the waves can be stored in the waves. The waves are also stored in the container and the waves and the waves'
