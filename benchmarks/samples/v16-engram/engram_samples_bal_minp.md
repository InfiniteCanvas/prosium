# Inference Sample Panel — prosium_prose_panel_v1

- **Params:** `n_bytes=200`, `temp=0.68`, `top_p=1.0`, `seed=1337`

## Summary Diversity Stats

| Model | Step | Params | Greedy `distinct-2` / `rep-3` | Sampled `distinct-2` / `rep-3` |
| --- | ---: | ---: | --- | --- |
| **S0-GDN-Hyb** | 15000 | 5,507,728 | `0.543` / `0.917` | `0.879` / `0.167` |
| **E1-Stage0** | 15000 | 14,035,920 | `0.562` / `0.917` | `0.856` / `0.250` |
| **E2-Inner** | 15000 | 14,035,920 | `0.556` / `1.000` | `0.853` / `0.250` |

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
- **E2-Inner (sampled):** 'It\'s a complete time when the road that is shifting is really a bad problem," she said. "It\'s a good story and that\'s what it calls "it without an unback."\n"I\'m going to say the road is the gold ship '
- **E2-Inner (greedy):** 'I think the lantern is still still still a little bit of a story that is a good story and it\'s a good time to see the lantern and the lantern of the lantern."\nThe lantern is a strong story that is not'

## 2. `dialogue_2` (`dialogue`)

**Prompt:**
```text
The smith didn't look up from the anvil. "If you want it by morning, it costs twice as much. If you want it sharp, leave it till noon." He spat into the bucket. "
```

- **S0-GDN-Hyb (sampled):** 'All of the flowers are a very different place for me to have a break on the noon with the body so I can all be there in the noon then I can make the flower and any other breakfast. I want to make this'
- **S0-GDN-Hyb (greedy):** 'I want to start the star and the star is a good star."\nThe star is a star that is a star that can be used to star that is star that is the star that is used to star. The star is a strand of star that '
- **E1-Stage0 (sampled):** 'All of the buckets were possible for the bucket. I can leave off the stores of the buckets."\nThe bucket also started with a gold plant. The buckets were holding the ship with a series of ships on the '
- **E1-Stage0 (greedy):** 'I don\'t want to go to the store and the store will be a store for the store." The store was a store for the bucket. The store was the store was stored in the store. The store was completed and the sto'
- **E2-Inner (sampled):** 'All of the buckets you are going to bucket." The small buckets were rounded of the double bucket bucket and the dirt were roughly 45 miles long. The first bucket was displayed and the smallest bucket '
- **E2-Inner (greedy):** 'I don\'t know what the bucket is and what it is to do." The bucket is the bucket of the bucket. The bucket is a bucket of water that is still the bucket. It is a bucket of buckets that are still the bu'

## 3. `fantasy_entity_1` (`fantasy_entity`)

**Prompt:**
```text
Vaelthorn checked the strap on his pack before stepping onto the bridge. Everyone in the valley knew Vaelthorn never crossed the river without
```

- **S0-GDN-Hyb (sampled):** ' strapping the mountains. The town was at the top of the strap on the strap with the caste of the strap. The forest was also used to stand up a garden and a beautiful strap that was set up in the stra'
- **S0-GDN-Hyb (greedy):** ' the strange strange strands of the strand. The strand was a strand of strand which was a strand which is a strand of a strand which can be seen as a strand of particles and a strand of structure that'
- **E1-Stage0 (sampled):** ' strapping the mountain entry to the strap. He was not allowed to add a mark of the temperature of the entry for the port to watch the strap but had no exception to the destruction of the cross of the'
- **E1-Stage0 (greedy):** ' a strap or a strap on the strap on the river. The strap on the bridge was strapped and the strap on their own was strapped. The strap on this strap was strapped in the strap on a strap on the cross a'
- **E2-Inner (sampled):** ' strain on the straight line. The straight ridge arose almost a second time and the temporary straight flow of the straight from the straight straight side of the straight. The straight field of the s'
- **E2-Inner (greedy):** ' the strain of the strain on the strain. The strain was still straight and the strain was not straight and was straight and so the strain was the strain of strain. The strand was straightforward and t'

## 4. `fantasy_entity_2` (`fantasy_entity`)

**Prompt:**
```text
Mirielle opened the ledger to the last page, where Kaelorrow's mark had been scratched out in red ink. "Mirielle," the clerk whispered, "
```

- **S0-GDN-Hyb (sampled):** 'murdered him."\nLearning the environment in the school site for the details of the students served the time to explore the above records. The school state student then said that "all of the students, a'
- **S0-GDN-Hyb (greedy):** 'the story of the last page is the story of the story." The story was a story of the page of the story of this page. The story was the first page of the page that was published in the 19th century. The'
- **E1-Stage0 (sampled):** 'marked the dirt on the streets with hard on the mouth and toes of the skulls."\nAt the beginning, the Kaelorrow disparity was in recent years, which followed the courthouse of Philosopher Elizabeth Ara'
- **E1-Stage0 (greedy):** 'and the last thing that was the same as the scratch is the scratch in the scratch is a strange scratch in the ledge." The scratch is still a strange scratch, and the scratch is not a strange scratch. '
- **E2-Inner (sampled):** 'the piece of land contained in the share of his mothers and careless family to the territory of the Arab Empire." The shorter plan the lady had found a sense of consequently retaining the original cha'
- **E2-Inner (greedy):** 'was a strong part of the community." The command was a strong strike and a strong strong strike. The command was still a striking strike and the command was not a strike. The construction was a striki'

## 5. `description_1` (`description`)

**Prompt:**
```text
By dusk the wind had shifted off the marsh, bringing the smell of peat smoke and cold mud across the road. Along the ditch, the reeds
```

- **S0-GDN-Hyb (sampled):** ' were shocked and the mud was slept in the back of the bridge. It was not only the record of the the city, but the boat and hand of the home were the only ones to deal with.\nStarting in the 19th centu'
- **S0-GDN-Hyb (greedy):** ' were still starting to start the smoke and the smoke was still starting. The smoke was also still starting in the smoke and started to start the reed and the smoke and was still still a smoke and the'
- **E1-Stage0 (sampled):** ' were sunk up through the pack on the walls and the road is not closed slowly to the road. The road was roaded into the sea and the smoke was plummeted by the cutting of the smoke and water on the sea'
- **E1-Stage0 (greedy):** " were still stripped of the smoke and the smoke was still stripped. The smoke was then stripped of the road and the smoke could be stripped of the wind. The smoke wasn't stripped of the marsh and the "
- **E2-Inner (sampled):** ' were surprisingly fertile and few fried wines were removed from the sea.\nThe team also believed the team was the second result of the opening of the team on the reed control tool in the street of the'
- **E2-Inner (greedy):** ' were still striking and the smoke was still strong. The smoke was also a strange and straightforward story that was the story of the smoke and the smoke of the smoke was the smoke of this smoke. The '

## 6. `description_2` (`description`)

**Prompt:**
```text
Inside the workshop, rows of brass gauges and cracked glass jars lined the crooked shelves. Beneath the counter sat a heavy iron box with
```

- **S0-GDN-Hyb (sampled):** ' the neck of a sound containing a distance of much more complex stands. The second accomplishment of the second accommodation in the United States was a triangular section of the crooked and largely r'
- **S0-GDN-Hyb (greedy):** ' a short strip of shelves and a shelve of the shelves of the shelves. The shelves were shelves of a shelve of a shelve shelve of a sheep and a shelves of a few shelves of a brass of a shelves of the f'
- **E1-Stage0 (sampled):** ' the non-addressed and pointed counter soles of the mixture with the face and warrior grandeur in the crooked cart. The crooked crooked crooked, brass bears, and canned crooked crooked little crooked '
- **E1-Stage0 (greedy):** ' a straight shell of the shell and a shell of the brass glass glass glass. The brass glass grass glass glass, and the shell glass glass glass were also considered a shell glass glass.\nThe brass glass '
- **E2-Inner (sampled):** ' the polymer bulbed, converted to some lower than a minute palm.\nThe palm tune was a simple clother consisting of a small palm of white bulbs, or pulp bulbs, which had been completely impacted by the '
- **E2-Inner (greedy):** " a straight box of straight boxes and a straight box. The box was still a straight box, and the box was a straight box that was a straightforward straight box and the box wasn't a straight box.\nThe bo"

## 7. `action_1` (`action`)

**Prompt:**
```text
The shutter slammed back against the wall as boots hit the stairs two at a time. He grabbed the ledger off the desk, blew out the candle, and
```

- **S0-GDN-Hyb (sampled):** ' all the trips were still deep in the right track. When the country was good and disturbed, the stairs were wearing a radio stone and light were all in the stairs. The tracker was like a wall and a ha'
- **S0-GDN-Hyb (greedy):** ' started to slamm the slammed back to the slammed back. The slammed back on the slammed back, and the slammed backs of the slammed backwards and the slammed. The slammed bacteria were still starting t'
- **E1-Stage0 (sampled):** ' all the trips to the wall were all shaken on the hand. The continuing time was to make the progress of the wall well. The wall was pulled out by the stairs and the building was moved out of the conti'
- **E1-Stage0 (greedy):** ' stairs the stairs to the stairs. The stairs were stairs and the stairs were burned and the stairs stairs were completely stairs. The stains were stairs that were stairs and stairs were then stairs an'
- **E2-Inner (sampled):** " all the trips from the stairs back away. The stairs were almost twice the same time as the stairs were burned out. The stairs weren't able to break down on the control tooth. The first reason was tha"
- **E2-Inner (greedy):** ' started the stairs and started to stairs. The stairs were still stairs and the stairs were the stairs and they were still still standing on the stairs. The story was a story of the story of the Stair'

## 8. `interior_1` (`interior`)

**Prompt:**
```text
For three days she had told herself the silence meant nothing—only that the courier had taken the lower road around the flooded ford. Yet
```

- **S0-GDN-Hyb (sampled):** ' in this age she could not keep in the room and the sheer left behind. The sheer route that the battle should take for the battle is no small will. It is not possible that she would not be able to rec'
- **S0-GDN-Hyb (greedy):** ' the flooded flooded flooded, and the flooded floor was still a strong start of the war. The flooded flood was also a strong strange strange strand of flooded flooded. The flooded flowers were also st'
- **E1-Stage0 (sampled):** ', as the lower road, the great death was that it would be left behind. The silence was probably the courier that could not be assigned to the courier. She had to meet the left wing with the great grea'
- **E1-Stage0 (greedy):** ' the ford was a silent silence and the ford was still a silent silencing of the ford which was the first to see the ford which she had been seen as a silent silent silence. The ford was a ford which w'
- **E2-Inner (sampled):** ', as the long term flood was reported to be more important, the longer the silence had been to the silence of the poor, the more silent a long time the silence has been in the west.\nThe foreground roa'
- **E2-Inner (greedy):** ' the silence of the silence was not a consequence of the silent silence of the Silence of the SileNet of the Silence. The Silence of Silence in the Silence of SileNet was a sign of the Silence and the'

## 9. `multichar_1` (`multichar`)

**Prompt:**
```text
Corin leaned against the doorframe while Berta counted the coins on the table. "That's short by four," Berta said flatly. Corin shrugged. "Ask
```

- **S0-GDN-Hyb (sampled):** 'ing the biggest question is what will happen."\nThe principal problem was the law and state of the faithful decision making of the corporate attack in 1886, the minister of the principal decision makin'
- **S0-GDN-Hyb (greedy):** ' your children to see the door and the door will be a good thing."\nThe door was a strong strange strange strand of strand of strand. The door was the door which was a strand of strands and a strand of'
- **E1-Stage0 (sampled):** ' yourself that is the entire battery in the same way that the property is coring the battery." This is not a case that all the batteries are simply burning the batteries for a short time.\nThe Berta ca'
- **E1-Stage0 (greedy):** ' the story of the story of this story."\nThe story of the door was a story of the coring of the story. The story was a story that was a story of a story that had been composed of a story of the world. '
- **E2-Inner (sampled):** ' yourself that is a book that appears as a way of definition and the way it is written in the main article on the writing of the people in the comic sentence. This is the best part of the country in t'
- **E2-Inner (greedy):** ' your child to see the corin and the corin of the corin and corin of the carpet and the corin and shrubs of the corin of this corin are the corin of these corin and corin."\nThe corin of the Corin and '

## 10. `fineweb_tech_1` (`fineweb_tech`)

**Prompt:**
```text
When designing a caching layer for a distributed database, engineers must balance read latency against consistency guarantees. A write-through cache
```

- **S0-GDN-Hyb (sampled):** ' will provide the second data on the ability to conduct the data analysis but will conduct a data set to consider whether the data is appropriate for a database or a database.\nDatabase modeling also i'
- **S0-GDN-Hyb (greedy):** ' cache cache can be used to design a cache cache caching system that can be used to connect to a cache cache. The cache cache caches can be used to make a cache cache connected to a cache cache called'
- **E1-Stage0 (sampled):** ' is used to provide a connection between the following points:\n- A portable manner connected to a manner of work that may be used for a specific area of a portable manner.\n- A connected manner that is'
- **E1-Stage0 (greedy):** ' is a complete set of content that is a set of contents that are consistent with the content of the content that a content that can be used to content the content to a content that is content that is '
- **E2-Inner (sampled):** ' is used to provide a layer of computer games to provide an algorithm to provide a complete and complete computer data.\nSecurity management is a growing experience and is one of the most significant i'
- **E2-Inner (greedy):** ' is a set of three distributions that are considered to be a distribution of distribution. The distribution is a distribution that is a distributed system that is a distribated distribution of the dis'

## 11. `fineweb_hist_1` (`fineweb_hist`)

**Prompt:**
```text
During the late nineteenth century, the expansion of railway networks transformed regional grain markets by reducing transport costs and
```

- **S0-GDN-Hyb (sampled):** ' preserving the market by reducing costs for the mining and mining industries. The development of the region became discredited by the regional and state governments. The mining project was also extre'
- **S0-GDN-Hyb (greedy):** ' ensuring that the expansion offers a strong and effective way to reduce the expansion of the expansion process. The expansion of expansion of reduced expansion of renewable energy in the United State'
- **E1-Stage0 (sampled):** ' promoting the economic development of the country. The annual difference of railway networK in the early 2000s has increased since the end of 2005. The proportion of the market network is subject to '
- **E1-Stage0 (greedy):** ' reducing the number of products that were produced by the community. The community has been able to provide a sustainable and environmentally friendly society for the purpose of the environment. The '
- **E2-Inner (sampled):** ' promoting the promising increase in a number of sites. In the early 19th century, the California State Supreme Court in Paris and the Senate began to deploy a country that would reach a significant n'
- **E2-Inner (greedy):** " reducing the expansion of the country's country and the economic development of the country. The country was also a prominent part of the country and its international control over the country was th"

## 12. `fineweb_sci_1` (`fineweb_sci`)

**Prompt:**
```text
Coastal wetlands absorb storm surge energy by slowing incoming waves through dense vegetation and shallow sediment beds. When these marshes are
```

- **S0-GDN-Hyb (sampled):** ' placed in the water source when the water covers the particles that are not recycled or water should be made for the water supply. The tree produces the carbon channel which is common in the soil and'
- **S0-GDN-Hyb (greedy):** ' stored in the surge of the surge energy, the surge energies are stored at the surge energetic storm that can be stored in the water surge energy system. The surge energy is also a surge energy energy'
- **E1-Stage0 (sampled):** ' planted by food production storms it can be found to be recommended for most of the marshes and marshes of the season. In fact, the season is somewhat larger in the wild and is surrounded by some cro'
- **E1-Stage0 (greedy):** ' stored in the surface of the surface they are stored in a strand of storm surge that can be seen as a storm surge in the surface. The surface temperature of the surface is also called a surface tempe'
- **E2-Inner (sampled):** ' planted in a cold area in the roots of the sea like the rocks and the sea is being treated and stressed by the sea in a way that can be released across a wide range of waters. When the rocks are stri'
- **E2-Inner (greedy):** ' striking and striking and they are still striking and distributed to the surface of the soil, they are still able to strike the surface and store them as they are still the same as the soil and the s'
