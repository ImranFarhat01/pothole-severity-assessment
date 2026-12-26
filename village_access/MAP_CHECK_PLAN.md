# Which road map is right? An automatic check

Written on 2026-12-26, before the third map was opened. Changes go at the end with a reason.

## Question
The government map (PMGSY, 2022) and the open map (Overture 2026: OpenStreetMap and TomTom) often disagree about which villages have only one way out. Which one fits what satellite photos show?

## Third map
Microsoft road detections: roads found by a computer in Bing satellite photos of 2020 to 2022 (ODbL). Microsoft reports connected-road precision 88% and recall 79% overall, with no figure for India.

**It is not the truth.** It misses about one road in five, so "only one way out" on this map alone is weak evidence. A road it does show is stronger evidence.

**It may not be separate from the open map.** People can add Microsoft's detections to OpenStreetMap, and TomTom does not say where its roads come from. So a win for the government map would be convincing. A win for the open map could partly be copying, and will be reported that way.

## Measures, for the 37,579 villages that sit on both maps
1. Roads near villages: points every 100 m on each map's roads within 2 km of 3,000 random villages (seed 1). Share within 30 m of a detected road, for each map. And the reverse: share of detected-road points within 30 m of each map.
2. Shifted baseline for measure 1: the same with the detected roads moved 200 m east and north, to show how much matches by chance.
3. Villages: over 1 km of only-way-out road or not, worked out on the detected roads with the same method as the government map (50 m points joined within 60 m). Kappa of each map against it.
4. Disputed villages (one map says only one way, the other says more): share where the detected roads show another way out.

## Decision rules
- "Fits the photos better": higher kappa in measure 3, with the 95% range of the difference (300 redraws of whole districts) not touching zero, and the same direction in both halves of measure 1. Otherwise: "the automatic check cannot say".
- If both kappas are below 0.4, no map is called reliable for single villages, whichever is ahead.
- Whatever the result, the paper does not call this proof. Only people looking at pictures can say how often any map is right. The hand check stays in the plan, and its size is decided after this, from how sure this check is, not from which map it favours.

## Changes
- 2026-12-26: the first run treated curved open-map roads as straight lines between junctions, so many looked missing. The first run had both halves of measure 1 favouring the government map (0.888 against 0.454, and 0.511 against 0.451). After the fix they point in opposite directions, so by the rules above the answer changed from "government map fits better" to "the automatic check cannot say". The error was found from the odd 0.454, not from the rules.
- The same error was in the open-map columns of `candidate_roads.csv`. They were rebuilt and the ranking test was run again: the "wrong map only" row stays at 27 to 30%, and no decision changed.
- Detected roads are used only within 20 km of a village of the state, to fit in memory.
- Hand check, decided after this: 30 villages from the 2,834 on which all three maps agree, mixed with 10 others so the checker can't guess, done by someone when time allows. It would tell how often that list is right. It replaces the larger check of 119 villages.
