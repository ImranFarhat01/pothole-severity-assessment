# Test plan: can a cheap car camera decide which village road to repair first?

Written on 2026-12-26, before the simulation was run or written. Anything changed later goes under "Changes" with a reason.

## What is real and what is simulated
- Real: the road network, villages and people of Madhya Pradesh (government PMGSY data, 2022), and the difference between laser and camera size for 78 measured potholes (CARD, seven German roads).
- Simulated: which road has which potholes. No public pothole positions on these roads were found. Results therefore describe the ranking method, not any real road.

## Score
- Need of a road = damage on the road x people for whom it is the only way out (government map).
- Damage, size only = sum over potholes of width x length.
- Candidates: rural roads of 1 km or more that cut off at least 100 people, in blocks with at least 10 such roads. The job is to pick 5 roads per block.

## Simulated potholes
- Potholes per km on a road: Poisson, with a road-level rate drawn from a gamma distribution. Real rates for these roads are unknown, so all six cases are reported: mean 1, 5 and 20 per km, each uneven (shape 0.5) and more even (shape 2).
- Each pothole is one row drawn from the 78, so its laser size and camera size stay paired.

## Compared
The reference uses laser sizes and every pothole. It is a perfect measurement inside the same model, not the truth on the ground.
1. Size error only.
2. Size error plus a wrong camera height: one factor per road, 10% (assumed). Width and length scale with it.
3. Primary: 2 plus missed potholes and false alarms, from our detector's final test: recall 0.378, precision 0.463. False alarms are spread by road length, not placed on bad roads.
4. As 3 with recall 0.771, an optimistic case (share of pothole photos in which something was found).
5. Wrong map only: laser sizes, people taken from the open map.
Baselines: people only (no camera), damage only (no map), pothole count x people.

## Measures
- Same top 5: share of the reference's five roads per block that are also chosen, averaged over blocks.
- Need missed: 1 minus the reference need of the chosen five over that of the best five.
- 95% ranges: 200 repeats, each redrawing blocks, the seven CARD roads and the potholes.

## Decision rules
- "Good enough to choose roads": in the primary case, same top 5 is at least 0.80 with the lower end of the range at or above 0.75, in all six cases.
- "The camera adds something": need missed is lower than with people only, with the whole range of the difference below zero, in all six cases.
- Anything else is reported as not shown, naming the cases that fail.

## Depth, later
- The same steps with volume (width x length x depth) run once the held-out video depth test has been read, using its errors as they are. If that test fails, the paper says depth is not used.
- Before that, only a "how good must depth be" curve is allowed: random depth errors of 0, 10, 20, 40 and 60%, and one fixed depth for every pothole.

## Known limits
- 78 potholes from German roads, boxes drawn by people, camera measured from the laser (best case).
- Detector rates come from single photos of Indian roads; a video sees a pothole more than once.
- A pothole counts for everyone its road cuts off, wherever it sits on the road.
- The two maps often disagree, and neither has been checked against satellite pictures yet.

## Changes
- 2026-12-26, after the first run: the road table is now built by `build_roads.py`. When a road is listed twice with equal people, the longer line is kept (before, either one could be). This changed 18,123 roads to 18,130 and moved no main number by more than 0.005. Rules and decisions are unchanged.
- 2026-12-26: open-map columns of the road table corrected, see MAP_CHECK_PLAN.md. "Wrong map only" stays at 27 to 30%. Rules and decisions are unchanged.

## Depth step, exact rules

Written on 2026-12-26 after the held-out video depth test passed, before any ranking with its errors was run. Known at this point: its summary numbers, and the earlier curve, where one fixed depth kept 93 to 98% of the top 5. So a small effect of depth is expected.

- Data: `depth_validation/results/video_depth_held_out_potholes.csv`, used as it is: 62 potholes, five roads. The two trial roads stay out.
- Damage = laser width x length x depth. Everything else (roads, people, six cases, 200 repeats, redrawing whole CARD roads) is as above.
- The camera's width and length come from the box formula, as before, not from the video. Depth comes from the video. A pothole without a video depth gets the median of the video depths in that redraw. A video depth of 0 stays 0.
- False alarms get the box size and video depth of a random pothole, so depth does not filter them out. This is the cautious choice.
- Compared:
  1. Depth error only.
  2. All camera errors, with video depth (**primary**).
  3. All camera errors, one fixed depth for every pothole (depth not measured).
  4. As 2, but 60% of false alarms are dropped as flat. The video method gave under 1.5 cm on 12 of 20 boxes without a real dip. Those boxes are not our detector's false alarms, so this is a hopeful case.
- "Good enough to choose roads": the 80% rule above, for the primary, in all six cases.
- "Measuring depth helps": need missed is lower in 2 than in 3, with the whole range of the difference below zero, in all six cases.
- Two repeats of the whole test, reported whatever they show: without the car park road (germany_5_sw), and with each village road taking all its potholes from one CARD road, so depth and size differ between roads.
- It is run once. The result stands.

## Rerun with measured false alarms, exact rules

Written on 2026-12-29, before the measured rates were opened. Only the names of the fields in the file were read.

Why: the first test held precision constant, so roads with few potholes got few false alarms. The detector work has now measured the share of real potholes found and the false alarms per km on continuous drives.

- Data: `count_road.json` from the detector work, entries "new, IoU 0.1, main strip" and "old, IoU 0.1, main strip", used as they are. Fields: `potholes_found`, and `false_per_km` at 5 m and at 3.3 m per photo.
- False alarms are now a rate per km that does not depend on the potholes. Roads differ: each road's rate is drawn from a gamma distribution around the average. Its spread comes from the 95% range over the 24 recordings: sd between recordings = range width / 3.92 x square root of 24, shape = (average / sd) squared, kept between 0.1 and 10. This counts chance as spread too, so it is on the uneven side.
- Each repeat draws the average rate and the share found from their 95% ranges (normal, sd = width / 3.92; the share kept between 0.01 and 1, the rate at 1% of its value or more).
- A false alarm gets the box size of a random pothole. Size, height error, people, roads, the six cases and 200 repeats are as in the first test. Depth is left out, since the depth step showed no help.
- Primary: the new detector. Each result is given at 5 m and at 3.3 m per photo.
- "Good enough to choose roads": the 80% rule above, in all six cases at both distances.
- "The camera adds something": need missed lower than with people only, whole range of the difference below zero, in all six cases at both distances.
- "The new detector is better for this job": need missed lower than with the old detector, whole range of the difference below zero, in all six cases at both distances.
- Run once. The first result stays in the README beside the new one, whichever is better.
- Known limits, stated now: the rates come from Brazilian highways, part of the same dataset the new detector was trained on, so they are probably too kind for Indian village roads. Distance per photo is uncertain. Missed potholes are taken as random, not tied to size.

## Rerun with rates from real village roads, exact rules

Written on 2026-12-31, before any ranking with these rates was run. **Unlike the last rerun, the rates were already known**: about 1.6 false alarms per km (new detector) and 2.0 (old), and 3 or 4 of 26 potholes found (new) and 1 (old). From the earlier checks a failure is expected, because so few potholes are found. The rules therefore copy the last rerun wherever they can.

Why: the last rerun used Brazilian highways. The detectors have now been run on 38.2 km of village roads in Madhya Pradesh (`pothole_detector_retraining/README_VILLAGE.md`).

- Data: `results/village_rates.json`, made by `village_rates.py` from that test's saved boxes and verdicts: false alarms per road (125 roads, 21 blocks) and the 26 marked potholes. It must match the published totals.
- Each repeat takes one of the three training runs of each detector at random, because only one would be used in practice.
- False alarms per km: blocks are redrawn with replacement, and the rate is the redrawn count over the redrawn km.
- Two settings: unclear alarms left out, and unclear alarms counted as wrong. These replace the two photo distances of the last rerun.
- Roads differ: each road's rate is drawn from a gamma distribution around the average. Its shape comes from the 125 road pieces, all three runs together: shape = sum(mean squared) / sum((count - mean) squared - mean), kept between 0.1 and 10. The pieces are only 300 m long, so this is on the uneven side.
- Share of potholes found: the 26 marks are in 15 photos, so they are worth fewer than 26. Effective number = 26 squared / sum(marks per photo squared) = 10.9. Each repeat draws the share from a Beta distribution with share x 10.9 + 0.5 and (1 - share) x 10.9 + 0.5, where share is the average of the three runs. This is wide on purpose, and its average is a little higher than the measured share.
- Everything else is as in the last rerun: a false alarm gets the box size of a random pothole, same size and height errors, people, roads, six cases, 200 repeats, no depth.
- Primary: the new detector. The three decisions are the same, each needed in all six cases in both settings: "good enough to choose roads" (the 80% rule), "the camera adds something" (against people only), "the new detector is better for this job" (against the old).
- Also reported, deciding nothing: the same with false alarms spread almost evenly between roads (shape 10).
- Run once. All earlier results stay in the README beside it.
- Known limits, stated now: one judge (an AI) marked and judged the photos; 17 of the 26 marks are in one block, and the Beta range does not fully cover that; the camera was higher and the picture softer than a phone behind a windscreen; the photographed roads are not a random sample; missed potholes are taken as random, not tied to size or road.
