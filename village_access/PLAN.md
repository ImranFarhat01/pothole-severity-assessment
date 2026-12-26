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
