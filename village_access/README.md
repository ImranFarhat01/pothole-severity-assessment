# Which village road should be repaired first?

Tests whether errors of a cheap car camera change the choice of road. **Potholes are simulated** on the real road network of Madhya Pradesh. Their size errors are real: 78 potholes measured by laser and camera (CARD). The rules were written first, in [PLAN.md](PLAN.md).

Need of a road = damage on it x people for whom it is the only way out. The test picks 5 roads in each of 312 blocks, from 18,130 candidate roads, and compares the choice with a perfect measurement in the same model.

## Result

**By our own rule, the camera is not yet good enough to choose the roads.** It needed the same top 5 in at least 80% of picks in all six cases. It got 62% to 78%.

| What goes wrong | Same top 5 (six cases) | Need missed |
|---|---|---|
| Size error only | 91 to 98% | 0 to 1% |
| Size and camera height error | 87 to 91% | 1 to 2% |
| **All camera errors, with missed potholes and false alarms** | **62 to 78%** | **5 to 17%** |
| Other road map, perfect potholes | 27 to 30% | 59 to 60% |
| No camera, people only | 39 to 54% | 23 to 42% |
| No map, damage only | 59 to 64% | 16 to 19% |

Ranges and all cases: `results/ranking_test.json`. The camera missed less need than using people only, in all six cases. That is partly built in, because damage is part of the score.

## What drives it

These checks were chosen after seeing the result (`results/weak_points.json`, four of the six cases).

- **False alarms hurt most** among the detector's errors: without them the same top 5 is 74 to 86%. Finding every pothole gives only 68 to 78%.
- **The map matters more than the camera.** On the 930 roads that the open map covers well, the two maps still share only 29 to 38% of the top 5. Which map is right is not known yet.
- **Counting is almost as good as measuring size:** 83 to 96% with perfect detection. If pothole size differs between roads, measuring is better (91 to 94% against 85 to 89%).
- **Depth changes little here:** one fixed depth for every pothole keeps 93 to 98% of the top 5. This assumes depth does not differ between roads, so it is not proof that depth is useless.

## Limits

- No real pothole positions on these roads were found. How many potholes they have, and how uneven that is, are assumptions, so six cases are shown.
- The sizes come from German roads, with boxes drawn by people and the camera measured from the laser. Our own boxes would be worse.
- Detector rates come from single photos. False alarms are spread evenly along roads.
- People cut off comes from a map that has not been checked against satellite pictures. A pothole counts for everyone the road cuts off, wherever it sits.
- The depth part of the plan waits for the held-out video depth test.

## Run it

```
python village_access/build_roads.py --pmgsy pmgsy-geosadak/data    # optional, rebuilds the road table, see its top lines
python village_access/ranking_test.py    # about 2 minutes
python village_access/weak_points.py     # about 1 minute
python -m pytest tests/test_village_ranking.py
```

## Data credit

`results/candidate_roads.csv` is derived from the PMGSY Rural Connectivity Datasets (Ministry of Rural Development, 2022, Government Open Data License of India) and Overture Maps 2026-12-16 (© OpenStreetMap contributors, Overture Maps Foundation, ODbL). Pothole sizes: CARD, arXiv 2605.05014, CC BY 4.0.
