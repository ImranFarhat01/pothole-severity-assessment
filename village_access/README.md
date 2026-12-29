# Which village road should be repaired first?

Tests whether errors of a cheap car camera change the choice of road. **Potholes are simulated** on the real road network of Madhya Pradesh. Their size errors are real: 78 potholes measured by laser and camera (CARD). The rules were written first, in [PLAN.md](PLAN.md).

Need of a road = damage on it x people for whom it is the only way out. The test picks 5 roads in each of 312 blocks, from 18,130 candidate roads, and compares the choice with a perfect measurement in the same model.

## Result

**By our own rule, the camera is not good enough to choose the roads.** It needed the same top 5 in at least 80% of picks in all six cases. The first test gave 62% to 78%. With false alarms measured on real drives it is much worse: **28% to 66%**, see the rerun below.

First test, with detector rates from single photos:

| What goes wrong | Same top 5 (six cases) | Need missed |
|---|---|---|
| Size error only | 91 to 98% | 0 to 1% |
| Size and camera height error | 87 to 91% | 1 to 2% |
| **All camera errors, with missed potholes and false alarms** | **62 to 78%** | **5 to 17%** |
| Other road map, perfect potholes | 27 to 30% | 59 to 60% |
| No camera, people only | 39 to 54% | 23 to 42% |
| No map, damage only | 59 to 64% | 16 to 19% |

Ranges and all cases: `results/ranking_test.json`. The camera missed less need than using people only, in all six cases. That is partly built in, because damage is part of the score.

## Rerun with false alarms measured on real drives

The first test had no measured false alarms per km. They were later counted on 24 Brazilian highway recordings with 195 potholes (`results/count_road.json`). The rules for this rerun were pushed before those numbers were opened (PLAN.md, last section), and it was run once.

| | First test | Rerun, old detector | Rerun, new detector | People only (rerun) |
|---|---|---|---|---|
| Real potholes found | 38% | 42% | 82% | none |
| False alarms per km | 0.44 to 8.8, tied to potholes | 4.9 or 7.5 | 14.6 or 22.1 | none |
| **Same top 5** | **62 to 78%** | **30 to 69%** | **28 to 66%** | 39 to 54% |
| **Need missed** | **5 to 17%** | **11 to 53%** | **14 to 57%** | 23 to 43% |

The two false alarm rates are for photos 5 m and 3.3 m apart; the distance is not known exactly. The ranges cover both distances and all six cases.

| Rule, needed in all 12 settings | Answer |
|---|---|
| New detector good enough to choose the roads | **No**, fails in all 12 |
| New detector clearly better than using people only | **No**, clear in 3 of 12, all with 20 potholes per km |
| New detector clearly better than the old one for this job | **No**, clear in none |

- **The first test was too kind.** Its finding that the camera beats people only in all six cases does not hold here. With 1 pothole per km and evenly damaged roads, the new detector was clearly worse than people only at 5 m per photo.
- The new detector finds twice as many potholes but raises three times as many false alarms. For choosing roads these about cancel out.
- **The result is uncertain.** The rates come from 24 recordings, so each setting has a wide range: the top 5 match could be as low as 24% or as high as 90%.

Checked afterwards (`results/measured_rates_why.json`), new detector, 5 m per photo, average same top 5:

| False alarms per km | Six cases |
|---|---|
| 14.6 (measured) | 30 to 65% |
| 14.6, spread almost evenly between roads | 46 to 79% |
| 1.5 | 54 to 87% |
| 0.44 | 69 to 90% |
| 0.15 | 78 to 90% |
| 0.015 | 82 to 90% |

So false alarms must fall about 30 times if roads have 5 or more potholes per km, and about 100 times or more if they have only 1. This assumes the detector still finds 82% of potholes, which a stricter detector would not.

## What drives it

These checks belong to the first test.

They were chosen after seeing its result (`results/weak_points.json`, four of the six cases).

- **False alarms hurt most** among the detector's errors: without them the same top 5 is 74 to 86%. Finding every pothole gives only 68 to 78%.
- **The map matters more than the camera.** On the 13,415 roads that the open map covers well, the two maps still share only 29 to 33% of the top 5. Which map is right is not known, see below.
- **Counting is almost as good as measuring size:** 83 to 96% with perfect detection. If pothole size differs between roads, measuring is better (91 to 94% against 85 to 89%).

## Does measuring depth help?

**No, not for choosing roads.** This uses the real errors of the held-out video depth test (62 potholes, 5 roads). Rules: PLAN.md, depth step.

| Case | Same top 5 (six cases) | Need missed |
|---|---|---|
| Depth error only | 93 to 99% | 0 to 0.4% |
| **All camera errors, with video depth** | **60 to 75%** | **7 to 20%** |
| All camera errors, one fixed depth | 61 to 78% | 5 to 18% |
| As the first, 60% of false alarms dropped as flat (hopeful) | 64 to 79% | 5 to 15% |

- The video depth itself is accurate enough. Yet using it misses 1.3 to 1.6 points more need than one fixed depth, in all six cases.
- Checked afterwards (`results/depth_why.json`): a wrong camera height counts once more when depth is multiplied in. With the height known exactly, the difference is no longer clear, but depth still does not help.
- Leaving out the car park road, or letting potholes differ between roads, gives the same answer.
- Depth may still matter for other uses, such as how to repair a pothole or how dangerous it is. This test does not cover them.

## Which road map is right?

Rules first, in [MAP_CHECK_PLAN.md](MAP_CHECK_PLAN.md). Both maps were compared with roads that Microsoft's computer found in satellite photos. That third map is not the truth: it misses roads too.

**The automatic check cannot say which map is better, and none is reliable for single villages.**

| Near 3,000 villages | Government map | Open map |
|---|---|---|
| Its roads that the photos also show | **89%** | 69% |
| Roads in the photos that it has | 51% | **79%** |
| Agreement on "only one way out" (kappa; 1 is perfect, 0 is chance) | 0.38 | 0.28 |

- The government map is correct about the roads it has, but misses about half of the roads in the photos. So it calls too many villages "only one way out": the photos show another way for 51% of the villages where only this map says so.
- The open map has more roads, but fewer of them are seen in the photos. It may partly copy Microsoft's roads, which we can't check.
- **2,834 villages have over 1 km of only-way-out road on all three maps.** This is the safest list we have. Nobody has checked it by eye.

Numbers: `results/map_check.json`.

## Limits

- No real pothole positions on these roads were found. How many potholes they have, and how uneven that is, are assumptions, so six cases are shown.
- The sizes come from German roads, with boxes drawn by people and the camera measured from the laser. Our own boxes would be worse.
- In the first test, detector rates come from single photos and false alarms are tied to the number of potholes, because precision is held constant. That is too kind where potholes are few. The rerun removes this.
- The rerun's rates come from Brazilian highways, from the same dataset as part of the new detector's training. Indian village roads would probably be harder. Nobody has measured the rates there.
- How uneven false alarms are between roads is estimated from the spread between those 24 recordings, and matters a lot (table above). Missed potholes are assumed random, not tied to size.
- The depth step was not rerun with these rates.
- People cut off comes from one map, and no map here is reliable for single villages, see below. A pothole counts for everyone the road cuts off, wherever it sits.

## Run it

```
python village_access/build_roads.py --pmgsy pmgsy-geosadak/data    # optional, rebuilds the road table, see its top lines
python village_access/map_check.py --pmgsy pmgsy-geosadak/data --detected IND.parquet    # see its top lines
python village_access/ranking_test.py    # about 2 minutes
python village_access/weak_points.py     # about 1 minute
python village_access/measured_rates_test.py    # about 2 minutes
python village_access/measured_rates_why.py     # about 1 minute
python village_access/depth_test.py      # about 2 minutes
python village_access/depth_why.py       # about 2 minutes
python -m pytest tests/test_village_ranking.py
```

## Data credit

`results/candidate_roads.csv` is derived from the PMGSY Rural Connectivity Datasets (Ministry of Rural Development, 2022, Government Open Data License of India) and Overture Maps 2026-12-16 (© OpenStreetMap contributors, Overture Maps Foundation, ODbL). Third map: Microsoft Road Detections (ODbL), from the Source Cooperative copy. Pothole sizes: CARD, arXiv 2605.05014, CC BY 4.0.
