# Smoother shrinking of big photos

The detector looks at a 640 px copy of each photo. YOLO makes that copy by skipping pixels, which leaves false speckle on big photos. Here a photo is first shrunk to 1,280 px by averaging nearby pixels (`shrink_smoothly`). Nothing is trained.

On RoadAb-India this raised AP50 from 0.062 to 0.109 (2026-12-30). That was found by accident, so it needs a test on other photos.

## Rules, written before any of these photos were searched

- Detector: the app's file (`unified_pothole_pipeline/models/best_pothole_model.pt`) with the app's settings: confidence 0.15, overlap 0.35, boxes under 10 px dropped. Only the shrinking differs. No tuning: 1,280 px stays.
- Photos, two Indian sets of big photos (Kaggle):
  - CMIRD, vehicle camera, 1080p and 4K.
  - DataCluster, phone photos taken on foot. It has no pothole-free photos.
- True potholes: the boxes judged "clearly right" by eye on 2026-12-26 by Claude alone, before this idea existed. Boxes judged unclear count neither as right nor as wrong. Photos with unboxed damage are left out.
- Pothole-free photos: every third CMIRD frame without a pothole label. They were not checked by eye, but both ways see the same photos.
- Main number: the AP50 gain, averaged over the two sets. The 95% range resamples videos (CMIRD) and groups of photos by the same person less than 10 minutes apart (DataCluster).
- **Pass**, only if all three hold:
  1. the whole 95% range of the average gain is above zero;
  2. neither set loses more than 0.02;
  3. the share of pothole-free photos with a false alarm rises by no more than 0.05.
- Also reported, deciding nothing: the labels as published, on all photos; and the same comparison with `gentle`, the first retrained detector.
- `halves-india` is left out, because it was trained on some of these photos.
- Known limit: the app detector's training script names RDD2022, Indian Roads and Bharat Pothole, not these two sets. The photo list itself is lost, so an overlap can't be ruled out fully.
- The result is reported whatever it shows.

## Result, 2026-12-31: did not pass

The average gain is positive, but its range reaches below zero, so rule 1 fails. Rules 2 and 3 hold.

| AP50 gain | Value | 95% range |
|---|---|---|
| Average of the two sets (decides) | +0.036 | -0.027 to 0.070 |
| CMIRD, vehicle camera | +0.030 | 0.001 to 0.056 |
| DataCluster, on foot | +0.041 | -0.081 to 0.108 |

App detector at confidence 0.15:

| | CMIRD now | CMIRD smooth | DataCluster now | DataCluster smooth |
|---|---|---|---|---|
| Photos (with potholes), potholes | 817 (109), 141 | same | 79 (79), 166 | same |
| AP50 | 0.094 | 0.124 | 0.350 | 0.391 |
| Potholes found | 33 (23%) | 44 (31%) | 70 (42%) | 71 (43%) |
| Wrong boxes | 282 | 246 | 109 | 88 |
| Pothole-free photos with a false alarm | 26.0% | 22.2% | none in the set | none in the set |

- The vehicle camera photos alone point to a real gain, but judging by them alone was not the rule.
- DataCluster can't settle it: one shooting session holds 123 of its 166 potholes, and there the smooth way found 47 against 49.
- With the labels as published, on all photos: average gain +0.020, range -0.014 to 0.044. With `gentle`: +0.019, range -0.064 to 0.045. Both point the same way and neither is certain.
- The true boxes are one reviewer's judgement (Claude), and only clear potholes were kept, which favours big and near ones. So use the figures to compare the two ways, not as the detector's accuracy.
- These photos are now used up for this question.
- After the result, the app was switched to the smooth way as a judgement call, not because of a pass: it was better on average on all three photo sets, including RoadAb-India, and raised no extra false alarms. Don't describe it as proven. Photos up to 1,280 px are searched exactly as before.

All numbers: `smooth_test.json`.
