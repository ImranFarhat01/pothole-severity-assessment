# Second detector: tiny potholes and repair patches

The first detector (`gentle`, see README.md) misses small potholes and mistakes repair patches for potholes. On Brazilian highway photos kept for training and validation it found 1 of 258 potholes smaller than 0.2% of the photo, and 56 of its 145 wrong boxes were on repair patches. These are findings for planning, not results.

This round changes two things:

- **Closer look:** wide photos are cut into two overlapping squares, so potholes look 1.8 times wider without more graphics memory.
- **Patches:** the model learns "patch" as a second class. RDD2022 has no patch labels, so patches in its photos count as background.

It trains on RDD2022 India (the same training part as before) and on [BR-RoadDefects-GoPro](https://doi.org/10.5281/zenodo.24990106) (De Bel et al., arXiv 2612.18544, CC BY 4.0). Photos from Indian Roads are left out because their licence is unknown.

## Steps

Run one line at a time in Command Prompt, from this folder, after the first round's `prepare`.

```
.\.venv-train\Scripts\python second.py prepare
.\.venv-train\Scripts\python second.py time --model halves
.\.venv-train\Scripts\python second.py train --model halves
.\.venv-train\Scripts\python second.py compare
```

`prepare` downloads only the photos it needs and continues where it stopped if the connection breaks. Ctrl+C stops training, and the same line continues it.

## Rules, fixed on 26 December 2026 before any training of this round

- `compare` uses validation photos only: RDD2022 India (771) and Brazil. The old detector is scored on whole photos and on halves, as the average of its trained runs, so that cutting alone gets no credit.
- **Go on only if** the average of the two AP50 values rises by at least 0.03 over the better old way, and RDD2022 India falls by no more than 0.03.
- One threshold and one box overlap serve both sets.
- At most two recipes: `halves`, and `halves-960` only if `halves` passes. (One more was added later, see the end.) The better one is trained three times, and the average and range are reported.
- The new tests are RoadAb-India 2026 and the Brazilian test part. No new model has seen either. They are used once, for the old and the new detector together. The test code comes only if a recipe passes.
- The first round's test is used up and decides nothing here.

## The Brazilian photos

`splits/second.csv` holds the list, made by `make_second_list.py`. The published validation part has only 64 potholes, so the published training and validation parts were joined and split again by recording. The published split also puts nearly identical photos in training and test. Every photo that looks like a test photo was removed, and so was every training photo that looks like a validation photo. The check can miss the same place seen from a very different angle.

| Part | Photos | With potholes | Potholes | Repair patches | Clean photos |
| --- | --- | --- | --- | --- | --- |
| Train | 1,607 | 261 | 357 | 1,360 | 439 |
| Validation | 700 | 125 | 156 | 419 | 340 |

Of 2,515 picked photos, 180 looked like a test photo and 28 more training photos looked like a validation photo. The download is about 1.4 GB.

Validation has few Brazilian potholes, so its scores are rough. Photos with potholes were all kept, so shares of photos here do not match a real drive.

## Result of `halves`: it failed its rule

Compared on 27 December 2026. These are validation scores, not test results.

| AP50 on validation photos | Old detector, average of 3 runs | `halves`, one run |
|---|---|---|
| RDD2022 India | 0.427 (0.411 to 0.447) | 0.386 |
| Brazil | 0.026 on whole photos, 0.015 on halves | 0.438 |

The average rose by 0.186, but RDD2022 India fell by 0.041 and only 0.03 was allowed. So `halves` does not go on and `halves-960` is not trained. The rule was not changed.

**Likely cause, not proven:** the old detector also learned from the Indian Roads photos, which this round leaves out. The first round's `rdd-gentle`, trained without them, scored 0.387 on the same RDD2022 photos.

## One last recipe: `halves-india`

Added on 27 December 2026, **after** the failure above was seen and before any training of it. This breaks the limit of two recipes, and the paper must say so. It changes two things from `halves`:

- It adds 762 Indian photos with a known licence: 231 with 359 clear potholes and 531 without damage (`splits/india.csv`).
- It starts from the first round's `abroad-start`, which learned from RDD2022 photos of Japan and Czechia only.

**Rules, fixed before training:**

- The limits stay the same: the average AP50 must rise by at least 0.03 over the better old way, and RDD2022 India may fall by no more than 0.03 (so it needs about 0.397).
- It is trained three times, and only the **average of the three** counts. All three are reported.
- This is the last recipe, whatever the result. If it fails, no new detector goes to the new tests.
- The validation photos have now been used for several choices, so their scores are a little too kind. Only the new tests can show a real gain.

```
.\.venv-train\Scripts\python second.py prepare-india
.\.venv-train\Scripts\python second.py train --model halves-india
.\.venv-train\Scripts\python second.py train --model halves-india-2
.\.venv-train\Scripts\python second.py train --model halves-india-3
.\.venv-train\Scripts\python second.py compare
```

| Source (Kaggle) | Photos | Licence |
|---|---|---|
| [RDD2022ES](https://www.kaggle.com/datasets/juusos/rdd2022es) | 43 | CC BY-NC-SA 4.0 |
| [CMIRD](https://www.kaggle.com/datasets/ammanaveen/custom-multitask-indian-road-dataset-cmird) | 109 | CC BY-NC-SA 4.0 |
| [DataCluster](https://www.kaggle.com/datasets/dataclusterlabs/potholes-or-cracks-on-road-image-dataset) | 79 | CC0 |
| [RAD](https://www.kaggle.com/datasets/rohitsuresh15/radroad-anomaly-detection), no damage | 375 | MIT |
| [BharatPotHole](https://www.kaggle.com/datasets/surbhisaswatimohanty/bharatpothole), no damage | 156 | CC BY-SA 4.0 |

Two sources allow non-commercial use only, so treat a detector trained on them the same way. Claude alone judged every added box by eye. Unclear boxes are painted grey, so they are taught neither as pothole nor as good road. Only clear potholes were kept, which favours big and near ones. None of the 762 matched one of the 2,074 RoadAb-India photos, or an RDD2022 validation or test photo, in the check for the same place. That check can miss a place seen from another direction.

## Result of `halves-india`: it passed

Compared on 28 and 29 December 2026. These are validation scores, not test results.

| AP50 on validation photos | Old detector, average of 3 runs | `halves-india`, average of 3 runs (each run) |
|---|---|---|
| RDD2022 India | 0.427 | 0.410 (0.393, 0.398, 0.438) |
| Brazil | 0.026 | 0.443 (0.459, 0.434, 0.437) |

The average rose by 0.200 (0.03 needed). RDD2022 India fell by 0.017 (0.03 allowed). It is not better on those Indian photos. The gain is on Brazilian photos, where it was trained on photos from the same dataset and the old detector was not.

## The final test, rules fixed on 29 December 2026 before any detector saw a test photo

`final_second.py` runs once, on the three old and the three new models together. The weights must match the ones in `second_compare.json`, and each model keeps the threshold and overlap chosen there on validation photos.

- **Main test:** RoadAb-India 2026 (CC BY 4.0, https://zenodo.org/records/21701636), all 1,625 photos with a longer side of at least 800 pixels. 360 of them show 512 potholes.
- **The new detector is better only if** its average AP50 over three runs is higher than the old average, and the whole 95% range of that difference is above zero. The old detector looks at whole photos, its better way on validation. Its score on halves is reported beside it.
- **The 95% range** resamples places, not photos. Photos that match in the same-place check count as one place (`splits/roadab_places.csv`). Brazil resamples its 24 test recordings.
- **Unclear damage:** a box that hits no pothole and lies at least half inside a labelled surface depression or patch failure counts neither way. The strict score, where it is a false alarm, is reported too, and so is the score on all 2,074 photos.
- **Second test:** the Brazilian test part, all 6,907 photos as published, 292 with potholes. It decides nothing. The new detector learned from the same dataset, so this shows how it does on that kind of road, not that it carries over.
- **Also reported:** precision, recall, F1, pothole photos caught, false alarms on photos without potholes, recall by size, and everything again with a loose match (IoU 0.1).
- **If the new detector wins,** the first run, `halves-india`, is the one the app would use, not the best of the three.
- The result is reported whatever it is, and nothing is changed or tried again afterwards.

**Known limits:** the old detector learned from Indian Roads photos, and those were not compared with RoadAb-India, because they are only on the laptop. A shared place would help the old detector, not the new one. None of the added Indian photos matched RoadAb-India. One RDD2022 training photo did, but by eye it shows a different place, so it is a false match. Many RoadAb-India photos were taken on foot with a phone, some at night, so they differ from dashcam photos.

The test runs in the cloud through OpenVINO at full precision. On 40 validation photos it gave the same boxes as the normal code, and `halves-india` got the same Brazil validation AP50 as on the laptop (0.459).
