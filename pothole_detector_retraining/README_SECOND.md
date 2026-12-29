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

## Result of the final test: the new detector is better, but still weak on new Indian photos

Run once on 29 December 2026, averages of three runs with the lowest and highest run in brackets, IoU 0.5.

| RoadAb-India, 1,625 photos, 512 potholes (decides) | Old, whole photos | New |
|---|---|---|
| AP50 | 0.050 (0.042 to 0.056) | **0.109** (0.105 to 0.112) |
| Precision | 0.115 (0.110 to 0.121) | 0.173 (0.160 to 0.189) |
| Recall | 0.146 (0.123 to 0.176) | 0.258 (0.248 to 0.273) |
| F1 | 0.128 (0.122 to 0.139) | 0.206 (0.202 to 0.214) |
| Pothole photos caught | 0.399 (0.317 to 0.503) | 0.547 (0.497 to 0.597) |
| Photos without potholes that got a false alarm | 0.301 (0.241 to 0.338) | 0.275 (0.234 to 0.323) |

The AP50 difference is +0.059, 95% range 0.035 to 0.087. The whole range is above zero, so **the new detector is better by the rule fixed beforehand**.

| Brazil test part, 6,907 photos, 411 potholes (decides nothing) | Old, whole photos | New |
|---|---|---|
| AP50 | 0.116 (0.076 to 0.162) | 0.478 (0.467 to 0.495) |
| Precision | 0.154 (0.123 to 0.205) | 0.239 (0.225 to 0.261) |
| Recall | 0.248 (0.187 to 0.314) | 0.713 (0.679 to 0.735) |
| F1 | 0.187 (0.148 to 0.223) | 0.357 (0.343 to 0.377) |
| Pothole photos caught | 0.417 (0.360 to 0.521) | 0.806 (0.774 to 0.829) |
| Photos without potholes that got a false alarm | 0.063 (0.044 to 0.087) | 0.080 (0.069 to 0.087) |

The AP50 difference there is +0.362, 95% range 0.205 to 0.508.

**The other views agree.** On RoadAb-India the AP50 of old and new is 0.038 and 0.090 with the strict score, 0.065 and 0.139 on all 2,074 photos, and 0.101 and 0.189 with a loose match (IoU 0.1). Against the old detector on halves (0.046) the gain is +0.063, range 0.040 to 0.090.

**What this does and does not show**

- On RoadAb-India about 5 of 6 boxes from the new detector are wrong and it misses 3 of 4 potholes. It is not good enough to use alone on such photos.
- Size matters: recall there is 0.08 for potholes under 0.5% of the photo, 0.19 from 0.5% to 2%, and 0.40 above 2% (old: 0.03, 0.08, 0.27).
- The big gain in Brazil is on the dataset it trained on, and it has slightly more false alarms there.
- On RDD2022 India validation photos the new detector was slightly lower than the old one (0.410 against 0.427), so it is not better on every kind of road.
- `halves` failed before this recipe was added. A report on this work has to say so.
- The test cannot say why the new detector gained: closer look, patches, Brazilian photos and extra Indian photos all changed together.
- Only 79 test photos are labelled as having no damage at all. The new runs raised a false alarm on 11, 11 and 10 of them, the old ones on 12, 18 and 12.

In [final_second.json](final_second.json), which holds every number, ignore the "damage" line under `false_alarms_by_kind`: it also counts photos that do show potholes. No number above uses it. The first scoring run hit a time limit before it wrote or showed anything, so the same code was run again on the same saved boxes.

Per the rules, no more recipes follow. `halves-india`, the first run, is the one the app would use. It learned partly from non-commercial photos (CC BY-NC-SA 4.0), so it is for non-commercial use.

## Counting per km, rules fixed on 29 December 2026 before counting any detector box

The village road test needs false alarms per km and the share of real potholes found, not scores per photo. `count_road.py` counts them from the boxes already saved by the final test. The photo scores above were known when these rules were written, the counts per km were not. Nothing is tuned: every model keeps its threshold and overlap.

- **Drives:** the Brazil test part, highway photos only, each video frame once: 6,628 photos.
- **Each thing once:** nearby photos show the same pothole, so it is counted only in the photo where its lower edge lies between rows 630 and 994 of 1,080, as in the counting strip of the dataset's paper (arXiv 2612.18544). The rows were chosen on human labels alone. Of 382 label pairs that fit the same object in two photos, none was counted twice and 9 were skipped. A long patch can still be counted more than once.
- **Found:** a box overlaps the labelled pothole with IoU of at least 0.1, because a wrong box size is a size error, which the road test handles by itself. IoU 0.5 is reported too.
- **False alarm:** any other box in the strip, across the whole width of the photo.
- **Distance:** the paper says one photo per 5 m. At the survey's 60 to 80 km/h, frame numbers give 3.3 to 5 m, and the movement of objects gives about 3.5 m. So both 5 m and 3.3 m are reported, and the shorter one gives more false alarms per km.
- **Answer:** the average of the three new runs, with a 95% range from resampling recordings. The old detector, photos without a labelled pothole in the strip, and a wider strip (from row 600) are reported beside it.
- **Limits:** these are highways in Brazil, in the same dataset the new detector trained on, so the numbers are probably too kind for Indian village roads. RoadAb-India is not a drive and gives no numbers per km.

### Result: it finds far more real potholes, and raises far more false alarms

Averages of three runs, 95% ranges over 24 recordings, 195 labelled potholes in the strip.

| Main rule, IoU 0.1 | Old, whole photos | New |
|---|---|---|
| Real potholes found | 41% (12 to 56%) | **82%** (62 to 91%) |
| False alarms per km, at 5 m per photo | 4.9 (1.7 to 11.0) | **14.6** (3.2 to 30.5) |
| False alarms per km, at 3.3 m per photo | 7.5 (2.6 to 16.7) | **22.1** (4.9 to 46.3) |
| The same in photos without a real pothole in the strip, 5 m | 4.5 (1.6 to 9.8) | 12.6 (3.0 to 25.7) |

These drives have 5.9 labelled potholes per km at 5 m per photo (8.9 at 3.3 m). So for each real pothole it finds, the new detector raises about 3 false alarms. With IoU 0.5 it finds 78% and raises 14.8 per km. The wider strip gives 80% and 16.2 per km.

**What this means:** the first village road test assumed that false alarms shrink when a road has few potholes, for example 0.44 per km at 1 pothole per km. The measured number is many times higher, so that assumption was too kind. False alarms differ a lot between recordings, so the average alone is not enough for the road test. Every number: [count_road.json](count_road.json).
