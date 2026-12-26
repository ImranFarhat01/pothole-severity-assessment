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
- At most two recipes: `halves`, and `halves-960` only if `halves` passes. The better one is trained three times, and the average and range are reported.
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
