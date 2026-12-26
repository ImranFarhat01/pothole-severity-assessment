# Retrain and test the pothole detector

This trains a new detector on RDD2022 India and the Indian Roads Dataset, then scores it once on images it has never seen. The last recipe also learns from RDD2022 photos of Japan and Czechia. RDD2022 is by Arya et al., licence CC BY-SA 4.0.

You need Windows with an NVIDIA GPU, Python 3.12 and about 15 GB of free disk space. Run everything in PowerShell from this folder. Keep the laptop plugged in and stop it from sleeping during training.

The second round, with its own rules and new tests, is in [README_SECOND.md](README_SECOND.md).

## Steps

**1. Install (once)**

```powershell
cd pothole_detector_retraining
py -3.12 -m venv .venv-train
.\.venv-train\Scripts\python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv-train\Scripts\python -m pip install -r requirements.txt
.\.venv-train\Scripts\python run.py check
```

The last line should say `GPU ready`.

**2. Prepare the images**

```powershell
.\.venv-train\Scripts\python run.py prepare --data "B:\Semester-VI\EPICS\data (1)\data"
```

This takes roughly 15 to 25 minutes. Your original files are only read, never changed. When it finishes, open these pictures in `results\`:

- `check_labels_rdd.jpg` and `check_labels_ir.jpg`: the green boxes should be on potholes.
- `check_places.jpg`: each A and B pair should show the same place.

The split is fixed in `splits\split_v2_locked.csv`, so `prepare` always gives the same data.

**3. Measure, then train**

```powershell
.\.venv-train\Scripts\python run.py time --model small
.\.venv-train\Scripts\python run.py train --model small
```

`time` takes a few minutes. It prints how long training will take on your laptop and how much GPU memory it uses. The batch size is set for your GPU automatically, including 4 GB ones.

You can stop training at any time with Ctrl+C. Run the same `train` line again and it continues from the last finished epoch.

If you see a "paging file" error, add `--workers 0`. If the GPU runs out of memory, delete `runs\small` and add `--batch 4`.

Then train the comparison model, which uses only RDD2022. The Indian Roads test needs it:

```powershell
.\.venv-train\Scripts\python run.py train --model rdd-only
```

**Use the gentler recipe.** Both first runs nearly forgot their pretrained start: validation mAP50 was below 0.03 in the first three epochs while the training loss rose. The automatic setting picks a learning rate of 0.002 for a single class. In a small check on public photos (finding people in COCO128), that rate dropped mAP50 from 0.32 to 0.17 within four epochs, while 0.0002 held it near 0.51. `gentle` and `rdd-gentle` are the same models as `small` and `rdd-only` with the lower rate. This was changed using validation scores only, before the test was run.

```powershell
.\.venv-train\Scripts\python run.py train --model gentle
.\.venv-train\Scripts\python run.py train --model rdd-gentle
```

**Last improvement: also learn the cracks.** `gentle` was at its best at epoch 32 of 52 while its training loss kept falling, so it needs more varied examples. The RDD2022 India labels also mark cracks, which the other models ignore. `cracks` uses the gentle recipe and learns three classes: pothole (D40), crack (D00, D10) and alligator crack (D20). It also gets all RDD2022 training photos, about 2,200 more. Only potholes are scored, and the best epoch is picked by its pothole score.

```powershell
.\.venv-train\Scripts\python run.py add-cracks --data "B:\Semester-VI\EPICS\data (1)\data"
.\.venv-train\Scripts\python run.py train --model cracks
```

`add-cracks` keeps the locked split, uses the same validation photos and copies no test photo. If `choose` picks `cracks`, train its partner `rdd-cracks` too. Indian Roads has no crack labels, so any cracks in those photos count as background.

The large model is optional: use `--model large` in the same two commands. It is much slower, so check its `time` result first.

To see what limits a trained model, run `diagnose`. It takes a few minutes and never touches the test photos:

```powershell
.\.venv-train\Scripts\python run.py diagnose --model small
```

If small potholes are the weak point, `--model sharp` trains the same network on larger images (960 instead of 640).

**4. Choose, then test**

```powershell
.\.venv-train\Scripts\python run.py choose
.\.venv-train\Scripts\python run.py test
```

`choose` starts from the small model. Each later model replaces the current one only if its validation AP50 is at least 0.03 higher.

`cracks` was meant to be the last model before the test. `gentle` had a validation AP50 of 0.4469, so `cracks` needed at least 0.4769. It did not help: its training log gave a pothole mAP50 of 0.384, against 0.432 for `gentle`.

**One more recipe, `abroad`, with its rule fixed on 24 December 2026 before it was trained and before any test score was seen.** The limit above was reopened once, and the paper should say so. The recipe trains first on pothole photos from Japan and Czechia (RDD2022), then on the same photos as `gentle` with the same settings.

```powershell
.\.venv-train\Scripts\python run.py add-abroad
.\.venv-train\Scripts\python run.py train --model abroad-start
.\.venv-train\Scripts\python run.py train --model abroad
```

`add-abroad` downloads about 280 MB: 1,544 photos with potholes and as many without. It leaves out any photo that looks like a validation, test or Indian Roads photo. `abroad-start` learns from these photos only, and picks its best epoch on a tenth of them. The three `abroad` runs share that start.

- Both recipes are trained three times with different random starts: `gentle`, `gentle-2`, `gentle-3` and `abroad`, `abroad-2`, `abroad-3`.
- `abroad` replaces `gentle` only if its average validation AP50 over the three runs is at least 0.03 higher than the average of the three `gentle` runs. Otherwise `gentle` goes to the test.
- No recipe is tried after this one. Report every recipe: `small`, `large`, `gentle`, `cracks` and `abroad`.
- The test reports the average and range of the three runs of the chosen recipe. The first run is the one the app would use, whichever run scores best.

The validation set has only 153 pothole photos, so trying many more models would pick a lucky one.

`test` works only once. Tuning the model after seeing test results would make the numbers unreliable, so finish all training first. The results are in `results\final_test.md`, with full detail in `final_test.json`.

**5. Explain the Indian Roads result (after the test)**

```powershell
.\.venv-train\Scripts\python run.py check-indian-roads
```

This only looks for the cause of the low Indian Roads score. It changes no model, threshold or test result, and its scores are not results to report. It writes `indian_roads_check.json` and `indian_roads_check.jpg`.

## Results

The test was run once, on 25 December 2026, and is used up. No model or threshold may be changed because of it.

**RDD2022 India test:** 1,541 photos, 306 of them with 658 labelled potholes. The recipe is `gentle`, trained three times. The first run is the one the app would use.

| Measure | Validation, average of 3 | Test, average of 3 (lowest to highest) | Test, first run (95% interval) |
|---|---|---|---|
| AP50 | 0.427 | **0.357** (0.334 to 0.376) | 0.334 (0.284 to 0.401) |
| Precision | 0.568 | 0.463 (0.445 to 0.490) | 0.454 (0.396 to 0.524) |
| Recall | 0.401 | 0.378 (0.363 to 0.391) | 0.382 (0.335 to 0.441) |
| F1 | 0.469 | 0.416 (0.414 to 0.417) | 0.414 (0.367 to 0.470) |
| Pothole photos caught | 0.715 | 0.771 (0.742 to 0.797) | 0.797 (0.737 to 0.847) |
| False alarm rate, photos with no pothole label | 0.047 | 0.061 (0.056 to 0.066) | 0.066 (0.048 to 0.087) |
| Balanced accuracy per photo | 0.834 | 0.855 (0.843 to 0.866) | 0.866 (0.835 to 0.891) |

- **The box scores fell from validation to test.** Average AP50 went from 0.427 to 0.357. Some drop is expected, because the recipe, the best epoch and the threshold were all chosen on validation, which has only 153 pothole photos. Quote the test figures. The per-photo measures did not fall in the same way.
- **The model is better at flagging a photo than at locating each pothole.** It catches about 77% of pothole photos but finds only about 38% of the labelled potholes. For the first run, AP is 0.513 at IoU 0.3, 0.334 at IoU 0.5 and 0.118 averaged over IoU 0.5 to 0.95, so box placement is a large part of the loss.
- **Recall by pothole size, first run:** 0.433 under 0.5% of the photo, 0.324 from 0.5% to 2%, 0.393 over 2%.
- **Old detector on the same photos:** AP50 0.342, recall 0.433, precision 0.339, false alarm rate 0.182. It probably trained on some of these photos, so this is not a fair comparison and does not show that either model is better.

**Indian Roads, a dataset the model never saw:** `rdd-gentle`, trained on RDD2022 only, almost completely failed. The test used 1,898 photos with 1,784 labelled potholes.

| Measure | Result (95% interval) |
|---|---|
| AP50 | 0.019 (0.008 to 0.030) |
| Precision | 0.087 (0.000 to 0.180) |
| Recall | 0.006 (0.000 to 0.011) |
| F1 | 0.011 (0.000 to 0.020) |
| Pothole photos caught | 0.041 (0.018 to 0.056) |
| False alarm rate, photos with no pothole label | 0.085 (0.056 to 0.124) |
| Balanced accuracy per photo | 0.478 (0.455 to 0.495) |

**Most likely cause: the photos and labels are of a different kind. No processing mistake was found.** `check-indian-roads` was run on 25 December 2026, after the test. Its scores explain the failure and are not results.

| Check | AP50 | AP at IoU 0.1 | Pothole photos caught | False alarm rate |
|---|---|---|---|---|
| `rdd-gentle`, all photos, as in the test | 0.019 | 0.152 | 0.041 | 0.085 |
| `rdd-gentle`, black bars cut off | 0.014 | 0.134 | 0.047 | 0.084 |
| `rdd-gentle`, photos shrunk to a third | 0.033 | 0.139 | 0.053 | 0.043 |
| `rdd-gentle`, bars cut off, then shrunk | 0.044 | 0.162 | 0.087 | 0.049 |
| `rdd-gentle`, Indian Roads test part only | 0.007 | 0.100 | 0.026 | 0.083 |
| `gentle`, same test part, trained on Indian Roads | 0.269 | 0.625 | 0.847 | 0.020 |

- **The code and labels work together.** With the same photos, labels and scoring, `gentle` catches 85% of the pothole photos and `rdd-gentle` 3%. This is a sanity check only: that part has near copies in the training photos, so the score is too high.
- **A class mix-up was ruled out separately,** because a model trained on swapped labels would learn the swap and still score well. Class 1 is in 69% of the `PotHoles` files and 1.5% of the bump files, and the label boxes that were viewed sit on damaged road.
- **Pothole size and black bars are not the main cause.** The typical label covers 7.5% of the photo, against 0.8% in the RDD2022 test, but shrinking the photos and cutting off the bars barely helped.
- **What is left is the kind of photo and the kind of label.** In the samples viewed, many pothole photos look down at the surface from close by, and many labels mark loose gravel or worn patches. RDD2022 is taken through a car windscreen. These checks cannot say how much comes from the photos and how much from the labels.
- **Box edges are loose in this dataset.** Even `gentle` goes from 0.625 at IoU 0.1 to 0.269 at IoU 0.5.

In the paper, claim only that the detector was tested on dashcam photos like those in RDD2022, and that a model trained on RDD2022 alone did not carry over to this dataset.

**Every recipe tried, by validation AP50:**

| Recipe | Validation AP50 | Outcome |
|---|---|---|
| `small` | 0.394 | Starting point, learning rate too high |
| `large` | 0.286 (best in its training log) | Stopped at epoch 62, never scored by `choose` |
| `gentle` | 0.447, 0.421, 0.411, average 0.427 | **Chosen** |
| `cracks` | 0.387 | No gain |
| `abroad` | 0.445, 0.404, 0.451, average 0.433 | Below the 0.457 it needed |

The RDD2022-only partners scored 0.388 (`rdd-only`) and 0.387 (`rdd-gentle`).

## How the evaluation is kept fair

| Risk | What is done |
|---|---|
| Test set picked to look good | The rules for the split are in `places.py`. They were fixed before any training and before any test score was seen |
| Same pothole in train and test | Photos of the same place are grouped, and each group goes to one split: 70% train, 10% validation, 20% test for RDD2022. Any training photo that still matches a held-out photo is left out |
| Indian Roads repeats | Its bursts could not be separated cleanly: 28 of 31 `PotHoles` test photos had a neighbouring number in training. That test part is not used. Instead, a model trained only on RDD2022 is tested on Indian Roads as an unseen dataset |
| Threshold tuned on the test set | The model and confidence threshold are chosen on RDD2022 validation images only |
| No pothole-free images | All RDD2022 test images are used, including those with no pothole label, so the false alarm rate is measured |
| Small test set | Every score has a 95% bootstrap interval, resampled by place, because photos of one place are not independent |

## Measures to report

These were fixed on 24 December 2026, after seeing validation scores and before running the test. Report all of them, whatever they turn out to be.

- **Main result, RDD2022 test:** AP50, precision, recall and F1 at IoU 0.5, with 95% intervals.
- **Per photo, RDD2022 test:** share of pothole photos with a detection, false alarm rate on photos with no pothole label, and balanced accuracy. A detection anywhere in the photo counts, so this shows how well photos are flagged for review, not how well potholes are located. Always report it next to the main result.
- **Supporting:** AP at IoU 0.3 and AP50-95, which show how much of the loss comes from box placement, and recall by pothole size.
- **Other dataset:** the same measures on Indian Roads, for the RDD-only model trained with the same recipe as the chosen model.

Do not report plain accuracy on its own. About 80% of the test photos have no pothole label, so a model that never detects anything would score 80%.

## Limits to state in the paper

- RDD2022 does not say that images without a pothole label are free of potholes. Some false alarms may be real, unlabelled potholes. `test_false_alarms_rdd.jpg` shows the strongest ones.
- Places with very many photos always go to training, so the test set has shorter stretches of road.
- Labels are inconsistent. Many labelled potholes are faint worn patches, and some false alarms look like real damage. On the photos it was trained on, the small model reached an AP50 of only 0.57.
- The look-alike check can miss the same place seen from a very different angle.
- Many Indian Roads images are close-ups of the road surface, unlike the dashcam views in RDD2022, so lower scores were expected there. The near total failure and its most likely cause are described under Results.
- Indian Roads labels are noisy. These are left out: `PotHoles` files with no pothole box (about 31%), the `frame` files, which are saved output of another detector with its boxes drawn on, photos where one box covers nearly the whole picture, and 23 ordinary bump and unpaved photos that an automatic check for drawn labels removed by mistake.
- Precision depends on how many images contain potholes. About 20% of the RDD2022 test images do.
- The old detector's training list is lost, so it probably trained on some of the new test images. Its row in the results is likely too high and is not a fair comparison.

## Why there are two splits

Version 1 (`split_v1.csv`) was made from file names. When it met the real images, 46% of the training and validation photos looked like a held-out photo and were dropped, which left 743 pothole images for training. Nine of ten sampled pairs did show the same place. Version 2 therefore groups photos by place before splitting. No model was trained on version 1 and no test score was seen, so the change cannot have favoured any result.

## Files

`labels.py` reads labels, `lookalikes.py` compares two photos, `places.py` groups them and makes the split, `prepare.py` builds the training folder, `abroad.py` fetches the Japanese and Czech photos listed in `splits/abroad.csv`, `cracks.py` builds the one with crack labels, `pothole_trainer.py` picks the best epoch by potholes, `metrics.py` holds every metric, `indian_roads_check.py` looks into the Indian Roads result and `run.py` is the only file you run. `make_split.py` made version 1. Tests: `python -m pytest tests` (needs `pip install pytest`).
