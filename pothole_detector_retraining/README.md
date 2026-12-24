# Retrain and test the pothole detector

This trains a new detector on RDD2022 India and the Indian Roads Dataset, then scores it once on images it has never seen. The last recipe also learns from RDD2022 photos of Japan and Czechia. RDD2022 is by Arya et al., licence CC BY-SA 4.0.

You need Windows with an NVIDIA GPU, Python 3.12 and about 15 GB of free disk space. Run everything in PowerShell from this folder. Keep the laptop plugged in and stop it from sleeping during training.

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
- Many Indian Roads images are close-ups of the road surface, unlike the dashcam views in RDD2022, so expect lower scores there. They show how well the detector carries over to a different kind of photo.
- Indian Roads labels are noisy. These are left out: `PotHoles` files with no pothole box (about 31%), the `frame` files, which are saved output of another detector with its boxes drawn on, photos where one box covers nearly the whole picture, and 23 ordinary bump and unpaved photos that an automatic check for drawn labels removed by mistake.
- Precision depends on how many images contain potholes. About 20% of the RDD2022 test images do.
- The old detector's training list is lost, so it probably trained on some of the new test images. Its row in the results is likely too high and is not a fair comparison.

## Why there are two splits

Version 1 (`split_v1.csv`) was made from file names. When it met the real images, 46% of the training and validation photos looked like a held-out photo and were dropped, which left 743 pothole images for training. Nine of ten sampled pairs did show the same place. Version 2 therefore groups photos by place before splitting. No model was trained on version 1 and no test score was seen, so the change cannot have favoured any result.

## Files

`labels.py` reads labels, `lookalikes.py` compares two photos, `places.py` groups them and makes the split, `prepare.py` builds the training folder, `abroad.py` fetches the Japanese and Czech photos listed in `splits/abroad.csv`, `cracks.py` builds the one with crack labels, `pothole_trainer.py` picks the best epoch by potholes, `metrics.py` holds every metric and `run.py` is the only file you run. `make_split.py` made version 1. Tests: `python -m pytest tests` (needs `pip install pytest`).
