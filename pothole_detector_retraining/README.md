# Retrain and test the pothole detector

This trains a new detector on RDD2022 India and the Indian Roads Dataset, then scores it once on images it has never seen. It uses only those two datasets.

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

Your original files are only read, never changed. When it finishes, open these pictures in `results\`:

- `check_labels_rdd.jpg` and `check_labels_ir.jpg`: the green boxes should be on potholes.
- `check_lookalikes.jpg`: each "dropped" and "matches" pair should show the same place.

If something looks wrong, stop here. It is easy to fix now and hard to fix later.

**3. Measure, then train**

```powershell
.\.venv-train\Scripts\python run.py time --model small
.\.venv-train\Scripts\python run.py train --model small
```

`time` takes a few minutes. It prints how long training will take on your laptop and how much GPU memory it uses. The batch size is set for your GPU automatically, including 4 GB ones.

You can stop training at any time with Ctrl+C. Run the same `train` line again and it continues from the last finished epoch.

If you see a "paging file" error, add `--workers 0`. If the GPU runs out of memory, delete `runs\small` and add `--batch 4`.

The large model is optional: use `--model large` in the same two commands. It is much slower, so check its `time` result first.

**4. Choose, then test**

```powershell
.\.venv-train\Scripts\python run.py choose
.\.venv-train\Scripts\python run.py test
```

`test` works only once. Tuning the model after seeing test results would make the numbers unreliable, so finish all training first. The results are in `results\final_test.md`, with full detail in `final_test.json`.

## How the evaluation is kept fair

| Risk | What is done |
|---|---|
| Test set picked to look good | The split was fixed from file names before any training and is committed in `splits/split_v1.csv`: about 70% train, 10% validation, 20% test |
| Same pothole in train and test | Indian Roads files are bursts of the same spot, so blocks of 25 numbers stay together. Images from both datasets are then compared, and train or validation photos of a place in a held-out set are removed |
| Threshold tuned on the test set | The model and confidence threshold are chosen on RDD2022 validation images only |
| No pothole-free images | All RDD2022 test images are used, including those with no pothole label, so the false alarm rate is measured |
| Small test set | Every score has a 95% bootstrap interval |

## Limits to state in the paper

- RDD2022 does not say that images without a pothole label are free of potholes. Some false alarms may be real, unlabelled potholes. `test_false_alarms_rdd.jpg` shows the strongest ones.
- The look-alike check can miss the same place seen from a very different angle.
- Many Indian Roads images are close-ups, so its scores are reported separately from RDD2022.
- About 31% of the Indian Roads files named `PotHoles` have no pothole box. They are left out of training and testing, because the name and the label disagree.
- Precision depends on how many images contain potholes. About 20% of the RDD2022 test images do.
- The old detector's training list is lost, so it probably trained on some of the new test images. Its row in the results is likely too high and is not a fair comparison.

## Files

`make_split.py` made the split. `labels.py` reads labels, `lookalikes.py` finds photos of the same place, `prepare.py` builds the training folder, `metrics.py` holds every metric and `run.py` is the only file you run. Tests: `python -m pytest tests` (needs `pip install pytest`).
