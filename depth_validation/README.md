# Depth checks against measured roads

Three public datasets with measured road shape are used here. Nothing is trained.

| Dataset | What it tests | Access | Status |
|---|---|---|---|
| [RSRD](https://thu-rsxd.com/rsrd/), China, car camera and laser | Distance and depth | Open, no account, CC BY-NC | Done |
| [Stereo pothole datasets](https://github.com/ruirangerfan/stereo_pothole_datasets), close-up photos | Depth only | Open, MIT | Done |
| [CARD](https://huggingface.co/CARD-Data), Germany, car camera and laser | Distance and depth | Owners approve each request | Done |

## Results

**Distance works when the camera is measured.** RSRD's camera sits 1.09 m high and looks 19 degrees down. Checked at 18,877 road points in 2,793 photos:

| Distance formula | Typical error |
|---|---|
| Our formula with the camera's real height, tilt and focal length | 4.7% |
| Same, with an exact correction for tilt | 1.4% |
| Formula before the focal length was added | 47.8% |
| Our formula with the app's assumed camera | No answer for 71% of points, 194% for the rest |

The app's assumed camera looks straight ahead, so it does not fit a tilted one. Distances and sizes need the real camera height and tilt.

**The depth formula is not better than a plain guess.** The formula was given the true width and length. The guess is the median depth of the other potholes.

| Potholes | Depths | Formula error | Guess error |
|---|---|---|---|
| RSRD, clear potholes (8) | 2.4 to 5.8 cm | 0.94 cm | 0.86 cm |
| RSRD, with broken patches (31) | 2.1 to 5.8 cm | 1.34 cm | 0.46 cm |
| Stereo close-ups (14) | 0.7 to 4.4 cm | 0.35 cm | 0.23 cm |

On RSRD the formula reads about 1 cm too shallow. In the stereo photos, holes of about 8 cm width were anywhere from 0.7 to 4.4 cm deep, so size alone does not give depth.

**Limits.** The groups are small, so the ranges are wide (see the JSON files). RSRD has no pothole labels: the laser found the dips, and they were sorted by eye from the photos by one reviewer before scoring. Only dips of 1.5 cm or more were kept, and holes cut off by the photo's side were left out. The stereo potholes are only about 8 cm wide, and repeated photos were grouped by eye. None of these roads are in India.

## Run it again

The first two need no account. Use Python with `numpy`, `pandas`, `scipy` and `opencv-python-headless`.

```
python depth_validation/download_rsrd.py          # about 4 GB, into data/rsrd
python depth_validation/rsrd_check.py
git clone --depth 1 https://github.com/ruirangerfan/stereo_pothole_datasets      # about 6.5 GB
python depth_validation/stereo_check.py --data-dir stereo_pothole_datasets
```

Results go to `depth_validation/results/`. `rsrd_check.py --find` lists every dip before sorting; `rsrd_reviewed.csv` is the sorted list.

Cite Zhao et al., *A road surface reconstruction dataset for autonomous driving*, Scientific Data 2024 (RSRD), and Fan et al., *Pothole detection based on disparity transformation and road surface modeling*, IEEE T-IP 2019. RSRD must not be used commercially.

# CARD check

Compares this project's distance, size and depth formulas with [CARD](https://huggingface.co/CARD-Data), a public dataset of road photos with laser-scanned road shape. Nothing is trained. Results are for German roads and CARD's camera, not for Indian roads.

## Results

215 photos from seven roads, 78 separate potholes, 1.5 to 7.7 cm deep. The ranges in brackets are 95% ranges over roads.

| Question | Typical error |
|---|---|
| Distance, 4 to 13 m, camera measured | 1.8% (1.4 to 2.3) |
| Road length covered by the box, camera measured | 3.3% |
| Pothole width from the box, camera measured | 14%, about 7 cm (8 to 18%) |
| Pothole length from the box, camera measured | Reads 1.6 times too long (1.5 to 1.7) |
| Distance with the app's old assumed camera | 31.5%, always too short |

| Depth | All 78 | The 52 of 2.5 cm or more |
|---|---|---|
| Our formula, given the true size | 1.19 cm | 1.65 cm |
| Our formula, size from the photo | 1.19 cm | 1.84 cm |
| Plain guess (median of the other roads) | 1.06 cm | 0.60 cm |

- **Distance and width hold up** when the camera is known. Its height and tilt came from the same laser scans, so this is the best case.
- **Length does not.** The equation is right, but labelled boxes are looser than the hole, and at a low angle a few pixels cover a lot of road.
- **The depth formula does not work.** It reads about 1.2 cm too shallow and gives the right IRC:82-2015 depth class for 41% of potholes. The plain guess gets 54%.
- **Size holds a little information about depth** (rank correlation 0.55 for width, 0.64 for length). Refitting the formula on the other roads gives 0.75 cm, but the gain disappears without the car park road, so it is not a result to rely on.

**Limits.** Seven German roads, one car and camera, boxes drawn by CARD and not by our detector. 23 of the 78 potholes are in one car park. The pictures of 24 potholes were checked by eye: all sit on real road damage, but a few of the shallowest are broken surface more than clear holes. Two dips hold water, which can hide some of the depth. Two pairs of holes less than 1 m apart are counted as one each.

### Does the car move more over deeper potholes?

Not in this data. The laser outlines and the car's path show that a wheel went over 20 of the 78 potholes. Those shook the car more than usual for that road and speed: stronger than 77% of ordinary stretches, against 46% for potholes that the wheels missed (p = 0.004). So the movement shows that a pothole was hit. It does not show how deep it was: deeper potholes did not shake the car more (rank correlation -0.43, or -0.22 without the car park, neither clear at the usual 5% level).

This does not prove that vibration can never grade potholes. Only 20 were hit, mostly 2 to 4 cm deep, and the positions are smoothed to about 10 Hz, so the sharp hit at the wheel is lost. The assumed tyre path is 0.68 to 0.95 m from the car's centre line. `card_motion_check.py` repeats this from the downloaded settings files.

`card_summary.py` repeats the ranges and follow-up questions from the saved tables, without any CARD files.

## Steps on Windows

You need about 3 GB of free disk space. Run everything in PowerShell, in the project folder.

1. Make a free account at https://huggingface.co/join.
2. While logged in, open https://huggingface.co/datasets/CARD-Data/CARD-Germany-Batch1 and accept the terms.
3. Install what the scripts need:
   ```powershell
   py -3.12 -m venv card_venv
   .\card_venv\Scripts\python.exe -m pip install -r depth_validation\requirements.txt
   ```
4. Log in. This opens your browser. Never share a token or put it in a file here.
   ```powershell
   .\card_venv\Scripts\hf.exe auth login
   ```
5. Try one road first (at most about 0.3 GB), then check it:
   ```powershell
   .\card_venv\Scripts\python.exe depth_validation\download_card.py --one-road
   .\card_venv\Scripts\python.exe depth_validation\evaluate_formulas.py
   ```
6. Open a few pictures in `data\card\check_pictures`. Green boxes are real dips with their depth, red boxes were rejected with the reason. The boxes should sit on the potholes.
7. If they do, get all seven roads (about 2 GB) and check again:
   ```powershell
   .\card_venv\Scripts\python.exe depth_validation\download_card.py
   .\card_venv\Scripts\python.exe depth_validation\evaluate_formulas.py
   ```

If a download stops, run the same command again. Finished files are skipped. Add `--plan` to see the size first.

## What it reports

Results go to `depth_validation/results/`: `card_formula_check.json` (summary), `card_potholes.csv` and `card_boxes.csv`.

- **Distance:** the formula with the assumed camera setup, and with CARD's real camera height, horizon and focal length. The second one tests the equation itself.
- **Width and length:** the formula against the laser. Length is checked twice. "Box length" compares it with the stretch of road the box really covers, which tests the equation. "Hole length" compares it with the hole itself, which also includes how loosely the box was drawn.
- **Depth:** the formula against the laser, next to a plain guess (the median depth on the other roads). The formula is only useful if it beats that guess.

## How a pothole is measured

- A flat plane is fitted to the road around each box. Depth is measured below that plane, averaged over 4 cm cells to reduce laser noise.
- The hole starts where the surface is 0.7 cm or more below the road.
- Boxes without a dip of 1.5 cm, or without flat road around them, are not scored. An earlier project found that most CARD pothole boxes are grass strips or 1 cm patches.
- Repeated views of one pothole are counted once, using the car's recorded position. Photos without a position are left out, because their potholes cannot be told apart.
- Photos are at least 1 m of driving apart, so a waiting car counts as one view. This rule was added after the first trial showed the problem.
- The 95% ranges resample whole roads, because potholes on one road are alike.

Except for that 1 m rule, these limits were chosen before seeing any CARD result. If you change one after seeing results, say so in the paper.

## Credit

CARD's German part is CC BY 4.0: cite [the paper](https://arxiv.org/abs/2605.05014) and state any changes. The seven roads and the file formats follow [dashcam-pothole3d](https://github.com/ArunarkSingh/dashcam-pothole3d).

## Saving real potholes for the app

`python depth_validation/export_surfaces.py` turns the CARD laser scans into the 3D potholes shown in the app. It keeps the three deepest potholes per road that the laser covered well. The saved file holds 19 potholes from the seven roads.

# Depth from several photos

One photo cannot show depth. Several photos taken as the car moves can, because a deeper spot shifts differently between them. `video_depth.py` measures that shift. Nothing is trained, and the laser is never used in the measurement, only to score it.

1. Features matched between photos give the camera's motion. Things that never move, like the car's bonnet, are left out.
2. The matched road points give the road plane. The camera's height above the road, one number for the car, sets the scale.
3. The flat road around the pothole is lined up exactly in all photos.
4. Every spot of road is tried at many heights, and the height at which the photos agree is kept. Neighbouring spots are asked to agree too, so lone wrong matches lose.
5. The dip is measured against the flat road around it.

## Result on the five held-out roads

Run once on 26 December 2026, with the method, settings and pass rule frozen beforehand in commit `119fa9a`. **It passed the rule.** 62 potholes, 1.5 to 7.7 cm deep:

| | Video depth | Plain guess, same potholes |
|---|---|---|
| Potholes answered | 51 of 62 (82%) | |
| Median error | **0.52 cm** (95% range over roads 0.43 to 0.64) | 1.00 cm |
| Difference from the guess, 95% range | -0.77 to -0.07 cm | |
| Within 1 cm | 82% | 51% |
| Median error, 2.5 cm or deeper (37 of 42 answered) | 0.55 cm | 0.67 cm |
| Rank correlation with the laser | 0.80 | none |

**What it does not show**

- **Big mistakes happen.** 7 of the 51 were off by more than 1.2 cm, not counting one shallow dip read as flat. The worst read 10.0 cm instead of 3.3 cm, in a hole that seems to hold water. The pictures show the usual cause: dark or plain road, where a spot matches equally well at a wrong height.
- **It cannot tell a hole from a flat patch.** Of 20 boxes where the laser saw the road and found no real dip, 8 were given 1.5 cm or more. So it measures potholes that are already known, and should not be used to find them.
- **The gain over the guess leans on one road.** For deeper potholes alone it is not certain (range -0.24 to +0.24 cm). A check made after the result says the same without the car park road: 0.54 against 0.75 cm, range -0.46 to +0.17 cm.
- **Size is weaker than depth.** Width is off by 22% and length by 35% in the median, both mostly too small.
- Speed made no clear difference: median error 0.51 cm below 12 km/h (17 potholes), 0.62 from 12 to 35 (24) and 0.36 above (10). These groups are small and on different roads.

Every pothole, including those without an answer, is in `results/video_depth_held_out_potholes.csv`. These five roads are now used. Any later change to the method needs new roads for a fair test.

## How it was adjusted

The method was adjusted on two of the seven roads (`germany_day2_7` and `germany_13`). Their final trial answered 14 of 16 potholes with a median error of 0.23 cm (plain guess 1.04 cm), and 0 of 2 boxes without a real dip were called a pothole. Those numbers are too good to quote as accuracy, because the method was fitted to these roads.

What the first trial on those two roads (26 December 2026) changed: the bonnet is ignored, short steps are joined to reach photos further apart, step 3 and the agreement between neighbours were added, at least two other photos are required, and the box's outer 12% is left out when looking for the deepest part.

## Test on CARD

`download_card.py` kept photos that are sometimes 3 to 6 m apart, which a real video is not. `download_card_video.py` adds the photos in between. It needs the same login as before.

```powershell
.\card_venv\Scripts\python.exe depth_validation\download_card_video.py --trial      # about 0.1 GB
.\card_venv\Scripts\python.exe depth_validation\video_depth_check.py               # two roads, to find problems
.\card_venv\Scripts\python.exe depth_validation\download_card_video.py              # the other roads, about 0.3 GB
.\card_venv\Scripts\python.exe depth_validation\video_depth_check.py --held-out    # the other five, once, at the end
```

- **Rule fixed in advance:** on the five held-out roads, the method must answer at least half of the potholes and beat the plain guess on them, with the whole 95% range of the difference below zero. Otherwise it is reported as not working.
- The held-out result is reported whatever it is: the error next to the plain guess, the share of potholes without an answer, and the false alarms. Error by speed and the error in width and length are extra results, without a pass rule.
- It also counts how often a dip of 1.5 cm or more is reported where the laser saw the road and found none.
- A first version also used CARD's recorded car positions. They were less exact than the motion found in the photos, so that version was dropped.

**Limits.** The camera height is 1.82 m for every road, the middle value of CARD's laser scans, standing in for a tape measure. An error in it changes the depth by the same percentage. The pothole boxes are CARD's own, not our detector's. CARD's camera is large, sharp and exposes the whole photo at once. Phone video is compressed and records line by line, so a good result here would not prove that phone video works.

**Credit.** The idea of testing heights on the road plane follows [dashcam-pothole3d](https://github.com/ArunarkSingh/dashcam-pothole3d), which reports a median error of 0.42 cm on 40 CARD potholes. This is a separate implementation, and depth from video is not a new idea of this project. Step 4 uses semi-global matching (Hirschmüller, 2008).

## Version 2: "not sure" instead of a wrong depth

Version 2 is kept here as a record. It was replaced by version 3 below; its code is in commit 3b52eaa.

Version 1 was sometimes far off without any sign of it. Version 2 gives the same depth or no answer. It refuses when

- the depth changes by more than 1.8 cm when the photos are compared in smaller or larger patches, or
- the deep part of the hole covers less than 250 square centimetres.

Wrong matches are mostly narrow spikes that fail one of these. Real holes of about 16 cm or less across are refused as well.

**How it was chosen.** About a dozen warning signs were compared on all seven old roads, such as leaving out one photo, how well the photos match and how steep the hole is. When the limits were picked on six roads and tried on the seventh, for each road in turn, the kept answers were off by more than 1.2 cm for 3 of 50 potholes (version 1: 9 of 65), and 3 of 14 answered boxes without a real dip were called a pothole (version 1: 8 of 22). The two signs themselves were picked with all seven roads in view, so these numbers are too good to quote as accuracy. The price is that many correct answers are refused too.

**Test on RSRD.** The rule was fixed before any of its photos were measured. RSRD's camera looks 19 degrees down, so its photos are first turned to a level view, which is exact and needs no depth. That step was set up on RSRD photos away from the scored dips. A first run was invalid: the boxes lay beside the dips, because the two photo sizes in RSRD are cut out differently. The position was corrected to the calibration of the dataset and the set was run again, without any change to the method, its limits or the rule. The invalid run is kept in `results/version2_rsrd_views_invalid.csv`.

### Result on RSRD (run once with correct boxes, 26 December 2026)

31 dips, 2.1 to 5.8 cm deep and mostly 15 to 35 cm across. No boxes without a real dip are in this set.

| | Version 1 | Version 2 |
|---|---|---|
| Answered | 15 of 31 | 4 of 31 |
| Off by more than 1.2 cm | 2 of 15 | 1 of 4 |
| Median error | 0.57 cm | 0.82 cm |
| Plain guess on the same dips | 0.63 cm | 0.17 cm |

- **Version 2 did not hold up here.** It refused 11 of version 1's 15 answers, and 10 of those 11 were fine. Its limit on the size of the deep part, chosen on the larger German potholes, rejects small holes whether the depth is right or not.
- **Version 1 worked with another car, camera and country**, with a typical error close to that on the held-out German roads. It read too shallow (by 0.57 cm in the middle case), and it is not shown to beat the plain guess (95% range of the difference -0.49 to +0.42), because these dips are all of similar depth.
- The planned second half of the test, on 16 new CARD roads, was not run. Version 2 was dropped and those roads were kept for version 3.

## Version 3: a limit that is fair to small holes

Version 3 (`measure_or_refuse` in `video_depth.py`) also gives version 1's depth or no answer. It refuses when

- the depth changes by more than 1.8 cm when the photos are compared in smaller or larger patches, or
- the deep part fills less than 5% of the pothole box (version 2 asked for a fixed 250 square centimetres).

It was chosen on the seven old CARD roads and RSRD together, so RSRD is no longer a test for it. On those roads it keeps all 15 RSRD answers. Over both sets, 82 of version 1's 102 answers are kept, and 8 of those are wrong (version 1: 19). "Wrong" means more than 1.2 cm off, or a box without a real dip read as 1.5 cm or more. These numbers are too good to quote as accuracy, because the limits were fitted to these roads.

**Final test, run once on 2026-12-26 (commit ca9355d): CONFIRMED.** `refusal_test.py` holds the 16 unused CARD roads, the limits and the pass rule in its first lines, fixed before any of those photos were measured. The survey had counted about 33 labelled places on these roads. The laser found a real dip of 1.5 cm or more at 20 of them, on 9 roads, and only those count as potholes.

| | Version 1 | Version 3 |
|---|---|---|
| Potholes answered, of 20 | 16 | 12 |
| Off by more than 1.2 cm | 4 | 2 |
| Median error | 0.39 cm | 0.41 cm |
| Plain guess on the same potholes | 1.53 cm | 1.58 cm |
| Largest error | 5.6 cm | 1.7 cm |
| Boxes without a real dip called 1.5 cm or more | 14 of 34 answered | 1 of 18 answered |

**The same spot was counted several times.** A box without a real dip counts once per photo in this test, a weakness in the rule that was noticed only after the run. `refusal_spots.py` joins such boxes when they could be the same spot, and applies the same rule again. It was written after the result was known, so it is a check and not a second test.

| | Version 1 wrong | Version 3 wrong | Refused answers wrong | Kept answers wrong | p |
|---|---|---|---|---|---|
| As the test was run | 18 of 50 | 3 of 30 | 15 of 20 | 3 of 30 | below 0.001 |
| Spots joined within 6.5 m (the most that is possible for one spot in one pass) | 8 of 27 | 2 of 18 | 6 of 9 | 2 of 18 | 0.006 |
| Spots joined within 20 m | 6 of 21 | 2 of 15 | 4 of 6 | 2 of 15 | 0.03 |
| Real potholes only | 4 of 16 | 2 of 12 | 2 of 4 | 2 of 12 | 0.25 |

What this does and does not show:

- **"Not sure" does point at wrong answers**, also when no spot is counted twice. Most of that comes from false holes: after joining, 4 of version 1's 11 answered spots without a real dip were called a pothole, and 0 of version 3's 6. Six spots are too few to say that it never happens, so version 3 is still no pothole detector.
- **A gain on real potholes alone is not shown.** Two of the four refused potholes were wrong and two were fine, which could be chance. The typical error is not smaller either; version 3 only answers less often.
- **It is not certain that either version beats the plain guess here.** The 95% ranges of the difference are -1.37 to +0.21 cm (version 1) and -1.57 to +0.13 cm (version 3).
- Every refusal that caught a wrong answer was in batch 1, on the same car as the older roads. Batch 3 had only one refusal, and that answer was fine.
- Same limits as before: CARD's own boxes, a camera height taken from the laser, and no phone video.

The older held-out result has the same repeated counting for its boxes without a real dip. Joined within 6.5 m, 8 of 20 becomes 4 of 10, the same share.

```powershell
.\card_venv\Scripts\python.exe depth_validation\refusal_test.py card       # about 1.1 GB
.\card_venv\Scripts\python.exe depth_validation\refusal_test.py result
.\card_venv\Scripts\python.exe depth_validation\refusal_spots.py
```
