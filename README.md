# CAVIS: Cavity Assessment via Vision, Inertial and Segmentation

[![Tests](https://github.com/ImranFarhat01/pothole-severity-assessment/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ImranFarhat01/pothole-severity-assessment/actions/workflows/tests.yml)

CAVIS is a research prototype for road inspection. It finds potholes in road photos and videos, estimates their width and length, and draws them in 3D. From a video it can also measure depth, or say that it is not sure.

The project also asks a bigger question: **can a cheap car camera be trusted to decide which village road to repair first?** So far the answer is no, and the [results](#results) show why.

Developed as part of the EPICS project at VIT Bhopal.

**Live demo:** https://cavis-pothole.streamlit.app

![The CAVIS dashboard, with the camera controls on the left and the photo upload in the middle](docs/images/app_dashboard.jpg)

**Contents:** [At a glance](#at-a-glance) · [Architecture](#architecture) · [Screenshots](#screenshots) · [Results](#results) · [What it cannot do yet](#what-it-cannot-do-yet) · [Features](#features) · [Data](#data) · [Run it](#run-it) · [Folders](#folders) · [Credits](#credits)

## At a glance

| Question | Answer so far |
|---|---|
| Can it find potholes in photos? | Partly. On new roads it still misses many and raises false alarms |
| Can it measure their size? | Width is about 14% off when the camera is measured and the box is drawn by hand. Length reads too long |
| Can it measure depth from one photo? | No. The app marks that 3D view as an illustration |
| Can it measure depth from a video? | Often, with a typical error of about half a centimetre on German roads, but a few answers are far off. Phone and dashcam videos are untested |
| Can phone shaking show potholes? | Partly, on repeat drives of one route. About half of its alarms are wrong |
| Can it choose which village road to repair first? | Not yet. Missed potholes and false alarms change the choice too much |

## Architecture

The app and the studies are separate. The app is what you open in the browser. The studies are scripts that test how far its parts can be trusted.

![Diagram: a photo or video goes to the detector, then to outline, size and depth, then to the 3D view and results. Below, separate studies test the formulas and feed their errors into the village road ranking](docs/images/architecture.svg)

Phone shaking is studied on its own. It is not joined with the camera, and the shaking curve in the app is only a demonstration.

### How a photo is analysed

```mermaid
flowchart TB
    photo["Road photo"] --> yolo["YOLOv8s looks<br/>for potholes"]
    yolo -- "none" --> none["No pothole detected.<br/>The road may still<br/>have some"]
    yolo -- "boxes" --> horizon{{"Is the box below<br/>the horizon?"}}
    settings["Camera height,<br/>tilt and lens"] --> horizon
    horizon -- "no" --> drop["Left out, it is<br/>not on the road"]
    horizon -- "yes" --> geo["Distance, width and<br/>length on a flat road"]
    horizon -- "yes" --> seg["Outline of the<br/>dark area"]
    geo --> guess["Depth estimated from<br/>the size, marked as<br/>an illustration"]
    tape["Depth you measured<br/>on site, optional"] -- "replaces it" --> guess
    guess --> model["3D view, cross-sections<br/>and volume"]
    seg --> model
    model --> save["Summary picture,<br/>3D file and report"]

    class photo,settings,tape input
    class yolo,horizon,geo,seg,guess,model app
    class none,drop stop
    class save out
    classDef input fill:#fff3b0,stroke:#8a6d00,color:#1a1a1a
    classDef app fill:#d9e8ff,stroke:#1f5fbf,color:#1a1a1a
    classDef study fill:#d2f5de,stroke:#1c7a43,color:#1a1a1a
    classDef out fill:#ffffff,stroke:#444444,color:#1a1a1a
    classDef stop fill:#ffdede,stroke:#b3261e,color:#1a1a1a
```

Code: `unified_pothole_pipeline/scripts/unified_pipeline.py`, `road_geometry.py` and `pothole_3d.py`.

### How a video is analysed

```mermaid
flowchart LR
    subgraph FIND["1. FIND AND COUNT"]
        direction TB
        video["Road video,<br/>first 30 seconds"] --> frames["Look for potholes about<br/>6 times a second"]
        frames --> follow["Follow each box with<br/>the moving road"]
        follow --> count["Count each pothole once<br/>and keep its clearest frame"]
    end
    subgraph MEASURE["2. MEASURE DEPTH"]
        direction TB
        motion["Work out how<br/>the camera moved"] --> plane["Fit the flat road. Camera<br/>height gives the scale"]
        plane --> sweep["Try many depths, keep the<br/>one where frames agree"]
        sweep --> sure{{"Do the checks agree?"}}
        sure -- "yes" --> answer["Depth in cm<br/>and 3D shape"]
        sure -- "no" --> unsure["Not sure,<br/>with a reason"]
    end
    FIND -- "after you<br/>confirm the<br/>camera" --> MEASURE

    class video input
    class frames,follow,count,motion,plane,sweep,sure app
    class unsure stop
    class answer out
    classDef input fill:#fff3b0,stroke:#8a6d00,color:#1a1a1a
    classDef app fill:#d9e8ff,stroke:#1f5fbf,color:#1a1a1a
    classDef study fill:#d2f5de,stroke:#1c7a43,color:#1a1a1a
    classDef out fill:#ffffff,stroke:#444444,color:#1a1a1a
    classDef stop fill:#ffdede,stroke:#b3261e,color:#1a1a1a
```

Nothing is trained to measure depth. A deeper spot shifts differently between frames as the car moves, and that shift gives the depth. Without confirmed camera settings, or when the checks disagree, no depth is given.

Code: `video_potholes.py`, `measure_video.py` and `depth_validation/video_depth.py`.

### How the village road test works

```mermaid
flowchart TB
    roads["18,130 real village roads<br/>and the people who have<br/>no other way out"] --> made["Simulated potholes<br/>on those roads"]
    errors["Real size errors of<br/>78 potholes, camera<br/>against laser"] --> camera
    rates["Real misses and false<br/>alarms per km, 38 km<br/>of village roads"] --> camera
    made --> truth["Perfect<br/>measurement"]
    made --> camera["What the camera<br/>would report"]
    truth --> top1["5 neediest roads<br/>in each block"]
    camera --> top2["5 neediest roads<br/>in each block"]
    top1 --> same{{"Are they the same roads,<br/>at least 80% of the time?"}}
    top2 --> same
    same -- "only 36% to 71%" --> fail["Not good enough yet"]

    class roads,errors,rates input
    class made,truth,camera,top1,top2,same study
    class fail stop
    classDef input fill:#fff3b0,stroke:#8a6d00,color:#1a1a1a
    classDef app fill:#d9e8ff,stroke:#1f5fbf,color:#1a1a1a
    classDef study fill:#d2f5de,stroke:#1c7a43,color:#1a1a1a
    classDef out fill:#ffffff,stroke:#444444,color:#1a1a1a
    classDef stop fill:#ffdede,stroke:#b3261e,color:#1a1a1a
```

Code: `village_access/`. The rules were written before the results were seen.

### The three detectors

All three are YOLOv8s models that mark potholes with a box.

| Detector | Learned from | Where it is used |
|---|---|---|
| App detector | Not known, its training list is lost | The app |
| Retrained detector | Indian photos, after a start on photos from Japan and Czechia. Test places were kept apart | Studies only |
| Second detector | The same start, then Indian and Brazilian photos | Studies only. Non-commercial, because two of its photo sets are |

## Screenshots

All of these are the real app. Most show one Indian road photo, picked because its pothole is clear. The detector misses many potholes in other photos, see [Results](#results).

### Finding a pothole and its size

The box comes from the detector and the blue line is the horizon worked out from the camera settings. The app calls the size a guess here, because nobody measured the camera that took this photo.

![A road photo beside the same photo with a box around the pothole, and tiles showing width, length and detector confidence](docs/images/app_detection.jpg)

### 3D view

| From one photo: an illustration | Real pothole, measured by laser |
|---|---|
| ![3D view made from the photo, marked as an illustration](docs/images/app_3d_photo.jpg) | ![3D view of a real pothole scanned by laser](docs/images/app_3d_laser.jpg) |
| One photo cannot show depth. The depth is estimated from the size, unless you type in one measured on site. | A pothole on a German road from the CARD dataset, so its depth and shape are real. |

### Depth from a video

<img src="docs/images/app_3d_video.png" alt="3D view and cross-sections of a pothole whose depth was measured from a video, marked as measured from video" width="640">

The app compares several frames taken while the car drives towards the pothole. The small bumps around the hole can be measuring noise. This pothole is from the CARD dataset, on a road that was used to develop the method, so it shows the feature and not its accuracy.

### Outline and summary

| Dark area inside the box | Summary picture you can download |
|---|---|
| ![The pothole crop, its darkness, the mask and the overlay](docs/images/app_segmentation.jpg) | ![Six panels with the photo, outline, demonstration shock, depth illustration and sizes](docs/images/app_summary.jpg) |
| The outline is rough. It follows dark pixels, not the true edge of the hole. | The shock curve is a demonstration set by a slider, not a recording from this pothole. |

## Results

### Finding potholes in photos

On new Indian photos the second detector did better than the retrained one, by a rule fixed before looking. Both are still weak there: the second one finds 26% of the potholes, and about 5 of 6 of its boxes are wrong. Counted along Brazilian highway drives, it finds about twice as many potholes and raises about three times as many false alarms. It learned from other photos of that same dataset, which helps it there.

<img src="docs/images/result_detector.png" alt="Real potholes found: retrained detector 42 percent, second detector 82 percent. False alarms per km: 4.9 and 14.6" width="760">

### Finding potholes from shaking

A simple rule on how strongly the phone shakes does as well as the learned models, and much better than speed alone.

<img src="docs/images/result_vibration.png" alt="ROC-AUC: shaking strength 0.888, logistic regression 0.882, random forest 0.851, speed alone 0.666" width="760">

### Measuring depth from several photos

With several photos from a moving car, depth can be measured. The typical error was 0.52 cm, against 1.00 cm for a plain guess, but a few holes were far off and 11 of 62 got no answer. It needs a pothole that is already found and a known camera height.

The app can now do this from a video, and says "not sure" when it cannot tell. That version was tested on 20 more potholes on other roads. It answered 12, with a typical error of 0.41 cm, and 2 of the 12 were more than 1.2 cm off. It is not certain that it beats a plain guess. The tests used CARD's photos and hand-marked boxes, not the app, and phone and dashcam videos are untested.

<img src="docs/images/result_depth.png" alt="Depth from photos against laser depth for 51 potholes, most points near the line of perfect agreement and a few far above it" width="620">

### Choosing which village road to repair first

Our measured errors were put into a ranking of real roads in Madhya Pradesh, with simulated potholes. Errors in pothole size hardly change the choice. Missed potholes and false alarms change it a lot: with the rates counted on real village roads, only 36% to 71% of the top 5 roads stay the same, and we needed 80%. A free plan without any camera, people cut off x road length, does about as well: 45% to 66%.

<img src="docs/images/result_village.png" alt="Same top 5 roads: size errors only 91 to 98 percent, all errors with assumed false alarms 62 to 78, second detector with highway error rates 28 to 66, with village road error rates 36 to 71, people cut off only 39 to 54, people times road length 45 to 66, another road map 27 to 30. 80 percent was needed" width="760">

Two earlier tests gave 62% to 78% (false alarms assumed, too kind) and 28% to 66% (rates from Brazilian highways). On village roads the detector is quiet but finds only about 1 in 8 potholes, so finding more of them matters most now. The road map matters even more than the camera. Details: [village_access/README.md](village_access/README.md).

### All results

| Task | Data | Result |
|---|---|---|
| Pothole detection from vibration | 1,561 real windows from 5 drives on one route, leave one drive out | ROC-AUC 0.888, precision 0.46, recall 0.62, F1 0.52 |
| Retrained detector, finding each pothole | 1,541 test photos (RDD2022 India), places kept apart from training, average of 3 trainings | AP50 0.357, precision 0.46, recall 0.38, F1 0.42 |
| Telling whether a photo has a pothole, same detector | Same photos | 77% of pothole photos caught, 6% false alarms on the others |
| Second detector against the retrained one, on new Indian photos | 1,625 test photos (RoadAb-India, many taken on foot), 512 potholes, average of 3 trainings each | AP50 0.109 against 0.050 (gain 0.059, 95% range 0.035 to 0.087). Recall 0.26, precision 0.17 |
| App detector, with big photos shrunk more smoothly first | 896 new Indian photos from two sets, 307 potholes | Did not pass: AP50 gain 0.036, 95% range -0.027 to 0.070. The app uses it anyway, because it was better on average, but the gain is not proven: [details](pothole_detector_retraining/README_SMOOTH.md) |
| Same two detectors, counted along a drive | 24 Brazilian highway recordings, 195 potholes | 82% of potholes found against 42%, but 14.6 false alarms per km against 4.9 |
| Same two detectors, on real Indian village roads | 38 km of street photos on 125 village roads in Madhya Pradesh, alarms judged by eye | 1.6 false alarms per km against 2.0, but only 3 or 4 of 26 potholes marked by eye were found, against 1: [details](pothole_detector_retraining/README_VILLAGE.md) |
| Cutting false alarms by counting a pothole only when several video frames show it | 1,047 test clips from Turkey, 544 potholes | Did not pass: 59% of false alarms are left (needed under 50%) and 84% of the potholes found before are kept: [details](pothole_detector_retraining/README_VIDEO.md) |
| Retrained detector without Indian Roads in its training, tested on that dataset | 1,898 photos (Indian Roads) | Almost complete failure: AP50 0.019, 4% of pothole photos caught |
| Distance formula, with the camera measured | 2,793 car photos with laser scans (RSRD, China) | Typical error 4.7%, or 1.4% with a tilt correction |
| Distance formula, with the camera measured | 261 boxes in 204 car photos with laser scans (CARD, 7 German roads) | Typical error 1.8% |
| Pothole size from a labelled box, with the camera measured | 78 potholes with laser size (CARD) | Width 14% off (about 7 cm). Length reads about 1.6 times too long |
| Depth formula, given the true size | 78 potholes with laser depth (CARD) | Error 1.19 cm, no better than a plain guess (1.06 cm) |
| Depth formula, given the true size | 8 clear potholes with laser depth (RSRD) | Error 0.94 cm, no better than a plain guess (0.86 cm) |
| Depth from several photos of a moving car | 62 potholes with laser depth (CARD, 5 held-out roads) | Median error 0.52 cm, against 1.00 cm for a plain guess. 51 of 62 answered |
| Same, with "not sure" allowed | 20 potholes with laser depth (CARD, 16 other roads) | Median error 0.41 cm, against 1.58 cm for a plain guess. 12 of 20 answered, 2 of them off by more than 1.2 cm |
| Choosing which village road to repair first, with rates measured on village roads | Simulated potholes on 18,130 real roads | Not good enough: 36% to 71% of the top 5 roads stay the same, 80% was needed. Earlier tests: 28% to 66% with highway rates, 62% to 78% with assumed ones |
| Depth and severity from one photo | See the rows above | Not supported. The app labels its 3D view of a photo as an illustration and gives no severity |

<details>
<summary><b>Notes on these numbers</b></summary>

- All 5 vibration trips are the same route of about 2.6 km in Pittsburgh, USA, with the same car. So the test shows that a pothole can be found again on another drive, not that it works on unseen or rural roads.
- The vibration result is not just a speed effect: speed alone scores 0.666, and comparing only windows driven within 1 m/s of each other still gives 0.868. Adding speed to vibration does not help.
- On these trips the vibration rule catches 47 of 59 pothole groups, with about 2.8 false alarms per km.
- The vibration recordings hold 5 samples per second and were upsampled to 50. Scored from the original samples alone, the result holds: ROC-AUC 0.889 for the RMS rule. At 5 samples per second the true peak of a shock can fall between two samples, so shock sizes are uncertain.
- Only 11% of vibration windows contain a pothole, so accuracy alone is misleading: always answering "no pothole" scores 89.4%.
- The app's own detector scored precision 0.60, recall 0.55 and F1 0.57 on 153 images, with a looser match (IoU 0.35). Its training list is lost and it probably saw some of the photos used later, so these numbers are not a fair test and can't be compared with the retrained one. All of those 153 images contain potholes.
- The retrained detector's full test, with ranges and every recipe tried, is in [pothole_detector_retraining/README.md](pothole_detector_retraining/README.md).
- The second detector was built after an earlier version failed its own rule on validation photos. That failure and every rule are in [README_SECOND.md](pothole_detector_retraining/README_SECOND.md). The Brazilian drives come from the same dataset as part of its training.
- The village road result is uncertain. The share of potholes found rests on 26 marked potholes, 17 of them in one block, so in a single setting the match could be as low as 31% or as high as 83%.
- Depth from several photos needs the camera's height, a known pothole position and sharp photos. It was not tested on phone video, and cannot tell a hole from a flat patch reliably. In the 16-road test the gain over the plain guess is not certain, because the 95% range includes zero.
- `multimodal_fusion_pipeline/` reports 91.10% tier agreement and 0.1758 cm error. These compare a model with the formula that made its labels, using sensor inputs simulated from that formula. They are not accuracy on real potholes.

</details>

## What it cannot do yet

- **It misses potholes and raises false alarms.** This is the biggest weakness, and photos of a different kind make it much worse.
- **It gives no severity.** Severity needs a dependable depth. One photo cannot give any, and depth from a video is not sure enough yet.
- **Sizes need your camera's settings.** Without the real height, tilt and lens, width and length are only guesses.
- **It cannot choose repairs.** The road ranking did not pass our own rule, and it uses simulated potholes.
- **It is hardly tested on Indian village roads.** Only the detectors were, on 38 km of street photos, and they missed most potholes. Depth and size were checked on German and Chinese roads, and shaking on one route in the USA.

## Features

- **YOLOv8 Detection**: The app uses the project's first detector, see [the three detectors](#the-three-detectors).
- **Adaptive Multi-Spectral Segmentation**: CIE-LAB / HSV morphological extraction with L2 Euclidean distance transform to outline the dark area inside each box.
- **Camera Geometry**: Distance, width and length of each box from the camera height, tilt and lens you set, and a flat road (`road_geometry.py`). Line the drawn horizon up with the one in the photo: in seven sample photos it sat anywhere from 18% to 63% of the way down, so one fixed setting cannot fit them all. Length usually reads too long, because a little spare space in the box covers a lot of road.
- **Road Videos**: Upload up to 30 seconds (50 MB). Boxes are followed from frame to frame by the movement of the road, so each pothole is counted once, and its clearest frame is used for the size and the 3D view (`video_potholes.py`). Tested on made-up drives with known holes and on a real photo turned into a moving video, not yet on a labelled real drive.
- **3D Reconstruction**: Rotating 3D view, cross-sections, volume and `.PLY` point cloud for each detected pothole (`pothole_3d.py`). The photo is laid flat on the road so width and length are to scale, and the outline is the dark area in the box. The depth is estimated from the size, and the shape inside is a typical bowl, so it is not a measurement.
- **Depth from a Video**: Compares several frames taken while the car drives towards a pothole and gives a depth and a 3D shape, or "not sure" (`measure_video.py`, method in `depth_validation/video_depth.py`). It needs the real camera height, tilt and lens. On 20 laser-measured potholes on unseen roads it answered 12, with a typical error of 0.41 cm and 2 of them more than 1.2 cm off. It is not certain that it beats a plain guess. That test used CARD's photos and hand-marked boxes, not this app, and phone and dashcam videos are untested.
- **Real Potholes in 3D**: Real potholes measured by laser, from the CARD dataset (CC BY 4.0, arXiv 2605.05014), made with `depth_validation/export_surfaces.py`.
- **Vibration Detection**: Pothole windows found from smartphone acceleration, evaluated by leaving one trip out at a time (`vibration_detection/`).
- **Streamlit Dashboard**: Web console (`streamlit_app/app.py`) for live analysis, with summary picture and report exports.
- **Fusion Experiment**: A tri-branch model trained on simulated sensor inputs (`multimodal_fusion_pipeline/`). The app does not use it.

## Data

All of it can be downloaded by anyone. The large sets are not in this repository, and the study folders say how to get them.

| Data | Used for | Licence |
|---|---|---|
| [RDD2022](https://doi.org/10.6084/m9.figshare.21431547), India, Japan and Czechia | Training and testing the detectors | CC BY-SA 4.0 |
| [BR-RoadDefects-GoPro](https://doi.org/10.5281/zenodo.24990106), Brazil | Training the second detector, false alarms per km | CC BY 4.0 |
| 762 photos from five Indian sets, [listed here](pothole_detector_retraining/README_SECOND.md) | Training the second detector | Mixed, two are non-commercial |
| [RoadAb-India 2026](https://zenodo.org/records/21701636) | Testing only | CC BY 4.0 |
| [Indian Roads](https://www.kaggle.com/datasets/mitangshu11/indian-roads-dataset) | Training the retrained detector, and one test | Not stated |
| [CARD](https://huggingface.co/CARD-Data), Germany, camera and laser | Checking distance, size and depth | CC BY 4.0 |
| [RSRD](https://thu-rsxd.com/rsrd/), China, camera and laser | Checking distance and depth | CC BY-NC |
| [Stereo pothole datasets](https://github.com/ruirangerfan/stereo_pothole_datasets) | Checking depth | MIT |
| Phone shaking from 5 drives in Pittsburgh, [arXiv 1710.02595](https://arxiv.org/abs/1710.02595) | Finding potholes from shaking | Not confirmed |
| [Mapillary](https://www.mapillary.com) street photos, 3,485 used | Testing the detectors on village roads | CC BY-SA 4.0 |
| Government rural road data (PMGSY, 2022) | Village roads and people | Government Open Data License of India |
| Overture Maps and Microsoft Road Detections | Comparing road maps | ODbL |

## Run it

You need Python 3.12.

```bash
git clone https://github.com/ImranFarhat01/pothole-severity-assessment.git
cd pothole-severity-assessment
pip install -r requirements.txt
python -m streamlit run streamlit_app/app.py
```

The app opens at http://localhost:8501. On Windows, `run_dashboard.bat` starts it too.

**To get useful sizes:** set the camera height, tilt and lens in the sidebar, and change the tilt until the drawn line sits on the horizon in your photo.

Run the tests:

```bash
pip install -r tests/requirements.txt
python -m pytest tests
```

GitHub runs the same tests on every pull request and every change to `main`.

Repeat the studies that need no download:

```bash
python vibration_detection/leave_one_trip_out.py
python vibration_detection/robustness_checks.py
python village_access/ranking_test.py          # about 2 minutes
python village_access/measured_rates_test.py   # about 2 minutes
python village_access/village_test.py          # under 1 minute
python docs/make_charts.py                     # redraws the charts above
```

The laser checks and detector training need large downloads. Their steps are in [depth_validation/README.md](depth_validation/README.md) and [pothole_detector_retraining/README.md](pothole_detector_retraining/README.md).

## Folders

```text
pothole-severity-assessment/
├── streamlit_app/                 The app
├── unified_pothole_pipeline/      Detector, outline and report used by the app
├── road_geometry.py               Distance, width and length from the camera
├── pothole_3d.py                  3D view, volume and point cloud
├── video_potholes.py              Finds and counts potholes in a video
├── measure_video.py               Measures one pothole's depth from a video
├── depth_validation/              Depth method, and checks against laser scans
├── pothole_detector_retraining/   Retrained and second detector, with their tests
├── vibration_detection/           Potholes from phone shaking
├── village_access/                Which village road to repair first
├── tests/                         Automatic tests
├── data/                          Small processed tables
└── docs/                          Pictures and charts in this README
```

Older parts, kept for the record and not used by the app: `multimodal_fusion_pipeline/`, `pothole_depth_pipeline_v2/`, `pothole_sensor_depth_engine/`, `pothole_detection_pipeline/`, `pothole_3d_reconstruction/` and `models/`. `documentation/` and `eda_report/` describe the November 2026 design. Their claims were checked and corrected in December 2026, and [eda_report/README.md](eda_report/README.md) says which of the saved files can be quoted.

## Credits

The road photo in the screenshots is from RDD2022 (Arya et al., CC BY-SA 4.0). The laser and video potholes are from CARD (arXiv 2605.05014, CC BY 4.0). Full credits: [docs/images/README.md](docs/images/README.md) and the README of each folder.
