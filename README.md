# CAVIS: Cavity Assessment via Vision, Inertial and Segmentation

[![Tests](https://github.com/ImranFarhat01/pothole-severity-assessment/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ImranFarhat01/pothole-severity-assessment/actions/workflows/tests.yml)

CAVIS is a research prototype for road inspection. It finds potholes in road photos and videos, estimates their width and length from camera geometry, and draws them in 3D. From a video it can also measure depth, or say that it is not sure. Separately, it finds potholes from the shaking recorded by a phone.

Developed as part of the EPICS project at VIT Bhopal.

**Live demo:** https://cavis-pothole.streamlit.app

![The CAVIS dashboard, with the camera controls on the left and the photo upload in the middle](docs/images/app_dashboard.jpg)

**Contents:** [Screenshots](#screenshots) · [Results](#results) · [What it cannot do yet](#what-it-cannot-do-yet) · [Features](#features) · [Run it](#run-it) · [Folders](#folders) · [Credits](#credits)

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

### Finding potholes from shaking

A simple rule on how strongly the phone shakes does as well as the learned models, and much better than speed alone.

<img src="docs/images/result_vibration.png" alt="ROC-AUC: shaking strength 0.888, logistic regression 0.882, random forest 0.851, speed alone 0.666" width="760">

### Measuring depth from several photos

With several photos from a moving car, depth can be measured. The typical error was 0.52 cm, against 1.00 cm for a plain guess, but a few holes were far off and 11 of 62 got no answer. It needs a pothole that is already found and a known camera height.

The app can now do this from a video, and says "not sure" when it cannot tell. That version was tested on 20 more potholes on other roads. It answered 12, with a typical error of 0.41 cm, and 2 of the 12 were more than 1.2 cm off. It is not certain that it beats a plain guess. The tests used CARD's photos and hand-marked boxes, not the app, and phone and dashcam videos are untested.

<img src="docs/images/result_depth.png" alt="Depth from photos against laser depth for 51 potholes, most points near the line of perfect agreement and a few far above it" width="620">

### Choosing which village road to repair first

Our measured errors were put into a ranking of real roads in Madhya Pradesh, with simulated potholes. Size errors alone hardly change the choice. Missed potholes and false alarms change it too much, and so does using another road map. Details: [village_access/README.md](village_access/README.md).

<img src="docs/images/result_village.png" alt="Same top 5 roads: size error only 91 to 98 percent, all camera errors 62 to 78 percent, another road map 27 to 30 percent, 80 percent needed" width="760">

### All results

| Task | Data | Result |
|---|---|---|
| Pothole detection from vibration | 1,561 real windows, 5 trips, leave one trip out | ROC-AUC 0.888, precision 0.46, recall 0.62, F1 0.52 |
| Finding each pothole in a photo, retrained YOLOv8s | 1,541 test photos (RDD2022 India), places kept apart from training, average of 3 trainings | AP50 0.357, precision 0.46, recall 0.38, F1 0.42 |
| Telling whether a photo has a pothole, same detector | Same photos | 77% of pothole photos caught, 6% false alarms on the others |
| Second detector against the first on new Indian photos, decided before looking | 1,625 test photos (RoadAb-India, many taken on foot), 512 potholes, average of 3 trainings each | AP50 0.109 against 0.050 (gain 0.059, 95% range 0.035 to 0.087). Recall 0.26, precision 0.17, so better but still weak: [details](pothole_detector_retraining/README_SECOND.md) |
| Finding potholes in another dataset, trained on RDD2022 only | 1,898 photos (Indian Roads) | Almost complete failure: AP50 0.019, 4% of pothole photos caught |
| Distance formula, with the camera measured | 2,793 car photos with laser scans (RSRD, China) | Typical error 4.7%, or 1.4% with a tilt correction |
| Distance formula, with the camera measured | 261 boxes in 204 car photos with laser scans (CARD, 7 German roads) | Typical error 1.8% |
| Pothole size from a labelled box, with the camera measured | 78 potholes with laser size (CARD) | Width 14% off (about 7 cm). Length reads about 1.6 times too long |
| Depth formula, given the true size | 78 potholes with laser depth (CARD) | Error 1.19 cm, no better than a plain guess (1.06 cm) |
| Depth formula, given the true size | 8 clear potholes with laser depth (RSRD) | Error 0.94 cm, no better than a plain guess (0.86 cm) |
| Depth from several photos of a moving car | 62 potholes with laser depth (CARD, 5 held-out roads) | Median error 0.52 cm, against 1.00 cm for a plain guess. 51 of 62 answered |
| Same, with "not sure" allowed | 20 potholes with laser depth (CARD, 16 other roads) | Median error 0.41 cm, against 1.58 cm for a plain guess. 12 of 20 answered, 2 of them off by more than 1.2 cm |
| Choosing which village road to repair first | Simulated potholes on 18,130 real roads, with our measured errors | Not good enough yet: 62% to 78% of the top 5 roads stay the same, 80% was needed |
| Depth and severity from one photo | See the rows above | Not supported. The app labels its 3D view of a photo as an illustration and gives no severity |

<details>
<summary><b>Notes on these numbers</b></summary>

- The vibration result is not just a speed effect: speed alone scores 0.666, and comparing only windows driven within 1 m/s of each other still gives 0.868. Adding speed to vibration does not help.
- On these trips the vibration rule catches 47 of 59 pothole groups, with about 2.8 false alarms per km.
- The vibration recordings hold 5 samples per second and were upsampled to 50. Scored from the original samples alone, the result holds: ROC-AUC 0.889 for the RMS rule. At 5 samples per second the true peak of a shock can fall between two samples, so shock sizes are uncertain.
- Only 11% of vibration windows contain a pothole, so accuracy alone is misleading: always answering "no pothole" scores 89.4%.
- The app's first detector scored precision 0.60, recall 0.55 and F1 0.57 on 153 images, with a looser match (IoU 0.35). Its training list is lost and it probably saw some of the photos used later, so these numbers are not a fair test and can't be compared with the retrained one. All of those 153 images contain potholes.
- The retrained detector finds 38% of the labelled potholes, so it misses most of them. Its full test, with ranges and every recipe tried, is in [pothole_detector_retraining/README.md](pothole_detector_retraining/README.md).
- Depth from several photos needs the camera's height, a known pothole position and sharp photos. It was not tested on phone video, and cannot tell a hole from a flat patch reliably. In the 16-road test the gain over the plain guess is not certain, because the 95% range includes zero.
- `multimodal_fusion_pipeline/` reports 91.10% tier agreement and 0.1758 cm error. These compare a model with the formula that made its labels, using sensor inputs simulated from that formula. They are not accuracy on real potholes.

</details>

## What it cannot do yet

- **It misses potholes.** The retrained detector finds 38% of the labelled potholes in new places, and it almost completely failed on a different kind of road photo.
- **It gives no severity.** Severity needs a dependable depth. One photo cannot give any, and depth from a video is not sure enough yet.
- **Sizes need your camera's settings.** Without the real height, tilt and lens, width and length are only guesses.
- **It cannot choose repairs alone.** The road ranking did not pass our own rule.

## Features

- **YOLOv8 Detection**: The app uses the project's first detector. A retrained one has been tested once on photos from places it never saw, and is not in the app yet (`pothole_detector_retraining/`). A second one did better on new photos and is not in the app yet either.
- **Adaptive Multi-Spectral Segmentation**: CIE-LAB / HSV morphological extraction with L2 Euclidean distance transform to outline the dark area inside each box.
- **Camera Geometry**: Distance, width and length of each box from the camera height, tilt and lens you set, and a flat road (`road_geometry.py`). Line the drawn horizon up with the one in the photo: in seven sample photos it sat anywhere from 18% to 63% of the way down, so one fixed setting cannot fit them all. Length usually reads too long, because a little spare space in the box covers a lot of road.
- **Road Videos**: Upload up to 30 seconds (50 MB). Boxes are followed from frame to frame by the movement of the road, so each pothole is counted once, and its clearest frame is used for the size and the 3D view (`video_potholes.py`). Tested on made-up drives with known holes and on a real photo turned into a moving video, not yet on a labelled real drive.
- **3D Reconstruction**: Rotating 3D view, cross-sections, volume and `.PLY` point cloud for each detected pothole (`pothole_3d.py`). The photo is laid flat on the road so width and length are to scale, and the outline is the dark area in the box. The depth is estimated from the size, and the shape inside is a typical bowl, so it is not a measurement.
- **Depth from a Video**: Compares several frames taken while the car drives towards a pothole and gives a depth and a 3D shape, or "not sure" (`measure_video.py`, method in `depth_validation/video_depth.py`). It needs the real camera height, tilt and lens. On 20 laser-measured potholes on unseen roads it answered 12, with a typical error of 0.41 cm and 2 of them more than 1.2 cm off. It is not certain that it beats a plain guess. That test used CARD's photos and hand-marked boxes, not this app, and phone and dashcam videos are untested.
- **Real Potholes in 3D**: Real potholes measured by laser, from the CARD dataset (CC BY 4.0, arXiv 2605.05014), made with `depth_validation/export_surfaces.py`.
- **Vibration Detection**: Pothole windows found from smartphone acceleration, evaluated by leaving one trip out at a time (`vibration_detection/`).
- **Fusion Experiment**: A tri-branch model trained on simulated sensor inputs (`multimodal_fusion_pipeline/`). The app does not use it.
- **Streamlit Dashboard**: Web console (`streamlit_app/app.py`) for live analysis, with summary picture and report exports.

## Run it

You need Python 3.12.

```bash
git clone https://github.com/ImranFarhat01/pothole-severity-assessment.git
cd pothole-severity-assessment
pip install -r requirements.txt
python -m streamlit run streamlit_app/app.py
```

The app opens at http://localhost:8501. On Windows, `run_dashboard.bat` starts it too.

Reproduce the vibration result, redraw the charts and run the tests:

```bash
python vibration_detection/leave_one_trip_out.py
python vibration_detection/robustness_checks.py
python docs/make_charts.py
pip install -r tests/requirements.txt
python -m pytest tests
```

GitHub runs the same tests on every pull request and every change to `main`.

## Folders

| Folder | What is in it |
|---|---|
| `streamlit_app/` | The dashboard |
| `unified_pothole_pipeline/` | Detection, outline and report behind the dashboard |
| `vibration_detection/` | Potholes from phone shaking, with its test |
| `depth_validation/` | Checks of distance, size and depth against laser scans: [README](depth_validation/README.md) |
| `pothole_detector_retraining/` | The retrained detector and its test: [README](pothole_detector_retraining/README.md) |
| `village_access/` | Which village road to repair first: [README](village_access/README.md) |
| `multimodal_fusion_pipeline/` | Early experiment on simulated sensor data, not used by the app |
| `documentation/`, `eda_report/` | The November 2026 design. Its claims were checked and corrected in December 2026, and [eda_report/README.md](eda_report/README.md) says which of the saved files can be quoted |

## Credits

The road photo in the screenshots is from RDD2022 (Arya et al., CC BY-SA 4.0). The laser and video potholes are from CARD (arXiv 2605.05014, CC BY 4.0). Full credits: [docs/images/README.md](docs/images/README.md) and the README of each folder.
