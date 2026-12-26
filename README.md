# CAVIS: Cavity Assessment via Vision, Inertial and Segmentation

A research prototype for road inspection. CAVIS detects potholes in a dashcam image and estimates their width and length from camera geometry. Separately, it detects potholes from an accelerometer signal. It also draws each pothole in 3D. One photo cannot show depth, so that view uses an estimated depth and is labelled as an illustration, unless you type in a depth measured on site. From a video the app can measure depth, or say that it is not sure. The app does not give severity, because severity needs a dependable depth.

Developed as part of the EPICS project at VIT Bhopal.

[![Tests](https://github.com/ImranFarhat01/pothole-severity-assessment/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ImranFarhat01/pothole-severity-assessment/actions/workflows/tests.yml)

**Live demo:** https://pothole-severity-assessment.streamlit.app

## Key Features
- **YOLOv8 Detection**: The app uses the project's first detector. A retrained one has been tested once on photos from places it never saw, and is not in the app yet (`pothole_detector_retraining/`).
- **Adaptive Multi-Spectral Segmentation**: CIE-LAB / HSV morphological extraction with L2 Euclidean distance transform to outline the dark area inside each box.
- **Camera Geometry**: Distance, width and length of each box from the camera height, tilt and lens you set, and a flat road (`road_geometry.py`). Line the drawn horizon up with the one in the photo: in seven sample photos it sat anywhere from 18% to 63% of the way down, so one fixed setting cannot fit them all. Length usually reads too long, because a little spare space in the box covers a lot of road.
- **Road Videos**: Upload up to 30 seconds (50 MB). Boxes are followed from frame to frame by the movement of the road, so each pothole is counted once, and its clearest frame is used for the size and the 3D view (`video_potholes.py`). Tested on made-up drives with known holes and on a real photo turned into a moving video, not yet on a labelled real drive.
- **3D Reconstruction**: Rotating 3D view, cross-sections, volume and `.PLY` point cloud for each detected pothole (`pothole_3d.py`). The photo is laid flat on the road so width and length are to scale, and the outline is the dark area in the box. The depth is estimated from the size, and the shape inside is a typical bowl, so it is not a measurement.
- **Depth from a Video**: Compares several frames taken while the car drives towards a pothole and gives a depth and a 3D shape, or "not sure" (`measure_video.py`, method in `depth_validation/video_depth.py`). It needs the real camera height, tilt and lens. On 20 laser-measured potholes on unseen roads it answered 12, with a typical error of 0.41 cm and 2 of them more than 1.2 cm off. It is not certain that it beats a plain guess. That test used CARD's photos and hand-marked boxes, not this app, and phone and dashcam videos are untested.
- **Real Potholes in 3D**: Real potholes measured by laser, from the CARD dataset (CC BY 4.0, arXiv 2605.05014), made with `depth_validation/export_surfaces.py`.
- **Vibration Detection**: Pothole windows found from smartphone acceleration, evaluated by leaving one trip out at a time (`vibration_detection/`).
- **Fusion Experiment**: A tri-branch model trained on simulated sensor inputs (`multimodal_fusion_pipeline/`). The app does not use it.
- **Streamlit Dashboard**: Web console (`streamlit_app/app.py`) for live analysis, with summary picture and report exports.

## Results
| Task | Data | Result |
|---|---|---|
| Pothole detection from vibration | 1,561 real windows, 5 trips, leave one trip out | ROC-AUC 0.888, precision 0.46, recall 0.62, F1 0.52 |
| Finding each pothole in a photo, retrained YOLOv8s | 1,541 test photos (RDD2022 India), places kept apart from training, average of 3 trainings | AP50 0.357, precision 0.46, recall 0.38, F1 0.42 |
| Telling whether a photo has a pothole, same detector | Same photos | 77% of pothole photos caught, 6% false alarms on the others |
| Finding potholes in another dataset, trained on RDD2022 only | 1,898 photos (Indian Roads) | Almost complete failure: AP50 0.019, 4% of pothole photos caught |
| Distance formula, with the camera measured | 2,793 car photos with laser scans (RSRD, China) | Typical error 4.7%, or 1.4% with a tilt correction |
| Distance formula, with the camera measured | 261 boxes in 204 car photos with laser scans (CARD, 7 German roads) | Typical error 1.8% |
| Pothole size from a labelled box, with the camera measured | 78 potholes with laser size (CARD) | Width 14% off (about 7 cm). Length reads about 1.6 times too long |
| Depth formula, given the true size | 78 potholes with laser depth (CARD) | Error 1.19 cm, no better than a plain guess (1.06 cm) |
| Depth formula, given the true size | 8 clear potholes with laser depth (RSRD) | Error 0.94 cm, no better than a plain guess (0.86 cm) |
| Depth from several photos of a moving car | 62 potholes with laser depth (CARD, 5 held-out roads) | Median error 0.52 cm, against 1.00 cm for a plain guess. 51 of 62 answered |
| Same, with "not sure" allowed | 20 potholes with laser depth (CARD, 16 other roads) | Median error 0.41 cm, against 1.58 cm for a plain guess. 12 of 20 answered, 2 of them off by more than 1.2 cm |
| Depth and severity from one photo | See the rows above | Not supported. The app labels its 3D view of a photo as an illustration and gives no severity |

Notes:
- The vibration result is not just a speed effect: speed alone scores 0.666, and comparing only windows driven within 1 m/s of each other still gives 0.868. Adding speed to vibration does not help.
- On these trips the vibration rule catches 47 of 59 pothole groups, with about 2.8 false alarms per km.
- The vibration recordings hold 5 samples per second and were upsampled to 50. Scored from the original samples alone, the result holds: ROC-AUC 0.889 for the RMS rule. At 5 samples per second the true peak of a shock can fall between two samples, so shock sizes are uncertain.
- Only 11% of vibration windows contain a pothole, so accuracy alone is misleading: always answering "no pothole" scores 89.4%.
- The app's first detector scored precision 0.60, recall 0.55 and F1 0.57 on 153 images, with a looser match (IoU 0.35). Its training list is lost and it probably saw some of the photos used later, so these numbers are not a fair test and can't be compared with the retrained one. All of those 153 images contain potholes.
- The retrained detector finds 38% of the labelled potholes, so it misses most of them. Its full test, with ranges and every recipe tried, is in [pothole_detector_retraining/README.md](pothole_detector_retraining/README.md).
- Depth from several photos needs the camera's height, a known pothole position and sharp photos. It is not in the app, was not tested on phone video, and cannot tell a hole from a flat patch reliably. In the 16-road test the gain over the plain guess is not certain, because the 95% range includes zero.
- `multimodal_fusion_pipeline/` reports 91.10% tier agreement and 0.1758 cm error. These compare a model with the formula that made its labels, using sensor inputs simulated from that formula. They are not accuracy on real potholes.

Reproduce the vibration result and run the tests:
```bash
python vibration_detection/leave_one_trip_out.py
python vibration_detection/robustness_checks.py
pip install -r tests/requirements.txt
python -m pytest tests
```

GitHub runs the same tests on every pull request and every change to `main`.

`documentation/` and `eda_report/` describe the November 2026 design. Their claims were checked and corrected in December 2026, and [eda_report/README.md](eda_report/README.md) says which of the saved files can be quoted.

The checks of the distance and depth formulas, with their limits and downloads, are in [depth_validation/README.md](depth_validation/README.md).

## Quick Start
```bash
# Run the interactive Streamlit dashboard
run_dashboard.bat
# or
python -m streamlit run streamlit_app/app.py
```
