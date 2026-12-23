# CAVIS: Cavity Assessment via Vision, Inertial and Segmentation

A multimodal pothole detection, depth estimation and 3D reconstruction engine for civil road infrastructure inspection. CAVIS detects potholes in a dashcam image, estimates their size from camera geometry and gives a depth estimate and severity tier. Separately, it detects potholes from an accelerometer signal. It is a research prototype: its depth estimates have not been checked against measured potholes.

Developed as part of the EPICS project at VIT Bhopal.

**Live demo:** https://pothole-severity-assessment.streamlit.app

## Key Features
- **YOLOv8 Detection**: Trained on 3,013 Indian road scene images across diverse lighting conditions.
- **Adaptive Multi-Spectral Segmentation**: CIE-LAB / HSV morphological extraction with L2 Euclidean distance transform to outline the dark area inside each box.
- **Camera Geometry**: Distance, width and length of each box from the camera height, tilt and lens you set, and a flat road (`road_geometry.py`). Line the drawn horizon up with the one in the photo: in seven sample photos it sat anywhere from 18% to 63% of the way down, so one fixed setting cannot fit them all.
- **Vibration Detection**: Pothole windows found from smartphone acceleration, evaluated by leaving one trip out at a time (`vibration_detection/`).
- **Fusion Experiment**: A tri-branch model trained on simulated sensor inputs (`multimodal_fusion_pipeline/`). The app does not use it.
- **Illustrative 3D View**: A 3D surface drawn from the estimated depth and the image texture. The shape is not measured.
- **Streamlit Dashboard**: Web console (`streamlit_app/app.py`) for live analysis, multi-pothole galleries and CAD `.ply` point cloud exports.

## Results
| Task | Data | Result |
|---|---|---|
| Pothole detection from vibration | 1,561 real windows, 5 trips, leave one trip out | ROC-AUC 0.888, precision 0.46, recall 0.62, F1 0.52 |
| Pothole detection from images (YOLOv8s) | 153 test images, IoU 0.35, confidence 0.15 | Precision 0.60, recall 0.55, F1 0.57 |
| Same detector, validation set | Validation split | mAP50 0.544 |
| Distance formula, with the camera measured | 2,793 car photos with laser scans (RSRD, China) | Typical error 4.7%, or 1.4% with a tilt correction |
| Depth formula, given the true size | 8 clear potholes with laser depth (RSRD) | Error 0.94 cm, no better than a plain guess (0.86 cm) |
| Depth and severity from the app's photo alone | None | Not measured |

Notes:
- The vibration result is not just a speed effect: speed alone scores 0.666, and comparing only windows driven within 1 m/s of each other still gives 0.868. Adding speed to vibration does not help.
- On these trips the vibration rule catches 47 of 59 pothole groups, with about 2.8 false alarms per km.
- The vibration recordings hold 5 samples per second and were upsampled to 50. Scored from the original samples alone, the result holds: ROC-AUC 0.889 for the RMS rule. At 5 samples per second the true peak of a shock can fall between two samples, so shock sizes are uncertain.
- Only 11% of vibration windows contain a pothole, so accuracy alone is misleading: always answering "no pothole" scores 89.4%.
- None of the 153 test images is free of potholes, so the detector's false alarm rate on clean roads is unknown.
- `multimodal_fusion_pipeline/` reports 91.10% tier agreement and 0.1758 cm error. These compare a model with the formula that made its labels, using sensor inputs simulated from that formula. They are not accuracy on real potholes.

Reproduce the vibration result and run the tests:
```bash
python vibration_detection/leave_one_trip_out.py
python vibration_detection/robustness_checks.py
python -m pytest tests
```

The checks of the distance and depth formulas, with their limits and downloads, are in [depth_validation/README.md](depth_validation/README.md).

## Quick Start
```bash
# Run the interactive Streamlit dashboard
run_dashboard.bat
# or
python -m streamlit run streamlit_app/app.py
```
