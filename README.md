# CAVIS: Cavity Assessment via Vision, Inertial and Segmentation

A multimodal pothole detection, depth estimation and 3D reconstruction engine for civil road infrastructure inspection. CAVIS fuses deep-learning computer vision, multi-spectral color segmentation and quarter-car suspension dynamics to estimate pothole depth and severity from a dashcam image and an accelerometer signal.

Developed as part of the EPICS project at VIT Bhopal.

**Live demo:** https://pothole-severity-assessment.streamlit.app

## Key Features
- **YOLOv8 Detection**: Trained on 3,013 Indian road scene images across diverse lighting conditions.
- **Adaptive Multi-Spectral Segmentation**: CIE-LAB / HSV morphological extraction with L2 Euclidean distance transform for exact jagged boundary detection.
- **Quarter-Car Vehicle Dynamic Inversion**: Physically models chassis spring-damper response to vertical acceleration shocks ($a_z$).
- **Tri-Branch Multimodal Fusion**: Combines visual frustum geometry, texture segmentation and inertial dynamics into an ensemble model.
- **True-Texture 3D Bathymetry**: Physically grounded 3D surface mesh with asphalt road datum, vertical shear-cliff rims and rock aggregate roughness.
- **Streamlit Dashboard**: Web console (`streamlit_app/app.py`) for live analysis, multi-pothole galleries and CAD `.ply` point cloud exports.

## Results (held-out test set, 427 samples)
| Metric | Value |
|---|---|
| Severity tier accuracy | 91.10% |
| Balanced accuracy | 93.84% |
| Depth MAE | 0.1758 cm |
| Depth R² | 0.9639 |

Full evaluation: `multimodal_fusion_pipeline/reports/multimodal_fusion_evaluation_report.json`

## Quick Start
```bash
# Run the interactive Streamlit dashboard
run_dashboard.bat
# or
python -m streamlit run streamlit_app/app.py
```