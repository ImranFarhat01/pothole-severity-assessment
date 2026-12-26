# Data analysis report, November 2026

These are saved outputs of an earlier version. The `src/` code that made them is not in this repository, so they cannot be made again from here. For current results, see the [main README](../README.md#results).

In December 2026 the report text was checked against the files in `data/processed/` and corrected. The pictures and JSON files are unchanged, so read them with this table.

| File | What it is | Can it be quoted? |
|---|---|---|
| `index.html` | Analysis of the image and vibration data | Yes for the corrected text. Not for picture titles about resonance, damping, camera distance or severity |
| `assets/pothole_sensor_dynamics.png`, `two_wheeler_surfaces.png`, `ivp_suspension_dynamics.png`, `smart_road_sense_gis.png` | Charts of recorded data | Yes, except the single waveform: the trips hold about 5 samples per second |
| `assets/vision_bounding_boxes.png`, `video_frame_analysis.png` | Box positions and video frames | With care: most of the images behind them are not in this repository |
| `assets/perspective_ground_geometry.png` | Distance curve and widths | No. The formula left out the focal length |
| `assets/suspension_resonance_damping.png` | Frequency and damping of the shocks | No. 2.5 Hz is the limit of the recordings, not a car's resonance |
| `assets/cross_modal_severity_alignment.png` | Depth paired with shock | No. The pairs are assumed, not measured |
| `assets/*_feature_rankings.csv`, `sensor_feature_selection.png` | Feature rankings | No. The severity tiers were made from the same features |
| `metrics_benchmark_report.json`, `assets/system_metrics_benchmark.png` | "100% severity accuracy", 0.16 cm depth error | No. The errors come from noise added to the project's own formula output |
| `hyperparameter_tuning_model_report.json`, `realistic_ml_benchmark_report.json` | Severity models with 96 to 97% accuracy | No. They are scored on tiers made by the project's own formula |
| `pipeline_outputs/` | Old results on five photos | No. The depths and sizes are estimates, many at the 20 cm limit |
| `realtime_test_outputs/` | "11 of 11 passed" run | It shows that the old parts ran together, not that they were right |
| `gis_road_condition_map.html`, `integrated_road_intelligence_dashboard.html` | Map demonstrations | No. The route and positions are simulated |
| `pothole_3d_interactive_viewer.html` | 3D view of one estimated pothole | No. The shape was not measured |
