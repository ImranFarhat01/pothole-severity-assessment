"""Runs the real detector, so it needs torch and ultralytics."""

from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("ultralytics")
from unified_pothole_pipeline.scripts.unified_pipeline import UnifiedPotholePipeline

SAMPLES = Path(__file__).resolve().parents[1] / "streamlit_app" / "samples"


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    p = UnifiedPotholePipeline()
    out = tmp_path_factory.mktemp("out")
    p.outputs_dir = p.reports_dir = str(out)
    return p


@pytest.mark.parametrize("fallback", [False, True])
def test_blank_image_has_no_pothole(pipeline, tmp_path, fallback):
    path = tmp_path / "grey.png"
    cv2.imwrite(str(path), np.full((720, 720, 3), 128, np.uint8))
    result = pipeline.run_scene_inference(str(path), fallback_to_cavity=fallback)
    assert result["status"] == "no_pothole"


def test_shock_does_not_change_the_depth(pipeline):
    import json
    image = str(SAMPLES / "India_000100.jpg")
    depths = []
    for scale in (0.2, 2.5):
        shock = scale * np.sin(np.linspace(0, 6, 40))
        result = pipeline.run_scene_inference(image, sensor_acc_z=shock)
        entries = json.loads(Path(result["report_path"]).read_text())
        depths.append([e["est_depth_cm"] for e in entries])
    assert depths[0] == depths[1] and depths[0]
