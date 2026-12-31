"""Runs the real detector, so it needs torch and ultralytics."""

from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("ultralytics")
from unified_pothole_pipeline.scripts.unified_pipeline import UnifiedPotholePipeline, shrink_smoothly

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


def test_shock_does_not_change_the_size(pipeline):
    import json
    image = str(SAMPLES / "India_000100.jpg")
    sizes = []
    for scale in (0.2, 2.5):
        shock = scale * np.sin(np.linspace(0, 6, 40))
        result = pipeline.run_scene_inference(image, sensor_acc_z=shock)
        entries = json.loads(Path(result["report_path"]).read_text())
        sizes.append([e["dimensions"] for e in entries])
    assert sizes[0] == sizes[1] and sizes[0]


def test_only_big_photos_are_shrunk():
    small = np.zeros((720, 1280, 3), np.uint8)
    assert shrink_smoothly(small) is small
    assert shrink_smoothly(np.zeros((3000, 4000, 3), np.uint8)).shape == (960, 1280, 3)


def test_boxes_of_a_big_photo_are_in_its_own_pixels(pipeline):
    photo = cv2.imread(str(SAMPLES / "India_000100.jpg"))
    big = cv2.resize(photo, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    box, big_box = pipeline.detect(photo)[0][0], pipeline.detect(big)[0][0]
    assert np.allclose(big_box / 4, box, atol=0.03 * max(photo.shape))
