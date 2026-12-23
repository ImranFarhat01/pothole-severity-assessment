"""Checks the stereo depth script on a made-up close-up view with one hole of known size."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "depth_validation"))
from stereo_check import measure, score

F, W, H = 700.0, 860, 520
HEIGHT, TILT = 0.4, np.radians(60)   # Camera height (m), and how far it looks down


def test_hole_of_known_size_is_measured():
    v, u = np.mgrid[:H, :W]
    ray = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones((H, W))], axis=2)
    up = np.array([0, -np.cos(TILT), -np.sin(TILT)])
    forward = np.array([0, -np.sin(TILT), np.cos(TILT)])

    def surface(depth):
        return ray * ((HEIGHT + depth) / -(ray @ up))[..., None]

    road = surface(0.0)
    centre = road[H // 2, W // 2] @ forward
    inside = ((road[..., 0] / 0.06) ** 2 + ((road @ forward - centre) / 0.04) ** 2) < 1
    points = np.where(inside[..., None], surface(0.03), road)
    points = points * (1 + np.random.default_rng(0).normal(0, 0.001, (H, W)))[..., None]

    result = measure(points, inside, inside)
    assert result["depth_measured_cm"] == pytest.approx(3.0, abs=0.1)
    assert result["width_m"] == pytest.approx(0.12, rel=0.1)
    assert result["length_m"] == pytest.approx(0.08, rel=0.1)
    assert result["camera_height_m"] == pytest.approx(HEIGHT, abs=0.005)
    assert result["camera_tilt_deg"] == pytest.approx(60, abs=0.5)


def test_repeat_photos_count_as_one_pothole():
    photos = pd.DataFrame({"pothole": ["a", "a", "b", "c"], "depth_measured_cm": [2.0, 2.0, 1.0, 3.0],
                           "width_m": [0.1, 0.1, 0.2, 0.3], "length_m": [0.1, 0.1, 0.2, 0.3]})
    result, _ = score(photos)
    assert (result["photos"], result["potholes"]) == (4, 3)
    # Each guess leaves the pothole itself out: a from (1, 3), b from (2, 3), c from (2, 1).
    assert result["methods"]["plain_guess_from_other_potholes"]["median_error_cm"] == 1.5
