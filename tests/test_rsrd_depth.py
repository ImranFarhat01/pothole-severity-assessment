"""Checks the RSRD scripts on a made-up laser scan with one hole of known size."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "depth_validation"))
import rsrd_check
import rsrd_data
from download_rsrd import choose

NAME, HEIGHT_M, TILT = "20230408023215.400", 1.1, np.radians(20)


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    right, forward = rng.uniform(-2.5, 2.5, 250_000), rng.uniform(1.3, 9, 250_000)
    up = rng.normal(0, 0.003, len(right)) - 0.04 * (((right - 0.4) / 0.25) ** 2 + ((forward - 4) / 0.2) ** 2 < 1)
    drop = up - HEIGHT_M
    camera = np.column_stack([right, forward * -np.sin(TILT) - drop * np.cos(TILT),
                              forward * np.cos(TILT) - drop * np.sin(TILT)])
    setup = rsrd_data._APRIL
    laser = np.linalg.solve(np.array(setup["R"]), (camera - setup["T"]).T).T.astype("<f4")
    header = f"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nPOINTS {len(laser)}\nDATA binary\n"
    (tmp_path / "pcd").mkdir()
    (tmp_path / "pcd" / f"{NAME}.pcd").write_bytes(header.encode() + laser.tobytes())
    return tmp_path


def test_distance_from_a_tilted_camera(data_dir):
    rows = rsrd_check.road_rows(data_dir, [NAME])
    result = rsrd_check.score_distance(rows)
    assert result["camera_height_m"] == pytest.approx(HEIGHT_M, abs=0.01)
    assert result["camera_tilt_deg"] == pytest.approx(20, abs=0.2)
    assert result["tilt_corrected"]["median_error_percent"] < 1


def test_the_hole_is_found_and_measured(data_dir):
    dips = rsrd_check.list_dips(data_dir, [NAME])
    assert len(dips) == 1
    reviewed = dips.assign(pothole=1, kind="pothole")
    hole = rsrd_check.measure_reviewed(data_dir, reviewed).iloc[0]
    assert hole["depth_measured_cm"] == pytest.approx(4, abs=0.3)
    assert hole["width_m"] == pytest.approx(0.5, abs=0.09)
    assert hole["length_m"] == pytest.approx(0.4, abs=0.09)


def test_holes_cut_off_by_the_photo_are_skipped(data_dir):
    reviewed = pd.DataFrame([{"pothole": 1, "kind": "pothole", "frame": NAME, "x0": 0, "y0": 200, "x1": 90, "y1": 260}])
    assert rsrd_check.measure_reviewed(data_dir, reviewed).empty


def test_download_takes_matching_photo_and_laser_files():
    names = [f"R/{folder}/{t}{end}" for folder, end in (("left_half", ".jpg"), ("pcd", ".pcd"), ("left", ".jpg"))
             for t in ("1.200", "1.400", "1.600")][:-4] + ["R/pcd/"]
    assert choose(names) == ["R/left_half/1.200.jpg", "R/pcd/1.200.pcd", "R/left_half/1.400.jpg", "R/pcd/1.400.pcd"]
