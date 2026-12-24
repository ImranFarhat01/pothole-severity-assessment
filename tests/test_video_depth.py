"""Checks depth from several photos on made-up roads whose potholes have known depths."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "depth_validation"))
import video_depth_check as check
from card_data import CAMERA, REGION, Road
from synthetic_road import HEIGHT, K, SIZE, SyntheticRoad
from video_depth import View, measure_pothole
from laser_measure import Plane


def quaternion(R):
    w = np.sqrt(1 + np.trace(R)) / 2
    return [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]


def write_road(data_dir, name, road, stops):
    """CARD's file layout for one made-up road. Laser files are empty because they must not be read."""
    root = data_dir / REGION / name
    for folder in (f"img/{CAMERA}", "labels", f"agg_depth/{CAMERA}", "export"):
        (root / folder).mkdir(parents=True)
    poses, rows = [], []
    for i, (driven, pitch, yaw) in enumerate(stops):
        moment = 1000 + i
        image, rotation, centre = road.photo(driven, pitch, yaw)
        stem = f"{CAMERA}_{moment}"
        cv2.imwrite(str(root / f"img/{CAMERA}/{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        x0, y0, x1, y1 = road.box(rotation, centre)
        w, h = SIZE
        (root / f"labels/{stem}.txt").write_text(
            f"0 {(x0 + x1) / 2 / w} {(y0 + y1) / 2 / h} {(x1 - x0) / w} {(y1 - y0) / h}\n")
        (root / f"agg_depth/{CAMERA}/{stem}.npz").write_bytes(b"")
        poses.append([moment, [*centre, *quaternion(rotation.T)]])
        rows.append({"road": name, "frame": moment, "result": "ok", "real": True, "pothole": 0,
                     "depth_laser_cm": road.depth * 100})
    settings = {"camera_infos": {CAMERA: {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2],
                                          "image_width": SIZE[0], "image_height": SIZE[1]}},
                "sensor_to_trajectory_poses": {CAMERA: [0, 0, 0, 1, 0, 0, 0]}, "trajectory_poses": poses}
    (root / "export/trajectory.json").write_text(json.dumps(settings))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("depth_cm", [2.5, 6.0])
def test_depth_from_photos_alone(tmp_path, depth_cm):
    made = SyntheticRoad(depth_cm / 100, 0.5, 0.6, seed=int(depth_cm))
    table = write_road(tmp_path, "made_up", made, [(4.5, 0.03, 0.0), (6.4, 0.036, 0.01)])
    rows = check.check_road(Road("made_up", tmp_path), table, tmp_path / "pictures")

    first = rows[0]
    assert first["result_photos"] == "ok"
    assert first["depth_photos_cm"] == pytest.approx(depth_cm, abs=0.4)
    assert first["depth_positions_cm"] == pytest.approx(depth_cm, abs=0.4)
    assert first["width_photos_m"] == pytest.approx(0.5, abs=0.12)
    assert list((tmp_path / "pictures").glob("*.jpg"))


def test_flat_road_gives_no_dip_and_one_photo_gives_no_answer():
    made = SyntheticRoad(0.0, 0.5, 0.6, seed=3)
    image, r0, c0 = made.photo(4.5)
    other, r1, c1 = made.photo(6.5)
    road = Plane(r0 @ np.array([0, -1.0, 0]), HEIGHT)
    box = made.box(r0, c0)
    view = View(other, r1 @ r0.T, r1 @ (c0 - c1))
    dip, reason = measure_pothole(image, [view], K, box, road)
    assert reason == "no dip seen" and dip.depth_m == 0

    dip, reason = measure_pothole(image, [], K, box, road)
    assert dip is None and "second photo" in reason
    same_place = View(image, np.eye(3), np.zeros(3))
    assert measure_pothole(image, [same_place], K, box, road)[0] is None


def scores(answers, guess=3.0):
    truth = pd.DataFrame([{"road": f"r{r}", "pothole": 10 * r + i, "depth_laser_cm": d, "depth_guess_cm": guess,
                           "width_laser_m": 0.5, "length_laser_m": 0.5}
                          for r in range(4) for i, d in enumerate((2.0, 4.0, 5.0))])
    rows = [{"road": t.road, "pothole": t.pothole, "laser_result": "ok",
             **{f"result_{v}": "ok" for v in check.VERSIONS},
             **{f"depth_{v}_cm": answers(t.depth_laser_cm) for v in check.VERSIONS}} for t in truth.itertuples()]
    return check.summarise(rows, truth, [f"r{r}" for r in range(4)])[2]["photos"]["all"]


def test_rule_needs_better_than_the_guess_and_enough_answers():
    good = scores(lambda d: d + 0.2)
    assert good["median_error_cm"] == pytest.approx(0.2) and good["guess_median_error_cm"] == pytest.approx(1.0)
    assert check.passed(good)
    assert not check.passed(scores(lambda d: d + 1.5))
    assert not check.passed(scores(lambda d: d + 0.2 if d == 5 else np.nan))


def test_unseen_potholes_count_as_unanswered():
    truth = pd.DataFrame({"road": ["r", "r"], "pothole": [0, 1], "depth_laser_cm": [3.0, 4.0],
                          "depth_guess_cm": [2.0, 2.0], "width_laser_m": 0.5, "length_laser_m": 0.5})
    rows = [{"road": "r", "pothole": 0, "laser_result": "ok", "result_photos": "ok", "result_positions": "ok",
             "depth_photos_cm": 3.1, "depth_positions_cm": 3.0}]
    result = check.summarise(rows, truth, ["r"])[2]["photos"]["all"]
    assert (result["answered"], result["potholes"]) == (1, 2)
