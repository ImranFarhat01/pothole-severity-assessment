"""Checks depth from several photos on made-up roads whose potholes have known depths."""

import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "depth_validation"))
import pack_views
import video_depth_check as check
from card_data import CAMERA, REGION, Road
from download_card_video import near_needed, thin_out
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
    table = write_road(tmp_path, "made_up", made, [(4.5, 0.03, 0.0), (6.0, 0.036, 0.01), (7.3, 0.03, 0.005)])
    with zipfile.ZipFile(tmp_path / "views.zip", "w") as archive:
        rows = check.check_road(Road("made_up", tmp_path), table, tmp_path / "pictures",
                                keep=lambda *view: pack_views.pack(archive, *view))

    first = rows[0]
    assert first["result_photos"] == "ok"
    assert first["depth_photos_cm"] == pytest.approx(depth_cm, abs=0.4)
    assert first["width_photos_m"] == pytest.approx(0.5, abs=0.12)
    assert list((tmp_path / "pictures").glob("*.jpg"))

    # The packed pieces of photo must give exactly the same answers as the whole photos.
    with zipfile.ZipFile(tmp_path / "views.zip") as archive:
        packed = [pack_views.unpack(archive, n) for n in archive.namelist() if n.endswith(".json")]
        assert len(packed) == len(rows)
        row, view = next(p for p in packed if p[0]["result_photos"] == "ok")
        assert measure_pothole(*view)[0].depth_m * 100 == pytest.approx(row["depth_photos_cm"], abs=1e-9)


def test_flat_road_gives_no_dip_and_too_few_photos_give_no_answer():
    made = SyntheticRoad(0.0, 0.5, 0.6, seed=3)
    image, r0, c0 = made.photo(4.5)
    others = []
    for driven in (5.8, 6.9):
        other, r1, c1 = made.photo(driven)
        # A few centimetres of error in the camera position, as real camera motion has.
        others.append(View(other, r1 @ r0.T, r1 @ (c0 - c1) + [0.02, 0, 0.05]))
    road = Plane(r0 @ np.array([0, -1.0, 0]), HEIGHT)
    box = made.box(r0, c0)
    dip, reason = measure_pothole(image, others, K, box, road)
    assert reason == "no dip seen" and dip.depth_m == 0

    assert measure_pothole(image, others[:1], K, box, road)[0] is None
    same_place = View(image, np.eye(3), np.zeros(3))
    dip, reason = measure_pothole(image, [same_place] * 3, K, box, road)
    assert dip is None and "different enough" in reason


def test_photos_of_a_waiting_car_are_thinned_but_scored_ones_stay():
    class Straight:
        def camera_to_world(self, time):
            matrix = np.eye(4)
            matrix[0, 3] = min(time, 50) / 10 if time < 100 else (time - 50) / 10
            return matrix

    times = list(range(0, 121))
    kept = thin_out(times, {33, 80}, Straight())
    assert 33 in kept and 80 in kept and len(kept) < 25
    places = [Straight().camera_to_world(t)[0, 3] for t in kept if t != 80]
    assert min(np.diff(places)) >= 0.69
    assert near_needed(times, {0}, Straight())[-1] == 40


def scores(answers, guess=3.0):
    truth = pd.DataFrame([{"road": f"r{r}", "pothole": 10 * r + i, "depth_laser_cm": d, "depth_guess_cm": guess,
                           "width_laser_m": 0.5, "length_laser_m": 0.5}
                          for r in range(4) for i, d in enumerate((2.0, 4.0, 5.0))])
    rows = [{"road": t.road, "pothole": t.pothole, "laser_result": "ok",
             "result_photos": "ok", "depth_photos_cm": answers(t.depth_laser_cm)} for t in truth.itertuples()]
    return check.summarise(rows, truth, [f"r{r}" for r in range(4)])[2]["all"]


def test_rule_needs_better_than_the_guess_and_enough_answers():
    good = scores(lambda d: d + 0.2)
    assert good["median_error_cm"] == pytest.approx(0.2) and good["guess_median_error_cm"] == pytest.approx(1.0)
    assert check.passed(good)
    assert not check.passed(scores(lambda d: d + 1.5))
    assert not check.passed(scores(lambda d: d + 0.2 if d == 5 else np.nan))


def test_unseen_potholes_count_as_unanswered():
    truth = pd.DataFrame({"road": ["r", "r"], "pothole": [0, 1], "depth_laser_cm": [3.0, 4.0],
                          "depth_guess_cm": [2.0, 2.0], "width_laser_m": 0.5, "length_laser_m": 0.5})
    rows = [{"road": "r", "pothole": 0, "laser_result": "ok", "result_photos": "ok",
             "depth_photos_cm": 3.1}]
    rows[0]["width_photos_m"] = 0.6
    _, potholes, summary = check.summarise(rows, truth, ["r"])
    result = summary["all"]
    assert len(potholes) == 2 and potholes["depth_photos_cm"].isna().tolist() == [False, True]
    assert potholes["depth_error_cm"][0] == pytest.approx(0.1) and potholes["width_error_m"][0] == pytest.approx(0.1)
    assert (result["answered"], result["potholes"]) == (1, 2)
