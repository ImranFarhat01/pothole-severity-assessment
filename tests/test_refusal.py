"""Checks version 3's refusals and the rule of its final test on made-up cases."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "depth_validation"))
import refusal_spots as spots
import refusal_test as final
import video_depth
from laser_measure import Plane
from synthetic_road import HEIGHT, K, SyntheticRoad
from video_depth import View, measure_or_refuse, measure_pothole


def view_of(depth_m):
    made = SyntheticRoad(depth_m, 0.5, 0.6, seed=5)
    image, r0, c0 = made.photo(4.5)
    others = []
    for driven in (5.8, 6.9):
        other, r1, c1 = made.photo(driven)
        others.append(View(other, r1 @ r0.T, r1 @ (c0 - c1)))
    return image, others, K, made.box(r0, c0), Plane(r0 @ np.array([0, -1.0, 0]), HEIGHT)


def test_a_clear_hole_keeps_its_depth_and_doubt_gives_no_answer(monkeypatch):
    view = view_of(0.05)
    first, _ = measure_pothole(*view)
    second, reason = measure_or_refuse(*view)
    assert reason == "ok" and second.depth_m == first.depth_m == pytest.approx(0.05, abs=0.005)

    monkeypatch.setattr(video_depth, "MAX_PATCH_SPREAD_M", -1.0)
    assert measure_or_refuse(*view) == (None, "not sure: the depth changes with the patch size")
    monkeypatch.setattr(video_depth, "MIN_DEEP_PART", 1.1)
    assert measure_or_refuse(*view) == (None, "not sure: the deep part is too small")


def views(refuse_wrong):
    """30 potholes, 10 of them 3 cm off. Version 3 refuses 10: the wrong ones, or an even mix."""
    rows = []
    for i in range(30):
        wrong = i < 10
        depth = 4.0 + (3.0 if wrong else 0.2)
        refused = wrong if refuse_wrong else i % 3 == 0
        rows.append({"set": "RSRD" if i % 2 else "CARD batch 1", "road": f"r{i % 5}", "group": f"p{i}", "pothole": i,
                     "laser_result": "ok", "depth_laser_cm": 4.0, "depth_photos_cm": depth,
                     "depth_v3_cm": np.nan if refused else depth})
    return pd.DataFrame(rows)


def test_rule_passes_only_when_the_refused_answers_are_the_wrong_ones():
    good = final.summarise(final.per_pothole(views(True)), 3.5)
    assert good["refusals"]["refused_wrong"] == 10 and good["v3"]["potholes_wrong"] == 0
    assert final.verdict(good) == "CONFIRMED"
    assert final.verdict(final.summarise(final.per_pothole(views(False)), 3.5)) != "CONFIRMED"

    unsure = {"v1": {"answered": 10, "share_wrong": 0.3}, "v3": {"answered": 8, "share_wrong": 0.2}, "refusals": {"p": 0.2}}
    assert final.verdict(unsure) == "NOT CONFIRMED"
    assert final.verdict({**unsure, "v3": {"answered": 4, "share_wrong": 0.0}}) == "FAILED"


def test_false_dips_count_and_unclear_laser_boxes_do_not():
    table = pd.DataFrame([
        {"laser_result": "no dip", "depth_photos_cm": 2.0},
        {"laser_result": "dip under 1.5 cm", "depth_photos_cm": 1.0, "depth_v3_cm": 1.0},
        {"laser_result": "too few laser points", "depth_photos_cm": 5.0},
    ]).assign(set="CARD batch 1", road="r", group=["none1", "none2", "none3"], pothole=-1, depth_laser_cm=np.nan)
    result = final.per_pothole(table)
    assert result["v1_wrong"].tolist() == [True, False]
    assert result["v3_wrong"].isna().tolist() == [True, False]


def test_rsrd_photos_are_turned_to_a_level_camera():
    # A road point 5 m ahead must land where a level camera at the same height sees it.
    name = "20230408023351.400"
    point = np.array([0.5, final.RSRD_HEIGHT_M, 5.0])
    c, d = np.cos(final.RSRD_TILT), np.sin(final.RSRD_TILT)
    seen = final.rsrd_camera(name) @ (np.array([[1, 0, 0], [0, c, -d], [0, d, c]]) @ point)
    turned = final.rsrd_turn(name) @ seen
    level = final.LEVEL_K @ point
    assert turned[:2] / turned[2] == pytest.approx(level[:2] / level[2])
    assert (seen[:2] / seen[2] > 0).all() and seen[1] / seen[2] < 1080


def test_rsrd_boxes_move_with_the_photo_size():
    # Measured by matching the two sizes of 21 April photos: x 2.0197, then 29.1 right and 24.5 up.
    name = "20230408023351.400"
    assert final.full_size(name, [(700.0, 150.0)])[0] == pytest.approx([700 * 2.0197 + 29.1, 150 * 2.0197 - 24.5], abs=0.3)


def test_one_flat_spot_in_several_photos_counts_once():
    # At 36 km/h the car drives 10 m a second: three photos of one spot, then one 20 m further on
    boxes = pd.DataFrame([{"set": "CARD batch 1", "road": "a", "group": f"none{i}", "pothole": -1, "laser_result": "no dip",
                           "frame": t * 1e6, "speed_kmh": 36.0, "depth_laser_cm": np.nan,
                           "depth_photos_cm": 3.0, "depth_v3_cm": np.nan} for i, t in enumerate((1.0, 1.2, 1.4, 3.4))])
    hole = boxes.iloc[[0]].assign(group="p0", pothole=0, laser_result="ok", depth_laser_cm=3.0)
    table = final.per_pothole(spots.join_spots(pd.concat([boxes, hole], ignore_index=True), 6.5))
    assert table["flat"].sum() == 2 and (~table["flat"]).sum() == 1
