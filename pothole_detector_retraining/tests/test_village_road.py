import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import village_road as V


def test_row_and_distance_agree():
    for m in (5, 8, 16):
        y = V.row(m) / V.H
        assert abs(V.ahead_metres([[.45, y - .1, .55, y]])[0] - m) < 1e-6


def test_every_metre_is_counted_once():
    y = [V.row(m) / V.H for m in (4.9, 5.1, 15.9, 16.1)]
    boxes = [[.4, v - .05, .5, v] for v in y]
    assert V.in_strip(boxes, 11).tolist() == [False, True, True, False]
    assert not V.in_strip([[.4, .1, .5, .2]], 11)[0]  # above the horizon


def test_view_looks_where_it_should():
    pano = np.zeros((400, 800, 3), np.uint8)
    pano[:, 590:610] = 255  # straight right of the middle: 90 degrees
    out = V.view(pano, 90)
    assert out[300, V.W // 2].min() > 200 and out[300, 100].max() == 0


def test_same_box_groups_across_models():
    group, first = V.same_box([[0, 0, .2, .2], [.5, .5, .7, .7], [.01, 0, .2, .2]])
    assert group == [0, 1, 0] and len(first) == 2


def test_summary_per_km():
    s = V.summary([[1, 0, 1, 0], [1, 1, 1, 1]], [10] * 4, list("aabb"))
    assert s["per_km"] == 75 and s["by_run"] == [50, 100] and s["ci95"][0] <= 75 <= s["ci95"][1]


def test_list_is_what_the_rules_say():
    P = V.photos()
    assert len({r["photo"] for r in P}) == len(P) and all(4 <= r["metres"] <= 16 for r in P)
