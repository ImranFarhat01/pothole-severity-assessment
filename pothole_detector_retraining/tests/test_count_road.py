import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import count_road as C  # noqa: E402

NEAR, FAR = [0.4, 0.6, 0.5, 0.7], [0.4, 0.3, 0.5, 0.4]


def photo(truth, pred, conf):
    return dict(truth=np.array(truth, float).reshape(-1, 4), pred=np.array(pred, float).reshape(-1, 4), conf=np.array(conf, float))


def test_only_the_strip_counts_and_low_confidence_does_not():
    assert C.count(photo([NEAR, FAR], [NEAR, FAR], [0.9, 0.9]), 0.5, 0.5) == (1, 1, 0)
    assert C.count(photo([], [NEAR, FAR], [0.9, 0.9]), 0.5, 0.5) == (0, 0, 1)
    assert C.count(photo([NEAR], [NEAR], [0.4]), 0.5, 0.5) == (1, 0, 0)


def test_a_second_box_on_a_found_pothole_is_a_false_alarm():
    assert C.count(photo([NEAR], [NEAR, NEAR], [0.9, 0.8]), 0.5, 0.5) == (1, 1, 1)


def test_rates_per_km():
    counts = [[(1, 1, 0), (0, 0, 1), (1, 0, 0), (0, 0, 0)]]
    s = C.summary(counts, ["a", "a", "b", "b"])
    assert s["potholes_found"]["value"] == 0.5
    assert s["false_per_km_at_5 m"]["value"] == 50.0 and s["real_per_km_at_5 m"]["value"] == 100.0
    assert s["false_per_km_no_real_pothole_at_5 m"]["value"] == 100.0
