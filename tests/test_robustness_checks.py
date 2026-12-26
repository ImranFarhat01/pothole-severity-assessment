import json

import numpy as np
import pandas as pd
import pytest

import leave_one_trip_out as loto
import robustness_checks as checks


def test_speed_only_signal_disappears_at_equal_speed():
    rng = np.random.default_rng(0)
    speed = rng.uniform(1, 15, 3000)
    df = pd.DataFrame({"trip_id": "a", "mean_speed": speed, "score": speed + rng.normal(0, 0.5, 3000),
                       "label": rng.random(3000) < speed / 30})
    df["label"] = df.label.astype(int)
    assert loto.roc_auc_score(df.label, df.score) > 0.6
    assert checks.matched_auc(df, "score", 0.5)[0] == pytest.approx(0.5, abs=0.04)


def test_original_samples_are_matched_to_the_right_windows(tmp_path):
    t = 1000 + np.arange(0, 20, 0.2)
    z = np.where((t >= 1010) & (t < 1012), 0.3 * (-1.0) ** np.arange(len(t)), 0.0)
    pd.DataFrame({"timestamp": t, "accelerometerX": 0.0, "accelerometerY": z - 1, "accelerometerZ": 0.0,
                  "speed": 5.0}).to_csv(tmp_path / "a_sensors.csv", index=False)
    windows = pd.DataFrame({"trip_id": "a", "start_time": [1004.0, 1010.0], "end_time": [1006.0, 1012.0],
                            "label": [0, 1]})
    original, upsampled, rates = checks.raw_features(windows, tmp_path)
    vertical = checks.raw_features(windows, tmp_path, "vertical")[0]
    assert vertical.accel_rms.tolist() == pytest.approx([0, 0.3], abs=1e-6)
    assert rates == {"a": 5.0}
    assert original.accel_rms.tolist() == pytest.approx([0, 0.3], abs=1e-6)
    assert upsampled.accel_rms[1] < original.accel_rms[1]     # interpolation smooths the shock


def test_saved_speed_result_is_current():
    saved = json.loads(checks.RESULTS.read_text())
    assert saved["speed"]["rms_auc_same_speed_pairs"] == checks.matched_auc(loto.load(), "accel_rms")[0]
    assert saved["source_sampling"] == checks.source_rate()
