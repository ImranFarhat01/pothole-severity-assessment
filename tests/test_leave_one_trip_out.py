import json

import pytest

import leave_one_trip_out as loto


def test_rms_rule_matches_the_published_result():
    result = loto.evaluate(loto.load(), ["accel_rms"])
    assert result["roc_auc"] == pytest.approx(0.888, abs=0.001)
    assert result == json.loads(loto.RESULTS.read_text())["models"]["rms_threshold"]
