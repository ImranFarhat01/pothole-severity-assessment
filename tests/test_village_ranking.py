import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "village_access"))
import ranking_test as rt

GRID = rt.blocks_as_grid(pd.Series(["a"] * 7 + ["b"] * 6))


def test_grid_keeps_every_road_in_its_block():
    assert GRID.shape == (2, 7)
    assert GRID[0].tolist() == list(range(7))
    assert GRID[1].tolist() == [7, 8, 9, 10, 11, 12, -1]


def test_perfect_score_changes_nothing():
    need = np.arange(1.0, 14.0)
    same, missed = rt.compare(need, need * 3, GRID, np.random.default_rng(0))
    assert same.tolist() == [1, 1]
    assert np.allclose(missed, 0)


def test_reversed_score_misses_need():
    need = np.arange(1.0, 14.0)
    same, missed = rt.compare(need, -need, GRID, np.random.default_rng(0))
    assert np.allclose(same, [3 / 5, 4 / 5])
    assert np.isclose(missed[0], 1 - 15 / 25)


def test_block_without_damage_is_left_out():
    need = np.r_[np.zeros(7), np.ones(6)]
    same, missed = rt.compare(need, need, GRID, np.random.default_rng(0))
    assert np.isnan(same[0]) and np.isnan(missed[0]) and not np.isnan(missed[1])


def test_equal_scores_are_split_at_random():
    rng = np.random.default_rng(0)
    first = [rt.pick(np.ones(13), GRID, rng)[0, 0] for _ in range(300)]
    assert set(first) == set(range(7))


def test_simulated_rates_match_the_detector():
    rng = np.random.default_rng(1)
    roads = pd.DataFrame({"km": np.full(4000, 5.0)})
    d = rt.simulate(roads, np.ones((3, 2)), 5, 2.0, rng)
    holes = d["count"].sum()
    assert np.isclose(holes, 4000 * 25, rtol=0.05)
    assert np.allclose(d["laser"], d["count"])
    seen = holes * rt.RECALL / rt.PRECISION * (1 + rt.HEIGHT_ERROR ** 2)
    assert np.isclose(d["camera"].sum(), seen, rtol=0.05)


def test_depth_step_uses_every_held_out_pothole():
    import depth_test as dt
    table, road = dt.load()
    assert table.shape == (62, 4) and len(set(road)) == 5
    assert np.isnan(table[:, dt.VIDEO_DEPTH]).sum() == 11


def test_perfect_video_depth_gives_the_laser_damage():
    import depth_test as dt
    roads = pd.DataFrame({"km": np.full(500, 3.0)})
    holes = np.column_stack([np.arange(1, 6), np.arange(1, 6), np.arange(2, 7), np.arange(2, 7)]).astype(float)
    d = dt.simulate(roads, holes, np.zeros(5, int), 5, 2.0, False, np.random.default_rng(0))
    assert np.allclose(d["laser"], d["depth error only"])


def test_measured_false_alarms_do_not_depend_on_potholes():
    import measured_rates_test as mr
    roads = pd.DataFrame({"km": np.full(4000, 5.0)})
    exact = {"found": {"value": 0.5, "ci95": [0.5, 0.5]}, **{s: {"value": 2.0, "ci95": [1.9, 2.1]} for s in mr.SPACINGS}}
    rates = {d: exact for d in mr.DETECTORS}
    few, many = (mr.simulate(roads, np.ones((3, 2)), m, 2.0, rates, "5 m", np.random.default_rng(1)) for m in (1, 10))
    for d, mean in ((few, 1), (many, 10)):
        seen = 4000 * 5 * (mean * 0.5 + 2.0) * (1 + rt.HEIGHT_ERROR ** 2)
        assert np.isclose(d["new"].sum(), seen, rtol=0.05)


def test_wide_range_gives_uneven_roads():
    import measured_rates_test as mr
    assert mr.shape_of({"value": 2.0, "ci95": [0.5, 3.5]}) < 1 < mr.shape_of({"value": 2.0, "ci95": [1.9, 2.1]})


def test_village_rates_match_the_published_counts():
    import village_test as vt
    rates = vt.load_rates()
    assert np.isclose(rates["km"].sum(), 38.2, atol=0.05) and np.isclose(rates["worth"], 10.9, atol=0.05)
    draws = np.array([vt.draw(rates, "new", vt.SETTINGS[0], np.random.default_rng(i)) for i in range(2000)])
    assert np.isclose(draws[:, 0].mean(), 1.62, atol=0.1)
    assert np.isclose(draws[:, 1].mean(), (10 / 78 * rates["worth"] + 0.5) / (rates["worth"] + 1), atol=0.01)


def test_village_evenness_and_counts():
    import village_test as vt
    rng, km = np.random.default_rng(0), np.full(20000, 2.0)
    count = rng.poisson(rng.gamma(0.5, 3.0 / 0.5, 20000) * km)[:, None].astype(float)
    assert np.isclose(vt.shape_of(count, km), 0.5, rtol=0.1)
    out = vt.simulate(km, np.ones((3, 2)), 5, 2.0, {"new": (3.0, 0.2)}, {"new": 0.5}, rng)
    for name in ("new", "new, even"):
        assert np.isclose(out[name].sum(), 20000 * 2 * (5 * 0.2 + 3.0) * (1 + rt.HEIGHT_ERROR ** 2), rtol=0.05)
