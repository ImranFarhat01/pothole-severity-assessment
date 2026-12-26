import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("igraph")
pytest.importorskip("geopandas")
pytest.importorskip("pyproj")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "village_access"))
import build_roads as br


def test_only_way_out_counts_the_people_behind_it():
    # A loop 0-1-2, then a dead end 2-3-4 with villages at 3 and 4, and one village on the loop.
    xy = np.array([[0, 0], [1000, 0], [1000, 1000], [3000, 1000], [5000, 1000]], float)
    a, b = np.array([0, 1, 2, 2, 3]), np.array([1, 2, 0, 3, 4])
    cut = br.people_cut_off(a, b, xy, xy[[0, 3, 4]], np.array([50.0, 100.0, 200.0]))
    assert cut.tolist() == [0, 0, 0, 300, 200]


def test_village_far_from_any_road_is_left_out():
    xy = np.array([[0, 0], [1000, 0], [1000, 1000], [3000, 1000]], float)
    a, b = np.array([0, 1, 2, 2]), np.array([1, 2, 0, 3])
    cut = br.people_cut_off(a, b, xy, np.array([[3000.0, 1900.0]]), np.array([100.0]))
    assert cut.max() == 0
