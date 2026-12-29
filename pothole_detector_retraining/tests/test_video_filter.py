import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import video_filter as V  # noqa: E402


def moving(n, conf, x=0.4, start=0):
    return [(t, np.array([x, 0.5 + 0.02 * t, x + 0.1, 0.55 + 0.02 * t]), conf) for t in range(start, start + n)]


def frames(*things, n=16):
    return [([b for k in things for t, b, _ in k if t == f], [c for k in things for t, _, c in k if t == f]) for f in range(n)]


def test_one_moving_thing_is_one_track_even_with_a_short_break():
    k = [x for x in moving(10, 0.6) if x[0] != 4]
    assert [len(t) for t in V.tracks(frames(k))] == [9]
    assert sorted(len(t) for t in V.tracks(frames(moving(5, 0.6), moving(7, 0.6, x=0.8)))) == [5, 7]


def test_a_flash_is_dropped_and_a_steady_pothole_stays():
    clip = dict(tracks=V.tracks(frames(moving(8, 0.6), moving(1, 0.9, x=0.8))), real=[moving(8, 0)], uncertain=[False])
    assert V.judge(clip, 1, 0.3) == (1, 1, 1)
    assert V.judge(clip, 3, 0.3) == (1, 1, 0)
    assert V.judge(clip, 3, 0.7) == (1, 0, 0)


def test_an_uncertain_label_counts_neither_way():
    clip = dict(tracks=V.tracks(frames(moving(8, 0.6))), real=[moving(8, 1)], uncertain=[True])
    assert V.judge(clip, 1, 0.3) == (0, 0, 0)


def test_pick_keeps_enough_potholes_and_takes_the_fewest_false_alarms():
    grid = {(1, 0.3): (0.8, 1.0), (4, 0.3): (0.7, 0.2), (8, 0.3): (0.3, 0.0)}
    assert V.pick(grid, 0.8, 0.8) == (4, 0.3)
    assert V.pick(grid, 0.8, 1.1) is None


def test_compare_gives_what_is_left():
    old = [np.array([[1, 1, 0, 0, 0], [0, 0, 4, 1, 0]] * 5, float)]
    new = [np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]] * 5, float)]
    out = V.compare(new, old, [i // 2 for i in range(10)], 50)
    assert out["false_left"]["value"] == 0.25 and out["found_kept"]["value"] == 1.0


def test_fuse_joins_one_thing_and_shares_confidence():
    a, b = [0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.8, 0.8]
    boxes, conf = V.fuse([([a], [0.9]), ([a, b], [0.6, 0.3]), ([], [])])
    assert np.allclose(boxes, [a, b]) and np.allclose(conf, [0.5, 0.1])


def test_together_needs_a_confident_track_over_the_whole_clip():
    k = dict(real=[], uncertain=[], clean=True)
    data = {"a": [{**k, "tracks": V.tracks(frames(moving(16, 0.6), moving(1, 0.9, x=0.8)))}], "b": [{**k, "tracks": []}]}
    c = V.together(data)
    assert V.table_together(c, 0.2)[0].tolist() == [0, 0, 1, 1, 0]
    assert V.table_together(c, 0.4)[0].tolist() == [0, 0, 0, 1, 0]
