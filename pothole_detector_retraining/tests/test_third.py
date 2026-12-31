import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
import metrics as M
import third as T
import village_road as V


def test_the_test_photos_are_new_and_marked():
    items = T.test_items("x")
    used = {r["photo"] for r in V.photos()}
    names = [Path(m["image"]).stem for m in items]
    assert len(items) == len(set(names)) == 1417 and not used & set(names)
    assert sum(len(m["boxes"]) for m in items) == 117
    for m in items:
        for x, y, w, h in m["boxes"]:
            assert V.row(T.FAR) <= (y + h / 2) * V.H <= V.row(T.NEAR) + 5.01 and 0 < x - w / 2 and x + w / 2 < 1


def test_perfect_boxes_score_one_and_far_or_unclear_boxes_do_not_count():
    items = T.test_items("x")
    found = []
    for m in items:
        good, un = T.F.corners(m["boxes"]), T.F.corners(m["unclear"])
        far = np.array([[.4, .3, .5, .4]])  # ends far beyond the strip
        pred = np.concatenate([good, un, far])
        found.append(dict(image=m["image"], pred=pred, truth=good, conf=np.linspace(.9, .5, len(pred))))
    done = T.prepared(items, found, 0.9, 0.5)
    r = M.evaluate(done, 0.1, resamples=1)
    assert r["ap"] == 1 and r["false_positives"] == 0 and r["true_positives"] == 117


def test_a_wrong_box_in_the_strip_counts():
    im = dict(pred=np.array([[.4, .6, .5, .7]]), conf=np.array([.9]), truth=np.zeros((0, 4)))
    assert len(T.in_strip([im])[0]["conf"]) == 1
