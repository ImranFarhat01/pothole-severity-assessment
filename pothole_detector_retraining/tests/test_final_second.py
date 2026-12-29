import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import final_second as F  # noqa: E402


def photo(truth, pred, conf, cluster="a"):
    return dict(truth=np.array(truth, float).reshape(-1, 4), pred=np.array(pred, float).reshape(-1, 4),
                conf=np.array(conf, float), kind="damage", cluster=cluster)


def test_unclear_damage_is_ignored_but_hits_and_real_false_alarms_stay():
    hit, on_depression, elsewhere = [0, 0, .2, .2], [.5, .5, .6, .6], [.8, .8, .9, .9]
    im = photo([hit], [hit, on_depression, elsewhere], [.9, .8, .7])
    [out] = F.ignore([im], [[(.55, .55, .2, .2), (.1, .1, .4, .4)]])  # the second one covers the pothole too
    assert out["pred"].tolist() == [hit, elsewhere] and out["conf"].tolist() == [.9, .7]
    [same] = F.ignore([im], [[]])
    assert len(same["pred"]) == 3


def test_difference_is_paired_and_the_rule_needs_the_whole_range():
    good = [photo([[0, 0, .2, .2]], [[0, 0, .2, .2]], [.9], str(i)) for i in range(30)]
    bad = [photo([[0, 0, .2, .2]], [[.5, .5, .7, .7]], [.9], str(i)) for i in range(30)]
    d = F.difference([good] * 3, [bad] * 3, resamples=50)
    assert d == dict(difference=1.0, ci95=[1.0, 1.0]) and F.better(d)
    assert F.difference([good] * 3, [good] * 3, resamples=50)["ci95"] == [0, 0]
    assert not F.better(dict(difference=.02, ci95=[-.01, .05]))
