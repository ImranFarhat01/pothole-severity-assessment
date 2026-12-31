import numpy as np

import smooth_test as S


def test_verdict_needs_all_three_rules():
    gain = lambda low, *sets: dict(ci95=[low, .1], sets=[dict(gain=g) for g in sets])
    assert S.verdict(gain(.01, .05, -.02), .05)
    assert not S.verdict(gain(-.01, .05, .05), 0)
    assert not S.verdict(gain(.01, .05, -.03), 0)
    assert not S.verdict(gain(.01, .05, .05), .06)


def test_photos_close_in_time_by_one_person_form_a_group():
    names = ["20220820_09_00_00_000_000_A_F_1_1.jpg", "20220820_09_09_00_000_000_A_F_1_1.jpg",
             "20220820_09_30_00_000_000_A_F_1_1.jpg", "20220820_09_00_00_000_000_B_F_1_1.jpg"]
    g = S.shooting_groups(names)
    assert g[names[0]] == g[names[1]] and len(set(g.values())) == 3


def test_only_big_photos_are_shrunk():
    small, big = np.zeros((720, 1280, 3), np.uint8), np.zeros((3000, 4000, 3), np.uint8)
    assert S.shrink_smoothly(small) is small
    assert S.shrink_smoothly(big).shape == (960, 1280, 3)
