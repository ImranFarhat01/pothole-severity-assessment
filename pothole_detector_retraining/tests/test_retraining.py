import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from labels import guess_pothole_class, read_rdd  # noqa: E402
from lookalikes import describe, find_leaks, same_place  # noqa: E402
from make_split import make_split  # noqa: E402
from metrics import average_precision, choose_thresholds, evaluate, match  # noqa: E402
from prepare import drop_numbered_neighbours  # noqa: E402

SAMPLES = sorted((ROOT.parent / "streamlit_app" / "samples").glob("*.jpg"))


def image(truth, pred, conf, kind="pothole", cluster="a"):
    return dict(truth=np.array(truth, float).reshape(-1, 4), pred=np.array(pred, float).reshape(-1, 4),
                conf=np.array(conf, float), kind=kind, cluster=cluster)


A, B = [0, 0, .2, .2], [.5, .5, .7, .7]


def test_second_box_on_same_pothole_is_a_false_alarm():
    assert match(image([A], [A, A], [.6, .9]), .5).tolist() == [False, True]


def test_average_precision_by_hand():
    # hit, miss, hit out of 2: precision 1 up to recall 0.5, then 2/3
    ap = average_precision(np.array([.9, .8, .7]), np.array([True, False, True]), 2)
    assert ap == pytest.approx(.5 * 1 + .5 * 2 / 3)


def test_evaluate_counts_and_rates():
    r = evaluate([image([A, B], [A], [.9], cluster="a"), image([], [A], [.8], "clean", "b"),
                  image([], [A], [.1], "clean", "c")], .5, resamples=50)
    assert (r["true_positives"], r["false_positives"], r["missed"]) == (1, 1, 1)
    assert (r["precision"], r["recall"], r["false_alarm_rate"]) == (.5, .5, .5)
    assert r["image_accuracy"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["image_balanced_accuracy"] == .75


def test_thresholds_follow_validation():
    val = [image([A], [A], [.6]), image([], [B], [.4], "clean")]
    t = choose_thresholds(val, max_false_alarm=0)
    assert .4 < t["balanced"] <= .6 and .4 < t["low_alarm"] <= .6


def test_pothole_class_found_from_file_names():
    box = [.5, .5, .1, .1]
    labels = {f"PotHoles_{i}.jpg": [(1, box)] for i in range(10)}
    labels |= {f"SB__{i}.jpg": [(0, box)] for i in range(10)}
    labels |= {f"UnPavedRoad__{i}.jpg": [(2, box)] for i in range(10)}
    assert guess_pothole_class(labels)[0] == 1
    assert guess_pothole_class({k: [(0, box)] for k in labels})[0] is None


def test_pothole_class_found_with_the_mixed_labels_of_the_real_data():
    box, labels = [.5, .5, .1, .1], {}
    shares = {"PotHoles_": (.122, .692, .265), "SB__": (.985, .015, 0), "UnPavedRoad__": (.061, .232, .718)}
    for family, share in shares.items():
        for i in range(1000):
            rows = [(c, box) for c in range(3) if (i + 311 * c) % 1000 < share[c] * 1000]
            labels[f"{family}{i}.jpg"] = rows
    assert guess_pothole_class(labels)[0] == 1


def test_committed_split_is_what_the_script_makes():
    with open(ROOT / "splits" / "split_v1.csv", newline="") as f:
        rows = [(r["source"], r["image"], r["split"]) for r in csv.DictReader(f)]
    assert len({r[:2] for r in rows}) == len(rows) == 7706 + 4462
    count = Counter((s, sp) for s, _, sp in rows)
    assert count["rdd", "test"] == 1541 and count["rdd", "val"] == 771
    names = [n for s, n, _ in rows if s == "ir"]
    assert make_split([], [], names) == sorted(r for r in rows if r[0] == "ir")


def test_neighbouring_numbers_leave_training():
    recs = [dict(source="ir", name=f"PotHoles_{i}.jpg", split="test" if i == 10 else "train") for i in range(20)]
    keep, dropped = drop_numbered_neighbours(recs)
    assert dropped == 6 and all(r["split"] == "test" or abs(r["seq"][1] - 10) > 3 for r in keep)


def test_xml_boxes_are_clipped_and_other_damage_kept_apart(tmp_path):
    obj = "<object><name>{}</name><bndbox><xmin>{}</xmin><ymin>10</ymin><xmax>{}</xmax><ymax>20</ymax></bndbox></object>"
    f = tmp_path / "a.xml"
    f.write_text("<annotation><size><width>100</width><height>100</height></size>"
                 + obj.format("D40", 90, 120) + obj.format("D40", 5, 5) + obj.format("D20", 1, 9) + "</annotation>")
    boxes, others = read_rdd(f, None)
    assert boxes == [pytest.approx([.95, .15, .1, .1])] and others == {"D20"}


def forward(img, zoom=1.25, light=0.85):
    """Rough stand-in for the same road a moment later: closer, shifted and darker."""
    h, w = img.shape[:2]
    m = np.float32([[zoom, 0, -w * (zoom - 1) / 2 + 9], [0, zoom, -h * (zoom - 1) * .6]])
    return np.clip(cv2.warpAffine(img, m, (w, h)) * light, 0, 255).astype(np.uint8)


def test_same_place_matches_and_different_places_do_not(tmp_path):
    first = [describe(p) for p in SAMPLES]
    for p, d in zip(SAMPLES, first):
        cv2.imwrite(str(tmp_path / p.name), forward(cv2.imread(str(p))))
        assert same_place(d, describe(tmp_path / p.name)), p.name
    assert not any(same_place(first[i], first[j]) for i in range(len(first)) for j in range(i))


def test_leak_is_removed_from_train_not_test(tmp_path):
    cv2.imwrite(str(tmp_path / "next.jpg"), forward(cv2.imread(str(SAMPLES[0]))))
    paths = [SAMPLES[0], tmp_path / "next.jpg", *SAMPLES[1:]]
    vectors = np.eye(len(paths), dtype=np.float32)
    assert find_leaks(paths, ["test", "train", "train", "train", "val", "val"], vectors) == {1: 0}
