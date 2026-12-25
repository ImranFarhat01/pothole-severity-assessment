import csv
import hashlib
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from labels import guess_pothole_class, read_rdd  # noqa: E402
from lookalikes import describe, same_place  # noqa: E402
from make_split import make_split  # noqa: E402
from metrics import average_precision, choose_thresholds, evaluate, match, merge_doubles  # noqa: E402
from places import SHARES, choose_groups, deal, related, split_by_place  # noqa: E402
from prepare import SPLIT_FILE, has_overlay  # noqa: E402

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


def test_double_boxes_are_merged():
    inner = [.02, .02, .2, .2]
    out = merge_doubles([image([A], [inner, A, B], [.6, .9, .5])], .45)[0]
    assert out["conf"].tolist() == [.9, .5]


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


def test_places_stay_in_one_split(tmp_path):
    rng = np.random.default_rng(0)
    records = []
    for i in range(60):  # 20 places, 3 photos each
        if i % 3 == 0:
            scene = cv2.resize(rng.integers(40, 210, (40, 40, 3), np.uint8), (400, 400), interpolation=cv2.INTER_CUBIC)
        path = tmp_path / f"{i}.jpg"
        cv2.imwrite(str(path), forward(scene, 1 + .1 * (i % 3), 1))
        source = "rdd" if i < 30 else "ir"
        records.append(dict(source=source, name=path.name, path=path, boxes=[1] if i % 2 else []))
    facts, _ = split_by_place(records, np.eye(60, dtype=np.float32), random_pairs=50)
    where = [{r["split"] for r in records[i:i + 3]} for i in range(0, 60, 3)]
    assert all(len(s) == 1 for s in where)
    assert {r["split"] for r in records} == {"train", "val", "test"}
    assert facts["rdd"]["random_pairs_matching"].endswith("of 50")


def test_long_chains_use_a_stricter_strength():
    weak, strong = dict(corr=0, inliers=30), dict(corr=0, inliers=90)
    links = {(i, i + 1): weak for i in range(199)}
    links[0, 1] = strong
    groups, strength, _ = choose_groups(200, links)
    assert strength == 35 and groups[0] == groups[1] and len(set(groups)) == 199


def test_big_places_go_to_train():
    split = deal([0] * 30 + list(range(30, 300)), [True] * 300, SHARES["rdd"], random.Random(0))
    assert set(split[:30]) == {"train"}
    assert 50 <= split.count("test") <= 70 and 20 <= split.count("val") <= 40


def test_related_photos_share_a_cluster(tmp_path):
    cv2.imwrite(str(tmp_path / "next.jpg"), forward(cv2.imread(str(SAMPLES[0]))))
    g = related([*SAMPLES, tmp_path / "next.jpg"], np.eye(len(SAMPLES) + 1, dtype=np.float32))
    assert g[0] == g[-1] and len(set(g)) == len(SAMPLES)


def test_drawn_label_box_is_found(tmp_path):
    img = cv2.imread(str(SAMPLES[0]))
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (int(.165 * w), int(.12 * h)), (255, 255, 255), -1)
    cv2.imwrite(str(tmp_path / "o.jpg"), img)
    assert has_overlay(tmp_path / "o.jpg") and not any(map(has_overlay, SAMPLES))


def test_locked_split_keeps_every_place_in_one_split():
    with open(SPLIT_FILE, newline="") as f:
        rows = list(csv.DictReader(f))
    places = {}
    for r in rows:
        if r["split"] != "unused":
            places.setdefault(r["place"], set()).add(r["split"])
    assert all(len(s) == 1 for s in places.values())
    assert hashlib.sha256(SPLIT_FILE.read_bytes()).hexdigest().startswith("56094afa02b59cce")


def test_later_model_must_beat_the_current_best():
    from run import pick_model
    assert pick_model({"small": .394, "gentle": .447}) == "gentle"
    assert pick_model({"small": .394, "gentle": .4469, "cracks": .4768}) == "gentle"
    assert pick_model({"small": .394, "gentle": .4469, "cracks": .4769}) == "cracks"
    assert pick_model({"small": .394, "cracks": .41}) == "small"


def make_rdd(tmp_path):
    """Three photos: one each for train, val and test. The training one has a crack and an unknown code."""
    import json
    rdd, base = tmp_path / "RDD" / "India" / "train", tmp_path / "base"
    for d in (rdd / "images", rdd / "annotations" / "xmls", tmp_path / "Dataset3Class", base):
        d.mkdir(parents=True)
    box = "<bndbox><xmin>10</xmin><ymin>20</ymin><xmax>30</xmax><ymax>60</ymax></bndbox>"
    codes = {"train": ("D40", "D20", "D00", "D43"), "val": ("D40", "D10"), "test": ("D40",)}
    rows, manifest = ["source,image,split,place"], []
    for i, (split, names) in enumerate(codes.items()):
        cv2.imwrite(str(rdd / "images" / f"India_{i}.jpg"), np.full((100, 100, 3), 40 * i, np.uint8))
        (rdd / "annotations" / "xmls" / f"India_{i}.xml").write_text(
            "<a><size><width>100</width><height>100</height></size>"
            + "".join(f"<object><name>{n}</name>{box}</object>" for n in names) + "</a>")
        boxes, others = read_rdd(rdd / "annotations" / "xmls" / f"India_{i}.xml", None)
        assert boxes == [pytest.approx([.2, .4, .2, .4])] and others == set(names) - {"D40"}
        rows.append(f"rdd,India_{i}.jpg,{split},p{i}")
        manifest.append(dict(image=f"images/{split}/rdd_India_{i}.jpg", source="rdd", split=split, boxes=boxes))
    (tmp_path / "split.csv").write_text("\n".join(rows))
    (base / "manifest.json").write_text(json.dumps(manifest))
    return base


def test_crack_folder_keeps_the_split_and_leaves_out_test_photos(tmp_path, monkeypatch):
    import cracks
    base, out = make_rdd(tmp_path), tmp_path / "out"
    monkeypatch.setattr(cracks, "SPLIT_FILE", tmp_path / "split.csv")
    cracks.add_cracks(tmp_path, base, out)
    assert {p.relative_to(out).as_posix() for p in out.rglob("*.jpg")} == {
        "images/train/rdd_India_0.jpg", "images/val/rdd_India_1.jpg"}
    classes = [line[0] for line in (out / "labels/train/rdd_India_0.txt").read_text().splitlines()]
    assert classes == ["0", "2", "1"]


def test_crack_folder_refuses_a_changed_split(tmp_path, monkeypatch):
    import cracks
    base = make_rdd(tmp_path)
    split = tmp_path / "split.csv"
    split.write_text(split.read_text().replace("India_2.jpg,test", "India_2.jpg,train"))
    monkeypatch.setattr(cracks, "SPLIT_FILE", split)
    with pytest.raises(SystemExit, match="test photo"):
        cracks.add_cracks(tmp_path, base, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_repeats_differ_only_in_their_random_start():
    from argparse import Namespace

    from run import REPEATS, settings
    get = lambda m: settings(Namespace(model=m, batch=None))
    for first, others in REPEATS.items():
        seeds = [get(m).pop("seed") for m in (first, *others)]
        assert seeds == [0, 1, 2]
        assert all({**get(m), "seed": 0} == get(first) for m in others)


def test_last_recipe_is_judged_by_averages():
    from run import judge_abroad
    make = lambda **ap: {k.replace("_", "-"): dict(validation=dict(ap=v)) for k, v in ap.items()}
    ours = dict(gentle=.44, gentle_2=.41, gentle_3=.41)  # average 0.42
    assert judge_abroad("gentle", make(**ours)) == ("gentle", None)
    with pytest.raises(SystemExit, match="abroad-2, abroad-3"):
        judge_abroad("gentle", make(**ours, abroad=.6))
    # one lucky run is not enough
    assert judge_abroad("gentle", make(**ours, abroad=.50, abroad_2=.42, abroad_3=.42))[0] == "gentle"
    assert judge_abroad("gentle", make(**ours, abroad=.45, abroad_2=.45, abroad_3=.45))[0] == "abroad"


def test_download_retries_checks_and_resumes(tmp_path, monkeypatch):
    import zlib

    import abroad
    data, squeeze = b"photo" * 50, zlib.compressobj(wbits=-15)
    packed = squeeze.compress(data) + squeeze.flush()
    row = dict(image="a.jpg", start="7", size=str(len(packed)), md5=hashlib.md5(data).hexdigest())
    calls = []

    class Flaky:
        def read(self, start, size):
            calls.append((start, size))
            if len(calls) == 1:
                raise OSError("connection lost")
            return b"damaged" if len(calls) == 2 else packed

    monkeypatch.setattr(abroad.time, "sleep", lambda s: None)
    abroad.fetch(row, tmp_path, Flaky())
    assert (tmp_path / "a.jpg").read_bytes() == data and calls == [(7, len(packed))] * 3
    abroad.fetch(row, tmp_path, Flaky())
    assert len(calls) == 3  # already there, so nothing is fetched


def test_photos_of_a_known_place_are_found():
    from abroad import seen_before
    v = np.eye(len(SAMPLES), dtype=np.float32)
    assert seen_before(SAMPLES[:1], SAMPLES, np.vstack([v[:1], v])) == [0]
    assert seen_before(SAMPLES[:1], SAMPLES[1:], np.vstack([v[:1], v[1:]])) == []


def test_changed_photos_keep_their_boxes_in_place():
    from indian_roads_check import cut_bars, shrink
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, 20:80] = 120  # black bars left and right
    img[40:60, 50:70] = (0, 0, 255)
    for change, size in ((cut_bars, 20 * 20), (shrink, 7 * 7)):
        out, [(cx, cy, w, h)] = change(img, [[.6, .5, .2, .2]])
        H, W = out.shape[:2]
        y1, y2, x1, x2 = (round(v) for v in ((cy - h / 2) * H, (cy + h / 2) * H, (cx - w / 2) * W, (cx + w / 2) * W))
        red = (out[..., 2] > 200) & (out[..., 1] < 60)
        assert red[max(y1 - 1, 0):y2 + 1, max(x1 - 1, 0):x2 + 1].sum() == red.sum() > .5 * size
    assert cut_bars(img, [])[0].shape == (100, 60, 3)
