"""The one final test of the second round. Rules: README_SECOND.md, "The final test".

  python final_second.py detect FOLDER MODEL [whole]    save every box of one model on both tests
  python final_second.py score FOLDER                   score all models once everything is saved

FOLDER holds: models/*.pt, second_compare.json (thresholds chosen on validation photos),
roadab/ (photos, HEIC files turned into JPG, and the layer_*.csv files) and
brazil/ (metadata.csv, labels/test/*.txt, images/*.jpg).
"""
import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import metrics as M
import run

OLD, NEW = ("gentle", "gentle-2", "gentle-3"), ("halves-india", "halves-india-2", "halves-india-3")
UNCLEAR = ("Surface depression", "Road patch failure")
MIN_SIDE, PART, RESAMPLES = 800, 200, 2000
PLACES = run.HERE / "splits" / "roadab_places.csv"


def box(r):
    return tuple(float(r[k]) for k in ("x_centre", "y_centre", "width_scaled", "height_scaled"))


def roadab(folder):
    found = defaultdict(list)
    with open(folder / "roadab" / "layer_1_annotation_metadata.csv", newline="") as f:
        for r in csv.DictReader(f):
            found[r["image_id"]].append((r["abnormality_type"], box(r)))
    with open(PLACES, newline="") as f:
        place = {r["image"]: r["place"] for r in csv.DictReader(f)}
    with open(folder / "roadab" / "layer_0_raw_image_metadata.csv", newline="") as f:
        photos = list(csv.DictReader(f))
    file = {p.name.split(".")[0]: str(p) for p in (folder / "roadab" / "images").iterdir()}
    return [dict(image=file[r["image_id"]], cluster=place[r["image_id"]],
                 kind="damage" if found[r["image_id"]] else "no damage",
                 large=max(int(r["resolution_width"]), int(r["resolution_height"])) >= MIN_SIDE,
                 boxes=[b for t, b in found[r["image_id"]] if t == "Pothole"],
                 unclear=[b for t, b in found[r["image_id"]] if t in UNCLEAR]) for r in photos]


def brazil(folder):
    out = []
    with open(folder / "brazil" / "metadata.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test":
                lines = (folder / "brazil" / "labels" / "test" / f"{r['image_id']}.txt").read_text().splitlines()
                boxes = [tuple(map(float, s.split())) for s in lines if s.strip()]
                out.append(dict(image=str(folder / "brazil" / "images" / f"{r['image_id']}.jpg"), kind="brazil",
                                cluster=r["recording"], large=True, unclear=[], boxes=[b[1:] for b in boxes if b[0] == 0]))
    return out


TESTS = {"RoadAb-India": roadab, "Brazil": brazil}


def way(model, whole):
    return f"{model}, {'whole photo' if whole else 'halves'}" if model in OLD else model


def detect(folder, model, whole):
    """Saves in parts, so a stopped run continues. Nothing is scored or shown here."""
    from second import predict
    choice = json.loads((folder / "second_compare.json").read_text())["scores"][way(model, whole)]
    weights = folder / "models" / f"{model}.pt"
    assert run.sha(weights) == choice["sha256"], "not the model that was compared"
    for name, load in TESTS.items():
        items = load(folder)
        for i in range(0, len(items), PART):
            out = folder / "boxes" / f"{way(model, whole)} {name} {i:05d}.pkl"
            if not out.exists():
                out.parent.mkdir(exist_ok=True)
                found = predict(weights, items[i:i + PART], run.MODELS["gentle"]["imgsz"], not whole)
                out.with_suffix(".part").write_bytes(pickle.dumps(found))
                out.with_suffix(".part").rename(out)


def corners(boxes):
    b = np.array(boxes, float).reshape(-1, 4)
    return np.hstack([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2])


def ignore(images, unclear, iou=0.5):
    """Drop boxes that hit no pothole and lie at least half inside unclear damage: neither right nor wrong."""
    out = []
    for im, u in zip(images, unclear):
        u, p = corners(u), im["pred"]
        size = np.clip(np.minimum(p[:, None, 2:], u[None, :, 2:]) - np.maximum(p[:, None, :2], u[None, :, :2]), 0, None)
        share = size.prod(2) / np.maximum((p[:, 2:] - p[:, :2]).prod(1), 1e-12)[:, None]
        keep = M.match(im, iou) | ~(share >= 0.5).any(1)
        out.append({**im, "pred": p[keep], "conf": im["conf"][keep]})
    return out


def difference(new, old, iou=0.5, resamples=RESAMPLES):
    """Average AP of the new runs minus that of the old runs, with a 95% range over places."""
    tables = [M.table(images, iou) for images in (*new, *old)]
    ids, member = np.unique([im["cluster"] for im in new[0]], return_inverse=True)

    def gap(w):
        ap = [M.average_precision(t["conf"], t["hit"], (w * t["n_truth"]).sum(), w[t["owner"]]) for t in tables]
        return np.mean(ap[:len(new)]) - np.mean(ap[len(new):])

    rng = np.random.default_rng(0)
    draws = [gap(np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))[member].astype(float))
             for _ in range(resamples)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return dict(difference=round(float(gap(np.ones(len(member)))), 4), ci95=[round(float(low), 4), round(float(high), 4)])


def better(d):
    """The rule: the new average is higher and the whole 95% range is above zero."""
    return d["difference"] > 0 and d["ci95"][0] > 0


def score(folder):
    choice = json.loads((folder / "second_compare.json").read_text())["scores"]
    ways = [way(m, w) for w in (True, False) for m in OLD] + list(NEW)
    groups = {"old, whole photo": ways[:3], "old, halves": ways[3:6], "new": ways[6:]}
    out = dict(rule="new better on RoadAb-India large photos, 95% range of the AP50 difference above zero")
    for name, load in TESTS.items():
        items, raw = load(folder), {}
        for w in ways:
            found = [im for i in range(0, len(items), PART)
                     for im in pickle.loads((folder / "boxes" / f"{w} {name} {i:05d}.pkl").read_bytes())]
            assert [f["image"] for f in found] == [m["image"] for m in items]
            found = [{**f, "kind": m["kind"], "cluster": m["cluster"]} for f, m in zip(found, items)]
            raw[w] = M.merge_doubles(found, choice[w]["overlap"])
        views = {"main": (True, True), "all photos": (False, True), "strict": (True, False)} if name != "Brazil" else {"main": (False, False)}
        for view, (large, lenient) in views.items():
            use = [k for k, m in enumerate(items) if m["large"] or not large]
            for iou in (0.5, 0.1):
                sets = {w: [raw[w][k] for k in use] for w in ways}
                if lenient:
                    sets = {w: ignore(s, [items[k]["unclear"] for k in use], iou) for w, s in sets.items()}
                runs = {w: M.evaluate(s, choice[w]["threshold"], iou) for w, s in sets.items()}
                for w, s in sets.items():
                    runs[w]["false_alarms_by_kind"] = M.false_alarms_by_kind(s, choice[w]["threshold"])
                    runs[w]["recall_by_size"] = M.recall_by_size(s, choice[w]["threshold"], iou)
                keys = ("ap", "precision", "recall", "f1", "image_recall", "false_alarm_rate", "image_balanced_accuracy")
                mean = {g: {k: [round(f([runs[w][k] or 0 for w in ws]), 4) for f in (np.mean, min, max)] for k in keys}
                        for g, ws in groups.items()}
                gap = {g: difference([sets[w] for w in groups["new"]], [sets[w] for w in groups[g]], iou)
                       for g in ("old, whole photo", "old, halves")}
                out[f"{name}, {view}, IoU {iou}"] = dict(average_low_high=mean, new_minus=gap, runs=runs)
    out["new_is_better"] = better(out["RoadAb-India, main, IoU 0.5"]["new_minus"]["old, whole photo"])
    (folder / "final_second.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        if isinstance(v, dict):
            print(k, json.dumps(dict(average_low_high=v["average_low_high"], new_minus=v["new_minus"]), indent=1))
    print("New detector better by the rule:", out["new_is_better"])


if __name__ == "__main__":
    folder = Path(sys.argv[2])
    if sys.argv[1] == "detect":
        detect(folder, sys.argv[3], sys.argv[4:] == ["whole"])
    else:
        score(folder)
