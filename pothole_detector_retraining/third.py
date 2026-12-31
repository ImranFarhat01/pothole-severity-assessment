"""Third round: score the detector trained on more Indian roads and look-alikes. Rules: README_THIRD.md.

  python third.py choose WORK          lock confidence and overlap of every model on validation photos
  python third.py detect WORK MODEL    save every box of one model on the fresh test photos
  python third.py score WORK           score all models once everything is saved

WORK holds models/*.pt, view/ (the forward view of every photo in splits/third_test.csv, made with
village_road.view) and val/ (rdd/, brazil/ and village/, each with images/*.jpg and labels/*.txt).
The training itself runs in third_kaggle.py. The photos are not in this repository.
"""
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import final_second as F
import metrics as M
import run
import village_road as V

NEAR, FAR = 4.7, 12  # the marked strip, in metres ahead
SECOND, FIRST = F.NEW, F.OLD
THIRD = ("third", "third-2", "third-3")
SPLITS = run.HERE / "splits"
GROUPS = {"third": THIRD, "second": SECOND, "first": FIRST}


def cut_wide(model):
    return model not in FIRST  # the first detector searches whole photos, as in the earlier tests


def test_items(work):
    marks = json.loads((SPLITS / "third_marks.json").read_text())
    share = lambda boxes: [((a + c) / 2 / V.W, (b + d) / 2 / V.H, (c - a) / V.W, (d - b) / V.H) for a, b, c, d in boxes]
    with open(SPLITS / "third_test.csv", newline="") as f:
        return [dict(image=str(Path(work) / "view" / f"{r['photo']}.jpg"), cluster=r["road"], by=r["by"], part=r["part"],
                     kind="damaged" if r["looks_damaged"] == "1" else "other", boxes=share(marks["potholes"].get(r["photo"], [])),
                     unclear=share(marks["unclear"].get(r["photo"], []))) for r in csv.DictReader(f) if r["photo"] not in marks["left_out"]]


def in_strip(images, iou=0.5):
    """Only boxes whose lower edge is in the marked strip count, or that match a marked pothole."""
    top, bottom = V.row(FAR) / V.H, V.row(NEAR) / V.H
    out = []
    for im in images:
        low = im["pred"][:, 3]
        keep = ((low >= top) & (low <= bottom)) | M.match(im, iou)
        out.append({**im, "pred": im["pred"][keep], "conf": im["conf"][keep]})
    return out


def val_items(work, name):
    out = []
    for p in sorted((Path(work) / "val" / name / "images").glob("*.jpg")):
        rows = [tuple(map(float, s.split())) for s in (p.parents[1] / "labels" / f"{p.stem}.txt").read_text().splitlines()]
        out.append(dict(image=str(p), kind=name, cluster=p.stem, boxes=[r[1:] for r in rows if r[0] == 0]))
    return out


def choose(work):
    """The same photos and the same way for every model: the overlap with the best AP50, then the best average F1."""
    from second import predict, score as best
    out = {}
    for m in (*THIRD, *SECOND, *FIRST):
        w = work / "models" / f"{m}.pt"
        s = best({n: predict(w, val_items(work, n), 640, cut_wide(m)) for n in ("rdd", "brazil", "village")})
        out[m] = dict(sha256=run.sha(w), **s)
        print(m, s["overlap"], s["threshold"], {n: s[n]["ap"] for n in ("rdd", "brazil", "village")})
    (work / "third_choice.json").write_text(json.dumps(out, indent=1))


def detect(work, model):
    from second import predict
    weights = work / "models" / f"{model}.pt"
    assert run.sha(weights) == json.loads((work / "third_choice.json").read_text())[model]["sha256"], "not the model that was locked"
    (work / "boxes").mkdir(exist_ok=True)
    (work / "boxes" / f"{model}.pkl").write_bytes(pickle.dumps(predict(weights, test_items(work), 640, cut_wide(model))))


def prepared(items, found, overlap, iou):
    images = [{**f, "kind": m["kind"], "cluster": m["cluster"]} for f, m in zip(found, items)]
    return F.ignore(in_strip(M.merge_doubles(images, overlap), iou), [m["unclear"] for m in items], iou)


def score(work):
    items, choice = test_items(work), json.loads((work / "third_choice.json").read_text())
    raw = {m: pickle.loads((work / "boxes" / f"{m}.pkl").read_bytes()) for g in GROUPS.values() for m in g}
    for found in raw.values():
        assert [Path(f["image"]).name for f in found] == [Path(m["image"]).name for m in items]
    views = {"all": lambda m: True, "damaged roads": lambda m: m["kind"] == "damaged", "other roads": lambda m: m["kind"] == "other"}
    views.update({f"photos by {p}": (lambda m, p=p: m["by"] == p) for p in sorted({m["by"] for m in items})})
    out = dict(rule="third better than second on all test photos, whole 95% range of the AP50 gain above zero")
    for iou in (0.5, 0.3):
        sets = {m: prepared(items, raw[m], choice[m]["overlap"], iou) for m in raw}
        for view, inside in views.items():
            use = [k for k, m in enumerate(items) if inside(m)]
            if iou != 0.5 and view != "all":
                continue
            part = {m: [s[k] for k in use] for m, s in sets.items()}
            runs = {m: M.evaluate(s, choice[m]["threshold"], iou) for m, s in part.items()}
            keys = ("ap", "precision", "recall", "f1", "false_alarm_rate")
            mean = {g: {k: round(float(np.mean([runs[m][k] or 0 for m in ms])), 4) for k in keys}
                    | {"false_boxes_per_photo": round(float(np.mean([runs[m]["false_positives"] / len(use) for m in ms])), 4)}
                    for g, ms in GROUPS.items()}
            gain = {g: F.difference([part[m] for m in THIRD], [part[m] for m in GROUPS[g]], iou) for g in ("second", "first")} \
                if sum(len(items[k]["boxes"]) for k in use) else None
            out[f"{view}, IoU {iou}"] = dict(photos=len(use), potholes=sum(len(items[k]["boxes"]) for k in use),
                                             average=mean, third_minus=gain, runs=runs)
    out["third_is_better"] = F.better(out["all, IoU 0.5"]["third_minus"]["second"])
    (work / "third.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        print(k, json.dumps({a: b for a, b in v.items() if a != "runs"}, indent=1) if isinstance(v, dict) else v)


if __name__ == "__main__":
    dict(choose=choose, detect=detect, score=score)[sys.argv[1]](Path(sys.argv[2]), *sys.argv[3:])
