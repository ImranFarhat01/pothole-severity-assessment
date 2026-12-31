"""Does shrinking big photos smoothly help the app's detector? Rules: README_SMOOTH.md.

  python smooth_test.py detect WORK PART PARTS   search one part of the photos both ways (one at a time, YOLO uses all cores)
  python smooth_test.py score WORK               score once every part is saved

WORK holds: cmird/ and datacluster/ (the unpacked Kaggle zips), lists/ (all_boxes_judged.csv,
photos_kept.csv, cmird_indian_frames.csv) and gentle.pt.
"""
import csv
import json
import pickle
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

import metrics as M
from final_second import ignore

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "unified_pothole_pipeline" / "scripts"))
CONFIDENCE, OVERLAP, RESAMPLES = 0.15, 0.35, 2000  # the app's own settings
MAX_LOSS, MAX_MORE_ALARMS = 0.02, 0.05
SMOOTH_SIDE = 1280  # longest side in pixels after the smooth shrink
SETS, WAYS = ("CMIRD", "DataCluster"), ("now", "smooth")


def shrink_smoothly(img):
    """A smaller copy of a big photo, with nearby pixels averaged."""
    import cv2
    scale = SMOOTH_SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def shooting_groups(names, minutes=10):
    """DataCluster file names hold date, time and person. Photos close in time by one person form a group."""
    seen = defaultdict(list)
    for n in names:
        when, person = re.match(r"(\d{8}_\d\d_\d\d_\d\d)_\d+_\d+_([A-Za-z0-9]+)_", n).groups()
        seen[person].append((datetime.strptime(when, "%Y%m%d_%H_%M_%S"), n))
    out = {}
    for person, shots in seen.items():
        group, last = 0, None
        for when, n in sorted(shots):
            group += last is not None and (when - last).total_seconds() > 60 * minutes
            out[n], last = f"{person} {group}", when
    return out


def published(path, source):
    """Pothole boxes as the makers of the set drew them (centre, size, as shares of the photo)."""
    if source == "CMIRD":  # class 7 is pothole
        label = Path(str(path).replace("/images/", "/detection-object/labels/")).with_suffix(".txt")
        rows = [r.split() for r in label.read_text().splitlines() if r.strip()] if label.exists() else []
        return [tuple(map(float, r[1:5])) for r in rows if int(float(r[0])) == 7]
    return None  # sideways photos make these unsafe, so the judged list's positions are used


def photos(work):
    judged = defaultdict(list)
    for r in read(work / "lists" / "all_boxes_judged.csv"):
        judged[r["source"], Path(r["photo_in_zip"]).name].append((r["verdict"], tuple(float(r[k]) for k in ("cx", "cy", "w", "h"))))
    clean_view = {(r["source"], Path(r["photo_in_zip"]).name) for r in read(work / "lists" / "photos_kept.csv") if r["unboxed_damage_seen"] != "yes"}
    files = {"CMIRD": {}, "DataCluster": {}}
    for source, folder in (("CMIRD", "cmird"), ("DataCluster", "datacluster")):
        for p in sorted((work / folder).rglob("*.jpg")):
            files[source].setdefault(p.name, p)
    names = [n for s, n in judged if s == "DataCluster"]
    group = shooting_groups(names)
    out = []

    def add(source, name, cluster, boxes, main):
        pick = lambda *v: [b for verdict, b in boxes if verdict in v]
        drawn = published(files[source][name], source)
        out.append(dict(source=source, image=str(files[source][name]), cluster=cluster, main=main,
                        boxes=pick("keep"), unclear=pick("ignore"),
                        published=[b for _, b in boxes] if drawn is None else drawn))

    for n in sorted(names):
        add("DataCluster", n, group[n], judged["DataCluster", n], ("DataCluster", n) in clean_view)
    free = 0
    for r in read(work / "lists" / "cmird_indian_frames.csv"):
        n = r["photo"] + ".jpg"
        if int(r["pothole_boxes"]):
            add("CMIRD", n, r["video"], judged["CMIRD", n], ("CMIRD", n) in clean_view)
        else:
            free += 1
            if free % 3 == 1:
                add("CMIRD", n, r["video"], [], True)
    return out


def detect(work, part, parts):
    import cv2
    from ultralytics import YOLO
    from unified_pipeline import MIN_BOX_PX
    models = {"app": YOLO(str(ROOT / "unified_pothole_pipeline" / "models" / "best_pothole_model.pt")),
              "gentle": YOLO(str(work / "gentle.pt"))}
    out = {}
    for i, m in list(enumerate(photos(work)))[part::parts]:
        img = cv2.imread(m["image"])
        h, w = img.shape[:2]
        for way, view in (("now", img), ("smooth", shrink_smoothly(img))):
            for name, model in models.items():
                r = model.predict(view, conf=0.001, iou=OVERLAP, imgsz=640, classes=[0], verbose=False)[0].boxes
                b, c = r.xyxyn.numpy().astype(float).reshape(-1, 4), r.conf.numpy().astype(float)
                big = ((b[:, 2:] - b[:, :2]) * (w, h)).min(1, initial=np.inf) >= MIN_BOX_PX
                out[i, way, name] = (b[big], c[big], (w, h))
    (work / f"boxes_{part}.pkl").write_bytes(pickle.dumps(out))


def average_gain(sets):
    """sets: per photo set, the images found now and with smooth shrinking. AP50 gain averaged, with a 95% range."""
    draws, point, rng = [], [], np.random.default_rng(0)
    for now, smooth in sets:
        tables = [M.table(now), M.table(smooth)]
        ids, member = np.unique([im["cluster"] for im in now], return_inverse=True)

        def gain(w):
            a, b = (M.average_precision(t["conf"], t["hit"], (w * t["n_truth"]).sum(), w[t["owner"]]) for t in tables)
            return b - a

        point.append(gain(np.ones(len(member))))
        draws.append([gain(np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))[member].astype(float))
                      for _ in range(RESAMPLES)])
    rounded = lambda v: [round(float(x), 4) for x in np.nanpercentile(v, [2.5, 97.5])]
    return dict(average=round(float(np.mean(point)), 4), ci95=rounded(np.mean(draws, 0)),
                sets=[dict(gain=round(float(p), 4), ci95=rounded(d)) for p, d in zip(point, draws)])


def verdict(gain, more_alarms):
    return bool(gain["ci95"][0] > 0 and all(s["gain"] >= -MAX_LOSS for s in gain["sets"]) and more_alarms <= MAX_MORE_ALARMS)


def score(work):
    items, found = photos(work), {}
    for p in sorted(work.glob("boxes_*.pkl")):
        found.update(pickle.loads(p.read_bytes()))
    keys = ("images", "images_with_potholes", "true_potholes", "true_positives", "false_positives", "ap", "precision",
            "recall", "f1", "image_recall", "false_alarm_rate")
    out = {}
    for view, truth in (("main", "boxes"), ("as published", "published")):
        for model in ("app", "gentle"):
            pairs, table = [], {}
            for source in SETS:
                use = [i for i, m in enumerate(items) if m["source"] == source and (m["main"] or view != "main")]
                pair = []
                for way in WAYS:
                    images = []
                    for i in use:
                        t = np.array(items[i][truth], float).reshape(-1, 4)
                        b, c, _ = found[i, way, model]
                        images.append(dict(pred=b, conf=c, kind=source, cluster=items[i]["cluster"],
                                           truth=np.hstack([t[:, :2] - t[:, 2:] / 2, t[:, :2] + t[:, 2:] / 2])))
                    if view == "main":
                        images = ignore(images, [items[i]["unclear"] for i in use])
                    e = M.evaluate(images, CONFIDENCE)
                    table[f"{source}, {way}"] = {**{k: e[k] for k in keys}, "groups": len({im["cluster"] for im in images}),
                                                 "recall_by_size": M.recall_by_size(images, CONFIDENCE)}
                    pair.append(images)
                pairs.append(pair)
            g = average_gain(pairs)
            more = table["CMIRD, smooth"]["false_alarm_rate"] - table["CMIRD, now"]["false_alarm_rate"]
            out[f"{model}, {view}"] = dict(gain=g, more_false_alarms=round(more, 4), scores=table)
    main = out["app, main"]
    out["passed"] = verdict(main["gain"], main["more_false_alarms"])
    (work / "smooth_test.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    folder = Path(sys.argv[2])
    detect(folder, int(sys.argv[3]), int(sys.argv[4])) if sys.argv[1] == "detect" else score(folder)
