"""False alarms per km and share of real potholes found on the Brazil test drives.

  python count_road.py FOLDER          the folder of final_second.py, after `detect` (trains and runs nothing)
  python count_road.py FOLDER video    only the stricter confidences of README_VIDEO.md, an extra

Rules: README_SECOND.md, "Counting per km".
"""
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import final_second as F
import metrics as M

TOP, BOTTOM = 630 / 1080, 994 / 1080   # an object is counted in the photo where its lower edge is in this strip
STEP = {"5 m": 0.005, "3.3 m": 0.0033}  # km of road per photo: as published, and at 60 km/h by frame numbers
RESAMPLES = 2000


def in_strip(boxes, top=TOP):
    low = np.asarray(boxes, float).reshape(-1, 4)[:, 3]
    return (low >= top) & (low < BOTTOM)


def count(image, threshold, iou, top=TOP):
    """Real potholes in the strip, how many of them are found, false alarms in the strip."""
    k = image["conf"] >= threshold
    pred, conf, truth = image["pred"][k], image["conf"][k], np.asarray(image["truth"], float).reshape(-1, 4)
    overlap, found, hit = M.iou_matrix(pred, truth), np.zeros(len(truth), bool), np.zeros(len(pred), bool)
    for i in np.argsort(-conf, kind="stable"):
        free = np.where(found, -1, overlap[i])
        if len(free) and free.max() >= iou:
            found[int(np.argmax(free))] = hit[i] = True
    real = in_strip(truth, top)
    return real.sum(), (real & found).sum(), (~hit & in_strip(pred, top)).sum()


def keep(folder):
    """Highway photos, each video frame once."""
    seen, out = set(), []
    with open(folder / "brazil" / "metadata.csv", newline="") as f:
        for r in (r for r in csv.DictReader(f) if r["split"] == "test"):
            key = (r["recording"], r["source_frame"])
            out.append(r["scene"] == "highway" and key not in seen)
            seen.add(key)
    return out


def summary(counts, clusters):
    """counts: runs x photos x (real, found, false). Averages over runs, 95% range over recordings."""
    c = np.asarray(counts, float)
    ids, member = np.unique(clusters, return_inverse=True)
    empty = c[0, :, 0] == 0
    per = np.stack([np.stack([np.bincount(member, c[r, :, j], len(ids)) for j in range(3)], 1) for r in range(len(c))])
    photos = np.bincount(member, minlength=len(ids)).astype(float)
    quiet = np.stack([np.bincount(member[empty], c[r, empty, 2], len(ids)) for r in range(len(c))])
    quiet_photos = np.bincount(member[empty], minlength=len(ids)).astype(float)

    def rates(w):
        real, found, false = np.einsum("i,rij->jr", w, per)
        out = dict(potholes_found=(found / real).mean() if real[0] else np.nan)
        for name, km in STEP.items():
            out[f"real_per_km_at_{name}"] = real[0] / (w @ photos * km)
            out[f"false_per_km_at_{name}"] = (false / (w @ photos * km)).mean()
            out[f"false_per_km_no_real_pothole_at_{name}"] = (quiet @ w / (w @ quiet_photos * km)).mean()
        return out

    rng = np.random.default_rng(0)
    draws = [rates(np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids)).astype(float)) for _ in range(RESAMPLES)]
    point = rates(np.ones(len(ids)))
    return dict(photos=len(member), recordings=len(ids), real_potholes=int(c[0, :, 0].sum()),
                found_by_run=c[:, :, 1].sum(1).tolist(), false_alarms_by_run=c[:, :, 2].sum(1).tolist(),
                **{k: dict(value=round(float(v), 3), ci95=np.nanpercentile([d[k] for d in draws], [2.5, 97.5]).round(3).tolist())
                   for k, v in point.items()})


def main(folder, video=False):
    choice = json.loads((folder / "second_compare.json").read_text())["scores"]
    items, use, out = F.brazil(folder), keep(folder), {}
    clusters = [m["cluster"] for m, u in zip(items, use) if u]
    groups = {"old": [F.way(m, True) for m in F.OLD], "new": F.NEW}
    if video:
        chosen = json.loads((F.run.HERE / "splits" / "video_settings.json").read_text())
        groups = {name: F.NEW for name in chosen if "one frame" in name}
    for group, ways in groups.items():
        sure = {w: chosen[group]["sure"] if video else choice[w]["threshold"] for w in ways}
        runs = []
        for w in ways:
            found = [im for i in range(0, len(items), F.PART)
                     for im in pickle.loads((folder / "boxes" / f"{w} Brazil {i:05d}.pkl").read_bytes())]
            assert [f["image"] for f in found] == [m["image"] for m in items]
            runs.append(M.merge_doubles([f for f, u in zip(found, use) if u], choice[w]["overlap"]))
        for iou in (0.1, 0.5):
            for name, top in (("main strip", TOP), ("wider strip", 600 / 1080)):
                counts = [[count(im, sure[w], iou, top) for im in r] for w, r in zip(ways, runs)]
                out[f"{group}, IoU {iou}, {name}"] = summary(counts, clusters)
    (folder / ("count_road_strict.json" if video else "count_road.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:] == ["video"])
