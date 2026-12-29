"""Fewer false alarms from video: count a pothole only when it is seen in several frames.

  python video_filter.py split FOLDER          practice or test part for every clip, whole places together
  python video_filter.py detect FOLDER MODEL PART    save every box of one model (PART: practice or test)
  python video_filter.py choose FOLDER         settings from the practice clips only, written to splits/video_settings.json
  python video_filter.py score FOLDER          the one test, with those settings

FOLDER holds gunduz_metadata.csv, gunduz_pothole_boxes_coco.json, gunduz/ (both unzipped) and models/*.pt.
Clips: Elmi and Tokat 2026, https://doi.org/10.5281/zenodo.22643629, CC BY 4.0. Rules: README_VIDEO.md.
"""
import csv
import json
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import metrics as M
import run

NEW = ("halves-india", "halves-india-2", "halves-india-3")
SPLIT, SETTINGS = run.HERE / "splits" / "video_clips.csv", run.HERE / "splits" / "video_settings.json"
FLOOR, GAP, LINK, HIT, PART, RESAMPLES = 0.05, 2, 0.2, 0.1, 40, 2000
FRAMES = (1, 2, 3, 4, 6, 8, 10, 12)
SURE = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)
KEEP = {"careful": 0.8, "strict": 0.5}   # share of the potholes found today that must still be found


def grow(boxes, by=0.5):
    b = np.asarray(boxes, float).reshape(-1, 4)
    s = (b[:, 2:] - b[:, :2]) * by
    return np.hstack([b[:, :2] - s, b[:, 2:] + s])


def tracks(frames, gap=GAP):
    """Join boxes of one thing across frames. frames: per frame (boxes, conf). Returns lists of (frame, box, conf)."""
    done, live = [], []
    for t, (boxes, conf) in enumerate(frames):
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        done += [k for k in live if t - k[-1][0] > gap]
        live = [k for k in live if t - k[-1][0] <= gap]
        m = M.iou_matrix(grow([k[-1][1] for k in live]), grow(boxes))
        free = np.ones(len(boxes), bool)
        while m.size and m.max() >= LINK:
            i, j = np.unravel_index(np.argmax(m), m.shape)
            live[i].append((t, boxes[j], conf[j]))
            m[i], m[:, j], free[j] = -1, -1, False
        live += [[(t, boxes[j], conf[j])] for j in np.flatnonzero(free)]
    return done + live


def seen(track, sure):
    """In how many frames the box is at least this sure."""
    return sum(c >= sure for _, _, c in track)


def touches(track, real, sure):
    """The boxes that count touch the labelled pothole in at least one frame."""
    at = {t: b for t, b, _ in real}
    return any(c >= sure and t in at and M.iou_matrix([b], [at[t]])[0, 0] >= HIT for t, b, c in track)


def judge(clip, frames, sure):
    """(labelled potholes, found, false alarms) of one clip. Uncertain labels count neither way."""
    counted = [k for k in clip["tracks"] if seen(k, sure) >= frames]
    hits = [[touches(k, r, sure) for r in clip["real"]] for k in counted]
    clear = [i for i, u in enumerate(clip["uncertain"]) if not u]
    return len(clear), sum(any(h[i] for h in hits) for i in clear), sum(not any(h) for h in hits)


def clips(folder, part=None):
    with open(folder / "gunduz_metadata.csv", newline="") as f:
        rows = {r["seq_id"]: r for r in csv.DictReader(f)}
    coco = json.loads((folder / "gunduz_pothole_boxes_coco.json").read_text())
    image, boxes = {i["id"]: i for i in coco["images"]}, defaultdict(lambda: [([], []) for _ in range(16)])
    for a in coco["annotations"]:
        i, (x, y, w, h) = image[a["image_id"]], a["bbox"]
        b, u = boxes[i["seq_id"]][i["frame"] - 1]
        b.append([x / i["width"], y / i["height"], (x + w) / i["width"], (y + h) / i["height"]])
        u.append(float(bool(a["uncertain"])))
    where = {}
    if part:
        with open(SPLIT, newline="") as f:
            where = {r["seq_id"]: r for r in csv.DictReader(f)}
    out = []
    for s, r in sorted(rows.items()):
        if part and where[s]["part"] != part:
            continue
        real = tracks(boxes[s]) if s in boxes else []
        out.append(dict(id=s, clean=r["label"] == "no_pothole", place=where.get(s, {}).get("place"), real=real,
                        uncertain=[np.mean([c for _, _, c in k]) >= 0.5 for k in real],
                        files=[folder / "gunduz" / r["label"] / s / f"f{n:02d}.jpg" for n in range(1, 17)]))
    return out


def cmd_split(folder):
    """40% of the clips for practice. Clips that show the same place stay together."""
    from lookalikes import embed
    from places import related
    c = clips(folder)
    paths = [str(k["files"][n]) for k in c for n in (0, 15)]
    linked = related(paths, embed(paths, "yolov8s.pt", run.device()))
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x
    for i in range(len(c)):
        parent[root(linked[2 * i])] = root(linked[2 * i + 1])
    groups = defaultdict(list)
    for i, k in enumerate(c):
        groups[root(linked[2 * i])].append(k)
    order = sorted(groups.values(), key=lambda g: g[0]["id"])
    random.Random(20261229).shuffle(order)
    order.sort(key=len, reverse=True)
    want = {(p, x): share * sum(k["clean"] == x for k in c) for p, share in (("practice", 0.4), ("test", 0.6)) for x in (True, False)}
    have, rows = defaultdict(int), []
    for n, g in enumerate(order):
        n_clean = sum(k["clean"] for k in g)
        def lack(p):
            return (n_clean * (1 - have[p, True] / want[p, True]) + (len(g) - n_clean) * (1 - have[p, False] / want[p, False]))
        p = max(("test", "practice"), key=lack)
        have[p, True] += n_clean
        have[p, False] += len(g) - n_clean
        rows += [(k["id"], f"p{n:04d}", p) for k in g]
    with open(SPLIT, "w", newline="") as f:
        csv.writer(f).writerows([("seq_id", "place", "part"), *sorted(rows)])
    print("places", len(order), "largest", [len(g) for g in order[:8]], dict(have))


def cmd_detect(folder, model, part):
    """Saves in parts, so a stopped run continues. Nothing is scored or shown here."""
    from second import predict
    choice = json.loads((folder / "second_compare.json").read_text())["scores"][model]
    weights, c = folder / "models" / f"{model}.pt", clips(folder, part)
    assert run.sha(weights) == choice["sha256"], "not the model that was tested"
    for i in range(0, len(c), PART):
        out = folder / "boxes" / f"{model} {part} {i:05d}.pkl"
        if out.exists():
            continue
        out.parent.mkdir(exist_ok=True)
        todo = [dict(image=str(p), kind="", cluster=k["id"], boxes=[]) for k in c[i:i + PART] for p in k["files"]]
        found = predict(weights, todo, run.MODELS["gentle"]["imgsz"], True)
        out.with_suffix(".part").write_bytes(pickle.dumps([(f["cluster"], f["pred"], f["conf"]) for f in found]))
        out.with_suffix(".part").rename(out)


def load(folder, model, part):
    overlap = json.loads((folder / "second_compare.json").read_text())["scores"][model]["overlap"]
    c = clips(folder, part)
    raw = [f for i in range(0, len(c), PART) for f in pickle.loads((folder / "boxes" / f"{model} {part} {i:05d}.pkl").read_bytes())]
    assert [f[0] for f in raw] == [k["id"] for k in c for _ in range(16)]
    for n, k in enumerate(c):
        ims = [dict(pred=p[q >= FLOOR], conf=q[q >= FLOOR]) for _, p, q in raw[16 * n:16 * n + 16]]
        k["tracks"] = tracks([(im["pred"], im["conf"]) for im in M.merge_doubles(ims, overlap)])
    return c


def table(c, frames, sure):
    """Per clip: labelled potholes, found, false alarms on clean clips, clean, false alarms on pothole clips."""
    j = [judge(k, frames, sure) for k in c]
    return np.array([(a, b, f * k["clean"], k["clean"], f * (not k["clean"])) for (a, b, f), k in zip(j, c)], float)


def fuse(found, overlap=0.45):
    """One frame, several models: boxes of the same thing become one, its confidence is the sum shared by all models."""
    b = np.concatenate([np.asarray(x[0], float).reshape(-1, 4) for x in found])
    c = np.concatenate([np.asarray(x[1], float) for x in found])
    model = np.repeat(np.arange(len(found)), [len(x[1]) for x in found])
    m, free, boxes, conf = M.iou_matrix(b, b), np.ones(len(b), bool), [], []
    for i in np.argsort(-c, kind="stable"):
        if free[i]:
            near = free & (m[i] >= overlap)
            best = [j[np.argmax(c[j])] for j in (np.flatnonzero(near & (model == k)) for k in range(len(found))) if len(j)]
            free &= ~near
            boxes.append(np.average(b[best], 0, c[best]))
            conf.append(c[best].sum() / len(found))
    return np.array(boxes).reshape(-1, 4), np.array(conf)


def together(data):
    """The clips with tracks made from all models at once."""
    out = []
    for same in zip(*data.values()):
        frames = [[([], []) for _ in range(16)] for _ in same]
        for f, k in zip(frames, same):
            for t, b, c in (x for track in k["tracks"] for x in track):
                f[t][0].append(b)
                f[t][1].append(c)
        out.append({**same[0], "tracks": tracks([fuse([f[t] for f in frames]) for t in range(16)])})
    return out


def table_together(c, sure):
    """As table, but a track counts if its confidence averaged over all 16 frames is at least sure."""
    kept = [{**k, "tracks": [t for t in k["tracks"] if sum(x[2] for x in t) / 16 >= sure]} for k in c]
    return table(kept, 1, 0)


def rates(t):
    n = t.sum(0)
    return n[1] / n[0], n[2] / n[3]   # share of potholes found, false alarms per clean clip


def today(folder):
    s = json.loads((folder / "second_compare.json").read_text())["scores"]
    return {m: (1, s[m]["threshold"]) for m in NEW}


def pick(grid, base, keep):
    """Fewest false alarms among settings that still find enough. Ties: more potholes found, then fewer frames."""
    ok = [(fa, -r, n, s) for (n, s), (r, fa) in grid.items() if r >= keep * base]
    return min(ok)[2:] if ok else None


def cmd_choose(folder):
    data, base = {m: load(folder, m, "practice") for m in NEW}, today(folder)
    now = np.mean([rates(table(data[m], *base[m])) for m in NEW], 0)
    grid = {(n, s): tuple(np.mean([rates(table(data[m], n, s)) for m in NEW], 0)) for n in FRAMES for s in SURE}
    out = dict(today=dict(found=now[0], false_per_clean_clip=now[1]))
    for name, keep in KEEP.items():
        for way, g in (("video", grid), ("one frame", {k: v for k, v in grid.items() if k[0] == 1})):
            p = pick(g, now[0], keep)
            out[f"{name}, {way}"] = p and dict(frames=p[0], sure=p[1], found=grid[p][0], false_per_clean_clip=grid[p][1])
    joined = together(data)
    grid_joined = {(1, s): rates(table_together(joined, s)) for s in np.arange(0.02, 0.6, 0.01).round(2).tolist()}
    for name, keep in KEEP.items():
        p = pick(grid_joined, now[0], keep)
        out[f"{name}, three together"] = p and dict(sure=p[1], found=grid_joined[p][0], false_per_clean_clip=grid_joined[p][1])
    SETTINGS.write_text(json.dumps(out, indent=1))
    (folder / "practice_grid.json").write_text(json.dumps([(*k, *v) for k, v in grid.items()]))
    print(json.dumps(out, indent=1))


def compare(new, old, clusters, resamples=RESAMPLES):
    """Tables of runs x clips x 5. Averages over runs, 95% ranges over places."""
    ids, member = np.unique(clusters, return_inverse=True)
    put = [np.stack([[np.bincount(member, t[:, j], len(ids)) for j in range(5)] for t in runs]) for runs in (new, old)]

    def rate(w):
        (rn, fn), (ro, fo) = [np.mean([(x[1] / x[0], x[2] / x[3]) for x in (p @ w)], 0) for p in put]
        return dict(found=rn, false_per_clean_clip=fn, found_today=ro, false_today=fo, found_kept=rn / ro, false_left=fn / fo)
    rng, point = np.random.default_rng(0), rate(np.ones(len(ids)))
    draws = [rate(np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids)).astype(float)) for _ in range(resamples)]
    return {k: dict(value=round(float(v), 4), ci95=np.nanpercentile([d[k] for d in draws], [2.5, 97.5]).round(4).tolist()) for k, v in point.items()}


def cmd_score(folder):
    data, base, chosen = {m: load(folder, m, "test") for m in NEW}, today(folder), json.loads(SETTINGS.read_text())
    places = [k["place"] for k in data[NEW[0]]]
    joined = together(data)
    old, out, tables = [table(data[m], *base[m]) for m in NEW], {}, {}
    for name, s in chosen.items():
        if s and name != "today":
            tables[name] = ([table_together(joined, s["sure"])] * len(NEW) if "together" in name
                            else [table(data[m], s["frames"], s["sure"]) for m in NEW])
            out[name] = dict(setting=s, **compare(tables[name], old, places), counts=[t.sum(0).tolist() for t in tables[name]])
    for name in KEEP:
        if f"{name}, video" in tables and f"{name}, one frame" in tables:
            out[f"{name}, video against one frame"] = compare(tables[f"{name}, video"], tables[f"{name}, one frame"], places)
    v = out.get("careful, video")
    out["works"] = bool(v and v["false_left"]["ci95"][1] < 0.5 and v["found_kept"]["value"] >= 0.7)
    out["clips"] = dict(all=len(places), places=len(set(places)), counts_today=[t.sum(0).tolist() for t in old])
    (folder / "video_filter.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    dict(split=cmd_split, detect=cmd_detect, choose=cmd_choose, score=cmd_score)[sys.argv[1]](Path(sys.argv[2]), *sys.argv[3:])
