"""False alarms per km on real village roads in Madhya Pradesh. Rules: README_VILLAGE.md.

  python village_road.py views WORK          cut the forward view out of every 360 degree photo
  python village_road.py blind WORK          sheets for marking real potholes, made before any detection
  python village_road.py detect WORK MODEL   save every box of one model
  python village_road.py sheets WORK         sheets of every counted box, mixed, without the model's name
  python village_road.py score WORK          count

WORK holds pano/ (Mapillary photos named by id), models/ (*.pt and their OpenVINO folders) and
second_compare.json. The photos are not in this repository: splits/village_photos.csv lists them.
"""
import csv
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

import final_second as F
import metrics as M
import run

W, H, FOV, PITCH = 1280, 720, 75, -10     # the forward view
CAMERA, NEAR = 2.3, 5.0                   # camera height and start of the counting strip, in metres
FOCAL = W / 2 / np.tan(np.radians(FOV / 2))
LIST = run.HERE / "splits" / "village_photos.csv"
MAX_JUDGED, BLIND, AGAIN, SEED = 1200, 360, 100, 0
VERDICTS = {"p": "pothole", "d": "other damage", "n": "nothing", "u": "unclear"}


def photos():
    with open(LIST, newline="") as f:
        return [dict(r, metres=float(r["metres"]), yaw=float(r["yaw"])) for r in csv.DictReader(f)]


def rays(x, y):
    """Direction of a pixel: right, up, ahead."""
    a, b = (np.asarray(x, float) - W / 2) / FOCAL, (H / 2 - np.asarray(y, float)) / FOCAL
    p = np.radians(PITCH)
    return a, b * np.cos(p) + np.sin(p), np.cos(p) - b * np.sin(p)


def view(pano, yaw):
    h, w = pano.shape[:2]
    right, up, ahead = rays(*np.meshgrid(np.arange(W) + .5, np.arange(H) + .5))
    lon, lat = np.arctan2(right, ahead) + np.radians(yaw), np.arctan2(up, np.hypot(right, ahead))
    return cv2.remap(pano, ((lon / 2 / np.pi + .5) % 1 * w).astype(np.float32),
                     ((.5 - lat / np.pi) * h).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def ahead_metres(boxes, camera=CAMERA):
    """How far ahead the lower edge of each box meets flat ground. Boxes are shares of the view."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    _, up, ahead = rays((b[:, 0] + b[:, 2]) / 2 * W, b[:, 3] * H)
    return np.where(up < -1e-6, camera * ahead / np.maximum(-up, 1e-6), np.inf)


def row(metres, camera=CAMERA):
    """The pixel row where flat ground this far ahead is seen."""
    down, p = np.arctan2(camera, metres), np.radians(-PITCH)
    return H / 2 + FOCAL * np.tan(down - p)


def in_strip(boxes, metres, camera=CAMERA):
    """The piece of road from NEAR to NEAR plus the distance to the next photo: every metre once."""
    d = ahead_metres(boxes, camera)
    return (d >= NEAR) & (d < NEAR + metres)


def make_views(work):
    from concurrent.futures import ThreadPoolExecutor
    (work / "view").mkdir(exist_ok=True)

    def one(r):
        img = view(cv2.imread(str(work / "pano" / f"{r['photo']}.jpg")), r["yaw"])
        cv2.imwrite(str(work / "view" / f"{r['photo']}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with ThreadPoolExecutor(4) as e:
        list(e.map(one, photos()))


def blind(work):
    """Random photos, only the part with the counting strip, marked at its near and far edge."""
    P = photos()
    pick = [P[i] for i in np.random.default_rng(SEED).permutation(len(P))[:BLIND]]
    (work / "blind").mkdir(exist_ok=True)
    top, bottom, tiles = 290, 600, []
    for n, r in enumerate(pick):
        img = cv2.imread(str(work / "view" / f"{r['photo']}.jpg"))
        for m in (NEAR, NEAR + r["metres"]):
            y = int(row(m))
            for x in (0, W - 30):
                cv2.line(img, (x, y), (x + 30, y), (0, 0, 255), 3)
        t = img[top:bottom, 190:1090]
        for x in (200, 1000):  # ticks inside the crop too
            for m in (NEAR, NEAR + r["metres"]):
                cv2.line(img, (x, int(row(m))), (x + 12, int(row(m))), (0, 0, 255), 2)
        cv2.putText(t, str(n), (6, 26), 0, .9, (0, 255, 255), 2)
        tiles.append(t.copy())
    for k in range(0, len(tiles), 12):
        t = tiles[k:k + 12]
        cv2.imwrite(str(work / "blind" / f"{k // 12:02d}.jpg"), np.vstack([np.hstack(t[i:i + 2]) for i in range(0, len(t), 2)]))
    (work / "blind.json").write_text(json.dumps([r["photo"] for r in pick]))


def choices(work):
    return json.loads((work / "second_compare.json").read_text())["scores"]


WAYS = [F.way(m, True) for m in F.OLD] + list(F.NEW)


def full_precision():
    """Some processors make OpenVINO round to 16 bits by itself, which moves confidences by up to 0.017."""
    import openvino as ov
    compile_model = ov.Core.compile_model
    ov.Core.compile_model = lambda self, model, device_name=None, config=None: compile_model(
        self, model, device_name, {**(config or {}), "INFERENCE_PRECISION_HINT": ov.Type.f32})


def detect(work, model):
    from second import predict
    full_precision()
    whole = model in F.OLD
    name = F.way(model, True) if whole else model
    assert run.sha(work / "models" / f"{model}.pt") == choices(work)[name]["sha256"], "not the model that was tested"
    todo = [dict(image=str(work / "view" / f"{r['photo']}.jpg"), kind="village", cluster=r["block"], boxes=[]) for r in photos()]
    found = predict(work / "models" / f"{model}_openvino_model", todo, run.MODELS["gentle"]["imgsz"], not whole)
    (work / "boxes").mkdir(exist_ok=True)
    (work / "boxes" / f"{name}.pkl").write_bytes(pickle.dumps(found))


def counted(work, name):
    """The boxes a model really reports: its own locked confidence and overlap."""
    c = choices(work)[name]
    out = M.merge_doubles(pickle.loads((work / "boxes" / f"{name}.pkl").read_bytes()), c["overlap"])
    return [im["pred"][im["conf"] >= c["threshold"]] for im in out]


def same_box(boxes, iou=0.5):
    """Group boxes of all models on one photo, so each thing is judged once. Gives a group number per box."""
    group, first = [], []
    for b in boxes:
        m = M.iou_matrix([b], first)[0] if first else np.zeros(0)
        if len(m) and m.max() >= iou:
            group.append(int(m.argmax()))
        else:
            group.append(len(first))
            first.append(b)
    return group, first


def alarms(work, camera=CAMERA):
    """Every counted box in the strip as (photo number, model, thing number), and the things themselves."""
    P, all_boxes = photos(), {w: counted(work, w) for w in WAYS}
    rows, things = [], []
    for i, r in enumerate(P):
        flat = [(w, b) for w in WAYS for b in all_boxes[w][i]]
        group, first = same_box([b for _, b in flat])
        base = len(things)
        things += [(i, b) for b in first]
        for (w, b), g in zip(flat, group):
            if in_strip([b], r["metres"], camera)[0]:
                rows.append((i, w, base + g))
    return P, rows, things


def sheets(work):
    P, rows, things = alarms(work)
    # also things that only count at another camera height, so that check needs no second look
    need = sorted({g for c in (CAMERA, 2.0, 2.7) for _, _, g in alarms(work, c)[1]})
    order = [int(g) for g in np.random.default_rng(SEED).permutation(need)][:MAX_JUDGED]
    order += [order[i] for i in np.random.default_rng(SEED + 1).permutation(len(order))[:AGAIN]]
    (work / "sheets").mkdir(exist_ok=True)
    tiles = []
    for n, g in enumerate(order):
        i, b = things[g]
        img = cv2.imread(str(work / "view" / f"{P[i]['photo']}.jpg"))
        x0, y0, x1, y1 = b * [W, H, W, H]
        side = max(150, 2.2 * max(x1 - x0, (y1 - y0) * 4 / 3))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        m = np.float32([[384 / side, 0, 192 - cx * 384 / side], [0, 384 / side, 144 - cy * 384 / side]])
        t = cv2.warpAffine(img, m, (384, 288), flags=cv2.INTER_AREA if side > 384 else cv2.INTER_CUBIC)
        a, c = (m @ [x0, y0, 1]).astype(int), (m @ [x1, y1, 1]).astype(int)
        cv2.rectangle(t, tuple(map(int, a)), tuple(map(int, c)), (0, 0, 255), 1)
        cv2.putText(t, str(n), (4, 20), 0, .65, (0, 255, 255), 2)
        tiles.append(t)
    for k in range(0, len(tiles), 30):
        t = tiles[k:k + 30] + [np.zeros((288, 384, 3), np.uint8)] * (-len(tiles[k:k + 30]) % 5)
        cv2.imwrite(str(work / "sheets" / f"{k // 30:02d}.jpg"), np.vstack([np.hstack(t[j:j + 5]) for j in range(0, len(t), 5)]))
    (work / "order.json").write_text(json.dumps(dict(order=order, first=len(order) - min(AGAIN, len(order) // 2 + 1), things=len(need))))
    print(len(rows), "counted boxes,", len(need), "different things,", len(order), "tiles")


def summary(per, metres, blocks, resamples=2000):
    """per: runs x photos counts. Average of the runs per km, with a 95% range over blocks."""
    per, metres = np.asarray(per, float), np.asarray(metres, float)
    ids, member = np.unique(blocks, return_inverse=True)
    n = np.stack([np.bincount(member, r, len(ids)) for r in per])
    km = np.bincount(member, metres, len(ids)) / 1000
    rng = np.random.default_rng(0)
    w = np.stack([np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids)) for _ in range(resamples)])
    draws = (w @ n.T).mean(1) / (w @ km)
    return dict(per_km=round(float(n.sum(1).mean() / km.sum()), 2), ci95=np.percentile(draws, [2.5, 97.5]).round(2).tolist(),
                by_run=(n.sum(1) / km.sum()).round(2).tolist())


def score(work):
    o = json.loads((work / "order.json").read_text())
    said = json.loads((work / "judged.json").read_text())  # one letter per tile
    assert len(said) == len(o["order"]) and set(said) <= set(VERDICTS)
    first = len(set(o["order"]))
    verdict = dict(zip(o["order"][:first], said))
    repeat = list(zip(said[first:], (verdict[g] for g in o["order"][first:])))
    scale = o["things"] / first  # above 1 only if there were too many to judge
    out = dict(judged=first, things=o["things"], same_verdict_twice=round(float(np.mean([a == b for a, b in repeat])), 3),
               same_pothole_or_not_twice=round(float(np.mean([(a == "p") == (b == "p") for a, b in repeat])), 3))
    groups = {"old": WAYS[:3], "new": WAYS[3:]}
    kinds = {"false alarms": "dn", "false alarms, nothing there": "n", "false alarms, unclear ones too": "dnu", "correct": "p", "all": "pdnu"}
    for camera in (CAMERA, 2.0, 2.7):
        P, rows, _ = alarms(work, camera)
        metres, blocks = [r["metres"] for r in P], [r["block"] for r in P]
        for g, ways in groups.items():
            for kind, letters in kinds.items():
                per = np.zeros((len(ways), len(P)))
                for i, w, t in rows:
                    if w in ways and verdict.get(t, "") and verdict[t] in letters:
                        per[ways.index(w), i] += scale
                out[f"{g}, {kind}, camera {camera} m"] = summary(per, metres, blocks)
    # real potholes, marked before any detection
    marks = json.loads((work / "marked.json").read_text())  # {tile: [[x, y], ...]} in pixels of the view
    pick, where = json.loads((work / "blind.json").read_text()), {r["photo"]: i for i, r in enumerate(P)}
    boxes = {w: counted(work, w) for w in WAYS}
    metres = sum(P[where[p]]["metres"] for p in pick)
    points = [(where[pick[int(k)]], x / W, y / H) for k, v in marks.items() for x, y in v]
    hit = lambda b, x, y: len(b) and ((np.abs((b[:, 0] + b[:, 2]) / 2 - x) <= .625 * (b[:, 2] - b[:, 0]))
                                      & (np.abs((b[:, 1] + b[:, 3]) / 2 - y) <= .625 * (b[:, 3] - b[:, 1]))).any()
    out["marked"] = dict(photos=len(pick), km=round(metres / 1000, 2), potholes=len(points),
                         found={g: [int(sum(bool(hit(boxes[w][i], x, y)) for i, x, y in points)) for w in ways] for g, ways in groups.items()})
    (work / "village_road.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    steps = {"views": make_views, "blind": blind, "detect": detect, "sheets": sheets, "score": score}
    steps[sys.argv[1]](Path(sys.argv[2]), *sys.argv[3:])
