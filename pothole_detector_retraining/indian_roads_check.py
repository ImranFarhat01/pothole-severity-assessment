"""Why did the RDD-only model find almost nothing on Indian Roads? Run after the final test.

This explains a result, it does not improve one. Nothing here may change the model, the
thresholds or the reported test scores.

1. Same code, same labels, but the gentle model, which did train on Indian Roads. If it does
   well, the labels and the scoring work, and the difference lies in what the model has seen.
   (Its score is too high to report: that part of the dataset has near copies in training.)
2. The RDD-only model on changed copies of the photos: without the black bars, and shrunk so
   that potholes are nearer the size they have in RDD2022. If it improves, that is part of the cause.
"""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

import metrics as M


def cut_bars(img, boxes, dark=16):
    """Cut off black bars at the edges. A dark photo is left alone if little would remain."""
    bright = img.max(axis=2) > dark
    rows, cols = np.flatnonzero(bright.mean(axis=1) > .02), np.flatnonzero(bright.mean(axis=0) > .02)
    h, w = img.shape[:2]
    if len(rows) < .3 * h or len(cols) < .3 * w:
        return img, boxes
    y1, y2, x1, x2 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    out = []
    for cx, cy, bw, bh in boxes:
        a, b = np.clip([(cx - bw / 2) * w, (cx + bw / 2) * w], x1, x2) - x1
        c, d = np.clip([(cy - bh / 2) * h, (cy + bh / 2) * h], y1, y2) - y1
        if b > a and d > c:
            W, H = x2 - x1, y2 - y1
            out.append([(a + b) / 2 / W, (c + d) / 2 / H, (b - a) / W, (d - c) / H])
    return img[y1:y2, x1:x2], out


def shrink(img, boxes, by=3):
    """Put the photo at a third of its size in the middle of a grey one of the same shape."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // by), max(1, h // by)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    y, x = (h - sh) // 2, (w - sw) // 2
    canvas = np.full_like(img, 114)
    canvas[y:y + sh, x:x + sw] = small
    return canvas, [[(x + cx * sw) / w, (y + cy * sh) / h, bw * sw / w, bh * sh / h] for cx, cy, bw, bh in boxes]


def changed(todo, root, folder, change):
    out = []
    for i, m in enumerate(todo):
        img = cv2.imdecode(np.fromfile(str(root / m["image"]), np.uint8), cv2.IMREAD_COLOR)
        img, boxes = change(img, m["boxes"])
        path = Path(folder) / f"{i}.jpg"
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(path))
        out.append({**m, "image": str(path), "boxes": boxes})
    return out


def numbers(pred, th):
    r = M.evaluate(pred, th, resamples=1)
    top = lambda has: [float(im["conf"].max()) if len(im["conf"]) else 0. for im in pred if bool(len(im["truth"])) == has]
    middle = lambda v: round(float(np.median(v)), 3) if v else None
    return dict(photos=r["images"], potholes=r["true_potholes"], ap50=r["ap"], recall=r["recall"],
                ap_at_iou_10=M.evaluate(pred, th, .1, resamples=1)["ap"], pothole_photos_caught=r["image_recall"],
                false_alarm_rate=r["false_alarm_rate"], middle_top_confidence_pothole_photos=middle(top(True)),
                middle_top_confidence_other_photos=middle(top(False)))


def box_sizes(todo):
    area = np.array([b[2] * b[3] for m in todo for b in m["boxes"]]) * 100
    return dict(boxes=len(area), percent_of_photo_middle=round(float(np.median(area)), 2),
                share_over_2_percent=round(float((area > 2).mean()), 3))


def check(run):
    """run is the run.py module, for its folders, items and predict."""
    from prepare import contact_sheet
    choice = json.loads((run.RESULTS / "choice.json").read_text())["candidates"]
    rdd, ir_test = run.items("test", "rdd"), run.items("test", "ir")
    ir = run.items("train", "ir") + ir_test

    def score(model, todo):
        c = choice[model]
        weights = run.HERE / c["weights"]
        if run.sha(weights) != c["sha256"]:
            raise SystemExit("A model file changed after the test. Send this message to Claude.")
        pred = M.merge_doubles(run.predict(weights, todo, c["imgsz"]), c["overlap"])
        return pred, numbers(pred, c["thresholds"]["balanced"])

    out = dict(purpose="Explains the Indian Roads result. Not for tuning and not for reporting as a score.",
               box_size=dict(rdd_test=box_sizes(rdd), indian_roads=box_sizes(ir)))
    pred, out["rdd-gentle, as in the test"] = score("rdd-gentle", ir)
    part = {m["image"] for m in ir_test}
    out["rdd-gentle, test part only"] = numbers([p for p in pred if p["image"] in part],
                                                choice["rdd-gentle"]["thresholds"]["balanced"])
    seen, out["gentle, test part only (trained on Indian Roads)"] = score("gentle", ir_test)
    for name, change in (("black bars cut off", cut_bars), ("shrunk to a third", shrink),
                         ("bars cut off, then shrunk", lambda i, b: shrink(*cut_bars(i, b)))):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out[f"rdd-gentle, {name}"] = score("rdd-gentle", changed(ir, run.DATASET, tmp, change))[1]
    run.save(run.RESULTS / "indian_roads_check.json", out)

    # Green: label. Red: the strongest box of the RDD-only model. Blue: gentle's strongest box.
    best = lambda im: im["pred"][[np.argmax(im["conf"])]] if len(im["conf"]) else []
    middle = lambda b: [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]]
    red = {p["image"]: p for p in pred}
    shown = [s for s in seen if len(s["truth"])]
    tiles = [(run.DATASET / s["image"],
              [(middle(b), colour) for boxes, colour in ((s["truth"], (0, 200, 0)), (best(red[s["image"]]), (0, 0, 255)),
                                                       (best(s), (255, 120, 0))) for b in boxes],
              f"{max(red[s['image']]['conf'], default=0):.2f} {max(s['conf'], default=0):.2f} {Path(s['image']).stem}")
             for s in shown[::max(1, len(shown) // 30)][:30]]
    contact_sheet(tiles, run.RESULTS / "indian_roads_check.jpg")
    print(json.dumps(out, indent=2))
    print(f"\nPlease send Claude this text and indian_roads_check.jpg from {run.RESULTS}")
