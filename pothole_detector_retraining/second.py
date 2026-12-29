"""Second round: teach the detector tiny potholes and what a repair patch is. Steps: README_SECOND.md.

  python second.py prepare                 fetch the Brazilian photos and build the training folder
  python second.py time --model halves     measure speed and memory
  python second.py train --model halves    train
  python second.py compare                 old against new on validation photos

The last recipe, added after "halves" failed its rule:
  python second.py prepare-india           fetch Indian photos with a known licence
  python second.py train --model halves-india       and halves-india-2, halves-india-3

The first round's test is used up. This round never opens it, and has two new tests of its own.
Brazilian photos: BR-RoadDefects-GoPro (De Bel et al., arXiv 2612.18544), CC BY 4.0,
https://doi.org/10.5281/zenodo.24990106
"""
import argparse
import csv
import http.client
import json
import shutil
import time
import urllib.request
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import metrics as M
import run

LIST = run.HERE / "splits" / "second.csv"
INDIA_LIST = run.HERE / "splits" / "india.csv"
URL = "https://zenodo.org/api/records/24990106/files/images_{}.zip/content"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/{}"
FOLDER = run.REPO / "data" / "pothole_retraining_second"
INDIA = run.REPO / "data" / "pothole_retraining_second_india"
SIDE = 960  # saved size of a half
KEEP = 0.4  # a box cut by the edge of a half stays if this share of it is still visible
MIN_GAIN, MAX_LOSS = 0.03, 0.03

# Same network and gentle learning rate as the first round, from the public COCO start. It does not
# start from the first round's model, because that one learned from photos with an unknown licence.
MODELS = {"halves": dict(run.MODELS["gentle"]),
          "halves-960": {**run.MODELS["gentle"], "imgsz": 960, "batch": 8, "batch_4gb": 4}}
# It starts from the first round's weights learned on RDD2022 photos of Japan and Czechia only.
INDIA_RUNS = ("halves-india", "halves-india-2", "halves-india-3")
MODELS.update({m: {**run.MODELS["gentle"], "weights": run.START, "seed": n} for n, m in enumerate(INDIA_RUNS)})


def halves(width, height):
    """Left edges of the two overlapping squares that cover a wide photo. Others stay whole."""
    return [0, width - height] if width > 1.2 * height else None


def to_half(boxes, x0, width, height):
    """Boxes (class, x, y, w, h as shares of the photo) as seen in the square that starts at x0."""
    out = []
    for c, x, y, w, h in boxes:
        a, b = np.clip([(x - w / 2) * width - x0, (x + w / 2) * width - x0], 0, height)
        if b - a >= KEEP * w * width:
            out.append((int(c), (a + b) / 2 / height, y, (b - a) / height, h))
    return out


def from_half(xyxy, x0, width, height):
    """Corner boxes in a half (shares) back to shares of the whole photo."""
    out = np.array(xyxy, float).reshape(-1, 4)
    out[:, [0, 2]] = (out[:, [0, 2]] * height + x0) / width
    return out


def fetch(row, folder, tries=8):
    """Download one photo out of the big zip file, unless it is already there.

    Some connections cut every reply after about half a megabyte, so a photo that was cut
    off continues from the last byte that arrived. Only tries that bring nothing new count.
    """
    path = folder / f"{row['image']}.jpg"
    if path.exists() and zlib.crc32(path.read_bytes()) == int(row["crc"]):
        return
    start, size, data, failed = int(row["start"]), int(row["size"]), b"", 0
    wrong = 0
    while True:
        before, problem = len(data), "the connection was cut"
        try:
            ask = urllib.request.Request(KAGGLE.format(row["kaggle"]) if "kaggle" in row else URL.format(row["zip"]),
                                         headers={"Range": f"bytes={start + len(data)}-{start + size - 1}"})
            with urllib.request.urlopen(ask, timeout=60) as r:
                if r.status != 206:
                    raise OSError("the server ignored the requested range")
                while len(data) < size and (piece := r.read(32768)):
                    data += piece
        except (OSError, http.client.HTTPException) as e:
            problem = e
        if len(data) == size:
            if row.get("packed") == "1":
                try:
                    data = zlib.decompress(data, -15)
                except zlib.error:
                    data = b""
            if zlib.crc32(data) == int(row["crc"]):
                path.write_bytes(data)
                return
            data, problem, wrong = b"", "wrong checksum", wrong + 1
        if len(data) > before:
            failed = 0
            continue
        failed += 1
        if failed == tries or wrong == 3:
            raise SystemExit(f"\nThe download stopped at {row['image']}: {problem}\n"
                             "Run the same line again later. It continues from here.")
        time.sleep(min(2 ** (failed - 1), 30))


def rows(path=None):
    with open(path or LIST, newline="") as f:
        out = list(csv.DictReader(f))
    for r in out:
        for k, n in (("boxes", 5), ("unclear", 4)):
            v = [float(x) for x in r.get(k, "").split()]
            r[k] = [tuple(v[i:i + n]) for i in range(0, len(v), n)]
    return out


def write(split, name, photo, boxes, folder=None):
    """Save one training photo and its labels. photo is a path to copy or a picture."""
    folder = folder or FOLDER
    img, lbl = folder / "images" / split / f"{name}.jpg", folder / "labels" / split / f"{name}.txt"
    img.parent.mkdir(parents=True, exist_ok=True)
    lbl.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(photo, Path):
        shutil.copyfile(photo, img)
    else:
        cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(img))
    lbl.write_text("".join(f"{int(c)} " + " ".join(f"{v:.6f}" for v in b) + "\n" for c, *b in boxes))


def cut(row):
    """The halves of a Brazilian photo. In training, a half without labels is only kept if the whole photo has none."""
    img = cv2.imdecode(np.fromfile(str(FOLDER / "downloads" / f"{row['image']}.jpg"), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    names = Counter()
    for side, x0 in zip("LR", halves(w, h)):
        boxes = to_half(row["boxes"], x0, w, h)
        if row["split"] == "train" and not boxes and (row["boxes"] or side != "LR"[int(row["image"]) % 2]):
            continue  # one half of a clean photo is enough
        write(row["split"], f"br_{row['image']}_{side}", cv2.resize(img[:, x0:x0 + h], (SIDE, SIDE), interpolation=cv2.INTER_AREA), boxes)
        names[f"{row['split']}, Brazil, halves"] += 1
        names.update(f"{row['split']}, Brazil, {('pothole', 'patch')[b[0]]} boxes" for b in boxes)
    return names


def cmd_prepare(a):
    if (FOLDER / "data.yaml").exists():
        raise SystemExit(f"{FOLDER} is already prepared.")
    if not (run.DATASET / "manifest.json").exists():
        raise SystemExit("The folder of the first round is missing. Run: python run.py prepare")
    todo, downloads = rows(), FOLDER / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    print(f"1/2 Downloading {len(todo)} photos, {sum(int(r['size']) for r in todo) / 1e9:.1f} GB in total")
    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(pool.map(lambda r: fetch(r, downloads), todo), 1):
            print(f"\r  {i}/{len(todo)}", end="", flush=True)
        print("\n2/2 Writing the training folder")
        for part in ("images", "labels"):
            shutil.rmtree(FOLDER / part, ignore_errors=True)  # from an interrupted run of this step
        counts = sum(pool.map(cut, todo), Counter())
    for split in ("train", "val"):  # the test part of the first round is never touched
        for m in run.items(split, "rdd"):
            write(split, Path(m["image"]).stem, run.DATASET / m["image"], [(0, *b) for b in m["boxes"]])
            counts[f"{split}, RDD2022 India, photos"] += 1
            counts[f"{split}, RDD2022 India, pothole boxes"] += len(m["boxes"])
    (FOLDER / "data.yaml").write_text(f'path: "{FOLDER.resolve().as_posix()}"\ntrain: images/train\nval: images/val\n'
                                      "names:\n  0: pothole\n  1: patch\n")
    print(json.dumps(dict(sorted(counts.items())), indent=2))
    print("Done.")


def hide(img, boxes, unclear):
    """Paint unclear places grey, so they are taught neither as pothole nor as good road. Clear potholes stay."""
    h, w = img.shape[:2]
    pixels = lambda b: [int(round(v)) for v in ((b[0] - b[2] / 2) * w, (b[1] - b[3] / 2) * h, (b[0] + b[2] / 2) * w, (b[1] + b[3] / 2) * h)]
    out = img.copy()
    for b in unclear:
        x1, y1, x2, y2 = pixels(b)
        out[max(y1, 0):y2, max(x1, 0):x2] = 114
    for b in boxes:
        x1, y1, x2, y2 = (max(v, 0) for v in pixels(b[1:]))
        out[y1:y2, x1:x2] = img[y1:y2, x1:x2]
    return out


def cut_india(row):
    """One Indian photo, as halves if it is wide. Halves without a pothole are kept, because the rest was checked."""
    # OpenCV turns photos upright by their EXIF note, as the boxes expect.
    img = cv2.imdecode(np.fromfile(str(INDIA / "downloads" / f"{row['image']}.jpg"), np.uint8), cv2.IMREAD_COLOR)
    img = hide(img, row["boxes"], row["unclear"])
    h, w = img.shape[:2]
    sides = halves(w, h)
    if sides and not row["boxes"]:
        sides = [sides[zlib.crc32(row["image"].encode()) % 2]]  # one half of a clean photo is enough
    count = Counter()
    for k, x0 in enumerate(sides or [None]):
        part, boxes = (img, row["boxes"]) if x0 is None else (img[:, x0:x0 + h], to_half(row["boxes"], x0, w, h))
        scale = min(1, SIDE / max(part.shape[:2]))
        write("train", f"{row['image']}_{k}", cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), boxes, INDIA)
        count[f"{row['source']}, pictures"] += 1
        count[f"{row['source']}, pothole boxes"] += len(boxes)
    return count


def cmd_prepare_india(a):
    if not (FOLDER / "data.yaml").exists():
        raise SystemExit("Run this first: python second.py prepare")
    if (INDIA / "data.yaml").exists():
        raise SystemExit(f"{INDIA} is already prepared.")
    todo, downloads = rows(INDIA_LIST), INDIA / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    print(f"1/2 Downloading {len(todo)} photos, {sum(int(r['size']) for r in todo) / 1e9:.1f} GB in total")
    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(pool.map(lambda r: fetch(r, downloads), todo), 1):
            print(f"\r  {i}/{len(todo)}", end="", flush=True)
        print("\n2/2 Writing the training folder")
        for part in ("images", "labels"):
            shutil.rmtree(INDIA / part, ignore_errors=True)
        counts = sum(pool.map(cut_india, todo), Counter())
    base = FOLDER.resolve().as_posix()
    (INDIA / "data.yaml").write_text(f'train: ["{base}/images/train", "{INDIA.resolve().as_posix()}/images/train"]\n'
                                     f'val: "{base}/images/val"\nnames:\n  0: pothole\n  1: patch\n')
    print(json.dumps(dict(sorted(counts.items())), indent=2))
    print("Done.")


def use_this_round():
    """Point the shared training code at this round's folder and models."""
    from pothole_trainer import PotholeTrainer
    if not (FOLDER / "data.yaml").exists():
        raise SystemExit("Run this first: python second.py prepare")
    run.MODELS.update(MODELS)
    run.folder = lambda model: INDIA if model in INDIA_RUNS else FOLDER
    run.trainer = lambda model: PotholeTrainer
    run.need_data = lambda model: None
    run.used_up = lambda: False  # that test belongs to the first round


def cmd_time(a):
    use_this_round()
    run.cmd_time(a)


def cmd_train(a):
    use_this_round()
    if a.model in INDIA_RUNS:
        if not (INDIA / "data.yaml").exists():
            raise SystemExit("Run this first: python second.py prepare-india")
        if not (run.RUNS / "abroad-start" / "FINISHED").exists():
            raise SystemExit("The run abroad-start of the first round is missing. Send Claude this message.")
    run.cmd_train(a)


def validation():
    """RDD2022 India and Brazil validation photos as (name, items), Brazil as whole photos."""
    brazil = [dict(image=str(FOLDER / "downloads" / f"{r['image']}.jpg"), kind="brazil", cluster=r["recording"],
                   boxes=[b[1:] for b in r["boxes"] if b[0] == 0]) for r in rows() if r["split"] == "val"]
    rdd = [{**m, "image": str(run.DATASET / m["image"])} for m in run.items("val", "rdd")]
    return {"RDD2022 India": rdd, "Brazil": brazil}


def predict(weights, todo, imgsz, cut_wide):
    """Like run.predict. With cut_wide, each half of a wide photo is searched and the boxes are joined."""
    from ultralytics import YOLO
    model, out = YOLO(str(weights)), []
    for i in range(0, len(todo), 8):
        chunk, parts, where = todo[i:i + 8], [], []
        for k, m in enumerate(chunk):
            img = cv2.imdecode(np.fromfile(m["image"], np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            for x0 in (halves(w, h) if cut_wide else None) or [None]:
                parts.append(img if x0 is None else img[:, x0:x0 + h])
                where.append((k, x0, w, h))
        res = model.predict(parts, imgsz=imgsz, conf=0.001, iou=0.6, classes=[0], max_det=100,
                            device=run.device(), verbose=False)
        found = [([], []) for _ in chunk]
        for r, (k, x0, w, h) in zip(res, where):
            b = r.boxes.xyxyn.cpu().numpy().astype(float).reshape(-1, 4)
            found[k][0].append(b if x0 is None else from_half(b, x0, w, h))
            found[k][1].append(r.boxes.conf.cpu().numpy().astype(float))
        for m, (b, c) in zip(chunk, found):
            t = np.array(m["boxes"], float).reshape(-1, 4)
            out.append(dict(image=m["image"], kind=m["kind"], cluster=m["cluster"], pred=np.concatenate(b), conf=np.concatenate(c),
                            truth=np.hstack([t[:, :2] - t[:, 2:] / 2, t[:, :2] + t[:, 2:] / 2])))
        print(f"\r  {min(i + 8, len(todo))}/{len(todo)} photos", end="", flush=True)
    print()
    return out


def score(sets):
    """AP50 on each validation set at the best overlap, and one threshold with the best average F1."""
    def tables(o):
        return {n: M.merge_doubles(p, o) for n, p in sets.items()}
    mean = lambda f: float(np.mean([f(n) for n in sets]))
    overlap = max(run.OVERLAPS, key=lambda o: (lambda s: mean(lambda n: M.evaluate(s[n], .5, resamples=1)["ap"]))(tables(o)))
    sets = tables(overlap)
    f1 = lambda t: mean(lambda n: np.nan_to_num(M.evaluate(sets[n], t, resamples=1)["f1"]))
    th = max((round(.05 + .01 * k, 2) for k in range(56)), key=f1)
    return dict(overlap=overlap, threshold=th, **{n: M.evaluate(sets[n], th) for n in sets})


def verdict(new, old):
    """Fixed before any training of this round. new and old hold the AP50 on each validation set.

    Go on only if the average AP50 is at least MIN_GAIN above the best old way, and RDD2022 India
    does not fall by more than MAX_LOSS below the best old way there.
    """
    mean = lambda s: sum(s.values()) / len(s)
    gain = mean(new) - max(mean(s) for s in old)
    loss = max(s["RDD2022 India"] for s in old) - new["RDD2022 India"]
    return round(gain, 4) >= MIN_GAIN and round(loss, 4) <= MAX_LOSS, round(gain, 4), round(loss, 4)


def cmd_compare(a):
    use_this_round()
    done = lambda m: (run.RUNS / m / "FINISHED").exists()
    ways = [(f"{m}, {'halves' if c else 'whole photo'}", m, c) for m in ("gentle", "gentle-2", "gentle-3") if done(m) for c in (False, True)]
    ways += [(m, m, True) for m in MODELS if done(m)]
    if not any(m in MODELS for _, m, _ in ways) or not done("gentle"):
        raise SystemExit("Both gentle and one of this round's models must be trained first.")
    sets, out = validation(), {}
    for name, model, cut_wide in ways:
        print(name)
        weights = run.RUNS / model / "weights" / "best.pt"
        out[name] = score({n: predict(weights, items, run.MODELS[model]["imgsz"], cut_wide) for n, items in sets.items()})
        out[name].update(model=model, cut_wide=cut_wide, sha256=run.sha(weights))
        for n in sets:
            v = out[name][n]
            print(f"  {n}: AP50 {v['ap']} (95% interval {v['ci95']['ap'][0]} to {v['ci95']['ap'][1]}), precision {v['precision']}, "
                  f"recall {v['recall']}, pothole photos caught {v['image_recall']}, false alarms {v['false_alarm_rate']}")
    ap = {k: {n: v[n]["ap"] for n in sets} for k, v in out.items()}
    old_runs = sorted({v["model"] for v in out.values() if v["model"] not in MODELS})
    # The old detector counts as the average of its runs, once on whole photos and once on halves.
    old = [{n: float(np.mean([ap[k][n] for k, v in out.items() if v["model"] in old_runs and v["cut_wide"] == c])) for n in sets}
           for c in (False, True)]
    decisions = {}
    print(f"\nOld detector, average of {len(old_runs)} run(s): whole photos {old[0]}, halves {old[1]}")
    new = {m: ap[m] for m in MODELS if m in ap and m not in INDIA_RUNS}
    if all(m in ap for m in INDIA_RUNS):  # one lucky run must not decide
        new["halves-india, average of 3 runs"] = {n: float(np.mean([ap[m][n] for m in INDIA_RUNS])) for n in sets}
    elif any(m in ap for m in INDIA_RUNS):
        print("halves-india is judged only when all three of its runs are finished.")
    for m in new:
        print(f"{m}: {new[m]}")
        go, gain, loss = verdict(new[m], old)
        decisions[m] = dict(go_on=go, gain=gain, rdd_loss=loss)
        print(f"{m}: average AP50 {gain:+.3f} against the best old way (needs +{MIN_GAIN}), RDD2022 India {-loss:+.3f} "
              f"(may not fall below -{MAX_LOSS}). {'Worth going on.' if go else 'Not better enough: stop here.'}")
    run.save(run.RESULTS / "second_compare.json", dict(note="Validation scores, not test results.", decisions=decisions, scores=out))
    print(f"\nPlease send Claude this text and second_compare.json from {run.RESULTS}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="step", required=True)
    s.add_parser("prepare")
    s.add_parser("prepare-india")
    for name in ("time", "train"):
        q = s.add_parser(name)
        q.add_argument("--model", choices=[m for m in MODELS if name == "train" or m not in INDIA_RUNS], default="halves")
        q.add_argument("--epochs", type=int, default=80)
        q.add_argument("--batch", type=int, help="use a smaller number if the GPU runs out of memory")
        q.add_argument("--workers", type=int, default=2, help="use 0 if Windows reports a paging file error")
    s.add_parser("compare")
    a = p.parse_args()
    globals()["cmd_" + a.step.replace("-", "_")](a)


if __name__ == "__main__":
    main()
