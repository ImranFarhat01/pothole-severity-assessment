"""Build the training folder: check labels, group photos by place, split, copy."""
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from labels import find_folders, guess_pothole_class, ir_family, ir_kind, read_rdd, read_yolo
from lookalikes import embed
from places import split_by_place

HERE = Path(__file__).parent
FILE_LIST = HERE / "splits" / "split_v1.csv"  # version 1, now used only as the list of files
SPLIT_FILE = HERE / "splits" / "split_v2_locked.csv"  # the split all results use


def collect(data_root, ir_class=None):
    """Read every labelled image. Returns (records, facts about the data)."""
    rdd_dir, ir_dir = find_folders(data_root)
    with open(FILE_LIST, newline="") as f:
        files = [(r["source"], r["image"]) for r in csv.DictReader(f)]
    records, missing, skipped = [], [], Counter()

    ir_labels = {}
    for source, name in files:
        if source == "ir":
            txt = ir_dir / (Path(name).stem + ".txt")
            if not (ir_dir / name).exists() or not txt.exists():
                missing.append(name)
                continue
            rows = read_yolo(txt)
            if rows:
                ir_labels[name] = rows
            else:
                skipped["indian_roads_empty_or_unreadable_label"] += 1
    guessed, table = guess_pothole_class(ir_labels)
    if ir_class is None:
        ir_class = guessed
    if ir_class is None:
        raise SystemExit("Could not tell which Indian Roads class means pothole.\n"
                         f"Share of files holding each class: {json.dumps(table, indent=2)}\n"
                         "Send this table to Claude, or set it yourself with --ir-class.")

    for name, rows in ir_labels.items():
        boxes = [b for c, b in rows if c == ir_class]
        kind = "pothole" if boxes else ir_kind(name)
        if not boxes and kind not in ("bump", "unpaved"):
            skipped["indian_roads_unclear_content"] += 1
            continue
        records.append(dict(source="ir", name=name, path=ir_dir / name, boxes=boxes, kind=kind))

    for source, name in files:
        if source != "rdd":
            continue
        img = rdd_dir / "images" / name
        xml = rdd_dir / "annotations" / "xmls" / (Path(name).stem + ".xml")
        if not img.exists() or not xml.exists():
            missing.append(name)
            continue
        boxes, others = read_rdd(xml, img)
        kind = "pothole" if boxes else "other_damage" if others else "clean"
        records.append(dict(source="rdd", name=name, path=img, boxes=boxes, kind=kind))

    if missing:
        raise SystemExit(f"{len(missing)} images or labels are missing, for example {missing[:3]}.\n"
                         "The data folder differs from the listing the split was made from.")
    facts = dict(indian_roads_pothole_class=ir_class, indian_roads_class_table=table, skipped=dict(skipped),
                 rdd_pothole_boxes=sum(len(r["boxes"]) for r in records if r["source"] == "rdd"))
    return records, facts


def has_overlay(path):
    """Meant to find a white label box (such as "FPS: 4.79") in the top left corner.

    On the real data it was wrong: the 15 of its 23 hits that were viewed are ordinary bump
    and unpaved road photos with a bright sky. It stays because the locked split was made
    with it, and leaving out those 23 photos does no harm.
    """
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    white = (cv2.resize(img, (200, 200)).min(axis=2) > 225)
    inside, right, below = white[2:20, 2:28], white[2:20, 38:48], white[30:40, 2:28]
    return bool(inside.mean() > 0.55 and right.mean() < 0.2 and below.mean() < 0.2)


def clean(records):
    """Leave out unusable Indian Roads images and exact copies. Returns (kept, counts, overlay examples)."""
    seen, keep, counts, overlays = set(), [], Counter(), []
    # Of two identical files, keep the one with more pothole boxes.
    for r in sorted(records, key=lambda r: (r["source"], -len(r["boxes"]), r["name"])):
        if r["source"] == "ir":
            frame = ir_family(r["name"]) == "frame"  # saved output of another detector
            if frame or has_overlay(r["path"]):
                counts["frame_files" if frame else "other_files_with_drawn_label"] += 1
                overlays.append(r)
                continue
            if any(h >= 0.95 and w >= 0.5 for _, _, w, h in r["boxes"]):
                counts["box_covers_whole_photo"] += 1
                continue
        r["md5"] = hashlib.md5(r["path"].read_bytes()).hexdigest()
        if r["md5"] in seen:
            counts["exact_copy"] += 1
            continue
        seen.add(r["md5"])
        keep.append(r)
    return sorted(keep, key=lambda r: (r["source"], r["name"])), dict(counts), overlays


def limit_train_negatives(records, seed=0):
    """Val and test keep every image. Training keeps up to twice as many pothole-free RDD images
    as pothole ones, and half as many bump and unpaved ones, so potholes are not swamped."""
    rng = random.Random(seed)
    train_pos = Counter(r["source"] for r in records if r["split"] == "train" and r["boxes"])
    keep = [r for r in records if r["split"] != "train" or r["boxes"]]
    for source, share in (("rdd", 2.0), ("ir", 0.5)):
        neg = [r for r in records if r["split"] == "train" and not r["boxes"] and r["source"] == source]
        keep += rng.sample(neg, min(len(neg), round(share * train_pos[source])))
    return keep


def contact_sheet(items, out_path, tile=320, columns=5):
    """items: list of (image path, boxes in 0..1, caption). Extra boxes may carry a colour."""
    tiles = []
    for path, boxes, caption in items:
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        img = cv2.resize(img, (tile, tile))
        for b in boxes:
            (cx, cy, w, h), colour = (b if isinstance(b, tuple) else (b, (0, 200, 0)))
            cv2.rectangle(img, (int((cx - w / 2) * tile), int((cy - h / 2) * tile)),
                          (int((cx + w / 2) * tile), int((cy + h / 2) * tile)), colour, 2)
        cv2.rectangle(img, (0, 0), (tile, 18), (0, 0, 0), -1)
        cv2.putText(img, caption[:44], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(img)
    if not tiles:
        return
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    sheet = np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(out_path))


def summarise(records):
    table = defaultdict(Counter)
    for r in records:
        row = table[f'{r["source"]}/{r["split"]}']
        row[r["kind"]] += 1
        row["pothole_boxes"] += len(r["boxes"])
    return {k: dict(sorted(v.items())) for k, v in sorted(table.items())}


def write_split(records):
    with open(SPLIT_FILE, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["source", "image", "split", "place"])
        w.writerows(sorted((r["source"], r["name"], r["split"], r["place"]) for r in records))


def read_split(records):
    """Reuse an existing version 2 split, so that running prepare again gives the same data."""
    with open(SPLIT_FILE, newline="") as f:
        known = {(r["source"], r["image"]): r for r in csv.DictReader(f)}
    if {(r["source"], r["name"]) for r in records} != set(known):
        raise SystemExit(f"The images do not match {SPLIT_FILE}. Send this message to Claude.")
    for r in records:
        row = known[r["source"], r["name"]]
        r.update(split=row["split"], place=row["place"])


def prepare(data_root, out, results, device, ir_class=None, embed_weights="yolov8s.pt"):
    out, results = Path(out), Path(results)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} is already prepared. To redo it, delete that folder first.")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} has files from an unfinished run. Delete that folder and run prepare again.")
    results.mkdir(parents=True, exist_ok=True)

    print("1/5 Reading labels")
    records, facts = collect(data_root, ir_class)
    print(f"  Indian Roads pothole class: {facts['indian_roads_pothole_class']}")
    if facts["rdd_pothole_boxes"] != 3187:
        print(f"  NOTE: expected 3187 RDD2022 India pothole boxes, found {facts['rdd_pothole_boxes']}")

    print("2/5 Leaving out copies and unusable images")
    records, facts["left_out"], overlays = clean(records)
    print(f"  {facts['left_out']}")
    rng = random.Random(0)
    # Files outside the frame family were caught by the picture check, so show those first.
    overlays.sort(key=lambda r: ir_family(r["name"]) == "frame")
    contact_sheet([(r["path"], [], r["name"]) for r in overlays[:15]], results / "check_overlays.jpg")

    print("3/5 Grouping photos of the same place")
    if SPLIT_FILE.exists():
        print(f"  Using the existing split {SPLIT_FILE.name}")
        read_split(records)
    else:
        facts["places"], examples = split_by_place(records, embed([r["path"] for r in records], embed_weights, device))
        contact_sheet([(records[i]["path"], [], f'{tag} {records[i]["name"]}')
                       for pair in examples for i, tag in zip(pair, ("A", "B"))],
                      results / "check_places.jpg", columns=4)
        write_split(records)
        print(json.dumps(facts["places"], indent=2))
    facts["split_sha256"] = hashlib.sha256(SPLIT_FILE.read_bytes()).hexdigest()
    records = [r for r in records if r["split"] != "unused"]
    for source in ("rdd", "ir"):
        pos = [r for r in records if r["source"] == source and r["boxes"] and r["split"] == "train"]
        contact_sheet([(r["path"], r["boxes"], r["name"]) for r in rng.sample(pos, min(20, len(pos)))],
                      results / f"check_labels_{source}.jpg")

    print("4/5 Choosing training images without potholes")
    facts["available"] = summarise(records)
    records = limit_train_negatives(records)
    facts["used"] = summarise(records)

    print(f"5/5 Copying {len(records)} images to {out}")
    manifest = []
    for r in records:
        # Copies, not links: the training library may rewrite a damaged JPEG in place.
        stem = f'{r["source"]}_' + "".join(c if c.isalnum() or c in "_-" else "_" for c in Path(r["name"]).stem)
        if r["source"] == "ir":
            stem += "_" + r["md5"][:6]
        img = out / "images" / r["split"] / (stem + ".jpg")
        lbl = out / "labels" / r["split"] / (stem + ".txt")
        img.parent.mkdir(parents=True, exist_ok=True)
        lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(r["path"], img)
        lbl.write_text("".join("0 " + " ".join(f"{v:.6f}" for v in b) + "\n" for b in r["boxes"]))
        manifest.append(dict(image=img.relative_to(out).as_posix(), source=r["source"], split=r["split"],
                             kind=r["kind"], boxes=r["boxes"], cluster=r["place"]))
    (out / "data.yaml").write_text(f'path: "{out.resolve().as_posix()}"\ntrain: images/train\nval: images/val\n'
                                   "names:\n  0: pothole\n")
    (results / "data_report.json").write_text(json.dumps(facts, indent=2))
    (out / "manifest.json").write_text(json.dumps(manifest))
    print(json.dumps(facts["used"], indent=2))
    print(f"Split fingerprint: {facts['split_sha256'][:16]}")
    print(f"\nDone. Please look at the check_*.jpg pictures in {results}")
