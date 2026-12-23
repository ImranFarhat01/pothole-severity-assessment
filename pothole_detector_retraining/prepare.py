"""Build the training folder: check labels, apply the fixed split, drop look-alikes."""
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from labels import find_folders, guess_pothole_class, ir_kind, read_rdd, read_yolo
from lookalikes import embed, find_leaks
from make_split import BLOCK, family_and_number

HERE = Path(__file__).parent
SPLIT_FILE = HERE / "splits" / "split_v1.csv"
FRAME_GAP = 3  # Indian Roads: drop training files numbered this close to a held-out file


def collect(data_root, ir_class=None):
    """Read every labelled image. Returns (records, facts about the data)."""
    rdd_dir, ir_dir = find_folders(data_root)
    with open(SPLIT_FILE, newline="") as f:
        split = {(r["source"], r["image"]): r["split"] for r in csv.DictReader(f)}
    records, missing, skipped = [], [], Counter()

    ir_labels = {}
    for source, name in split:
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
        records.append(dict(source="ir", name=name, path=ir_dir / name, split=split["ir", name],
                            boxes=boxes, kind=kind))

    for source, name in split:
        if source != "rdd":
            continue
        img = rdd_dir / "images" / name
        xml = rdd_dir / "annotations" / "xmls" / (Path(name).stem + ".xml")
        if not img.exists() or not xml.exists():
            missing.append(name)
            continue
        boxes, others = read_rdd(xml, img)
        kind = "pothole" if boxes else "other_damage" if others else "clean"
        records.append(dict(source="rdd", name=name, path=img, split=split["rdd", name], boxes=boxes, kind=kind))

    if missing:
        raise SystemExit(f"{len(missing)} images or labels are missing, for example {missing[:3]}.\n"
                         "The data folder differs from the listing the split was made from.")
    facts = dict(indian_roads_pothole_class=ir_class, indian_roads_class_table=table, skipped=dict(skipped),
                 rdd_pothole_boxes=sum(len(r["boxes"]) for r in records if r["source"] == "rdd"))
    return records, facts


def drop_numbered_neighbours(records):
    """Indian Roads bursts: remove files numbered next to a file held out for testing."""
    rank = {"train": 0, "val": 1, "test": 2}
    held = defaultdict(set)
    for r in records:
        if r["source"] == "ir":
            fam, num = family_and_number(Path(r["name"]).stem)
            r["seq"] = (fam, num)
            held[fam, r["split"]].add(num)
    keep, dropped = [], 0
    for r in records:
        if r["source"] == "ir":
            fam, num = r["seq"]
            near = set(range(num - FRAME_GAP, num + FRAME_GAP + 1))
            if any(near & held[fam, s] for s in ("val", "test") if rank[s] > rank[r["split"]]):
                dropped += 1
                continue
        keep.append(r)
    return keep, dropped


def drop_repeats_in_test(records):
    """Byte-identical files inside one split would count the same photo twice."""
    seen, keep = set(), []
    for r in records:
        r["md5"] = hashlib.md5(r["path"].read_bytes()).hexdigest()
        if (r["split"], r["md5"]) not in seen:
            seen.add((r["split"], r["md5"]))
            keep.append(r)
    return keep, len(records) - len(keep)


def limit_train_negatives(records, seed=0):
    """Val and test keep every image. Training keeps as many pothole-free RDD images as
    pothole ones, and half as many bump and unpaved ones, so potholes are not swamped."""
    rng = random.Random(seed)
    train_pos = Counter(r["source"] for r in records if r["split"] == "train" and r["boxes"])
    keep = [r for r in records if r["split"] != "train" or r["boxes"]]
    for source, share in (("rdd", 1.0), ("ir", 0.5)):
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


def cluster(r):
    """Images that are not independent of each other share a cluster, for the confidence intervals."""
    if r["source"] == "rdd":
        return r["name"]
    fam, num = r["seq"]
    return f"{fam}_{num // BLOCK}"


def summarise(records):
    table = defaultdict(Counter)
    for r in records:
        row = table[f'{r["source"]}/{r["split"]}']
        row[r["kind"]] += 1
        row["pothole_boxes"] += len(r["boxes"])
    return {k: dict(sorted(v.items())) for k, v in sorted(table.items())}


def prepare(data_root, out, results, device, ir_class=None, embed_weights="yolov8s.pt"):
    out, results = Path(out), Path(results)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} is already prepared. To redo it, delete that folder first.")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} has files from an unfinished run. Delete that folder and run prepare again.")
    results.mkdir(parents=True, exist_ok=True)

    print("1/4 Reading labels")
    records, facts = collect(data_root, ir_class)
    print(f"  Indian Roads pothole class: {facts['indian_roads_pothole_class']}")
    if facts["rdd_pothole_boxes"] != 3187:
        print(f"  NOTE: expected 3187 RDD2022 India pothole boxes, found {facts['rdd_pothole_boxes']}")
    facts["found"] = summarise(records)
    rng = random.Random(0)
    for source in ("rdd", "ir"):
        pos = [r for r in records if r["source"] == source and r["boxes"] and r["split"] == "train"]
        contact_sheet([(r["path"], r["boxes"], r["name"]) for r in rng.sample(pos, min(20, len(pos)))],
                      results / f"check_labels_{source}.jpg")

    print("2/4 Removing repeated and look-alike images")
    records, facts["dropped_repeats"] = drop_repeats_in_test(records)
    records, facts["dropped_numbered_neighbours"] = drop_numbered_neighbours(records)
    paths, splits = [r["path"] for r in records], [r["split"] for r in records]
    leaks = find_leaks(paths, splits, embed(paths, embed_weights, device))
    facts["dropped_lookalikes"] = dict(Counter(f'{records[i]["source"]}/{records[i]["split"]}' for i in leaks))
    pairs = sorted(leaks.items())
    sample = rng.sample(pairs, min(10, len(pairs)))
    contact_sheet([(records[i]["path"], [], f'{tag} {records[i]["name"]}')
                   for pair in sample for i, tag in zip(pair, ("dropped", "matches"))],
                  results / "check_lookalikes.jpg", columns=4)
    share = len(leaks) / max(1, sum(s != "test" for s in splits))
    if share > 0.3:
        print(f"  NOTE: {share:.0%} of train and val images look like a held-out image. Check check_lookalikes.jpg.")
    records = [r for i, r in enumerate(records) if i not in leaks]

    print("3/4 Choosing training images without potholes")
    records = limit_train_negatives(records)
    facts["used"] = summarise(records)

    print(f"4/4 Copying {len(records)} images to {out}")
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
                             kind=r["kind"], boxes=r["boxes"], cluster=cluster(r)))
    # val here is RDD plus Indian Roads; YOLO uses it only to pick its best epoch.
    (out / "data.yaml").write_text(f'path: "{out.resolve().as_posix()}"\ntrain: images/train\nval: images/val\n'
                                   "names:\n  0: pothole\n")
    (results / "data_report.json").write_text(json.dumps(facts, indent=2))
    (out / "manifest.json").write_text(json.dumps(manifest))
    print(json.dumps(facts["used"], indent=2))
    print(f"\nDone. Please look at the three check_*.jpg pictures in {results}")
