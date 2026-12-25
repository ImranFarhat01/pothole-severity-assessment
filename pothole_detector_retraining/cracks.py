"""Build a second training folder that also holds the crack labels RDD2022 already has.

The split does not change. Training gets every RDD2022 photo of the training part, plus the same
Indian Roads photos as before. Validation is the same photos. Test photos are never copied here.
"""
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from labels import DAMAGE_CLASSES, find_folders, read_rdd_all
from prepare import SPLIT_FILE

NAMES = ("pothole", "crack", "alligator crack")


def add_cracks(data_root, base, out):
    base, out = Path(base), Path(out)
    if (out / "data.yaml").exists():
        raise SystemExit(f"{out} is already prepared.")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} has files from an unfinished run. Delete that folder and run this again.")
    if not (base / "manifest.json").exists():
        raise SystemExit("Run the prepare step first.")
    manifest = json.loads((base / "manifest.json").read_text())
    rdd_dir, _ = find_folders(data_root)
    with open(SPLIT_FILE, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["source"] == "rdd" and r["split"] in ("train", "val")]

    jobs = []  # (split, photo, name, label lines)
    counts = {s: Counter() for s in ("train", "val")}
    for r in rows:
        photo = rdd_dir / "images" / r["image"]
        xml = rdd_dir / "annotations" / "xmls" / (photo.stem + ".xml")
        if not photo.exists() or not xml.exists():
            raise SystemExit(f"{photo} or its label is missing. Send this message to Claude.")
        boxes = [(DAMAGE_CLASSES[c], b) for c, b in read_rdd_all(xml, photo) if b and c in DAMAGE_CLASSES]
        jobs.append((r["split"], photo, f"rdd_{photo.stem}", boxes))
    for m in manifest:
        if m["source"] == "ir" and m["split"] == "train":
            jobs.append(("train", base / m["image"], Path(m["image"]).stem, [(0, b) for b in m["boxes"]]))

    # The photos and pothole boxes must agree with the folder every other model used.
    new = {(s, name): [b for c, b in boxes if c == 0] for s, _, name, boxes in jobs}
    old = {(m["split"], Path(m["image"]).stem): m["boxes"] for m in manifest if m["split"] != "test"}
    held_out = {Path(m["image"]).stem for m in manifest if m["split"] == "test" and m["source"] == "rdd"}
    if any(new.get(k) != v for k, v in old.items()) or {k for k in new if k[0] == "val"} != {k for k in old if k[0] == "val"}:
        raise SystemExit("The labels differ from the prepared folder. Send this message to Claude.")
    if held_out & {name for _, name in new}:
        raise SystemExit("A test photo would end up in training. Send this message to Claude.")

    print(f"Copying {len(jobs)} images to {out}")
    for split, photo, name, boxes in jobs:
        img, lbl = out / "images" / split / f"{name}.jpg", out / "labels" / split / f"{name}.txt"
        img.parent.mkdir(parents=True, exist_ok=True)
        lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(photo, img)
        lbl.write_text("".join(f"{c} " + " ".join(f"{v:.6f}" for v in b) + "\n" for c, b in boxes))
        counts[split]["photos"] += 1
        counts[split].update(NAMES[c] + " labels" for c, _ in boxes)
    (out / "data.yaml").write_text(f'path: "{out.resolve().as_posix()}"\ntrain: images/train\nval: images/val\n'
                                   "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    print(json.dumps(counts, indent=2))
    print("Done.")
