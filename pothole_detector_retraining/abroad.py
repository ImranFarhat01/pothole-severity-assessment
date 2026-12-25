"""Fetch the Japanese and Czech pothole photos of RDD2022 and build a training folder from them.

The official download is one 13 GB file. splits/abroad.csv says where each needed photo sits in it,
so only those parts (about 280 MB) are fetched. For every photo with a pothole there is one without.
RDD2022 is by Arya et al., licence CC BY-SA 4.0: https://doi.org/10.6084/m9.figshare.21431547
"""
import csv
import hashlib
import json
import shutil
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

LIST = Path(__file__).parent / "splits" / "abroad.csv"
URL = "https://ndownloader.figshare.com/files/38030910"


class Source:
    """Reads parts of the big file. Figshare hands out a direct link that is valid for ten seconds."""

    def __init__(self, url=URL):
        self.url, self.link, self.since, self.lock = url, None, 0, threading.Lock()

    def direct(self):
        with self.lock:
            if self.link is None or time.time() - self.since > 6:
                ask = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
                self.since = time.time()
                with urllib.request.urlopen(ask, timeout=60) as r:
                    self.link = r.geturl()
            return self.link

    def read(self, start, size):
        ask = urllib.request.Request(self.direct(), headers={"Range": f"bytes={start}-{start + size - 1}"})
        with urllib.request.urlopen(ask, timeout=60) as r:
            if r.status != 206:
                raise OSError("the server ignored the requested range")
            return r.read()


def fetch(row, folder, source, tries=6):
    """Download one photo unless it is already there. The checksum must match."""
    path = folder / row["image"]
    if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == row["md5"]:
        return
    for attempt in range(tries):
        try:
            data = zlib.decompress(source.read(int(row["start"]), int(row["size"])), -15)
            if hashlib.md5(data).hexdigest() != row["md5"]:
                raise OSError("wrong checksum")
            path.write_bytes(data)
            return
        except (OSError, zlib.error, urllib.error.URLError) as e:
            if attempt == tries - 1:
                raise SystemExit(f"\nThe download stopped at {row['image']}: {e}\n"
                                 "Check the internet connection and run the same line again. It continues from here.")
            time.sleep(2 ** attempt)


def seen_before(new, known, vectors, threads=8):
    """Numbers of the new photos that show the same place as a known photo."""
    from lookalikes import compare, describe, matches
    near = np.argpartition(-(vectors[:len(new)] @ vectors[len(new):].T), min(15, len(known) - 1), axis=1)[:, :15]
    with ThreadPoolExecutor(threads) as pool:
        a, b = list(pool.map(describe, new)), list(pool.map(describe, known))
        pairs = [(i, int(j)) for i, row in enumerate(near) for j in row]
        hits = pool.map(lambda p: matches(compare(a[p[0]], b[p[1]])), pairs)
        return sorted({p[0] for p, hit in zip(pairs, hits) if hit})


def add_abroad(base, out, device, source=None, embed_weights="yolov8s.pt"):
    from lookalikes import embed
    base, out = Path(base), Path(out)
    if (out / "data.yaml").exists():
        raise SystemExit(f"{out} is already prepared.")
    if not (base / "manifest.json").exists():
        raise SystemExit("Run the prepare step first.")
    with open(LIST, newline="") as f:
        rows = list(csv.DictReader(f))
    source, folder = source or Source(), out / "downloads"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"1/3 Downloading {len(rows)} photos, {sum(int(r['size']) for r in rows) / 1e6:.0f} MB in total")
    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(pool.map(lambda r: fetch(r, folder, source), rows), 1):
            print(f"\r  {i}/{len(rows)}", end="", flush=True)

    print("\n2/3 Comparing them with every photo used to choose or test a model")
    # Validation and test photos, and all Indian Roads photos, because those test the partner model.
    known = [base / m["image"] for m in json.loads((base / "manifest.json").read_text())
             if m["split"] != "train" or m["source"] == "ir"]
    new = [folder / r["image"] for r in rows]
    same = set(seen_before(new, known, embed(new + known, embed_weights, device)))
    print(f"  {len(same)} left out because they look like one of those {len(known)} photos")

    print("3/3 Writing the training folder")
    counts = Counter()
    for part in ("images", "labels"):
        shutil.rmtree(out / part, ignore_errors=True)  # from an interrupted run of this step
    for i, r in enumerate(rows):
        if i in same:
            continue
        img = out / "images" / r["split"] / r["image"]
        lbl = out / "labels" / r["split"] / (Path(r["image"]).stem + ".txt")
        img.parent.mkdir(parents=True, exist_ok=True)
        lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / r["image"], img)
        v = r["boxes"].split()
        lbl.write_text("".join("0 " + " ".join(v[k:k + 4]) + "\n" for k in range(0, len(v), 4)))
        counts[f"{r['split']}, {'pothole' if v else 'no pothole'}"] += 1
        counts[f"{r['split']}, pothole boxes"] += len(v) // 4
    (out / "data.yaml").write_text(f'path: "{out.resolve().as_posix()}"\ntrain: images/train\nval: images/val\n'
                                   "names:\n  0: pothole\n")
    print(json.dumps(dict(sorted(counts.items())), indent=2))
    print("Done.")
