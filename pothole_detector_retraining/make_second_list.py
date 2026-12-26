"""Makes splits/second.csv. Already done, kept to show how the photos were picked. Not needed to train.

Needs the Brazilian dataset unzipped: metadata.csv, labels/ and the photos. Its own train and val parts
are put together and split again by recording, because its val part holds only 64 potholes. Night photos
are left out. Every picked photo is then compared with all photos of its test part, and with the other
part of this split, and dropped if it shows the same place. The test part itself stays as published.

  python make_second_list.py pick FOLDER                 which photos to look at
  python make_second_list.py compare FOLDER WEIGHTS      which of them to drop, saved as FOLDER/dropped.json
  python make_second_list.py write FOLDER                write the list with their places in the zip files
"""
import collections
import csv
import json
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

OUT = Path(__file__).parent / "splits" / "second.csv"
TAKE = {"val": (250, 350), "train": (1000, 500)}  # photos with patches only, and without either


def pick(folder):
    rng = random.Random(20261226)
    with open(folder / "metadata.csv", newline="") as f:
        meta = [r for r in csv.DictReader(f) if r["split"] != "test" and r["scene"] != "night"]
    recordings = collections.defaultdict(list)
    for r in meta:
        recordings[r["recording"]].append(r)
    potholes = lambda rs: sum(int(r["potholes"]) for r in rs)
    total, val, n = potholes(meta), set(), 0
    with_holes = [k for k in sorted(recordings) if potholes(recordings[k])]
    rng.shuffle(with_holes)
    for k in with_holes:  # about a quarter of the potholes, no recording with over a tenth of them
        if n < .25 * total and potholes(recordings[k]) <= .1 * total:
            val.add(k)
            n += potholes(recordings[k])
    val |= {k for k in sorted(recordings) if not potholes(recordings[k]) and rng.random() < .25}
    chosen = []
    for split in ("val", "train"):
        rs = [r for r in meta if (r["recording"] in val) == (split == "val")]
        holes = [r for r in rs if int(r["potholes"])]
        patches = [r for r in rs if not int(r["potholes"]) and int(r["patches"])]
        clean = [r for r in rs if not int(r["potholes"]) and not int(r["patches"])]
        a, b = TAKE[split]
        chosen += [dict(image=r["image_id"], split=split, zip=r["split"], recording=r["recording"])
                   for r in holes + rng.sample(patches, a) + rng.sample(clean, b)]
    return chosen


class Remote:
    """Lets zipfile read the list of contents of a zip on the web without downloading all of it."""

    def __init__(self, url):
        self.url, self.at = url, 0
        ask = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(ask, timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = [0, self.at, self.size][whence] + offset
        return self.at

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.at + n, self.size)
        if end <= self.at:
            return b""
        ask = urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-{end - 1}"})
        with urllib.request.urlopen(ask, timeout=60) as r:
            data = r.read()
        self.at += len(data)
        return data


def compare(folder, embed_weights="yolov8s.pt"):
    from abroad import seen_before
    from lookalikes import embed
    chosen, test = pick(folder), sorted((folder / "img" / "test").glob("*.jpg"))
    photo = lambda r: folder / "img" / r["zip"] / f"{r['image']}.jpg"
    vectors = embed([photo(r) for r in chosen] + test, embed_weights, "cpu")
    n = len(chosen)
    drop = set(seen_before([photo(r) for r in chosen], test, vectors))
    print(len(drop), "of", n, "look like a test photo:", collections.Counter(chosen[i]["split"] for i in drop))
    left = [i for i in range(n) if i not in drop]
    train, val = ([i for i in left if chosen[i]["split"] == s] for s in ("train", "val"))
    same = seen_before([photo(chosen[i]) for i in train], [photo(chosen[i]) for i in val], vectors[train + val])
    print(len(same), "training photos look like a validation photo")
    drop |= {train[i] for i in same}
    (folder / "dropped.json").write_text(json.dumps([chosen[i]["image"] for i in sorted(drop)]))


def write(folder):
    from second import URL
    dropped = set(json.loads((folder / "dropped.json").read_text()))
    chosen = [r for r in pick(folder) if r["image"] not in dropped]
    place = {}
    for part in ("train", "val"):
        z = zipfile.ZipFile(Remote(URL.format(part)))
        entries = sorted(z.infolist(), key=lambda e: e.header_offset)
        ends = [e.header_offset for e in entries[1:]] + [z.start_dir]
        for e, end in zip(entries, ends):
            # Photos are stored as they are and nothing follows them, so each one ends where the next entry starts.
            if e.filename.endswith(".jpg"):
                assert e.compress_type == zipfile.ZIP_STORED and not e.flag_bits & 8
                place[part, Path(e.filename).stem] = dict(start=end - e.file_size, size=e.file_size, crc=e.CRC)
    labels = lambda r: (folder / "labels" / r["zip"] / f"{r['image']}.txt").read_text().split()
    out = [{**r, **place[r["zip"], r["image"]], "boxes": " ".join(labels(r))} for r in chosen]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(len(out), "photos written")


if __name__ == "__main__":
    step, folder = sys.argv[1], Path(sys.argv[2])
    if step == "pick":
        print(json.dumps(pick(folder)))
    elif step == "compare":
        compare(folder, *sys.argv[3:])
    else:
        write(folder)
