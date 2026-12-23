"""Version 1 of the split, using file names only. Replaced by places.py (version 2).

Version 1 was never used for training. Its file list is still used to check that
no image is missing.

This was run once, before any training, and its output (splits/split_v1.csv) is
committed. Do not regenerate it after seeing results: a test set that changes
after the fact is not a held-out test set.

RDD2022 numbers look shuffled (neighbouring numbers are no more likely to both
hold potholes than any two images), so images are drawn at random, separately
for those with and without a pothole.

Indian Roads files are bursts of the same spot under neighbouring numbers, so
whole blocks of 25 consecutive numbers move together.

prepare.py later compares the images themselves and removes look-alikes.
"""
import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path

SEED = 20261223
SHARES = (("test", 0.20), ("val", 0.10))  # the rest is train
BLOCK = 25


def family_and_number(stem):
    """'PotHoles_592 - Copy' -> ('PotHoles', 592)."""
    m = re.match(r"(.*?)[_+]*(\d+)", stem)
    return (m.group(1), int(m.group(2))) if m else (stem, 0)


def assign(units, rng):
    """units: list of lists of names. Fill test, then val, up to their share."""
    units = sorted(units)
    rng.shuffle(units)
    total = sum(map(len, units))
    out, i = {}, 0
    for split, share in SHARES:
        count = 0
        while i < len(units) and count + len(units[i]) / 2 < share * total:
            out.update(dict.fromkeys(units[i], split))
            count += len(units[i])
            i += 1
    for unit in units[i:]:
        out.update(dict.fromkeys(unit, "train"))
    return out


def make_split(rdd_names, d40_names, ir_names):
    rng = random.Random(SEED)
    d40 = set(d40_names)
    rows = []
    for group in (sorted(d40), sorted(set(rdd_names) - d40)):
        rows += [("rdd", n, s) for n, s in assign([[n] for n in group], rng).items()]
    rng = random.Random(SEED + 1)
    families = defaultdict(lambda: defaultdict(list))
    for name in sorted(ir_names):
        family, number = family_and_number(Path(name).stem)
        families[family][number // BLOCK].append(name)
    for family in sorted(families):
        rows += [("ir", n, s) for n, s in assign(list(families[family].values()), rng).items()]
    return sorted(rows)


def names_from_tree(path):
    """Read a Windows `tree /F /A` listing of the data folder."""
    text = Path(path).read_text(errors="replace")
    ir, rest = text.split("RDD2022 India Pothole D40", 1)
    subset, full = rest.split("RDD2022_released_through_CRDDC2022", 1)
    xmls = lambda s: {m + ".jpg" for m in re.findall(r"(India_\d+)\.xml", s)}
    ir_names = {line.strip("| ").strip() for line in ir.splitlines() if ".jpg" in line}
    return xmls(full), xmls(subset), ir_names


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tree")
    p.add_argument("--out", default=str(Path(__file__).parent / "splits" / "split_v1.csv"))
    a = p.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} already exists. The split is meant to stay fixed.")
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["source", "image", "split"])
        w.writerows(make_split(*names_from_tree(a.tree)))
