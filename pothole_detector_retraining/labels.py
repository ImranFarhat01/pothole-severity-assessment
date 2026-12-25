"""Read the two label formats and work out what each image contains."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

POTHOLE = "D40"
# Class ids when the detector also learns cracks. D01 and D11 are older codes for the same two cracks.
DAMAGE_CLASSES = {POTHOLE: 0, "D00": 1, "D01": 1, "D10": 1, "D11": 1, "D20": 2}
BUMP_FAMILIES = ("SB", "Speed", "UnMarkedBump")
UNPAVED_FAMILIES = ("UnPavedRoad", "AN_unpaved", "UngradedRoad")


def find_folders(data_root):
    """Locate the RDD2022 India train folder and the Indian Roads folder."""
    root = Path(data_root)
    if not root.is_dir():
        raise SystemExit(f"Folder not found: {root}\nPut the path in quotes, for example --data \"B:\\...\\data\"")
    rdd = next((d for d in root.rglob("India") if (d / "train" / "annotations" / "xmls").is_dir()), None)
    ir = next((d for d in root.rglob("Dataset3Class") if d.is_dir()), None)
    if rdd is None or ir is None:
        raise SystemExit(f"Could not find the RDD2022 'India' folder and the 'Dataset3Class' folder inside {root}")
    return rdd / "train", ir


def read_rdd(xml_path, image_path):
    """Return (pothole boxes as [cx, cy, w, h] in 0..1, set of other damage codes)."""
    rows = read_rdd_all(xml_path, image_path)
    return [b for name, b in rows if name == POTHOLE and b], {name for name, _ in rows if name != POTHOLE}


def read_rdd_all(xml_path, image_path):
    """Return [(damage code, [cx, cy, w, h]), ...]. The box is None if it has no area."""
    root = ET.parse(xml_path).getroot()
    w = float(root.findtext("size/width") or 0)
    h = float(root.findtext("size/height") or 0)
    if w <= 0 or h <= 0:
        with Image.open(image_path) as im:
            w, h = im.size
    rows = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = sorted((min(max(x1 / w, 0), 1), min(max(x2 / w, 0), 1)))
        y1, y2 = sorted((min(max(y1 / h, 0), 1), min(max(y2 / h, 0), 1)))
        ok = x2 > x1 and y2 > y1
        rows.append((name, [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1] if ok else None))
    return rows


def read_yolo(txt_path):
    """Return [(class id, [cx, cy, w, h]), ...], or None if the file is unusable."""
    rows = []
    for line in Path(txt_path).read_text(errors="ignore").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            cls, vals = int(float(parts[0])), [float(v) for v in parts[1:]]
        except ValueError:
            return None
        if len(vals) != 4 or any(v < 0 or v > 1 for v in vals) or vals[2] == 0 or vals[3] == 0:
            return None
        rows.append((cls, vals))
    return rows


def ir_family(name):
    return re.match(r"(.*?)[_+]*\d", name).group(1)


def ir_kind(name):
    """Group a file by what its name says it shows."""
    fam = ir_family(name)
    if fam.startswith("PotHoles"):
        return "pothole"
    if fam in BUMP_FAMILIES:
        return "bump"
    if fam in UNPAVED_FAMILIES:
        return "unpaved"
    return "unknown"


def guess_pothole_class(labels):
    """Find the Indian Roads class id that means pothole.

    The dataset has no class list, so compare file names with labels: the right
    id is in most PotHoles_* files and nearly no speed bump files. In the real data
    class 1 is in 69% of PotHoles_* files and 1.5% of bump files.
    Returns (class id or None, table of shares for the report).
    """
    ids = sorted({c for rows in labels.values() for c, _ in rows})
    table = {}
    for c in ids:
        table[c] = {}
        for kind in ("pothole", "bump", "unpaved"):
            files = [rows for n, rows in labels.items() if ir_kind(n) == kind and rows]
            hits = sum(any(k == c for k, _ in rows) for rows in files)
            table[c][kind] = round(hits / len(files), 3) if files else 0.0
    good = [c for c in ids if table[c]["pothole"] >= 0.5 and table[c]["bump"] <= 0.2]
    return (good[0] if len(good) == 1 else None), table
