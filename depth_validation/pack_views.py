"""
Pack what the video depth method looks at into one small file, for working on version 2.

    python depth_validation/pack_views.py

For every pothole view on the seven old CARD roads it keeps the piece of road around the
pothole from each photo, the camera motion, the box, the laser depth and version 1's answer.
Nothing is downloaded. It writes data/video_views.zip.

These seven roads have all been used, so nothing measured on this file is a test result.
"""

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from card_data import DATA_DIR, ROADS, Road
from evaluate_formulas import number_potholes
from laser_measure import Plane
from video_depth import SWEEP_M, RoadGrid, View, _pixels, pick_photos
from video_depth_check import check_road

SPARE_M = 0.35      # Road kept beyond the grid, because lining up the photos moves them a little


def crop(view, grid, K):
    """The part of a photo that shows the grid at any height that is tried, and its top left corner."""
    u = np.array([grid.u[0] - SPARE_M, grid.u[-1] + SPARE_M])
    w = np.array([max(grid.w[0] - SPARE_M, 1.0), grid.w[-1] + SPARE_M])
    uu, ww = np.meshgrid(u, w)
    flat = uu[..., None] * grid.plane.right + ww[..., None] * grid.plane.forward - grid.plane.height * grid.plane.normal
    points = np.concatenate([flat - below * grid.plane.normal for below in SWEEP_M])
    moved = points @ view.rotation.T + view.shift
    rows, cols = view.image.shape
    if (moved[..., 2] <= 0.5).any():        # Road beside or behind the camera: keep everything below the middle
        return view.image[rows // 2:], (0, rows // 2)
    x, y = _pixels(view, points, K)
    x0, x1 = (int(np.clip(v, 0, cols)) for v in (np.floor(x.min()) - 5, np.ceil(x.max()) + 5))
    y0, y1 = (int(np.clip(v, 0, rows)) for v in (np.floor(y.min()) - 5, np.ceil(y.max()) + 5))
    return view.image[y0:y1, x0:x1], (x0, y0)


def pack(archive, row, reference, others, K, box, plane):
    """Store one view. Views that the method refuses because of the box alone are stored without photos."""
    name = f"{row['road']}_{row['group']}_{row['frame']}"
    views = []
    try:
        grid = RoadGrid(box, K, plane)
        views = [View(reference, np.eye(3), np.zeros(3)), *pick_photos(grid, others, K)]
    except ValueError:
        pass
    record = {"row": {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()},
              "K": K.tolist(), "box": [float(v) for v in box], "normal": plane.normal.tolist(),
              "height": float(plane.height), "photo_shape": reference.shape, "photos": []}
    for i, view in enumerate(views):
        piece, corner = crop(view, grid, K)
        if not piece.size:
            continue
        archive.writestr(f"{name}_{i}.png", cv2.imencode(".png", piece)[1].tobytes())
        record["photos"].append({"file": f"{name}_{i}.png", "corner": corner,
                                 "rotation": view.rotation.tolist(), "shift": np.ravel(view.shift).tolist()})
    archive.writestr(f"{name}.json", json.dumps(record, default=lambda v: v.item()))


def stored_views(archive):
    """
    Every stored view as (row, arguments for measure_pothole), or (row, None) without photos.

    Two boxes in one photo can show the same pothole and then share their file names, so the
    files are read in the order they were written: each view's photos, then its description.
    """
    photos = []
    for entry in archive.infolist():
        if entry.filename.endswith(".png"):
            photos.append(archive.read(entry))
        elif entry.filename.endswith(".json"):
            yield unpack(json.loads(archive.read(entry)), photos)
            photos = []


def unpack(record, photos):
    if len(photos) != len(record["photos"]):
        raise ValueError(f"{record['row']}: {len(photos)} photos, expected {len(record['photos'])}")
    views = []
    for photo, data in zip(record["photos"], photos):
        piece = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        image = np.zeros(record["photo_shape"], np.uint8)
        x, y = photo["corner"]
        image[y:y + piece.shape[0], x:x + piece.shape[1]] = piece
        views.append(View(image, np.array(photo["rotation"]), np.array(photo["shift"])))
    if not views:
        return record["row"], None
    plane = Plane(np.array(record["normal"]), record["height"])
    return record["row"], (views[0].image, views[1:], np.array(record["K"]), record["box"], plane)


def main():
    parser = argparse.ArgumentParser(description="Pack the views of the seven old roads into one file.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=DATA_DIR.parent / "video_views.zip")
    parser.add_argument("--roads", nargs="+", choices=ROADS, default=ROADS)
    args = parser.parse_args()

    table = pd.read_csv(HERE / "results" / "card_boxes.csv")
    table["pothole"] = -1
    table.loc[table["real"], "pothole"] = number_potholes(table[table["real"]])
    rows, memory = [], io.BytesIO()
    with zipfile.ZipFile(memory, "w") as archive:
        for name in args.roads:
            try:
                road = Road(name, args.data_dir)
            except FileNotFoundError as error:
                sys.exit(str(error))
            rows += check_road(road, table, keep=lambda *view: pack(archive, *view))
        archive.writestr("views.csv", pd.DataFrame(rows).to_csv(index=False))
    args.output.write_bytes(memory.getvalue())
    print(f"\nDone: {len(rows)} views, {args.output.stat().st_size / 1e6:.0f} MB. Please send this file:\n{args.output}")


if __name__ == "__main__":
    main()
