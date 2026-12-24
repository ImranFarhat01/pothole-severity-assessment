"""
Save real potholes from CARD's laser scans as 3D height grids for the app.

    python depth_validation/export_surfaces.py

Needs the CARD download (download_card.py). For each pothole the photo with the
best laser cover is used. Heights are averages over 4 cm cells, relative to the
flat road around the hole. Cells the laser missed are filled in from their
neighbours, and `laser_cover` says what share was really measured.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.interpolate import griddata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from card_data import DATA_DIR, REGION, Road
from evaluate_formulas import MIN_REAL_DEPTH_CM, SAME_POTHOLE_M
from laser_measure import CELL_M, EDGE_DEPTH_M, measure_hole

OUT = HERE.parent / "streamlit_app" / "assets" / "measured_potholes.json"
CREDIT = ("Heights computed from laser scans of the CARD dataset (Germany batch 1, CC BY 4.0, "
          "arXiv 2605.05014). Averaged over 4 cm cells, with gaps filled in.")
MARGIN_M = 0.24          # Road shown around the hole
MAX_HEIGHT_M = 0.30      # Points further from the road are cars, kerbs or noise
MIN_COVER = 0.70


def height_grid(points, hole):
    """Heights around a hole as a dict ready for JSON, or None when the laser cover is poor."""
    offset = points - hole.centre
    across, along = offset @ hole.plane.right, offset @ hole.plane.forward
    below = hole.plane.below(points)
    half = [np.ceil((size / 2 + MARGIN_M) / CELL_M) * CELL_M for size in (hole.length_m, hole.width_m)]
    edges = [np.arange(-h, h + CELL_M / 2, CELL_M) for h in half]
    near = np.abs(below) < MAX_HEIGHT_M
    count = np.histogram2d(along[near], across[near], bins=edges)[0]
    total = np.histogram2d(along[near], across[near], bins=edges, weights=below[near])[0]
    hit = count > 0
    if hit.mean() < MIN_COVER:
        return None
    mean = np.divide(total, count, out=np.zeros(count.shape), where=hit)
    cells = np.argwhere(hit)
    rows, cols = np.indices(count.shape)
    filled = griddata(cells, mean[hit], (rows, cols), method="linear")
    filled = np.where(np.isnan(filled), griddata(cells, mean[hit], (rows, cols), method="nearest"), filled)

    y, x = ((e[:-1] + e[1:]) / 2 for e in edges)
    low = filled > max(EDGE_DEPTH_M, 2 * hole.road_noise_m)
    low &= (np.abs(y) <= hole.length_m / 2 + CELL_M)[:, None] & (np.abs(x) <= hole.width_m / 2 + CELL_M)[None, :]
    parts, found = ndimage.label(low, np.ones((3, 3)))
    if found == 0:
        return None
    volumes = ndimage.sum(filled, parts, range(1, found + 1))
    inside = parts == int(np.argmax(volumes)) + 1
    return {
        "depth_cm": round(hole.depth_m * 100, 1),
        "width_cm": round(hole.width_m * 100),
        "length_cm": round(hole.length_m * 100),
        "road_noise_cm": round(hole.road_noise_m * 100, 2),
        "laser_cover": round(float(hit.mean()), 2),
        "x_cm": np.round(x * 100, 1).tolist(),
        "y_cm": np.round(y * 100, 1).tolist(),
        "z_cm": np.round(-filled * 100, 2).tolist(),
        "inside": inside.astype(int).tolist(),
    }


def road_potholes(road):
    """The best view of each pothole on one road."""
    best = []
    for frame in road.frames:
        points = road.laser_points(frame)
        pixels = road.project(points)
        for box in road.boxes(frame):
            hole, _ = measure_hole(points, pixels, box)
            if hole is None or hole.depth_m * 100 < MIN_REAL_DEPTH_CM:
                continue
            place = road.to_world(frame, hole.centre)
            grid = height_grid(points, hole)
            if place is None or grid is None:
                continue
            grid = {"road": road.name, "frame": frame.time, **grid}
            for known in best:
                if np.linalg.norm(known[0] - place) < SAME_POTHOLE_M:
                    if grid["laser_cover"] > known[1]["laser_cover"]:
                        known[1] = grid
                    break
            else:
                best.append([place, grid])
    return [grid for _, grid in best]


def main():
    parser = argparse.ArgumentParser(description="Save laser-measured potholes for the app's 3D view.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--per-road", type=int, default=3, help="deepest potholes to keep from each road")
    args = parser.parse_args()

    kept = []
    for folder in sorted((args.data_dir / REGION).glob("*/")):
        found = sorted(road_potholes(Road(folder.name, args.data_dir)), key=lambda p: -p["depth_cm"])
        print(f"{folder.name}: {len(found)} potholes with good laser cover, {len(found[:args.per_road])} saved", flush=True)
        kept += found[:args.per_road]
    if not kept:
        raise SystemExit(f"No pothole with good laser cover in {args.data_dir / REGION}")
    kept.sort(key=lambda p: -p["depth_cm"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"credit": CREDIT, "potholes": kept}, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Saved {len(kept)} potholes to {args.out}")


if __name__ == "__main__":
    main()
