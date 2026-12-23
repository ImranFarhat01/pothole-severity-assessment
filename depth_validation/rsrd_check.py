"""
Test the distance and depth formulas on car-camera photos with laser scans.

    python depth_validation/download_rsrd.py
    python depth_validation/rsrd_check.py

The laser finds dips in the road; `--find` lists them all. Most turned out to be
grass, drains, manholes and cracks, so the list was checked by eye against the
photos before any formula was scored. The result is rsrd_reviewed.csv, with
clear potholes marked "pothole" and broken hollows in concrete "broken_patch".
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from download_rsrd import DATA_DIR
from laser_measure import measure_hole
from road_geometry import Camera, ground_distance
from rsrd_data import HEIGHT, WIDTH, find_dips, load_frame, road_plane
from stereo_check import score

RANGE_M = (1.0, 15.0)
EDGE_PX = 3                 # A box this close to the photo's side is cut off
CHECK_M = (2, 3, 4, 5, 6, 7, 8)


def tilted_distance(v, height_m, tilt, focal, cy):
    """Exact ground distance at pixel row v for a camera tilted down by `tilt` radians."""
    return height_m / np.tan(tilt + np.arctan((v - cy) / focal))


def level_camera(height_m, tilt, focal, cy):
    """The same camera as road_geometry.py describes it: only a height, a horizon and a focal length."""
    return Camera(height_m, float((cy - focal * np.tan(tilt)) / HEIGHT), focal / WIDTH)


def list_dips(data_dir, names):
    rows = []
    for name in names:
        frame = load_frame(data_dir, name)
        plane = road_plane(frame.points)
        for mask in find_dips(frame.points, plane) if plane else []:
            box = (*frame.pixels[mask].min(axis=0), *frame.pixels[mask].max(axis=0))
            hole, reason = measure_hole(frame.points, frame.pixels, box, RANGE_M)
            rows.append({"frame": name, **dict(zip(("x0", "y0", "x1", "y1"), box)), "result": reason,
                         "depth_cm": hole.depth_m * 100 if hole else np.nan})
    return pd.DataFrame(rows)


def road_rows(data_dir, names):
    """Camera setup in every frame, and the photo row where the laser sees each distance."""
    rows = []
    for name in names:
        frame = load_frame(data_dir, name)
        plane = road_plane(frame.points)
        if plane is None:
            continue
        along = frame.points @ plane.forward
        centre = (np.abs(frame.points @ plane.right) < 0.5) & (np.abs(plane.below(frame.points)) < 0.05)
        for distance in CHECK_M:
            near = centre & (np.abs(along - distance) < 0.1)
            if near.sum() >= 10:
                rows.append({"frame": name, "height_m": plane.height, "tilt": np.arcsin(-plane.normal[2]),
                             "focal": frame.focal, "cy": frame.cy, "laser_m": along[near].mean(),
                             "row": frame.pixels[near, 1].mean()})
    return pd.DataFrame(rows)


def errors(estimate, truth):
    percent = (np.asarray(estimate) / np.asarray(truth) - 1) * 100
    percent = percent[np.isfinite(percent)]
    return {"count": int(len(percent)), "median_error_percent": round(float(np.median(np.abs(percent))), 1),
            "median_bias_percent": round(float(np.median(percent)), 1),
            "nine_in_ten_within_percent": round(float(np.percentile(np.abs(percent), 90)), 1)}


def score_distance(table):
    """The camera is measured once per day, then used unchanged for every photo of that day."""
    table = table.copy()
    day = table["frame"].str[:8]
    for column in ("height_m", "tilt"):
        table[column] = table.groupby(day)[column].transform("median")
    exact = [tilted_distance(r.row, r.height_m, r.tilt, r.focal, r.cy) for r in table.itertuples()]
    level = [ground_distance(r.row / HEIGHT, WIDTH, HEIGHT, level_camera(r.height_m, r.tilt, r.focal, r.cy))
             for r in table.itertuples()]
    # Before the fix, the formula left out the focal length.
    old = [d * HEIGHT / r.focal for d, r in zip(level, table.itertuples())]
    assumed = [ground_distance(r.row / HEIGHT, WIDTH, HEIGHT) for r in table.itertuples()]
    return {"photos": int(table["frame"].nunique()),
            "camera_height_m": round(float(table["height_m"].median()), 2),
            "camera_tilt_deg": round(float(np.degrees(table["tilt"].median())), 1),
            "tilt_corrected": errors(exact, table["laser_m"]),
            "our_formula_measured_camera": errors(level, table["laser_m"]),
            "formula_before_the_fix_measured_camera": errors(old, table["laser_m"]),
            "our_formula_assumed_camera": errors(assumed, table["laser_m"]),
            "assumed_camera_no_answer": int(np.isinf(assumed).sum())}


def measure_reviewed(data_dir, reviewed):
    rows = []
    for item in reviewed.itertuples():
        if item.x0 < EDGE_PX or item.x1 > WIDTH - EDGE_PX:
            continue
        frame = load_frame(data_dir, item.frame)
        hole, _ = measure_hole(frame.points, frame.pixels, (item.x0, item.y0, item.x1, item.y1), RANGE_M)
        if hole is None:
            continue
        rows.append({"pothole": item.pothole, "kind": item.kind, "frame": item.frame,
                     "depth_measured_cm": 100 * hole.depth_m, "width_m": hole.width_m, "length_m": hole.length_m,
                     "road_noise_cm": 100 * hole.road_noise_m})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Check the formulas against RSRD's laser scans.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--find", action="store_true", help="only list every dip the laser finds, for checking by eye")
    args = parser.parse_args()
    names = sorted({p.stem for p in (args.data_dir / "pcd").glob("*.pcd")})
    if not names:
        sys.exit(f"No RSRD data in {args.data_dir}. Run depth_validation/download_rsrd.py first.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.find:
        list_dips(args.data_dir, names).round(2).to_csv(args.out_dir / "rsrd_all_dips.csv", index=False)
        return

    distance = score_distance(road_rows(args.data_dir, names))
    reviewed = pd.read_csv(HERE / "rsrd_reviewed.csv", dtype={"frame": str})
    reviewed = reviewed[reviewed["frame"].isin(names)]
    views = measure_reviewed(args.data_dir, reviewed)
    results = {"distance": distance}
    for name, part in (("clear_potholes", views[views["kind"] == "pothole"]), ("with_broken_patches", views)):
        results[name] = score(part)[0]
    results["repeat_views_spread_cm"] = round(float(views.groupby("pothole")["depth_measured_cm"].std().median()), 2)
    results["road_noise_cm"] = round(float(views["road_noise_cm"].median()), 2)
    views.round(4).to_csv(args.out_dir / "rsrd_potholes.csv", index=False)
    (args.out_dir / "rsrd_formula_check.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
