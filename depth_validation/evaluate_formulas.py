"""
Compare this project's distance, size and depth formulas with CARD's laser scans.

    python depth_validation/evaluate_formulas.py

No model is trained. Three versions of the depth formula are scored:

    assumed camera    road_geometry.py as it is, with its assumed camera setup
    measured camera   same formulas, with the camera's real height, horizon and focal length
    laser size        the depth formula given the true width and length

They are compared with a plain guess: the median depth of the potholes on the
other roads. A formula that cannot beat that guess carries no useful information.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from card_data import DATA_DIR, REGION, Road
from laser_measure import measure_hole, road_plane
from road_geometry import DEFAULT_CAMERA, Camera, box_geometry, depth_prior_cm

MIN_REAL_DEPTH_CM = 1.5      # Shallower dips are not counted as potholes
SAME_POTHOLE_M = 1.0
VERSIONS = ("assumed", "measured", "laser_size")
NAMES = {"assumed": "Formula, assumed camera", "measured": "Formula, measured camera",
         "laser_size": "Formula, laser width and length", "guess": "Plain guess (other roads' median)"}


def keep_separate_views(road):
    """Drop photos without a car position and repeats from a waiting car. Returns the counts."""
    times = [f.time for f in road.frames]
    kept, unplaced, too_close = road.trajectory.separate_views(times)
    print(f"  {len(kept)} photos used. Left out: {unplaced} without a car position, "
          f"{too_close} taken before the car moved another 1 m", flush=True)
    if unplaced:
        print(f"  {road.trajectory.coverage(times)}")
    road.frames = [f for f in road.frames if f.time in set(kept)]
    return {"used": len(kept), "no_position": unplaced, "car_not_moved": too_close}


def irc_depth_class(depth_cm):
    """IRC:82-2015 clause 7.5.3.4 depth limits: 25 and 50 mm."""
    return int(np.digitize(depth_cm, [2.5, 5.0]))


def measured_camera(road):
    """Camera height, horizon and focal length of one road, from its laser scans."""
    planes = [p for p in (road_plane(road.laser_points(f)) for f in road.frames) if p is not None]
    if not planes:
        return None
    normal = np.median([p.normal for p in planes], axis=0)
    height = float(np.median([p.height for p in planes]))
    if not 0.8 < height < 3.0:
        raise ValueError(f"{road.name}: camera height comes out as {height:.2f}. "
                         "The laser points may not be in metres, so the results would be wrong.")
    horizon_px = road.cy - road.fy * normal[2] / normal[1]
    return Camera(height, float(horizon_px / road.height), road.fx / road.width)


def laser_distance(points, pixels, box, plane):
    """Ground distance to the road at the middle of the box's bottom edge."""
    u, v = (box[0] + box[2]) / 2, box[3]
    near = (np.abs(pixels[:, 0] - u) < 25) & (np.abs(pixels[:, 1] - v) < 8)
    return float(np.median(points[near] @ plane.forward)) if near.sum() >= 5 else np.nan


def box_length(box, road, plane):
    """Road length between the box's bottom and top edges, found on the laser's road plane."""
    ends = []
    for v in (box[3], box[1]):
        ray = np.array([((box[0] + box[2]) / 2 - road.cx) / road.fx, (v - road.cy) / road.fy, 1.0])
        drop = ray @ plane.normal
        if drop >= 0:            # At or above the horizon, so it never meets the road
            return np.nan
        ends.append(-plane.height / drop * (ray @ plane.forward))
    return float(ends[1] - ends[0])


def formula_columns(box, road, camera, name):
    x0, y0, x1, y1 = box
    g = box_geometry((y0 + y1) / 2 / road.height, (x1 - x0) / road.width, (y1 - y0) / road.height,
                     road.width, road.height, camera)
    if g is None or not g.reliable:
        return {}
    return {f"distance_{name}_m": g.distance_m, f"width_{name}_m": g.width_m, f"length_{name}_m": g.length_m,
            f"depth_{name}_cm": depth_prior_cm(g.width_m, g.length_m)}


def draw(road, frame, drawings, folder):
    image = cv2.imread(str(frame.image_path))
    if image is None:
        return
    image = cv2.undistort(image, road.K, road.distortion)
    for box, text, real in drawings:
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        colour = (0, 160, 0) if real else (0, 0, 220)
        cv2.rectangle(image, (x0, y0), (x1, y1), colour, 4)
        cv2.putText(image, text, (max(x0, 5), max(y0 - 12, 40)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, colour, 3)
    folder.mkdir(parents=True, exist_ok=True)
    scale = min(1.0, 1200 / image.shape[1])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(folder / f"{road.name}_{frame.time}.jpg"), small)


def measure_road(road, picture_dir=None, pictures=6):
    """One row per labelled box, plus the measured camera."""
    camera = measured_camera(road)
    if camera is None:
        return [], None
    rows, drawn = [], 0
    for frame in road.frames:
        points = road.laser_points(frame)
        plane = road_plane(points)
        pixels = road.project(points)
        drawings = []
        for box in road.boxes(frame):
            hole, reason = measure_hole(points, pixels, box)
            row = {"road": road.name, "frame": frame.time, "result": reason, "real": False}
            text = reason
            if hole is not None:
                depth = hole.depth_m * 100
                row.update(depth_laser_cm=depth, width_laser_m=hole.width_m, length_laser_m=hole.length_m,
                           length_box_m=box_length(box, road, hole.plane),
                           road_noise_cm=hole.road_noise_m * 100, real=depth >= MIN_REAL_DEPTH_CM,
                           depth_laser_size_cm=depth_prior_cm(hole.width_m, hole.length_m))
                if not row["real"]:
                    row["result"] = f"dip under {MIN_REAL_DEPTH_CM} cm"
                row.update(zip(("world_x", "world_y", "world_z"), road.to_world(frame, hole.centre)))
                text = f"{depth:.1f} cm"
            if plane is not None:
                row["distance_laser_m"] = laser_distance(points, pixels, box, plane)
            row.update(formula_columns(box, road, DEFAULT_CAMERA, "assumed"))
            row.update(formula_columns(box, road, camera, "measured"))
            rows.append(row)
            drawings.append((box, text, row["real"]))
        if picture_dir is not None and drawings and drawn < pictures:
            draw(road, frame, drawings, picture_dir)
            drawn += 1
    return rows, camera


def number_potholes(real):
    """Give repeated views of one pothole the same number, by its place on the road."""
    numbers, centres = [], []
    for _, row in real.iterrows():
        position = row[["world_x", "world_y", "world_z"]].to_numpy(dtype=float)
        for number, (road, centre) in enumerate(centres):
            if road == row["road"] and np.linalg.norm(position - centre) < SAME_POTHOLE_M:
                numbers.append(number)
                break
        else:
            numbers.append(len(centres))
            centres.append((row["road"], position))
    return numbers


def interval(potholes, column, draws=2000):
    """95% range of the median, resampling whole roads. None with fewer than 3 roads."""
    groups = [g[column].dropna().to_numpy() for _, g in potholes.groupby("road")]
    groups = [g for g in groups if len(g)]
    if len(groups) < 3:
        return None
    rng = np.random.default_rng(0)
    medians = [np.median(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
               for _ in range(draws)]
    return [round(float(v), 3) for v in np.percentile(medians, [2.5, 97.5])]


def percent_errors(table, estimate, truth):
    error = ((table[estimate] - table[truth]) / table[truth] * 100).dropna()
    if error.empty:
        return None
    return {"count": int(len(error)), "median_error_percent": round(float(error.abs().median()), 1),
            "median_bias_percent": round(float(error.median()), 1)}


def summarise(rows, cameras):
    table = pd.DataFrame(rows)
    for column in ["distance_laser_m", "length_box_m", "width_laser_m", "length_laser_m", "depth_laser_cm"] + [
            f"{kind}_{version}_{unit}" for kind, unit in (("distance", "m"), ("width", "m"), ("length", "m"), ("depth", "cm"))
            for version in VERSIONS]:
        if column not in table:
            table[column] = np.nan
    real = table[table["real"]].copy()
    summary = {
        "labelled_boxes": int(len(table)),
        "box_results": dict(Counter(table["result"])),
        "cameras": {name: {"height_m": round(c.height_m, 3), "horizon": round(c.horizon, 3),
                           "focal_norm": round(c.focal_norm, 3)} for name, c in cameras.items()},
        "distance": {v: percent_errors(table, f"distance_{v}_m", "distance_laser_m") for v in ("assumed", "measured")},
    }
    if real.empty:
        summary["potholes"] = 0
        return table, pd.DataFrame(), summary

    real["pothole"] = number_potholes(real)
    numeric = [c for c in real.select_dtypes("number").columns if c not in ("frame", "pothole")]
    potholes = real.groupby(["road", "pothole"])[numeric].median().reset_index()
    potholes["views"] = real.groupby(["road", "pothole"]).size().to_numpy()
    potholes["depth_guess_cm"] = [potholes.loc[potholes["road"] != road, "depth_laser_cm"].median()
                                  for road in potholes["road"]]

    # Score every method on the same potholes, so none gains from skipping hard ones.
    methods = [m for m in (*VERSIONS, "guess") if potholes[f"depth_{m}_cm"].notna().any()]
    same = potholes.dropna(subset=[f"depth_{m}_cm" for m in methods]).copy()
    depth = {}
    for method in methods:
        error = same[f"depth_{method}_cm"] - same["depth_laser_cm"]
        same[f"error_{method}_cm"] = error.abs()
        varied = same[f"depth_{method}_cm"].nunique() > 1 and same["depth_laser_cm"].nunique() > 1
        agree = [irc_depth_class(a) == irc_depth_class(b)
                 for a, b in zip(same[f"depth_{method}_cm"], same["depth_laser_cm"])]
        depth[method] = {
            "median_error_cm": round(float(error.abs().median()), 3) if len(same) else None,
            "range_95": interval(same, f"error_{method}_cm"),
            "median_bias_cm": round(float(error.median()), 3) if len(same) else None,
            "within_1_cm": round(float((error.abs() <= 1).mean()), 3) if len(same) else None,
            "same_irc_depth_class": round(float(np.mean(agree)), 3) if agree else None,
            "rank_correlation": round(float(same[f"depth_{method}_cm"].corr(same["depth_laser_cm"], method="spearman")), 3)
            if varied and method != "guess" else None,
        }
    summary.update({
        "potholes": int(len(potholes)), "potholes_scored": int(len(same)),
        "roads_with_potholes": int(potholes["road"].nunique()),
        "minimum_depth_cm": MIN_REAL_DEPTH_CM,
        "laser_depth_cm": {k: round(float(potholes["depth_laser_cm"].quantile(q)), 2)
                           for k, q in (("smallest", 0), ("median", 0.5), ("largest", 1))},
        "width": {v: percent_errors(potholes, f"width_{v}_m", "width_laser_m") for v in ("assumed", "measured")},
        "box_length": {v: percent_errors(potholes, f"length_{v}_m", "length_box_m") for v in ("assumed", "measured")},
        "length": {v: percent_errors(potholes, f"length_{v}_m", "length_laser_m") for v in ("assumed", "measured")},
        "depth": depth,
    })
    return table, potholes, summary


def report(summary):
    print(f"\n{summary['labelled_boxes']} pothole boxes checked:")
    for reason, count in sorted(summary["box_results"].items(), key=lambda x: -x[1]):
        print(f"  {count:5d}  {'real dip' if reason == 'ok' else reason}")
    for kind, name in (("distance", "Distance"), ("width", "Hole width"), ("box_length", "Box length"),
                       ("length", "Hole length")):
        for version, r in (summary.get(kind) or {}).items():
            if r:
                print(f"{name:12s}{version} camera: median error {r['median_error_percent']}%, "
                      f"bias {r['median_bias_percent']:+}% ({r['count']} checks)")
    if not summary["potholes"]:
        print("\nNo real pothole was found, so depth cannot be scored.")
        return
    d = summary["laser_depth_cm"]
    print(f"\n{summary['potholes']} separate potholes on {summary['roads_with_potholes']} road(s), "
          f"{d['smallest']} to {d['largest']} cm deep, median {d['median']} cm")
    if summary["potholes"] < 5 or summary["roads_with_potholes"] < 3:
        print("Too few potholes or roads for a conclusion. Treat the errors below as a trial run.")
    print(f"\nDepth error on {summary['potholes_scored']} potholes   median    95% range        within 1 cm")
    for method, r in summary["depth"].items():
        if r["median_error_cm"] is None:
            continue
        spread = "{:.2f} to {:.2f}".format(*r["range_95"]) if r["range_95"] else "needs 3 roads"
        print(f"  {NAMES[method]:34s}{r['median_error_cm']:5.2f} cm   {spread:15s}  {r['within_1_cm']:.0%}")


def main():
    parser = argparse.ArgumentParser(description="Check the project's formulas against CARD laser scans.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--pictures", type=int, default=6, help="check pictures to save per road")
    args = parser.parse_args()

    folders = sorted(p for p in (args.data_dir / REGION).glob("*") if any(p.glob("agg_depth/*/*.npz")))
    if not folders:
        sys.exit(f"No CARD data in {args.data_dir}. Run depth_validation/download_card.py first.")
    for old in (args.data_dir / "check_pictures").glob("*.jpg"):
        old.unlink()
    rows, cameras, views = [], {}, {}
    for folder in folders:
        road = Road(folder.name, args.data_dir)
        print(f"{road.name}: {len(road.frames)} photos", flush=True)
        views[road.name] = keep_separate_views(road)
        if not road.frames:
            print("  skipped, potholes on this road cannot be told apart")
            continue
        road_rows, camera = measure_road(road, args.data_dir / "check_pictures", args.pictures)
        if camera is None:
            print("  skipped, no flat road found in its laser points")
            continue
        rows += road_rows
        cameras[road.name] = camera
    if not rows:
        sys.exit("No labelled boxes could be checked, so no potholes were counted.")

    table, potholes, summary = summarise(rows, cameras)
    summary["photos"] = views
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_dir / "card_boxes.csv", index=False)
    potholes.to_csv(args.out_dir / "card_potholes.csv", index=False)
    (args.out_dir / "card_formula_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report(summary)
    print(f"\nResults: {args.out_dir}\nCheck pictures: {args.data_dir / 'check_pictures'}")


if __name__ == "__main__":
    main()
