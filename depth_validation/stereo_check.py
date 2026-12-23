"""
Score the depth formula against pothole depths measured with a stereo camera.

    git clone --depth 1 https://github.com/ruirangerfan/stereo_pothole_datasets
    python depth_validation/stereo_check.py --data-dir stereo_pothole_datasets

The data holds 67 close-up photos of potholes, each with a 3D point for every
pixel and a hand-drawn pothole outline (Fan et al., IEEE T-IP 2019, MIT licence).

This tests the depth formula only: it is given the true width and length, and
its answer is compared with the measured depth. The camera looks steeply down
from about half a metre, so the distance formula for a car camera cannot be
tested here.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from laser_measure import fit_plane
from road_geometry import depth_prior_cm, severity_tier

# Photos of the same pothole, grouped by eye before any depth was measured.
# Doubtful cases are joined, so the count of separate potholes is a low estimate.
# (dataset, first photo, last photo, number of outlines used per photo)
GROUPS = [(1, 1, 12, 1), (1, 13, 22, 1), (2, 1, 5, 1), (2, 6, 8, 1), (2, 9, 12, 1), (2, 13, 15, 2),
          (2, 16, 18, 1), (2, 19, 20, 1), (2, 21, 23, 1), (2, 24, 27, 1), (2, 28, 30, 1), (2, 31, 32, 1),
          (2, 33, 34, 2), (2, 35, 36, 1), (2, 37, 39, 1), (2, 40, 40, 1), (3, 1, 5, 1)]
# The authors leave these photos out of their own evaluation, so the main result does too.
LEFT_OUT = {(2, n) for n in (6, 7, 8, 13, 14, 15, 21, 22, 23, 37, 38, 39)}

PLANE_TOLERANCE_M = 0.004
CELL_M = 0.005


def load(data_dir, dataset, photo):
    """3D points in metres (camera at the origin, y down) and the outline mask."""
    folder = data_dir / f"dataset{dataset}"
    points = loadmat(folder / "ptcloud" / f"{photo:02d}.mat")["xyzPoints"] / 1000
    label = cv2.imread(str(folder / "label" / f"{photo:02d}.png"), cv2.IMREAD_GRAYSCALE) > 0
    return points, label


def measure(points, mask, all_masks):
    """Depth, width and length of one outlined pothole against the road around it."""
    valid = np.isfinite(points).all(axis=2) & (points[..., 2] > 0)
    size = int(np.sqrt(mask.sum()))
    # The rim is often broken, so the road is taken from a ring a little way out.
    gap = cv2.dilate(all_masks.astype(np.uint8), np.ones((size // 5 + 1,) * 2)) > 0
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((size * 2 + 1,) * 2)) > 0
    road = points[ring & ~gap & valid]
    if len(road) > 40_000:
        road = road[np.random.default_rng(0).choice(len(road), 40_000, replace=False)]
    plane, flat = fit_plane(road, PLANE_TOLERANCE_M)
    if plane is None:
        return None
    hole = points[mask & valid]
    across, along, below = hole @ plane.right, hole @ plane.forward, plane.below(hole)
    col, row = ((a - a.min()) // CELL_M for a in (across, along))
    # The middle value of each small cell ignores single wrong stereo matches.
    cells = pd.Series(below).groupby([row, col]).agg(["median", "size"])
    cells = cells[cells["size"] >= 5]["median"]
    return {"depth_measured_cm": 100 * float(np.percentile(cells, 98)),
            "width_m": float(np.ptp(np.percentile(across, [0.5, 99.5]))),
            "length_m": float(np.ptp(np.percentile(along, [0.5, 99.5]))),
            "road_noise_cm": 100 * float(plane.below(road[flat]).std()), "flat_share": float(flat.mean()),
            "camera_height_m": plane.height,
            "camera_tilt_deg": float(np.degrees(np.arcsin(-plane.normal[2])))}


def measure_all(data_dir):
    rows = []
    for number, (dataset, first, last, outlines) in enumerate(GROUPS):
        for photo in range(first, last + 1):
            points, label = load(data_dir, dataset, photo)
            parts, count = ndimage.label(label)
            sizes = ndimage.sum(label, parts, range(1, count + 1))
            for rank, part in enumerate(np.argsort(sizes)[::-1][:outlines] + 1):
                result = measure(points, parts == part, label)
                if result:
                    rows.append({"dataset": dataset, "photo": photo, "pothole": f"{number + 1}{'ab'[rank]}",
                                 "left_out": (dataset, photo) in LEFT_OUT, **result})
    return pd.DataFrame(rows)


def score(photos):
    """One value per pothole (the middle of its photos), then errors in cm."""
    columns = ["depth_measured_cm", "width_m", "length_m"]
    potholes = photos.groupby("pothole")[columns].median()
    true = potholes["depth_measured_cm"].to_numpy()
    formula = np.array([depth_prior_cm(w, l) for w, l in zip(potholes["width_m"], potholes["length_m"])])
    shape = np.sqrt(potholes["width_m"]) * (potholes["width_m"] / potholes["length_m"]) ** 0.2
    shape = shape.to_numpy()
    others = [np.arange(len(true)) != i for i in range(len(true))]
    methods = {
        "formula_with_true_size": formula,
        "formula_rescaled_on_other_potholes": np.array([s * np.median(true[o] / shape[o]) for s, o in zip(shape, others)]),
        "plain_guess_from_other_potholes": np.array([np.median(true[o]) for o in others]),
    }
    rng = np.random.default_rng(0)
    draws = rng.integers(len(true), size=(5000, len(true)))
    out = {"photos": int(len(photos)), "potholes": int(len(true)),
           "measured_depth_cm": {k: round(float(np.quantile(true, q)), 2) for k, q in
                                 (("smallest", 0), ("median", 0.5), ("largest", 1))},
           "width_m": {k: round(float(potholes["width_m"].quantile(q)), 3) for k, q in
                       (("smallest", 0), ("median", 0.5), ("largest", 1))},
           "rank_correlation_formula_and_depth":
               round(float(pd.Series(shape).corr(pd.Series(true), method="spearman")), 3), "methods": {}}
    for name, estimate in methods.items():
        error = np.abs(estimate - true)
        out["methods"][name] = {
            "median_error_cm": round(float(np.median(error)), 2),
            "range_95": [round(float(v), 2) for v in np.percentile(np.median(error[draws], axis=1), [2.5, 97.5])],
            "median_bias_cm": round(float(np.median(estimate - true)), 2),
            "within_1_cm": round(float((error <= 1).mean()), 2),
            "same_tier": round(float(np.mean([severity_tier(a) == severity_tier(b)
                                              for a, b in zip(estimate, true)])), 2)}
    potholes["formula_cm"] = formula
    return out, potholes


def main():
    parser = argparse.ArgumentParser(description="Check the depth formula against stereo-measured potholes.")
    parser.add_argument("--data-dir", type=Path, required=True, help="folder of the cloned dataset")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if not (args.data_dir / "dataset1" / "ptcloud").is_dir():
        sys.exit(f"No stereo pothole data in {args.data_dir}. The download command is at the top of this file.")

    photos = measure_all(args.data_dir)
    main_result, potholes = score(photos[~photos["left_out"]])
    results = {
        "main": main_result, "with_photos_the_authors_leave_out": score(photos)[0],
        "repeat_views_spread_cm": round(float(
            photos[~photos["left_out"]].groupby("pothole")["depth_measured_cm"].std().median()), 2),
        "road_noise_cm": round(float(photos["road_noise_cm"].median()), 2),
        "camera_height_m": [round(float(v), 2) for v in photos["camera_height_m"].quantile([0, 0.5, 1])],
        "camera_tilt_deg": [round(float(v), 1) for v in photos["camera_tilt_deg"].quantile([0, 0.5, 1])],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    photos.round(4).to_csv(args.out_dir / "stereo_photos.csv", index=False)
    (args.out_dir / "stereo_formula_check.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(potholes.round(3).to_string())
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
