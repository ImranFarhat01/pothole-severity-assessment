"""
Compare pothole depth from several photos (video_depth.py) with CARD's laser depth.

    python depth_validation/video_depth_check.py               two roads, to find problems
    python depth_validation/video_depth_check.py --held-out    the other five, run once at the end

It uses the CARD files that download_card.py already fetched and the laser depths
saved in results/card_boxes.csv and card_potholes.csv. The laser is only used to
score the answers and to know which boxes show the same pothole.

Two versions are scored:

    photos        camera motion worked out from the photos alone
    positions     camera motion from CARD's recorded positions, which come from its
                  laser and motion sensor, so this is the best case and not a fair test

Decided before any CARD result: "photos" passes if, on the held-out roads, it answers
at least half of the potholes and beats the plain guess on them, with the whole 95%
range of the difference below zero.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from card_data import DATA_DIR, ROADS, Road
from evaluate_formulas import number_potholes
from laser_measure import fit_plane
from video_depth import (MIN_ROAD_POINTS, REFERENCE_M, View, camera_motion, find_features, match_photos,
                         measure_pothole, road_and_scale, triangulate)

TUNING_ROADS = ("germany_day2_7", "germany_13")
CAMERA_HEIGHT_M = 1.82       # One number for the car, as a tape measure would give
NEIGHBOURS = 4               # Photos tried on each side of the measured one
VIEWS_PER_POTHOLE = 5
AIM_M = 6.5                  # Views nearest to this distance are measured first
DEEP_CM = 2.5
VERSIONS = ("photos", "positions")


def choose_views(boxes, row_at):
    """Up to VIEWS_PER_POTHOLE views of each pothole, picked only from where the box is in the photo."""
    kept = []
    for _, group in boxes.groupby("group"):
        distance = np.array([row_at(b) for b in group["box"]])
        near = group[(distance >= REFERENCE_M[0]) & (distance <= REFERENCE_M[1])]
        order = np.argsort(np.abs(distance[(distance >= REFERENCE_M[0]) & (distance <= REFERENCE_M[1])] - AIM_M))
        kept.append(near.iloc[order[:VIEWS_PER_POTHOLE]])
    return pd.concat(kept)


def load_boxes(road, table):
    """The scored boxes of one road, with their pixel boxes."""
    rows = table[table["road"] == road.name].copy()
    rows["box"] = None
    for frame in road.frames:
        chosen = rows.index[rows["frame"] == frame.time]
        if not len(chosen):
            continue
        boxes = road.boxes(frame)
        if len(boxes) != len(chosen):
            raise ValueError(f"{road.name} {frame.time}: {len(boxes)} boxes in the labels, "
                             f"{len(chosen)} in card_boxes.csv. Run evaluate_formulas.py again.")
        for index, box in zip(chosen, boxes):
            rows.at[index, "box"] = box
    missing = int(rows["box"].isna().sum())
    if missing:
        print(f"  {missing} boxes belong to photos that are not on this computer")
    return rows[rows["box"].notna()]


class Photos:
    """Undistorted grey photos and their features, keeping only the last few in memory."""

    def __init__(self, road):
        self.road, self.kept = road, {}

    def get(self, frame):
        if frame.time not in self.kept:
            image = cv2.imread(str(frame.image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(f"Photo missing: {frame.image_path}")
            image = cv2.undistort(image, self.road.K, self.road.distortion)
            self.kept[frame.time] = image, find_features(image, self.road.K, CAMERA_HEIGHT_M)
            while len(self.kept) > 2 * NEIGHBOURS + 2:
                self.kept.pop(next(iter(self.kept)))
        return self.kept[frame.time]


def recorded_motion(road, first, second):
    """Rotation and shift in metres between two photos from CARD's positions."""
    a, b = (road.trajectory.camera_to_world(f.time) for f in (first, second))
    if a is None or b is None:
        return None
    move = np.linalg.inv(b) @ a
    return move[:3, :3], move[:3, 3]


def recorded_road(a_px, b_px, K, motion):
    """Road plane from matched points when the motion is already in metres."""
    found = road_and_scale(a_px, b_px, K, *motion, 1.0)
    if found is None:
        return None
    points = triangulate(a_px, b_px, K, *motion)
    near = np.isfinite(points).all(axis=1) & (points[:, 2] > 2) & (points[:, 2] < 15) & \
        (points[:, 1] > 0.12 * points[:, 2]) & (np.abs(points[:, 0]) < 2.5)
    return fit_plane(points[near], tolerance=0.03)[0] if near.sum() >= MIN_ROAD_POINTS else None


def surroundings(road, photos, index):
    """Other photos with their motion, and the road plane, for both versions."""
    frame = road.frames[index]
    image, features = photos.get(frame)
    views = {v: [] for v in VERSIONS}
    planes = {v: [] for v in VERSIONS}
    nearby = range(max(index - NEIGHBOURS, 0), min(index + NEIGHBOURS + 1, len(road.frames)))
    for other in (road.frames[i] for i in nearby if i != index):
        other_image, other_features = photos.get(other)
        a, b = match_photos(features, other_features)
        motion = camera_motion(a, b, road.K)
        if motion is None:
            continue
        rotation, shift, good = motion
        found = road_and_scale(a[good], b[good], road.K, rotation, shift, CAMERA_HEIGHT_M)
        if found is not None and found[1] < 8:
            planes["photos"].append((int(good.sum()), found[0]))
            views["photos"].append(View(other_image, rotation, shift * found[1]))
        known = recorded_motion(road, frame, other)
        if known is not None:
            plane = recorded_road(a[good], b[good], road.K, known)
            views["positions"].append(View(other_image, *known))
            if plane is not None:
                planes["positions"].append((int(good.sum()), plane))
    best = {v: max(planes[v], key=lambda p: p[0])[1] if planes[v] else None for v in VERSIONS}
    return image, views, best


def picture(image, box, dip, laser_cm, path):
    """The pothole in the photo next to its measured depth map."""
    x0, y0, x1, y1 = box
    pad = 0.5 * max(x1 - x0, y1 - y0)
    crop = image[int(max(y0 - pad, 0)):int(y1 + pad), int(max(x0 - pad, 0)):int(x1 + pad)]
    side = 420
    crop = cv2.cvtColor(cv2.resize(crop, (int(crop.shape[1] * side / crop.shape[0]), side)), cv2.COLOR_GRAY2BGR)
    shade = np.clip((np.nan_to_num(dip.below) + 0.02) / 0.09 * 255, 0, 255).astype(np.uint8)
    colour = cv2.applyColorMap(shade, cv2.COLORMAP_VIRIDIS)
    colour[np.isnan(dip.below)] = 128
    colour = cv2.resize(colour[::-1], (int(colour.shape[1] * side / colour.shape[0]), side),
                        interpolation=cv2.INTER_NEAREST)
    both = np.hstack([crop, np.full((side, 10, 3), 255, np.uint8), colour])
    text = f"photos {dip.depth_m * 100:.1f} cm, laser {laser_cm:.1f} cm" if np.isfinite(laser_cm) \
        else f"photos {dip.depth_m * 100:.1f} cm, laser: no dip"
    both = np.vstack([np.full((40, both.shape[1], 3), 255, np.uint8), both])
    cv2.putText(both, text, (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), both)


def check_road(road, table, picture_dir=None):
    """One row per measured view."""
    boxes = load_boxes(road, table)
    # Boxes without a dip in the laser scan have no pothole number, so each one stands alone.
    boxes["group"] = [f"p{int(n)}" if n >= 0 else f"none{i}" for i, n in zip(boxes.index, boxes["pothole"])]
    if boxes.empty:
        return []
    boxes = choose_views(boxes, lambda b: CAMERA_HEIGHT_M * road.fy / max((b[1] + b[3]) / 2 - road.cy, 1.0))
    print(f"{road.name}: {len(boxes)} views to measure", flush=True)
    photos, rows, start = Photos(road), [], time.time()
    index_of = {f.time: i for i, f in enumerate(road.frames)}
    for number, (moment, group) in enumerate(boxes.sort_values("frame").groupby("frame"), start=1):
        image, views, planes = surroundings(road, photos, index_of[moment])
        for _, item in group.iterrows():
            row = {"road": road.name, "frame": moment, "group": item["group"], "pothole": item["pothole"],
                   "laser_result": item["result"], "depth_laser_cm": item["depth_laser_cm"]}
            for version in VERSIONS:
                if planes[version] is None:
                    dip, reason = None, "camera motion or road not found"
                else:
                    dip, reason = measure_pothole(image, views[version], road.K, item["box"], planes[version])
                row[f"result_{version}"] = reason
                if dip is not None:
                    row.update({f"depth_{version}_cm": dip.depth_m * 100, f"width_{version}_m": dip.width_m,
                                f"length_{version}_m": dip.length_m, f"matched_{version}": dip.matched_share,
                                f"road_noise_{version}_cm": dip.road_noise_m * 100})
                    if version == "photos" and picture_dir is not None:
                        picture(image, item["box"], dip, item["depth_laser_cm"],
                                picture_dir / f"{road.name}_{item['group']}_{moment}.jpg")
            rows.append(row)
        if number % 5 == 0:
            print(f"  {number} of {boxes['frame'].nunique()} photos, {(time.time() - start) / 60:.1f} min", flush=True)
    return rows


def score(potholes, version):
    """Error on the potholes that got an answer, next to the plain guess on the same ones."""
    done = potholes.dropna(subset=[f"depth_{version}_cm"])
    result = {"potholes": int(len(potholes)), "answered": int(len(done))}
    if done.empty:
        return result
    truth = done["depth_laser_cm"]
    error, guess = (done[f"depth_{version}_cm"] - truth), (done["depth_guess_cm"] - truth)
    result.update(
        median_error_cm=round(float(error.abs().median()), 3), median_bias_cm=round(float(error.median()), 3),
        within_1_cm=round(float((error.abs() <= 1).mean()), 3),
        guess_median_error_cm=round(float(guess.abs().median()), 3),
        guess_within_1_cm=round(float((guess.abs() <= 1).mean()), 3))
    if len(done) > 2 and done[f"depth_{version}_cm"].nunique() > 1:
        result["rank_correlation"] = round(float(done[f"depth_{version}_cm"].corr(truth, method="spearman")), 3)
    filled = potholes[f"depth_{version}_cm"].fillna(potholes["depth_guess_cm"]) - potholes["depth_laser_cm"]
    result["all_potholes_guess_where_no_answer"] = {
        "median_error_cm": round(float(filled.abs().median()), 3),
        "guess_median_error_cm": round(float((potholes["depth_guess_cm"] - potholes["depth_laser_cm"]).abs().median()), 3)}

    roads = [(e.to_numpy(), g.to_numpy()) for e, g in
             ((error.abs()[done["road"] == r], guess.abs()[done["road"] == r]) for r in done["road"].unique())]
    if len(roads) >= 3:
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(4000):
            pick = [roads[i] for i in rng.integers(len(roads), size=len(roads))]
            e, g = (np.concatenate(x) for x in zip(*pick))
            draws.append((np.median(e), np.median(e) - np.median(g)))
        low, high = np.percentile(draws, [2.5, 97.5], axis=0)
        result["error_range_95"] = [round(float(low[0]), 3), round(float(high[0]), 3)]
        result["error_minus_guess_range_95"] = [round(float(low[1]), 3), round(float(high[1]), 3)]
    return result


def summarise(rows, truth, roads):
    """
    Pothole table and scores. `truth` is card_potholes.csv.

    Potholes that were never seen from a usable distance count as unanswered.
    """
    table = pd.DataFrame(rows)
    for version in VERSIONS:
        if f"depth_{version}_cm" not in table:
            table[f"depth_{version}_cm"] = np.nan
    real = table[table["pothole"] >= 0]
    depths = real.groupby(["road", "pothole"])[[f"depth_{v}_cm" for v in VERSIONS]].median().reset_index()
    potholes = truth[truth["road"].isin(roads)][
        ["road", "pothole", "depth_laser_cm", "depth_guess_cm", "width_laser_m", "length_laser_m"]]
    potholes = potholes.merge(depths, on=["road", "pothole"], how="left")
    deep = potholes[potholes["depth_laser_cm"] >= DEEP_CM]
    empty = table[(table["pothole"] < 0) & table["laser_result"].isin(["no dip", "dip under 1.5 cm"])]
    summary = {"roads": list(roads), "camera_height_m": CAMERA_HEIGHT_M}
    for version in VERSIONS:
        answered = empty[f"depth_{version}_cm"].dropna()
        summary[version] = {
            "all": score(potholes, version), f"at_least_{DEEP_CM}_cm": score(deep, version),
            "views": dict(Counter(table[f"result_{version}"])),
            "boxes_without_a_real_dip": {"answered": int(len(answered)),
                                         "called_1.5_cm_or_more": int((answered >= 1.5).sum())}}
    return table, potholes, summary


def passed(result):
    """The rule set before any CARD result."""
    interval = result.get("error_minus_guess_range_95")
    return bool(interval and result["answered"] >= result["potholes"] / 2 and interval[1] < 0)


def report(summary, held_out):
    for version in VERSIONS:
        print(f"\nCamera motion from {version}")
        for name, r in ((n, summary[version][n]) for n in ("all", f"at_least_{DEEP_CM}_cm")):
            line = f"  {name.replace('_', ' '):18s} answered {r['answered']} of {r['potholes']}"
            if r["answered"]:
                line += (f", error {r['median_error_cm']:.2f} cm (plain guess {r['guess_median_error_cm']:.2f}), "
                         f"bias {r['median_bias_cm']:+.2f}, within 1 cm {r['within_1_cm']:.0%}")
            print(line)
        flat = summary[version]["boxes_without_a_real_dip"]
        print(f"  Boxes without a real dip: {flat['called_1.5_cm_or_more']} of {flat['answered']} called 1.5 cm or more")
        for reason, count in sorted(summary[version]["views"].items(), key=lambda x: -x[1]):
            print(f"    {count:4d} views: {reason}")
    if held_out:
        print("\nRule set in advance:", "PASSED" if summary["passed"] else "NOT PASSED")
    else:
        print("\nTrial on two roads, for finding problems. It is not a result to quote.")


def main():
    parser = argparse.ArgumentParser(description="Check depth from several photos against CARD's laser.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--held-out", action="store_true", help="score the five roads kept for the final test")
    args = parser.parse_args()

    roads = [r for r in ROADS if (r in TUNING_ROADS) != args.held_out]
    table = pd.read_csv(args.results / "card_boxes.csv")
    truth = pd.read_csv(args.results / "card_potholes.csv")
    table["pothole"] = -1
    table.loc[table["real"], "pothole"] = number_potholes(table[table["real"]])

    name = "video_depth_held_out" if args.held_out else "video_depth_trial"
    pictures = args.data_dir / f"{name}_pictures"
    for old in pictures.glob("*.jpg"):
        old.unlink()
    rows = []
    for road_name in roads:
        try:
            road = Road(road_name, args.data_dir)
        except FileNotFoundError as error:
            sys.exit(f"{error}\nRun depth_validation/download_card.py first.")
        times = set(table.loc[table["road"] == road_name, "frame"])
        road.frames = sorted((f for f in road.frames if f.time in times), key=lambda f: f.time)
        rows += check_road(road, table, pictures)
    if not rows:
        sys.exit("No pothole was seen from a usable distance.")

    views, potholes, summary = summarise(rows, truth, roads)
    if args.held_out:
        summary["passed"] = passed(summary["photos"]["all"])
    views.to_csv(args.results / f"{name}_views.csv", index=False)
    potholes.to_csv(args.results / f"{name}_potholes.csv", index=False)
    (args.results / f"{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report(summary, args.held_out)
    print(f"\nResults: {args.results / name}.json\nPictures: {pictures}")


if __name__ == "__main__":
    main()
