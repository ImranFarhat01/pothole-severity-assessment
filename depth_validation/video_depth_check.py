"""
Compare pothole depth from several photos (video_depth.py) with CARD's laser depth.

    python depth_validation/video_depth_check.py               two roads, to find problems
    python depth_validation/video_depth_check.py --held-out    the other five, run once at the end

It uses the CARD files that download_card.py already fetched and the laser depths
saved in results/card_boxes.csv and card_potholes.csv. The laser is only used to
score the answers and to know which boxes show the same pothole.

The method sees the photos, the lens settings, the pothole box and one camera height.

Decided before any CARD result: the method passes if, on the held-out roads, it answers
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
from card_data import CAMERA, DATA_DIR, ROADS, Road, frame_time
from download_card_video import thin_out
from evaluate_formulas import number_potholes
from video_depth import REFERENCE_M, Drive, measure_pothole

TUNING_ROADS = ("germany_day2_7", "germany_13")
CAMERA_HEIGHT_M = 1.82       # One number for the car, as a tape measure would give
PHOTOS_IN_MEMORY = 30
MAX_PAUSE_US = 3_000_000     # Photos further apart in time are not joined
VIEWS_PER_POTHOLE = 5
AIM_M = 6.5                  # Views nearest to this distance are measured first
DEEP_CM = 2.5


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


class PhotoFiles:
    """Grey photos without lens distortion, read when needed. Only the last few stay in memory."""

    def __init__(self, road, times):
        self.road, self.times, self.kept = road, times, {}

    def __len__(self):
        return len(self.times)

    def __getitem__(self, index):
        if index not in self.kept:
            path = self.road.root / "img" / CAMERA / f"{CAMERA}_{self.times[index]}.jpg"
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(f"Photo missing: {path}")
            self.kept[index] = cv2.undistort(image, self.road.K, self.road.distortion)
            while len(self.kept) > PHOTOS_IN_MEMORY:
                self.kept.pop(next(iter(self.kept)))
        return self.kept[index]


def photo_times(road, needed):
    """
    The photos to use: all with a scored box, and others at least 0.7 m of driving apart.

    CARD's positions are used here only to thin out the photos of a slow or waiting car.
    """
    times = sorted(frame_time(p) for p in (road.root / "img" / CAMERA).glob(f"{CAMERA}_*.jpg"))
    return thin_out(times, set(needed), road.trajectory)


def speed_kmh(road, moment, half_us=250_000):
    """The car's speed from CARD's positions, for the results table only. The method does not see it."""
    ends = [road.trajectory.camera_to_world(moment + d) for d in (-half_us, half_us)]
    if any(m is None for m in ends):
        return np.nan
    return float(np.linalg.norm(ends[1][:3, 3] - ends[0][:3, 3]) / (2 * half_us / 1e6) * 3.6)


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


def check_road(road, table, picture_dir=None, keep=None, camera_height=CAMERA_HEIGHT_M):
    """One row per measured view. `keep(row, reference, views, K, box, plane)` may store what was measured."""
    boxes = load_boxes(road, table)
    # Boxes without a dip in the laser scan have no pothole number, so each one stands alone.
    boxes["group"] = [f"p{int(n)}" if n >= 0 else f"none{i}" for i, n in zip(boxes.index, boxes["pothole"])]
    if boxes.empty:
        return []
    boxes = choose_views(boxes, lambda b: camera_height * road.fy / max((b[1] + b[3]) / 2 - road.cy, 1.0))
    times = photo_times(road, boxes["frame"])
    print(f"{road.name}: finding the camera motion between {len(times)} photos", flush=True)
    start = time.time()
    photos = PhotoFiles(road, times)
    drive = Drive(photos, road.K, camera_height, [b - a <= MAX_PAUSE_US for a, b in zip(times, times[1:])])
    print(f"  {(time.time() - start) / 60:.1f} min. {len(boxes)} views to measure", flush=True)

    rows = []
    for item in boxes.sort_values("frame").itertuples():
        index = times.index(item.frame)
        views, plane = drive.around(index)
        if plane is None:
            dip, reason = None, "camera motion or road not found"
        else:
            dip, reason = measure_pothole(photos[index], views, road.K, item.box, plane)
        row = {"road": road.name, "frame": item.frame, "group": item.group, "pothole": item.pothole,
               "laser_result": item.result, "depth_laser_cm": item.depth_laser_cm, "result_photos": reason,
               "speed_kmh": speed_kmh(road, item.frame)}
        if dip is not None:
            row.update(depth_photos_cm=dip.depth_m * 100, width_photos_m=dip.width_m, length_photos_m=dip.length_m,
                       matched_photos=dip.matched_share, road_noise_photos_cm=dip.road_noise_m * 100)
            if picture_dir is not None:
                picture(photos[index], item.box, dip, item.depth_laser_cm,
                        picture_dir / f"{road.name}_{item.group}_{item.frame}.jpg")
        if keep is not None and plane is not None:
            keep(row, photos[index], views, road.K, item.box, plane)
        rows.append(row)
    print(f"  done after {(time.time() - start) / 60:.1f} min", flush=True)
    return rows


def score(potholes):
    """Error on the potholes that got an answer, next to the plain guess on the same ones."""
    done = potholes.dropna(subset=["depth_photos_cm"])
    result = {"potholes": int(len(potholes)), "answered": int(len(done))}
    if done.empty:
        return result
    truth = done["depth_laser_cm"]
    error, guess = done["depth_photos_cm"] - truth, done["depth_guess_cm"] - truth
    result.update(
        median_error_cm=round(float(error.abs().median()), 3), median_bias_cm=round(float(error.median()), 3),
        largest_error_cm=round(float(error.abs().max()), 3), within_1_cm=round(float((error.abs() <= 1).mean()), 3),
        guess_median_error_cm=round(float(guess.abs().median()), 3),
        guess_within_1_cm=round(float((guess.abs() <= 1).mean()), 3))
    if len(done) > 2 and done["depth_photos_cm"].nunique() > 1:
        result["rank_correlation"] = round(float(done["depth_photos_cm"].corr(truth, method="spearman")), 3)
    filled = potholes["depth_photos_cm"].fillna(potholes["depth_guess_cm"]) - potholes["depth_laser_cm"]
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
    View table, pothole table and scores. `truth` is card_potholes.csv.

    Potholes that were never seen from a usable distance count as unanswered.
    """
    table = pd.DataFrame(rows)
    measured = ["depth_photos_cm", "width_photos_m", "length_photos_m", "speed_kmh"]
    table = table.reindex(columns=[*table.columns, *(c for c in measured if c not in table)])
    depths = table[table["pothole"] >= 0].groupby(["road", "pothole"])[measured].median().reset_index()
    potholes = truth[truth["road"].isin(roads)][
        ["road", "pothole", "depth_laser_cm", "depth_guess_cm", "width_laser_m", "length_laser_m"]]
    potholes = potholes.merge(depths, on=["road", "pothole"], how="left")
    for name in ("depth_{}_cm", "width_{}_m", "length_{}_m"):
        potholes[name.format("error")] = potholes[name.format("photos")] - potholes[name.format("laser")]
    # Only boxes where the laser saw the road and found no real hole. In the others it could not tell.
    shallow = table[(table["pothole"] < 0) & table["laser_result"].isin(["no dip", "dip under 1.5 cm"])]
    answered = shallow["depth_photos_cm"].dropna()
    summary = {
        "roads": list(roads), "camera_height_m": CAMERA_HEIGHT_M, "all": score(potholes),
        f"at_least_{DEEP_CM}_cm": score(potholes[potholes["depth_laser_cm"] >= DEEP_CM]),
        "views": dict(Counter(table["result_photos"])),
        "boxes_without_a_real_dip": {"answered": int(len(answered)),
                                     "called_1.5_cm_or_more": int((answered >= 1.5).sum())}}
    return table, potholes, summary


def passed(result):
    """The rule set before any CARD result."""
    interval = result.get("error_minus_guess_range_95")
    return bool(interval and result["answered"] >= result["potholes"] / 2 and interval[1] < 0)


def report(summary, held_out):
    print()
    for name in ("all", f"at_least_{DEEP_CM}_cm"):
        r = summary[name]
        line = f"{name.replace('_', ' '):18s} answered {r['answered']} of {r['potholes']}"
        if r["answered"]:
            line += (f", error {r['median_error_cm']:.2f} cm (plain guess {r['guess_median_error_cm']:.2f}), "
                     f"bias {r['median_bias_cm']:+.2f}, largest {r['largest_error_cm']:.1f}, "
                     f"within 1 cm {r['within_1_cm']:.0%}")
        print(line)
    flat = summary["boxes_without_a_real_dip"]
    print(f"Boxes without a real dip: {flat['called_1.5_cm_or_more']} of {flat['answered']} called 1.5 cm or more")
    for reason, count in sorted(summary["views"].items(), key=lambda x: -x[1]):
        print(f"  {count:4d} views: {reason}")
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
        rows += check_road(road, table, pictures)
    if not rows:
        sys.exit("No pothole was seen from a usable distance.")

    views, potholes, summary = summarise(rows, truth, roads)
    if args.held_out:
        summary["passed"] = passed(summary["all"])
    views.to_csv(args.results / f"{name}_views.csv", index=False)
    potholes.to_csv(args.results / f"{name}_potholes.csv", index=False)
    (args.results / f"{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report(summary, args.held_out)
    print(f"\nResults: {args.results / name}.json\nPictures: {pictures}")


if __name__ == "__main__":
    main()
