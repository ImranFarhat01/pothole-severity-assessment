"""
The one final test of version 2 ("not sure" instead of a wrong depth) on roads it has never seen.

    python depth_validation/version2_test.py card --plan    size of the CARD download, about 1.6 GB
    python depth_validation/version2_test.py card           download it, measure and save
    python depth_validation/version2_test.py rsrd           the RSRD photos, no account needed
    python depth_validation/version2_test.py result         both together, against the rule

CARD: 16 roads never used here, listed by survey_card.py. RSRD: the dips measured by laser in
rsrd_check.py. Another car, camera and country, but no boxes without a real dip.

Decided before any of these photos were measured (version 2 is version 1's depth plus a refusal,
so only the refusals are on trial). A pothole counts as wrong when version 1 is more than 1.2 cm
off, and a box without a real dip when version 1 reads 1.5 cm or more. Version 2 passes if

    1. it answers at least half of the potholes that version 1 answers,
    2. a smaller share of its own answers is wrong than of version 1's, and
    3. version 1's answers that it refuses are wrong more often than those it keeps, with p < 0.05
       in a one-sided permutation test that shuffles the refusals within CARD and within RSRD.

RSRD was run twice. The first run (version2_rsrd_views_invalid.csv) had the boxes 0.1 to 0.4 m
beside the dips, because the half-size photos of RSRD are not simply half of the full-size ones.
Only the box position and lens settings were corrected, to the dataset's own calibration.

Both sets are always reported separately too, whatever the outcome. Log in first with
`hf auth login` for CARD. This script never asks for or prints a token.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import rsrd_data
from card_data import DATA_DIR, Road
from download_card import Downloader, access_problem
from download_card_video import fetch_between
from download_rsrd import DATA_DIR as RSRD_DIR, open_archive
from evaluate_formulas import MIN_REAL_DEPTH_CM, keep_separate_views, measure_road, number_potholes
from video_depth import Drive, measure_or_refuse, measure_pothole
from video_depth_check import CAMERA_HEIGHT_M, MAX_PAUSE_US, check_road, choose_views, score

# Every suitable road that survey_card.py found, by recording batch
CARD_ROADS = {
    1: ("germany_8", "germany_day2_5", "germany_day2_15", "germany_day2_4", "germany_10", "germany_4",
        "germany_6", "germany_7_slope", "germany_day2_2", "germany_day2_6"),
    3: ("Munich4_S7s", "Munich11_slam", "Ingol2", "Ingol_slam2", "Munich2_slam", "augsburg_bumps_slam2"),
}
MAX_LASER_FRAMES = 40
ROAD_BUDGET_GB = 0.6
WRONG_CM = 1.2
RSRD_HEIGHT_M = 1.09        # Measured in rsrd_check.py
RSRD_TILT = np.radians(19.1)
RSRD_REACH_S = 2.0          # Photos this long before and after a scored one are used
RESULTS = HERE / "results"
# The level camera that RSRD photos are turned to. Its horizon is 50 pixels below the top edge.
LEVEL_K = np.array([[2003.0, 0, 1200], [0, 2003.0, 50], [0, 0, 1]])
LEVEL_SIZE = 2400, 1420


def with_version_2(row, *view):
    """Adds version 2's answer to a row of version 1."""
    dip, row["result_v2"] = measure_or_refuse(*view)
    if dip is not None:
        row["depth_v2_cm"] = dip.depth_m * 100


# ---------------------------------------------------------------- CARD

def find_region(api, repo, road):
    """The top folder of a CARD batch that holds the road."""
    for top in api.list_repo_tree(repo, repo_type="dataset"):
        if not hasattr(top, "size") and any(
                e.path == f"{top.path}/{road}" for e in api.list_repo_tree(repo, path_in_repo=top.path, repo_type="dataset")):
            return top.path
    raise RuntimeError(f"{road} was not found in {repo}")


def card(data_dir, plan):
    size, regions = 0, {}
    for batch, roads in CARD_ROADS.items():
        repo = f"CARD-Data/CARD-Germany-Batch{batch}"
        downloader = Downloader(data_dir, repo=repo)
        downloader.api.whoami()
        region = regions[batch] = downloader.region = find_region(downloader.api, repo, roads[0])
        for name in roads:
            size += downloader.road(name, ROAD_BUDGET_GB * 1e9, MAX_LASER_FRAMES, plan)[0]
            if not plan:
                road = Road(name, data_dir, region)
                size += fetch_between(downloader, road, {f.time for f in road.frames})[1]
    print(f"\n{size / 1e9:.2f} GB" + (" without the photos in between, which add about a quarter" if plan else ""))
    if plan:
        return

    rows = []
    for batch, names in CARD_ROADS.items():
        roads, boxes, cameras = [], [], []
        for name in names:
            print(name, flush=True)
            road = Road(name, data_dir, regions[batch])
            keep_separate_views(road)
            found, camera = measure_road(road)
            if not found:
                print("  the laser gives no road plane, so this road is left out")
                continue
            roads.append(road)
            boxes += found
            cameras.append(camera.height_m)
        # One height for the car, as a tape measure would give. The old roads' car is known already.
        height = CAMERA_HEIGHT_M if batch == 1 else float(np.median(cameras))
        print(f"Batch {batch}: camera height {height:.2f} m (laser, per road: {np.round(cameras, 2)})")
        table = pd.DataFrame(boxes)
        table["pothole"] = -1
        if table["real"].any():
            table.loc[table["real"], "pothole"] = number_potholes(table[table["real"]])
        for road in roads:
            for row in check_road(road, table, keep=with_version_2, camera_height=height):
                rows.append({"set": f"CARD batch {batch}", **row})
        # Potholes that were never seen from a usable distance count as unanswered.
        seen = {(r["road"], r["pothole"]) for r in rows}
        for (name, number), views in table[table["real"]].groupby(["road", "pothole"]):
            if (name, number) not in seen:
                rows.append({"set": f"CARD batch {batch}", "road": name, "group": f"p{number}", "pothole": number,
                             "laser_result": "ok", "depth_laser_cm": views["depth_laser_cm"].median(),
                             "result_photos": "never at a usable distance"})
    save(rows, "card")


# ---------------------------------------------------------------- RSRD

class RsrdPhotos:
    """
    Full-size grey left photos, read from the online archive once and then from disk.

    The camera looks 19 degrees down, while the method expects a camera that looks along the
    road. A photo can be turned to that view exactly, without knowing any depth.
    """

    def __init__(self, data_dir, archive, files, names):
        self.folder, self.archive, self.files, self.names = Path(data_dir) / "left", archive, files, names
        self.folder.mkdir(parents=True, exist_ok=True)
        self.kept = {}

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        path = self.folder / f"{self.names[index]}.jpg"
        if not path.exists():
            path.write_bytes(self.archive.read(self.files[self.names[index]]))
        if index not in self.kept:
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            self.kept[index] = cv2.warpPerspective(image, rsrd_turn(self.names[index]), LEVEL_SIZE)
        return self.kept[index]


def seconds(name):
    return datetime.strptime(name, "%Y%m%d%H%M%S.%f").timestamp()


def rsrd_camera(name):
    """Lens settings of the full-size photos, from the dataset's development kit."""
    focal, cx, cy = (2024.50977, 1033.38283, 498.57018) if name.startswith("202303") else (2022.6002, 1037.41747, 500.81963)
    return np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])


def full_size(name, points):
    """
    Pixels of a half-size photo as pixels of the full-size one.

    The two were cut out differently, so doubling the numbers would be about 25 pixels off.
    """
    half = rsrd_data._MARCH if name.startswith("202303") else rsrd_data._APRIL
    K = rsrd_camera(name)
    return (np.asarray(points, dtype=float) - (half["cx"], half["cy"])) * K[0, 0] / half["focal"] + K[:2, 2]


def rsrd_turn(name):
    """Pixel homography from a photo to the same photo taken by a level camera."""
    c, d = np.cos(RSRD_TILT), np.sin(RSRD_TILT)
    level_from_photo = np.array([[1, 0, 0], [0, c, d], [0, -d, c]])
    return LEVEL_K @ level_from_photo @ np.linalg.inv(rsrd_camera(name))


def rsrd_box(name, box):
    """A box of the half-size photo as a box in the level photo."""
    x0, y0, x1, y1 = box
    corners = full_size(name, [(x0, y0), (x1, y0), (x0, y1), (x1, y1)])[:, None]
    level = cv2.perspectiveTransform(corners, rsrd_turn(name))[:, 0]
    return (*level.min(axis=0), *level.max(axis=0))


def rsrd_drive(names, frame, data_dir, archive, files):
    """Camera motion through the photos around one scored frame. Returns (photos, drive, index of the frame)."""
    near = [n for n in names if abs(seconds(n) - seconds(frame)) <= RSRD_REACH_S]
    photos = RsrdPhotos(data_dir, archive, files, near)
    linked = [(seconds(b) - seconds(a)) * 1e6 <= MAX_PAUSE_US for a, b in zip(near, near[1:])]
    return photos, Drive(photos, LEVEL_K, RSRD_HEIGHT_M, linked), near.index(frame)


def rsrd_files(archive):
    """{time stamp: path in the archive} of the full-size left photos."""
    return {Path(n).stem: n for n in sorted(archive.namelist()) if "/left/" in n and n.endswith(".jpg")}


def rsrd(data_dir):
    measured = pd.read_csv(RESULTS / "rsrd_potholes.csv", dtype={"frame": str})
    boxes = pd.read_csv(HERE / "rsrd_reviewed.csv", dtype={"frame": str})
    table = measured.merge(boxes, on=["pothole", "kind", "frame"])
    table = table[table["depth_measured_cm"] >= MIN_REAL_DEPTH_CM].reset_index(drop=True)
    table["group"] = table["pothole"]
    table["box"] = [rsrd_box(r.frame, (r.x0, r.y0, r.x1, r.y1)) for r in table.itertuples()]
    chosen = choose_views(table, lambda b: RSRD_HEIGHT_M * LEVEL_K[1, 1] / max((b[1] + b[3]) / 2 - LEVEL_K[1, 2], 1.0))
    place = table.groupby("pothole")["frame"].min().str[:12]     # One name for all views of a dip
    archive = open_archive()
    files = rsrd_files(archive)
    names, rows = sorted(files), []
    for item in chosen.sort_values("frame").itertuples():
        photos, drive, index = rsrd_drive(names, item.frame, data_dir, archive, files)
        views, plane = drive.around(index)
        row = {"set": "RSRD", "road": place[item.pothole], "frame": item.frame, "group": f"p{item.pothole}",
               "pothole": item.pothole, "kind": item.kind, "laser_result": "ok",
               "depth_laser_cm": item.depth_measured_cm}
        if plane is None:
            row["result_photos"] = "camera motion or road not found"
        else:
            view = photos[index], views, drive.K, item.box, plane
            dip, row["result_photos"] = measure_pothole(*view)
            if dip is not None:
                row["depth_photos_cm"] = dip.depth_m * 100
            with_version_2(row, *view)
        rows.append(row)
        print(f"  {len(rows)} of {len(chosen)} views", flush=True)
    for number, views in table[~table["pothole"].isin(chosen["pothole"])].groupby("pothole"):
        rows.append({"set": "RSRD", "road": place[number], "group": f"p{number}", "pothole": number,
                     "kind": views["kind"].iloc[0], "laser_result": "ok",
                     "depth_laser_cm": views["depth_measured_cm"].median(),
                     "result_photos": "never at a usable distance"})
    save(rows, "rsrd")


# ---------------------------------------------------------------- result

def save(rows, name):
    path = RESULTS / f"version2_{name}_views.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"\nSaved {len(rows)} views: {path}")


def per_pothole(views):
    """One row per pothole, and per box where the laser saw the road but no real dip."""
    flat = (views["pothole"] < 0) & views["laser_result"].isin(["no dip", "dip under 1.5 cm"])
    views = views[(views["pothole"] >= 0) | flat].copy()
    views = views.reindex(columns=[*views.columns, *(c for c in ("depth_photos_cm", "depth_v2_cm") if c not in views)])
    views["flat"] = views["pothole"] < 0
    table = views.groupby(["set", "road", "group"]).agg(
        flat=("flat", "first"), depth_laser_cm=("depth_laser_cm", "median"),
        v1_cm=("depth_photos_cm", "median"), v2_cm=("depth_v2_cm", "median")).reset_index()
    for version in ("v1", "v2"):
        depth = table[f"{version}_cm"]
        wrong = np.where(table["flat"], depth >= MIN_REAL_DEPTH_CM, (depth - table["depth_laser_cm"]).abs() > WRONG_CM)
        table[f"{version}_wrong"] = pd.Series(wrong, index=table.index).where(depth.notna()).astype("boolean")
    return table


def refusals_help(table, draws=20000):
    """
    Shares of version 1's answers that were wrong, among those version 2 keeps and refuses, and the
    chance of a gap this large if the refusals were random within each data source.
    """
    done = table[table["v1_cm"].notna()]
    kept, wrong = done["v2_cm"].notna().to_numpy(), done["v1_wrong"].to_numpy(dtype=bool)
    source = done["set"].str.split().str[0].to_numpy()
    result = {"kept": int(kept.sum()), "kept_wrong": int(wrong[kept].sum()),
              "refused": int((~kept).sum()), "refused_wrong": int(wrong[~kept].sum())}
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(source == s) for s in np.unique(source)]
    count = 0
    for _ in range(draws):
        count += sum(wrong[rng.permutation(g)][~kept[g]].sum() for g in groups) >= result["refused_wrong"]
    result["p"] = round((count + 1) / (draws + 1), 4)
    return result


def summarise(table, guess_cm):
    potholes, flat = table[~table["flat"]], table[table["flat"]]
    result = {"potholes": len(potholes)}
    for version in ("v1", "v2"):
        depths = potholes[["road", "depth_laser_cm"]].assign(depth_photos_cm=potholes[f"{version}_cm"], depth_guess_cm=guess_cm)
        answers = flat[f"{version}_cm"].dropna()
        wrong = table[f"{version}_wrong"].dropna()
        result[version] = {**score(depths), "share_wrong": round(float(wrong.mean()), 3) if len(wrong) else None,
                           "potholes_wrong": int(potholes[f"{version}_wrong"].sum()),
                           "boxes_without_a_real_dip": len(flat), "of_them_answered": len(answers),
                           "of_them_called_1.5_cm_or_more": int((answers >= MIN_REAL_DEPTH_CM).sum())}
    result["refusals"] = refusals_help(table)
    return result


def passed(result):
    """The rule in the text at the top of this file."""
    return bool(result["v2"]["answered"] >= result["v1"]["answered"] / 2
                and result["v2"]["share_wrong"] < result["v1"]["share_wrong"] and result["refusals"]["p"] < 0.05)


def result():
    paths = [RESULTS / f"version2_{n}_views.csv" for n in ("card", "rsrd")]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        sys.exit(f"Not measured yet: {', '.join(missing)}")
    table = pd.concat([per_pothole(pd.read_csv(p)) for p in paths], ignore_index=True)
    # The plain guess is fixed in advance: the median laser depth of the 78 potholes on the seven old roads.
    guess = float(pd.read_csv(RESULTS / "card_potholes.csv")["depth_laser_cm"].median())
    summary = {"plain_guess_cm": round(guess, 3), "all": summarise(table, guess)}
    for name, part in table.groupby(table["set"].str.split().str[0]):
        summary[name] = summarise(part, guess)
    summary["passed"] = passed(summary["all"])
    table.to_csv(RESULTS / "version2_potholes.csv", index=False)
    (RESULTS / "version2_result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\nRule set in advance:", "PASSED" if summary["passed"] else "NOT PASSED")


def main():
    parser = argparse.ArgumentParser(description="Final test of version 2.")
    parser.add_argument("step", choices=("card", "rsrd", "result"))
    parser.add_argument("--plan", action="store_true", help="CARD only: show the size first")
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    if args.step == "rsrd":
        return rsrd(args.data_dir or RSRD_DIR)
    if args.step == "result":
        return result()
    try:
        card(args.data_dir or DATA_DIR.parent / "card_new", args.plan)
    except Exception as error:
        message = access_problem(error)
        if message is None:
            raise
        sys.exit("\n" + message)


if __name__ == "__main__":
    main()
