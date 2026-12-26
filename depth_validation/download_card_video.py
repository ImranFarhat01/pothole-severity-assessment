"""
Download the photos between the ones that download_card.py fetched.

    python depth_validation/download_card_video.py --trial    two roads, about 0.1 GB
    python depth_validation/download_card_video.py            all seven roads, about 0.4 GB

download_card.py kept only some photos of each road, sometimes 3 to 6 m apart. A real
video has no such gaps. This adds the photos taken within 4 m of driving of each scored
pothole photo, at least 0.7 m apart. Photos only, no laser files. Finished files are skipped.

Log in first with `hf auth login`. This script never asks for or prints a token.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from card_data import CAMERA, DATA_DIR, ROADS, Road, frame_time

MIN_GAP_M = 0.7
REACH_M = 4.0
TRIAL_ROADS = ("germany_day2_7", "germany_13")


def thin_out(times, needed, trajectory):
    """Photos at least MIN_GAP_M of driving apart. Those in `needed` are always kept."""
    places = {t: trajectory.camera_to_world(t) for t in times}
    places = {t: m[:3, 3] for t, m in places.items() if m is not None}
    kept = []
    for time in sorted(places):
        if time not in needed:
            if kept and np.linalg.norm(places[time] - places[kept[-1]]) < MIN_GAP_M:
                continue
        else:
            while kept and kept[-1] not in needed and np.linalg.norm(places[time] - places[kept[-1]]) < MIN_GAP_M:
                kept.pop()
        kept.append(time)
    return kept


def near_needed(times, needed, trajectory):
    """Photos within REACH_M of driving of a needed one, on the same pass."""
    marks = [(t, trajectory.camera_to_world(t)) for t in needed]
    marks = [(t, m[:3, 3]) for t, m in marks if m is not None]
    chosen = []
    for time in times:
        place = trajectory.camera_to_world(time)
        if place is not None and any(abs(time - t) < 20_000_000 and np.linalg.norm(place[:3, 3] - at) <= REACH_M
                                     for t, at in marks):
            chosen.append(time)
    return chosen


def fetch_between(downloader, road, needed, plan=False):
    """Fetch the photos of one road around the `needed` ones. Returns how many were missing and their size."""
    folder = f"{downloader.region}/{road.name}/img/{CAMERA}"
    files = {frame_time(p): (p, s) for p, s in downloader.list_files(folder).items() if p.endswith(".jpg")}
    times = thin_out(near_needed(sorted(files), needed, road.trajectory), needed, road.trajectory)
    missing = [t for t in times if not (downloader.data_dir / files[t][0]).exists()]
    size = sum(files[t][1] for t in missing)
    print(f"{road.name}: {len(times)} photos wanted, {len(missing)} still to fetch, {size / 1e6:.0f} MB", flush=True)
    if missing and not plan:
        downloader.fetch([files[t][0] for t in missing])
    return len(missing), size


def main():
    import pandas as pd
    from download_card import GB, Downloader, access_problem

    parser = argparse.ArgumentParser(description="Download the photos between the CARD photos in use.")
    parser.add_argument("--trial", action="store_true", help="only the two roads used for finding problems")
    parser.add_argument("--plan", action="store_true", help="show the size only")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    if shutil.disk_usage(args.data_dir).free < 1.5 * GB:
        sys.exit("Not enough free disk space: about 1.5 GB is needed.")

    boxes = pd.read_csv(HERE / "results" / "card_boxes.csv")
    downloader = Downloader(args.data_dir)
    count = size = 0
    try:
        downloader.api.whoami()
        for name in TRIAL_ROADS if args.trial else ROADS:
            road = Road(name, args.data_dir)
            needed = set(boxes.loc[boxes["road"] == name, "frame"])
            missing, road_size = fetch_between(downloader, road, needed, args.plan)
            count, size = count + missing, size + road_size
    except Exception as error:
        message = access_problem(error)
        if message is None:
            raise
        sys.exit("\n" + message)
    print(f"\n{'Would download' if args.plan else 'Downloaded'} {count} photos, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
