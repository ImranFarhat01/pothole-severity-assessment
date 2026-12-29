"""
Download a small part of the CARD dataset for the depth check.

    python depth_validation/download_card.py --one-road    first try, one road
    python depth_validation/download_card.py               all seven roads, about 2 GB

Only frames with a labelled pothole are fetched, at least 1 m of driving apart: the photo, its boxes, its laser
points, and one settings file per road. Running it again skips finished files.

Log in first with `hf auth login`. This script never asks for or prints a token.
"""

import argparse
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card_data import CAMERA, DATA_DIR, REGION, REPO_ID, ROADS, Trajectory, frame_time, parse_boxes

GB = 1e9
MIN_BOX_ROW = 0.55   # Potholes higher in the photo than this are far away


def spread(items, count):
    """Up to `count` items spread evenly over a list."""
    if count <= 0:
        return []
    if len(items) <= count:
        return list(items)
    return [items[i] for i in np.unique(np.linspace(0, len(items) - 1, count).round().astype(int))]


def choose_frames(candidates, sizes, budget_bytes, max_frames):
    """Evenly spread frames whose photo and laser files fit in the budget."""
    count = min(len(candidates), max_frames)
    while count > 0:
        chosen = spread(candidates, count)
        if sum(sizes[t] for t in chosen) <= budget_bytes:
            return chosen
        count -= 1
    return []


class Downloader:
    def __init__(self, data_dir, workers=4, repo=REPO_ID, region=REGION):
        from huggingface_hub import HfApi, hf_hub_download
        self.api = HfApi()
        self.fetch_one = hf_hub_download
        self.data_dir = Path(data_dir)
        self.workers, self.repo, self.region = workers, repo, region

    def list_files(self, folder):
        """{path: size in bytes} of the files directly inside a dataset folder."""
        entries = self.api.list_repo_tree(self.repo, path_in_repo=folder, repo_type="dataset")
        return {e.path: e.size for e in entries if getattr(e, "size", None) is not None}

    def fetch(self, paths):
        def one(path):
            for attempt in range(4):
                try:
                    return self.fetch_one(self.repo, path, repo_type="dataset", local_dir=self.data_dir)
                except Exception as error:
                    if attempt == 3 or access_problem(error):
                        raise
                    time.sleep(5 * 2 ** attempt)
        with ThreadPoolExecutor(self.workers) as pool:
            for done, _ in enumerate(pool.map(one, paths), start=1):
                if done % 50 == 0 or done == len(paths):
                    print(f"    {done} of {len(paths)} files", flush=True)

    def road(self, name, budget_bytes, max_frames, plan_only):
        base = f"{self.region}/{name}"
        print(f"\n{name}")
        settings = {p: s for p, s in self.list_files(f"{base}/export").items()
                    if "trajectory" in Path(p).name and p.endswith(".json")}
        if not settings:
            raise RuntimeError(f"No camera settings file found for {name}")
        settings_path = min(settings)

        labels = [p for p, size in self.list_files(f"{base}/labels").items()
                  if size > 0 and Path(p).name.startswith(f"{CAMERA}_") and p.endswith(".txt")]
        print(f"  {len(labels)} small label files")
        self.fetch(labels)
        labelled = [frame_time(p) for p in labels
                    if any(box[1] >= MIN_BOX_ROW for box in parse_boxes(
                        (self.data_dir / p).read_text(encoding="utf-8")))]

        photos = {frame_time(p): (p, s) for p, s in self.list_files(f"{base}/img/{CAMERA}").items()
                  if p.endswith(".jpg")}
        lasers = {frame_time(p): (p, s) for p, s in self.list_files(f"{base}/agg_depth/{CAMERA}").items()
                  if p.endswith(".npz")}
        ready = sorted(t for t in labelled if t in photos and t in lasers)
        self.fetch([settings_path])
        trajectory = Trajectory.read(self.data_dir / settings_path)
        moving, unplaced, too_close = trajectory.separate_views(ready)
        print(f"  {len(ready)} frames have a pothole box and laser points. Left out: {unplaced} without a "
              f"car position, {too_close} taken before the car moved another 1 m")
        if unplaced:
            print(f"  {trajectory.coverage(ready)}")
        sizes = {t: photos[t][1] + lasers[t][1] for t in moving}
        chosen = choose_frames(moving, sizes, budget_bytes - settings[settings_path], max_frames)
        total = settings[settings_path] + sum(sizes[t] for t in chosen)
        print(f"  {len(chosen)} of the other {len(moving)} chosen, {total / GB:.2f} GB")
        if chosen and not plan_only:
            self.fetch([f[t][0] for t in chosen for f in (photos, lasers)])
        return total if chosen else 0, len(chosen)


def access_problem(error):
    """A plain message when the cause is login or access, otherwise None."""
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalTokenNotFoundError
    if isinstance(error, GatedRepoError):
        return ("Your account has no access to this part of CARD yet. Open\n"
                f"  https://huggingface.co/datasets/{REPO_ID}\n"
                "in your browser while logged in, accept the terms, then run this again.")
    status = getattr(getattr(error, "response", None), "status_code", None)
    if isinstance(error, LocalTokenNotFoundError) or (isinstance(error, HfHubHTTPError) and status == 401):
        return "You are not logged in. Run:  hf auth login"
    return None


def main():
    parser = argparse.ArgumentParser(description="Download a small part of CARD.")
    parser.add_argument("--one-road", action="store_true", help="only the first road, as a first try")
    parser.add_argument("--plan", action="store_true",
                        help="show the size first; fetches only the label and settings files")
    parser.add_argument("--max-gb", type=float, default=2.0, help="limit for all seven roads together")
    parser.add_argument("--max-frames", type=int, default=40, help="limit for each road")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    roads = ROADS[:1] if args.one_road else ROADS
    budget = args.max_gb * GB / len(ROADS)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    needed = budget * len(roads) + GB
    if shutil.disk_usage(args.data_dir).free < needed:
        sys.exit(f"Not enough free disk space: about {needed / GB:.1f} GB is needed.")

    downloader = Downloader(args.data_dir)
    size = frames = 0
    try:
        downloader.api.whoami()
        for name in roads:
            road_size, road_frames = downloader.road(name, budget, args.max_frames, args.plan)
            size, frames = size + road_size, frames + road_frames
    except Exception as error:
        message = access_problem(error)
        if message is None:
            raise
        sys.exit("\n" + message)

    verb = "Would download" if args.plan else "Ready:"
    print(f"\n{verb} {frames} frames from {len(roads)} road(s), {size / GB:.2f} GB, in {args.data_dir}")
    if frames == 0:
        sys.exit("No frames were chosen. Try a larger --max-gb, or report this output.")


if __name__ == "__main__":
    main()
