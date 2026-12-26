"""
Find CARD roads that were never used here and show enough potholes, with their download size.

    python depth_validation/survey_card.py              Batch 2, recorded separately from the roads in use
    python depth_validation/survey_card.py --batch 3    Batch 3, or 1

Only the small label files are downloaded (a few bytes each). Running it again skips finished files. Photos and laser files are
looked up by name and size. Night drives and CARD's "unused" ones are listed but not suggested.
Prints one line per road and writes data/card_survey_batch<number>.csv.
"""

import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from card_data import CAMERA, ROADS, frame_time, parse_boxes
from download_card import MIN_BOX_ROW, spread

DATASET = "CARD-Data/CARD-Germany-Batch{}"
MAX_LASER_FRAMES = 40       # Per road, as in download_card.py
NEW_POTHOLE_US = 1_500_000  # A pause this long between labelled photos counts as another pothole
PHOTOS_PER_FRAME = 4        # Photos in between, as seen on the first seven roads


def groups(times):
    """Rough number of separate potholes: runs of labelled photos close together in time."""
    times = sorted(times)
    return sum(1 for i, t in enumerate(times) if i == 0 or t - times[i - 1] > NEW_POTHOLE_US)


def sizes(entries, suffix):
    return {frame_time(e.path): e.size for e in entries
            if getattr(e, "size", None) is not None and e.path.endswith(suffix)}


def survey_road(api, fetch, dataset, base, keep_in):
    """One result row for a road folder, or None when it has no pothole label."""
    def listing(folder):
        try:
            return list(api.list_repo_tree(dataset, path_in_repo=f"{base}/{folder}", repo_type="dataset"))
        except Exception as error:
            if type(error).__name__ == "EntryNotFoundError" or "404" in str(error):
                return []
            raise

    labels = [e.path for e in listing("labels") if getattr(e, "size", 0) and e.path.endswith(".txt")
              and Path(e.path).name.startswith(f"{CAMERA}_")]

    def near_pothole(path):
        target = Path(keep_in) / path
        for attempt in range(7):
            try:
                if not target.exists():
                    target = Path(fetch(dataset, path, repo_type="dataset", local_dir=keep_in))
                return any(box[1] >= MIN_BOX_ROW for box in parse_boxes(target.read_text(encoding="utf-8")))
            except OSError as error:        # Includes "too many requests", which clears within 5 minutes
                if attempt == 6 or type(error).__name__ == "GatedRepoError":
                    raise
                time.sleep(3 * 2 ** attempt)

    with ThreadPoolExecutor(8) as pool:
        near = [frame_time(p) for p, yes in zip(labels, pool.map(near_pothole, labels)) if yes]
    if not near:
        return None
    lasers = sizes(listing(f"agg_depth/{CAMERA}"), ".npz")
    photos = sizes(listing(f"img/{CAMERA}"), ".jpg")
    ready = sorted(t for t in near if t in lasers and t in photos)
    if not ready:
        return None
    chosen = spread(ready, MAX_LASER_FRAMES)
    settings = [e.size for e in listing("export") if "trajectory" in Path(e.path).name and e.path.endswith(".json")]
    photo = sum(photos[t] for t in chosen) / len(chosen)
    total = sum(lasers[t] for t in chosen) + photo * len(chosen) * (1 + PHOTOS_PER_FRAME) + min(settings, default=0)
    return {"dataset": dataset.split("/")[1], "road": Path(base).name, "pothole_photos": len(ready),
            "rough_potholes": groups(ready), "download_mb": round(total / 1e6)}


def suggested(road):
    return road not in ROADS and "night" not in road and not road.startswith("unused")


def main():
    parser = argparse.ArgumentParser(description="Look for new CARD roads with potholes.")
    parser.add_argument("--batch", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--data-dir", type=Path, default=HERE.parent / "data")
    args = parser.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import GatedRepoError, LocalTokenNotFoundError
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()

    api, rows, dataset = HfApi(), [], DATASET.format(args.batch)
    keep_in = args.data_dir / "card_labels" / f"batch{args.batch}"
    try:
        api.whoami()
        regions = [e.path for e in api.list_repo_tree(dataset, repo_type="dataset") if not hasattr(e, "size")]
        roads = [e.path for region in regions
                 for e in api.list_repo_tree(dataset, path_in_repo=region, repo_type="dataset")
                 if not hasattr(e, "size")]
        roads = [r for r in roads if Path(r).name not in ROADS]
        print(f"{dataset}: {len(roads)} roads to look at", flush=True)
        for number, base in enumerate(roads, start=1):
            row = survey_road(api, hf_hub_download, dataset, base, keep_in)
            print(f"  {number}/{len(roads)} {Path(base).name}: ", end="")
            if row is None:
                print("no usable pothole", flush=True)
                continue
            rows.append(row)
            print(f"about {row['rough_potholes']} potholes in {row['pothole_photos']} photos, "
                  f"{row['download_mb']} MB{'' if suggested(row['road']) else ' (not suggested)'}", flush=True)
    except LocalTokenNotFoundError:
        sys.exit("You are not logged in. Run:  hf auth login")
    except GatedRepoError:
        sys.exit(f"No access yet. Open https://huggingface.co/datasets/{dataset} and check that it says you have access.")

    if not rows:
        sys.exit("\nNo road with potholes was found.")
    with open(args.data_dir / f"card_survey_batch{args.batch}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    good = sorted((r for r in rows if suggested(r["road"])), key=lambda r: -r["rough_potholes"])
    print(f"\n{len(good)} suitable new roads. The ten with most potholes:")
    for r in good[:10]:
        print(f"  {r['road']}: about {r['rough_potholes']} potholes, {r['download_mb']} MB")
    print(f"  Together about {sum(r['rough_potholes'] for r in good[:10])} potholes, "
          f"{sum(r['download_mb'] for r in good[:10])} MB")


if __name__ == "__main__":
    main()
