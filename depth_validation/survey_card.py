"""
Find CARD roads that were never used here and show enough potholes, with their download size.

    python depth_validation/survey_card.py              Batch 2, recorded separately from the roads in use
    python depth_validation/survey_card.py --batch 3    Batch 3, or 1

Only the small label files are downloaded (a few bytes each). Running it again skips finished files. Photos and laser files are
looked up by name and size. Night drives and CARD's "unused" ones are listed but not suggested.
Prints one line per road, with the reason when a road has nothing to offer, and writes data/card_survey_batch<number>.csv.
"""

import argparse
import csv
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from card_data import CAMERA, ROADS, frame_time, parse_boxes
from download_card import MIN_BOX_ROW, spread

DATASET = "CARD-Data/CARD-Germany-Batch{}"
MAX_LASER_FRAMES = 40       # Per road, as in download_card.py
NEW_POTHOLE_US = 1_500_000  # A pause this long between labelled photos counts as another pothole
PROGRESS_EVERY = 200        # Label files between two progress lines
PHOTOS_PER_FRAME = 4        # Photos in between, as seen on the first seven roads


def groups(times):
    """Rough number of separate potholes: runs of labelled photos close together in time."""
    times = sorted(times)
    return sum(1 for i, t in enumerate(times) if i == 0 or t - times[i - 1] > NEW_POTHOLE_US)


def sizes(entries, suffix):
    return {frame_time(e.path): e.size for e in entries
            if getattr(e, "size", None) is not None and e.path.endswith(suffix)}


def local_path(path):
    """The path without spaces or dots at the end of a folder name, which Windows can't store."""
    return "/".join(part.rstrip(" .") for part in path.split("/"))


def download(dataset, path, repo_type, local_dir):
    """hf_hub_download, except for names that Windows can't store: those are read directly and saved under a safe name."""
    from huggingface_hub import hf_hub_download, hf_hub_url
    from huggingface_hub.utils import build_hf_headers, get_session, hf_raise_for_status
    if local_path(path) == path:
        return Path(hf_hub_download(dataset, path, repo_type=repo_type, local_dir=local_dir))
    answer = get_session().get(hf_hub_url(dataset, path, repo_type=repo_type), headers=build_hf_headers(), timeout=30)
    hf_raise_for_status(answer)
    target = Path(local_dir) / local_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    partial.write_bytes(answer.content)
    partial.replace(target)
    return target


def survey_road(api, fetch, dataset, base, keep_in):
    """One result row for a road folder. `why_not` says at which step a road without a usable pothole dropped out."""
    def listing(folder):
        try:
            return list(api.list_repo_tree(dataset, path_in_repo=f"{base}/{folder}", repo_type="dataset"))
        except Exception as error:
            if type(error).__name__ in ("EntryNotFoundError", "RemoteEntryNotFoundError"):
                return []
            raise

    all_labels = [e for e in listing("labels") if e.path.endswith(".txt")]
    own_camera = [e for e in all_labels if Path(e.path).name.startswith(f"{CAMERA}_")]
    labels = [e.path for e in own_camera if e.size]

    def read(path):
        target = Path(keep_in) / local_path(path)
        for attempt in range(7):
            try:
                if not target.exists():
                    target = Path(fetch(dataset, path, repo_type="dataset", local_dir=keep_in))
                return target.read_text(encoding="utf-8")
            except OSError as error:        # Includes "too many requests", which clears within 5 minutes
                if attempt == 6 or type(error) is FileNotFoundError or type(error).__name__ == "GatedRepoError":
                    raise
                if attempt >= 2:
                    print(f"    waiting {3 * 2 ** attempt} s for Hugging Face ({type(error).__name__})", flush=True)
                time.sleep(3 * 2 ** attempt)

    missing = sum(1 for path in labels if not (Path(keep_in) / local_path(path)).exists())
    if missing:
        print(f"    {Path(base).name}: {missing} label files to fetch, {len(labels) - missing} already here", flush=True)
    texts = {}
    with ThreadPoolExecutor(8) as pool:
        for path, text in zip(labels, pool.map(read, labels)):
            texts[path] = text
            if missing and len(texts) % PROGRESS_EVERY == 0:
                print(f"    {len(texts)} of {len(labels)} done", flush=True)
    classes = Counter(line.split()[0] for text in texts.values() for line in text.splitlines() if line.strip())
    boxes = {frame_time(path): parse_boxes(text) for path, text in texts.items()}
    seen = [t for t, found in boxes.items() if found]
    near = [t for t in seen if any(box[1] >= MIN_BOX_ROW for box in boxes[t])]
    row = {"dataset": dataset.split("/")[1], "road": Path(base).name, "label_files": len(all_labels),
           "filled_label_files": len(labels), "boxes_by_class": " ".join(f"{c}:{n}" for c, n in sorted(classes.items())),
           "photos_with_pothole": len(seen), "photos_with_near_pothole": len(near),
           "pothole_photos": 0, "rough_potholes": 0, "download_mb": 0, "why_not": ""}
    if not near:
        row["why_not"] = ("no label files" if not all_labels else
                          f"no label files for {CAMERA}" if not own_camera else
                          "all label files are empty" if not labels else
                          "labels, but none of a pothole" if not seen else "potholes only far away")
        return row
    lasers = sizes(listing(f"agg_depth/{CAMERA}"), ".npz")
    photos = sizes(listing(f"img/{CAMERA}"), ".jpg")
    ready = sorted(t for t in near if t in lasers and t in photos)
    if not ready:
        row["why_not"] = f"near potholes, but no matching laser file ({len(lasers)}) or photo ({len(photos)})"
        return row
    chosen = spread(ready, MAX_LASER_FRAMES)
    settings = [e.size for e in listing("export") if "trajectory" in Path(e.path).name and e.path.endswith(".json")]
    photo = sum(photos[t] for t in chosen) / len(chosen)
    total = sum(lasers[t] for t in chosen) + photo * len(chosen) * (1 + PHOTOS_PER_FRAME) + min(settings, default=0)
    return row | {"pothole_photos": len(ready), "rough_potholes": groups(ready), "download_mb": round(total / 1e6)}


def suggested(road):
    return road not in ROADS and "night" not in road and not road.startswith("unused")


def main():
    parser = argparse.ArgumentParser(description="Look for new CARD roads with potholes.")
    parser.add_argument("--batch", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--data-dir", type=Path, default=HERE.parent / "data")
    args = parser.parse_args()
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError, LocalTokenNotFoundError
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()

    api, rows, failed, dataset = HfApi(), [], [], DATASET.format(args.batch)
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
            try:
                row = survey_road(api, download, dataset, base, keep_in)
            except GatedRepoError:
                raise
            except OSError as error:
                failed.append(Path(base).name)
                print(f"  {number}/{len(roads)} {Path(base).name}: COULD NOT BE READ ({type(error).__name__}: {error})",
                      flush=True)
                continue
            print(f"  {number}/{len(roads)} {Path(base).name}: ", end="")
            rows.append(row)
            if row["why_not"]:
                print(f"{row['why_not']} [{row['filled_label_files']} of {row['label_files']} label files filled, "
                      f"boxes by class {row['boxes_by_class'] or 'none'}, "
                      f"pothole photos {row['photos_with_pothole']}]", flush=True)
                continue
            print(f"about {row['rough_potholes']} potholes in {row['pothole_photos']} photos, "
                  f"{row['download_mb']} MB{'' if suggested(row['road']) else ' (not suggested)'}", flush=True)
    except LocalTokenNotFoundError:
        sys.exit("You are not logged in. Run:  hf auth login")
    except GatedRepoError:
        sys.exit(f"No access yet. Open https://huggingface.co/datasets/{dataset} and check that it says you have access.")

    if not rows:
        sys.exit("\nNo new road was found.")
    with open(args.data_dir / f"card_survey_batch{args.batch}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    good = sorted((r for r in rows if suggested(r["road"]) and not r["why_not"]), key=lambda r: -r["rough_potholes"])
    print(f"\n{len(good)} suitable new roads. The ten with most potholes:")
    for r in good[:10]:
        print(f"  {r['road']}: about {r['rough_potholes']} potholes, {r['download_mb']} MB")
    print(f"  Together about {sum(r['rough_potholes'] for r in good[:10])} potholes, "
          f"{sum(r['download_mb'] for r in good[:10])} MB")
    if failed:
        print(f"  NOT COMPLETE, {len(failed)} roads could not be read: {', '.join(failed)}")


if __name__ == "__main__":
    main()
