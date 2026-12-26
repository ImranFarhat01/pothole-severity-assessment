"""Checks the search for new CARD roads with a made-up file list."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "depth_validation"))
import survey_card


def test_counts_potholes_and_download_size(tmp_path):
    base = "region/new_road"
    near, far = "0 0.5 0.8 0.1 0.1\n", "0 0.5 0.5 0.1 0.1\n"
    labels = {1_000_000: near, 1_200_000: near, 9_000_000: near, 20_000_000: far, 30_000_000: "1 0.5 0.8 0.1 0.1\n"}

    def entries(folder, stem, size):
        return [SimpleNamespace(path=f"{base}/{folder}/{stem.format(t)}", size=size) for t in labels]

    files = {f"{base}/labels": entries("labels", "cam_1_{}.txt", 20),
             f"{base}/agg_depth/cam_1": entries("agg_depth/cam_1", "cam_1_{}.npz", 4_000_000),
             f"{base}/img/cam_1": entries("img/cam_1", "cam_1_{}.jpg", 500_000),
             f"{base}/export": [SimpleNamespace(path=f"{base}/export/a_trajectory.json", size=10_000_000)]}
    api = SimpleNamespace(list_repo_tree=lambda dataset, path_in_repo, repo_type: files.get(path_in_repo, []))

    def fetch(dataset, path, repo_type, local_dir):
        target = Path(local_dir) / Path(path).name
        target.write_text(labels[survey_card.frame_time(path)])
        return target

    row = survey_card.survey_road(api, fetch, "CARD-Data/X", base, tmp_path)
    assert row["rough_potholes"] == 2 and row["pothole_photos"] == 3
    assert row["download_mb"] == round((3 * 4_000_000 + 3 * 5 * 500_000 + 10_000_000) / 1e6)
    assert survey_card.suggested("new_road")
    assert not any(survey_card.suggested(r) for r in ("germany_13", "germany_night_1", "unused_germany_1"))


def test_says_why_a_road_has_nothing(tmp_path):
    def why(texts, name="cam_1_{}.txt"):
        entries = [SimpleNamespace(path=f"r/labels/{name.format(t)}", size=len(text)) for t, text in texts.items()]
        api = SimpleNamespace(list_repo_tree=lambda dataset, path_in_repo, repo_type:
                              entries if path_in_repo == "r/labels" else [])

        def fetch(dataset, path, repo_type, local_dir):
            target = tmp_path / "label.txt"
            target.write_text(texts[survey_card.frame_time(path)])
            return target

        return survey_card.survey_road(api, fetch, "CARD-Data/X", "r", tmp_path / "none")["why_not"]

    assert why({}) == "no label files"
    assert why({1: "0 0.5 0.8 0.1 0.1"}, "cam_2_{}.txt") == "no label files for cam_1"
    assert why({1: ""}) == "all label files are empty"
    assert why({1: "3 0.5 0.8 0.1 0.1"}) == "labels, but none of a pothole"
    assert why({1: "0 0.5 0.3 0.1 0.1"}) == "potholes only far away"
    assert why({1: "0 0.5 0.8 0.1 0.1"}).startswith("near potholes, but no matching laser file (0)")


def test_folder_name_ending_in_a_space_is_saved_without_it(tmp_path):
    assert survey_card.local_path("a/road /labels/cam_1_5.txt") == "a/road/labels/cam_1_5.txt"
    saved = tmp_path / "a/road/labels/cam_1_5.txt"
    saved.parent.mkdir(parents=True)
    saved.write_text("1 0.5 0.8 0.1 0.1")
    entries = [SimpleNamespace(path="a/road /labels/cam_1_5.txt", size=17)]
    api = SimpleNamespace(list_repo_tree=lambda dataset, path_in_repo, repo_type: entries)
    row = survey_card.survey_road(api, None, "CARD-Data/X", "a/road ", tmp_path)     # Fetching again would fail
    assert row["boxes_by_class"] == "1:1"
