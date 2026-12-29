"""Checks the CARD scripts on a made-up road whose potholes have known sizes."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "depth_validation"))
import download_card
from card_data import CAMERA, REGION, Road
from evaluate_formulas import keep_separate_views, measure_road, summarise

W, H, F = 2248, 2252, 1600.0
CAM_HEIGHT, TILT = 1.45, np.radians(3)
TO_CAMERA = np.array([   # columns: right, forward, up, for a camera tilted down
    [1, 0, 0],
    [0, np.sin(-TILT), -np.cos(TILT)],
    [0, np.cos(TILT), -np.sin(TILT)],
])


def to_camera(right, forward, up):
    return np.column_stack([right, forward, up - CAM_HEIGHT]) @ TO_CAMERA.T


def pixels(points):
    return np.column_stack([F * points[:, 0] / points[:, 2] + W / 2, F * points[:, 1] / points[:, 2] + H / 2])


def write_road(data_dir, name, holes, positions=(0.0, 1.0), seed=0, positions_from=0):
    """`holes`: (right, forward, width, length, depth) in metres, forward from the start of the road."""
    rng = np.random.default_rng(seed)
    root = data_dir / REGION / name
    for folder in (f"img/{CAMERA}", "labels", f"agg_depth/{CAMERA}", "export"):
        (root / folder).mkdir(parents=True)
    for i, driven in enumerate(positions):
        right, forward = rng.uniform(-2, 2, 120_000), rng.uniform(2.5, 12, 120_000)
        up = rng.normal(0, 0.003, len(right))
        lines = []
        for x, along, width, length, depth in holes:
            z = along - driven
            r2 = ((right - x) / (width / 2)) ** 2 + ((forward - z) / (length / 2)) ** 2
            up -= depth * np.clip(1 - r2 ** 2, 0, None)
            angle = np.linspace(0, 2 * np.pi, 60)
            rim = pixels(to_camera(x + width / 2 * np.cos(angle), z + length / 2 * np.sin(angle), np.zeros(60)))
            (x0, y0), (x1, y1) = rim.min(axis=0), rim.max(axis=0)
            lines.append(f"0 {(x0 + x1) / 2 / W} {(y0 + y1) / 2 / H} {(x1 - x0) / W} {(y1 - y0) / H}")
        stamp = 1_000_000 * (i + 1)
        np.savez(root / f"agg_depth/{CAMERA}/{CAMERA}_{stamp}.npz", pts_cam=to_camera(right, forward, up))
        (root / f"labels/{CAMERA}_{stamp}.txt").write_text("\n".join(lines))
        cv2.imwrite(str(root / f"img/{CAMERA}/{CAMERA}_{stamp}.jpg"), np.full((H, W, 3), 128, np.uint8))
    # The car drives along its own forward axis, so camera axes stay fixed in the world.
    step = to_camera(np.zeros(1), np.ones(1), np.full(1, CAM_HEIGHT))[0]
    info = {
        "camera_infos": {CAMERA: {"fx": F, "fy": F, "cx": W / 2, "cy": H / 2, "width": W, "height": H}},
        "trajectory_poses": [[1_000_000 * (i + 1), [*(step * d), 1, 0, 0, 0]] for i, d in enumerate(positions) if i >= positions_from],
        "sensor_to_trajectory_poses": {CAMERA: [0, 0, 0, 1, 0, 0, 0]},
    }
    (root / "export/output.laz.trajectory.json").write_text(json.dumps(info))


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    data = tmp_path_factory.mktemp("card")
    write_road(data, "road_a", [(-0.6, 6.0, 0.6, 0.8, 0.05), (0.8, 8.0, 0.5, 0.6, 0.0)], seed=1)
    write_road(data, "road_b", [(0.3, 6.5, 0.8, 0.7, 0.03)], seed=2)
    rows, cameras = [], {}
    for name in ("road_a", "road_b"):
        road_rows, cameras[name] = measure_road(Road(name, data), data / "pictures", 1)
        rows += road_rows
    return (*summarise(rows, cameras), cameras, data)


def test_camera_setup_is_recovered(result):
    camera = result[3]["road_a"]
    assert camera.height_m == pytest.approx(CAM_HEIGHT, abs=0.01)
    assert camera.horizon == pytest.approx(0.5 - F * np.tan(TILT) / H, abs=0.003)


def test_known_potholes_are_measured_once_each(result):
    potholes, summary = result[1], result[2]
    assert list(potholes["views"]) == [2, 2]
    assert potholes["depth_laser_cm"].to_numpy() == pytest.approx([5.0, 3.0], abs=0.4)
    assert potholes["width_laser_m"].to_numpy() == pytest.approx([0.6, 0.8], abs=0.09)
    assert potholes["length_laser_m"].to_numpy() == pytest.approx([0.8, 0.7], abs=0.09)


def test_flat_patch_is_not_counted(result):
    table = result[0]
    assert len(table) == 6 and table["real"].sum() == 4


def test_distance_formula_is_right_with_the_measured_camera(result):
    distance = result[2]["distance"]
    assert distance["measured"]["median_error_percent"] < 2
    assert distance["assumed"]["median_error_percent"] > 5


def test_box_length_matches_the_road_it_covers(result):
    lengths = result[2]["box_length"]
    assert lengths["measured"]["median_error_percent"] < 5
    assert result[1]["length_box_m"].to_numpy() == pytest.approx([0.8, 0.7], abs=0.1)


def test_guess_uses_only_the_other_road(result):
    potholes = result[1].set_index("road")
    assert potholes.loc["road_a", "depth_guess_cm"] == potholes.loc["road_b", "depth_laser_cm"]


def test_check_pictures_are_saved(result):
    assert len(list((result[4] / "pictures").glob("*.jpg"))) == 2


def test_waiting_car_does_not_multiply_potholes(tmp_path):
    # Two photos before the positions start, three from a waiting car, then one 1.5 m further on.
    write_road(tmp_path, "road", [(-0.6, 7.0, 0.6, 0.8, 0.05)],
               positions=(0.0, 0.0, 0.0, 0.02, 0.01, 1.5), positions_from=2)
    road = Road("road", tmp_path)
    assert keep_separate_views(road) == {"used": 2, "no_position": 2, "car_not_moved": 2}
    rows, camera = measure_road(road)
    potholes = summarise(rows, {"road": camera})[1]
    assert list(potholes["views"]) == [2]


def test_road_without_positions_is_not_counted(tmp_path):
    write_road(tmp_path, "road", [(-0.6, 7.0, 0.6, 0.8, 0.05)], positions=(0.0, 1.5), positions_from=2)
    road = Road("road", tmp_path)
    assert keep_separate_views(road)["used"] == 0 and road.frames == []


def test_wrong_units_are_refused(tmp_path):
    write_road(tmp_path, "road", [], positions=(0.0,))
    path = next((tmp_path / REGION / "road").glob("agg_depth/*/*.npz"))
    np.savez(path, pts_cam=np.load(path)["pts_cam"] * 4)
    with pytest.raises(ValueError, match="metres"):
        measure_road(Road("road", tmp_path))


def test_frames_are_spread_and_stay_in_budget():
    times = list(range(100))
    chosen = download_card.choose_frames(times, dict.fromkeys(times, 10), budget_bytes=55, max_frames=40)
    assert len(chosen) == 5 and chosen[0] == 0 and chosen[-1] == 99
    assert download_card.choose_frames(times, dict.fromkeys(times, 10), 5, 40) == []


def fake_downloader(tmp_path):
    base = f"{REGION}/road"
    files = {f"{base}/export/output.laz.trajectory.json": 100, f"{base}/export/cloud.laz": 10 ** 9}
    for t in (10, 20, 30, 35, 40):
        files[f"{base}/labels/{CAMERA}_{t}.txt"] = 20
        files[f"{base}/labels/cam_0_{t}.txt"] = 20
        files[f"{base}/img/{CAMERA}/{CAMERA}_{t}.jpg"] = 400
        files[f"{base}/agg_depth/{CAMERA}/{CAMERA}_{t}.npz"] = 600
    text = {10: "0 0.5 0.8 0.1 0.1", 20: "1 0.5 0.8 0.1 0.1", 30: "0 0.5 0.8 0.1 0.1"}
    text.update({35: text[30], 40: text[30]})
    # Positions start at time 5, the car waits from 10 to 30 and drives 2 m by 35, 40 has no position.
    settings = json.dumps({
        "camera_infos": {CAMERA: {}}, "sensor_to_trajectory_poses": {CAMERA: [0, 0, 0, 1, 0, 0, 0]},
        "trajectory_poses": [[t, [x, 0, 0, 1, 0, 0, 0]] for t, x in ((5, 0), (30, 0.1), (35, 2.1))]})
    fetched = []

    def fetch(repo, path, repo_type, local_dir):
        fetched.append(path)
        target = Path(local_dir) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text.get(int(target.stem.rsplit("_", 1)[-1]), "") if "/labels/" in path
                          else settings if path.endswith(".json") else "x")

    downloader = object.__new__(download_card.Downloader)
    downloader.api = SimpleNamespace(list_repo_tree=lambda repo, path_in_repo, repo_type: [
        SimpleNamespace(path=p, size=s) for p, s in files.items() if str(Path(p).parent.as_posix()) == path_in_repo])
    downloader.fetch_one, downloader.data_dir, downloader.workers = fetch, tmp_path, 2
    downloader.repo, downloader.region = download_card.REPO_ID, download_card.REGION
    return downloader, fetched


def test_only_separate_pothole_views_are_downloaded(tmp_path):
    downloader, fetched = fake_downloader(tmp_path)
    assert downloader.road("road", 10_000, 40, plan_only=False) == (2100, 2)
    names = {Path(p).name for p in fetched}
    assert {f"{CAMERA}_10.jpg", f"{CAMERA}_35.npz", "output.laz.trajectory.json"} <= names
    assert not {f"{CAMERA}_20.jpg", f"{CAMERA}_30.jpg", f"{CAMERA}_40.jpg", "cloud.laz", "cam_0_10.txt"} & names


def test_plan_fetches_no_photos_or_laser_files(tmp_path):
    downloader, fetched = fake_downloader(tmp_path)
    downloader.road("road", 10_000, 40, plan_only=True)
    assert fetched and all("/labels/" in p or p.endswith(".json") for p in fetched)


def test_saved_summary_matches_the_saved_tables():
    import card_summary
    potholes = pd.read_csv(card_summary.RESULTS / "card_potholes.csv")
    saved = json.loads((card_summary.RESULTS / "card_summary.json").read_text())
    check = json.loads((card_summary.RESULTS / "card_formula_check.json").read_text())
    assert len(potholes) == check["potholes"] == saved["depth"]["all"]["potholes"]
    fresh = card_summary.depth_scores(potholes)
    assert fresh == saved["depth"]["all"]
    assert fresh["formula, laser size"]["median_error_cm"]["value"] == pytest.approx(
        check["depth"]["laser_size"]["median_error_cm"], abs=0.01)


def test_wheel_hits_are_found_by_place():
    from card_motion_check import tyre_overlap
    assert tyre_overlap(0.8, 0.4) == pytest.approx(0.27)    # In the tyre's path
    assert tyre_overlap(-0.8, 0.4) == pytest.approx(0.27)   # Same on the other side
    assert tyre_overlap(0.0, 0.5) < 0                       # Passes between the wheels
    assert tyre_overlap(1.5, 0.5) < 0                       # Beside the car


def test_height_grid_finds_the_hole_and_reports_the_cover():
    from export_surfaces import height_grid
    from laser_measure import Hole, Plane

    x, z = (a.ravel() for a in np.meshgrid(np.arange(-0.6, 0.6, 0.02), np.arange(4.4, 5.6, 0.02)))
    in_hole = (np.abs(x) < 0.2) & (np.abs(z - 5) < 0.2)
    points = np.column_stack([x, 1.5 + 0.05 * in_hole, z])
    plane = Plane(np.array([0.0, -1.0, 0.0]), 1.5)
    hole = Hole(0.05, 0.4, 0.4, np.array([0.0, 1.55, 5.0]), 0.002, plane)
    grid = height_grid(points, hole)
    inside = np.array(grid["inside"], bool)
    assert grid["laser_cover"] == 1.0
    assert inside.sum() * 16 == pytest.approx(1600, rel=0.25)       # cm2
    assert np.array(grid["z_cm"]).min() == pytest.approx(-5, abs=0.01)
    assert height_grid(points[in_hole], hole) is None               # Too little cover
