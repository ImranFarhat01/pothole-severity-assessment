"""Films made-up roads with holes of known depth and measures them from the video file."""

import cv2
import numpy as np
import pytest

import synthetic_road
from measure_video import REASONS, level_camera, measure_depth, usable_views
from road_geometry import Camera, ground_to_image
from synthetic_road import HEIGHT, SyntheticRoad
from video_potholes import VideoPothole, _view

FPS, STEP_M = 10, 0.8
SIZE = (1500, 1500)              # Smaller than the photos of the other tests, which saves minutes
FOCAL = 1040.0
SHAPE = (*SIZE[::-1], 3)


@pytest.fixture(autouse=True)
def smaller_photos(monkeypatch):
    monkeypatch.setattr(synthetic_road, "SIZE", SIZE)
    monkeypatch.setattr(synthetic_road, "FOCAL", FOCAL)
    monkeypatch.setattr(synthetic_road, "K", np.array([[FOCAL, 0, SIZE[0] / 2], [0, FOCAL, SIZE[1] / 2], [0, 0, 1]]))


def film(path, made, tilt_deg):
    """The car drives 11 m towards the hole. Returns the pothole as find_potholes() would give it."""
    camera = Camera(HEIGHT, focal_norm=FOCAL / SIZE[0], tilt_deg=tilt_deg)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
    writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
    pothole = VideoPothole()
    for number in range(13):
        pitch = np.radians(tilt_deg) + 0.004 * np.sin(number)       # The car rocks a little
        image, rotation, centre = made.photo(number * STEP_M, pitch)
        writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        if number in (6, 8):
            box = made.box(rotation, centre)
            pothole.views.append(_view(number / FPS, box, 0.6, SHAPE, camera))
    writer.release()
    return pothole, camera


@pytest.mark.parametrize("depth_cm, tilt_deg", [(6.0, 2.0), (4.0, 15.0)])
def test_depth_and_shape_from_a_video(tmp_path, depth_cm, tilt_deg):
    made = SyntheticRoad(depth_cm / 100, 0.5, 0.6, seed=4)
    pothole, camera = film(tmp_path / "drive.avi", made, tilt_deg)
    result = measure_depth(tmp_path / "drive.avi", pothole, camera, SHAPE)
    assert result.depth_cm == pytest.approx(depth_cm, abs=0.6), result
    assert not result.views_disagree
    surface = result.surface
    assert surface.depth_is_measured and surface.depth_source == "video"
    assert -surface.z_cm[surface.inside].min() == pytest.approx(result.depth_cm, abs=0.5)
    assert np.abs(surface.z_cm[:4]).max() < 1.5                     # The road in front of it is flat
    x, y = np.meshgrid(surface.x_cm, surface.y_cm)
    assert np.ptp(x[surface.inside]) == pytest.approx(50, abs=15)
    assert np.ptp(y[surface.inside]) == pytest.approx(60, abs=20)
    assert surface.colour.shape == (*surface.z_cm.shape, 3)


def test_a_stain_on_a_flat_road_is_not_given_a_depth(tmp_path):
    pothole, camera = film(tmp_path / "drive.avi", SyntheticRoad(0.0, 0.5, 0.6, seed=5), 2.0)
    result = measure_depth(tmp_path / "drive.avi", pothole, camera, SHAPE)
    assert not result.depth_cm and result.surface is None


def test_a_parked_car_gives_no_depth(tmp_path):
    made = SyntheticRoad(0.06, 0.5, 0.6, seed=6)
    image, rotation, centre = made.photo(6.0)
    camera = Camera(HEIGHT, focal_norm=FOCAL / SIZE[0], tilt_deg=2.0)
    writer = cv2.VideoWriter(str(tmp_path / "drive.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
    pothole = VideoPothole()
    for number in range(12):
        writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        pothole.views.append(_view(number / FPS, made.box(rotation, centre), 0.6, SHAPE, camera))
    writer.release()
    result = measure_depth(tmp_path / "drive.avi", pothole, camera, SHAPE)
    assert result.depth_cm is None and result.reason in REASONS.values()


def test_far_and_cut_off_boxes_are_not_measured():
    camera = Camera(1.3, tilt_deg=8.0)
    pothole = VideoPothole(views=[_view(0, (400, 90, 420, 95), 0.5, (540, 960), camera),
                                  _view(1, (0, 400, 200, 460), 0.5, (540, 960), camera)])
    assert usable_views(pothole, camera, (540, 960)) == []
    assert "never seen" in measure_depth("unused.mp4", pothole, camera, (540, 960)).reason


@pytest.mark.parametrize("tilt_deg", [-10.0, 3.0, 12.0, 30.0])
def test_turned_frames_look_level(tilt_deg):
    """Road points must land where a camera without tilt would see them."""
    camera = Camera(1.4, tilt_deg=tilt_deg)
    level_K, warp, (width, height) = level_camera((1080, 1920), camera)
    if abs(tilt_deg) < 5:
        assert np.array_equal(warp, np.eye(3))
        return
    for across, along in [(-1.0, 4.0), (0.5, 7.0)]:
        u, v = ground_to_image(across, along, 1920, 1080, camera)
        moved = cv2.perspectiveTransform(np.float64([[[u * 1920, v * 1080]]]), warp)[0, 0]
        expected = level_K @ [across, 1.4, along]
        assert moved == pytest.approx(expected[:2] / expected[2], abs=0.01)
        if 0 < v < 1:
            assert 0 < moved[1] < height
