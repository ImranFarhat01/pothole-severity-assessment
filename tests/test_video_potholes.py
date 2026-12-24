"""Drives a made-up camera along a textured road with holes in known places."""

import cv2
import numpy as np
import pytest

from road_geometry import Camera, ground_to_image
from video_potholes import VideoError, find_potholes, overlap

W, H, FPS = 960, 540, 30
CAMERA = Camera(1.3, tilt_deg=8.0)
HOLES = [(-0.6, 9.0), (0.7, 11.0), (-0.2, 20.0), (0.9, 27.0), (-0.9, 27.5)]    # Across, along (m)
HOLE_WIDTH, HOLE_LENGTH = 0.5, 0.6
CELL = 0.01


def road_texture(length_m=45.0):
    rng = np.random.default_rng(1)
    shape = (int(length_m / CELL), int(8 / CELL))
    coarse = cv2.resize(rng.normal(0, 1, (shape[0] // 12, shape[1] // 12)), shape[::-1], interpolation=cv2.INTER_CUBIC)
    road = 130 + 22 * coarse + rng.normal(0, 8, shape)
    for x, z in HOLES:
        centre = (int((x + 4) / CELL), int(z / CELL))
        cv2.ellipse(road, centre, (int(HOLE_WIDTH / 2 / CELL), int(HOLE_LENGTH / 2 / CELL)), 0, 0, 360, 60, -1)
    return np.clip(road, 0, 255).astype(np.uint8)


def true_boxes(car_m):
    """Pixel boxes of the holes between 2.5 and 9 m ahead."""
    boxes = {}
    for number, (x, z) in enumerate(HOLES):
        ahead = z - car_m
        if 2.5 < ahead < 9:
            left, bottom = ground_to_image(x - HOLE_WIDTH / 2, ahead - HOLE_LENGTH / 2, W, H, CAMERA)
            right, _ = ground_to_image(x + HOLE_WIDTH / 2, ahead - HOLE_LENGTH / 2, W, H, CAMERA)
            _, top = ground_to_image(x, ahead + HOLE_LENGTH / 2, W, H, CAMERA)
            if left > 0 and right < 1 and bottom < 1:
                boxes[number] = np.array([left * W, top * H, right * W, bottom * H])
    return boxes


def make_video(path, speed_mps, seconds):
    road = road_texture()
    corners = np.array([[-3, 2.0], [3, 2.0], [3, 14.0], [-3, 14.0]])
    pixels = np.float32([[u * W, v * H] for u, v in (ground_to_image(x, z, W, H, CAMERA) for x, z in corners)])
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for frame in range(int(seconds * FPS)):
        car = speed_mps * frame / FPS
        texture = np.float32([[(x + 4) / CELL, (z + car) / CELL] for x, z in corners])
        grey = cv2.warpPerspective(road, cv2.getPerspectiveTransform(texture, pixels), (W, H), flags=cv2.INTER_AREA)
        writer.write(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))
    writer.release()


class UnsteadyDetector:
    """Knows where the holes are, but misses 30% of them and draws rough boxes."""

    def __init__(self, speed_mps, every, miss=0.3, seed=0):
        self.speed, self.every, self.miss = speed_mps, every, miss
        self.calls, self.rng, self.seen = 0, np.random.default_rng(seed), {}

    def __call__(self, frame):
        car = self.speed * self.calls * self.every / FPS
        self.calls += 1
        found = []
        for number, box in true_boxes(car).items():
            if self.rng.random() > self.miss:
                size = np.tile(box[2:] - box[:2], 2)
                found.append((box + self.rng.normal(0, 0.04, 4) * size, 0.5))
                self.seen[number] = self.seen.get(number, 0) + 1
        return found


@pytest.mark.parametrize("speed_kmh", [20, 40, 60])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_each_pothole_is_counted_once(tmp_path, speed_kmh, seed):
    speed = speed_kmh / 3.6
    make_video(tmp_path / "drive.mp4", speed, 25 / speed)
    detector = UnsteadyDetector(speed, every=5, seed=seed)
    potholes = find_potholes(tmp_path / "drive.mp4", detector, CAMERA)
    assert len(potholes) == len(detector.seen)
    assert sorted(len(p.views) for p in potholes) == sorted(detector.seen.values())


def test_size_comes_from_a_clear_view(tmp_path):
    make_video(tmp_path / "drive.mp4", 8.0, 2.0)
    potholes = find_potholes(tmp_path / "drive.mp4", UnsteadyDetector(8.0, every=5, miss=0), CAMERA)
    for p in potholes:
        assert p.certain and p.best in p.views
        tallest = max(v.box[3] - v.box[1] for v in p.views if v.width_cm is not None)
        assert p.best.box[3] - p.best.box[1] == tallest        # The closest view that can be sized
        assert p.best.width_cm == pytest.approx(HOLE_WIDTH * 100, rel=0.2)
        photo = cv2.imdecode(np.frombuffer(p.photo, np.uint8), cv2.IMREAD_COLOR)
        assert photo.shape == (H, W, 3)


def test_only_the_allowed_length_is_read(tmp_path):
    make_video(tmp_path / "drive.mp4", 8.0, 3.0)
    shares = []
    detector = UnsteadyDetector(8.0, every=5)
    find_potholes(tmp_path / "drive.mp4", detector, CAMERA, max_seconds=1.0, progress=shares.append)
    assert detector.calls == 6
    assert shares == sorted(shares) and 0 < shares[-1] <= 1


def test_a_file_that_is_not_a_video_gives_a_clear_message(tmp_path):
    path = tmp_path / "notes.mp4"
    path.write_text("not a video")
    with pytest.raises(VideoError, match="could not be opened"):
        find_potholes(path, lambda frame: [])


def test_overlap():
    assert overlap((0, 0, 2, 2), (0, 0, 2, 2)) == 1
    assert overlap((0, 0, 2, 2), (1, 0, 3, 2)) == pytest.approx(1 / 3)
    assert overlap((0, 0, 1, 1), (2, 2, 3, 3)) == 0
