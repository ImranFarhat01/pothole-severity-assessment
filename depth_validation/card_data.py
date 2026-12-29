"""
Reads the parts of the CARD dataset that the depth check needs.

Layout on Hugging Face and on disk (data/card):

    germany_2days/<road>/img/cam_1/cam_1_<time>.jpg        photo
    germany_2days/<road>/labels/cam_1_<time>.txt           boxes in YOLO format
    germany_2days/<road>/agg_depth/cam_1/cam_1_<time>.npz  laser points, key "pts_cam"
    germany_2days/<road>/export/*trajectory*.json          camera settings and positions

The formats follow the loader of https://github.com/ArunarkSingh/dashcam-pothole3d.
Laser points are in metres in the camera frame: x right, y down, z forward.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO_ID = "CARD-Data/CARD-Germany-Batch1"
REGION = "germany_2days"
CAMERA = "cam_1"
POTHOLE_CLASS = 0
MIN_STEP_M = 1.0    # Photos taken closer together than this are the same view

# The seven roads used by dashcam-pothole3d, so results can be compared.
ROADS = (
    "germany_day2_7", "germany_5_sw", "germany_13", "germany_day2_11",
    "germany_day2_1", "germany_day2_3", "germany_day2_10",
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "card"


def frame_time(path):
    """The integer after the last underscore of a file name."""
    return int(Path(path).stem.rsplit("_", 1)[-1])


def parse_boxes(text):
    """Pothole boxes as (x centre, y centre, width, height), fractions of the image."""
    boxes = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 5 and int(float(parts[0])) == POTHOLE_CLASS:
            boxes.append(tuple(float(v) for v in parts[1:5]))
    return boxes


def pose_matrix(pose):
    """4 x 4 matrix from [x, y, z, qw, qx, qy, qz]."""
    x, y, z = pose[:3]
    w, i, j, k = np.asarray(pose[3:7], dtype=float) / np.linalg.norm(pose[3:7])
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [1 - 2 * (j * j + k * k), 2 * (i * j - k * w), 2 * (i * k + j * w)],
        [2 * (i * j + k * w), 1 - 2 * (i * i + k * k), 2 * (j * k - i * w)],
        [2 * (i * k - j * w), 2 * (j * k + i * w), 1 - 2 * (i * i + j * j)],
    ]
    matrix[:3, 3] = [x, y, z]
    return matrix


class Trajectory:
    """Where the camera was at each moment, from a road's settings file."""

    def __init__(self, info):
        cam = info["camera_infos"][CAMERA]
        self._time_shift = float(cam.get("timestamp_offset") or 0) * float(cam.get("timestamp_scale") or 1)
        poses = sorted(info.get("trajectory_poses") or [], key=lambda p: p[0])
        self._times = np.array([p[0] for p in poses], dtype=float)
        self._poses = [p[1] for p in poses]
        mount = (info.get("sensor_to_trajectory_poses") or {}).get(CAMERA)
        self._mount = None if mount is None else pose_matrix(mount)

    @classmethod
    def read(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def camera_to_world(self, frame_time):
        """4 x 4 matrix, or None when the positions do not cover this moment."""
        if self._mount is None or not self._poses:
            return None
        time = frame_time + self._time_shift
        if not self._times[0] <= time <= self._times[-1]:
            return None
        after = int(np.clip(np.searchsorted(self._times, time), 1, len(self._poses) - 1)) \
            if len(self._poses) > 1 else 0
        before = max(after - 1, 0)
        span = self._times[after] - self._times[before]
        share = 0.0 if span == 0 else (time - self._times[before]) / span
        a, b = (np.asarray(self._poses[i], dtype=float) for i in (before, after))
        if np.dot(a[3:7], b[3:7]) < 0:
            b[3:7] = -b[3:7]
        return pose_matrix((1 - share) * a + share * b) @ self._mount

    def separate_views(self, times):
        """
        Moments at least MIN_STEP_M of driving apart, so a waiting car counts once.

        Returns (moments kept, number without a position, number too close to the last one).
        """
        kept, last, unplaced, too_close = [], None, 0, 0
        for time in sorted(times):
            matrix = self.camera_to_world(time)
            if matrix is None:
                unplaced += 1
            elif last is not None and np.linalg.norm(matrix[:3, 3] - last) < MIN_STEP_M:
                too_close += 1
            else:
                kept.append(time)
                last = matrix[:3, 3]
        return kept, unplaced, too_close

    def coverage(self, times):
        """One line comparing the photo times with the position times."""
        if self._mount is None or not self._poses:
            return "The settings file holds no car positions."
        return (f"Photos run from {min(times)} to {max(times)}, positions from "
                f"{self._times[0] - self._time_shift:.0f} to {self._times[-1] - self._time_shift:.0f} "
                "(same clock).")


@dataclass
class Frame:
    time: int
    label_path: Path
    laser_path: Path
    image_path: Path


class Road:
    """One downloaded CARD road."""

    def __init__(self, name, data_dir=DATA_DIR, region=REGION):
        self.name = name
        self.root = Path(data_dir) / region / name
        exports = sorted((self.root / "export").glob("*trajectory*.json"))
        if not exports:
            raise FileNotFoundError(f"No camera settings for {name} in {self.root / 'export'}")
        info = json.loads(exports[0].read_text(encoding="utf-8"))

        cam = info["camera_infos"][CAMERA]
        self.fx, self.fy = float(cam["fx"]), float(cam["fy"])
        self.cx, self.cy = float(cam["cx"]), float(cam["cy"])
        self.K = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]])
        distortion = cam.get("dist_coeffs")
        self.distortion = np.zeros(5) if distortion is None else np.asarray(distortion, dtype=float).ravel()
        self.width = int(cam.get("width") or cam.get("image_width") or 0)
        self.height = int(cam.get("height") or cam.get("image_height") or 0)
        self.trajectory = Trajectory(info)

        self.frames = []
        for laser in sorted((self.root / "agg_depth" / CAMERA).glob(f"{CAMERA}_*.npz"), key=frame_time):
            label = self.root / "labels" / f"{laser.stem}.txt"
            if label.exists():
                image = self.root / "img" / CAMERA / f"{laser.stem}.jpg"
                self.frames.append(Frame(frame_time(laser), label, laser, image))

        if not (self.width and self.height):
            self._size_from_image()

    def _size_from_image(self):
        for frame in self.frames:
            image = cv2.imread(str(frame.image_path))
            if image is not None:
                self.height, self.width = image.shape[:2]
                return
        raise ValueError(f"The image size of {self.name} is not in its settings and no photo is downloaded")

    def boxes(self, frame):
        """Pothole boxes with the lens distortion removed, as pixel (x0, y0, x1, y1)."""
        result = []
        for xc, yc, w, h in parse_boxes(frame.label_path.read_text(encoding="utf-8")):
            x0, x1 = (xc - w / 2) * self.width, (xc + w / 2) * self.width
            y0, y1 = (yc - h / 2) * self.height, (yc + h / 2) * self.height
            corners = np.array([[[x0, y0]], [[x1, y0]], [[x0, y1]], [[x1, y1]]])
            flat = cv2.undistortPoints(corners, self.K, self.distortion, P=self.K).reshape(-1, 2)
            result.append((*flat.min(axis=0), *flat.max(axis=0)))
        return result

    def laser_points(self, frame):
        """N x 3 laser points in front of the camera."""
        with np.load(frame.laser_path) as data:
            if "pts_cam" not in data:
                raise KeyError(f"{frame.laser_path.name} holds {list(data)}, not 'pts_cam'")
            points = np.asarray(data["pts_cam"], dtype=float).reshape(-1, 3)
        return points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0.5)]

    def project(self, points):
        """Pixel positions after the lens distortion is removed."""
        return np.column_stack([
            self.fx * points[:, 0] / points[:, 2] + self.cx,
            self.fy * points[:, 1] / points[:, 2] + self.cy,
        ])

    def to_world(self, frame, point):
        """World position of a camera-frame point, or None without a position for this frame."""
        matrix = self.trajectory.camera_to_world(frame.time)
        return None if matrix is None else (matrix @ np.append(point, 1.0))[:3]
