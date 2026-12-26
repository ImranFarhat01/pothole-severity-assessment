"""Measures the road plane and pothole size from laser points in the camera frame."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

PLANE_TOLERANCE_M = 0.015    # A point this close to the plane counts as flat road
MIN_FLAT_SHARE = 0.75        # Less flat than this: grass, kerb or broken surface
MAX_ROAD_NOISE_M = 0.010
EDGE_DEPTH_M = 0.007         # The hole starts where the surface is this far below the road
CELL_M = 0.04
MIN_POINTS = 60
RANGE_M = (2.0, 15.0)


@dataclass
class Plane:
    """Points p on the road satisfy normal . p + height = 0; the camera is at the origin."""
    normal: np.ndarray   # Points up, away from the road
    height: float        # Camera height above this plane (m)

    def below(self, points):
        """Depth below the plane in metres, negative above it."""
        return -(points @ self.normal + self.height)

    @property
    def forward(self):
        axis = np.array([0.0, 0.0, 1.0])
        axis = axis - (axis @ self.normal) * self.normal
        return axis / np.linalg.norm(axis)

    @property
    def right(self):
        return np.cross(self.forward, self.normal)


@dataclass
class Hole:
    depth_m: float
    width_m: float       # Across the road
    length_m: float      # Along the road
    centre: np.ndarray   # Camera frame
    road_noise_m: float
    plane: Plane         # Flat road around the hole


def _plane_through(points):
    centre = points.mean(axis=0)
    normal = np.linalg.svd(points - centre, full_matrices=False)[2][-1]
    if normal[1] > 0:    # y points down, so an upward normal has a negative y
        normal = -normal
    return Plane(normal, float(-normal @ centre))


def fit_plane(points, tolerance=PLANE_TOLERANCE_M, tries=200, seed=0):
    """RANSAC plane. Returns the plane and a mask of the points on it."""
    rng = np.random.default_rng(seed)
    sample = points if len(points) <= 4000 else points[rng.choice(len(points), 4000, replace=False)]
    best, best_count = None, 0
    for _ in range(tries):
        three = sample[rng.choice(len(sample), 3, replace=False)]
        if np.linalg.norm(np.cross(three[1] - three[0], three[2] - three[0])) < 1e-6:
            continue
        plane = _plane_through(three)
        count = int((np.abs(plane.below(sample)) < tolerance).sum())
        if count > best_count:
            best, best_count = plane, count
    if best is None or best_count < 3:
        return None, None
    for _ in range(3):
        on_plane = np.abs(best.below(points)) < tolerance
        if on_plane.sum() < 3:
            return None, None
        best = _plane_through(points[on_plane])
    return best, np.abs(best.below(points)) < tolerance


def road_plane(points):
    """The road ahead of the car, for the camera height and tilt."""
    near = points[(points[:, 2] > 3) & (points[:, 2] < 12) & (np.abs(points[:, 0]) < 1.5) & (points[:, 1] > 0.3)]
    if len(near) < 500:
        return None
    return fit_plane(near, tolerance=0.03)[0]


def measure_hole(points, pixels, box, range_m=RANGE_M):
    """
    Measure the hole inside a pixel box against the flat road around it.

    Returns (Hole, "ok") or (None, reason).
    """
    x0, y0, x1, y1 = box
    pad_x, pad_y = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
    u, v = pixels[:, 0], pixels[:, 1]
    in_range = (points[:, 2] > range_m[0]) & (points[:, 2] < range_m[1])
    inside = in_range & (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
    around = in_range & ~inside & (u >= x0 - pad_x) & (u <= x1 + pad_x) & (v >= y0 - pad_y) & (v <= y1 + pad_y)
    if inside.sum() < MIN_POINTS or around.sum() < MIN_POINTS:
        return None, "too few laser points"

    plane, flat = fit_plane(points[around])
    if plane is None or flat.mean() < MIN_FLAT_SHARE:
        return None, "road around it is not flat"
    noise = float(plane.below(points[around][flat]).std())
    if noise > MAX_ROAD_NOISE_M:
        return None, "road around it is not flat"

    hole_points = points[inside]
    below = plane.below(hole_points)
    across, along = hole_points @ plane.right, hole_points @ plane.forward
    col = ((across - across.min()) / CELL_M).astype(int)
    row = ((along - along.min()) / CELL_M).astype(int)
    shape = (row.max() + 1, col.max() + 1)
    count = np.bincount(row * shape[1] + col, minlength=shape[0] * shape[1]).reshape(shape)
    total = np.bincount(row * shape[1] + col, weights=below, minlength=shape[0] * shape[1]).reshape(shape)
    mean = np.divide(total, count, out=np.zeros(shape), where=count > 0)

    low = np.pad(mean > max(EDGE_DEPTH_M, 2 * noise), 1)
    low = ndimage.binary_closing(low, np.ones((3, 3)))[1:-1, 1:-1]
    labels, found = ndimage.label(low, np.ones((3, 3)))
    if found == 0:
        return None, "no dip"
    volumes = ndimage.sum(np.clip(mean, 0, None), labels, range(1, found + 1))
    part = labels == int(np.argmax(volumes)) + 1
    member = part[row, col]
    if member.sum() < 10:
        return None, "no dip"

    # Average the points in each cell first: single points carry about 0.5 cm of
    # laser noise, which would make every hole look deeper than it is.
    cells = mean[part & (count >= 3)]
    if len(cells) < 4:
        return None, "too few laser points"
    deepest = float(np.percentile(cells, 98))

    rows, cols = np.where(part)
    return Hole(
        depth_m=deepest,
        width_m=float((np.ptp(cols) + 1) * CELL_M),
        length_m=float((np.ptp(rows) + 1) * CELL_M),
        centre=hole_points[member].mean(axis=0),
        road_noise_m=noise,
        plane=plane,
    ), "ok"
