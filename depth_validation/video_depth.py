"""
Pothole depth from several photos taken while the car drives towards it.

Nothing is trained and no laser is used. The inputs are ordinary photos with a
known lens, the camera's height above the road (one number per car, which a tape
measure can give) and a box around the pothole in one photo.

    1. Match features between the photos to find how the camera moved.
    2. Fit the road plane to the matched road points. The camera height gives the scale.
    3. Try many heights at each spot of road, and keep the height at which the photos agree.
    4. Measure the dip against the flat road around it.

The idea follows https://github.com/ArunarkSingh/dashcam-pothole3d (plane sweep on
the road). This is a separate implementation and shares no code with it.

Camera frame, in metres: x right, y down, z forward. Photos are 8-bit grey with
the lens distortion already removed.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

from laser_measure import EDGE_DEPTH_M, Plane, fit_plane

GRID_M = 0.01               # Spacing of the road grid
WINDOW_M = (0.11, 0.13)     # Patch compared between photos: across, along the road
STEP_M = 0.004              # Spacing of the heights that are tried
FIRST_SWEEP_M = (-0.16, 0.16)
SWEEP_M = (-0.05, 0.12)     # Below the local road plane is positive
MIN_AGREEMENT = 0.6         # Correlation between photos for a spot to count
MIN_MATCHED_SHARE = 0.5     # Of the spots in the box
MIN_SHIFT_PX_PER_CM = 0.5   # Smallest useful shift between photos for 1 cm of depth
REFERENCE_M = (3.5, 10.0)   # How far ahead the pothole is in the photo that is measured
MAX_ZOOM = 2.0              # Largest difference in distance between two photos
MIN_ROAD_POINTS = 60


@dataclass
class View:
    """A photo and the rigid move from the reference camera to this one."""
    image: np.ndarray
    rotation: np.ndarray
    shift: np.ndarray       # Metres


@dataclass
class Dip:
    depth_m: float
    width_m: float
    length_m: float
    matched_share: float
    road_noise_m: float
    below: np.ndarray       # Depth map in metres on the road grid, NaN where nothing matched


# ---------------------------------------------------------------- camera motion

def _top_view(image, K, camera_height):
    """
    The road seen from above, as if the camera looked level.

    Road texture changes shape quickly as the car approaches. Seen from above it
    keeps its shape, so photos several metres apart can still be matched.
    Returns the picture and the photo position of each of its pixels.
    """
    across, along = np.meshgrid(np.arange(-3, 3, GRID_M), np.arange(14, 3, -GRID_M))
    u = (K[0, 0] * across / along + K[0, 2]).astype(np.float32)
    v = (K[1, 1] * camera_height / along + K[1, 2]).astype(np.float32)
    return cv2.remap(image, u, v, cv2.INTER_LINEAR), u, v


def find_features(image, K, camera_height, limit=4000):
    """Features of the whole photo and of the road seen from above, as two sets in photo pixels."""
    finder = cv2.SIFT_create(nfeatures=limit, contrastThreshold=0.01)
    points, descriptors = finder.detectAndCompute(image, None)
    plain = np.array([p.pt for p in points], dtype=float).reshape(-1, 2), descriptors
    top, u, v = _top_view(image, K, camera_height)
    points, descriptors = finder.detectAndCompute(top, None)
    where = np.array([p.pt for p in points], dtype=np.float32).reshape(-1, 1, 2)
    if len(where):
        x, y = where[..., 0], where[..., 1]
        where = np.hstack([cv2.remap(m, x, y, cv2.INTER_LINEAR) for m in (u, v)]).astype(float)
    return plain, (where.reshape(-1, 2), descriptors)


def match_photos(first, second):
    """Matched pixel positions from both feature sets."""
    pairs = [match_features(a, b) for a, b in zip(first, second)]
    return tuple(np.vstack([p[i] for p in pairs]) for i in (0, 1))


def match_features(first, second):
    """Pixel positions of the same points in two feature sets."""
    if first[1] is None or second[1] is None or min(len(first[0]), len(second[0])) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    index = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 64})
    good = [m[0] for m in index.knnMatch(first[1], second[1], k=2)
            if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
    if not good:
        return np.empty((0, 2)), np.empty((0, 2))
    return first[0][[m.queryIdx for m in good]], second[0][[m.trainIdx for m in good]]


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _sampson(rotation, shift, a, b):
    """Distance of each match from the camera motion, in units of the focal length."""
    essential = _skew(shift) @ rotation
    ea, eb = a @ essential.T, b @ essential
    return (b * ea).sum(axis=1) / np.sqrt(ea[:, 0] ** 2 + ea[:, 1] ** 2 + eb[:, 0] ** 2 + eb[:, 1] ** 2)


def camera_motion(a_px, b_px, K):
    """Rotation, unit shift and a mask of the good matches, or None."""
    if len(a_px) < 50:
        return None
    essential, mask = cv2.findEssentialMat(a_px, b_px, K, method=cv2.USAC_MAGSAC, prob=0.9999, threshold=1.0)
    if essential is None or essential.shape != (3, 3):
        return None
    count, rotation, shift, mask = cv2.recoverPose(essential, a_px, b_px, K, mask=mask)
    good = mask.ravel() > 0
    if count < 50:
        return None
    shift = shift.ravel()
    inverse = np.linalg.inv(K)
    a = np.column_stack([a_px, np.ones(len(a_px))]) @ inverse.T
    b = np.column_stack([b_px, np.ones(len(b_px))]) @ inverse.T
    side = np.linalg.svd(shift[None])[2][1:]     # Two directions at right angles to the shift

    def unpack(p):
        moved = shift + p[3:] @ side
        return cv2.Rodrigues(p[:3])[0] @ rotation, moved / np.linalg.norm(moved)

    fit = least_squares(lambda p: _sampson(*unpack(p), a[good], b[good]) * K[0, 0], np.zeros(5),
                        loss="soft_l1", f_scale=0.5)
    rotation, shift = unpack(fit.x)
    return rotation, shift, good & (np.abs(_sampson(rotation, shift, a, b)) * K[0, 0] < 1.5)


def triangulate(a_px, b_px, K, rotation, shift):
    first = K @ np.eye(3, 4)
    second = K @ np.column_stack([rotation, shift])
    points = cv2.triangulatePoints(first, second, a_px.T, b_px.T)
    return (points[:3] / points[3]).T


def road_and_scale(a_px, b_px, K, rotation, shift, camera_height):
    """Road plane in metres and the length of the shift, or None if no road is found."""
    points = triangulate(a_px, b_px, K, rotation, shift)
    ahead = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
    # Road in front of the car: well below the camera and not far to the side.
    ahead &= (points[:, 1] > 0.12 * points[:, 2]) & (np.abs(points[:, 0]) < 1.4 * points[:, 1])
    road = points[ahead]
    if len(road) < MIN_ROAD_POINTS:
        return None
    unit = np.median(road[:, 1])                 # About one camera height
    plane, flat = fit_plane(road / unit, tolerance=0.02, tries=500)
    if plane is None or flat.sum() < MIN_ROAD_POINTS or -plane.normal[1] < 0.8:
        return None
    return Plane(plane.normal, camera_height), camera_height / (plane.height * unit)


# ---------------------------------------------------------------- height search

def road_point(pixel, K, plane):
    """Where a pixel's line of sight meets the road, or None above the horizon."""
    ray = np.linalg.solve(K, np.array([pixel[0], pixel[1], 1.0]))
    drop = ray @ plane.normal
    return None if drop >= -1e-6 else -plane.height / drop * ray


class RoadGrid:
    """A flat grid on a road plane, around a pothole box."""

    def __init__(self, box, K, plane):
        x0, y0, x1, y1 = box
        corners = [road_point(p, K, plane) for p in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
        if any(c is None for c in corners):
            raise ValueError("the box reaches above the horizon")
        across = np.array([c @ plane.right for c in corners])
        along = np.array([c @ plane.forward for c in corners])
        middle = (along[0] + along[2]) / 2
        # The box edges are lines of sight, so the road under them fans out. Use its middle width.
        left, right = across[[0, 2]].mean(), across[[1, 3]].mean()
        near, far = along[2], along[0]
        pad_x, pad_z = max(0.5 * (right - left), 0.25), max(0.5 * (far - near), 0.3)
        pad_x, pad_z = min(pad_x, 0.6), min(pad_z, 0.7)
        if far - near > 4 or right - left > 4:
            raise ValueError("the box covers too much road")
        self.plane, self.distance = plane, middle
        self.u = np.arange(left - pad_x, right + pad_x, GRID_M)
        self.w = np.arange(near - pad_z, far + pad_z, GRID_M)
        uu, ww = np.meshgrid(self.u, self.w)
        self.inside = (uu >= left) & (uu <= right) & (ww >= near) & (ww <= far)
        self.points = (uu[..., None] * plane.right + ww[..., None] * plane.forward
                       - plane.height * plane.normal)

    def lowered(self, below):
        """Grid points moved `below` metres into the road."""
        return self.points - np.asarray(below)[..., None] * self.plane.normal


def _look_up(view, points, K):
    """Photo brightness at 3D points given in the reference camera frame."""
    moved = points @ view.rotation.T + view.shift
    z = moved[..., 2]
    u = (K[0, 0] * moved[..., 0] / z + K[0, 2]).astype(np.float32)
    v = (K[1, 1] * moved[..., 1] / z + K[1, 2]).astype(np.float32)
    seen = (z > 0.5) & (u > 1) & (v > 1) & (u < view.image.shape[1] - 2) & (v < view.image.shape[0] - 2)
    return cv2.remap(view.image, u, v, cv2.INTER_LINEAR).astype(np.float32), seen


def _agreement(a, b, window):
    """Correlation of the patch around every grid spot (zero mean, unit variance)."""
    def mean(x):
        return cv2.blur(x, window)
    ma, mb = mean(a), mean(b)
    va, vb = mean(a * a) - ma * ma, mean(b * b) - mb * mb
    return (mean(a * b) - ma * mb) / np.sqrt(np.maximum(va, 1.0) * np.maximum(vb, 1.0))


def sweep(reference, others, K, grid, limits, step=STEP_M):
    """
    Depth below the grid's plane at every spot, and how well the photos agree there.

    Every height is tried, and the best one is refined with a parabola.
    """
    heights = np.arange(limits[0], limits[1] + step / 2, step)
    window = tuple(int(round(w / GRID_M)) for w in WINDOW_M)
    base = View(reference, np.eye(3), np.zeros(3))
    scores = np.full((len(heights), *grid.inside.shape), -1.0, dtype=np.float32)
    for i, height in enumerate(heights):
        points = grid.lowered(np.full(grid.inside.shape, height))
        a, seen_a = _look_up(base, points, K)
        total, count = np.zeros(a.shape, np.float32), np.zeros(a.shape, np.float32)
        for view in others:
            b, seen_b = _look_up(view, points, K)
            seen = seen_a & seen_b
            total += np.where(seen, _agreement(a, b, window), 0)
            count += seen
        scores[i] = np.where(count > 0, total / np.maximum(count, 1), -1)

    best = scores.argmax(axis=0)
    middle = np.clip(best, 1, len(heights) - 2)
    rows, cols = np.indices(best.shape)
    low, top, high = (scores[middle + k, rows, cols] for k in (-1, 0, 1))
    bend = low - 2 * top + high
    offset = np.where(bend < -1e-6, 0.5 * (low - high) / np.minimum(bend, -1e-6), 0)
    below = heights[middle] + np.clip(offset, -1, 1) * step
    at_edge = (best == 0) | (best == len(heights) - 1)
    agreement = np.where(at_edge, -1, scores.max(axis=0))
    return below, agreement


def shift_per_cm(distance, moved, camera_height, focal):
    """Pixels by which 1 cm of depth moves a point between two photos."""
    near, far = min(distance, distance - moved), max(distance, distance - moved)
    if near <= 1.0:
        return 0.0
    apparent = far * camera_height / (camera_height + 0.01)
    return float(abs(focal * (camera_height + 0.01) / near - focal * camera_height / (apparent - (far - near))))


def measure_dip(below, agreement, grid):
    """Size of the dip inside the box, against the flat road around it."""
    good = agreement >= MIN_AGREEMENT
    matched = float(good[grid.inside].mean())
    if matched < MIN_MATCHED_SHARE:
        return None, "photos do not match well enough"
    smooth = ndimage.median_filter(below, size=5)
    around = good & ~grid.inside
    if around.sum() < 500:
        return None, "road around it is not matched"
    uu, ww = np.meshgrid(grid.u, grid.w)
    points = np.column_stack([uu.ravel(), ww.ravel(), -smooth.ravel()])
    ring = points[around.ravel()]
    plane, flat = fit_plane(ring - ring.mean(axis=0), tolerance=0.015)
    if plane is None or flat.mean() < 0.6:
        return None, "road around it is not flat"
    normal = plane.normal * np.sign(plane.normal[2])
    offset = -(ring[flat] @ normal).mean()
    depth = -(points @ normal + offset).reshape(below.shape)
    noise = float(depth[around][flat].std())

    low = grid.inside & good & (depth > max(EDGE_DEPTH_M, 2 * noise))
    low = ndimage.binary_opening(low, np.ones((3, 3)))
    labels, found = ndimage.label(low, np.ones((3, 3)))
    if found == 0:
        return Dip(0.0, 0.0, 0.0, matched, noise, np.where(good, depth, np.nan)), "no dip seen"
    volumes = ndimage.sum(depth, labels, range(1, found + 1))
    part = labels == int(np.argmax(volumes)) + 1
    rows, cols = np.where(part)
    return Dip(
        depth_m=float(np.percentile(depth[part], 98)),
        width_m=float((np.ptp(cols) + 1) * GRID_M),
        length_m=float((np.ptp(rows) + 1) * GRID_M),
        matched_share=matched, road_noise_m=noise,
        below=np.where(good, depth, np.nan),
    ), "ok"


def measure_pothole(reference, others, K, box, road):
    """
    Depth of the pothole in `box`, a pixel box (x0, y0, x1, y1) in the reference photo.

    others: list of View. road: Plane of the road in the reference camera frame.
    Returns (Dip or None, reason).
    """
    try:
        grid = RoadGrid(box, K, road)
    except ValueError as error:
        return None, str(error)
    if not REFERENCE_M[0] <= grid.distance <= REFERENCE_M[1]:
        return None, "too near or too far"
    useful = []
    for view in others:
        centre = -view.rotation.T @ view.shift
        moved = float(centre @ road.forward)
        left = grid.distance - moved
        if left > 1.5 and 1 / MAX_ZOOM <= left / grid.distance <= MAX_ZOOM \
                and shift_per_cm(grid.distance, moved, road.height, K[1, 1]) >= MIN_SHIFT_PX_PER_CM:
            useful.append(view)
    if not useful:
        return None, "no second photo from a different enough distance"

    # The road is not one flat plane, so find the flat part around the pothole first.
    below, agreement = sweep(reference, useful, K, grid, FIRST_SWEEP_M, step=0.008)
    sure = (agreement >= MIN_AGREEMENT) & ~grid.inside
    if sure.sum() < 500:
        return None, "road around it is not matched"
    local, _ = fit_plane(grid.lowered(below)[sure], tolerance=0.015)
    if local is None or local.normal @ road.normal < 0.98:
        return None, "road around it is not flat"
    try:
        grid = RoadGrid(box, K, local)
    except ValueError as error:
        return None, str(error)
    return measure_dip(*sweep(reference, useful, K, grid, SWEEP_M), grid)
