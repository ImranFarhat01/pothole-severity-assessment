"""
Pothole depth from several photos taken while the car drives towards it.

Nothing is trained and no laser is used. The inputs are ordinary photos with a
known lens, the camera's height above the road (one number per car, which a tape
measure can give) and a box around the pothole in one photo.

    1. Match features between the photos to find how the camera moved.
    2. Fit the road plane to the matched road points. The camera height gives the scale.
    3. Line up the flat road around the pothole exactly in all photos.
    4. Try many heights at each spot of road, and keep the height at which the photos agree.
       Neighbouring spots are asked to agree too, so lone wrong matches lose.
    5. Measure the dip against the flat road around it.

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
from scipy.spatial import cKDTree

from laser_measure import CELL_M, EDGE_DEPTH_M, Plane, fit_plane

GRID_M = 0.01               # Spacing of the road grid
WINDOW_M = (0.11, 0.13)     # Patch compared between photos: across, along the road
STEP_M = 0.004              # Spacing of the heights that are tried
SWEEP_M = (-0.05, 0.12)     # Below the local road plane is positive
SMALL_STEP_COST, JUMP_COST = 0.03, 0.5     # See _smooth_choice
MIN_AGREEMENT = 0.6         # Correlation between photos for a spot to count
CORE_TRIM = 0.12            # Share of the box left out on each side when looking for the deepest part
MIN_MATCHED_SHARE = 0.5     # Of the spots in the box
MIN_SHIFT_PX_PER_CM = 0.5   # Smallest useful shift between photos for 1 cm of depth
REFERENCE_M = (3.5, 10.0)   # How far ahead the pothole is in the photo that is measured
MAX_ZOOM = 2.0              # Largest difference in distance between two photos
MIN_PHOTOS = 2              # With only one other photo, a wrong match cannot be noticed
MAX_PHOTOS = 6              # Other photos compared with the measured one
MIN_ROAD_POINTS = 60
MIN_AROUND = 500            # Road grid spots needed around the hole
MIN_ALIGNMENT = 0.3         # Share of road tiles around the hole that move as one plane
# Version 3 only, chosen on the seven old CARD roads and RSRD
OTHER_WINDOWS_M = ((0.07, 0.09), (0.17, 0.21))
MAX_PATCH_SPREAD_M = 0.018  # Largest difference in depth between the patch sizes
MIN_DEEP_PART = 0.05        # Smallest deep part, as a share of the pothole box
DEEP_SHARE = 0.7            # Deep part: deeper than this share of the depth
STILL_PX = 1.5              # Things that move less than this between photos belong to the car


@dataclass
class View:
    """A photo and the rigid move from the reference camera to this one."""
    image: np.ndarray
    rotation: np.ndarray
    shift: np.ndarray       # Metres
    correction: np.ndarray | None = None    # Pixel homography that lines up the road around the hole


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


def match_photos(first, second):
    """Matched pixel positions from both feature sets, without the car's own bonnet and the windscreen."""
    pairs = [match_features(a, b) for a, b in zip(first, second)]
    a, b = (np.vstack([p[i] for p in pairs]) for i in (0, 1))
    moved = np.linalg.norm(a - b, axis=1) > STILL_PX
    return a[moved], b[moved]


def match_road(first, second, K, rotation, shift, plane, reach_px=14.0):
    """
    Match road features close to where a rough camera motion says they should be.

    Asphalt looks alike everywhere, so without this few matches survive over long gaps.
    """
    (a, da), (b, db) = first[1], second[1]
    if da is None or db is None:
        return np.empty((0, 2)), np.empty((0, 2))
    # Points on the plane move by this homography.
    move = K @ (rotation - np.outer(shift, plane.normal) / plane.height) @ np.linalg.inv(K)
    there = np.column_stack([a, np.ones(len(a))]) @ move.T
    there = there[:, :2] / there[:, 2:]
    tree = cKDTree(b)
    kept = []
    for i, near in enumerate(tree.query_ball_point(there, reach_px)):
        if not near:
            continue
        distance = np.linalg.norm(db[near] - da[i], axis=1)
        order = np.argsort(distance)
        if distance[order[0]] < 320 and (len(near) == 1 or distance[order[0]] < 0.85 * distance[order[1]]):
            kept.append((i, near[order[0]]))
    if not kept:
        return np.empty((0, 2)), np.empty((0, 2))
    kept = np.array(kept)
    return a[kept[:, 0]], b[kept[:, 1]]


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _sampson(rotation, shift, a, b):
    """Distance of each match from the camera motion, in units of the focal length."""
    essential = _skew(shift) @ rotation
    ea, eb = a @ essential.T, b @ essential
    return (b * ea).sum(axis=1) / np.sqrt(ea[:, 0] ** 2 + ea[:, 1] ** 2 + eb[:, 0] ** 2 + eb[:, 1] ** 2)


def _rays(pixels, K):
    return np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(K).T


def refine_motion(a_px, b_px, K, rotation, shift):
    """Least squares fit of the motion to the matches. Returns rotation, unit shift and the good matches."""
    a, b = _rays(a_px, K), _rays(b_px, K)
    shift = shift / np.linalg.norm(shift)
    side = np.linalg.svd(shift[None])[2][1:]     # Two directions at right angles to the shift

    def unpack(p):
        moved = shift + p[3:] @ side
        return cv2.Rodrigues(p[:3])[0] @ rotation, moved / np.linalg.norm(moved)

    fit = least_squares(lambda p: _sampson(*unpack(p), a, b) * K[0, 0], np.zeros(5), loss="soft_l1", f_scale=0.5)
    rotation, shift = unpack(fit.x)
    return rotation, shift, np.abs(_sampson(rotation, shift, a, b)) * K[0, 0] < 1.5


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
    rotation, shift, _ = refine_motion(a_px[good], b_px[good], K, rotation, shift.ravel())
    near = np.abs(_sampson(rotation, shift, _rays(a_px, K), _rays(b_px, K))) * K[0, 0] < 1.5
    return rotation, shift, good & near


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


def _guided_motion(first, second, K, camera_height, rotation, direction):
    """
    Motion over a longer gap, where few road features match on their own.

    The direction is roughly known and a car moves along the road, so only the length
    is missing. Each length is tried, and the one that explains most road features wins.
    """
    up = np.array([0.0, -1.0, 0.0])
    up = up - (up @ direction) * direction
    plane = Plane(up / np.linalg.norm(up), camera_height)
    lengths = np.geomspace(0.8, 6.0, 60)
    tries = [match_road(first, second, K, rotation, direction * d, plane) for d in lengths]
    counts = np.array([len(t[0]) for t in tries])
    best = int(counts.argmax())
    if counts[best] < MIN_ROAD_POINTS or counts[best] < 1.5 * np.median(counts):
        return None
    a, b = match_photos(first, second)
    a, b = np.vstack([a, tries[best][0]]), np.vstack([b, tries[best][1]])
    near = np.abs(_sampson(rotation, direction, _rays(a, K), _rays(b, K))) * K[0, 0] < 15
    a, b = a[near], b[near]
    motion = camera_motion(a, b, K)
    if motion is None:
        return None
    rotation, shift, good = motion
    found = road_and_scale(a[good], b[good], K, rotation, shift, camera_height)
    if found is None or not 0.8 < found[1] / lengths[best] < 1.25 or shift[2] * np.sign(direction[2]) < 0.9:
        return None
    return rotation, shift * found[1], found[0], int(good.sum())


def neighbour_motion(first, second, K, camera_height, usual_direction=None):
    """
    Motion between two photos taken shortly after each other.

    first, second: from find_features. usual_direction: unit shift seen between other
    photos of the same drive, used when these two have too little in common.
    Returns (rotation, shift in metres, road plane, number of matches), or None.
    """
    a, b = match_photos(first, second)
    motion = camera_motion(a, b, K)
    if motion is not None and abs(motion[1][2]) > 0.9:       # A car moves along its own direction
        rotation, shift, good = motion
        found = road_and_scale(a[good], b[good], K, rotation, shift, camera_height)
        if found is not None:
            return rotation, shift * found[1], found[0], int(good.sum())
        return _guided_motion(first, second, K, camera_height, rotation, shift)
    if usual_direction is not None:
        return _guided_motion(first, second, K, camera_height, np.eye(3), usual_direction)
    return None


def join_motions(first, second):
    """Motion of two steps after each other, each (rotation, shift in metres)."""
    return second[0] @ first[0], second[0] @ first[1] + second[1]


def reverse_motion(motion):
    return motion[0].T, -motion[0].T @ motion[1]


class Drive:
    """
    Photos in the order they were taken, and how the camera moved between them.

    images: 8-bit grey photos without lens distortion. linked[i] is False when photos
    i and i + 1 do not belong together, for example after a stop in the recording.
    """

    def __init__(self, images, K, camera_height, linked=None):
        self.images, self.K, self.camera_height = images, K, camera_height
        linked = [True] * (len(images) - 1) if linked is None else linked
        self.steps = [None] * max(len(images) - 1, 0)
        cv2.setRNGSeed(0)       # Same photos, same answer
        kept = {}

        def features(i):
            if i not in kept:
                kept[i] = find_features(images[i], K, camera_height)
            return kept[i]

        for i, follows in enumerate(linked):
            if follows:
                self.steps[i] = neighbour_motion(features(i), features(i + 1), K, camera_height)
            kept.pop(i, None)
        shifts = [s[1] / np.linalg.norm(s[1]) for s in self.steps if s]
        if not shifts:
            return
        usual = np.median(shifts, axis=0)
        usual /= np.linalg.norm(usual)
        for i, follows in enumerate(linked):
            if follows and self.steps[i] is None:
                self.steps[i] = neighbour_motion(features(i), features(i + 1), K, camera_height, usual)
            kept.pop(i, None)

    def around(self, index, reach_m=6.0):
        """The other photos within reach as seen from photo `index`, and the road plane there."""
        views = []
        for direction in (1, -1):
            motion, i = (np.eye(3), np.zeros(3)), index
            while 0 <= i + direction < len(self.images):
                step = self.steps[i if direction == 1 else i - 1]
                if step is None:
                    break
                motion = join_motions(motion, step[:2] if direction == 1 else reverse_motion(step[:2]))
                i += direction
                if np.linalg.norm(motion[1]) > reach_m:
                    break
                views.append(View(self.images[i], *motion))
        planes = []
        if index < len(self.steps) and self.steps[index]:
            planes.append((self.steps[index][3], self.steps[index][2]))
        if index > 0 and self.steps[index - 1]:
            rotation, _, plane, matches = self.steps[index - 1]
            planes.append((matches, Plane(rotation @ plane.normal, self.camera_height)))
        return views, max(planes, key=lambda p: p[0])[1] if planes else None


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


def _pixels(view, points, K):
    """Where 3D points of the reference camera frame appear in a photo."""
    moved = points @ view.rotation.T + view.shift
    z = moved[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * moved[..., 0] / z + K[0, 2]
        v = K[1, 1] * moved[..., 1] / z + K[1, 2]
    return np.where(z > 0.5, u, -1).astype(np.float32), np.where(z > 0.5, v, -1).astype(np.float32)


def _look_up(view, points, K):
    """Photo brightness at 3D points given in the reference camera frame."""
    u, v = _pixels(view, points, K)
    if view.correction is not None:
        spots = cv2.perspectiveTransform(np.stack([u, v], -1).reshape(-1, 1, 2), view.correction)
        u, v = (spots[..., i].reshape(points.shape[:2]).astype(np.float32) for i in (0, 1))
    seen = (u > 1) & (v > 1) & (u < view.image.shape[1] - 2) & (v < view.image.shape[0] - 2)
    return cv2.remap(view.image, u, v, cv2.INTER_LINEAR).astype(np.float32), seen


def _peak(low, top, high):
    """Offset of a parabola's top from the middle of three values."""
    bend = low - 2 * top + high
    return float(np.clip(0.5 * (low - high) / bend, -0.5, 0.5)) if bend < -1e-9 else 0.0


def align_road(reference, view, K, grid):
    """
    Line up the flat road around the pothole in another photo with the reference photo.

    Camera motion is good to a few pixels, but 1 cm of depth moves a point by about one.
    After this step only what lies above or below the surrounding road still shifts.
    Returns the corrected view and the share of road tiles that agree, or None.
    """
    a, seen_a = _look_up(View(reference, np.eye(3), np.zeros(3)), grid.points, K)
    b, seen_b = _look_up(view, grid.points, K)
    around = seen_a & seen_b & ~grid.inside
    if around.sum() < MIN_AROUND:
        return None
    a, b = (cv2.GaussianBlur(x, (0, 0), 1.0) - cv2.GaussianBlur(x, (0, 0), 12) for x in (a, b))

    # Find each tile of road in the other photo, then keep the largest group that moves as one plane.
    # The bonnet, shadows and other dips move differently and drop out.
    tile, reach_u, reach_w = 24, 12, 24
    ready = np.pad(b, ((reach_w, reach_w), (reach_u, reach_u)))
    spots, found = [], []
    for row in range(0, a.shape[0] - tile, tile // 3):
        for col in range(0, a.shape[1] - tile, tile // 3):
            part = slice(row, row + tile), slice(col, col + tile)
            if around[part].mean() < 0.9 or a[part].std() < 0.5:
                continue
            area = ready[row:row + tile + 2 * reach_w, col:col + tile + 2 * reach_u]
            score = cv2.matchTemplate(area, a[part], cv2.TM_CCOEFF_NORMED)
            r, c = np.unravel_index(score.argmax(), score.shape)
            if score[r, c] < 0.6 or r in (0, 2 * reach_w) or c in (0, 2 * reach_u):
                continue
            r = r + _peak(score[r - 1, c], score[r, c], score[r + 1, c])
            c = c + _peak(score[int(r), c - 1], score[int(r), c], score[int(r), c + 1])
            middle = (tile - 1) / 2
            spots.append((col + middle, row + middle))
            found.append((col + middle + c - reach_u, row + middle + r - reach_w))
    if len(spots) < 12:
        return None
    spots, found = np.float32(spots), np.float32(found)
    cv2.setRNGSeed(0)
    affine, good = cv2.estimateAffine2D(spots, found, method=cv2.RANSAC, ransacReprojThreshold=2.0,
                                        maxIters=5000, confidence=0.999)
    if affine is None or good.sum() < 12:
        return None
    good = good.ravel() > 0
    # A second, finer fit allows for perspective.
    warp, good = cv2.findHomography(spots[good], found[good], cv2.RANSAC, 1.0)
    if warp is None or good.sum() < 12:
        return None
    match = float(good.sum() / len(spots))
    if match < MIN_ALIGNMENT:
        return None

    # Turn the warp on the road grid into one on the photo's pixels.
    rows, cols = a.shape
    corner = np.float32([[0, 0], [cols - 1, 0], [cols - 1, rows - 1], [0, rows - 1]])
    moved = cv2.perspectiveTransform(corner[:, None], warp)[:, 0]

    def photo_pixels(grid_spots):
        across = grid.u[0] + grid_spots[:, 0] * GRID_M
        along = grid.w[0] + grid_spots[:, 1] * GRID_M
        points = (across[:, None] * grid.plane.right + along[:, None] * grid.plane.forward
                  - grid.plane.height * grid.plane.normal)
        return np.stack(_pixels(view, points[None], K), -1)[0]

    correction = cv2.getPerspectiveTransform(photo_pixels(corner), photo_pixels(moved))
    return View(view.image, view.rotation, view.shift, correction), match


def _agreement(a, b, window):
    """Correlation of the patch around every grid spot (zero mean, unit variance)."""
    def mean(x):
        return cv2.blur(x, window)
    ma, mb = mean(a), mean(b)
    va, vb = mean(a * a) - ma * ma, mean(b * b) - mb * mb
    return (mean(a * b) - ma * mb) / np.sqrt(np.maximum(va, 1.0) * np.maximum(vb, 1.0))


def _smooth_choice(scores):
    """
    Semi-global matching: let neighbouring spots agree on a height.

    Plain asphalt often matches equally well at a wrong height. Along four directions, a
    small change of height between neighbours costs little and a jump costs more, so a
    lone wrong match loses, while a real edge with enough support stays.
    """
    count, rows, cols = scores.shape
    cost = 1 - np.clip(scores, 0, 1)
    total = np.zeros_like(cost)

    def pass_over(planes):
        """planes: heights x steps x spots. Adds up the costs along the steps."""
        out = np.empty_like(planes)
        out[:, 0] = planes[:, 0]
        for i in range(1, planes.shape[1]):
            last = out[:, i - 1]
            least = last.min(axis=0)
            near = np.minimum(np.pad(last[1:], ((0, 1), (0, 0)), constant_values=np.inf),
                              np.pad(last[:-1], ((1, 0), (0, 0)), constant_values=np.inf)) + SMALL_STEP_COST
            out[:, i] = planes[:, i] + np.minimum(np.minimum(last, near), least + JUMP_COST) - least
        return out

    for flip in (1, -1):
        total += pass_over(cost[:, ::flip])[:, ::flip]
        across = cost.transpose(0, 2, 1)[:, ::flip]
        total += pass_over(across)[:, ::flip].transpose(0, 2, 1)
    return -total


def sweep(reference, others, K, grid, limits, step=STEP_M, patch=WINDOW_M):
    """
    Depth below the grid's plane at every spot, and how well the photos agree there.

    Every height is tried, and the best one is refined with a parabola.
    """
    heights = np.arange(limits[0], limits[1] + step / 2, step)
    window = tuple(int(round(w / GRID_M)) for w in patch)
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

    scores_seen = scores
    scores = _smooth_choice(scores)
    best = scores.argmax(axis=0)
    middle = np.clip(best, 1, len(heights) - 2)
    rows, cols = np.indices(best.shape)
    low, top, high = (scores[middle + k, rows, cols] for k in (-1, 0, 1))
    bend = low - 2 * top + high
    offset = np.where(bend < -1e-6, 0.5 * (low - high) / np.minimum(bend, -1e-6), 0)
    below = heights[middle] + np.clip(offset, -1, 1) * step
    at_edge = (best == 0) | (best == len(heights) - 1)
    agreement = np.where(at_edge, -1, scores_seen[best, rows, cols])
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
    # The deepest part of a hole is not at the rim of its box, but wrong matches at a strong
    # edge next to the hole often are.
    rows, cols = np.where(grid.inside)
    trim_w, trim_u = (int(CORE_TRIM * (np.ptp(x) + 1)) for x in (rows, cols))
    core = np.zeros_like(low)
    core[rows.min() + trim_w:rows.max() + 1 - trim_w, cols.min() + trim_u:cols.max() + 1 - trim_u] = True
    cell = int(round(CELL_M / GRID_M))
    weight = cv2.blur((good & core).astype(np.float32), (cell, cell))
    mean = cv2.blur(np.where(good & core, depth, 0).astype(np.float32), (cell, cell)) / np.maximum(weight, 1e-6)
    volumes = ndimage.sum(np.where(core, depth, 0), labels, range(1, found + 1))
    part = labels == int(np.argmax(volumes)) + 1
    deep = part & core & (weight > 0.5)
    if deep.sum() < cell * cell:
        return Dip(0.0, 0.0, 0.0, matched, noise, np.where(good, depth, np.nan)), "no dip seen"
    rows, cols = np.where(part)
    return Dip(
        depth_m=float(np.percentile(mean[deep], 98)),
        width_m=float((np.ptp(cols) + 1) * GRID_M),
        length_m=float((np.ptp(rows) + 1) * GRID_M),
        matched_share=matched, road_noise_m=noise,
        below=np.where(good, depth, np.nan),
    ), "ok"


def pick_photos(grid, others, K):
    """The other photos in which a change of depth shows best, at most MAX_PHOTOS."""
    useful = []
    for view in others:
        centre = -view.rotation.T @ view.shift
        moved = float(centre @ grid.plane.forward)
        left = grid.distance - moved
        if left > 1.5 and 1 / MAX_ZOOM <= left / grid.distance <= MAX_ZOOM:
            useful.append((shift_per_cm(grid.distance, moved, grid.plane.height, K[1, 1]), view))
    useful = [u for u in useful if u[0] >= MIN_SHIFT_PX_PER_CM]
    return [u[1] for u in sorted(useful, key=lambda u: -u[0])[:MAX_PHOTOS]]


def line_up(reference, others, K, box, road):
    """(grid, photos lined up with the road around the pothole, "") or (None, None, reason)."""
    try:
        grid = RoadGrid(box, K, road)
    except ValueError as error:
        return None, None, str(error)
    if not REFERENCE_M[0] <= grid.distance <= REFERENCE_M[1]:
        return None, None, "too near or too far"
    useful = pick_photos(grid, others, K)
    if len(useful) < MIN_PHOTOS:
        return None, None, "too few photos from different enough distances"

    lined_up = [r[0] for r in (align_road(reference, view, K, grid) for view in useful) if r]
    if len(lined_up) < MIN_PHOTOS:
        return None, None, "road around it lines up in too few photos"
    return grid, lined_up, ""


def measure_pothole(reference, others, K, box, road):
    """
    Depth of the pothole in `box`, a pixel box (x0, y0, x1, y1) in the reference photo.

    others: list of View. road: Plane of the road in the reference camera frame.
    Returns (Dip or None, reason). A Dip of depth 0 means that the road was seen and is flat.
    """
    grid, lined_up, reason = line_up(reference, others, K, box, road)
    if grid is None:
        return None, reason
    return measure_dip(*sweep(reference, lined_up, K, grid, SWEEP_M), grid)


def measure_or_refuse(reference, others, K, box, road):
    """
    Version 3: the same depth as measure_pothole, but "not sure" when it looks unreliable.

    A real hole keeps its depth when the photos are compared in smaller or larger patches, and
    its deep part fills some of the box. A wrong match is usually a narrow spike that changes a lot.
    Takes and returns the same as measure_pothole.
    """
    grid, lined_up, reason = line_up(reference, others, K, box, road)
    if grid is None:
        return None, reason
    dip, reason = measure_dip(*sweep(reference, lined_up, K, grid, SWEEP_M), grid)
    if dip is None or dip.depth_m == 0:
        return dip, reason
    deep = grid.inside & (np.nan_to_num(dip.below, nan=-1) > DEEP_SHARE * dip.depth_m)
    if deep.sum() < MIN_DEEP_PART * grid.inside.sum():
        return None, "not sure: the deep part is too small"
    depths = [dip.depth_m]
    for patch in OTHER_WINDOWS_M:
        again, _ = measure_dip(*sweep(reference, lined_up, K, grid, SWEEP_M, patch=patch), grid)
        if again is not None:       # A patch size that matches too little says nothing either way
            depths.append(again.depth_m)
    if max(depths) - min(depths) > MAX_PATCH_SPREAD_M:
        return None, "not sure: the depth changes with the patch size"
    return dip, reason
