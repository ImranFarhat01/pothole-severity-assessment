"""
Depth of one pothole that find_potholes() found in a road video.

The method is measure_or_refuse in depth_validation/video_depth.py, which was tested on
laser-measured roads. This file only prepares its input the way that test did:

    frames about STEP_M of driving apart, as grey photos of a camera that looks along the road
    up to MAX_VIEWS detections of the pothole, nearest to AIM_M ahead, each measured alone
    the answer is the median of those that did not say "not sure"

The camera height and the lens must be right: a height 10% too big gives a depth 10% too big.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent / "depth_validation"))
from laser_measure import EDGE_DEPTH_M
from pothole_3d import Surface, from_heights
from road_geometry import ground_distance
from video_depth import REFERENCE_M, Drive, RoadGrid, measure_or_refuse
from video_potholes import MAX_SIDE

AIM_M = 6.5              # Same as in the test
MAX_VIEWS = 5            # Same as in the test
STEP_M = 0.9             # Driving between two frames
USABLE_STEP_M = (0.5, 2.0)   # Steps outside this mean that the speed was guessed badly
REACH_M = (1.7, 14.0)    # Distances to the pothole at which a frame can help
USUAL_SPEED_MPS = 8.0    # First guess when the detections do not show the speed
LEVEL_UP_TO_DEG = 5.0    # The test's own camera looked about 4 degrees down
SURFACE_CELLS = 90       # Most grid cells along a side of the 3D view
DISAGREE_CM = 2.0

REASONS = {
    "camera motion or road not found": "the camera's movement could not be followed",
    "too few photos from different enough distances": "the car did not drive towards it for long enough",
    "too near or too far": f"it was never seen from {REFERENCE_M[0]:.0f} to {REFERENCE_M[1]:.0f} m away",
    "photos do not match well enough": "the frames are too blurred or too plain to compare",
    "road around it is not matched": "the road around it is too blurred or too plain to compare",
    "road around it lines up in too few photos": "the road around it does not line up between the frames",
    "road around it is not flat": "the road around it is not flat",
    "not sure: the deep part is too small": "only a tiny spot looked deep, which is usually a mistake",
    "not sure: the depth changes with the patch size": "the depth changed too much between two ways of measuring",
}


@dataclass
class VideoDepth:
    """depth_cm is None when there is no answer, and 0 when the road there looks flat."""
    depth_cm: float | None
    answers_cm: list            # One for each view that gave an answer
    views: int                  # Views that were tried
    reason: str = ""            # For the user, when there is no answer
    surface: Surface | None = None

    @property
    def views_disagree(self):
        return len(self.answers_cm) > 1 and np.ptp(self.answers_cm) > DISAGREE_CM


def usable_views(pothole, camera, shape):
    """[(distance, view)] of the detections from which depth can be measured, nearest to AIM_M first."""
    height, width = shape[:2]
    views = []
    for view in pothole.views:
        middle = (view.box[1] + view.box[3]) / 2 / height
        distance = ground_distance(middle, width, height, camera)
        if view.width_cm is not None and REFERENCE_M[0] <= distance <= REFERENCE_M[1]:
            views.append((distance, view))
    return sorted(views, key=lambda v: abs(v[0] - AIM_M))


def speed_from_views(views):
    """Speed in m/s from how the pothole comes closer, or the usual speed when that is unclear."""
    slopes = [(a[0] - b[0]) / (b[1].time_s - a[1].time_s) for i, a in enumerate(views) for b in views[i + 1:]
              if abs(b[1].time_s - a[1].time_s) > 0.1]
    speed = float(np.median(slopes)) if slopes else 0.0
    return speed if 1.0 <= speed <= 40.0 else USUAL_SPEED_MPS


def frames_to_use(views, speed, fps):
    """(frame numbers of the measured views, all frame numbers), about STEP_M of driving apart."""
    step = max(1.0, STEP_M / speed * fps)
    measured = []
    for _, view in views:
        number = round(view.time_s * fps)
        if len(measured) < MAX_VIEWS and all(abs(number - m) >= 0.6 * step for m in measured):
            measured.append(number)
    first = min(v.time_s * fps - (REACH_M[1] - d) / speed * fps for d, v in views)
    last = max(v.time_s * fps + (d - REACH_M[0]) / speed * fps for d, v in views)
    between = [round(n) for n in np.arange(min(measured) % step, last + 1, step) if n >= max(first, 0)]
    wanted = set(measured) | {n for n in between if all(abs(n - m) >= 0.6 * step for m in measured)}
    return measured, sorted(wanted)


def read_frames(path, numbers, in_colour):
    """{number: grey frame}, and the BGR frames of the numbers in `in_colour`. Read from the start, because jumping in a video can land on the wrong frame."""
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    wanted, grey, colour = set(numbers), {}, {}
    try:
        for number in range(max(wanted) + 1):
            if not video.grab():
                break
            if number in wanted:
                ok, frame = video.retrieve()
                if not ok:
                    continue
                shrink = MAX_SIDE / max(frame.shape[:2])
                if shrink < 1:
                    frame = cv2.resize(frame, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
                grey[number] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if number in in_colour:
                    colour[number] = frame
        return grey, colour
    finally:
        video.release()


def level_camera(shape, camera):
    """
    (K, warp, size) that turn a frame into the view of a camera that looks along the road.

    A photo can be turned like this exactly, without knowing any depth. Small tilts are left alone.
    """
    height, width = shape[:2]
    focal = camera.focal_norm * width
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    tilt = np.radians(camera.tilt_deg or 0.0)
    if abs(tilt) <= np.radians(LEVEL_UP_TO_DEG):
        return K, np.eye(3), (width, height)
    half = np.arctan(height / 2 / focal)
    top, bottom = np.tan(np.clip([tilt - half, tilt + half], -1.2, 1.3))
    level = K.copy()
    level[1, 2] = -focal * max(top, -height / focal)
    rows = int(min(level[1, 2] + focal * bottom, 1.6 * height))
    c, s = np.cos(tilt), np.sin(tilt)
    return level, level @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) @ np.linalg.inv(K), (width, rows)


def _surface(dip, frame, K, warp, box, plane, depth_cm):
    """The measured heights, smoothed, as a Surface with the colours of the frame."""
    grid = RoadGrid(box, K, plane)
    below = dip.below * 100
    hidden = np.isnan(below)
    nearest = ndimage.distance_transform_edt(hidden, return_distances=False, return_indices=True)
    # Lone wrong matches are taken out for the 3D view. The depth itself was worked out before this.
    below = cv2.blur(ndimage.median_filter(below[tuple(nearest)], 9).astype(np.float32), (7, 7))
    low = grid.inside & (below > max(EDGE_DEPTH_M, 2 * dip.road_noise_m) * 100)
    labels, count = ndimage.label(low)
    if count == 0:
        return None
    volumes = ndimage.sum(below, labels, range(1, count + 1))
    hole = labels == int(np.argmax(volumes)) + 1
    below = np.where(hole, below * depth_cm / below[hole].max(), below)     # Smoothing made it a little shallower

    seen = grid.points @ K.T
    seen = (seen[..., :2] / seen[..., 2:]).reshape(-1, 1, 2)
    seen = cv2.perspectiveTransform(seen, np.linalg.inv(warp)).reshape(*below.shape, 2).astype(np.float32)
    colour = cv2.remap(frame, seen[..., 0], seen[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    skip = int(np.ceil(max(below.shape) / SURFACE_CELLS))
    thin = np.s_[::skip, ::skip]
    return from_heights((grid.u[::skip] - grid.u.mean()) * 100, (grid.w[::skip] - grid.w[0]) * 100, -below[thin],
                        hole[thin], "video", depth_cm, cv2.cvtColor(colour, cv2.COLOR_BGR2RGB)[thin])


def measure_depth(path, pothole, camera, shape):
    """
    VideoDepth of one pothole. `shape` is the shape of the frames that its boxes belong to.

    The camera must have its real height, tilt and field of view.
    """
    views = usable_views(pothole, camera, shape)
    if not views:
        return VideoDepth(None, [], 0, REASONS["too near or too far"])
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    video.release()
    fps = fps if 1 <= fps <= 1000 else 30.0
    K, warp, size = level_camera(shape, camera)

    speed = speed_from_views(views)
    for attempt in range(2):
        measured, numbers = frames_to_use(views, speed, fps)
        frames, colour = read_frames(path, numbers, measured)
        numbers = [n for n in numbers if n in frames]
        turned = not np.array_equal(warp, np.eye(3))
        photos = [cv2.warpPerspective(frames[n], warp, size) if turned else frames[n] for n in numbers]
        drive = Drive(photos, K, camera.height_m)
        steps = [np.linalg.norm(s[1]) / ((b - a) / fps) for s, a, b in zip(drive.steps, numbers, numbers[1:]) if s]
        if not steps or USABLE_STEP_M[0] <= STEP_M * np.median(steps) / speed <= USABLE_STEP_M[1]:
            break
        speed = float(np.clip(np.median(steps), 0.5, 40.0))      # Take the frames again, at the right distance

    box_of = {round(v.time_s * fps): v.box for _, v in views}
    answers, reasons = [], []
    for number in measured:
        if number not in frames:
            continue
        around, plane = drive.around(numbers.index(number))
        if plane is None:
            reasons.append("camera motion or road not found")
            continue
        x0, y0, x1, y1 = box_of[number]
        corners = cv2.perspectiveTransform(np.float64([[[x0, y0]], [[x1, y0]], [[x0, y1]], [[x1, y1]]]), warp)[:, 0]
        box = (*corners.min(axis=0), *corners.max(axis=0))
        dip, reason = measure_or_refuse(photos[numbers.index(number)], around, K, box, plane)
        if dip is None:
            reasons.append(reason)
        else:
            answers.append((dip.depth_m * 100, dip, number, box, plane))
    if not answers:
        most = max(set(reasons), key=reasons.count) if reasons else "camera motion or road not found"
        return VideoDepth(None, [], len(measured), REASONS.get(most, most))
    depths = [a[0] for a in answers]
    depth = float(np.median(depths))
    result = VideoDepth(depth, depths, len(measured))
    if depth > 0:
        _, dip, number, box, plane = min((a for a in answers if a[0] > 0), key=lambda a: abs(a[0] - depth))
        result.surface = _surface(dip, colour[number], K, warp, box, plane, depth)
    return result
