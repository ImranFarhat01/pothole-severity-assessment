"""
Finds the potholes in a road video and counts each one once.

    detections run on about DETECT_FPS frames per second
    between them every box is carried along by the movement of the road under it
    a new detection that lands on a carried box is the same pothole

For each pothole the clearest view is kept, so size and the 3D view come from one good
photo. The other boxes are kept in `views`: a method that measures depth from several
views can use them later. Nothing here measures depth.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from road_geometry import DEFAULT_CAMERA, box_geometry

DETECT_FPS = 6           # A pothole is in clear view for about a second at 40 km/h
WORK_FPS = 30            # Faster recordings are thinned to this
MAX_SIDE = 1920          # Larger frames are shrunk: they need memory and add no accuracy to a 640 pixel detector
FLOW_WIDTH = 640         # The road's movement is followed on a frame this wide
SAME_BOX_IOU = 0.2       # Overlap that makes a detection the same pothole
FORGET_AFTER_S = 1.0     # Stop carrying a box that was not detected again for this long
MIN_VIEWS = 2            # Potholes detected in fewer frames are reported as uncertain
CLOSE_SHARE = 0.10       # A box this tall, as a share of the frame, counts as a close view
EDGE_SHARE = 0.01        # A box this close to the frame's edge is cut off


class VideoError(ValueError):
    """The video cannot be used. The message is written for the user."""


@dataclass
class View:
    time_s: float
    box: tuple            # x1, y1, x2, y2 in pixels of the saved photo
    confidence: float
    width_cm: float | None = None      # None when this view cannot be sized


@dataclass
class VideoPothole:
    views: list = field(default_factory=list)
    best: View | None = None
    photo: bytes = b""       # The frame of the best view, as a .jpg file

    @property
    def certain(self):
        return len(self.views) >= MIN_VIEWS

    @property
    def widths_cm(self):
        return [v.width_cm for v in self.views if v.width_cm is not None]


@dataclass
class _Track:
    pothole: VideoPothole
    box: np.ndarray          # Where the box should be now
    last_seen_s: float
    best_score: float = -1.0


def overlap(a, b):
    """Intersection over union of two boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def carry_box(box, before, after, scale):
    """Move and resize a box with the road surface between two grey frames, or None when it is lost."""
    x1, y1, x2, y2 = box * scale
    pad_x, pad_y = 0.3 * (x2 - x1) + 4, 0.3 * (y2 - y1) + 4      # The road beside it moves the same way
    left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    patch = before[top:int(y2 + pad_y), left:int(x2 + pad_x)]
    if min(patch.shape) < 8:
        return None
    start = cv2.goodFeaturesToTrack(patch, 60, 0.01, 3)
    if start is None or len(start) < 6:
        return None
    start = start + np.float32([left, top])
    end, found, _ = cv2.calcOpticalFlowPyrLK(before, after, start, None, winSize=(21, 21), maxLevel=4)
    ok = found.ravel() == 1
    if ok.sum() < 6:
        return None
    # The road moves differently near and far, so use a full affine change, checked for outliers.
    change, used = cv2.estimateAffine2D(start[ok], end[ok], ransacReprojThreshold=1.5)
    if change is None or used.sum() < 6:
        return None
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]) @ change[:, :2].T + change[:, 2]
    new = np.concatenate([corners.min(axis=0), corners.max(axis=0)]) / scale
    growth = (new[2:] - new[:2]) / (box[2:] - box[:2])
    if growth.min() < 0.6 or growth.max() > 1.7:                 # Not possible between two frames
        return None
    return new


def _view(time_s, box, confidence, shape, camera):
    height, width = shape[:2]
    x1, y1, x2, y2 = box
    size = box_geometry((y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height, width, height, camera)
    margin_x, margin_y = EDGE_SHARE * width, EDGE_SHARE * height
    whole = x1 > margin_x and y1 > margin_y and x2 < width - margin_x and y2 < height - margin_y
    sizeable = size is not None and size.reliable and whole
    return View(time_s, tuple(int(round(v)) for v in box), float(confidence), size.width_m * 100 if sizeable else None)


def find_potholes(path, detect, camera=DEFAULT_CAMERA, max_seconds=30.0, progress=None):
    """
    Potholes in the first `max_seconds` of a video, in order of appearance.

    `detect(frame)` returns a list of (box, confidence) for one BGR frame.
    `progress(share)` is called with a number from 0 to 1 while it works.
    """
    # Every decoding thread holds whole frames, which adds up for a 4K video
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if not video.isOpened():
            raise VideoError("This video could not be opened. Try saving it as an MP4 file.")
        fps = video.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 1000 else 30.0
        total = video.get(cv2.CAP_PROP_FRAME_COUNT)
        last_frame = int(max_seconds * fps)
        if total > 0:
            last_frame = min(last_frame, int(total))
        keep_every = max(1, round(fps / WORK_FPS))
        detect_every = max(1, round(fps / keep_every / DETECT_FPS)) * keep_every

        potholes, live, before, frames_read = [], [], None, 0
        for number in range(max(last_frame, 1)):
            if not video.grab():
                break
            if number % keep_every:
                continue
            ok, frame = video.retrieve()
            if not ok:
                break
            frames_read += 1
            shrink = MAX_SIDE / max(frame.shape[:2])
            if shrink < 1:
                frame = cv2.resize(frame, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
            time_s = number / fps
            scale = min(1.0, FLOW_WIDTH / frame.shape[1])
            grey = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
            live = _carry(live, before, grey, scale, time_s, frame.shape)
            before = grey
            if number % detect_every == 0:
                for track, box, confidence in _match(live, detect(frame)):
                    if track is None:
                        track = _Track(VideoPothole(), box, time_s)
                        potholes.append(track.pothole)
                        live.append(track)
                    _add_view(track, _view(time_s, box, confidence, frame.shape, camera), frame)
                if progress is not None:
                    progress(min(1.0, (number + 1) / max(last_frame, 1)))
        if frames_read == 0:
            raise VideoError("No picture could be read from this video. Try saving it as an MP4 file.")
        return potholes
    finally:
        video.release()


def _carry(live, before, grey, scale, time_s, shape):
    kept = []
    for track in live:
        box = carry_box(track.box, before, grey, scale)
        if box is None or time_s - track.last_seen_s > FORGET_AFTER_S:
            continue
        middle = (box[:2] + box[2:]) / 2
        if 0 <= middle[0] < shape[1] and 0 <= middle[1] < shape[0]:
            track.box = box
            kept.append(track)
    return kept


def _match(live, detections):
    """Pair detections with the potholes already being followed, best overlap first."""
    found = [(np.asarray(box, dtype=float), confidence) for box, confidence in detections]
    pairs = sorted(((overlap(track.box, box), i, j) for i, track in enumerate(live)
                    for j, (box, _) in enumerate(found)), reverse=True)
    track_of, taken = {}, set()
    for shared, i, j in pairs:
        if shared >= SAME_BOX_IOU and i not in taken and j not in track_of:
            track_of[j] = live[i]
            taken.add(i)
    return [(track_of.get(j), box, confidence) for j, (box, confidence) in enumerate(found)]


def _add_view(track, view, frame):
    """Record a detection, and keep its frame when it is the clearest one so far."""
    pothole = track.pothole
    pothole.views.append(view)
    track.box, track.last_seen_s = np.asarray(view.box, dtype=float), view.time_s
    # A view that can be sized comes first. Then a sure detection and a close one, where a
    # pixel of error in the box matters less.
    closeness = min(1.0, (view.box[3] - view.box[1]) / (CLOSE_SHARE * frame.shape[0]))
    score = (2.0 if view.width_cm is not None else 0.0) + view.confidence + 0.5 * closeness
    if score > track.best_score:
        track.best_score = score
        pothole.best = view
        pothole.photo = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
