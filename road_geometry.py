"""
Flat-ground camera geometry shared by every pipeline in this repository.

A forward-facing camera at height H above a flat road sees a road point at
distance Z in the image row

    y = y_h + f_v * H / Z          so          Z = f_v * H / (y - y_h)

where y and the horizon y_h are fractions of the image HEIGHT and f_v is the
focal length as a fraction of the image HEIGHT. The horizontal field of view
gives the focal length as a fraction of the image WIDTH, f_n, so
f_v = f_n * image_width / image_height. The two are equal only for a square
image.

That form is for a camera that looks nearly level. When the downward tilt is
known, pass Camera(tilt_deg=...): the distance then follows the exact angle of
each image row below the horizon, and the horizon value is not used. On laser
scans from a camera tilted 19 degrees the exact form was off by 1.4% with a full
calibration. With hand-set values it was off by 2 to 7% when the tilt was right
to about a degree, and by 15% when the tilt was 3 degrees out.

The camera height, horizon and field of view are assumed values, not a
calibration of a particular camera. Sizes scale directly with camera height.

The depth returned here is a prior estimated from the box shape. On measured
potholes it was no better than guessing the usual depth, so treat it as rough
(see depth_validation/README.md).
"""

from dataclasses import dataclass

import numpy as np

H_CAM = 1.25          # Assumed camera height above the road (m)
Y_HORIZON = 0.45      # Assumed horizon row, as a fraction of image height
FOV_H_RAD = 1.2217    # Assumed horizontal field of view (70 degrees)
F_NORM = 0.5 / np.tan(FOV_H_RAD / 2.0)   # Focal length / image width, ~0.714

HORIZON_MARGIN = 0.02   # Rows closer to the horizon than this are unusable
MAX_RANGE_M = 15.0      # Beyond this, one pixel covers too much road

TIER_1_MAX_CM = 3.2
TIER_2_MAX_CM = 6.5


@dataclass(frozen=True)
class Camera:
    """Camera setup. The defaults are the assumed values above."""
    height_m: float = H_CAM
    horizon: float = Y_HORIZON     # Fraction of image height
    focal_norm: float = F_NORM     # Focal length / image width
    tilt_deg: float | None = None  # Downward tilt. When given, it replaces `horizon`

    def horizon_row(self, img_w, img_h):
        """Row of the horizon as a fraction of image height; negative when above the photo."""
        if self.tilt_deg is None:
            return self.horizon
        return 0.5 - vertical_focal(img_w, img_h, self) * np.tan(np.radians(self.tilt_deg))


DEFAULT_CAMERA = Camera()


@dataclass(frozen=True)
class BoxGeometry:
    distance_m: float      # Ground distance to the near edge of the box
    width_m: float
    length_m: float        # Along the road, near edge to far edge
    reliable: bool         # False when the far edge is at or beyond MAX_RANGE_M


def vertical_focal(img_w, img_h, camera=DEFAULT_CAMERA):
    """Focal length as a fraction of image height."""
    return camera.focal_norm * float(img_w) / float(img_h)


def ground_distance(y, img_w, img_h, camera=DEFAULT_CAMERA):
    """Distance in metres to the road at image row y (fraction of height)."""
    if y <= camera.horizon_row(img_w, img_h):
        return float("inf")
    if camera.tilt_deg is not None:
        below_centre = np.arctan((y - 0.5) / vertical_focal(img_w, img_h, camera))
        return camera.height_m / np.tan(np.radians(camera.tilt_deg) + below_centre)
    return vertical_focal(img_w, img_h, camera) * camera.height_m / (y - camera.horizon)


def box_geometry(norm_cy, norm_w, norm_h, img_w, img_h, camera=DEFAULT_CAMERA):
    """
    Size of a road patch from its normalised bounding box.

    Returns None when the bottom of the box is at or above the horizon, because
    such a box cannot lie on the road.
    """
    y_bottom = norm_cy + norm_h / 2.0
    y_top = norm_cy - norm_h / 2.0
    if y_bottom <= camera.horizon_row(img_w, img_h) + HORIZON_MARGIN:
        return None

    near = ground_distance(y_bottom, img_w, img_h, camera)
    far = ground_distance(y_top, img_w, img_h, camera)
    reliable = far < MAX_RANGE_M
    if not reliable:
        far = max(MAX_RANGE_M, near)

    # Width scales with the distance along the camera's own axis, not along the road.
    tilt = np.radians(camera.tilt_deg or 0.0)
    along_axis = near * np.cos(tilt) + camera.height_m * np.sin(tilt)
    width = norm_w * along_axis / camera.focal_norm
    return BoxGeometry(float(near), float(width), float(far - near), bool(reliable))


def ground_to_image(across_m, distance_m, img_w, img_h, camera=DEFAULT_CAMERA):
    """
    Where road points appear in the photo, as fractions of its width and height.

    across_m is measured to the right of the camera and distance_m along the road.
    This undoes ground_distance and the width in box_geometry.
    """
    if camera.tilt_deg is None:
        y = camera.horizon + vertical_focal(img_w, img_h, camera) * camera.height_m / distance_m
        along_axis = distance_m
    else:
        tilt = np.radians(camera.tilt_deg)
        below_centre = np.arctan(camera.height_m / distance_m) - tilt
        y = 0.5 + vertical_focal(img_w, img_h, camera) * np.tan(below_centre)
        along_axis = distance_m * np.cos(tilt) + camera.height_m * np.sin(tilt)
    return 0.5 + camera.focal_norm * across_m / along_axis, y


def depth_prior_cm(width_m, length_m):
    """Depth in cm estimated from width and slenderness. Not a measurement."""
    slenderness = width_m / max(length_m, 1e-6)
    depth = 3.2 * np.sqrt(width_m) * slenderness ** 0.2
    return float(np.clip(depth, 1.2, 12.0))


def severity_tier(depth_cm):
    if depth_cm < TIER_1_MAX_CM:
        return 1
    if depth_cm <= TIER_2_MAX_CM:
        return 2
    return 3
