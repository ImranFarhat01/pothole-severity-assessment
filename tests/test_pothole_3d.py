from pathlib import Path

import cv2
import numpy as np
import pytest

from pothole_3d import from_heights, from_photo, load_measured
from road_geometry import Camera, box_geometry, ground_to_image

MEASURED = Path(__file__).resolve().parents[1] / "streamlit_app" / "assets" / "measured_potholes.json"
CAMERAS = [Camera(), Camera(1.4, tilt_deg=8.0)]
BOX = (300, 480, 420, 540)


def photo_of(box=BOX, size=720):
    image = np.full((size, size, 3), 150, np.uint8)
    mask = np.full((box[3] - box[1], box[2] - box[0]), 255, np.uint8)
    return image, mask


@pytest.mark.parametrize("camera", CAMERAS)
def test_ground_to_image_undoes_the_box_geometry(camera):
    w, h, x0, y0, x1, y1 = 1280, 720, 0.4, 0.70, 0.6, 0.85
    box = box_geometry((y0 + y1) / 2, x1 - x0, y1 - y0, w, h, camera)
    left, bottom = ground_to_image(-box.width_m / 2, box.distance_m, w, h, camera)
    right, _ = ground_to_image(box.width_m / 2, box.distance_m, w, h, camera)
    _, top = ground_to_image(0, box.distance_m + box.length_m, w, h, camera)
    assert (left, right, top, bottom) == pytest.approx((x0, x1, y0, y1))


@pytest.mark.parametrize("roughness", [0.0, 0.7])
@pytest.mark.parametrize("camera", CAMERAS)
def test_deepest_point_is_the_given_depth_and_road_is_flat(camera, roughness):
    image, mask = photo_of()
    image = cv2.randu(image, 0, 255)
    s = from_photo(image, BOX, mask, 4.0, camera=camera, roughness=roughness)
    assert s.z_cm.min() == pytest.approx(-4.0)
    assert np.all(s.z_cm[~s.inside] == 0) and np.all(s.z_cm <= 0)
    assert not s.depth_is_measured


def test_hole_is_to_scale():
    """A round hole painted on the road comes out round, although it looks flat in the photo."""
    camera, size = CAMERAS[1], 1440
    angle = np.linspace(0, 2 * np.pi, 200)
    x, y = ground_to_image(0.4 * np.cos(angle), 5 + 0.4 * np.sin(angle), size, size, camera)
    outline = np.column_stack([x, y]) * size
    whole = cv2.fillPoly(np.zeros((size, size), np.uint8), [np.round(outline).astype(np.int32)], 255)
    x1, y1, w, h = cv2.boundingRect(whole)
    s = from_photo(np.zeros((size, size, 3), np.uint8), (x1, y1, x1 + w, y1 + h),
                   whole[y1:y1 + h, x1:x1 + w], 3.0, camera=camera, grid=80)
    across = np.ptp(s.x_cm[s.inside.any(axis=0)])
    along = np.ptp(s.y_cm[s.inside.any(axis=1)])
    assert along == pytest.approx(80, abs=5) and across == pytest.approx(80, abs=5)


def test_outline_has_no_islands_and_is_not_cut_off():
    image, mask = photo_of()
    mask[20:35, 40:70] = 0
    s = from_photo(image, BOX, mask, 3.0, camera=CAMERAS[1])
    assert not s.inside[[0, -1]].any() and not s.inside[:, [0, -1]].any()
    row = s.inside[len(s.y_cm) // 2]
    assert np.diff(row.astype(int)).clip(0).sum() == 1       # One unbroken stretch


def test_length_is_marked_unknown_near_the_horizon():
    box = (300, 320, 400, 400)
    s = from_photo(*[photo_of(box)[0], box, photo_of(box)[1]], 2.0)
    assert not s.length_known


def test_box_above_the_horizon_has_no_surface():
    box = (300, 100, 400, 200)
    image, mask = photo_of(box)
    assert from_photo(image, box, mask, 2.0) is None


def test_volume_and_point_cloud():
    z = np.zeros((12, 12))
    z[1:11, 1:11] = -5.0                 # 10 x 10 cells of 2 cm, 5 cm deep: 2 litres
    s = from_heights(np.arange(12) * 2.0, np.arange(12) * 2.0, z, z < 0, "laser")
    assert s.volume_litres == pytest.approx(2.0) and s.depth_cm == 5.0
    lines = s.ply().splitlines()
    assert "comment measured by laser" in lines and "element vertex 144" in lines
    assert len(lines) == lines.index("end_header") + 1 + 144


def test_saved_laser_potholes_are_real_and_credited():
    credit, potholes = load_measured(MEASURED)
    assert "CC BY 4.0" in credit and potholes
    for facts, s in potholes:
        assert s.depth_is_measured and s.shape_is_measured
        assert facts["depth_cm"] >= 1.5 and facts["laser_cover"] >= 0.7
        assert -s.z_cm[s.inside].min() == pytest.approx(s.depth_cm, abs=1.5)
