import numpy as np
import pytest

from road_geometry import Camera, F_NORM, H_CAM, Y_HORIZON, box_geometry, depth_prior_cm, severity_tier


def project(x_m, z_m, img_w, img_h):
    """Project a road point to pixels with a pinhole camera, then normalise."""
    focal_px = F_NORM * img_w
    u = focal_px * x_m / z_m
    v = Y_HORIZON * img_h + focal_px * H_CAM / z_m
    return u / img_w, v / img_h


@pytest.mark.parametrize("img_w,img_h", [(720, 720), (1920, 1080), (1080, 1920)])
def test_known_patch_is_recovered_for_any_image_shape(img_w, img_h):
    near, width, length = 6.0, 0.8, 1.2
    left, bottom = project(-width / 2, near, img_w, img_h)
    right, _ = project(width / 2, near, img_w, img_h)
    _, top = project(0, near + length, img_w, img_h)

    g = box_geometry((top + bottom) / 2, right - left, bottom - top, img_w, img_h)

    assert g.distance_m == pytest.approx(near)
    assert g.width_m == pytest.approx(width)
    assert g.length_m == pytest.approx(length)
    assert g.reliable


def test_box_above_horizon_is_rejected():
    assert box_geometry(0.2, 0.1, 0.1, 720, 720) is None


def test_box_reaching_the_horizon_is_flagged():
    g = box_geometry(0.6, 0.3, 0.4, 720, 720)
    assert not g.reliable
    assert np.isfinite(g.length_m)


def test_tiers_follow_the_depth_prior():
    assert depth_prior_cm(1.0, 1.0) == pytest.approx(3.2)
    assert [severity_tier(d) for d in (3.1, 3.2, 6.5, 6.6)] == [1, 2, 2, 3]


@pytest.mark.parametrize("tilt", [-6, 0, 4, 19, 45])
def test_known_patch_is_recovered_by_a_tilted_camera(tilt):
    height, focal, img_w, img_h = 1.1, 1000.0, 960, 540
    a = np.radians(tilt)

    def pixel(right, forward):
        axis = forward * np.cos(a) + height * np.sin(a)
        down = height * np.cos(a) - forward * np.sin(a)
        return focal * right / axis / img_w + 0.5, focal * down / axis / img_h + 0.5

    near, far, width = 2.0 + 3 * (tilt < 45), 2.4 + 3 * (tilt < 45), 0.5
    (left, bottom), (right, _) = pixel(-width / 2, near), pixel(width / 2, near)
    top = pixel(0, far)[1]
    g = box_geometry((top + bottom) / 2, right - left, bottom - top, img_w, img_h,
                     Camera(height, focal_norm=focal / img_w, tilt_deg=tilt))
    assert (g.distance_m, g.width_m, g.length_m) == pytest.approx((near, width, far - near))


def test_tilt_moves_the_horizon_and_rejects_boxes_above_it():
    camera = Camera(1.25, tilt_deg=10)
    row = camera.horizon_row(720, 720)
    assert row == pytest.approx(0.5 - F_NORM * np.tan(np.radians(10)))
    assert box_geometry(row - 0.05, 0.1, 0.1, 720, 720, camera) is None
