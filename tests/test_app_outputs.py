"""Runs the whole app on a sample photo, so it needs streamlit, torch and ultralytics."""

import json
from pathlib import Path

import pytest

pytest.importorskip("ultralytics")
testing = pytest.importorskip("streamlit.testing.v1")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def page():
    app = testing.AppTest.from_file(str(ROOT / "streamlit_app" / "app.py"), default_timeout=180)
    app.run()
    assert not app.exception
    return app


def everything_shown(app):
    parts = [e.value for kind in (app.markdown, app.info, app.warning, app.caption) for e in kind]
    return " ".join(parts).lower()


def test_severity_is_not_given(page):
    text = everything_shown(page)
    for claim in ("tier 1", "tier 2", "tier 3", "minor routine", "moderate priority", "critical hazard"):
        assert claim not in text
    entries = [{k: v for k, v in p.items() if k != "artifacts"} for p in page.session_state["potholes_data"]]
    report = json.dumps(entries).lower()
    assert "tier" not in report and "severity" not in report


def test_3d_view_of_a_photo_is_marked_as_an_illustration(page):
    text = everything_shown(page)
    assert "illustration, depth not measured" in text
    assert "no better than guessing the usual depth" in text
    shape = page.session_state["potholes_data"][0]["illustration_3d"]
    assert shape["depth_measured"] is False and "not measured" in shape["depth_source"]


def test_real_potholes_are_shown_as_measured_with_credit(page):
    text = everything_shown(page)
    assert "measured by laser" in text
    assert "cc by 4.0" in text and "2605.05014" in text


def test_depth_measured_on_site_replaces_the_estimate(page):
    field = next(n for n in page.number_input if n.label.startswith("DEPTH MEASURED ON SITE"))
    field.set_value(7.5).run()
    assert not page.exception
    text = everything_shown(page)
    assert "`7.5 cm`, measured by you" in text
    assert "illustration, depth not measured" not in text
    field = next(n for n in page.number_input if n.label.startswith("DEPTH MEASURED ON SITE"))
    field.set_value(0.0).run()


def test_length_warning_is_shown(page):
    assert "length usually reads too long" in everything_shown(page)


def test_length_is_unknown_when_the_box_reaches_the_horizon(page):
    pothole = page.session_state["potholes_data"][0]
    assert not pothole["geometry_reliable"]
    assert f'{pothole["dimensions"]["length_cm"]:.0f}<span' not in everything_shown(page)


def test_no_advice_is_built_on_an_unmeasured_depth(page):
    text = everything_shown(page)
    for claim in ("speed ceiling", "blowout", "bags", "cold-mix", "joules", "binder"):
        assert claim not in text


def test_confidence_and_limits_are_visible(page):
    text = everything_shown(page)
    assert "detector confidence" in text
    assert "water can hide a deep hole" in text
    assert "drawn from the shock slider" in text


def test_weak_detection_is_flagged(page):
    potholes = json.loads(json.dumps(page.session_state["potholes_data"]))
    potholes[0]["confidence"] = 0.21
    page.session_state["potholes_data"] = potholes
    page.run()
    assert not page.exception
    assert any("only 0.21" in w.value for w in page.warning)


def test_camera_settings_change_the_sizes_and_must_be_confirmed(page):
    def width():
        return page.session_state["potholes_data"][0]["dimensions"]["width_cm"]

    page.session_state["last_analyzed_key"] = None
    page.run()
    assert "camera settings have not been confirmed" in everything_shown(page)
    before = width()
    page.sidebar.number_input[0].set_value(2.50).run()
    assert not page.exception
    assert width() == pytest.approx(2 * before, rel=0.01)
    page.sidebar.checkbox[1].check().run()
    assert "camera settings have not been confirmed" not in everything_shown(page)


def test_app_replaces_an_old_backend_left_in_memory(page, monkeypatch):
    """After an update, the server can run the new app.py with the old modules still loaded."""
    import sys
    from types import ModuleType

    old_geometry, old_pipeline = ModuleType("road_geometry"), ModuleType("unified_pipeline")
    old_geometry.H_CAM, old_geometry.FOV_H_RAD = 1.25, 1.22
    old_geometry.Camera = lambda height_m, focal_norm: None         # Knows no tilt
    old_pipeline.UnifiedPotholePipeline = lambda pipeline_root: None
    monkeypatch.setitem(sys.modules, "road_geometry", old_geometry)
    monkeypatch.setitem(sys.modules, "unified_pipeline", old_pipeline)
    app = testing.AppTest.from_file(str(ROOT / "streamlit_app" / "app.py"), default_timeout=180)
    app.run()
    assert not app.exception
    assert app.session_state["potholes_data"]
