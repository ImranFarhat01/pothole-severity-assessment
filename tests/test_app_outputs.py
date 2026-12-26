"""Runs the whole app on a sample photo, so it needs streamlit, torch and ultralytics."""

import json
from pathlib import Path

import numpy as np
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


def test_known_boxes_from_a_video_skip_the_detector(tmp_path):
    from unified_pothole_pipeline.scripts.unified_pipeline import UnifiedPotholePipeline

    pipeline = UnifiedPotholePipeline()
    pipeline.outputs_dir = pipeline.reports_dir = str(tmp_path)
    pipeline.yolo_model = None
    image = str(ROOT / "streamlit_app" / "samples" / "India_000100.jpg")
    result = pipeline.run_scene_inference(image, known_boxes=[((300, 500, 420, 560), 0.4)])
    entries = json.loads(Path(result["report_path"]).read_text())
    assert [e["bbox"] for e in entries] == [[300, 500, 420, 560]]
    assert entries[0]["confidence"] == 0.4


def test_video_upload_shows_each_pothole_once(monkeypatch):
    """A one-second drive past one hole, made from a painted road, with a stand-in detector."""
    import test_video_potholes as drive
    import tempfile

    app = testing.AppTest.from_file(str(ROOT / "streamlit_app" / "app.py"), default_timeout=180)
    app.run()
    video = next(r for r in app.radio if r.label == "CHOOSE INPUT METHOD")
    video.set_value("🎬 UPLOAD A ROAD VIDEO").run()
    assert not app.exception
    assert not app.session_state["potholes_data"]        # The sample photo's results are gone
    import unified_pipeline
    detector = drive.UnsteadyDetector(8.0, every=5, miss=0)
    monkeypatch.setattr(unified_pipeline.UnifiedPotholePipeline, "detect", lambda self, frame, conf: detector(frame))
    with tempfile.TemporaryDirectory() as folder:
        drive.make_video(Path(folder) / "drive.mp4", 8.0, 1.0)
        data = (Path(folder) / "drive.mp4").read_bytes()
    tilt = next(s for s in app.sidebar.slider if s.label.startswith("CAMERA TILT"))
    tilt.set_value(8).run()
    app.file_uploader[0].set_value(("drive.mp4", data, "video/mp4")).run()
    assert not app.exception
    found = app.session_state["video_potholes"]
    assert len(found) == len(detector.seen) >= 1
    assert "illustration, depth not measured" in everything_shown(app)
    assert app.session_state["potholes_data"][0]["bbox"] == list(found[0].best.box)

    # Depth is only measured with camera settings that the user stands behind.
    def button():
        return next((b for b in app.button if "MEASURE THE DEPTH" in b.label), None)

    assert button() is None
    next(c for c in app.sidebar.checkbox if c.label.startswith("THESE MATCH")).set_value(True).run()
    import measure_video
    import pothole_3d
    y, x = np.mgrid[0:40, 0:50] * 2.0
    inside = (x > 20) & (x < 70) & (y > 20) & (y < 60)
    hole = pothole_3d.from_heights(x[0], y[:, 0], np.where(inside, -4.4, 0.0), inside, "video")
    not_sure = measure_video.VideoDepth(None, [], 3, "the frames are too blurred")
    flat = measure_video.VideoDepth(0.0, [0.0], 2)
    measured = measure_video.VideoDepth(4.4, [3.1, 5.7], 3, surface=hole)
    for answer, expected in ((not_sure, "because the frames are too blurred"), (flat, "no dip was seen here"),
                             (measured, "`4.4 cm`, measured from the video")):
        app.session_state["video_depths"] = {}
        app.run()
        monkeypatch.setattr(measure_video, "measure_depth", lambda *args, answer=answer: answer)
        button().click().run()
        assert not app.exception
        text = everything_shown(app)
        assert expected in text
        # Without a measurement the drawn hole must stay marked as an illustration.
        assert ("illustration, depth not measured" in text) == (answer is not measured)
    assert "the views disagree, from 3.1 to 5.7 cm" in text
    assert "phone and dashcam videos have not been tested" in text
    assert "about 4.4 cm deep, measured from the video" in text and "severity is not given" in text


def test_text_stays_readable_in_a_browser_with_dark_mode():
    """Dark widget boxes under the app's black text made much of the app unreadable."""
    import re
    import tomllib

    theme = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())["theme"]
    assert theme["base"] == "light"

    def brightness(colour):
        parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        parts = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in parts]
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]

    def contrast(a, b):
        high, low = sorted((brightness(a), brightness(b)), reverse=True)
        return (high + 0.05) / (low + 0.05)

    for name in ("red", "yellow", "blue", "green"):
        assert contrast(theme[f"{name}TextColor"], theme[f"{name}BackgroundColor"]) > 7
    for background in (theme["backgroundColor"], theme["secondaryBackgroundColor"],
                       theme["codeBackgroundColor"], theme["sidebar"]["backgroundColor"]):
        assert contrast(theme["textColor"], background) > 7
    css = (ROOT / "streamlit_app" / "assets" / "skeuobrutalism.css").read_text()
    assert not re.search(r"(^|[,\s])(p|span|div)\s*(,[^{]*)?\{\s*color:[^}]*!important", css.split("[data-testid")[0])
