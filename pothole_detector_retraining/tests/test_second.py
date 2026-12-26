import http.client
import io
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import second as S  # noqa: E402


def test_halves_cover_the_photo_and_boxes_come_back_in_place():
    w, h = 1920, 1080
    assert S.halves(w, h) == [0, 840] and S.halves(720, 720) is None
    box = (0, .5, .6, .1, .05)  # in the overlap, so both halves see all of it
    for x0 in S.halves(w, h):
        [(c, x, y, bw, bh)] = S.to_half([box], x0, w, h)
        back = S.from_half([[x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2]], x0, w, h)
        assert c == 0 and np.allclose(back, [[.45, .575, .55, .625]])


def test_box_mostly_outside_a_half_is_left_out():
    w, h = 1920, 1080
    edge = 1080 / 1920
    assert S.to_half([(1, edge + .03, .5, .1, .1)], 0, w, h) == []  # 20% visible
    [(c, x, _, bw, _)] = S.to_half([(1, edge, .5, .1, .1)], 0, w, h)  # 50% visible, cut at the edge
    assert c == 1 and x + bw / 2 == pytest.approx(1)


def test_rule_needs_a_clear_gain_without_a_loss_in_india():
    old = [{"RDD2022 India": .42, "Brazil": .10}, {"RDD2022 India": .42, "Brazil": .14}]
    assert S.verdict({"RDD2022 India": .42, "Brazil": .20}, old)[0]
    assert not S.verdict({"RDD2022 India": .42, "Brazil": .19}, old)[0]
    assert not S.verdict({"RDD2022 India": .38, "Brazil": .50}, old)[0]


def test_locked_list_is_sound():
    rows = S.rows()
    assert len({r["image"] for r in rows}) == len(rows) > 2000
    assert {r["zip"] for r in rows} == {"train", "val"}  # nothing from their test part
    parts = [{r["recording"] for r in rows if r["split"] == s} for s in ("train", "val")]
    assert all(parts) and not parts[0] & parts[1]
    boxes = [b for r in rows for b in r["boxes"]]
    assert {b[0] for b in boxes} == {0, 1} and all(0 <= v <= 1 for b in boxes for v in b[1:])


def test_first_round_stays_closed():
    import run
    assert "used_up()" in (ROOT / "run.py").read_text() and not set(S.MODELS) & set(run.MODELS)


def test_a_cut_connection_is_tried_again(tmp_path, monkeypatch):
    class Reply(io.BytesIO):
        status = 206

    class Cut(Reply):
        def read(self, *_):
            raise http.client.IncompleteRead(b"ph")

    replies = [Cut(), Reply(b"photo")]
    monkeypatch.setattr(S.urllib.request, "urlopen", lambda *a, **k: replies.pop(0))
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    S.fetch(dict(image="1", zip="train", start="0", size="5", crc=str(zlib.crc32(b"photo"))), tmp_path)
    assert (tmp_path / "1.jpg").read_bytes() == b"photo" and not replies
