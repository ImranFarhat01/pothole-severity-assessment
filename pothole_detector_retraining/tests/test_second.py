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


class Zenodo:
    """Answers range requests for one photo, but cuts each reply after a number of bytes."""

    def __init__(self, monkeypatch, photo, cut):
        self.photo, self.cut, self.asked = photo, cut, []
        monkeypatch.setattr(S.urllib.request, "urlopen", self.open)
        monkeypatch.setattr(S.time, "sleep", lambda s: None)

    def open(self, ask, timeout):
        first, last = (int(v) for v in ask.get_header("Range")[6:].split("-"))
        self.asked.append(first)
        body, cut = io.BytesIO(self.photo[first - 100:last - 99]), self.cut

        class Reply:
            status = 206
            __enter__ = lambda r: r
            __exit__ = lambda r, *_: None

            def read(r, n):
                if body.tell() + n > cut and len(body.getvalue()) > cut:
                    raise http.client.IncompleteRead(b"")
                return body.read(n)
        return Reply()


def photo_row(photo):
    return dict(image="1", zip="train", start="100", size=str(len(photo)), crc=str(zlib.crc32(photo)))


def test_a_cut_photo_continues_where_it_stopped(tmp_path, monkeypatch):
    photo = np.random.default_rng(0).bytes(1_200_000)
    server = Zenodo(monkeypatch, photo, cut=500_000)
    S.fetch(photo_row(photo), tmp_path)
    assert (tmp_path / "1.jpg").read_bytes() == photo
    assert len(server.asked) == 3 and server.asked == sorted(set(server.asked))


def test_a_dead_connection_or_wrong_photo_stops_without_a_file(tmp_path, monkeypatch):
    server = Zenodo(monkeypatch, b"x" * 90_000, cut=0)
    with pytest.raises(SystemExit):
        S.fetch(photo_row(server.photo), tmp_path)
    assert len(server.asked) == 8
    server.cut = 50_000  # so the wrong photo also arrives in parts
    with pytest.raises(SystemExit, match="checksum"):
        S.fetch({**photo_row(server.photo), "crc": "1"}, tmp_path)
    assert not list(tmp_path.iterdir())


def test_unclear_places_are_hidden_but_potholes_stay():
    img = np.full((100, 100, 3), 200, np.uint8)
    out = S.hide(img, [(0, .5, .5, .2, .2)], [(.5, .5, .4, .4)])
    assert (out[50, 50] == 200).all() and (out[35, 35] == 114).all() and (out[10, 10] == 200).all()
    assert (img == 200).all()


def test_indian_photos_are_listed_soundly():
    rows = S.rows(S.INDIA_LIST)
    assert len({r["image"] for r in rows}) == len(rows) == len({(r["source"], r["file"]) for r in rows})
    for r in rows:
        assert (len(r["boxes"]) > 0) == (r["source"] in ("RDD2022ES", "CMIRD", "DataCluster"))
        assert all(b[0] == 0 and all(0 <= v <= 1 for v in b[1:]) for b in r["boxes"])


def test_a_packed_photo_is_unpacked(tmp_path, monkeypatch):
    photo = b"road" * 5000
    squeeze = zlib.compressobj(wbits=-15)
    packed = squeeze.compress(photo) + squeeze.flush()
    Zenodo(monkeypatch, packed, cut=10 ** 9)
    S.fetch({**photo_row(packed), "crc": str(zlib.crc32(photo)), "packed": "1", "kaggle": "a/b"}, tmp_path)
    assert (tmp_path / "1.jpg").read_bytes() == photo
