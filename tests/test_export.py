from __future__ import annotations

import csv
import struct
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image

from slipstream.aero import runner
from slipstream.aero.runner import AeroResult, FlowPicture
from slipstream.aero.sweep import SweepPoint
from slipstream.export import files, report, stl
from slipstream.shapes import geometry, library
from slipstream.shapes.naca import naca4
from slipstream.shapes.scene import Setup
from slipstream.store.db import RunRecord
from slipstream.viz import photo
from slipstream.viz.canvas import Dots, Frame
from tests.test_aero import fake


@pytest.fixture(scope="module")
def flow() -> tuple[AeroResult, FlowPicture]:
    setup = Setup(nx=120, ny=60, reynolds=500)
    return runner.run_shape(library.teardrop(), setup, settle=200, steps=300)


@given(st.text(max_size=80))
def test_any_name_makes_a_safe_file(text: str) -> None:
    name = files.safe_name(text)
    assert name and len(name) <= 60
    assert all(c.isascii() and (c.isalnum() or c == "-") for c in name)


def test_exports_never_overwrite(tmp_path: Path) -> None:
    a = files.new_path("x", ".csv", tmp_path)
    a.write_text("a")
    assert files.new_path("x", ".csv", tmp_path) != a


def test_runs_csv(tmp_path: Path) -> None:
    records = [RunRecord("k", "=1+1", {"angle": 4, "ground": "none"}, fake(0.2, -0.3), "now")]
    rows = list(csv.DictReader(files.runs_csv(records, tmp_path / "r.csv").open()))
    assert rows[0]["design"] == "'=1+1"  # cannot run as a spreadsheet formula
    assert float(rows[0]["drag"]) == 0.2 and float(rows[0]["downforce"]) == 0.3


def test_sweep_and_history_csv(tmp_path: Path) -> None:
    points = [SweepPoint(a, fake(0.1, a / 10)) for a in (0, 5)]
    rows = list(csv.reader(files.sweep_csv(points, tmp_path / "s.csv").open()))
    assert rows[0][0] == "angle_deg" and float(rows[2][1]) == 0.5
    rows = list(csv.reader(files.history_csv([1, 2], [3, 4], tmp_path / "h.csv").open()))
    assert rows[1:] == [["1", "1", "3"], ["2", "2", "4"]]


def test_flow_png(tmp_path: Path, flow: tuple[AeroResult, FlowPicture]) -> None:
    image = Image.open(files.picture_png(flow[1], tmp_path / "f.png"))
    assert image.size == (360, 180)
    assert len(image.getcolors(100_000) or []) > 50


def test_screen_png_shows_braille_dots(tmp_path: Path) -> None:
    frame = Frame.blank(4, 2, (0, 0, 0))
    dots = Dots(4, 2)
    dots.plot(np.array([3.0]), np.array([5.0]), (255, 0, 0))
    dots.stamp(frame)
    image = Image.open(files.frame_png(frame, tmp_path / "s.png", dot=1))
    assert image.size == (8, 8)
    red = [(x, y) for x in range(8) for y in range(8) if image.getpixel((x, y)) == (255, 0, 0)]
    assert red == [(3, 5)]


# ---- HTML ----------------------------------------------------------------------------


class Reader(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: Counter[str] = Counter()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags[tag] += 1
        self.links += [v or "" for k, v in attrs if k in ("src", "href")]


def test_html_report_is_complete_and_offline(
    tmp_path: Path, flow: tuple[AeroResult, FlowPicture]
) -> None:
    sweep = [SweepPoint(a, fake(0.1 + a / 100, a / 10)) for a in (0, 5, 10, 15)]
    path = report.write(tmp_path / "r.html", "<b>Bad & name</b>", *flow, sweep)
    text = path.read_text()
    page = Reader()
    page.feed(text)
    assert page.tags["svg"] == 4 and page.tags["table"] == 2 and page.tags["img"] == 1
    assert all(link.startswith("data:image/png") for link in page.links)
    assert "<b>Bad" not in text and "&lt;b&gt;Bad &amp; name" in text


def test_charts_cope_with_little_data() -> None:
    assert "Not enough" in report.line_chart([1], [1], "a", "b")
    assert "<svg" in report.line_chart([1, 2], [3, 3], "a", "b")
    assert "<svg" in report.bar_chart([])
    assert "-20%" in report.bar_chart([("a", 1.2), ("b", -0.2)])


# ---- STL ------------------------------------------------------------------------------


def read_stl(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    count = struct.unpack("<I", raw[80:84])[0]
    assert len(raw) == 84 + 50 * count
    data = np.frombuffer(raw[84:], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return data["v"].astype(float)


def volume(t: np.ndarray) -> float:
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)


@pytest.mark.parametrize("name", list(library.BUILTIN))
def test_stl_is_watertight_with_the_right_volume(name: str, tmp_path: Path) -> None:
    outline = library.builtin(name).outline()
    t = stl.extrude(outline, 100, 40)
    edges: Counter[tuple[tuple[float, ...], tuple[float, ...]]] = Counter()
    for tri in t:
        corners = [tuple(np.round(v, 4)) for v in tri.tolist()]
        for k in range(3):
            edges[corners[k], corners[(k + 1) % 3]] += 1
    # Every edge is used once in each direction: no holes, no inside-out faces.
    assert all(n == 1 and edges[b, a] == 1 for (a, b), n in edges.items())
    area = abs(geometry.signed_area(outline))
    assert volume(t.astype(float)) == pytest.approx(area * 100 * 100 * 40, rel=0.002)


def test_stl_file_has_real_sizes(tmp_path: Path) -> None:
    t = read_stl(stl.shape_stl(library.hatchback(), tmp_path / "car.stl", 150, 60))
    size = np.ptp(t.reshape(-1, 3), axis=0)
    assert size[0] == pytest.approx(150, rel=0.02)
    assert size[1] == pytest.approx(60 * 1.06, rel=0.001)


def test_stl_refuses_bad_input() -> None:
    with pytest.raises(ValueError):
        stl.extrude(naca4("0012"), 0, 10)
    with pytest.raises(ValueError, match="clean loop"):
        stl.extrude(np.array([[0, 0], [1, 1], [1, 0], [0, 1]]), 10, 10)


# ---- photos ------------------------------------------------------------------------------


def test_photo_fits_and_keeps_its_shape(tmp_path: Path) -> None:
    file = tmp_path / "smoke.png"
    Image.new("RGB", (400, 200), (90, 90, 90)).save(file)
    frame = photo.to_frame(photo.load(file), 60, 30)
    assert (frame.width, frame.height) == (60, 15)


def test_photo_flip_and_side_by_side() -> None:
    picture = np.zeros((20, 40, 3), dtype=np.uint8)
    picture[:, :20] = 255
    plain = photo.to_frame(picture, 20, 5, boost=False)
    flipped = photo.to_frame(picture, 20, 5, boost=False, flip=True)
    assert plain.fg[0, 0, 0] > 200 and flipped.fg[0, 0, 0] < 50
    both = photo.beside(plain, flipped)
    assert both.width == plain.width + flipped.width + 2


def test_bad_photos_are_explained(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no picture"):
        photo.load(tmp_path / "none.jpg")
    fake_file = tmp_path / "x.jpg"
    fake_file.write_text("not a picture")
    with pytest.raises(ValueError, match="cannot read"):
        photo.load(fake_file)
