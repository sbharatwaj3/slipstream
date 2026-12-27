from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from slipstream.solver import Tunnel, TunnelConfig
from slipstream.solver.cases import cylinder_body
from slipstream.ui.frameview import frame_strips
from slipstream.viz import colormaps, flow
from slipstream.viz.canvas import Dots, Frame, Series, chart, dots_to_frame


@pytest.fixture(scope="module")
def tunnel() -> Tunnel:
    t = Tunnel(
        TunnelConfig(nx=160, ny=64, length=16, reynolds=300), cylinder_body(160, 64, 40, 32, 16)
    )
    t.step(300)
    return t


@pytest.mark.parametrize(
    ("dot", "code"),
    [((0, 0), 0x2801), ((0, 1), 0x2802), ((0, 2), 0x2804), ((1, 0), 0x2808), ((1, 1), 0x2810),
     ((1, 2), 0x2820), ((0, 3), 0x2840), ((1, 3), 0x2880)],
)  # fmt: skip
def test_each_dot_lights_the_right_braille_bit(dot: tuple[int, int], code: int) -> None:
    d = Dots(1, 1)
    d.plot(np.array([dot[0]]), np.array([dot[1]]))
    assert d.codes()[0, 0] == code


@given(st.lists(st.tuples(st.integers(-20, 60), st.integers(-20, 60)), max_size=30))
def test_dots_off_the_canvas_never_crash(points: list[tuple[int, int]]) -> None:
    d = Dots(10, 5)
    xs, ys = np.array([p[0] for p in points]), np.array([p[1] for p in points])
    d.plot(xs, ys)
    inside = {(x, y) for x, y in points if 0 <= x < 20 and 0 <= y < 20}
    assert d.on.sum() == len(inside)


def test_line_is_unbroken() -> None:
    d = Dots(20, 10)
    d.line([(0, 0), (39, 39)])
    assert d.on.sum() == 40


def test_line_skips_missing_points() -> None:
    d = Dots(10, 5)
    d.line([(0, 0), (np.nan, 3), (5, 5), (8, 5)])
    assert d.on[5, 5:9].all() and not d.on[0].any()


@pytest.mark.parametrize("view", flow.VIEWS)
@pytest.mark.parametrize("palette", colormaps.NAMES)
def test_every_view_draws_in_every_palette(tunnel: Tunnel, view: flow.View, palette: str) -> None:
    smoke = flow.Smoke(160, 64)
    _, ux, uy = tunnel.fields()
    for _ in range(5):
        smoke.advance(ux, uy, tunnel.solid, 20)
    frame = flow.render_tunnel(tunnel, view, 80, 16, palette=palette, smoke=smoke)
    assert (frame.width, frame.height) == (80, 16)
    assert any(0x2800 < c < 0x2900 for c in frame.chars.ravel().tolist())
    assert len(np.unique(frame.bg.reshape(-1, 3), axis=0)) > 3


@pytest.mark.parametrize("view", flow.VIEWS)
def test_every_view_has_a_plain_explanation(view: flow.View) -> None:
    for palette in colormaps.NAMES:
        text = flow.explain(view, palette)
        assert len(text) > 20 and text[0].isupper()


def test_explanation_names_the_colours_on_screen() -> None:
    assert "Red means fast air, blue means slow" in flow.explain("speed", "rainbow")
    assert "yellow" in flow.explain("speed", "meadow").lower()


@pytest.mark.parametrize("name", ["ember", "meadow", "harbour", "slate"])
def test_accessible_palettes_get_steadily_brighter(name: str) -> None:
    light = colormaps.luminance(colormaps.sequential(name))
    assert (np.diff(light) > -0.004).all()
    assert light[-1] - light[0] > 0.6


@pytest.mark.parametrize("name", colormaps.NAMES)
def test_palettes_have_words_and_descriptions(name: str) -> None:
    assert name in colormaps.DESCRIPTIONS and name in colormaps.WORDS
    assert colormaps.sequential(name).shape == (256, 3)
    assert colormaps.diverging(name).shape == (256, 3)


def test_colourise_clamps_and_survives_nan() -> None:
    table = colormaps.sequential("slate")
    out = colormaps.colourise(np.array([-5.0, 0.0, 1.0, 9.0, np.nan]), 0, 1, table)
    assert (out[0] == out[1]).all() and (out[2] == out[3]).all()


@given(
    cols=st.integers(1, 260), rows=st.integers(1, 90), zoom=st.floats(1, 8),
    cx=st.floats(0, 1), cy=st.floats(0, 1),
)  # fmt: skip
def test_window_mapping_round_trips(
    cols: int, rows: int, zoom: float, cx: float, cy: float
) -> None:
    m = flow.fit(400, 160, cols, rows, flow.Window(cx, cy, zoom))
    assert 1 <= m.cols <= max(2, cols) and 1 <= m.rows <= max(2, rows)
    gx, gy = m.to_grid(m.cols // 2, m.rows // 2)
    dx, dy = m.to_dots(np.array(gx), np.array(gy))
    assert dx // 2 == m.cols // 2 and abs(dy / 4 - m.rows // 2) < 1.01


def test_zoom_shows_a_smaller_area(tunnel: Tunnel) -> None:
    wide = flow.fit(160, 64, 80, 16)
    close = flow.fit(160, 64, 80, 16, flow.Window(0.25, 0.5, 3))
    assert close.scale == pytest.approx(3 * wide.scale)
    flow.render_tunnel(tunnel, "speed", 80, 16, window=flow.Window(0.25, 0.5, 3))


def test_smoke_moves_downstream_and_repeats_exactly() -> None:
    ux, uy = np.full((40, 100), 0.1), np.zeros((40, 100))
    solid = np.zeros((40, 100), dtype=bool)
    a, b = flow.Smoke(100, 40), flow.Smoke(100, 40)
    for s in (a, b):
        for _ in range(20):
            s.advance(ux, uy, solid, 10)
    assert np.array_equal(a.px, b.px)
    assert a.px[a.alive].max() == pytest.approx(21, abs=1.5)
    assert a.alive.sum() > 26


def test_smoke_does_not_enter_solids(tunnel: Tunnel) -> None:
    smoke = flow.Smoke(160, 64)
    _, ux, uy = tunnel.fields()
    for _ in range(60):
        smoke.advance(ux, uy, tunnel.solid, 20)
    x = np.rint(smoke.px[smoke.alive]).astype(int)
    y = np.rint(smoke.py[smoke.alive]).astype(int)
    assert not tunnel.solid[y, x].any()


@pytest.mark.parametrize(("width", "height"), [(80, 20), (24, 7), (5, 2), (200, 50)])
def test_chart_fits_its_box(width: int, height: int) -> None:
    f = chart([Series([0, 1, 2], [1, 5, 2], (255, 0, 0), "lift")], width, height, title="T")
    assert f.width == max(24, width) and f.height == max(7, height)
    if width >= 80:
        assert "lift" in f.plain() and "T" in f.plain()


@pytest.mark.parametrize(
    "series",
    [[], [Series([], [], (1, 1, 1))], [Series([1], [1], (1, 1, 1))],
     [Series([0, 1], [np.nan, np.nan], (1, 1, 1))], [Series([0, 1], [3, 3], (1, 1, 1))]],
)  # fmt: skip
def test_chart_copes_with_awkward_data(series: list[Series]) -> None:
    assert chart(series, 60, 12, zero_line=True).height == 12


def test_strips_keep_text_and_width() -> None:
    frame = Frame.blank(30, 3)
    frame.text(2, 1, "hello")
    strips = frame_strips(frame)
    assert len(strips) == 3
    assert all(s.cell_length == 30 for s in strips)
    assert "hello" in strips[1].text


def test_labels_are_clipped() -> None:
    frame = Frame.blank(5, 2)
    frame.text(3, 0, "abcdef")
    frame.text(0, 9, "nope")
    assert frame.plain().splitlines()[0] == "   ab"


def test_dots_to_frame_keeps_colour() -> None:
    d = Dots(3, 1)
    d.plot(np.array([0.0]), np.array([0.0]), (9, 8, 7))
    assert dots_to_frame(d).fg[0, 0].tolist() == [9, 8, 7]
