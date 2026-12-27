from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from slipstream.shapes import geometry, importer, library
from slipstream.shapes.naca import naca4, parse
from slipstream.shapes.scene import MIN_WHEEL_GAP, Setup, default_setup, place, rasterise
from slipstream.shapes.shape import Shape

NACA = st.builds(
    lambda m, p, t: f"{m}{p if m else 0}{t:02d}",
    st.integers(0, 9), st.integers(1, 9), st.integers(1, 40),
)  # fmt: skip


@given(code=NACA, points=st.integers(10, 60))
@settings(max_examples=150)
def test_naca_shapes_are_closed_and_never_cross_themselves(code: str, points: int) -> None:
    edge = naca4(code, points)
    assert geometry.is_simple(edge)
    assert geometry.signed_area(edge) > 0
    assert np.allclose(edge[0], [1, 0], atol=1e-9)  # the tail is a single shared point
    assert len(np.unique(edge.round(12), axis=0)) == len(edge)
    # The loop closes: the last edge is no longer than its neighbours suggest.
    gaps = np.linalg.norm(edge - np.roll(edge, 1, axis=0), axis=1)
    assert gaps[0] < 0.2


@pytest.mark.parametrize(
    ("code", "camber", "position", "thickness"),
    [("2412", 0.02, 0.4, 0.12), ("0012", 0, 0, 0.12), ("NACA 6409", 0.06, 0.4, 0.09)],
)
def test_naca_codes_are_read_correctly(
    code: str, camber: float, position: float, thickness: float
) -> None:
    assert parse(code) == pytest.approx((camber, position, thickness))


@pytest.mark.parametrize("bad", ["", "12", "24125", "abcd", "2400", "3012", "24-2", "٢٤١٢"])
def test_bad_naca_codes_are_refused(bad: str) -> None:
    with pytest.raises(ValueError):
        parse(bad)


def test_naca_thickness_is_right() -> None:
    edge = naca4("0012", 100)
    assert np.ptp(edge[:, 1]) == pytest.approx(0.12, abs=0.001)


@pytest.mark.parametrize("name", list(library.BUILTIN))
def test_every_built_in_shape_is_valid_and_fits(name: str) -> None:
    shape = library.builtin(name)
    assert shape.valid, shape.problems()
    setup = default_setup(shape)
    body = rasterise(shape.parts(), setup)
    assert (body.labels > 0).sum() > 200
    assert not body.labels[:, :3].any() and not body.labels[:, -3:].any()


def test_unknown_built_in() -> None:
    with pytest.raises(KeyError):
        library.builtin("nope")


@given(
    name=st.sampled_from(["Pebble hatchback", "Swoop fastback", "Lowline racer", "Teardrop"]),
    moves=st.lists(
        st.tuples(st.integers(0, 40), st.floats(-1, 2), st.floats(-1, 2)), min_size=1, max_size=6
    ),
)
def test_spline_edits_always_stay_valid(name: str, moves: list[tuple[int, float, float]]) -> None:
    shape = library.builtin(name)
    for index, x, y in moves:
        shape = shape.move_point(index % len(shape.points), x, y)
        assert shape.valid


@given(edits=st.lists(st.tuples(st.booleans(), st.floats(0, 1), st.floats(0, 0.4)), max_size=8))
def test_adding_and_removing_points_stays_valid(edits: list[tuple[bool, float, float]]) -> None:
    shape = library.fastback()
    for add, x, y in edits:
        if add:
            shape = shape.add_point(x, y)
        else:
            shape = shape.remove_point(int(x * (len(shape.points) - 1)))
        assert shape.valid and len(shape.points) >= 3


def test_move_goes_all_the_way_when_it_can() -> None:
    shape = library.teardrop()
    x, y = shape.points[2]
    assert shape.move_point(2, x, y - 0.02).points[2] == pytest.approx((x, y - 0.02))
    with pytest.raises(IndexError):
        shape.move_point(99, 0, 0)


def test_spline_passes_through_its_control_points() -> None:
    control = library.fastback().array
    curve = geometry.closed_spline(control, 10)
    assert np.allclose(curve[::10], control)


@given(angle=st.floats(-360, 360))
def test_rotation_keeps_area(angle: float) -> None:
    edge = naca4("2412")
    turned = geometry.rotate(edge, angle, (0.3, 0.1))
    assert geometry.signed_area(turned) == pytest.approx(geometry.signed_area(edge))


def test_rotation_direction() -> None:
    assert np.allclose(geometry.rotate(np.array([[1.0, 0.0]]), 90), [[0, 1]])


def test_polygon_basics() -> None:
    square = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], dtype=float)
    assert geometry.signed_area(square) == 4
    assert geometry.signed_area(square[::-1]) == -4
    assert geometry.centroid(square).tolist() == [1, 1]
    assert geometry.contains(square, np.array([1.0, 3.0]), np.array([1.0, 1.0])).tolist() == [
        True, False,
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("points", "simple"),
    [
        ([(0, 0), (1, 0), (1, 1), (0, 1)], True),
        ([(0, 0), (1, 1), (1, 0), (0, 1)], False),
        ([(0, 0), (1, 0)], False),
        ([(0, 0), (1, 0), (float("nan"), 1)], False),
    ],
)
def test_crossing_detector(points: list[tuple[float, float]], simple: bool) -> None:
    assert geometry.is_simple(np.array(points, dtype=float)) is simple


def test_problems_are_explained() -> None:
    bow = Shape("bow", ((0, 0), (1, 0.5), (1, 0), (0, 0.5)), smooth=False)
    assert "crosses" in " ".join(bow.problems())
    assert "3 points" in Shape("dot", ((0, 0),)).problems()[0]
    assert "thin" in " ".join(Shape("line", ((0, 0), (0.5, 0), (1, 0)), smooth=False).problems())


@pytest.mark.parametrize("name", list(library.BUILTIN))
def test_shapes_survive_saving(name: str) -> None:
    shape = library.builtin(name)
    assert Shape.from_dict(shape.to_dict()) == shape


def test_flipping_twice_is_the_same_shape() -> None:
    shape = library.airfoil("4412")
    assert np.allclose(shape.flipped().flipped().array, shape.array, atol=1e-5)


# ---- placing in the tunnel ----------------------------------------------------


def test_nose_up_means_the_tail_drops() -> None:
    shape = library.airfoil("0012")
    flat = place(shape.parts(), Setup())[0].outline
    tilted = place(shape.parts(), Setup(angle=10))[0].outline
    tail_flat = flat[np.argmax(flat[:, 0]), 1] - flat[:, 1].mean()
    tail_tilted = tilted[np.argmax(tilted[:, 0]), 1] - tilted[:, 1].mean()
    assert tail_tilted < tail_flat - 5


@given(height=st.floats(0.02, 0.3))
def test_ride_height_is_the_gap_to_the_floor(height: float) -> None:
    setup = Setup(ground="moving", ride_height=height)
    low = place(library.diffuser().parts(), setup)[0].outline[:, 1].min()
    assert low + 0.5 == pytest.approx(height * setup.length)


def test_wheels_float_and_spin_with_the_floor() -> None:
    shape = library.hatchback()
    setup = default_setup(shape)
    body = rasterise(shape.parts(), setup)
    rows = np.flatnonzero((body.labels > 0).any(axis=1))
    assert rows[0] >= MIN_WHEEL_GAP - 1
    wheel = body.labels == 2
    assert body.wall_u is not None
    bottom = np.flatnonzero(wheel.any(axis=1))[0]
    speed = body.wall_u[bottom][wheel[bottom]].mean()
    assert speed == pytest.approx(setup.u0, rel=0.1)  # the tread matches the road
    still = rasterise(shape.parts(), Setup(**{**setup.__dict__, "spin_wheels": False}))
    assert still.wall_u is not None and not still.wall_u.any()


def test_empty_scene() -> None:
    assert not rasterise([], Setup()).labels.any()


# ---- importing ------------------------------------------------------------------


def test_svg_lines_and_relative_moves() -> None:
    pts = importer.parse_svg_path("M0 0 h10 v5 l-10,0 z")
    assert pts.tolist() == [[0, 0], [10, 0], [10, 5], [0, 5]]


def test_svg_curves_hit_their_ends() -> None:
    pts = importer.parse_svg_path("M0,0 C0,5 10,5 10,0 Q5,-5 0,0 Z", curve_steps=8)
    assert [10, 0] in pts.tolist()
    assert pts[:, 1].max() == pytest.approx(3.75, abs=0.05)


def test_svg_smooth_curves_mirror_the_handle() -> None:
    a = importer.parse_svg_path("M0 0 C 0 5 5 5 5 0 S 10 -5 10 0 L 10 9 Z")
    b = importer.parse_svg_path("M0 0 C 0 5 5 5 5 0 C 5 -5 10 -5 10 0 L 10 9 Z")
    assert np.allclose(a, b)


@pytest.mark.parametrize(
    "bad", ["", "L 1 1", "M 0 0 L 1", "M0 0 A 1 1 0 0 0 5 5", "M0 0 L1 1", "5 5"]
)
def test_bad_svg_paths_are_refused(bad: str) -> None:
    with pytest.raises(ValueError):
        importer.parse_svg_path(bad)


def test_svg_file_is_flipped_and_scaled(tmp_path: Path) -> None:
    file = tmp_path / "ramp.svg"
    file.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><g><path d="M0 100 L200 100 L200 0 Z"/></g></svg>'
    )
    shape = importer.load(file)
    assert shape.name == "ramp" and "imported" in shape.tags
    assert shape.array[:, 0].max() == pytest.approx(1)
    top = shape.array[np.argmax(shape.array[:, 1])]
    assert top.tolist() == pytest.approx([1, 0.5])


def test_csv_with_header_and_comments() -> None:
    pts = importer.parse_csv("x,y\n# nose\n0,0\n2,0\n\n2,1\n0,0\n")
    assert pts.tolist() == [[2, 0], [2, 1], [0, 0]]


@pytest.mark.parametrize("bad", ["", "x,y\n1,2", "0,0\n1,1\nfoo,bar\n2,2", "0,0\n1,nan\n2,2"])
def test_bad_csv_is_refused(bad: str) -> None:
    with pytest.raises(ValueError):
        importer.parse_csv(bad)


def test_import_errors_are_friendly(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no file"):
        importer.load(tmp_path / "missing.csv")
    odd = tmp_path / "shape.doc"
    odd.write_text("hi")
    with pytest.raises(ValueError, match=r"\.svg or \.csv"):
        importer.load(odd)
    crossed = tmp_path / "bow.csv"
    crossed.write_text("0,0\n1,1\n1,0\n0,1\n")
    with pytest.raises(ValueError, match="crosses"):
        importer.load(crossed)
