"""The solver against flows with known answers from textbooks."""

from __future__ import annotations

import numpy as np
import pytest

from slipstream.solver import cases

pytestmark = pytest.mark.validation


@pytest.mark.parametrize("model", ["bgk", "mrt"])
def test_channel_flow_is_a_parabola(model: str) -> None:
    _, u, exact = cases.channel(model=model)  # type: ignore[arg-type]
    assert np.abs(u - exact).max() / exact.max() < 0.005


@pytest.mark.parametrize("model", ["bgk", "mrt"])
def test_lid_driven_cavity_matches_ghia(model: str) -> None:
    y, u = cases.cavity(model=model)  # type: ignore[arg-type]
    assert np.abs(np.interp(cases.GHIA_Y, y, u) - cases.GHIA_U).max() < 0.015


@pytest.fixture(scope="module", params=["bgk", "mrt"])
def pole(request: pytest.FixtureRequest) -> cases.CylinderResult:
    return cases.cylinder(model=request.param)


def test_cylinder_at_re_100(pole: cases.CylinderResult) -> None:
    """Published values: Cd 1.33 to 1.40, Strouhal 0.164 to 0.168, lift swing about 0.33.

    Drawing the pole on a square grid 16 cells wide adds a few percent of drag, so the
    allowed error is 10 % for drag and 4 % for the swirl rate.
    """
    assert pole.drag == pytest.approx(1.35, rel=0.10)
    assert pole.strouhal == pytest.approx(0.165, rel=0.04)
    assert 0.25 < pole.lift_amplitude < 0.45
