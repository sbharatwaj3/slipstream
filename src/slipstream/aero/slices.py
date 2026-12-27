"""A simple 3D mode: cut a wing or body into slices and run each one in the 2D tunnel.

Each slice can be smaller (taper) or tilted differently (twist). Added together they
approximate the whole 3D shape. Air leaking round the tips is not simulated; it is
estimated with the classic rule that lift fades to nothing at the tip in an ellipse.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from slipstream.aero.runner import AeroResult, FlowPicture
from slipstream.shapes.scene import Setup
from slipstream.shapes.shape import Shape
from slipstream.viz.canvas import Frame
from slipstream.viz.flow import render_flow

SliceRunner = Callable[[Shape, Setup], tuple[AeroResult, FlowPicture]]


@dataclass(frozen=True)
class Wing3D:
    """Half a wing, from the middle (root) to the tip."""

    shape: Shape
    slices: int = 5
    taper: float = 0.6
    twist: float = -3.0
    span: float = 3.0
    angle: float = 6.0

    def __post_init__(self) -> None:
        if not 2 <= self.slices <= 12:
            raise ValueError("use between 2 and 12 slices")
        if not 0.2 <= self.taper <= 1.5:
            raise ValueError("taper must be between 0.2 and 1.5")

    def stations(self) -> list[tuple[float, float, float]]:
        """(position from root 0 to tip 1, chord, angle) at the middle of each slice."""
        at = (np.arange(self.slices) + 0.5) / self.slices
        return [
            (float(y), float(1 + (self.taper - 1) * y), float(self.angle + self.twist * y))
            for y in at
        ]


@dataclass(frozen=True)
class SliceResult:
    position: float
    chord: float
    angle: float
    result: AeroResult
    picture: FlowPicture


@dataclass(frozen=True)
class Wing3DResult:
    slices: tuple[SliceResult, ...]
    lift: float
    drag: float
    lift_2d: float

    @property
    def tip_loss(self) -> float:
        """Share of lift lost to air leaking round the tips."""
        return 1 - self.lift / self.lift_2d if abs(self.lift_2d) > 1e-9 else 0.0


def run_slices(
    wing: Wing3D, setup: Setup, runner: SliceRunner,
    on_slice: Callable[[SliceResult], None] | None = None,
) -> Wing3DResult:  # fmt: skip
    """Run every slice and add them up. Coefficients are based on total wing area."""
    done = []
    for position, chord, angle in wing.stations():
        # A smaller chord in the same air has a lower Reynolds number.
        local = replace(
            setup, angle=angle, size=setup.size * chord, reynolds=setup.reynolds * chord
        )
        item = SliceResult(position, chord, angle, *runner(wing.shape, local))
        done.append(item)
        if on_slice:
            on_slice(item)
    chords = np.array([s.chord for s in done])
    lift = np.array([s.result.lift for s in done])
    drag = np.array([s.result.drag for s in done])
    at = np.array([s.position for s in done])
    share = chords / chords.sum()
    lift_2d = float((lift * share).sum())
    lift_3d = float((lift * np.sqrt(1 - at**2) * share).sum())
    aspect = 2 * wing.span / float(chords.mean())
    induced = lift_3d**2 / (np.pi * aspect)
    return Wing3DResult(tuple(done), lift_3d, float((drag * share).sum()) + induced, lift_2d)


def stack_frame(
    slices: tuple[SliceResult, ...] | list[SliceResult], cols: int, rows: int, palette: str
) -> Frame:
    """Draw slices like a fanned-out deck of cards, tip at the back, root in front."""
    frame = Frame.blank(cols, rows)
    if not slices:
        return frame
    n = len(slices)
    dx, dy = max(2, cols // (5 * n)), max(1, rows // (3 * n))
    w, h = cols - dx * (n - 1), rows - dy * (n - 1)
    for k, item in enumerate(reversed(slices)):
        p = item.picture
        card = render_flow(p.rho, p.ux, p.uy, p.labels > 0, p.setup.u0, "speed", w, h,
                           palette=palette)  # fmt: skip
        x = dx * (n - 1 - k)
        y = dy * k
        ch, cw = min(card.height, rows - y), min(card.width, cols - x)
        for target, source in ((frame.chars, card.chars), (frame.fg, card.fg), (frame.bg, card.bg)):
            target[y : y + ch, x : x + cw] = source[:ch, :cw]
        frame.text(x + 1, y, f" {item.position:.0%} out ", (255, 255, 255))
    return frame
