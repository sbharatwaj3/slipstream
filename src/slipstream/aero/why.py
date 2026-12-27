"""Plain-English explanations: why did this design get that number?"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from slipstream.aero.runner import AeroResult, FlowPicture

Array = NDArray[Any]


def percent(new: float, old: float) -> float:
    return 100 * (new - old) / abs(old) if abs(old) > 1e-9 else 0.0


def why_result(result: AeroResult, name: str = "This shape") -> list[str]:
    """A short story about one tunnel run."""
    out = []
    share = result.pressure_drag / result.drag if result.drag > 1e-9 else 0.0
    if share > 0.75:
        out.append(
            f"{name}: {share:.0%} of the drag is pressure drag. Air piles up on the front and "
            "leaves a low-pressure hole behind, so the shape gets sucked backwards."
        )
    elif share > 0.5:
        out.append(
            f"{name}: drag is a mix. {share:.0%} comes from the pressure difference between "
            "front and back, the rest from air rubbing along the skin."
        )
    else:
        out.append(
            f"{name}: most of the drag ({1 - share:.0%}) is just air rubbing on the skin. "
            "That is what a slippery shape looks like."
        )
    if result.wake_height > 0.25:
        out.append(
            f"The slow, swirly trail behind it is tall ({result.wake_height:.0%} of its length). "
            "A slimmer or longer tail would shrink it."
        )
    elif result.wake_height < 0.08:
        out.append("The trail behind it is thin, so little energy is wasted in swirls.")
    if result.strouhal > 0.02 and result.lift_wobble > 0.05:
        out.append(
            "Swirls peel off the top and bottom in turn, so the force up and down keeps "
            f"wobbling (by about {result.lift_wobble:.2f})."
        )
    if result.downforce > 0.05:
        where = (
            "near the nose" if result.balance < 0.35
            else "near the tail" if result.balance > 0.65 else "near the middle"
        )  # fmt: skip
        out.append(
            f"It makes downforce ({result.downforce:.2f}), pushing down {where}. You get "
            f"{result.efficiency:.1f} units of downforce for each unit of drag."
        )
    elif result.lift > 0.05:
        out.append(
            f"It makes lift ({result.lift:.2f}): faster air over the top sucks it upward. "
            "Good for wings, bad for cars."
        )
    else:
        out.append("It makes almost no force up or down.")
    return out


def why_better(old: AeroResult, new: AeroResult) -> list[str]:
    """Explain the change between two runs."""
    out = []
    d = percent(new.drag, old.drag)
    if abs(d) < 1:
        out.append("Drag is about the same.")
    else:
        dp = new.pressure_drag - old.pressure_drag
        df = new.friction_drag - old.friction_drag
        cause = "pressure on the front and back" if abs(dp) >= abs(df) else "rubbing on the skin"
        out.append(f"Drag went {'down' if d < 0 else 'up'} {abs(d):.0f}%, mostly from {cause}.")
    gained = new.downforce - old.downforce
    if abs(gained) > 0.02:
        out.append(
            f"Downforce went {'up' if gained > 0 else 'down'} by {abs(gained):.2f} "
            f"(from {old.downforce:.2f} to {new.downforce:.2f})."
        )
    wake = new.wake_height - old.wake_height
    if abs(wake) > 0.02:
        out.append(
            f"The slow trail behind got {'shorter' if wake < 0 else 'taller'}, which "
            f"{'saves' if wake < 0 else 'costs'} energy."
        )
    return out


@dataclass(frozen=True)
class DragSource:
    """A stretch of the shape and the share of total drag it causes."""

    name: str
    share: float
    drag: float
    advice: str


_ZONES = (
    (0.0, 0.12, "nose", "Round it off or lower it so air splits early and gently."),
    (0.12, 0.4, "front half", "Slope the screen and bonnet more gently; avoid sudden steps."),
    (0.4, 0.75, "rear half", "Let the roof fall slowly so air stays attached."),
    (0.75, 1.01, "tail", "Taper or lengthen the tail so the wake closes up."),
)
_PART_ADVICE = {
    "front wing": "Try a shallower front wing if you can spare the grip.",
    "rear wing": "The rear wing trades drag for grip. Drop a few degrees on fast tracks.",
    "front wheel": "Wheels are blunt. Shield them behind the bodywork.",
    "rear wheel": "Wheels are blunt. Shield them behind the bodywork.",
}


def drag_sources(result: AeroResult, picture: FlowPicture) -> list[DragSource]:
    """Split total drag by part, and the main body by region. Biggest first.

    Shares can be negative: suction on a well-shaped nose really does pull forward.
    """
    fx = picture.cell_force[..., 0]
    total = result.drag or 1e-9
    out: list[DragSource] = []
    columns = np.flatnonzero((picture.labels > 0).any(axis=0))
    if not len(columns):
        return out
    main = picture.names[0]
    body_cols = np.flatnonzero((picture.labels == 1).any(axis=0))
    if len(body_cols):
        nose, tail = int(body_cols[0]), int(body_cols[-1])
        others = sum(v[0] for k, v in result.parts.items() if k != main)
        body_total = result.parts[main][0]
        where = (np.arange(fx.shape[1]) - nose) / max(1, tail - nose)
        column = fx.sum(axis=0)
        raw = []
        for low, high, *_ in _ZONES:
            inside = (where >= (low if low > 0 else -np.inf)) & (
                where < (high if high < 1 else np.inf)
            )
            raw.append(float(column[inside].sum()))
        # Columns include small bits from other parts; share that error out evenly.
        extra = (sum(raw) - body_total) / len(raw) if others else 0.0
        for (_, _, name, advice), value in zip(_ZONES, raw, strict=True):
            d = value - extra
            out.append(DragSource(f"{main} {name}", d / total, d, advice))
    for name, (d, _) in result.parts.items():
        if name != main:
            out.append(DragSource(name, d / total, d, _PART_ADVICE.get(name, "Make it slimmer.")))
    return sorted(out, key=lambda s: -s.drag)


def tunnel_report(result: AeroResult, picture: FlowPicture, name: str) -> list[str]:
    """The full written report: headline, biggest drag sources, then what to try."""
    lines = [
        f"TUNNEL REPORT: {name}",
        f"Drag {result.drag:.3f}   Downforce {result.downforce:+.3f}   "
        f"Downforce per drag {result.downforce / max(result.drag, 1e-9):+.1f}",
        "",
        "Where the drag comes from",
    ]
    sources = drag_sources(result, picture)
    for s in sources:
        bar = "█" * max(0, round(s.share * 30))
        lines.append(f"  {s.name:<18} {s.share:>5.0%}  {bar}")
    if any(s.share < -0.02 for s in sources):
        lines.append("  (A minus number means suction there pulls the shape forward.)")
    lines += ["", "Why", *(f"  {w}" for w in why_result(result, name)), "", "What to try next"]
    tips = [s for s in sources if s.share > 0.1][:3]
    lines += [f"  {k}. {s.name}: {s.advice}" for k, s in enumerate(tips, 1)]
    if not tips:
        lines.append("  Nothing stands out. This is already a tidy shape.")
    return lines


def why_optimizer(first: AeroResult, best: AeroResult, tried: int, goal: str) -> list[str]:
    """Explain what the optimizer achieved."""
    if best is first or best == first:
        return [
            f"After {tried} tries nothing beat your shape at trying to {goal}.",
            "Give it more rounds, or start from a different shape.",
        ]
    return [f"Tried {tried} shapes to {goal}.", *why_better(first, best)]


def compare_lap(old: float, new: float) -> str:
    """One line on a lap time change."""
    gap = new - old
    if abs(gap) < 0.005:
        return "The lap time is unchanged."
    return f"That is {abs(gap):.2f} s a lap {'quicker' if gap < 0 else 'slower'}."


def summarise(results: Sequence[AeroResult]) -> str:
    """One line across many runs."""
    if not results:
        return "No runs yet."
    best = min(results, key=lambda r: r.drag)
    return f"{len(results)} runs. Lowest drag so far: {best.drag:.3f}."
