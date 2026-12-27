"""One fresh design challenge a day, the same for everyone because the date is the seed."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import date

import numpy as np

from slipstream.race.campaign import AeroFn, Challenge, Rules, TrackPlan, find_best

_RULES: tuple[tuple[str, str, Rules], ...] = (
    ("Free choice", "No special rules. Just be quick.", Rules()),
    ("Low power", "Engines are cut to 60 %.", Rules(power=0.60)),
    ("Heat wave", "It is hot. Mind the cooling.", Rules(heat=0.4)),
    ("Flat rear wing", "The rear wing is bolted flat.", Rules(locked={"rear_wing": 0.0})),
    ("Tall car", "The body must stay tall.", Rules(locked={"body_height": 0.24})),
    ("Small change", "Only 10 dial clicks allowed.", Rules(max_clicks=10)),
    ("Drag limit", "Drag area must stay under 1.30.", Rules(drag_cap=1.30)),
    ("Chopped tail", "The tail must be chopped off.", Rules(locked={"tail": 0.0})),
)


def challenge_for(day: date, aero: AeroFn) -> Challenge:
    """Build the day's challenge and set fair star limits by letting the computer have a go."""
    digest = hashlib.sha256(f"slipstream-daily-{day.isoformat()}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    title, text, rules = _RULES[int(rng.integers(len(_RULES)))]
    plan = TrackPlan(
        seed=int(rng.integers(1000, 1_000_000)),
        twist=round(float(rng.uniform(0, 1)), 2),
        altitude=float(rng.choice([0, 0, 0, 1500, 2600])),
    )
    track = plan.build()
    draft = Challenge(
        f"daily-{day.isoformat()}", f"Daily: {title}",
        f"{text} Set the quickest lap of {track.name}. {track.describe()}",
        "Nice work. A new one arrives tomorrow.", "lap", (0, 0, 0), (plan,), rules,
    )  # fmt: skip
    _, best = find_best(draft, aero, rounds=18, seed=int(rng.integers(1000)))
    return replace(draft, stars=(best * 1.03, best * 1.012, best * 1.003))
