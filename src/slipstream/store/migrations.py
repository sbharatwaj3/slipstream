"""Save-file versions.

Every save says which version it is. Old saves are walked forward one version at a
time when loaded. Each step also knows how to walk back, so tests can prove that
nothing is lost on the way.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

Doc = dict[str, Any]
CURRENT = 3

# Version 1 kept the car as a bare list in this order.
_V1_DIALS = ("front_wing", "rear_wing", "ride_height", "diffuser", "body_height", "tail", "cooling")


class SaveError(ValueError):
    """The save cannot be read."""


def _up_1_2(doc: Doc) -> Doc:
    """v2: the car's dials get names, and tunnel hours become a resource."""
    out = {k: v for k, v in doc.items() if k != "car"}
    out["design"] = dict(zip(_V1_DIALS, doc["car"], strict=True))
    out["hours"] = 40.0
    return out


def _down_2_1(doc: Doc) -> Doc:
    out = {k: v for k, v in doc.items() if k not in ("design", "hours")}
    out["car"] = [doc["design"][k] for k in _V1_DIALS]
    return out


def _up_2_3(doc: Doc) -> Doc:
    """v3: team details are grouped, stars remember the best score, and seasons exist."""
    out = {k: v for k, v in doc.items() if k not in ("team_name", "cash", "stars")}
    out["team"] = {"name": doc["team_name"], "upgrades": {}}
    out["money"] = doc["cash"]
    out["campaign"] = {k: {"stars": v, "best": None} for k, v in doc["stars"].items()}
    out["season"] = None
    out["tutorial_step"] = 0
    return out


def _down_3_2(doc: Doc) -> Doc:
    drop = ("team", "money", "campaign", "season", "tutorial_step")
    out = {k: v for k, v in doc.items() if k not in drop}
    out["team_name"] = doc["team"]["name"]
    out["cash"] = doc["money"]
    out["stars"] = {k: v["stars"] for k, v in doc["campaign"].items()}
    return out


UP: dict[int, Callable[[Doc], Doc]] = {1: _up_1_2, 2: _up_2_3}
DOWN: dict[int, Callable[[Doc], Doc]] = {2: _down_2_1, 3: _down_3_2}


def version_of(doc: Doc) -> int:
    version = doc.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise SaveError("this save has no version number, so it cannot be read")
    if version > CURRENT:
        raise SaveError(
            f"this save is from a newer Slipstream (save version {version}); please update"
        )
    return version


def migrate(doc: Doc, target: int = CURRENT) -> Doc:
    """Walk a save to another version. The original is left untouched."""
    out = copy.deepcopy(doc)
    version = version_of(out)
    if not 1 <= target <= CURRENT:
        raise SaveError(f"there is no save version {target}")
    try:
        while version != target:
            if version < target:
                out = UP[version](out)
                version += 1
            else:
                out = DOWN[version](out)
                version -= 1
            out["version"] = version
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise SaveError(f"this save is damaged: {exc!r}") from None
    return out
