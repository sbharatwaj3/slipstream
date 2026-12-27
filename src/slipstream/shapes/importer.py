"""Read outlines from a simple SVG path or a CSV of x,y points."""

from __future__ import annotations

import csv
import itertools
import re
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
from numpy.typing import NDArray

from slipstream.shapes import geometry
from slipstream.shapes.shape import Shape

Array = NDArray[Any]
_TOKEN = re.compile(r"[A-Za-z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_NEEDS = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "Z": 0}
MAX_BYTES = 2_000_000


def parse_svg_path(d: str, curve_steps: int = 10) -> Array:
    """Turn the ``d`` text of one closed SVG path into points. Arcs are not supported."""
    tokens = _TOKEN.findall(d)
    pts: list[tuple[float, float]] = []
    pos = start = (0.0, 0.0)
    handle: tuple[float, float] | None = None
    command, last = "", ""
    i = 0
    while i < len(tokens):
        if tokens[i].isalpha():
            command = tokens[i]
            i += 1
            if command.upper() not in _NEEDS:
                raise ValueError(f"SVG command {command!r} is not supported; use lines and curves")
            if command.upper() == "Z":
                pos = start
                if i < len(tokens):
                    break  # only the first loop is used
                continue
        elif not command or command.upper() == "Z":
            raise ValueError("the SVG path must start with M")
        kind = command.upper()
        if not pts and kind != "M":
            raise ValueError("the SVG path must start with M")
        need = _NEEDS[kind]
        chunk = tokens[i : i + need]
        if len(chunk) < need or any(t.isalpha() for t in chunk):
            raise ValueError(f"SVG command {command!r} is missing numbers")
        values = [float(t) for t in chunk]
        i += need
        ox, oy = pos if command.islower() else (0.0, 0.0)
        if kind == "H":
            corners = [(values[0] + ox, pos[1])]
        elif kind == "V":
            corners = [(pos[0], values[0] + oy)]
        else:
            corners = [(values[k] + ox, values[k + 1] + oy) for k in range(0, need, 2)]
        if kind in "ST":
            smooth_after = "CS" if kind == "S" else "QT"
            mirrored = pos
            if handle is not None and last in smooth_after:
                mirrored = (2 * pos[0] - handle[0], 2 * pos[1] - handle[1])
            corners = [mirrored, *corners]
        if kind in "CSQT":
            pts.extend(_bezier([pos, *corners], curve_steps))
            handle = corners[-2]
        else:
            pts.append(corners[-1])
            handle = None
        pos = corners[-1]
        if kind == "M":
            start = pos
            command = "l" if command == "m" else "L"
        last = kind
    if len(pts) < 3:
        raise ValueError("the path has fewer than 3 points")
    return geometry.drop_repeats(np.array(pts))


def _bezier(ctrl: list[tuple[float, float]], steps: int) -> list[tuple[float, float]]:
    out = []
    for s in range(1, steps + 1):
        t = s / steps
        layer = [np.array(c) for c in ctrl]
        while len(layer) > 1:
            layer = [a * (1 - t) + b * t for a, b in itertools.pairwise(layer)]
        out.append((float(layer[0][0]), float(layer[0][1])))
    return out


def parse_csv(text: str) -> Array:
    """Two columns, x then y. A header row, blank lines and # comments are skipped."""
    rows: list[tuple[float, float]] = []
    for number, row in enumerate(csv.reader(text.splitlines()), 1):
        cells = [c.strip() for c in row if c.strip()]
        if not cells or cells[0].startswith("#"):
            continue
        try:
            x, y = float(cells[0]), float(cells[1])
        except (ValueError, IndexError):
            if not rows and number <= 3:
                continue
            raise ValueError(f"line {number} is not two numbers: {','.join(row)!r}") from None
        rows.append((x, y))
    if len(rows) < 3:
        raise ValueError("the file has fewer than 3 points")
    if not np.isfinite(rows).all():
        raise ValueError("the file contains values that are not real numbers")
    return geometry.drop_repeats(np.array(rows))


def load(path: Path) -> Shape:
    """Read a .svg or .csv file into a Shape one unit long."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f"no file at {path}")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("that file is too big (limit 2 MB)")
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".svg":
        points = geometry.normalise(parse_svg_path(_first_path(text)), flip_y=True)
    elif path.suffix.lower() in (".csv", ".txt", ".dat"):
        points = geometry.normalise(parse_csv(text))
    else:
        raise ValueError("use a .svg or .csv file")
    shape = Shape.from_array(path.stem, points, smooth=False, tags=("imported",))
    if shape.problems():
        raise ValueError(" ".join(shape.problems()))
    return shape


def _first_path(text: str) -> str:
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        text = re.sub(r"<!DOCTYPE[^>\[]*(\[.*?\])?\s*>", "", text, flags=re.S)
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as exc:
        raise ValueError(f"this is not a readable SVG file: {exc}") from None
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1] == "path" and node.get("d"):
            return str(node.get("d"))
    raise ValueError("no <path> found in the SVG")
