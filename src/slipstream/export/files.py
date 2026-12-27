"""CSV and PNG exports, and safe file names."""

from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from slipstream import paths
from slipstream.aero.runner import FlowPicture
from slipstream.aero.sweep import SweepPoint
from slipstream.store.db import RunRecord
from slipstream.viz import colormaps
from slipstream.viz.canvas import Frame

Array = NDArray[Any]


def safe_name(text: str) -> str:
    """Letters, digits and dashes only, so any design name makes a valid file name."""
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()[:60] or "design"


def new_path(name: str, suffix: str, folder: Path | None = None) -> Path:
    """A fresh file in the exports folder; never overwrites an old one."""
    folder = folder or paths.exports()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = f"{safe_name(name)}-{stamp}"
    path, k = folder / f"{base}{suffix}", 2
    while path.exists():
        path, k = folder / f"{base}-{k}{suffix}", k + 1
    return path


def _cell(value: Any) -> Any:
    """Stop spreadsheets from treating a name such as ``=cmd()`` as a formula."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def write_rows(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file)
        out.writerow(header)
        out.writerows([[_cell(v) for v in row] for row in rows])
    return path


def runs_csv(records: Sequence[RunRecord], path: Path) -> Path:
    """Every saved tunnel run, one row each."""
    header = ["design", "when", "angle_deg", "ground", "ride_height", "reynolds", "drag",
              "downforce", "pressure_drag", "friction_drag", "strouhal", "balance",
              "wake_height"]  # fmt: skip
    rows = [
        [r.subject, r.created, r.setup.get("angle"), r.setup.get("ground"),
         r.setup.get("ride_height"), r.setup.get("reynolds"), r.result.drag, r.result.downforce,
         r.result.pressure_drag, r.result.friction_drag, r.result.strouhal, r.result.balance,
         r.result.wake_height]
        for r in records
    ]  # fmt: skip
    return write_rows(path, header, rows)


def sweep_csv(points: Sequence[SweepPoint], path: Path) -> Path:
    rows = [[p.angle, p.result.lift, p.result.drag, p.result.efficiency] for p in points]
    return write_rows(path, ["angle_deg", "lift", "drag", "lift_per_drag"], rows)


def history_csv(drag: Sequence[float], lift: Sequence[float], path: Path) -> Path:
    """Drag and lift at every step of a live run."""
    rows = [[k + 1, d, v] for k, (d, v) in enumerate(zip(drag, lift, strict=True))]
    return write_rows(path, ["step", "drag", "lift"], rows)


def field_image(
    ux: Array, uy: Array, solid: Array, u0: float, palette: str = "rainbow", scale: int = 3
) -> Image.Image:
    """The speed field as a crisp picture, one grid cell per ``scale`` pixels."""
    speed = np.hypot(ux, uy) / u0
    rgb = colormaps.colourise(speed, 0, 1.6, colormaps.sequential(palette), levels=256)
    rgb[solid.astype(bool)] = (58, 62, 72)
    big = Image.fromarray(rgb[::-1].astype(np.uint8))
    return big.resize((big.width * scale, big.height * scale), Image.Resampling.BICUBIC)


def picture_png(picture: FlowPicture, path: Path, palette: str = "rainbow") -> Path:
    image = field_image(picture.ux, picture.uy, picture.labels > 0, picture.setup.u0, palette)
    image.save(path)
    return path


def frame_png(frame: Frame, path: Path, dot: int = 4) -> Path:
    """Save exactly what is on screen: colours, half blocks and braille dots."""
    rows, cols = frame.chars.shape
    # Each character is 2 x 4 sub-cells, matching the braille grid.
    big = np.repeat(np.repeat(frame.bg, 4, axis=0), 2, axis=1).copy()
    fg = np.repeat(np.repeat(frame.fg, 4, axis=0), 2, axis=1)
    codes = frame.chars.astype(np.int64)
    lit = np.zeros((rows * 4, cols * 2), dtype=bool)
    half = codes == 0x2580
    lit[0::4, 0::2] = lit[0::4, 1::2] = lit[1::4, 0::2] = lit[1::4, 1::2] = half
    bits = np.where((codes >= 0x2800) & (codes < 0x2900), codes - 0x2800, 0)
    table = {(0, 0): 1, (1, 0): 2, (2, 0): 4, (0, 1): 8, (1, 1): 16, (2, 1): 32, (3, 0): 64,
             (3, 1): 128}  # fmt: skip
    for (row, col), bit in table.items():
        lit[row::4, col::2] |= (bits & bit) > 0
    big[lit] = fg[lit]
    image = Image.fromarray(big.astype(np.uint8))
    image.resize((image.width * dot, image.height * dot), Image.Resampling.NEAREST).save(path)
    return path
