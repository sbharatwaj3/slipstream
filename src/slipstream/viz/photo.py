"""Show a photo of real smoke next to your tunnel run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError

from slipstream.viz.canvas import HALF_BLOCK, Frame

Array = NDArray[Any]
MAX_PIXELS = 60_000_000


def load(path: str | Path) -> Array:
    """Read a picture as an RGB array, at most 1600 pixels wide."""
    file = Path(path).expanduser()
    if not file.is_file():
        raise ValueError(f"no picture at {file}")
    try:
        with Image.open(file) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("that picture is too big; shrink it first")
            upright = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"cannot read that picture: {exc}") from None
    upright.thumbnail((1600, 1600))
    return np.asarray(upright)


def to_frame(
    picture: Array, cols: int, rows: int, *, boost: bool = True, flip: bool = False
) -> Frame:
    """Fit a picture to the terminal. ``boost`` stretches contrast so faint smoke shows."""
    image = Image.fromarray(np.asarray(picture, dtype=np.uint8))
    if flip:
        image = ImageOps.mirror(image)
    if boost:
        image = ImageOps.autocontrast(image, cutoff=1)
    scale = min(cols / image.width, rows * 2 / image.height)
    w, h = max(1, round(image.width * scale)), max(2, round(image.height * scale) // 2 * 2)
    small = np.asarray(image.resize((w, h), Image.Resampling.LANCZOS))
    chars = np.full((h // 2, w), HALF_BLOCK, dtype=np.uint32)
    return Frame(chars, small[0::2].copy(), small[1::2].copy())


def beside(left: Frame, right: Frame, gap: int = 2) -> Frame:
    """Put two frames side by side."""
    height = max(left.height, right.height)
    out = Frame.blank(left.width + gap + right.width, height)
    for part, x in ((left, 0), (right, left.width + gap)):
        region = (slice(0, part.height), slice(x, x + part.width))
        out.chars[region], out.fg[region], out.bg[region] = part.chars, part.fg, part.bg
    return out
