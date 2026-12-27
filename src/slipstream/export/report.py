"""A one-file HTML report with charts. Opens in any browser, works offline."""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Sequence
from datetime import datetime
from html import escape
from pathlib import Path

import numpy as np

from slipstream.aero.runner import AeroResult, FlowPicture
from slipstream.aero.sweep import SweepPoint, find_stall
from slipstream.aero.why import drag_sources, why_result
from slipstream.export.files import field_image

_CSS = """
:root { color-scheme: light; --bg:#f6f7f9; --card:#fff; --ink:#191919; --soft:#666; --line:#e2e4e8;
  --s1:#257de0; --s2:#f47230; }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --bg:#101113; --card:#191919;
  --ink:#efefef; --soft:#9c9c9c; --line:#33363b; --s1:#338ced; --s2:#e76624; } }
* { box-sizing: border-box }
body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.55 system-ui,sans-serif }
main { max-width:880px; margin:0 auto; padding:32px 20px 64px }
h1 { font-size:1.9rem; margin:0 0 4px } h2 { font-size:1.15rem; margin:0 0 4px }
.soft { color:var(--soft); margin:0 0 12px } section { background:var(--card);
  border:1px solid var(--line); border-radius:10px; padding:18px 20px; margin:18px 0 }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:16px }
.tiles b { display:block; font-size:1.7rem; font-variant-numeric:tabular-nums }
.tiles span { color:var(--soft); font-size:.9rem } img { width:100%; border-radius:6px }
svg { width:100%; height:auto; display:block; touch-action:pan-y } svg text { fill:var(--soft);
  font-size:12px } .axis { stroke:var(--line) } .mark { fill:none; stroke-width:2 }
.scroll { overflow-x:auto } table { border-collapse:collapse; width:100%; font-size:.92rem }
td,th { padding:6px 10px; border-bottom:1px solid var(--line); text-align:right }
td:first-child,th:first-child { text-align:left } summary { cursor:pointer; color:var(--soft) }
#tip { position:fixed; pointer-events:none; background:var(--card); border:1px solid var(--line);
  border-radius:6px; padding:5px 9px; font-size:.85rem; display:none }
"""

_JS = """
const tip = document.getElementById('tip');
function show(e, value, label) { tip.replaceChildren(); const b = document.createElement('strong');
  b.textContent = value; tip.append(b, ' ' + label); tip.style.display = 'block';
  tip.style.left = Math.min(e.clientX + 12, innerWidth - 190) + 'px';
  tip.style.top = (e.clientY - 38) + 'px'; }
document.querySelectorAll('svg[data-points]').forEach(svg => {
  const p = JSON.parse(svg.dataset.points), line = svg.querySelector('.cross');
  const dot = svg.querySelector('.dot');
  svg.addEventListener('pointermove', e => { const r = svg.getBoundingClientRect();
    const x = (e.clientX - r.left) * svg.viewBox.baseVal.width / r.width;
    const n = p.reduce((a, b) => Math.abs(b[0] - x) < Math.abs(a[0] - x) ? b : a);
    line.setAttribute('x1', n[0]); line.setAttribute('x2', n[0]); line.style.opacity = 1;
    dot.setAttribute('cx', n[0]); dot.setAttribute('cy', n[1]); dot.style.opacity = 1;
    show(e, n[3], svg.dataset.name + ' at ' + n[2]); });
  svg.addEventListener('pointerleave', () => { tip.style.display = 'none';
    line.style.opacity = 0; dot.style.opacity = 0; }); });
document.querySelectorAll('[data-tip]').forEach(m => {
  m.addEventListener('pointermove', e => show(e, m.dataset.value, m.dataset.tip));
  m.addEventListener('pointerleave', () => tip.style.display = 'none'); });
"""


def line_chart(
    xs: Sequence[float], ys: Sequence[float], name: str, x_label: str, colour: str = "--s1"
) -> str:
    """One measure over one axis, as inline SVG with a hover readout."""
    width, height, left, right, top, bottom = 820, 230, 56, 16, 12, 38
    x, y = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    if len(x) < 2:
        return "<p class=soft>Not enough data for a chart.</p>"
    if len(x) > 400:
        keep = np.linspace(0, len(x) - 1, 400).astype(int)
        x, y = x[keep], y[keep]
    pad = float(np.ptp(y)) * 0.08 or abs(float(y[0])) * 0.1 or 0.1
    y0, y1 = float(y.min()) - pad, float(y.max()) + pad
    x0, x1 = float(x.min()), float(x.max())
    px = left + (x - x0) / ((x1 - x0) or 1) * (width - left - right)
    py = top + (y1 - y) / (y1 - y0) * (height - top - bottom)
    grid = []
    for value in np.linspace(y0 + pad, y1 - pad, 4):
        gy = top + (y1 - value) / (y1 - y0) * (height - top - bottom)
        grid.append(
            f"<line class=axis x1={left} x2={width - right} y1={gy:.1f} y2={gy:.1f} />"
            f"<text x={left - 8} y={gy + 4:.1f} text-anchor=end>{value:.3g}</text>"
        )
    for value in np.linspace(x0, x1, 6):
        gx = left + (value - x0) / ((x1 - x0) or 1) * (width - left - right)
        grid.append(f"<text x={gx:.1f} y={height - 20} text-anchor=middle>{value:.4g}</text>")
    path = "M" + "L".join(f"{a:.1f},{b:.1f}" for a, b in zip(px, py, strict=True))
    points = [
        [round(float(a), 1), round(float(b), 1), f"{c:.4g}", f"{d:.3g}"]
        for a, b, c, d in zip(px, py, x, y, strict=True)
    ]
    return (
        f'<svg viewBox="0 0 {width} {height}" role=img aria-label="{escape(name)} chart" '
        f'data-name="{escape(name)}" data-points="{escape(json.dumps(points))}">{"".join(grid)}'
        f"<text x={(left + width) / 2} y={height - 3} text-anchor=middle>{escape(x_label)}</text>"
        f'<line class="axis cross" y1={top} y2={height - bottom} style="opacity:0"/>'
        f'<path class=mark stroke="var({colour})" d="{path}"/>'
        f'<circle class=dot r=5 fill="var({colour})" stroke="var(--card)" stroke-width=2 '
        'style="opacity:0"/></svg>'
    )


def bar_chart(items: Sequence[tuple[str, float]]) -> str:
    """Horizontal bars of percentages; bars left of the line are negative."""
    row, left, width = 34, 170, 820
    values = [v for _, v in items] or [0.0]
    low, high = min(0.0, *values), max(0.01, *values)
    scale = (width - left - 70) / (high - low)
    zero = left + 10 - low * scale
    out = []
    for k, (name, value) in enumerate(items):
        size = max(1.0, abs(value) * scale)
        x = zero if value >= 0 else zero - size
        label_x = zero + (size if value >= 0 else 0) + 8
        out.append(
            f"<text x={left - 8} y={k * row + 21} text-anchor=end>{escape(name)}</text>"
            f'<rect data-tip="of total drag, {escape(name)}" data-value="{value:.0%}" x={x:.1f} '
            f'y={k * row + 7} width={size:.1f} height=20 rx=4 fill="var(--s1)"/>'
            f"<text x={label_x:.1f} y={k * row + 21}>{value:.0%}</text>"
        )
    height = max(1, len(items)) * row + 6
    return (
        f'<svg viewBox="0 0 {width} {height}" role=img aria-label="Drag by region">'
        f"<line class=axis x1={zero:.1f} x2={zero:.1f} y1=0 y2={height} />{''.join(out)}</svg>"
    )


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in r) + "</tr>" for r in rows)
    return (
        "<details><summary>Show the numbers</summary><div class=scroll><table>"
        f"<tr>{head}</tr>{body}</table></div></details>"
    )


def build(
    name: str, result: AeroResult, picture: FlowPicture, sweep: Sequence[SweepPoint] = (),
    palette: str = "rainbow",
) -> str:  # fmt: skip
    """The whole report as HTML text."""
    buffer = io.BytesIO()
    solid = picture.labels > 0
    field_image(picture.ux, picture.uy, solid, picture.setup.u0, palette).save(buffer, "PNG")
    image = base64.b64encode(buffer.getvalue()).decode()
    tiles = (
        (f"{result.drag:.3f}", "drag coefficient"),
        (f"{result.downforce:+.3f}", "downforce coefficient"),
        (f"{result.pressure_drag / max(result.drag, 1e-9):.0%}", "of drag is pressure"),
        (f"{picture.setup.reynolds:,.0f}", "Reynolds number"),
    )
    sources = [(s.name, s.share) for s in drag_sources(result, picture)]
    steps = np.arange(1, len(picture.drag_history) + 1)
    skip = min(len(steps) // 5, 1500)  # the first gust of air says nothing useful
    settled = slice(skip, None)
    parts = [
        f"<h1>{escape(name)}</h1><p class=soft>Slipstream tunnel report, "
        f"{datetime.now():%d %b %Y}. Coefficients are based on body length.</p>",
        "<section class=tiles>"
        + "".join(f"<div><b>{a}</b><span>{b}</span></div>" for a, b in tiles)
        + "</section>",
        "<section><h2>Average air speed</h2><p class=soft>Air flows left to right.</p>"
        f'<img alt="Average air speed around {escape(name)}" '
        f'src="data:image/png;base64,{image}"></section>',
        "<section><h2>Why it got this number</h2>"
        + "".join(f"<p>{escape(w)}</p>" for w in why_result(result, name))
        + "</section>",
        "<section><h2>Where the drag comes from</h2><p class=soft>Share of total drag. A bar to "
        "the left means that area pulls the shape forward.</p>"
        + bar_chart(sources)
        + _table(["Region", "Share"], [[n, f"{v:.1%}"] for n, v in sources])
        + "</section>",
        "<section><h2>Drag while the tunnel ran</h2><p class=soft>Wiggles are swirls leaving "
        "the back.</p>"
        + line_chart(
            steps[settled].tolist(), picture.drag_history[settled].tolist(), "Drag", "tunnel step"
        )
        + "</section>",
    ]
    if len(sweep) > 1:
        a = [p.angle for p in sweep]
        parts.append(
            f"<section><h2>Angle sweep</h2><p class=soft>{escape(find_stall(sweep).message)}</p>"
            "<h2>Lift</h2>" + line_chart(a, [p.result.lift for p in sweep], "Lift", "angle, deg")
            + "<h2>Drag</h2>"
            + line_chart(a, [p.result.drag for p in sweep], "Drag", "angle, deg", "--s2")
            + _table(["Angle", "Lift", "Drag"], [
                [f"{p.angle:g}", f"{p.result.lift:.3f}", f"{p.result.drag:.3f}"] for p in sweep])
            + "</section>"
        )  # fmt: skip
    return (
        "<!DOCTYPE html><html lang=en><head><meta charset=utf-8>"
        '<meta name=viewport content="width=device-width,initial-scale=1">'
        f"<title>{escape(name)} - tunnel report</title><style>{_CSS}</style></head><body><main>"
        f"{''.join(parts)}</main><div id=tip></div><script>{_JS}</script></body></html>"
    )


def write(path: Path, *args: object, **kwargs: object) -> Path:
    path.write_text(build(*args, **kwargs), encoding="utf-8")  # type: ignore[arg-type]
    return path
