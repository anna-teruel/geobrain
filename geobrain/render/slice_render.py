"""Brain-slice rendering shared by the app and the Python API.

``slice_figure`` builds the same trace structure as the browser renderer
(``app/assets/render.js``: ``buildFigure``), so the two can be compared
trace-by-trace. ``encode_geometry`` / ``decode_geometry`` define the compact
wire format the browser store receives.
"""

import math
import re
from collections.abc import Iterable, Iterator, Sequence
from decimal import ROUND_HALF_UP, Decimal
from numbers import Real
from typing import Any, TypeGuard

import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.exceptions import PlotlyError

from geobrain.render.colormaps import resolve_name
from geobrain.types import (
	ColorStop,
	Dims,
	EncodedGeometry,
	Geometry,
	Region,
	Ring,
	ScoreName,
	ScoreRecord,
	SliceMeta,
)

SCORE_VALUE_COLUMN: dict[ScoreName, str] = {
	"rel_abundance": "relative_abundance_z",
	"frequency": "frequency",
	"density": "density",
}

SCORE_DEFAULT_RANGE: dict[ScoreName, tuple[float | None, float | None]] = {
	"rel_abundance": (-3.0, 3.0),
	"frequency": (0.0, 1.0),
	"density": (None, None),
}

NA_COLOR = "#d9d9d9"
_LINE: dict[str, Any] = dict(
	color="rgba(255,255,255,0.95)", width=0.7, shape="spline", smoothing=0.6
)


# --- wire format -------------------------------------------------------------

_WIRE_VERSION = 1
_PIXEL_SCALE = 10  # 0.1 px grid (max error 0.05 px)


def _q(v: float, scale: int) -> int:
	"""Round half up."""
	return math.floor(v * scale + 0.5)


def _encode_rings(rings: Iterable[Ring], scale: int) -> str:
	out: list[str] = []
	for ring in rings:
		pts = [(_q(x, scale), _q(y, scale)) for x, y in ring]
		if not pts:
			continue
		out.append(f"M{pts[0][0]} {pts[0][1]}")
		px, py = pts[0]
		for x, y in pts[1:]:
			out.append(f"l{x - px} {y - py}")
			px, py = x, y
		out.append("z")
	return "".join(out)


def encode_geometry(payload: Geometry) -> EncodedGeometry:
	"""Compact, JSON-friendly form of a geometry payload (format v1).

	``{"v": 1, "scale": S, "dims", "orientation", "names": {rid: name},
	"by_slice": {slice: [[rid, path], ...]}}``. ``path`` holds every ring of the
	region as ``M{x} {y}`` + ``l{dx} {dy}`` per further point + ``z``, all
	integers: coordinates are first rounded to ``round(coord * S)`` (S=10, a
	0.1 px grid) and only then delta-encoded.
	"""
	scale = _PIXEL_SCALE
	names: dict[str, str] = {}
	by_slice: dict[str, list[tuple[int, str]]] = {}
	for si, regions in payload["by_slice"].items():
		entries: list[tuple[int, str]] = []
		for region in regions:
			rid = region["rid"]
			names.setdefault(str(rid), region.get("name") or str(rid))
			entries.append((rid, _encode_rings(region["rings"], scale)))
		by_slice[str(si)] = entries
	return {
		"v": _WIRE_VERSION,
		"scale": scale,
		"dims": payload["dims"],
		"orientation": payload["orientation"],
		"names": names,
		"by_slice": by_slice,
	}


_RING_RE = re.compile(r"M(-?\d+) (-?\d+)((?:l-?\d+ -?\d+)*)z")
_STEP_RE = re.compile(r"l(-?\d+) (-?\d+)")


def _decode_rings(path: str, scale: int) -> list[Ring]:
	rings: list[Ring] = []
	for m in _RING_RE.finditer(path):
		x, y = int(m.group(1)), int(m.group(2))
		ring = [[x / scale, y / scale]]
		for dx, dy in _STEP_RE.findall(m.group(3)):
			x += int(dx)
			y += int(dy)
			ring.append([x / scale, y / scale])
		rings.append(ring)
	return rings


def decode_geometry(encoded: EncodedGeometry) -> Geometry:
	"""Inverse of :func:`encode_geometry`, up to the quantization of the format."""
	scale = encoded["scale"]
	names = encoded["names"]
	by_slice: dict[str, list[Region]] = {
		si: [
			{"rid": rid, "name": names.get(str(rid), str(rid)), "rings": _decode_rings(path, scale)}
			for rid, path in entries
		]
		for si, entries in encoded["by_slice"].items()
	}
	return {"by_slice": by_slice, "dims": encoded["dims"], "orientation": encoded["orientation"]}


# --- color -------------------------------------------------------------------


def _parse_rgb(rgb: str) -> tuple[int, int, int]:
	inside = rgb[rgb.index("(") + 1 : rgb.index(")")]
	r, g, b = (round(float(p)) for p in inside.split(","))
	return r, g, b


def resolve_colorscale(name: str | None, n: int = 21) -> list[ColorStop]:
	"""Resolve a named Plotly colorscale to ``[[t, [r, g, b]], ...]`` stops.

	Sampling to evenly-spaced RGB stops lets the browser interpolate fill colors
	without shipping Plotly's colorscale machinery. Handles the ``_r`` reversed
	suffix and falls back to Aurora for unknown names.
	"""
	name = name or "RdBu_r"
	reverse = name.endswith("_r")
	base = resolve_name(name[:-2] if reverse else name)
	points = [i / (n - 1) for i in range(n)]

	try:
		colors = sample_colorscale(base, points, colortype="rgb")
	except PlotlyError:  # unknown colorscale name
		colors = sample_colorscale(resolve_name("Aurora"), points, colortype="rgb")
		reverse = False

	if reverse:
		colors = colors[::-1]

	return [(points[i], _parse_rgb(c)) for i, c in enumerate(colors)]


def is_num(v: object) -> TypeGuard[float]:
	"""A real number (numpy scalars included) that is not NaN."""
	return isinstance(v, Real) and not math.isnan(v)


def color_from_stops(
	value: float | None, stops: Sequence[ColorStop], vmin: float | None, vmax: float | None
) -> str:
	"""Port of ``colorFromStops`` in render.js; yields the identical string."""
	if not is_num(value):
		return NA_COLOR
	if not is_num(vmin) or not is_num(vmax) or vmax == vmin:
		t = 0.5
	else:
		t = max(0.0, min(1.0, (value - vmin) / (vmax - vmin)))
	for i in range(len(stops) - 1):
		p0, c0 = stops[i]
		p1, c1 = stops[i + 1]
		if p0 <= t <= p1:
			f = 0 if p1 == p0 else (t - p0) / (p1 - p0)
			r, g, b = (math.floor(c0[k] + f * (c1[k] - c0[k]) + 0.5) for k in range(3))
			return f"rgb({r},{g},{b})"
	r, g, b = stops[-1][1]
	return f"rgb({r},{g},{b})"


def auto_range(
	values: Iterable[float | None], zmin: float | None, zmax: float | None
) -> tuple[float, float]:
	"""Fill missing color limits from the data, mirroring ``autoRange`` in render.js."""
	if zmin is not None and zmax is not None:
		return zmin, zmax
	nums = [float(v) for v in values if is_num(v)]
	if not nums:
		lo, hi = 0.0, 1.0
	else:
		lo, hi = min(nums), max(nums)
		if lo == hi:
			hi = lo + 1.0
	return (lo if zmin is None else zmin, hi if zmax is None else zmax)


def _to_fixed3(v: float) -> str:
	"""JS ``Number.prototype.toFixed(3)`` (ties away from zero on the exact value)."""
	if v == 0:
		v = 0.0
	return format(Decimal(v).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP), "f")


def _value_map(records: Iterable[ScoreRecord], value_col: str) -> dict[int, float | None]:
	"""``{region id: value or None}``, like ``buildValueMap`` in render.js."""
	out: dict[int, float | None] = {}
	for row in records:
		rid = row.get("Region ID")
		if rid is None:
			continue
		try:
			v = float(row[value_col])
		except (KeyError, TypeError, ValueError):
			v = None
		out[int(rid)] = v if is_num(v) else None
	return out


def _colorbar_trace(
	zmin: float, zmax: float, stops: Sequence[ColorStop], title: str
) -> dict[str, Any]:
	scale = [[s[0], f"rgb({s[1][0]},{s[1][1]},{s[1][2]})"] for s in stops]
	return dict(
		type="scatter",
		x=[None, None],
		y=[None, None],
		mode="markers",
		marker=dict(
			size=0,
			color=[
				0,
				1,
			],  # inert: the scale comes from cmin/cmax (a constant keeps browser redraws cheap)
			colorscale=scale,
			cmin=zmin,
			cmax=zmax,
			showscale=True,
			colorbar=dict(title=dict(text=title, side="right"), thickness=14, len=0.85),
		),
		hoverinfo="skip",
		showlegend=False,
	)


# --- slice figure ------------------------------------------------------------


def _gating(
	regions: Iterable[Region], selected: set[int], flat_color: str | None
) -> tuple[bool, bool]:
	"""``(sel_active, static_mode)``; the gate is dropped when no selected region is on the slice."""
	sel_active = bool(selected) and any(int(r["rid"]) in selected for r in regions)
	return sel_active, flat_color is not None and sel_active


def _fill(
	gated: bool,
	flat_color: str | None,
	value: float | None,
	stops: Sequence[ColorStop],
	vmin: float,
	vmax: float,
) -> str:
	"""Grey when gated out, else ``flat_color`` if set (static mode), else the colormap."""
	if gated:
		return NA_COLOR
	return flat_color if flat_color is not None else color_from_stops(value, stops, vmin, vmax)


_NAN_ROW = np.full((1, 2), np.nan)


def _flatten(rings: Iterable[Ring], trailing_gap: bool) -> tuple[np.ndarray, np.ndarray]:
	"""Rings stacked into ``(x, y)`` with a NaN gap between them (and after the last if asked)."""
	parts = [p for ring in rings for p in (np.asarray(ring, dtype=float).reshape(-1, 2), _NAN_ROW)]
	xy = np.concatenate(parts if trailing_gap else parts[:-1]) if parts else np.empty((0, 2))
	return xy[:, 0], xy[:, 1]


def _axis(panel: int) -> str:
	"""Axis suffix of a panel: ``""`` for the first (``x``/``y``), then ``"2"``, ``"3"``, ..."""
	return str(panel + 1) if panel else ""


def _outline(region: Region) -> dict[str, Any]:
	"""The panel-independent part of a region trace: its rings and ``customdata``."""
	rid = int(region["rid"])
	x, y = _flatten(region["rings"], trailing_gap=True)
	cd = [c for ring in region["rings"] for c in [*[rid] * len(ring), None]]
	return dict(x=x, y=y, customdata=cd)


def _region_trace(outline: dict[str, Any], panel: int, fill: str, text: str) -> dict[str, Any]:
	axis = _axis(panel)
	return dict(
		type="scatter",
		**outline,
		xaxis=f"x{axis}",
		yaxis=f"y{axis}",
		mode="lines",
		fill="toself",
		fillcolor=fill,
		line=_LINE,
		text=text,
		hoverinfo="text",
		hoveron="fills",
		showlegend=False,
	)


def _layout(dims: Dims, labels: list[str | None], title: str | None) -> dict[str, Any]:
	"""Panels side by side with equal width; every extra panel's axes match the first's."""
	n = len(labels)
	layout: dict[str, Any] = dict(
		title=title,
		paper_bgcolor="white",
		plot_bgcolor="white",
		margin=dict(l=10, r=10, t=40, b=10),
		hovermode="closest",
		xaxis=dict(visible=False, range=[0, dims["w"]], constrain="range", domain=[0, 1]),
		yaxis=dict(visible=False, range=[dims["h"], 0], scaleanchor="x", constrain="range"),
		annotations=[],
	)
	if n == 1:
		return layout
	for p, label in enumerate(labels):
		domain = [(p + 0.02) / n, (p + 0.98) / n]
		if p == 0:
			layout["xaxis"]["domain"] = domain
		else:
			layout[f"xaxis{p + 1}"] = dict(visible=False, matches="x", domain=domain)
			layout[f"yaxis{p + 1}"] = dict(visible=False, matches="y", anchor=f"x{p + 1}")
		layout["annotations"].append(
			dict(
				text=label,
				showarrow=False,
				xref="paper",
				yref="paper",
				x=(p + 0.5) / n,
				y=1,
				yanchor="bottom",
				font=dict(size=13),
			)
		)
	return layout


def non_empty_groups(
	score_records: list[ScoreRecord] | dict[str, list[ScoreRecord]],
) -> dict[str | None, list[ScoreRecord]]:
	"""Normalise render input to ``{group: records}`` without empty groups.

	A group with no records gets no panel, grid slot or title. A plain record
	list is the single group ``None``. If every group is empty (or the list is),
	the result is ``{}``: callers treat that exactly like no score records, i.e.
	a plain atlas map. Mirrors ``panelGroups`` in render.js.
	"""
	groups = score_records if isinstance(score_records, dict) else {None: score_records}
	return {g: records for g, records in groups.items() if records}


def slice_figure(
	geometry: Geometry,
	score_records: list[ScoreRecord] | dict[str, list[ScoreRecord]],
	slice_index: int,
	score: ScoreName,
	colorscale: str,
	zmin: float | None,
	zmax: float | None,
	title: str | None = None,
	*,
	selected_rids: set[int] | None = None,
	flat_color: str | None = None,
) -> go.Figure:
	"""Render one slice; the ``data`` matches the browser's ``buildFigure``.

	One scatter trace per region per panel (hover text, ``customdata``, spline
	outline), gated like the live view: ``selected_rids`` greys every other region
	(unless none is on this slice), ``flat_color`` replaces the colormap for the
	selected regions and drops the colorbar. ``score_records`` is one group's
	records, or ``{group: records}`` to draw the groups side by side as panels
	sharing one color range (empty groups are skipped). Export-only presentation: title, white background,
	margins.
	"""
	value_col = SCORE_VALUE_COLUMN[score]
	panels = non_empty_groups(score_records) or {None: []}  # no records: one plain panel
	labels = list(panels)
	value_maps = [_value_map(records, value_col) for records in panels.values()]
	vmin, vmax = auto_range([v for m in value_maps for v in m.values()], zmin, zmax)

	regions = geometry.get("by_slice", {}).get(str(int(slice_index)), [])
	stops = resolve_colorscale(colorscale)
	selected = set(selected_rids or ())
	sel_active, static_mode = _gating(regions, selected, flat_color)
	panel_flat = flat_color if static_mode else None
	outlines = [_outline(region) for region in regions]  # shared by every panel

	# Plotly takes one fillcolor and one hover text per trace, so every region of
	# every panel is its own trace (panel-major order, as in render.js).
	traces = []
	for p, (label, vmap) in enumerate(zip(labels, value_maps)):
		group_txt = f"Group: {label}<br>" if len(labels) > 1 else ""
		for region, outline in zip(regions, outlines):
			rid = int(region["rid"])
			gated = sel_active and rid not in selected
			value = None if gated else vmap.get(rid)
			fill = _fill(gated, panel_flat, value, stops, vmin, vmax)
			v_txt = _to_fixed3(value) if is_num(value) else "n/a"
			text = f"{group_txt}Region ID: {rid}<br>Region: {region['name']}<br>{score}: {v_txt}"
			traces.append(_region_trace(outline, p, fill, text))

	# No bar in flat mode (colormap off) or when no panel has a number to scale.
	has_values = any(is_num(v) for m in value_maps for v in m.values())
	if regions and not static_mode and has_values:
		traces.append(_colorbar_trace(vmin, vmax, stops, value_col))

	fig = go.Figure()
	fig.add_traces(traces)
	fig.update_layout(_layout(geometry["dims"], labels, title))
	return fig


_ORIENTATION_AXIS: dict[str, str] = {"coronal": "AP", "sagittal": "ML", "horizontal": "DV"}


def slice_filename(
	name: str, orientation: str | None, coordinate_mm: float | None, slice_index: int
) -> str:
	"""Build a per-slice export filename embedding the slice coordinate.

	Uses the axis implied by the slicing orientation (coronal->AP, sagittal->ML,
	horizontal->DV), e.g. ``brain_slice_AP_+1.50mm``. Falls back to the slice
	index when orientation or coordinate is unavailable (e.g. a loaded geometry file without coordinates).
	"""
	axis = _ORIENTATION_AXIS.get(orientation) if orientation is not None else None
	if axis is not None and coordinate_mm is not None:
		return f"{name}_{axis}_{float(coordinate_mm):+.2f}mm"
	return f"{name}_slice{slice_index}"


def slice_figures(
	geometry: Geometry,
	slices: Sequence[SliceMeta],
	score_records: list[ScoreRecord] | dict[str, list[ScoreRecord]],
	score: ScoreName,
	colorscale: str,
	zmin: float | None,
	zmax: float | None,
	*,
	basename: str = "brain_slice",
	selected_rids: set[int] | None = None,
	flat_color: str | None = None,
) -> Iterator[tuple[str, go.Figure]]:
	"""Render every slice, yielding ``(filename without extension, figure)``.

	Figures are built lazily, one per iteration, so a caller can report progress
	or write each one out before the next is rendered. Titled ``"<score> - slice
	<index>"`` when there are score records, untitled (plain atlas) otherwise.
	"""
	has_records = bool(non_empty_groups(score_records))
	for meta in slices:
		slice_index = int(meta["slice_index"])
		fig = slice_figure(
			geometry=geometry,
			score_records=score_records,
			slice_index=slice_index,
			score=score,
			colorscale=colorscale,
			zmin=zmin,
			zmax=zmax,
			title=f"{score} - slice {slice_index}" if has_records else None,
			selected_rids=selected_rids,
			flat_color=flat_color,
		)
		name = slice_filename(
			basename, geometry.get("orientation"), meta["coordinate_mm"], slice_index
		)
		yield name, fig
