"""Publication facet grid: rows = groups, columns = consecutive slices."""

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go

from geobrain.render.slice_render import (
	_LINE,
	SCORE_VALUE_COLUMN,
	_colorbar_trace,
	_fill,
	_flatten,
	_gating,
	_value_map,
	auto_range,
	non_empty_groups,
	resolve_colorscale,
)
from geobrain.types import ColorStop, Geometry, Region, Ring, ScoreName, ScoreRecord, SliceMeta


def _region_traces(
	regions: list[Region],
	id2value: dict[int, float | None],
	zmin: float,
	zmax: float,
	stops: Sequence[ColorStop],
	selected: set[int],
	flat_color: str | None,
	xaxis: str,
	yaxis: str,
) -> tuple[list[dict[str, Any]], bool]:
	"""One publication panel's filled polygons, gated like the live view.

	Consecutive rings with the same fill share one trace (a NaN gap separates the
	polygons), which keeps the trace count, and so build time, low. Returns
	``(traces, static_mode)``.
	"""
	sel_active, static_mode = _gating(regions, selected, flat_color)
	runs: list[tuple[str, list[Ring]]] = []
	for region in regions:
		rid = int(region["rid"])
		fill = _fill(
			sel_active and rid not in selected,
			flat_color if static_mode else None,
			id2value.get(rid),
			stops,
			zmin,
			zmax,
		)
		if region["rings"]:
			if not runs or runs[-1][0] != fill:
				runs.append((fill, []))
			runs[-1][1].extend(region["rings"])
	# Plain dicts: add_traces validates them once, instead of twice via go.Scatter;
	# arrays skip plotly's slow per-item list validation.
	traces: list[dict[str, Any]] = []
	for fill, rings in runs:
		x, y = _flatten(rings, trailing_gap=False)
		traces.append(
			dict(
				type="scatter",
				x=x,
				y=y,
				xaxis=xaxis,
				yaxis=yaxis,
				mode="lines",
				fill="toself",
				fillcolor=fill,
				line=_LINE,
				hoverinfo="skip",
				showlegend=False,
			)
		)
	return traces, static_mode


# Anatomical direction at the low / high slice-index end of each orientation
# (Allen CCF: AP index grows posteriorly, DV ventrally, LR rightwards).
_INDEX_ENDS = {
	"coronal": ("anterior", "posterior"),
	"sagittal": ("left", "right"),
	"horizontal": ("dorsal", "ventral"),
}

_AXIS_TITLE = {
	"coronal": "Anteroposterior position relative to bregma (mm)",
	"sagittal": "Mediolateral position relative to bregma (mm)",
	"horizontal": "Dorsoventral position relative to bregma (mm)",
}


def _use_coords(slices: Sequence[SliceMeta]) -> bool:
	"""Whether slices are positioned by coordinate: only when every one has one."""
	return all(m["coordinate_mm"] is not None for m in slices)


def slices_in_range(slices: Sequence[SliceMeta], lo: float, hi: float) -> list[SliceMeta]:
	"""Slices whose position lies within ``lo``..``hi`` (either order, inclusive).

	Position is the bregma-relative coordinate when every slice has one, otherwise
	the slice index, the same rule as the figure's axis.
	"""
	lo, hi = sorted((lo, hi))
	use_coords = _use_coords(slices)

	def position(m: SliceMeta) -> float:
		coord = m["coordinate_mm"]
		return coord if use_coords and coord is not None else m["slice_index"]

	return [m for m in slices if lo <= position(m) <= hi]


def publication_figure(
	geometry: Geometry,
	scores: dict[str, list[ScoreRecord]],
	slices_meta: list[SliceMeta],
	score: ScoreName,
	colorscale: str,
	zmin: float | None,
	zmax: float | None,
	*,
	selected_rids: set[int] | None = None,
	flat_color: str | None = None,
	cell_px: int = 260,
) -> go.Figure:
	"""Facet grid for publication: rows = groups, columns = consecutive slices.

	One shared color scale, and one annotation axis under the whole grid with a
	tick per column: the bregma-relative coordinate when every slice has one,
	otherwise the slice index. ``scores`` maps group label -> score records
	(none, or all empty -> a single unlabelled row of plain atlas maps).
	"""
	from plotly.subplots import make_subplots

	populated = non_empty_groups(scores)  # empty groups get no row
	groups = list(populated) or [""]
	n_rows, n_cols = len(groups), len(slices_meta)
	orientation = geometry.get("orientation")
	dims = geometry["dims"]
	use_coords = _use_coords(slices_meta)

	# One range for every panel, or panels would not be comparable.
	value_col = SCORE_VALUE_COLUMN[score]
	value_maps = {g: _value_map(recs, value_col) for g, recs in populated.items()}
	all_vals = [v for m in value_maps.values() for v in m.values() if v is not None]
	zmin, zmax = auto_range(all_vals, zmin, zmax)

	fig = make_subplots(rows=n_rows, cols=n_cols, horizontal_spacing=0.004, vertical_spacing=0.015)
	stops = resolve_colorscale(colorscale)
	selected = selected_rids or set()
	traces: list[dict[str, Any]] = []
	any_static = False
	for i, group in enumerate(groups):
		id2value = value_maps.get(group, {})
		for j, meta in enumerate(slices_meta):
			regions = geometry.get("by_slice", {}).get(str(int(meta["slice_index"])), [])
			k = i * n_cols + j + 1  # make_subplots numbers axes row by row
			sfx = "" if k == 1 else k
			cell, static = _region_traces(
				regions, id2value, zmin, zmax, stops, selected, flat_color, f"x{sfx}", f"y{sfx}"
			)
			traces += cell
			any_static = any_static or static
	fig.add_traces(traces)  # one batch: row/col lookups per trace are slow
	has_colorbar = bool(all_vals) and not any_static
	colorbar = _colorbar_trace(zmin, zmax, stops, value_col) if has_colorbar else None

	cell_h = cell_px * dims["h"] / dims["w"]
	margin = dict(l=110, r=110 if colorbar else 20, t=20, b=110)
	height = round(n_rows * cell_h) + margin["t"] + margin["b"]
	width = n_cols * cell_px + margin["l"] + margin["r"]
	plot_h = height - margin["t"] - margin["b"]

	fig.update_xaxes(visible=False, constrain="domain", range=[0, dims["w"]])
	fig.update_yaxes(visible=False, constrain="domain", range=[dims["h"], 0])
	fig.for_each_yaxis(lambda ax: ax.update(scaleanchor=ax.anchor))  # lock aspect to own x

	if colorbar is not None:
		colorbar["marker"]["colorbar"].update(len=0.6, x=1.01)
		fig.add_trace(colorbar)

	fig.update_layout(
		width=width,
		height=height,
		margin=margin,
		paper_bgcolor="white",
		plot_bgcolor="white",
		showlegend=False,
		font=dict(family="Arial", size=14, color="#222"),
	)

	def px(n: float) -> float:  # pixels below the plot -> paper y
		return -n / plot_h

	paper = dict(xref="paper", yref="paper", showarrow=False)
	line = dict(type="line", xref="paper", yref="paper", line=dict(color="#222", width=1.5))
	annotations, shapes = [], []
	for i, group in enumerate(groups):
		if not group:
			continue
		dom = fig.layout[f"yaxis{i * n_cols + 1 if i else ''}"].domain
		# Group size: per-region n_animals peaks at it; frequency-only tables carry total_animals.
		n = max(
			(r.get("n_animals") or r.get("total_animals") or 0 for r in populated[group]), default=0
		)
		label = f"<b>{group}</b>" + (
			f"<br><span style='font-size:12px;color:#666'>n = {int(n)}</span>" if n else ""
		)
		x = -12 / (width - margin["l"] - margin["r"])
		annotations.append(dict(paper, x=x, y=sum(dom) / 2, text=label, xanchor="right"))

	y0 = px(8)
	shapes.append(dict(line, x0=0, x1=1, y0=y0, y1=y0))
	for j, meta in enumerate(slices_meta):
		x = sum(fig.layout[f"xaxis{j + 1 if j else ''}"].domain) / 2
		label = f"{meta['coordinate_mm']:+.2f}" if use_coords else str(meta["slice_index"])
		shapes.append(dict(line, x0=x, x1=x, y0=y0, y1=px(15)))
		annotations.append(dict(paper, x=x, y=px(19), text=label, yanchor="top"))
	title = _AXIS_TITLE.get(orientation, "Position (mm)") if use_coords else "Slice index"
	annotations.append(dict(paper, x=0.5, y=px(60), text=title, yanchor="top"))
	if orientation in _INDEX_ENDS:
		ends = _INDEX_ENDS[orientation]
		if slices_meta[0]["slice_index"] > slices_meta[-1]["slice_index"]:
			ends = ends[::-1]  # columns run high -> low index
		hint = dict(paper, y=px(60), yanchor="top", font=dict(size=12, color="#666"))
		annotations.append(dict(hint, x=0, xanchor="left", text=f"◀ {ends[0]}"))
		annotations.append(dict(hint, x=1, xanchor="right", text=f"{ends[1]} ▶"))
	fig.update_layout(annotations=annotations, shapes=shapes)
	return fig
