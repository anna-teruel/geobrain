"""Tests for geobrain.render: wire format, colors and the slice/publication figures."""

import math
from typing import Any

import numpy as np
import plotly.graph_objects as go
import pytest

from geobrain.render import slice_render as sr
from geobrain.render.publication import publication_figure, slices_in_range
from geobrain.types import ColorStop, Geometry, Region, ScoreName, ScoreRecord, SliceMeta

_RING = [[0, 0], [10, 0], [10, 10], [0, 10]]
_GEOMETRY: Geometry = {
	"by_slice": {
		"1": [
			{"rid": 315, "name": "Isocortex", "rings": [_RING]},
			{"rid": 997, "name": "root", "rings": [_RING, [[1, 1], [2, 1], [2, 2]]]},
		]
	},
	"dims": {"w": 20, "h": 20},
	"orientation": "coronal",
}


def _regions(fig: go.Figure) -> list[go.Scatter]:
	return [t for t in fig.data if t.fill == "toself"]


def _colorbars(fig: go.Figure) -> list[go.Scatter]:
	return [t for t in fig.data if t.marker and t.marker.showscale]


def _fig(
	records: list[ScoreRecord] | dict[str, list[ScoreRecord]],
	geometry: Geometry = _GEOMETRY,
	score: ScoreName = "density",
	zmin: float | None = None,
	zmax: float | None = None,
	**kw: Any,
) -> go.Figure:
	return sr.slice_figure(geometry, records, 1, score, "Viridis", zmin, zmax, **kw)


# --------------------------------------------------------------------------- #
# wire format
# --------------------------------------------------------------------------- #
def test_wire_format_exact() -> None:
	payload: Geometry = {
		"by_slice": {
			"3": [{"rid": 1, "name": "a", "rings": [[[0.04, 0.06], [1.0, 2.55], [-1, 0]]]}]
		},
		"dims": {"w": 5, "h": 5},
		"orientation": "coronal",
	}
	enc = sr.encode_geometry(payload)
	assert enc == {
		"v": 1,
		"scale": 10,
		"dims": {"w": 5, "h": 5},
		"orientation": "coronal",
		"names": {"1": "a"},
		"by_slice": {"3": [(1, "M0 1l10 25l-20 -26z")]},
	}


def _max_err(a: list[Region], b: list[Region]) -> float:
	return max(
		abs(p[k] - q[k])
		for ra, rb in zip(a, b)
		for ring_a, ring_b in zip(ra["rings"], rb["rings"])
		for p, q in zip(ring_a, ring_b)
		for k in (0, 1)
	)


def test_roundtrip() -> None:
	rng = np.random.default_rng(0)
	rings = [rng.uniform(-500, 500, (30, 2)).round(3).tolist() for _ in range(2)]
	payload: Geometry = {
		"by_slice": {
			"1": [
				{"rid": 2, "name": "x", "rings": rings},
				{"rid": 1, "name": "y", "rings": rings[:1]},
			],
			"0": [{"rid": 1, "name": "y", "rings": rings[1:]}],
		},
		"dims": {"w": 9, "h": 9},
		"orientation": "coronal",
	}
	enc = sr.encode_geometry(payload)
	dec = sr.decode_geometry(enc)
	assert list(dec["by_slice"]) == ["1", "0"]
	assert [r["rid"] for r in dec["by_slice"]["1"]] == [2, 1]
	assert [len(r["rings"]) for r in dec["by_slice"]["1"]] == [2, 1]
	assert (dec["dims"], dec["orientation"]) == (payload["dims"], payload["orientation"])
	assert dec["by_slice"]["1"][0]["name"] == "x"
	for si in payload["by_slice"]:
		assert _max_err(payload["by_slice"][si], dec["by_slice"][si]) <= 0.05 + 1e-9


def test_names_deduplicated() -> None:
	region: Region = {"rid": 7, "name": "n", "rings": [_RING]}
	payload: Geometry = {
		"by_slice": {"1": [region], "2": [region]},
		"dims": {"w": 1, "h": 1},
		"orientation": "coronal",
	}
	enc = sr.encode_geometry(payload)
	assert enc["names"] == {"7": "n"}
	assert all(len(e) == 2 and isinstance(e[1], str) for es in enc["by_slice"].values() for e in es)


def test_no_drift_on_long_ring() -> None:
	n = 5000
	ring = [[i * 0.0137, 100 + math.sin(i / 50) * 40.0173] for i in range(n)]
	payload: Geometry = {
		"by_slice": {"1": [{"rid": 1, "name": "a", "rings": [ring]}]},
		"dims": {"w": 1, "h": 1},
		"orientation": "coronal",
	}
	dec = sr.decode_geometry(sr.encode_geometry(payload))["by_slice"]["1"][0]["rings"][0]
	assert len(dec) == n
	assert abs(dec[-1][0] - ring[-1][0]) <= 0.05 and abs(dec[-1][1] - ring[-1][1]) <= 0.05


def test_rounding_is_half_up() -> None:
	payload: Geometry = {
		"by_slice": {"1": [{"rid": 1, "name": "a", "rings": [[[0.25, -0.25]]]}]},
		"dims": {"w": 1, "h": 1},
		"orientation": "coronal",
	}
	enc = sr.encode_geometry(payload)
	assert enc["by_slice"]["1"][0][1] == "M3 -2z"  # floor(x + 0.5), as Math.round


# --------------------------------------------------------------------------- #
# color_from_stops
# --------------------------------------------------------------------------- #
_STOPS: list[ColorStop] = [(0, (0, 0, 0)), (0.5, (100, 100, 100)), (1, (255, 255, 255))]


@pytest.mark.parametrize("value", [None, float("nan")])
def test_color_na(value: float | None) -> None:
	assert sr.color_from_stops(value, _STOPS, 0, 1) == "#d9d9d9"


def test_color_edge_cases() -> None:
	f = sr.color_from_stops
	assert f(5, _STOPS, 1, 1) == "rgb(100,100,100)"  # equal limits -> midpoint
	assert f(5, _STOPS, None, 1) == "rgb(100,100,100)"
	assert f(-9, _STOPS, 0, 1) == "rgb(0,0,0)"  # clamped
	assert f(9, _STOPS, 0, 1) == "rgb(255,255,255)"
	assert f(0.5, _STOPS, 0, 1) == "rgb(100,100,100)"  # exact stop
	assert f(0.25, _STOPS, 0, 1) == "rgb(50,50,50)"
	assert f(0.1, [(0, (0, 0, 0)), (1, (5, 5, 5))], 0, 1) == "rgb(1,1,1)"  # 0.5 rounds up


def test_color_matches_scale_endpoints() -> None:
	stops = sr.resolve_colorscale("Viridis")
	assert sr.color_from_stops(0, stops, 0, 1) == "rgb(%d,%d,%d)" % tuple(stops[0][1])
	assert sr.color_from_stops(1, stops, 0, 1) == "rgb(%d,%d,%d)" % tuple(stops[-1][1])


def test_unknown_colorscale_falls_back_to_aurora() -> None:
	assert sr.resolve_colorscale("no-such-scale") == sr.resolve_colorscale("Aurora")


# --------------------------------------------------------------------------- #
# slice_figure
# --------------------------------------------------------------------------- #
def test_one_trace_per_region_with_hover_and_customdata() -> None:
	fig = _fig([{"Region ID": 315, "density": 0.12345}])
	regions = _regions(fig)
	assert len(regions) == 2
	t = regions[0]
	assert t.text == "Region ID: 315<br>Region: Isocortex<br>density: 0.123"
	assert (t.hoverinfo, t.hoveron, t.mode) == ("text", "fills", "lines")
	assert t.line.shape == "spline" and t.line.smoothing == 0.6 and t.line.width == 0.7
	assert list(t.customdata) == [315] * 4 + [None]
	assert len(t.x) == 5 and np.isnan(t.x[-1])
	assert regions[1].text.endswith("density: n/a")
	assert list(regions[1].customdata) == [997] * 4 + [None] + [997] * 3 + [None]
	assert regions[1].fillcolor == "#d9d9d9"
	assert regions[0].fillcolor.startswith("rgb(")


def test_to_fixed_ties_round_away_from_zero() -> None:
	assert sr._to_fixed3(0.0625) == "0.063"
	assert sr._to_fixed3(-0.0625) == "-0.063"
	assert sr._to_fixed3(-0.0) == "0.000"


def test_geometry_axes_single_panel() -> None:
	fig = _fig([])
	assert fig.layout.xaxis.range == (0, 20) and fig.layout.yaxis.range == (20, 0)
	assert fig.layout.xaxis.constrain == "range" and fig.layout.yaxis.scaleanchor == "x"
	assert tuple(fig.layout.xaxis.domain) == (0, 1)


def test_no_colorbar_without_numeric_scores() -> None:
	assert not _colorbars(_fig([]))
	assert not _colorbars(_fig([{"Region ID": 315, "density": None}]))
	bars = _colorbars(_fig([{"Region ID": 315, "density": 1.0}], zmin=0, zmax=1))
	assert len(bars) == 1
	assert (bars[0].marker.cmin, bars[0].marker.cmax) == (0.0, 1.0)
	assert bars[0].marker.colorbar.title.text == "density"


def test_auto_range_for_density() -> None:
	fig = _fig([{"Region ID": 315, "density": 2.0}, {"Region ID": 997, "density": 6.0}])
	bar = _colorbars(fig)[0]
	assert (bar.marker.cmin, bar.marker.cmax) == (2.0, 6.0)
	assert [r.fillcolor for r in _regions(fig)][0] != [r.fillcolor for r in _regions(fig)][1]
	assert len(bar.marker.colorscale) == 21


def test_hover_label_uses_score_key_colorbar_uses_value_column() -> None:
	fig = _fig(
		[{"Region ID": 315, "relative_abundance_z": 1.0}], score="rel_abundance", zmin=-3, zmax=3
	)
	assert "rel_abundance: 1.000" in _regions(fig)[0].text
	assert _colorbars(fig)[0].marker.colorbar.title.text == "relative_abundance_z"


def test_selection_gating_flat_color_and_anti_flash() -> None:
	recs = [{"Region ID": 315, "density": 1.0}, {"Region ID": 997, "density": 0.0}]
	fig = _fig(recs, zmin=0, zmax=1, selected_rids={315})
	a, b = _regions(fig)
	assert a.fillcolor.startswith("rgb(") and b.fillcolor == "#d9d9d9"
	assert b.text.endswith("density: n/a")
	assert len(_colorbars(fig)) == 1

	flat = _fig(recs, zmin=0, zmax=1, selected_rids={315}, flat_color="#fa5252")
	a, b = _regions(flat)
	assert (a.fillcolor, b.fillcolor) == ("#fa5252", "#d9d9d9")
	assert not _colorbars(flat)

	# no selected region on this slice: gate dropped, colorbar and colors stay
	off = _fig(recs, zmin=0, zmax=1, selected_rids={1}, flat_color="#fa5252")
	assert all(r.fillcolor.startswith("rgb(") for r in _regions(off))
	assert len(_colorbars(off)) == 1


def test_side_by_side_panels() -> None:
	fig = _fig(
		{
			"control": [{"Region ID": 315, "density": 0.2}],
			"treated": [{"Region ID": 315, "density": 0.8}],
		}
	)
	regions = _regions(fig)
	assert len(regions) == 4
	assert [(t.xaxis, t.yaxis) for t in regions] == [("x", "y")] * 2 + [("x2", "y2")] * 2
	assert regions[0].text.startswith("Group: control<br>Region ID: 315")
	assert regions[0].fillcolor != regions[2].fillcolor
	assert [a.text for a in fig.layout.annotations] == ["control", "treated"]
	assert fig.layout.annotations[1].x == 0.75 and fig.layout.annotations[0].yanchor == "bottom"
	assert tuple(fig.layout.xaxis.domain) == pytest.approx((0.02 / 2, 0.98 / 2))
	assert tuple(fig.layout.xaxis2.domain) == pytest.approx((1.02 / 2, 1.98 / 2))
	assert fig.layout.xaxis2.matches == "x" and fig.layout.yaxis2.matches == "y"
	assert fig.layout.yaxis2.anchor == "x2" and fig.layout.xaxis2.visible is False
	bars = _colorbars(fig)
	assert len(bars) == 1 and (bars[0].marker.cmin, bars[0].marker.cmax) == (0.2, 0.8)


def test_empty_group_gets_no_panel() -> None:
	fig = _fig(
		{
			"control": [{"Region ID": 315, "density": 0.2}],
			"empty": [],
			"treated": [{"Region ID": 315, "density": 0.8}],
		}
	)
	assert [a.text for a in fig.layout.annotations] == ["control", "treated"]
	assert len(_regions(fig)) == 4 and "xaxis3" not in fig.layout


def test_all_empty_groups_is_a_plain_atlas_map() -> None:
	fig = _fig({"a": [], "b": []})
	plain = _fig([])
	assert len(fig.data) == len(plain.data) == 2
	assert not fig.layout.annotations and not _colorbars(fig)
	assert [t.text for t in fig.data] == [t.text for t in plain.data]


def test_slice_figures_untitled_when_all_groups_empty() -> None:
	meta: list[SliceMeta] = [{"slice_index": 1, "coordinate_mm": None}]
	((_, fig),) = sr.slice_figures(_GEOMETRY, meta, {"a": []}, "density", "Viridis", 0, 1)
	assert fig.layout.title.text is None


def test_empty_slice_has_no_traces() -> None:
	assert len(sr.slice_figure(_GEOMETRY, [], 99, "density", "Viridis", None, None).data) == 0


# --------------------------------------------------------------------------- #
# publication_figure
# --------------------------------------------------------------------------- #
def _grid_inputs(
	coords: list[float | None],
) -> tuple[Geometry, dict[str, list[ScoreRecord]], list[SliceMeta]]:
	ring = [[1, 1], [9, 1], [9, 7], [1, 7]]
	payload: Geometry = {
		"by_slice": {
			str(i): [{"rid": 1, "name": "a", "rings": [ring]}] for i in range(len(coords))
		},
		"dims": {"w": 10, "h": 8},
		"orientation": "coronal",
	}
	meta: list[SliceMeta] = [{"slice_index": i, "coordinate_mm": c} for i, c in enumerate(coords)]
	scores = {
		g: [{"Region ID": 1, "relative_abundance_z": v, "n_animals": 5}]
		for g, v in (("A", -1.0), ("B", 2.0))
	}
	return payload, scores, meta


def test_publication_figure_axis_labels() -> None:
	payload, scores, meta = _grid_inputs([1.5, 1.0, 0.5])
	fig = publication_figure(payload, scores, meta, "rel_abundance", "RdBu_r", -3, 3)
	texts = [a.text for a in fig.layout.annotations]
	assert {"+1.50", "+1.00", "+0.50", "◀ anterior", "posterior ▶"} <= set(texts)
	assert any(t.startswith("<b>A</b>") and "n = 5" in t for t in texts)
	assert any("bregma" in t for t in texts)


def test_publication_figure_skips_empty_groups() -> None:
	payload, scores, meta = _grid_inputs([1.5, 1.0])
	fig = publication_figure(
		payload,
		{"A": scores["A"], "empty": [], "B": scores["B"]},
		meta,
		"rel_abundance",
		"RdBu_r",
		-3,
		3,
	)
	texts = [a.text for a in fig.layout.annotations]
	assert not any("empty" in t for t in texts)
	assert len(_regions(fig)) == 4  # 2 groups x 2 slices
	plain = publication_figure(payload, {"empty": []}, meta, "rel_abundance", "RdBu_r", -3, 3)
	assert len(_regions(plain)) == 2 and not any(
		t.startswith("<b>") for t in (a.text for a in plain.layout.annotations)
	)


def test_publication_figure_falls_back_to_slice_index_without_bregma() -> None:
	payload, scores, meta = _grid_inputs([None, None])
	fig = publication_figure(payload, scores, meta, "rel_abundance", "RdBu_r", -3, 3)
	texts = [a.text for a in fig.layout.annotations]
	assert {"0", "1", "Slice index"} <= set(texts)


def test_publication_figure_n_from_total_animals() -> None:
	payload, scores, meta = _grid_inputs([1.5, 1.0])
	scores = {g: [{"Region ID": 1, "frequency": 0.5, "total_animals": 4}] for g in scores}
	fig = publication_figure(payload, scores, meta, "frequency", "RdBu_r", 0, 1)
	assert any("n = 4" in a.text for a in fig.layout.annotations)


def test_publication_same_fill_neighbours_share_one_trace() -> None:
	ring = [[0, 0], [1, 0], [1, 1]]
	payload: Geometry = {
		"by_slice": {"1": [{"rid": r, "name": str(r), "rings": [ring]} for r in (1, 2, 3)]},
		"dims": {"w": 1, "h": 1},
		"orientation": "coronal",
	}
	meta: list[SliceMeta] = [{"slice_index": 1, "coordinate_mm": None}]
	scores = {"g": [{"Region ID": 3, "density": 1.0}]}
	fig = publication_figure(payload, scores, meta, "density", "Viridis", 0, 1)
	fills = _regions(fig)
	assert fills[0].fillcolor == "#d9d9d9" and len(fills) == 2
	assert len(fills[0].x) == 7 and np.isnan(fills[0].x[3])  # two rings, NaN gap between


def test_publication_tolerates_non_numeric_scores() -> None:
	payload, _, meta = _grid_inputs([1.0])
	scores = {"g": [{"Region ID": 1, "density": "n/a"}]}
	fig = publication_figure(payload, scores, meta, "density", "Viridis", None, None)
	assert _regions(fig)[0].fillcolor == "#d9d9d9" and not _colorbars(fig)


# --------------------------------------------------------------------------- #
# slice_filename
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
	"orientation, coord, expected",
	[
		("coronal", 1.5, "brain_AP_+1.50mm"),
		("sagittal", -2.0, "brain_ML_-2.00mm"),
		("horizontal", 0.0, "brain_DV_+0.00mm"),
	],
)
def test_slice_filename_with_coordinate(orientation: str, coord: float, expected: str) -> None:
	assert sr.slice_filename("brain", orientation, coord, 7) == expected


def test_slice_filename_falls_back_to_index_without_orientation() -> None:
	assert sr.slice_filename("brain", None, 1.5, 7) == "brain_slice7"


def test_slice_filename_falls_back_to_index_without_coordinate() -> None:
	assert sr.slice_filename("brain", "coronal", None, 7) == "brain_slice7"


def test_slice_figures_yields_named_figure_per_slice() -> None:
	slices: list[SliceMeta] = [
		{"slice_index": 1, "coordinate_mm": 1.5},
		{"slice_index": 2, "coordinate_mm": None},
	]
	out = list(sr.slice_figures(_GEOMETRY, slices, [], "density", "Viridis", 0, 1, basename="b"))
	assert [name for name, _ in out] == ["b_AP_+1.50mm", "b_slice2"]
	assert all(isinstance(fig, go.Figure) for _, fig in out)


# --------------------------------------------------------------------------- #
# slices_in_range
# --------------------------------------------------------------------------- #
def _metas(coords: list[float | None]) -> list[SliceMeta]:
	return [{"slice_index": 10 * i, "coordinate_mm": c} for i, c in enumerate(coords, start=1)]


def _indices(metas: list[SliceMeta]) -> list[int]:
	return [m["slice_index"] for m in metas]


def test_slices_in_range_uses_coordinates() -> None:
	assert _indices(slices_in_range(_metas([-1.0, 0.0, 1.0]), -0.5, 1.0)) == [20, 30]


def test_slices_in_range_falls_back_to_index_without_every_coordinate() -> None:
	assert _indices(slices_in_range(_metas([-1.0, None, 1.0]), 15, 30)) == [20, 30]


def test_slices_in_range_accepts_reversed_bounds() -> None:
	assert _indices(slices_in_range(_metas([-1.0, 0.0, 1.0]), 1.0, -0.5)) == [20, 30]
