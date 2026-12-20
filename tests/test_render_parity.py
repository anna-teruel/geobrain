"""Parity between the Python API (``slice_figure``) and the browser renderer.

``app/assets/render.js`` (``buildFigure``) is run in Node on the same inputs as
``slice_render.slice_figure`` and the resulting figures are compared trace by
trace, so the two cannot drift apart. The Python side gets the raw geometry
payload, the browser the compact wire format (``encode_geometry``), which also
covers the wire format end to end.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Never, TypedDict

import numpy as np
import plotly.graph_objects as go
import pytest

import geobrain
from geobrain.render import slice_render as sr
from geobrain.types import Dims, Geometry, Region, ScoreName, ScoreRecord, SliceMeta

pytestmark = pytest.mark.skipif(
	shutil.which("node") is None, reason="node is not installed (needed to run render.js)"
)

RENDER_JS = Path(geobrain.__file__).parent / "app" / "assets" / "render.js"
COMBINED = "All (mean)"
TOL = 0.05 + 1e-9  # wire format grid is 0.1 px

# Node driver: loads render.js in a vm context with just enough DOM to survive its
# top-level listeners, runs every case, prints JSON (typed arrays -> arrays, NaN -> null).
_NODE_DRIVER = r"""
const fs = require("fs");
const vm = require("vm");
const noop = () => {};
const ctx = { document: { addEventListener: noop, querySelectorAll: () => [], getElementById: () => null }, console };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), ctx, { filename: "render.js" });
const ns = ctx.window.dash_clientside.geobrain;
const job = JSON.parse(fs.readFileSync(0, "utf8"));
const plain = (_, v) => (ArrayBuffer.isView(v) ? Array.from(v) : v);
const out = { figures: {}, decoded: {} };
for (const [id, a] of Object.entries(job.figures)) out.figures[id] = ns.buildFigure(...a);
for (const [id, d] of Object.entries(job.decode)) {
	out.decoded[id] = Object.fromEntries(d.slices.map((s) => [s, ns.decodeSlice(d.geometry, s)]));
}
process.stdout.write(JSON.stringify(out, plain));
"""

# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #


def _poly(cx: float, cy: float, r: float, n: int = 7) -> list[list[float]]:
	"""Irregular polygon with non-integer, non-grid coordinates."""
	pts: list[list[float]] = []
	for i in range(n):
		a = 2 * math.pi * i / n
		k = 1 + 0.13 * math.sin(3 * a + cx)
		pts.append(
			[
				round(cx + r * k * math.cos(a) + 0.0137 * i, 4),
				round(cy + r * k * math.sin(a) - 0.0211 * i, 4),
			]
		)
	return pts


def _payload(dims: Dims) -> Geometry:
	def regions(shift: float) -> list[Region]:
		return [
			{"rid": 315, "name": "Isocortex", "rings": [_poly(20 + shift, 20, 9)]},
			# multi-ring region (two islands) and one with a hole-like inner ring
			{
				"rid": 672,
				"name": "Caudoputamen",
				"rings": [_poly(50 + shift, 20, 7), _poly(70, 30 + shift, 4)],
			},
			{
				"rid": 8,
				"name": "Basic cell groups",
				"rings": [_poly(30, 50 + shift, 12), _poly(30, 50 + shift, 4, 5)],
			},
			{"rid": 997, "name": "root <&> region", "rings": [_poly(75, 60, 8, 9)]},
		]

	return {
		"by_slice": {"10": regions(0.0), "20": regions(3.3)[:3], "30": regions(1.1)},
		"dims": dims,
		"orientation": "coronal",
	}


_DIMS = _payload({"w": 100, "h": 80})
_SLICES: list[SliceMeta] = [
	{"slice_index": 10, "coordinate_mm": 1.1},
	{"slice_index": 20, "coordinate_mm": 0.0},
	{"slice_index": 30, "coordinate_mm": -1.1},
]


def _recs(**by_rid: float | None) -> list[ScoreRecord]:
	return [
		{
			"Region ID": rid,
			"relative_abundance_z": z,
			"frequency": None if z is None else abs(z) / 4,
			"density": None if z is None else abs(z) * 3.14159 + 0.0005,
		}
		for rid, z in by_rid.items()
	]


_SCORES = {
	"control": _recs(**{"315": 1.234567, "672": -0.5, "8": 2.9995, "997": 0.0}),
	"treated": _recs(**{"315": -2.0, "672": 0.25, "8": None, "997": 1.0005}),
	COMBINED: _recs(**{"315": -0.4, "672": -0.1, "8": 2.9, "997": 0.5}),
}
# int keys through **: build explicitly instead
_SCORES = {
	g: [{**r, "Region ID": int(r["Region ID"])} for r in recs] for g, recs in _SCORES.items()
}
# NA / missing values: a None, a missing key, a string, and a region with no row at all
_NA_SCORES: dict[str, list[ScoreRecord]] = {
	"control": [
		{"Region ID": 315, "relative_abundance_z": 1.5, "frequency": 0.5, "density": 2.0},
		{"Region ID": 672, "relative_abundance_z": None, "frequency": None, "density": None},
		{"Region ID": 8, "frequency": 0.1},
		{"Region ID": 997, "relative_abundance_z": "n/a", "frequency": "", "density": "x"},
	]
}


class Case(TypedDict):
	geometry: Geometry
	scores: dict[str, list[ScoreRecord]]
	group: str
	score: ScoreName
	colorscale: str
	zmin: float | None
	zmax: float | None
	pos: int
	selected: list[int]
	flat: str | None  # flat color, applied when set
	static_color: str


def _case(**kw: Any) -> Case:
	base = Case(
		geometry=_DIMS,
		scores=_SCORES,
		group="control",
		score="rel_abundance",
		colorscale="Viridis",
		zmin=-3.0,
		zmax=3.0,
		pos=0,
		selected=[],
		flat=None,
		static_color="#fa5252",
	)
	return Case(**{**base, **kw})


CASES = {
	"single_group": _case(),
	"single_group_slice2": _case(pos=1, score="frequency", zmin=0.0, zmax=1.0),
	"side_by_side": _case(group="Side by side"),
	"specific_group_of_several": _case(group="treated", pos=2),
	"combined_group": _case(group=COMBINED),
	"selection_gating": _case(selected=[315, 8]),
	"flat_color_with_selection": _case(selected=[672], flat="#2f9e44"),
	"flat_color_without_selection": _case(flat="#2f9e44"),
	"anti_flash_selection_off_slice": _case(pos=1, selected=[997], flat="#2f9e44"),
	"selection_side_by_side": _case(group="Side by side", selected=[315]),
	"density_auto_range": _case(score="density", zmin=None, zmax=None),
	"density_auto_range_side_by_side": _case(
		score="density", zmin=None, zmax=None, group="Side by side"
	),
	"density_half_open_range": _case(score="density", zmin=None, zmax=7.5),
	"na_and_missing_values": _case(scores=_NA_SCORES, group="control", zmin=None, zmax=None),
	"all_na_density": _case(
		scores={"control": [{"Region ID": 315, "density": None}]},
		score="density",
		zmin=None,
		zmax=None,
	),
	"side_by_side_with_empty_group": _case(
		group="Side by side", scores={"control": _SCORES["control"], "empty": [], **_SCORES}
	),
	"all_empty_side_by_side": _case(group="Side by side", scores={"a": [], "b": [], COMBINED: []}),
	"no_scores": _case(scores={}, group="control"),
	"no_scores_flat_selection": _case(scores={}, group="control", selected=[315], flat="#2f9e44"),
	"reversed_colorscale": _case(colorscale="RdBu_r"),
	"custom_colorscale": _case(colorscale="Aurora", group="Side by side"),
	"equal_limits": _case(zmin=1.0, zmax=1.0),
	"empty_slice": _case(pos=1, geometry={**_DIMS, "by_slice": {"10": [], "20": [], "30": []}}),
}


def _js_args(c: Case) -> list[object]:
	enc = sr.encode_geometry(c["geometry"])
	return [
		c["pos"],
		c["score"],
		c["group"],
		sr.resolve_colorscale(c["colorscale"]),
		c["zmin"],
		c["zmax"],
		enc,
		c["scores"],
		_SLICES,
		False,
		c["selected"],
		c["flat"] or c["static_color"],
		c["flat"] is not None,
		sr.SCORE_VALUE_COLUMN,
	]


def _py_figure(c: Case) -> go.Figure:
	if c["group"] == "Side by side":  # panelGroups in render.js
		records = {g: r for g, r in c["scores"].items() if g != COMBINED}
	else:
		records = c["scores"].get(c["group"]) or next(iter(c["scores"].values()), [])
	return sr.slice_figure(
		c["geometry"],
		records,
		_SLICES[c["pos"]]["slice_index"],
		c["score"],
		c["colorscale"],
		c["zmin"],
		c["zmax"],
		selected_rids=set(c["selected"]),
		flat_color=c["flat"],
	)


@pytest.fixture(scope="module")
def node_out(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
	"""One Node process for every case; returns its parsed JSON output."""
	driver = tmp_path_factory.mktemp("render_parity") / "driver.js"
	driver.write_text(_NODE_DRIVER)
	job = {
		"figures": {k: _js_args(c) for k, c in CASES.items()},
		"decode": {
			"dims": {"geometry": sr.encode_geometry(_DIMS), "slices": ["10", "20", "30", "999"]}
		},
	}
	proc = subprocess.run(
		["node", str(driver), str(RENDER_JS)],
		input=json.dumps(job),
		capture_output=True,
		text=True,
		timeout=60,
	)
	assert proc.returncode == 0, proc.stderr
	return json.loads(proc.stdout)


# --------------------------------------------------------------------------- #
# comparison helpers
# --------------------------------------------------------------------------- #


def _plain(v: Any) -> Any:
	"""numpy / tuples / NaN -> JSON-like python (NaN -> None)."""
	if isinstance(v, np.ndarray):
		return [_plain(x) for x in v.tolist()]
	if isinstance(v, np.generic):
		return _plain(v.item())
	if isinstance(v, dict):
		return {k: _plain(x) for k, x in v.items()}
	if isinstance(v, (list, tuple)):
		return [_plain(x) for x in v]
	if isinstance(v, float) and math.isnan(v):
		return None
	return v


def _fail(case: str, where: str, key: str, py: object, js: object) -> Never:
	pytest.fail(f"[{case}] {where} key {key!r}: python={py!r} browser={js!r}")


def _compare_coords(
	case: str, where: str, key: str, py: list[float | None], js: list[float | None]
) -> None:
	if len(py) != len(js):
		_fail(case, where, key, f"len {len(py)}", f"len {len(js)}")
	for i, (a, b) in enumerate(zip(py, js)):
		if (a is None) != (b is None):
			_fail(case, where, key, f"gap mismatch at {i}: {a}", b)
		if a is not None and b is not None and abs(a - b) > TOL:
			_fail(case, where, key, f"[{i}]={a}", f"[{i}]={b} (tol {TOL})")


def _compare_traces(
	case: str, py_data: list[dict[str, Any]], js_data: list[dict[str, Any]]
) -> None:
	assert len(py_data) == len(js_data), (
		f"[{case}] trace count: python={len(py_data)} browser={len(js_data)}"
	)
	for i, (p, j) in enumerate(zip(py_data, js_data)):
		where = f"trace {i}"
		p, j = _plain(p), _plain(j)
		if set(p) != set(j):
			_fail(case, where, "<keys>", sorted(set(p) - set(j)), sorted(set(j) - set(p)))
		for key in p:
			if key in ("x", "y") and p.get("mode") == "lines":
				_compare_coords(case, where, key, p[key], j[key])
			elif p[key] != j[key]:
				_fail(case, where, key, p[key], j[key])


_ANNOTATION_KEYS = ("text", "x", "y", "xref", "yref", "yanchor", "showarrow", "font")


def _compare_layout(case: str, py_layout: dict[str, Any], js_layout: dict[str, Any]) -> None:
	py_layout, js_layout = _plain(py_layout), _plain(js_layout)
	for lay in (py_layout, js_layout):  # plotly drops an empty list, the browser sends one
		lay.setdefault("annotations", [])
	ignored = {"title", "paper_bgcolor", "plot_bgcolor", "font", "margin", "uirevision", "template"}
	shared = lambda lay: {  # noqa: E731
		k
		for k in lay
		if k not in ignored
		and (k.startswith(("xaxis", "yaxis")) or k in ("hovermode", "annotations"))
	}
	assert shared(py_layout) == shared(js_layout), (
		f"[{case}] layout keys: python={sorted(shared(py_layout))} browser={sorted(shared(js_layout))}"
	)
	for key in sorted(shared(py_layout)):
		p, j = py_layout[key], js_layout[key]
		if key == "annotations":
			assert len(p) == len(j), f"[{case}] annotations: python={len(p)} browser={len(j)}"
			for n, (pa, ja) in enumerate(zip(p, j)):
				for k in _ANNOTATION_KEYS:
					if pa.get(k) != ja.get(k):
						_fail(case, f"annotation {n}", k, pa.get(k), ja.get(k))
		elif p != j:
			_fail(case, "layout", key, p, j)


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("case", list(CASES))
def test_slice_figure_matches_build_figure(case: str, node_out: dict[str, Any]) -> None:
	fig = _py_figure(CASES[case])
	js = node_out["figures"][case]
	# to_plotly_json() encodes numpy arrays as binary specs; read the arrays from the traces
	data = [{**t.to_plotly_json(), "x": t.x, "y": t.y} for t in fig.data]
	_compare_traces(case, data, js["data"])
	if case != "empty_slice":  # the browser shows a placeholder message figure there
		_compare_layout(case, fig.layout.to_plotly_json(), js["layout"])


def test_cases_exercise_the_interesting_paths(node_out: dict[str, Any]) -> None:
	"""Guard against vacuous parity: the cases really cover panels, bars and gating."""
	figs = node_out["figures"]

	def bars(k: str) -> list[dict[str, Any]]:
		return [t for t in figs[k]["data"] if t.get("mode") == "markers"]

	def fills(k: str) -> list[str]:
		return [t["fillcolor"] for t in figs[k]["data"] if t.get("fill") == "toself"]

	assert len(figs["side_by_side"]["layout"]["annotations"]) == 2
	assert len(bars("single_group")) == 1
	assert (
		not bars("no_scores")
		and not bars("all_na_density")
		and not bars("flat_color_with_selection")
	)
	assert len(bars("anti_flash_selection_off_slice")) == 1
	assert fills("selection_gating").count("#d9d9d9") == 2
	assert "#d9d9d9" not in fills("anti_flash_selection_off_slice")
	assert set(fills("flat_color_with_selection")) == {"#2f9e44", "#d9d9d9"}
	assert len(figs["empty_slice"]["data"]) == 0


def test_decode_slice_equals_decode_geometry_exactly(node_out: dict[str, Any]) -> None:
	py = sr.decode_geometry(sr.encode_geometry(_DIMS))["by_slice"]
	js = node_out["decoded"]["dims"]
	assert js["999"] == []
	for si in ("10", "20", "30"):
		assert len(js[si]) == len(py[si])
		for jr, pr in zip(js[si], py[si]):
			assert (jr["rid"], jr["name"]) == (pr["rid"], pr["name"])
			x, y, cd = [], [], []
			for ring in pr["rings"]:
				x += [p[0] for p in ring] + [None]
				y += [p[1] for p in ring] + [None]
				cd += [pr["rid"]] * len(ring) + [None]
			assert jr["x"] == x and jr["y"] == y and jr["cd"] == cd, f"slice {si} rid {pr['rid']}"
