"""Tests for the guard / error branches of the synchronous Dash callbacks.

The callbacks are closures registered inside ``register_callbacks``; each
registered entry keeps the raw inner function on ``.callback.__wrapped__``,
which we invoke directly with positional args. Branches that raise a toast call
``set_props``, which needs a Dash callback context - the ``toast_ctx`` fixture
installs a minimal one and captures the emitted notifications.

The happy paths of these callbacks run in headless Chrome (test_app_callbacks);
here we cover only the early-return / exception branches the browser flow skips.
"""

import base64
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Never

import numpy as np
import pandas as pd
import pytest
from dash import no_update

import geobrain
from geobrain.app import cache
from geobrain.app.callbacks import GroupRecords, ScoreStore, _scores_to_store
from geobrain.render import slice_render
from geobrain.types import Geometry, SliceMeta


@pytest.fixture(scope="module")
def callbacks_by_name() -> dict[str, Callable[..., Any]]:
	"""Map each registered callback's function name to its raw inner function."""
	from geobrain.app.server import create_app

	app = create_app()
	out: dict[str, Callable[..., Any]] = {}
	for spec in app.callback_map.values():
		fn = spec.get("callback")
		inner = getattr(fn, "__wrapped__", None)  # clientside callbacks have neither
		if inner is not None:
			out[inner.__name__] = inner
	return out


@pytest.fixture
def toast_ctx() -> Iterator[dict[str, Any]]:
	"""Install a minimal Dash callback context so ``set_props`` (toasts) works.

	Yields the context's ``updated_props`` dict; after a toast it holds the
	``notifications-container`` entry with the emitted ``dmc.Notification``.
	"""
	from dash._callback_context import context_value
	from dash._utils import AttributeDict

	ctx = AttributeDict(updated_props={})
	token = context_value.set(ctx)
	yield ctx.updated_props
	context_value.reset(token)


@pytest.fixture
def session() -> Iterator[str]:
	"""A cache session id that is wiped after the test."""
	sid = cache.new_session()
	yield sid
	cache.clear(sid)


def _data_url(raw: bytes, mime: str = "application/json") -> str:
	return f"data:{mime};base64," + base64.b64encode(raw).decode()


def _toast_color(updated_props: dict[str, Any]) -> str:
	"""Color of the most recently emitted notification."""
	return updated_props["notifications-container"]["children"].color


# --------------------------------------------------------------------------- #
# download_geometry / download_scores - empty-data guards (no toast)
# --------------------------------------------------------------------------- #
def test_download_geometry_no_geometry(callbacks_by_name: dict[str, Callable[..., Any]]) -> None:
	fn = callbacks_by_name["download_geometry"]
	assert fn(1, None, None) is no_update


def test_download_geometry_empty_by_slice(
	callbacks_by_name: dict[str, Callable[..., Any]], session: str
) -> None:
	cache.put(session, "geometry", {"by_slice": {}})
	fn = callbacks_by_name["download_geometry"]
	assert fn(1, session, None) is no_update


def test_download_scores_no_scores(callbacks_by_name: dict[str, Callable[..., Any]]) -> None:
	assert callbacks_by_name["download_scores"](1, None) is no_update


def test_download_scores_empty_group_toasts_warning_and_downloads(
	callbacks_by_name: dict[str, Callable[..., Any]], toast_ctx: dict[str, Any]
) -> None:
	store: ScoreStore = {"a": [{"Region ID": 1, "density": 2.0}], "b": []}
	result = callbacks_by_name["download_scores"](1, store)
	assert result is not no_update
	assert _toast_color(toast_ctx) == "yellow"
	assert "'b'" in str(toast_ctx)


def test_download_scores_all_empty_toasts_error(
	callbacks_by_name: dict[str, Callable[..., Any]], toast_ctx: dict[str, Any]
) -> None:
	store: ScoreStore = {"a": [], "b": []}
	assert callbacks_by_name["download_scores"](1, store) is no_update
	assert _toast_color(toast_ctx) == "red"


def _downloaded_csv(result: dict[str, Any]) -> str:
	content = result["content"]
	return content if isinstance(content, str) else base64.b64decode(content).decode()


def test_download_scores_grouped_store_equals_score_table_csv(
	callbacks_by_name: dict[str, Callable[..., Any]], quint_dir: str, metadata_csv: str
) -> None:
	"""Downloading adds and removes nothing: same columns, order and rows."""
	table = geobrain.score_table(
		quint_dir, metadata_path=metadata_csv, metadata_sep=",", group_col="group"
	)
	store = _scores_to_store(table)
	result = callbacks_by_name["download_scores"](1, store)
	assert _downloaded_csv(result) == table.to_csv(index=False)


def test_download_scores_ungrouped_store_downloads_as_is(
	callbacks_by_name: dict[str, Callable[..., Any]], quint_dir: str
) -> None:
	table = geobrain.score_table(quint_dir)
	result = callbacks_by_name["download_scores"](1, _scores_to_store(table))
	assert "group_label" not in _downloaded_csv(result).splitlines()[0]
	assert _downloaded_csv(result) == table.to_csv(index=False)


@pytest.mark.parametrize("grouped", [True, False])
def test_downloaded_scores_reload_to_the_same_store(
	callbacks_by_name: dict[str, Callable[..., Any]],
	quint_dir: str,
	metadata_csv: str,
	grouped: bool,
) -> None:
	"""download -> upload round trip gives back the store it started from.

	Values are compared with a tolerance: pandas' default CSV float parser can
	differ from the written value in the last digit.
	"""
	table = geobrain.score_table(
		quint_dir,
		metadata_path=metadata_csv if grouped else None,
		metadata_sep=",",
		group_col="group" if grouped else None,
	)
	store = _scores_to_store(table)
	csv = _downloaded_csv(callbacks_by_name["download_scores"](1, store))
	reloaded, _ = callbacks_by_name["load_cached_scores"](
		_data_url(csv.encode(), mime="text/csv"), "region_scores.csv"
	)
	assert isinstance(reloaded, dict)
	assert list(reloaded) == list(store)
	for group, records in store.items():
		pd.testing.assert_frame_equal(pd.DataFrame(reloaded[group]), pd.DataFrame(records))


def test_downloaded_scores_keep_ungrouped_animals_on_reload(
	callbacks_by_name: dict[str, Callable[..., Any]], quint_dir: str, tmp_path: Path
) -> None:
	"""Animals without a group get MISSING_GROUP, so their rows survive download -> upload."""
	meta = tmp_path / "partial_meta.csv"
	meta.write_text("animal,group\nA1,control\nA2,control\n", encoding="utf-8")
	table = geobrain.score_table(
		quint_dir, metadata_path=str(meta), metadata_sep=",", group_col="group"
	)
	store = _scores_to_store(table)
	assert geobrain.MISSING_GROUP in store
	csv = _downloaded_csv(callbacks_by_name["download_scores"](1, store))
	reloaded, _ = callbacks_by_name["load_cached_scores"](
		_data_url(csv.encode(), mime="text/csv"), "region_scores.csv"
	)
	assert isinstance(reloaded, dict)
	assert list(reloaded) == list(store)
	assert len(reloaded[geobrain.MISSING_GROUP]) == len(store[geobrain.MISSING_GROUP]) > 0


# --------------------------------------------------------------------------- #
# load_cached_geometry - empty / unreadable / no-slices
# --------------------------------------------------------------------------- #
def test_load_cached_geometry_no_contents(callbacks_by_name: dict[str, Callable[..., Any]]) -> None:
	result = callbacks_by_name["load_cached_geometry"](None, None, None)
	assert len(result) == 8
	assert result[6] == "Choose a geometry file to load."
	assert result[:6] == (no_update,) * 6


def test_load_cached_geometry_bad_json_toasts_error(
	callbacks_by_name: dict[str, Callable[..., Any]], toast_ctx: dict[str, Any]
) -> None:
	bad = _data_url(b"{ not valid json")
	result = callbacks_by_name["load_cached_geometry"](bad, "x.json", None)
	assert len(result) == 8
	assert _toast_color(toast_ctx) == "red"


def test_load_cached_geometry_validation_error_names_first_bad_field(
	callbacks_by_name: dict[str, Callable[..., Any]], toast_ctx: dict[str, Any]
) -> None:
	bad = _data_url(b'{"geometry": {}, "slices": []}')
	result = callbacks_by_name["load_cached_geometry"](bad, "x.json", None)
	assert result[6].children == "Could not read geometry file: geometry.v: Field required"
	assert "Could not read geometry file: geometry.v: Field required" in str(toast_ctx)


def test_load_cached_geometry_no_slices_toasts_warning(
	callbacks_by_name: dict[str, Callable[..., Any]],
	toast_ctx: dict[str, Any],
	sample_geometry: tuple[Geometry, list[SliceMeta]],
) -> None:
	empty = _data_url(geobrain.io.geometry_to_json(sample_geometry[0], []).encode())
	# Pass a session id so the no-slices branch is reached without allocating one.
	result = callbacks_by_name["load_cached_geometry"](empty, "x.json", "test-session")
	assert result[6] == "No slices found in that geometry file."
	assert _toast_color(toast_ctx) == "yellow"


# --------------------------------------------------------------------------- #
# load_cached_scores - empty / unreadable
# --------------------------------------------------------------------------- #
def test_load_cached_scores_no_contents(callbacks_by_name: dict[str, Callable[..., Any]]) -> None:
	data, msg = callbacks_by_name["load_cached_scores"](None, None)
	assert data is no_update
	assert msg == "Choose a scores CSV to load."


def test_load_cached_scores_bad_csv_toasts_error(
	callbacks_by_name: dict[str, Callable[..., Any]], toast_ctx: dict[str, Any]
) -> None:
	# Empty bytes make pandas raise EmptyDataError.
	bad = _data_url(b"", mime="text/csv")
	data, _ = callbacks_by_name["load_cached_scores"](bad, "x.csv")
	assert data is no_update
	assert _toast_color(toast_ctx) == "red"


def test_load_cached_scores_wrong_columns_toasts_error(
	callbacks_by_name: dict[str, Callable[..., Any]], toast_ctx: dict[str, Any]
) -> None:
	wrong = _data_url(b"name,value\na,1\n", mime="text/csv")
	data, _ = callbacks_by_name["load_cached_scores"](wrong, "x.csv")
	assert data is no_update
	assert _toast_color(toast_ctx) == "red"


# --------------------------------------------------------------------------- #
# export_slice - missing geometry / nothing to export / export failure
# --------------------------------------------------------------------------- #
def _export_args(
	session_id: str | None, scores: ScoreStore | None, slices: list[SliceMeta] | None
) -> tuple[object, ...]:
	"""Positional args for export_slice with placeholder render controls."""
	return (
		1,  # n_clicks
		session_id,
		scores,
		slices,
		0,  # slider_val
		"density",  # score
		"All",  # group
		"Viridis",  # colorscale
		None,  # zmin
		None,  # zmax
		"brain",  # name
		"svg",  # fmt
		None,  # selected_ids
		None,  # static_color
		False,  # use_flat
	)


def test_export_slice_no_geometry(
	callbacks_by_name: dict[str, Callable[..., Any]], toast_ctx: dict[str, Any]
) -> None:
	fn = callbacks_by_name["export_slice"]
	out, download = fn(*_export_args(None, None, None))
	assert out == "No geometry in memory - build or load slices first."
	assert download is no_update
	assert _toast_color(toast_ctx) == "yellow"


def test_export_slice_nothing_to_export(
	callbacks_by_name: dict[str, Callable[..., Any]], toast_ctx: dict[str, Any], session: str
) -> None:
	cache.put(session, "geometry", {"by_slice": {}, "orientation": "coronal"})
	fn = callbacks_by_name["export_slice"]
	out, download = fn(*_export_args(session, None, None))  # geometry present, no scores
	assert out == "Nothing to export yet."
	assert download is no_update
	assert _toast_color(toast_ctx) == "yellow"


def test_export_slice_no_scores_exports_empty_atlas(
	callbacks_by_name: dict[str, Callable[..., Any]],
	toast_ctx: dict[str, Any],
	session: str,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	"""Slices without loaded scores still export - a plain atlas map (issue #45)."""
	cache.put(session, "geometry", {"by_slice": {}, "orientation": "coronal"})

	captured = {}

	def fake_build_export_figure(
		*, score_records: GroupRecords, title: str | None, **kwargs: Any
	) -> str:
		captured["score_records"] = score_records
		captured["title"] = title
		return "fig"

	monkeypatch.setattr(slice_render, "slice_figure", fake_build_export_figure)
	monkeypatch.setattr(geobrain.io, "figure_to_bytes", lambda fig, ext, **_: b"img")

	fn = callbacks_by_name["export_slice"]
	slices: list[SliceMeta] = [{"slice_index": 1, "coordinate_mm": None}]
	out, download = fn(*_export_args(session, None, slices))  # geometry + slices, no scores

	assert captured["score_records"] == []
	assert captured["title"] is None
	assert "Downloading" in out.children
	assert download["base64"]
	assert _toast_color(toast_ctx) == "green"


# --------------------------------------------------------------------------- #
# export_all_slices - missing geometry / nothing to export / no scores
# --------------------------------------------------------------------------- #
def _export_all_args(
	session_id: str | None, scores: ScoreStore | None, slices: list[SliceMeta] | None
) -> tuple[object, ...]:
	"""Positional args for export_all_slices (background callback: no set_progress)."""
	return (
		1,  # n_clicks
		session_id,
		scores,
		slices,
		"density",  # score
		"All",  # group
		"Viridis",  # colorscale
		None,  # zmin
		None,  # zmax
		"brain",  # name
		"svg",  # fmt
		None,  # selected_ids
		None,  # static_color
		False,  # use_flat
	)


def test_export_all_slices_no_geometry(
	callbacks_by_name: dict[str, Callable[..., Any]], toast_ctx: dict[str, Any]
) -> None:
	fn = callbacks_by_name["export_all_slices"]
	out, download = fn(lambda *a: None, *_export_all_args(None, None, None))
	assert out == "No geometry in memory - build or load slices first."
	assert download is no_update
	assert _toast_color(toast_ctx) == "yellow"


def test_export_all_slices_nothing_to_export(
	callbacks_by_name: dict[str, Callable[..., Any]], toast_ctx: dict[str, Any], session: str
) -> None:
	cache.put(session, "geometry", {"by_slice": {}, "orientation": "coronal"})
	fn = callbacks_by_name["export_all_slices"]
	out, download = fn(lambda *a: None, *_export_all_args(session, None, None))  # no slices
	assert out == "Nothing to export yet."
	assert download is no_update
	assert _toast_color(toast_ctx) == "yellow"


def test_export_all_slices_no_scores_exports_empty_atlas(
	callbacks_by_name: dict[str, Callable[..., Any]],
	toast_ctx: dict[str, Any],
	session: str,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	"""Slices without loaded scores still export - a plain atlas map (issue #45)."""
	cache.put(session, "geometry", {"by_slice": {}, "orientation": "coronal"})

	captured = []
	titles = []

	def fake_build_export_figure(
		*, score_records: GroupRecords, title: str | None, **kwargs: Any
	) -> str:
		captured.append(score_records)
		titles.append(title)
		return "fig"

	monkeypatch.setattr(slice_render, "slice_figure", fake_build_export_figure)
	monkeypatch.setattr(geobrain.io, "figure_to_bytes", lambda fig, ext, **_: b"img")

	fn = callbacks_by_name["export_all_slices"]
	slices: list[SliceMeta] = [
		{"slice_index": 1, "coordinate_mm": None},
		{"slice_index": 2, "coordinate_mm": None},
	]
	progress_calls = []
	out, download = fn(
		progress_calls.append, *_export_all_args(session, None, slices)
	)  # geometry + slices, no scores

	assert captured == [[], []]
	assert titles == [None, None]
	assert "Downloading" in out.children
	assert download["base64"]
	assert _toast_color(toast_ctx) == "green"


def test_export_all_slices_with_scores_exports(
	callbacks_by_name: dict[str, Callable[..., Any]],
	toast_ctx: dict[str, Any],
	session: str,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	"""With scores loaded, each slice is exported using the matched group's records."""
	cache.put(session, "geometry", {"by_slice": {}, "orientation": "coronal"})

	captured = []
	titles = []

	def fake_build_export_figure(
		*, score_records: GroupRecords, title: str | None, **kwargs: Any
	) -> str:
		captured.append(score_records)
		titles.append(title)
		return "fig"

	monkeypatch.setattr(slice_render, "slice_figure", fake_build_export_figure)
	monkeypatch.setattr(geobrain.io, "figure_to_bytes", lambda fig, ext, **_: b"img")

	fn = callbacks_by_name["export_all_slices"]
	scores = {"All": [{"Region ID": 315, "density": 0.2}]}
	slices: list[SliceMeta] = [
		{"slice_index": 1, "coordinate_mm": None},
		{"slice_index": 2, "coordinate_mm": None},
	]
	progress_calls = []
	out, download = fn(progress_calls.append, *_export_all_args(session, scores, slices))

	assert captured == [scores["All"], scores["All"]]
	assert titles == ["density - slice 1", "density - slice 2"]
	assert "Downloading" in out.children
	assert download["base64"]
	assert _toast_color(toast_ctx) == "green"


def test_export_slice_export_failure_toasts_error(
	callbacks_by_name: dict[str, Callable[..., Any]],
	toast_ctx: dict[str, Any],
	session: str,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	cache.put(session, "geometry", {"by_slice": {}, "orientation": "coronal"})

	def boom(**kwargs: Any) -> Never:
		raise RuntimeError("kaleido missing")

	monkeypatch.setattr(slice_render, "slice_figure", boom)

	fn = callbacks_by_name["export_slice"]
	scores = {"All": [{"Region ID": 315, "density": 0.2}]}
	slices: list[SliceMeta] = [{"slice_index": 1, "coordinate_mm": None}]
	out, download = fn(*_export_args(session, scores, slices))
	# _status returns a dmc.Text whose first child carries the message.
	assert "Export failed" in out.children
	assert download is no_update
	assert _toast_color(toast_ctx) == "red"


# --------------------------------------------------------------------------- #
# load_raw / build_geo - bregma only for Allen mouse, slices clipped to atlas
# --------------------------------------------------------------------------- #


class _FakeAtlas:
	def __init__(self, name: str, structure_df: pd.DataFrame) -> None:
		self.name = name
		self.species = "mouse"
		self.annotation = np.zeros((3, 30, 30), dtype=np.uint32)
		self.annotation[1, 5:25, 5:25] = 315
		self.structure_df = structure_df
		self.voxel_size_um = (25.0, 25.0, 25.0)


@pytest.mark.parametrize(
	"atlas_name, expected", [("allen_mouse_25um", "mouse"), ("allen_cord_20um", "none")]
)
def test_load_raw_bregma_only_for_allen_mouse(
	callbacks_by_name: dict[str, Callable[..., Any]],
	monkeypatch: pytest.MonkeyPatch,
	structure_df: pd.DataFrame,
	atlas_name: str,
	expected: str,
) -> None:
	monkeypatch.setattr(geobrain, "load_atlas", lambda name: _FakeAtlas(name, structure_df))
	sid, _, _ = callbacks_by_name["load_raw"](lambda _: None, 1, atlas_name, None)
	try:
		assert cache.get(sid, "coord_species") == expected
	finally:
		cache.clear(sid)


def test_build_geo_drops_slices_outside_atlas(
	callbacks_by_name: dict[str, Callable[..., Any]],
	toast_ctx: dict[str, Any],
	session: str,
	structure_df: pd.DataFrame,
) -> None:
	atlas = _FakeAtlas("allen_mouse_25um", structure_df)
	cache.put(session, "volume", atlas.annotation)
	cache.put(session, "structure_df", structure_df)
	cache.put(session, "voxel_size_um", atlas.voxel_size_um)
	cache.put(session, "coord_species", "mouse")
	# At 25 um bregma is slice 228, so 5.6..6.0 mm spans indices -12..4; only 0-2 exist.
	result = callbacks_by_name["build_geo"](
		lambda _: None, 1, session, "coronal", 5.6, 6.0, None, "fast"
	)
	slices = result[1]
	assert [s["slice_index"] for s in slices] == [0, 1, 2]


# --------------------------------------------------------------------------- #
# load_cached_geometry - schema validation (pydantic)
# --------------------------------------------------------------------------- #
def test_load_cached_geometry_valid_upload(
	callbacks_by_name: dict[str, Callable[..., Any]],
	toast_ctx: dict[str, Any],
	session: str,
	sample_geometry: tuple[Geometry, list[SliceMeta]],
) -> None:
	upload = _data_url(geobrain.io.geometry_to_json(*sample_geometry).encode())
	result = callbacks_by_name["load_cached_geometry"](upload, "x.json", session)
	geometry, slices = result[0], result[1]
	assert slices == [{"slice_index": 1, "coordinate_mm": -2.0}]
	assert geometry["v"] == 1
	assert geometry["by_slice"]["1"][0][0] == 315
	assert cache.get(session, "geometry") == sample_geometry[0]


@pytest.mark.parametrize(
	"breakage, field",
	[
		(lambda d: d["geometry"].pop("dims"), "dims"),
		(lambda d: d["geometry"]["by_slice"]["1"][0].__setitem__(0, "x"), "by_slice"),
		(lambda d: d["slices"][0].pop("slice_index"), "slice_index"),
	],
)
def test_load_cached_geometry_rejects_bad_files(
	callbacks_by_name: dict[str, Callable[..., Any]],
	toast_ctx: dict[str, Any],
	sample_geometry: tuple[Geometry, list[SliceMeta]],
	breakage: Callable[[dict[str, Any]], object],
	field: str,
) -> None:
	data = json.loads(geobrain.io.geometry_to_json(*sample_geometry))
	breakage(data)
	result = callbacks_by_name["load_cached_geometry"](
		_data_url(json.dumps(data).encode()), "x.json", None
	)
	assert result[0] is no_update
	assert _toast_color(toast_ctx) == "red"
	assert field in toast_ctx["notifications-container"]["children"].message


# --------------------------------------------------------------------------- #
# side-by-side group option
# --------------------------------------------------------------------------- #
def test_populate_groups_offers_side_by_side_for_multiple_groups(
	callbacks_by_name: dict[str, Callable[..., Any]],
) -> None:
	fn = callbacks_by_name["populate_groups"]
	options, default = fn({"control": [], "treated": [], "All (mean)": []})
	assert [o["value"] for o in options] == ["control", "treated", "All (mean)", "Side by side"]
	assert default == "All (mean)"
	# A single group has nothing to compare.
	options, _ = fn({"All": []})
	assert [o["value"] for o in options] == ["All"]


def test_export_slice_side_by_side_passes_every_group(
	callbacks_by_name: dict[str, Callable[..., Any]],
	toast_ctx: dict[str, Any],
	session: str,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	cache.put(session, "geometry", {"by_slice": {}, "orientation": "coronal"})
	captured = {}
	monkeypatch.setattr(
		slice_render,
		"slice_figure",
		lambda *, score_records, **kw: captured.update(r=score_records),
	)
	monkeypatch.setattr(geobrain.io, "figure_to_bytes", lambda fig, ext, **_: b"img")

	scores = {"control": [{"Region ID": 1}], "treated": [{"Region ID": 2}], "All (mean)": []}
	args = list(_export_args(session, scores, [{"slice_index": 1, "coordinate_mm": None}]))
	args[6] = "Side by side"  # group
	callbacks_by_name["export_slice"](*args)
	assert captured["r"] == {"control": scores["control"], "treated": scores["treated"]}


def test_export_publication_range_guards(
	callbacks_by_name: dict[str, Callable[..., Any]], toast_ctx: dict[str, Any], session: str
) -> None:
	"""No geometry, a missing bound, or a range that holds no slice each return a
	message and no download; From/To given in either order select the slices."""
	export = callbacks_by_name["export_publication"]
	slices: list[SliceMeta] = [{"slice_index": i, "coordinate_mm": float(i)} for i in range(3)]

	def call(lo: float | None, hi: float | None, sl: list[SliceMeta] = slices) -> tuple[Any, Any]:
		return export(
			1,
			session,
			{},
			sl,
			"density",
			"Viridis",
			None,
			None,
			"n",
			"svg",
			[],
			"#fff",
			False,
			lo,
			hi,
		)

	assert call(0, 1)[1] is no_update  # nothing cached yet
	cache.put(
		session,
		"geometry",
		{
			"by_slice": {str(i): [] for i in range(3)},
			"dims": {"w": 4, "h": 4},
			"orientation": "coronal",
		},
	)
	assert call(None, 1)[1] is no_update
	assert call(10, 20)[0] == "No slices fall in that range."
	assert call(2, 1)[0] != "No slices fall in that range."  # reversed bounds are sorted
