"""Tests for I/O helpers: geometry / score loading and figure export."""

import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import pytest
from pydantic import ValidationError

import geobrain.io as geobrain_io
from geobrain.io import (
	SCORE_INPUT,
	detect_sep,
	figure_to_bytes,
	from_table,
	get_supported_source_software,
	load_geometry,
	load_quantification,
	load_score,
	register_loader,
	save_figure,
	save_geometry,
	validate_quantification,
)
from geobrain.types import Geometry, SliceMeta


def test_load_score_roundtrip(tmp_path: Path) -> None:
	src = pd.DataFrame({"Region ID": [315, 672], "density": [0.3, 0.2]})
	path = tmp_path / "scores.csv"
	src.to_csv(path, index=False)
	out = load_score(str(path))
	pd.testing.assert_frame_equal(out, src)


def test_geometry_roundtrip(
	tmp_path: Path, sample_geometry: tuple[Geometry, list[SliceMeta]]
) -> None:
	geometry, slices = sample_geometry
	path = save_geometry(geometry, slices, str(tmp_path / "sub" / "slices.json"))
	assert os.path.isabs(path)
	assert load_geometry(path) == (geometry, slices)


@pytest.mark.parametrize(
	"breakage",
	[
		lambda d: d.pop("slices"),
		lambda d: d["geometry"].update(dims=None),  # pixel frame is required
		lambda d: d["geometry"].update(orientation="diagonal"),
		lambda d: d["geometry"]["by_slice"]["1"][0].__setitem__(1, "M1 2 l3"),  # bad path
		lambda d: d["slices"][0].update(slice_index="one"),
	],
)
def test_load_geometry_rejects_bad_files(
	tmp_path: Path,
	sample_geometry: tuple[Geometry, list[SliceMeta]],
	breakage: Callable[[dict[str, Any]], object],
) -> None:
	path = save_geometry(*sample_geometry, str(tmp_path / "slices.json"))
	with open(path, encoding="utf-8") as f:
		data = json.load(f)
	breakage(data)
	with open(path, "w", encoding="utf-8") as f:
		json.dump(data, f)
	with pytest.raises(ValidationError):
		load_geometry(path)


@pytest.mark.parametrize(
	("data", "expected"),
	[
		(b'{"geometry": {}, "slices": []}', "geometry.v: Field required"),
		(b"[]", "file: Input should be an object"),
	],
)
def test_format_validation_error_names_first_bad_field(data: bytes, expected: str) -> None:
	with pytest.raises(ValidationError) as info:
		geobrain_io.geometry_from_json(data)
	assert geobrain_io.format_validation_error(info.value) == expected


def test_save_figure_html(tmp_path: Path) -> None:
	fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))
	out_path = save_figure(fig, str(tmp_path), filename="fig", extension="html")
	assert os.path.isabs(out_path)
	assert out_path.endswith("fig.html")
	assert os.path.exists(out_path)


def test_figure_to_bytes_html() -> None:
	fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))
	assert b"plotly" in figure_to_bytes(fig, "html", include_plotlyjs="cdn")


def test_save_figure_creates_missing_dir(tmp_path: Path) -> None:
	fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))
	nested = tmp_path / "a" / "b"
	out_path = save_figure(fig, str(nested), filename="fig", extension="html")
	assert os.path.exists(out_path)


def test_save_figure_image(tmp_path: Path) -> None:
	# Static image export needs the kaleido backend (and a browser); skip
	# gracefully if the environment can't render.
	pytest.importorskip("kaleido")
	fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))
	try:
		out_path = save_figure(fig, str(tmp_path), filename="fig", extension="svg")
	except Exception as exc:  # pragma: no cover - environment dependent
		pytest.skip(f"kaleido image export unavailable: {exc}")
	assert out_path.endswith("fig.svg")
	assert os.path.exists(out_path)


# --- shared quantification table ----------------------------------------------


def _raw(**overrides: Sequence[object]) -> pd.DataFrame:
	"""Small table using shared column names, one row per (animal, region)."""
	data = {
		"animal": ["A1", "A1", "A2"],
		"Region ID": [315, 672, 315],
		"Region name": ["Isocortex", "Caudoputamen", "Isocortex"],
		"objects": [10, 4, 7],
		"region_area": [2.0, 1.0, 2.5],
	}
	data.update(overrides)
	return pd.DataFrame(data)


def test_from_table_returns_shared_columns_in_order() -> None:
	out = from_table(_raw(), area_unit="mm2")
	assert list(out.columns) == list(SCORE_INPUT)
	assert set(out["area_unit"]) == {"mm2"}
	assert str(out["Region ID"].dtype) == "Int64"
	validate_quantification(out)


def test_from_table_renames_with_column_map_and_drops_extra_columns() -> None:
	raw = pd.DataFrame(
		{
			"mouse": ["M1"],
			"id": [382],
			"name": ["CA1"],
			"cells": [5],
			"area": [0.5],
			"notes": ["ignored"],
		}
	)
	out = from_table(
		raw,
		area_unit="mm2",
		column_map={
			"animal": "mouse",
			"Region ID": "id",
			"Region name": "name",
			"objects": "cells",
			"region_area": "area",
		},
	)
	assert list(out.columns) == list(SCORE_INPUT)
	assert out.iloc[0]["animal"] == "M1"
	assert out.iloc[0]["objects"] == 5


def test_from_table_sums_counts_and_averages_area_per_animal_region() -> None:
	raw = _raw(
		animal=["A1", "A1", "A1"],
		**{"Region ID": [315, 315, 672], "Region name": ["Iso", "Iso", "CP"]},
		objects=[4, 6, 1],
		region_area=[2.0, 4.0, 1.0],
	)
	out = from_table(raw, area_unit="mm2")
	row = out[out["Region ID"] == 315].iloc[0]
	assert row["objects"] == 10
	assert row["region_area"] == pytest.approx(3.0)
	assert len(out) == 2


def test_from_table_matches_compute_animal_region_counts(quint_dir: str) -> None:
	from geobrain.scores import compute_animal_region_counts, load_refatlas_regions

	raw = load_refatlas_regions(quint_dir)
	expected = compute_animal_region_counts(raw)
	out = from_table(
		raw,
		area_unit="px2",
		column_map={"objects": "Object count", "region_area": "Region area"},
	)
	pd.testing.assert_frame_equal(out.drop(columns="area_unit"), expected)


def test_from_table_keeps_hemispheres_separate_and_normalizes_labels() -> None:
	raw = _raw(
		animal=["A1", "A1", "A1"],
		**{"Region ID": [315, 315, 315], "Region name": ["Iso"] * 3},
		hemisphere=["Left", " left ", "RIGHT"],
	)
	out = from_table(raw, area_unit="mm2")
	assert list(out.columns) == [
		"animal",
		"Region ID",
		"Region name",
		"hemisphere",
		"objects",
		"region_area",
		"area_unit",
	]
	counts = dict(zip(out["hemisphere"], out["objects"]))
	assert counts == {"left": 14, "right": 7}


def test_from_table_allows_missing_hemisphere_and_area() -> None:
	raw = _raw(hemisphere=["left", None, ""], region_area=[1.0, None, None])
	out = from_table(raw, area_unit="mm3")
	assert out["hemisphere"].isna().sum() == 2
	assert out["region_area"].isna().sum() == 2
	validate_quantification(out)


def test_from_table_drops_rows_without_region_with_warning() -> None:
	raw = _raw(**{"Region ID": [315, None, 315]})
	with pytest.warns(UserWarning, match="Dropping 1 row"):
		out = from_table(raw, area_unit="mm2")
	assert len(out) == 2


@pytest.mark.parametrize(
	"kwargs, message",
	[
		({"area_unit": "cm2"}, "Unknown area_unit"),
		({"area_unit": "mm2", "column_map": {"count": "objects"}}, "unknown key"),
		({"area_unit": "mm2", "column_map": {"objects": "n_cells"}}, "not in the table"),
	],
)
def test_from_table_rejects_bad_arguments(kwargs: dict[str, Any], message: str) -> None:
	with pytest.raises(ValueError, match=message):
		from_table(_raw(), **kwargs)


@pytest.mark.parametrize(
	"raw, message",
	[
		(_raw().drop(columns="region_area"), r"Missing column\(s\) \['region_area'\]"),
		(_raw(objects=[1, "many", 3]), "'objects' must be int or float"),
		(_raw(**{"Region ID": [315.5, 672, 315]}), "must be int"),
		(_raw(objects=[1, None, 3]), "'objects' has missing"),
		(_raw(objects=[1, -2, 3]), "'objects' has negative"),
		(_raw(region_area=[1.0, -1.0, 1.0]), "'region_area' has negative"),
		(_raw(hemisphere=["left", "middle", "right"]), "unknown values"),
		(
			_raw(animal=["A1", "A1", "A1"], **{"Region name": ["Iso", "CP", "Cortex"]}),
			"single Region name",
		),
	],
)
def test_from_table_rejects_bad_data(raw: pd.DataFrame, message: str) -> None:
	with pytest.raises(ValueError, match=message):
		from_table(raw, area_unit="mm2")


def test_validate_quantification_rejects_mixed_units() -> None:
	out = from_table(_raw(), area_unit="mm2")
	out.loc[0, "area_unit"] = "px2"
	with pytest.raises(ValueError, match="different units"):
		validate_quantification(out)


def test_validate_quantification_rejects_non_integer_region_id() -> None:
	out = from_table(_raw(), area_unit="mm2")
	out["Region ID"] = out["Region ID"].astype(float)
	with pytest.raises(ValueError, match="must be int"):
		validate_quantification(out)


# --- loader registry ------------------------------------------------------------


@pytest.fixture
def clean_registry(monkeypatch: pytest.MonkeyPatch) -> None:
	"""Give each test an empty loader registry."""
	monkeypatch.setattr(geobrain_io, "_LOADERS", {})


def test_load_quantification_calls_registered_loader(clean_registry: None) -> None:
	calls = {}

	@register_loader("Fake")
	def from_fake(path: str, scale: int = 1) -> pd.DataFrame:
		calls["args"] = (path, scale)
		return from_table(_raw(), area_unit="mm2")

	out = load_quantification("some/dir", source_software="Fake", scale=2)
	assert calls["args"] == ("some/dir", 2)
	assert list(out.columns) == list(SCORE_INPUT)
	assert get_supported_source_software() == ["Fake"]


def test_register_loader_rejects_duplicate_name(clean_registry: None) -> None:
	register_loader("Fake")(lambda path: pd.DataFrame())
	with pytest.raises(ValueError, match="already registered"):
		register_loader("Fake")(lambda path: pd.DataFrame())


def test_load_quantification_unknown_source_lists_supported(clean_registry: None) -> None:
	register_loader("Fake")(lambda path: pd.DataFrame())
	with pytest.raises(ValueError, match=r"Unknown source_software 'Nope'.*\['Fake'\]"):
		load_quantification("x", source_software="Nope")


def test_load_quantification_validates_loader_output(clean_registry: None) -> None:
	register_loader("Broken")(lambda path: _raw())  # forgot from_table: no area_unit
	with pytest.raises(ValueError, match="area_unit"):
		load_quantification("x", source_software="Broken")


# --- detect_sep -------------------------------------------------------------


@pytest.mark.parametrize("sep", [";", ",", "\t", "|"])
def test_detect_sep_picks_header_delimiter(tmp_path: Path, sep: str) -> None:
	path = tmp_path / "f.csv"
	path.write_text(sep.join(["a", "b", "c"]) + "\n1" + sep + "2" + sep + "3\n", encoding="utf-8")
	assert detect_sep(str(path)) == sep


def test_detect_sep_most_frequent_wins(tmp_path: Path) -> None:
	path = tmp_path / "f.csv"
	path.write_text("Region name;a, b, c;d\n", encoding="utf-8")  # 2 ';' vs 2 ',' -> tie -> ';'
	assert detect_sep(str(path)) == ";"
	path.write_text("a;b,c,d\n", encoding="utf-8")
	assert detect_sep(str(path)) == ","


@pytest.mark.parametrize("content", ["only_one_column\n1\n", ""])
def test_detect_sep_falls_back_to_comma(tmp_path: Path, content: str) -> None:
	path = tmp_path / "f.csv"
	path.write_text(content, encoding="utf-8")
	assert detect_sep(str(path)) == ","
	assert detect_sep(str(path), default=";") == ";"


def test_detect_sep_unreadable_file_raises(tmp_path: Path) -> None:
	with pytest.raises(ValueError, match="Cannot read"):
		detect_sep(str(tmp_path / "missing.csv"))
