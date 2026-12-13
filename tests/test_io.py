"""Tests for I/O helpers: GeoJSON / score loading and figure export."""

import json
import os

import plotly.graph_objects as go
import polars as pl
from polars.testing import assert_frame_equal
import pytest

import geobrain.io as geobrain_io
from geobrain.io import (
	SCORE_INPUT,
	from_table,
	get_supported_source_software,
	load_geojson,
	load_quantification,
	load_score,
	register_loader,
	save_figure,
	validate_quantification,
)


def test_load_score_roundtrip(tmp_path):
	src = pl.DataFrame({"Region ID": [315, 672], "density": [0.3, 0.2]})
	path = tmp_path / "scores.csv"
	src.write_csv(path)
	out = load_score(str(path))
	assert_frame_equal(out, src)


def test_load_geojson_roundtrip(tmp_path, sample_geojson):
	path = tmp_path / "slice.geojson"
	path.write_text(json.dumps(sample_geojson), encoding="utf-8")
	out = load_geojson(str(path))
	assert out["type"] == "FeatureCollection"
	assert len(out["features"]) == len(sample_geojson["features"])


def test_save_figure_html(tmp_path):
	fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))
	out_path = save_figure(fig, str(tmp_path), filename="fig", extension="html")
	assert os.path.isabs(out_path)
	assert out_path.endswith("fig.html")
	assert os.path.exists(out_path)


def test_save_figure_creates_missing_dir(tmp_path):
	fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))
	nested = tmp_path / "a" / "b"
	out_path = save_figure(fig, str(nested), filename="fig", extension="html")
	assert os.path.exists(out_path)


def test_save_figure_image(tmp_path):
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


def _raw(**overrides):
	"""Small table using shared column names, one row per (animal, region).

	Built with strict=False so a test can put text in a number column."""
	data = {
		"animal": ["A1", "A1", "A2"],
		"Region ID": [315, 672, 315],
		"Region name": ["Isocortex", "Caudoputamen", "Isocortex"],
		"objects": [10, 4, 7],
		"region_area": [2.0, 1.0, 2.5],
	}
	data.update(overrides)
	return pl.DataFrame(data, strict=False)


def test_from_table_returns_shared_columns_in_order():
	out = from_table(_raw(), area_unit="mm2")
	assert list(out.columns) == list(SCORE_INPUT)
	assert set(out["area_unit"]) == {"mm2"}
	assert out.schema["Region ID"] == pl.Int64
	validate_quantification(out)


def test_from_table_accepts_pandas():
	out = from_table(_raw().to_pandas(), area_unit="mm2")
	assert isinstance(out, pl.DataFrame)
	assert_frame_equal(out, from_table(_raw(), area_unit="mm2"))


def test_from_table_renames_with_column_map_and_drops_extra_columns():
	raw = pl.DataFrame(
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
	assert out.row(0, named=True)["animal"] == "M1"
	assert out.row(0, named=True)["objects"] == 5


def test_from_table_sums_counts_and_averages_area_per_animal_region():
	raw = _raw(
		animal=["A1", "A1", "A1"],
		**{"Region ID": [315, 315, 672], "Region name": ["Iso", "Iso", "CP"]},
		objects=[4, 6, 1],
		region_area=[2.0, 4.0, 1.0],
	)
	out = from_table(raw, area_unit="mm2")
	row = out.filter(pl.col("Region ID") == 315).row(0, named=True)
	assert row["objects"] == 10
	assert row["region_area"] == pytest.approx(3.0)
	assert len(out) == 2


def test_from_table_matches_compute_animal_region_counts(quint_dir):
	from geobrain.scores import compute_animal_region_counts, load_refatlas_regions

	raw = load_refatlas_regions(quint_dir)
	expected = compute_animal_region_counts(raw)
	out = from_table(
		raw,
		area_unit="px2",
		column_map={"objects": "Object count", "region_area": "Region area"},
	)
	assert_frame_equal(out.drop("area_unit"), expected)


def test_from_table_keeps_hemispheres_separate_and_normalizes_labels():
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


def test_from_table_allows_missing_hemisphere_and_area():
	raw = _raw(hemisphere=["left", None, ""], region_area=[1.0, None, None])
	out = from_table(raw, area_unit="mm3")
	assert out["hemisphere"].null_count() == 2
	assert out["region_area"].null_count() == 2
	validate_quantification(out)


def test_from_table_drops_rows_without_region_with_warning():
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
def test_from_table_rejects_bad_arguments(kwargs, message):
	with pytest.raises(ValueError, match=message):
		from_table(_raw(), **kwargs)


@pytest.mark.parametrize(
	"raw, message",
	[
		(_raw().drop("region_area"), r"Missing column\(s\) \['region_area'\]"),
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
def test_from_table_rejects_bad_data(raw, message):
	with pytest.raises(ValueError, match=message):
		from_table(raw, area_unit="mm2")


def test_validate_quantification_rejects_mixed_units():
	out = from_table(_raw(), area_unit="mm2")
	out = out.with_columns(
		area_unit=pl.when(pl.int_range(pl.len()) == 0).then(pl.lit("px2")).otherwise("area_unit")
	)
	with pytest.raises(ValueError, match="different units"):
		validate_quantification(out)


def test_validate_quantification_rejects_non_integer_region_id():
	out = from_table(_raw(), area_unit="mm2")
	out = out.with_columns(pl.col("Region ID").cast(pl.Float64))
	with pytest.raises(ValueError, match="must be int"):
		validate_quantification(out)


def test_validate_quantification_rejects_pandas():
	out = from_table(_raw(), area_unit="mm2").to_pandas()
	with pytest.raises(TypeError, match="polars DataFrame"):
		validate_quantification(out)


# --- loader registry ------------------------------------------------------------


@pytest.fixture
def clean_registry(monkeypatch):
	"""Give each test an empty loader registry."""
	monkeypatch.setattr(geobrain_io, "_LOADERS", {})


def test_load_quantification_calls_registered_loader(clean_registry):
	calls = {}

	@register_loader("Fake")
	def from_fake(path, scale=1):
		calls["args"] = (path, scale)
		return from_table(_raw(), area_unit="mm2")

	out = load_quantification("some/dir", source_software="Fake", scale=2)
	assert calls["args"] == ("some/dir", 2)
	assert list(out.columns) == list(SCORE_INPUT)
	assert get_supported_source_software() == ["Fake"]


def test_register_loader_rejects_duplicate_name(clean_registry):
	register_loader("Fake")(lambda path: None)
	with pytest.raises(ValueError, match="already registered"):
		register_loader("Fake")(lambda path: None)


def test_load_quantification_unknown_source_lists_supported(clean_registry):
	register_loader("Fake")(lambda path: None)
	with pytest.raises(ValueError, match=r"Unknown source_software 'Nope'.*\['Fake'\]"):
		load_quantification("x", source_software="Nope")


def test_load_quantification_validates_loader_output(clean_registry):
	register_loader("Broken")(lambda path: _raw())  # forgot from_table: no area_unit
	with pytest.raises(ValueError, match="area_unit"):
		load_quantification("x", source_software="Broken")
