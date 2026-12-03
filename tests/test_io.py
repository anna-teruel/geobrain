"""Tests for I/O helpers: GeoJSON / score loading and figure export."""

import json
import os

import pandas as pd
import plotly.graph_objects as go
import pytest

import geobrain.io as geobrain_io
from geobrain.io import (
	SCORE_INPUT,
	_quint_animal_id,
	from_quint,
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
	src = pd.DataFrame({"Region ID": [315, 672], "density": [0.3, 0.2]})
	path = tmp_path / "scores.csv"
	src.to_csv(path, index=False)
	out = load_score(str(path))
	pd.testing.assert_frame_equal(out, src)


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


def test_from_table_returns_shared_columns_in_order():
	out = from_table(_raw(), area_unit="mm2")
	assert list(out.columns) == list(SCORE_INPUT)
	assert set(out["area_unit"]) == {"mm2"}
	assert str(out["Region ID"].dtype) == "Int64"
	validate_quantification(out)


def test_from_table_renames_with_column_map_and_drops_extra_columns():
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


def test_from_table_sums_counts_and_averages_area_per_animal_region():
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
	assert out["hemisphere"].isna().sum() == 2
	assert out["region_area"].isna().sum() == 2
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
def test_from_table_rejects_bad_data(raw, message):
	with pytest.raises(ValueError, match=message):
		from_table(raw, area_unit="mm2")


def test_validate_quantification_rejects_mixed_units():
	out = from_table(_raw(), area_unit="mm2")
	out.loc[0, "area_unit"] = "px2"
	with pytest.raises(ValueError, match="different units"):
		validate_quantification(out)


def test_validate_quantification_rejects_non_integer_region_id():
	out = from_table(_raw(), area_unit="mm2")
	out["Region ID"] = out["Region ID"].astype(float)
	with pytest.raises(ValueError, match="must be int"):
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


# --- QUINT loader ---------------------------------------------------------------


@pytest.mark.parametrize(
	"filename, expected",
	[
		("A1_RefAtlasRegions.csv", "A1"),
		("/some/path/A2_RefAtlasRegions.csv", "A2"),
		("grp1-2_RefAtlasRegions.csv", "grp1"),  # cut at the first dash
	],
)
def test_quint_animal_id(filename, expected):
	assert _quint_animal_id(filename) == expected


def test_from_quint_returns_one_row_per_animal_and_region(quint_dir):
	with pytest.warns(UserWarning, match="px2"):
		out = from_quint(quint_dir)

	# Values from the quint_dir fixture. Background (0) and root (997) are kept:
	# they aren't universal across atlases (see #40), so filtering is left to
	# the caller. A1's region 315 is split into two rows (4 + 6).
	regions = {0: "Clear Label", 315: "Isocortex", 672: "Caudoputamen", 997: "root"}
	counts = {
		"A1": [1, 10, 0, 0],
		"A2": [1, 20, 4, 0],
		"A3": [1, 6, 2, 0],
		"A4": [1, 8, 0, 0],
	}
	expected = pd.DataFrame(
		{
			"animal": [a for a in counts for _ in regions],
			"Region ID": pd.array(list(regions) * len(counts), dtype="Int64"),
			"Region name": list(regions.values()) * len(counts),
			"objects": [c for a in counts for c in counts[a]],
			"region_area": [0.0, 100.0, 50.0, 72746.0] * len(counts),
			"area_unit": "px2",
		}
	)
	pd.testing.assert_frame_equal(out, expected, check_dtype=False)
	assert str(out["Region ID"].dtype) == "Int64"


def test_from_quint_converts_area_to_mm2_with_pixel_size(quint_dir, recwarn):
	out = from_quint(quint_dir, pixel_size_um=2.0)
	assert set(out["area_unit"]) == {"mm2"}
	area = out.loc[(out["animal"] == "A1") & (out["Region ID"] == 315), "region_area"].iloc[0]
	# 100 px2 * (2 um = 0.002 mm)^2 = 0.0004 mm2
	assert area == pytest.approx(100 * 0.002**2)
	assert not [w for w in recwarn if "px2" in str(w.message)]


def test_from_quint_custom_column_names_and_separator(tmp_path):
	(tmp_path / "M7_RefAtlasRegions.csv").write_text(
		"id,name,count,area\n315,Isocortex,3,10.0\n", encoding="utf-8"
	)
	out = from_quint(
		str(tmp_path),
		sep=",",
		pixel_size_um=1.0,
		col_id="id",
		col_name="name",
		col_count="count",
		col_area="area",
	)
	assert list(out.columns) == list(SCORE_INPUT)
	assert out.iloc[0][["animal", "Region ID", "objects"]].tolist() == ["M7", 315, 3]


def test_from_quint_no_files_raises(tmp_path):
	with pytest.raises(FileNotFoundError, match="RefAtlasRegions"):
		from_quint(str(tmp_path))


def test_quint_is_registered(quint_dir):
	assert "QUINT" in get_supported_source_software()
	with pytest.warns(UserWarning):
		via_registry = load_quantification(quint_dir, source_software="QUINT")
		direct = from_quint(quint_dir)
	pd.testing.assert_frame_equal(via_registry, direct)
