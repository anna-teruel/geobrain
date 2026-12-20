"""Tests for geobrain.brainglobe_atlas, geobrain.io.load_atlas and species handling downstream of it.

brainglobe_atlasapi's BrainGlobeAtlas is replaced by an in-memory fake so nothing is downloaded.
"""

import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, Never

import numpy as np
import pandas as pd
import pytest

import geobrain.brainglobe_atlas as atlas_module
from geobrain.app import figure
from geobrain.brainglobe_atlas import BrainGlobeAtlas
from geobrain.build_geoJSON import build_geojson
from geobrain.io import load_atlas


def _fake_atlas(
	name: str = "fake_mouse_25um",
	species: str = "Mus musculus",
	origin: tuple[str, str, str] = ("a", "s", "r"),
	resolution: tuple[float, float, float] = (25.0, 25.0, 25.0),
	annotation: np.ndarray | None = None,
) -> SimpleNamespace:
	structures = {
		997: {
			"id": 997,
			"acronym": "root",
			"name": "root",
			"parent_structure_id": np.nan,  # what BrainGlobe gives the root
			"structure_id_path": [997],
			"rgb_triplet": [255, 255, 255],
		},
		315: {
			"id": 315,
			"acronym": "Isocortex",
			"name": "Isocortex",
			"parent_structure_id": 997.0,
			"structure_id_path": [997, 315],
			"rgb_triplet": [112, 255, 113],
		},
		182305693: {
			"id": 182305693,
			"acronym": "SSp-un1",
			"name": "Primary somatosensory area, unassigned, layer 1",
			# brainglobe_atlasapi reads parents as uint16: 182305689 wraps to 50073
			"parent_structure_id": 50073,
			"structure_id_path": [997, 182305689, 182305693],
			"rgb_triplet": [24, 128, 100],
		},
	}
	return SimpleNamespace(
		atlas_name=name,
		metadata={"species": species},
		space=SimpleNamespace(origin=origin),
		resolution=resolution,
		annotation=annotation,
		structures=structures,
	)


@pytest.fixture
def use_fake_atlas(monkeypatch: pytest.MonkeyPatch) -> Callable[..., SimpleNamespace]:
	"""Patch brainglobe_atlasapi's BrainGlobeAtlas; call the returned function with _fake_atlas kwargs."""

	def install(**kwargs: Any) -> SimpleNamespace:
		fake = _fake_atlas(**kwargs)
		monkeypatch.setattr(atlas_module, "_BGAtlas", lambda name: fake)
		return fake

	return install


# --- BrainGlobeAtlas -----------------------------------------------------


def test_structure_df_schema_and_values(use_fake_atlas: Callable[..., SimpleNamespace]) -> None:
	use_fake_atlas()
	df = BrainGlobeAtlas("fake_mouse_25um").structure_df

	assert list(df.columns) == [
		"id",
		"acronym",
		"name",
		"parent_structure_id",
		"structure_id_path",
		"color_hex_triplet",
	]
	rows = df.set_index("id").to_dict(orient="index")
	assert rows[315]["color_hex_triplet"] == "70FF71"
	assert rows[315]["parent_structure_id"] == 997
	assert type(rows[315]["parent_structure_id"]) is int
	assert rows[997]["parent_structure_id"] is None
	# Parent comes from structure_id_path, not the uint16-truncated field.
	assert rows[182305693]["parent_structure_id"] == 182305689


def test_structure_df_serializes_to_valid_json(
	use_fake_atlas: Callable[..., SimpleNamespace],
) -> None:
	# NaN would be written as a bare `NaN` token, which is not valid JSON.
	use_fake_atlas()
	records = BrainGlobeAtlas("fake_mouse_25um").structure_df.to_dict(orient="records")
	json.loads(json.dumps(records, allow_nan=False))


@pytest.mark.parametrize(
	"species, expected",
	[("Mus musculus", "mouse"), ("mus musculus ", "mouse"), ("Homo sapiens", "Homo sapiens")],
)
def test_species_maps_to_common_name(
	use_fake_atlas: Callable[..., SimpleNamespace], species: str, expected: str
) -> None:
	use_fake_atlas(species=species)
	assert BrainGlobeAtlas("fake").species == expected


def test_name_and_resolution(use_fake_atlas: Callable[..., SimpleNamespace]) -> None:
	use_fake_atlas(name="allen_mouse_25um")
	atlas = load_atlas("allen_mouse_25um")
	assert atlas.name == "allen_mouse_25um"
	assert atlas.resolution_um == 25.0


def test_anisotropic_atlas_exposes_voxel_size(
	use_fake_atlas: Callable[..., SimpleNamespace],
) -> None:
	use_fake_atlas(resolution=(2.542, 1.2407, 1.2407))
	atlas = BrainGlobeAtlas("fake")
	assert atlas.voxel_size_um == (2.542, 1.2407, 1.2407)
	with pytest.raises(ValueError, match="anisotropic"):
		atlas.resolution_um


def test_build_slice_geometry_stretches_anisotropic_voxels(structure_df: pd.DataFrame) -> None:
	# AP voxels twice as long as DV/LR: in a horizontal slice (rows = AP) a
	# 4x4-voxel block must be drawn twice as tall as it is wide.
	vol = np.zeros((10, 3, 10), dtype=np.uint32)
	vol[3:7, 1, 3:7] = 315
	geo, _ = figure.build_slice_geometry(
		volume=vol,
		structure_df=structure_df,
		orientation="horizontal",
		resolution_um=20.0,
		slice_indices=[1],
		min_area_px=0,
		smooth_sigma=0,
		polygon_mode="raster",
		species="rat",
		voxel_size_um=(20.0, 10.0, 10.0),
	)
	assert geo["dims"] == {"w": 10, "h": 20}
	ring = np.array(geo["by_slice"]["1"][0]["rings"][0])
	width = ring[:, 0].max() - ring[:, 0].min()
	height = ring[:, 1].max() - ring[:, 1].min()
	assert height == pytest.approx(2 * width, rel=0.1)


def test_non_asr_origin_raises(use_fake_atlas: Callable[..., SimpleNamespace]) -> None:
	use_fake_atlas(origin=("l", "s", "a"))
	with pytest.raises(ValueError, match="standard 'asr'"):
		BrainGlobeAtlas("fake")


# --- species downstream: build_geojson / build_slice_geometry ---------------


def test_build_geojson_from_non_mouse_atlas_by_index(
	use_fake_atlas: Callable[..., SimpleNamespace], synthetic_volume: np.ndarray
) -> None:
	use_fake_atlas(species="Homo sapiens", annotation=synthetic_volume)
	atlas = BrainGlobeAtlas("fake_human")
	geojson = build_geojson(
		volume=atlas.annotation,
		structure_df=atlas.structure_df,
		orientation="coronal",
		resolution_um=atlas.resolution_um,
		species=atlas.species,
		slice_indices=[1],
	)
	props = geojson["features"][0]["properties"]
	assert props["Region ID"] == 315
	assert props["coordinate_mm"] is None
	assert props["parent_structure_id"] == 997
	json.loads(json.dumps(geojson, allow_nan=False))


def test_build_geojson_non_mouse_rejects_bregma_coords(
	synthetic_volume: np.ndarray, structure_df: pd.DataFrame
) -> None:
	with pytest.raises(ValueError, match="only supported for species='mouse'"):
		build_geojson(
			volume=synthetic_volume,
			structure_df=structure_df,
			orientation="coronal",
			species="Homo sapiens",
			coords_mm=[-2.0],
		)


def test_build_geojson_mouse_keeps_coordinates(
	synthetic_volume: np.ndarray, structure_df: pd.DataFrame
) -> None:
	geojson = build_geojson(
		volume=synthetic_volume,
		structure_df=structure_df,
		orientation="coronal",
		species="mouse",
		slice_indices=[1],
	)
	assert geojson["features"][0]["properties"]["coordinate_mm"] is not None


@pytest.mark.parametrize("species, has_coord", [("mouse", True), ("Homo sapiens", False)])
def test_build_slice_geometry_coordinate_by_species(
	synthetic_volume: np.ndarray, structure_df: pd.DataFrame, species: str, has_coord: bool
) -> None:
	_, slices = figure.build_slice_geometry(
		volume=synthetic_volume,
		structure_df=structure_df,
		orientation="coronal",
		resolution_um=25,
		slice_indices=[1],
		species=species,
	)
	assert (slices[0]["coordinate_mm"] is not None) == has_coord


@pytest.mark.parametrize(
	("name", "species"),
	[
		("allen_mouse_25um", "mouse"),
		("whs_sd_rat_39um", "rat"),
		("nadkarni_mri_mouselemur_91um", "mouse lemur"),
		("african_molerat_20um", "african mole-rat"),
		("azba_zfish_4um", "zebrafish"),
		("mystery_brain_10um", atlas_module.OTHER_SPECIES),
	],
)
def test_atlas_species_from_name(name: str, species: str) -> None:
	assert atlas_module.atlas_species_from_name(name) == species


def test_list_available_atlases_merges_remote_and_downloaded(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr(
		atlas_module.list_atlases,
		"get_all_atlases_lastversions",
		lambda: {"allen_mouse_25um": "3.0", "admba_3d_p14_mouse_16.752um": "3.0"},
	)
	monkeypatch.setattr(
		atlas_module.list_atlases, "get_downloaded_atlases", lambda: ["whs_sd_rat_39um"]
	)
	atlas_module.list_available_atlases.cache_clear()
	try:
		catalog = atlas_module.list_available_atlases()
	finally:
		atlas_module.list_available_atlases.cache_clear()

	rows = catalog.set_index("name")
	assert set(rows.index) == {"allen_mouse_25um", "admba_3d_p14_mouse_16.752um", "whs_sd_rat_39um"}
	assert rows.loc["admba_3d_p14_mouse_16.752um", "resolution_um"] == 16.752
	assert rows.loc["whs_sd_rat_39um", "species"] == "rat"
	assert rows.loc["whs_sd_rat_39um", "downloaded"]
	assert not rows.loc["allen_mouse_25um", "downloaded"]


def test_list_available_atlases_offline_falls_back_to_allen_mouse(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	def _offline() -> Never:
		raise ConnectionError("no network")

	monkeypatch.setattr(atlas_module.list_atlases, "get_all_atlases_lastversions", _offline)
	monkeypatch.setattr(atlas_module.list_atlases, "get_downloaded_atlases", lambda: [])
	atlas_module.list_available_atlases.cache_clear()
	try:
		catalog = atlas_module.list_available_atlases()
	finally:
		atlas_module.list_available_atlases.cache_clear()

	assert list(catalog["name"]) == [f"allen_mouse_{r}um" for r in (10, 25, 50, 100)]


def test_ui_atlas_options_chain() -> None:
	from geobrain.app import layout

	catalog = atlas_module.pd.DataFrame(
		[
			("allen_mouse_25um", "allen_mouse", "mouse", 25.0, True),
			("allen_mouse_10um", "allen_mouse", "mouse", 10.0, False),
			("whs_sd_rat_39um", "whs_sd_rat", "rat", 39.0, False),
		],
		columns=["name", "atlas", "species", "resolution_um", "downloaded"],
	)
	assert [o["value"] for o in layout.species_options(catalog)] == ["mouse", "rat"]
	assert layout.atlas_options(catalog, "rat") == [{"label": "whs_sd_rat", "value": "whs_sd_rat"}]
	res = layout.resolution_options(catalog, "allen_mouse")
	assert [o["value"] for o in res] == ["allen_mouse_25um", "allen_mouse_10um"]
	assert res[0]["label"] == "25 µm (downloaded)"
	assert layout.pick_option(res, "missing") == "allen_mouse_25um"


def test_build_geojson_stretches_anisotropic_voxels(structure_df: pd.DataFrame) -> None:
	# AP voxels twice as long as DV/LR: in a horizontal slice (rows = AP) a
	# 4x4-voxel block is twice as tall as wide, also after lon/lat scaling.
	vol = np.zeros((10, 3, 10), dtype=np.uint32)
	vol[3:7, 1, 3:7] = 315
	geojson = build_geojson(
		volume=vol,
		structure_df=structure_df,
		orientation="horizontal",
		voxel_size_um=(20.0, 10.0, 10.0),
		species="rat",
		slice_indices=[1],
		min_area_px=0,
		simplify_px=0,
		polygon_mode="raster",
	)
	feat = geojson["features"][0]
	pts = np.array([p for poly in feat["geometry"]["coordinates"] for ring in poly for p in ring])
	width = np.ptp(pts[:, 0])
	height = np.ptp(pts[:, 1])
	assert height == pytest.approx(2 * width)
	assert feat["properties"]["resolution_um"] == 10.0  # along the DV slicing axis
	assert feat["properties"]["voxel_size_um"] == [20.0, 10.0, 10.0]


def test_download_progress_reports_and_restores() -> None:
	"""Inside the block BrainGlobe's fsspec callback reports (done, total) to the
	handler; afterwards the original callback class is back in place."""
	from brainglobe_atlasapi import bg_atlas, core

	originals = (bg_atlas.TqdmCallback, core.TqdmCallback)
	seen = []
	with atlas_module.download_progress(lambda done, total: seen.append((done, total))):
		callback = core.TqdmCallback()  # what brainglobe_atlasapi passes to fs.get
		callback.set_size(2)
		callback.relative_update(1)
		callback.relative_update(1)
	assert seen == [(0, 2), (1, 2), (2, 2)]
	assert (bg_atlas.TqdmCallback, core.TqdmCallback) == originals
