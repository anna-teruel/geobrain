"""Tests for slice extraction, mask polygonization, and geometry assembly."""

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import MultiPolygon, Polygon

from geobrain.geometry.build import (
	build_geometry,
	clean_polygons_geometry,
	get_slice_view,
	mask_to_polygon,
)
from geobrain.types import PolygonMode


def test_get_slice_view_per_orientation() -> None:
	vol = np.arange(2 * 3 * 4).reshape(2, 3, 4)
	assert np.array_equal(get_slice_view(vol, 1, "coronal"), vol[1, :, :])
	assert np.array_equal(get_slice_view(vol, 2, "sagittal"), vol[:, :, 2])
	assert np.array_equal(get_slice_view(vol, 0, "horizontal"), vol[:, 0, :])


def test_get_slice_view_unknown_orientation() -> None:
	with pytest.raises(ValueError):
		get_slice_view(np.zeros((2, 2, 2)), 0, "oblique")  # ty: ignore[invalid-argument-type] - on purpose


def _square(side: float, offset: float = 0.0) -> Polygon:
	o = offset
	return Polygon([(o, o), (o + side, o), (o + side, o + side), (o, o + side)])


def test_clean_polygons_drops_small_components() -> None:
	big = _square(10)  # area 100
	tiny = _square(1, offset=20)  # area 1, well separated
	result = clean_polygons_geometry([big, tiny], min_area_px=5.0, simplify_px=0.0)
	assert isinstance(result, MultiPolygon)
	# Only the big square survives the min-area filter.
	assert len(result.geoms) == 1
	assert result.area == pytest.approx(100.0, rel=1e-6)


def test_clean_polygons_repairs_invalid_geometry() -> None:
	# Self-intersecting "bow-tie" is invalid; buffer(0) should repair it.
	bowtie = Polygon([(0, 0), (4, 4), (4, 0), (0, 4)])
	assert not bowtie.is_valid
	result = clean_polygons_geometry([bowtie], min_area_px=1.0, simplify_px=0.0)
	assert result is not None
	assert result.is_valid


def test_clean_polygons_empty_input_returns_none() -> None:
	assert clean_polygons_geometry([], min_area_px=1.0, simplify_px=0.0) is None


@pytest.mark.parametrize("mode", ["raster", "contour"])
def test_mask_to_polygon_solid_block(mode: PolygonMode) -> None:
	mask = np.zeros((20, 20), dtype=bool)
	mask[3:17, 3:17] = True
	geom = mask_to_polygon(mask, min_area_px=5.0, simplify_px=0.5, polygon_mode=mode)
	assert isinstance(geom, MultiPolygon)
	assert geom.area > 0


def test_mask_to_polygon_empty_mask_returns_none() -> None:
	mask = np.zeros((10, 10), dtype=bool)
	assert mask_to_polygon(mask, min_area_px=5.0, simplify_px=0.5) is None


def test_mask_to_polygon_unknown_mode() -> None:
	mask = np.ones((10, 10), dtype=bool)
	with pytest.raises(ValueError):
		mask_to_polygon(mask, min_area_px=5.0, simplify_px=0.5, polygon_mode="bogus")  # ty: ignore[invalid-argument-type] - on purpose


def test_build_geometry_integration(
	synthetic_volume: np.ndarray, structure_df: pd.DataFrame
) -> None:
	geometry, slices = build_geometry(
		volume=synthetic_volume,
		structure_df=structure_df,
		orientation="coronal",
		resolution_um=25,
		slice_indices=[0, 1, 2],
		min_area_px=5.0,
		simplify_px=0.5,
		polygon_mode="raster",
	)

	assert geometry["orientation"] == "coronal"
	assert geometry["dims"] == {"w": 30, "h": 30}
	assert [s["slice_index"] for s in slices] == [0, 1, 2]
	assert geometry["by_slice"]["0"] == geometry["by_slice"]["2"] == []

	(region,) = geometry["by_slice"]["1"]
	assert region["rid"] == 315
	assert region["name"] == "Isocortex"
	# Pixel coordinates, not rescaled: the 20x20 block spans 5..25.
	coords = np.array([pt for ring in region["rings"] for pt in ring])
	assert coords.min() == pytest.approx(5.0)
	assert coords.max() == pytest.approx(25.0)


def test_build_geometry_requires_exactly_one_selection(
	synthetic_volume: np.ndarray, structure_df: pd.DataFrame
) -> None:
	# Both slice_indices and coords_mm -> error.
	with pytest.raises(ValueError):
		build_geometry(
			volume=synthetic_volume,
			structure_df=structure_df,
			orientation="coronal",
			slice_indices=[1],
			coords_mm=[-2.0],
		)
	# No selection method at all -> error.
	with pytest.raises(ValueError):
		build_geometry(
			volume=synthetic_volume,
			structure_df=structure_df,
			orientation="coronal",
		)


def test_build_geometry_from_coords_mm(
	synthetic_volume: np.ndarray, structure_df: pd.DataFrame
) -> None:
	# synthetic_volume has only 3 coronal slices, with structures on index 1.
	# At 25 um, bregma AP index is 228, so the coord that maps to slice 1 is
	# (228 - 1) * 25 / 1000 = 5.675 mm.
	geometry, slices = build_geometry(
		volume=synthetic_volume,
		structure_df=structure_df,
		orientation="coronal",
		resolution_um=25,
		coords_mm=[5.675],
		polygon_mode="raster",
	)

	assert slices == [{"slice_index": 1, "coordinate_mm": 5.675}]
	assert [r["rid"] for r in geometry["by_slice"]["1"]] == [315]


def test_build_geometry_reports_progress(
	synthetic_volume: np.ndarray, structure_df: pd.DataFrame
) -> None:
	calls = []
	build_geometry(
		synthetic_volume,
		structure_df,
		"coronal",
		slice_indices=[0, 1],
		progress=lambda i, n, si: calls.append((i, n, si)),
	)
	assert calls == [(1, 2, 0), (2, 2, 1)]


@pytest.mark.parametrize("index", [-1, 3])
def test_get_slice_view_rejects_out_of_range(index: int) -> None:
	# -1 would otherwise silently return the last slice.
	with pytest.raises(IndexError):
		get_slice_view(np.zeros((3, 4, 5)), index, "coronal")
