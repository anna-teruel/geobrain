"""Tests for coordinate <-> slice-index conversions and range generation."""

from collections.abc import Callable

import numpy as np
import pytest

from geobrain.geometry.coord_system import (
	_require_mouse,
	coord_mm_to_slice_index,
	get_ccf_config,
	range_mm_to_slice_indices,
	slice_index_to_coordinate_mm,
)
from geobrain.types import Orientation


def test_get_ccf_config_bregma_indices() -> None:
	cfg = get_ccf_config(25)
	assert cfg.resolution_um == 25
	assert cfg.bregma_ml_index == 216  # round(5400 / 25)
	assert cfg.bregma_dv_index == 18  # round(450 / 25)
	assert cfg.bregma_ap_index == 228  # round(5700 / 25)


@pytest.mark.parametrize(
	"resolution, expected_ap",
	[(10, 570), (25, 228), (50, 114), (100, 57)],
)
def test_get_ccf_config_scales_with_resolution(resolution: float, expected_ap: int) -> None:
	assert get_ccf_config(resolution).bregma_ap_index == expected_ap


def test_coord_mm_to_slice_index_doc_example() -> None:
	# AP = -2.0 mm at 25 um -> coronal slice index 308 (see docstring example).
	assert coord_mm_to_slice_index(-2.0, orientation="coronal", resolution_um=25) == 308


def test_coord_mm_to_slice_index_bregma_is_zero_offset() -> None:
	cfg = get_ccf_config(25)
	assert coord_mm_to_slice_index(0.0, "coronal", 25) == cfg.bregma_ap_index
	assert coord_mm_to_slice_index(0.0, "sagittal", 25) == cfg.bregma_ml_index
	assert coord_mm_to_slice_index(0.0, "horizontal", 25) == cfg.bregma_dv_index


def test_coord_mm_to_slice_index_unknown_orientation() -> None:
	with pytest.raises(ValueError):
		coord_mm_to_slice_index(0.0, orientation="oblique", resolution_um=25)  # ty: ignore[invalid-argument-type] - on purpose


@pytest.mark.parametrize("orientation", ["coronal", "sagittal", "horizontal"])
@pytest.mark.parametrize("coord_mm", [-3.0, -1.5, 0.0, 2.4])
def test_coord_index_roundtrip(orientation: Orientation, coord_mm: float) -> None:
	idx = coord_mm_to_slice_index(coord_mm, orientation, 25)
	back = slice_index_to_coordinate_mm(idx, orientation, 25)
	# Round-trip is exact up to the voxel quantization (resolution / 1000 mm).
	assert back == pytest.approx(coord_mm, abs=25 / 1000.0)


def test_slice_index_to_coordinate_unknown_orientation() -> None:
	with pytest.raises(ValueError):
		slice_index_to_coordinate_mm(100, orientation="oblique", resolution_um=25)  # ty: ignore[invalid-argument-type] - on purpose


def test_range_from_coords_list_sorted_and_unique() -> None:
	# Duplicate coordinates collapse; result is sorted ascending.
	out = range_mm_to_slice_indices(coords_mm=[2.0, -2.0, 2.0], resolution_um=25)
	expected = sorted({coord_mm_to_slice_index(c, "coronal", 25) for c in [2.0, -2.0]})
	assert out == expected


def test_range_interval_no_step_returns_contiguous() -> None:
	out = range_mm_to_slice_indices(start_mm=-3.0, end_mm=-2.0, resolution_um=25)
	i0 = coord_mm_to_slice_index(-3.0, "coronal", 25)
	i1 = coord_mm_to_slice_index(-2.0, "coronal", 25)
	lo, hi = sorted((i0, i1))
	assert out == list(range(lo, hi + 1))
	# Contiguous: every consecutive pair differs by 1.
	assert all(b - a == 1 for a, b in zip(out, out[1:]))


def test_range_interval_with_step_samples_and_dedupes() -> None:
	out = range_mm_to_slice_indices(start_mm=-3.0, end_mm=-1.0, step_mm=0.5, resolution_um=25)
	assert out == sorted(set(out))
	assert len(out) >= 2


def test_range_requires_coords_or_bounds() -> None:
	with pytest.raises(ValueError):
		range_mm_to_slice_indices()
	with pytest.raises(ValueError):
		range_mm_to_slice_indices(start_mm=-2.0)  # missing end_mm


def test_range_step_must_be_positive() -> None:
	with pytest.raises(ValueError):
		range_mm_to_slice_indices(start_mm=-3.0, end_mm=-1.0, step_mm=0.0)
	with pytest.raises(ValueError):
		range_mm_to_slice_indices(start_mm=-3.0, end_mm=-1.0, step_mm=-0.5)


def test_range_step_does_not_overshoot_end() -> None:
	# A step that does not evenly divide the interval must not sample a
	# coordinate beyond end_mm (np.arange(..., hi + step, step) overshoots).
	out = range_mm_to_slice_indices(start_mm=-3.0, end_mm=-1.0, step_mm=0.7, resolution_um=25)
	i0 = coord_mm_to_slice_index(-3.0, "coronal", 25)
	i1 = coord_mm_to_slice_index(-1.0, "coronal", 25)
	lo, hi = sorted((i0, i1))
	assert min(out) >= lo
	assert max(out) <= hi


@pytest.mark.parametrize("orientation", ["sagittal", "horizontal"])
def test_range_interval_other_orientations(orientation: Orientation) -> None:
	out = range_mm_to_slice_indices(
		start_mm=-1.0,
		end_mm=1.0,
		orientation=orientation,
		resolution_um=25,
	)

	assert len(out) > 0
	assert out == sorted(out)


# --- species guard (bregma is mouse-only, see issue #40 discussion) ---------


@pytest.mark.parametrize("species", ["human", "Mouse "])
def test_require_mouse_rejects_non_mouse(species: str) -> None:
	with pytest.raises(ValueError):
		_require_mouse(species)


def test_require_mouse_accepts_case_insensitive_mouse() -> None:
	_require_mouse("mouse")
	_require_mouse("MOUSE")


@pytest.mark.parametrize(
	"func, kwargs",
	[
		(get_ccf_config, dict(resolution_um=25)),
		(coord_mm_to_slice_index, dict(coord_mm=-2.0, resolution_um=25)),
		(slice_index_to_coordinate_mm, dict(slice_index=308, resolution_um=25)),
		(range_mm_to_slice_indices, dict(coords_mm=[0.0], resolution_um=25)),
	],
)
def test_species_guard_propagates_to_public_api(
	func: Callable[..., object], kwargs: dict[str, object]
) -> None:
	# Each public function must forward species= to get_ccf_config() rather
	# than silently defaulting to "mouse" internally.
	with pytest.raises(ValueError):
		func(species="human", **kwargs)


def test_has_bregma_only_for_mouse() -> None:
	from geobrain.geometry.coord_system import has_bregma

	assert has_bregma("mouse") and has_bregma("Mouse")
	assert not has_bregma("Homo sapiens")


def test_atlas_range_mm_to_slice_indices() -> None:
	from geobrain.geometry.coord_system import atlas_extent_mm, atlas_range_mm_to_slice_indices

	shape = (40, 30, 20)  # coronal 40, horizontal 30, sagittal 20 slices
	assert atlas_extent_mm(shape, "coronal", 500) == 19.5
	assert atlas_extent_mm(shape, "sagittal", 500) == 9.5

	# every slice when no step; ends in either order
	assert atlas_range_mm_to_slice_indices(2.0, 0.0, shape, resolution_um=500) == [0, 1, 2, 3, 4]
	assert atlas_range_mm_to_slice_indices(0.0, 5.0, shape, step_mm=2.5, resolution_um=500) == [
		0,
		5,
		10,
	]
	# positions outside the volume are dropped, not clipped
	assert atlas_range_mm_to_slice_indices(
		8.0, 12.0, shape, step_mm=1.0, orientation="sagittal", resolution_um=500
	) == [16, 18]
	assert atlas_range_mm_to_slice_indices(-3.0, -1.0, shape, resolution_um=500) == []
	with pytest.raises(ValueError):
		atlas_range_mm_to_slice_indices(0.0, 1.0, shape, step_mm=0, resolution_um=500)


def test_slice_axis_matches_get_slice_view() -> None:
	from geobrain.geometry.coord_system import SLICE_AXIS

	assert [SLICE_AXIS[o] for o in ("coronal", "horizontal", "sagittal")] == [0, 1, 2]


def test_axis_tables_are_read_only() -> None:
	from geobrain.geometry.coord_system import PLANE_AXES, SLICE_AXIS

	with pytest.raises(TypeError):
		SLICE_AXIS["coronal"] = 1  # ty: ignore[invalid-assignment]
	with pytest.raises(TypeError):
		PLANE_AXES["coronal"] = (0, 1)  # ty: ignore[invalid-assignment]


def test_labelled_slice_bounds_ignores_empty_padding() -> None:
	from geobrain.geometry.coord_system import labelled_slice_bounds

	vol = np.zeros((40, 20, 30), dtype=np.uint32)
	vol[5:9, 2:4, 10:25] = 7
	vol[33, 15, 12] = 8
	# chunk=16 so the tissue straddles chunk borders
	assert labelled_slice_bounds(vol, chunk=16) == ((5, 33), (2, 15), (10, 24))
	assert labelled_slice_bounds(np.zeros((3, 4, 5))) == ((0, 2), (0, 3), (0, 4))


def test_pixel_scale_and_plane_axes() -> None:
	from geobrain.geometry.coord_system import PLANE_AXES, pixel_scale

	assert PLANE_AXES["coronal"] == (1, 2)
	assert PLANE_AXES["horizontal"] == (0, 2)
	assert PLANE_AXES["sagittal"] == (0, 1)
	voxel = (2.542, 1.2407, 1.2407)  # kocher_bumblebee_2.542um
	assert pixel_scale("coronal", voxel) == (1.0, 1.0)
	assert pixel_scale("horizontal", voxel) == pytest.approx((1.0, 2.542 / 1.2407))
	assert pixel_scale("sagittal", voxel) == pytest.approx((1.0, 2.542 / 1.2407))
	assert pixel_scale("coronal", (25.0, 25.0, 25.0)) == (1.0, 1.0)
