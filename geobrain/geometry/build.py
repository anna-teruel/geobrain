"""
Trace atlas slices into region polygons: the geometry payload GeoBrain renders.
"""

from collections.abc import Callable, Iterable, Iterator

import numpy as np
import pandas as pd
from rasterio.features import shapes
from rasterio.transform import Affine
from scipy.ndimage import find_objects, gaussian_filter
from shapely.affinity import scale as scale_geometry
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import unary_union
from skimage import measure
from tqdm.auto import tqdm

from geobrain.geometry.coord_system import (
	coord_mm_to_slice_index,
	pixel_scale,
	range_mm_to_slice_indices,
	slice_axis,
	slice_index_to_coordinate_mm,
)
from geobrain.types import Dims, Geometry, Orientation, PolygonMode, Region, SliceMeta

# (slice_index, slice_shape, [(region_id, polygons)]) for one traced slice.
type TracedSlice = tuple[int, tuple[int, int], list[tuple[int, MultiPolygon]]]


def get_slice_view(
	volume: np.ndarray,
	index: int,
	orientation: Orientation,
) -> np.ndarray:
	"""
	Extract a 2D slice from a 3D annotation volume.

	Args:
	    volume: 3D annotation volume.
	    index: Slice index along the chosen orientation.
	    orientation: Anatomical slicing direction.

	Returns:
	    2D array representing the selected slice.

	Raises:
	    ValueError: If orientation is unknown.
	    IndexError: If index is outside the volume along that axis.
	"""
	try:
		axis = slice_axis(orientation)
	except KeyError:
		raise ValueError(f"Unknown orientation: {orientation}") from None
	n = volume.shape[axis]
	# Negative indices would silently wrap to the far end of the atlas.
	if not 0 <= index < n:
		raise IndexError(
			f"Slice index {index} is outside the atlas (0-{n - 1}) for {orientation} slicing."
		)
	return volume[(slice(None),) * axis + (index,)]


def clean_polygons_geometry(
	polys: list[Polygon],
	min_area_px: float,
	simplify_px: float,
) -> MultiPolygon | None:
	"""
	Validate, simplify, filter, and merge a list of raw Shapely polygons.

	Steps applied in order:
	    1. Skip empty geometries.
	    2. Repair invalid geometries with a zero-width buffer.
	    3. Simplify with Douglas-Peucker (if simplify_px > 0).
	    4. Drop components smaller than min_area_px.
	    5. Merge all survivors with unary_union into a single MultiPolygon.

	Args:
	    polys: Raw candidate polygons from rasterization or contour extraction.
	    min_area_px: Minimum polygon area in pixels. Smaller components are discarded.
	    simplify_px: Simplification tolerance in pixels (Douglas-Peucker).
	        Pass 0 to skip simplification.

	Returns:
	    Merged geometry, or None if nothing survives cleaning.
	"""
	survivors: list[Polygon] = []

	for poly in polys:
		if poly.is_empty:
			continue
		if not poly.is_valid:
			poly = poly.buffer(0)
		if poly.is_empty:
			continue

		if simplify_px > 0:
			poly = poly.simplify(simplify_px, preserve_topology=True)
			if poly.is_empty:
				continue

		# Flatten MultiPolygons that simplification may have produced.
		if isinstance(poly, Polygon):
			if poly.area >= min_area_px:
				survivors.append(poly)
		elif isinstance(poly, MultiPolygon):
			survivors.extend(p for p in poly.geoms if p.area >= min_area_px)

	if not survivors:
		return None

	merged = unary_union(survivors)
	if merged.is_empty:
		return None

	# Normalise output type to always be MultiPolygon.
	if isinstance(merged, Polygon):
		return MultiPolygon([merged])
	if isinstance(merged, MultiPolygon):
		return merged

	return None


def mask_to_polygon(
	mask: np.ndarray,
	min_area_px: float,
	simplify_px: float,
	polygon_mode: PolygonMode = "contour",
	smooth_sigma: float = 1.0,
	offset: tuple[int, int] = (0, 0),
) -> MultiPolygon | None:
	"""
	Convert a binary mask into cleaned polygon geometry.

	"raster" traces pixel boundaries: axis-aligned edges that follow the
	voxels, fast but blocky at coarse resolutions. "contour" takes the 0.5
	iso-contour of the Gaussian-smoothed mask: smoother, slower. Both pass
	through clean_polygons_geometry.

	Args:
	    mask: 2D binary mask for a single brain region.
	    min_area_px: Minimum polygon area in pixels.
	    simplify_px: Simplification tolerance in pixels.
	    polygon_mode: "raster" is faster; "contour" produces smoother boundaries.
	    smooth_sigma: Gaussian sigma, used only when polygon_mode="contour".
	    offset: (x, y) added to the output, for a mask cropped out of a larger slice.

	Returns:
	    Cleaned geometry, or None if the mask is empty or too small.
	"""
	if polygon_mode == "raster":
		mask_u8 = mask.astype(np.uint8)
		traced = shapes(mask_u8, mask=mask_u8 > 0, transform=Affine.translation(*offset))
		polys = [shape(geom) for geom, _ in traced]
	elif polygon_mode == "contour":
		smoothed = gaussian_filter(mask.astype(float), sigma=smooth_sigma)
		# skimage returns (row, col); Shapely expects (x, y) = (col, row).
		polys = [
			Polygon(c[:, ::-1] + offset)
			for c in measure.find_contours(smoothed, level=0.5)
			if len(c) >= 3
		]
	else:
		raise ValueError(f"Unknown polygon_mode: {polygon_mode!r}. Choose 'raster' or 'contour'.")
	return clean_polygons_geometry(polys, min_area_px, simplify_px)


def slice_regions(
	volume: np.ndarray,
	slice_indices: Iterable[int],
	orientation: Orientation,
	voxel_size_um: tuple[float, float, float],
	min_area_px: float = 5.0,
	simplify_px: float = 0.8,
	smooth_sigma: float = 1.0,
	polygon_mode: PolygonMode = "contour",
) -> Iterator[TracedSlice]:
	"""
	Yield ``(slice_index, slice_shape, regions)`` for each requested slice.

	``regions`` is a list of ``(region_id, MultiPolygon)`` in slice pixel
	coordinates (x = column, y = row), stretched by the in-plane voxel sizes
	when anisotropic.
	"""
	sx, sy = pixel_scale(orientation, voxel_size_um)
	# Crop margin past gaussian_filter's kernel radius (truncate=4) so smoothing
	# inside the crop sees only zeros beyond it: same values as on the full slice.
	pad = int(4.0 * smooth_sigma + 0.5) + 1 if polygon_mode == "contour" else 0
	for si in slice_indices:
		si = int(si)
		slice_img = get_slice_view(volume, si, orientation)
		n_rows, n_cols = slice_img.shape
		unique_ids, labels = np.unique(slice_img, return_inverse=True)
		labels = labels.reshape(slice_img.shape)
		regions: list[tuple[int, MultiPolygon]] = []
		# find_objects skips label 0, hence the +1; entry i is unique_ids[i].
		for i, (rows, cols) in enumerate(find_objects(labels + 1)):
			rid = unique_ids[i]
			if rid == 0:  # background
				continue
			r0, r1 = max(rows.start - pad, 0), min(rows.stop + pad, n_rows)
			c0, c1 = max(cols.start - pad, 0), min(cols.stop + pad, n_cols)
			geom = mask_to_polygon(
				mask=(labels[r0:r1, c0:c1] == i),
				min_area_px=min_area_px,
				simplify_px=simplify_px,
				polygon_mode=polygon_mode,
				smooth_sigma=smooth_sigma,
				offset=(c0, r0),
			)
			if geom is None:
				continue
			if (sx, sy) != (1.0, 1.0):
				geom = scale_geometry(geom, xfact=sx, yfact=sy, origin=(0, 0))
			regions.append((int(rid), geom))
		yield si, (n_rows, n_cols), regions


def build_geometry(
	volume: np.ndarray,
	structure_df: pd.DataFrame,
	orientation: Orientation,
	resolution_um: float = 25,
	species: str = "mouse",
	voxel_size_um: tuple[float, float, float] | None = None,
	min_area_px: float = 5.0,
	simplify_px: float = 0.8,
	smooth_sigma: float = 1.0,
	polygon_mode: PolygonMode = "contour",
	slice_indices: list[int] | None = None,
	coords_mm: list[float] | None = None,
	start_mm: float | None = None,
	end_mm: float | None = None,
	step_mm: float | None = None,
	progress: Callable[[int, int, int], object] | None = None,
) -> tuple[Geometry, list[SliceMeta]]:
	"""
	Trace the selected atlas slices into region polygons.

	Returns ``(geometry, slices)``. ``geometry`` is the payload that
	``slice_figure``, ``publication_figure``, ``save_geometry`` and the
	dashboard take::

	    {
	        "by_slice": {"<slice_index>": [{"rid", "name", "rings"}]},
	        "dims": {"w", "h"},
	        "orientation": orientation,
	    }

	``rings`` are exterior rings ``[[x, y], ...]`` in screen pixels (holes are
	dropped); y grows downward, and the figures put dorsal up with a reversed
	y-range. ``slices`` is ``[{"slice_index", "coordinate_mm"}]`` in build
	order; ``coordinate_mm`` is relative to bregma (mouse only, else None).

	Args:
	    volume: 3D annotation volume containing integer structure IDs.
	    structure_df: Ontology table, e.g. ``BrainGlobeAtlas.structure_df`` from ``load_atlas()``.
	    orientation: Slice orientation.
	    resolution_um: Isotropic voxel size in microns, e.g. ``BrainGlobeAtlas.resolution_um``.
	    species: Atlas species. Bregma-relative selection (coords_mm,
	        start_mm/end_mm) is mouse-only; other species select with
	        slice_indices and get ``coordinate_mm=None``.
	    voxel_size_um: Per-axis voxel size (AP, DV, LR); takes precedence over
	        resolution_um. Anisotropic slices are stretched to their true
	        proportions.
	    min_area_px, simplify_px, smooth_sigma, polygon_mode: Tracing options, see ``mask_to_polygon``.
	    slice_indices: Explicit slice indices.
	    coords_mm: Explicit bregma-relative coordinates in mm.
	    start_mm, end_mm, step_mm: Bregma-relative interval; without step_mm every slice in it.
	    progress: Called after each slice; without it a tqdm bar is shown.

	Raises:
	    ValueError: If not exactly one slice-selection method is given.

	Examples:
	    >>> atlas = load_atlas("allen_mouse_25um")
	    >>> geometry, slices = build_geometry(
	    ...     volume=atlas.annotation,
	    ...     structure_df=atlas.structure_df,
	    ...     voxel_size_um=atlas.voxel_size_um,
	    ...     species=atlas.species,
	    ...     orientation="coronal",
	    ...     coords_mm=[2.0, -1.5, -3.0],
	    ... )
	"""
	selection_methods = [
		slice_indices is not None,
		coords_mm is not None,
		start_mm is not None or end_mm is not None,
	]
	if sum(selection_methods) != 1:
		raise ValueError(
			"Provide exactly one slice-selection method: "
			"slice_indices, coords_mm, or start_mm/end_mm."
		)

	vx, vy, vz = voxel_size_um or (resolution_um, resolution_um, resolution_um)
	voxel = (float(vx), float(vy), float(vz))
	# Voxel size along the slicing axis: the one that turns mm into slice
	# indices (bregma coordinates are mouse-only, whose atlases are isotropic).
	resolution_um = voxel[slice_axis(orientation)]

	if coords_mm is not None:
		slice_indices = [
			coord_mm_to_slice_index(
				coord_mm=coord,
				orientation=orientation,
				resolution_um=resolution_um,
				species=species,
			)
			for coord in coords_mm
		]
	elif slice_indices is None:
		slice_indices = range_mm_to_slice_indices(
			start_mm=start_mm,
			end_mm=end_mm,
			step_mm=step_mm,
			orientation=orientation,
			resolution_um=resolution_um,
			species=species,
		)

	sx, sy = pixel_scale(orientation, voxel)
	id2name = dict(zip(structure_df["id"], structure_df["name"]))
	# Screen axes: vertical = dorsoventral (figures reverse y so dorsal is up).
	# Coronal (DV, ML) and horizontal (AP, ML) slices are drawn as is; sagittal
	# (AP, DV) slices are transposed so anterior-posterior runs horizontally.
	transpose = orientation == "sagittal"
	by_slice: dict[str, list[Region]] = {}
	slices_meta: list[SliceMeta] = []
	dims: Dims = {"w": 0, "h": 0}

	n = len(slice_indices)
	traced_slices = slice_regions(
		volume,
		slice_indices if progress else tqdm(slice_indices, desc="Building slices"),
		orientation,
		voxel_size_um=voxel,
		min_area_px=min_area_px,
		simplify_px=simplify_px,
		smooth_sigma=smooth_sigma,
		polygon_mode=polygon_mode,
	)
	for i, (si, (n_rows, n_cols), traced) in enumerate(traced_slices, start=1):
		w, h = round(n_cols * sx), round(n_rows * sy)
		dims = {"w": h, "h": w} if transpose else {"w": w, "h": h}

		try:
			coord_mm = slice_index_to_coordinate_mm(si, orientation, resolution_um, species=species)
		except ValueError:  # no bregma for this species (see _require_mouse)
			coord_mm = None

		regions: list[Region] = []
		for rid, geom in traced:
			if transpose:
				rings = [
					[[round(y, 2), round(x, 2)] for x, y in p.exterior.coords] for p in geom.geoms
				]
			else:
				rings = [
					[[round(x, 2), round(y, 2)] for x, y in p.exterior.coords] for p in geom.geoms
				]
			if rings:
				regions.append({"rid": rid, "name": id2name.get(rid) or str(rid), "rings": rings})

		by_slice[str(si)] = regions
		slices_meta.append(
			{
				"slice_index": si,
				"coordinate_mm": None if coord_mm is None else round(float(coord_mm), 3),
			}
		)
		if progress is not None:
			progress(i, n, si)

	return {"by_slice": by_slice, "dims": dims, "orientation": orientation}, slices_meta
