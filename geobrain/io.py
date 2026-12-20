"""
Load and save GeoBrain data: atlases, slice geometry, score tables, figures and
quantification data.

Quantification data (objects counted per animal and brain region) comes from
different tools. Each tool has a loader that turns its files into the same
table, SCORE_INPUT, which is what scoring uses.
"""

import json
import os
import warnings
from collections.abc import Callable, Sequence
from typing import Annotated, Literal, cast, get_args

import pandas as pd
import plotly.graph_objects as go
from pydantic import BaseModel, Field, ValidationError

from geobrain.brainglobe_atlas import BrainGlobeAtlas
from geobrain.render.slice_render import decode_geometry, encode_geometry, slice_figures
from geobrain.types import (
	AreaUnit,
	EncodedGeometry,
	Geometry,
	ScoreName,
	ScoreRecord,
	SliceMeta,
)

# --- Atlases, scores, geometry and figures ----------------------------------


def load_atlas(
	atlas_name: str = "allen_mouse_25um",
) -> BrainGlobeAtlas:
	"""
	Load a BrainGlobe atlas.

	The atlas is downloaded into BrainGlobe's local cache (~/.brainglobe)
	on first use and read from there afterwards.

	Args:
	    atlas_name: Any BrainGlobe atlas name (see `brainglobe list`), e.g. the
	        Allen mouse atlases allen_mouse_{10,25,50,100}um.

	Returns:
	    Atlas exposing annotation, structure_df, voxel_size_um and
	    species for build_geometry().

	Examples:
	    >>> atlas = load_atlas("allen_mouse_25um")
	    >>> geometry, slices = build_geometry(
	    ...     volume=atlas.annotation,
	    ...     structure_df=atlas.structure_df,
	    ...     voxel_size_um=atlas.voxel_size_um,
	    ...     species=atlas.species,
	    ...     orientation="coronal",
	    ...     coords_mm=[-2.0],
	    ... )
	"""
	return BrainGlobeAtlas(atlas_name)


_SEP_CANDIDATES = (";", ",", "\t", "|")


def detect_sep(path: str, default: str = ",") -> str:
	"""Detect the delimiter of a delimited text file from its header line.

	Picks the most frequent of ``;``, ``,``, tab and ``|`` in the first line;
	ties go to the earliest in that order. If none occurs (for example a
	single-column file or an empty file) the delimiter is irrelevant and
	``default`` is returned.

	Args:
	    path: Path to the file.
	    default: Returned when no candidate delimiter occurs in the header.

	Returns:
	    The detected delimiter.

	Raises:
	    ValueError: If the file cannot be read.
	"""
	try:
		with open(path, encoding="utf-8", errors="ignore") as f:
			header = f.readline()
	except OSError as exc:
		raise ValueError(f"Cannot read {path!r} to detect its separator: {exc}") from exc
	best = max(_SEP_CANDIDATES, key=header.count)
	return best if header.count(best) else default


def load_score(
	score_csv: str,
) -> pd.DataFrame:
	"""
	Load a region-level score table.

	Args:
	    score_csv: Path to a score table file.

	Returns:
	    Score dataframe containing all saved score columns.
	"""
	score_df = pd.read_csv(score_csv)
	return score_df


# Saved geometry file: the compact wire format (encode_geometry) plus the slice
# list. Validated on load, since files come from users; anything missing or of
# the wrong type is rejected with the exact field path.
class _Dims(BaseModel):
	w: int = Field(gt=0)
	h: int = Field(gt=0)


class _EncodedGeometry(BaseModel):
	v: Literal[1]
	scale: int = Field(gt=0)
	dims: _Dims
	orientation: Literal["coronal", "sagittal", "horizontal"]
	names: dict[str, str]
	by_slice: dict[
		str, list[tuple[int, Annotated[str, Field(pattern=r"^(M-?\d+ -?\d+(l-?\d+ -?\d+)*z)*$")]]]
	]


class _SliceMeta(BaseModel):
	slice_index: int
	coordinate_mm: float | None = None


class _GeometryFile(BaseModel):
	geometry: _EncodedGeometry
	slices: list[_SliceMeta]


def format_validation_error(exc: ValidationError) -> str:
	"""One line naming the first bad field (``"a.b: message"``), not pydantic's wall of text."""
	err = exc.errors()[0]
	return f"{'.'.join(map(str, err['loc'])) or 'file'}: {err['msg']}"


def geometry_from_json(data: str | bytes) -> tuple[Geometry, list[SliceMeta]]:
	"""Parse and validate a saved geometry file's contents into
	``(geometry, slices)``. Raises pydantic.ValidationError on a bad file."""
	parsed = _GeometryFile.model_validate_json(data)
	# _EncodedGeometry mirrors EncodedGeometry field for field, so its dump is one.
	geometry = decode_geometry(cast(EncodedGeometry, parsed.geometry.model_dump()))
	slices = [
		SliceMeta(slice_index=s.slice_index, coordinate_mm=s.coordinate_mm) for s in parsed.slices
	]
	return geometry, slices


def geometry_to_json(geometry: Geometry, slices: list[SliceMeta]) -> str:
	"""Serialize ``(geometry, slices)`` to the saved geometry file format."""
	return json.dumps({"geometry": encode_geometry(geometry), "slices": slices})


def save_geometry(geometry: Geometry, slices: list[SliceMeta], out_path: str) -> str:
	"""
	Save geometry built by build_geometry() to a JSON file.

	The dashboard's Save geometry button writes the same format, so either can
	be reopened with load_geometry() or the dashboard's loader.

	Returns:
	    Absolute path to the saved file.

	Examples:
	    >>> geometry, slices = build_geometry(...)
	    >>> save_geometry(geometry, slices, "brain_slices.json")
	"""
	os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
	with open(out_path, "w", encoding="utf-8") as f:
		f.write(geometry_to_json(geometry, slices))
	return os.path.abspath(out_path)


def load_geometry(path: str) -> tuple[Geometry, list[SliceMeta]]:
	"""
	Load a geometry file written by save_geometry() or the dashboard.

	Returns:
	    ``(geometry, slices)``, as build_geometry() returns them
	    (coordinates rounded to 0.1 px).
	"""
	with open(path, "rb") as f:
		return geometry_from_json(f.read())


def figure_to_bytes(
	fig: go.Figure,
	extension: str = "svg",
	include_plotlyjs: bool | str = True,
) -> bytes:
	"""
	Render a plotly figure to the bytes of a file.

	Args:
	    fig: Plotly figure to render.
	    extension: Output file format: html, or an image format (needs kaleido).
	    include_plotlyjs: How html embeds plotly.js (see Figure.to_html), e.g.
	        "cdn" to link it instead of inlining ~5 MB. Ignored for images.

	Returns:
	    File content.
	"""
	if extension == "html":
		return fig.to_html(include_plotlyjs=include_plotlyjs).encode()
	return fig.to_image(format=extension)


def save_figure(
	fig: go.Figure,
	out_dir: str,
	filename: str = "figure",
	extension: str = "svg",
) -> str:
	"""
	Save plotly figure to disk.

	Supported formats depend on the output file extension
	and Plotly's image export backend (kaleido).

	Args:
	    fig: Plotly figure to save.
	    out_dir: Output directory.
	    filename: Figure filename without extension.
	    extension: Output file format.

	Returns:
	    Absolute path to saved file.
	"""
	os.makedirs(out_dir, exist_ok=True)

	out_path = os.path.join(
		out_dir,
		f"{filename}.{extension}",
	)

	with open(out_path, "wb") as f:
		f.write(figure_to_bytes(fig, extension))
	return os.path.abspath(out_path)


def save_slices(
	out_dir: str,
	geometry: Geometry,
	slices: Sequence[SliceMeta],
	score_records: list[ScoreRecord] | dict[str, list[ScoreRecord]],
	score: ScoreName,
	colorscale: str,
	zmin: float | None,
	zmax: float | None,
	*,
	extension: str = "svg",
	basename: str = "brain_slice",
	selected_rids: set[int] | None = None,
	flat_color: str | None = None,
) -> list[str]:
	"""
	Render every slice and save one figure file per slice.

	Files are named after the slice coordinate, e.g. brain_slice_AP_+1.50mm.svg.
	See slice_figure for how the arguments shape each figure.

	Args:
	    out_dir: Output directory.
	    geometry: Geometry the slices belong to.
	    slices: Slices to export.
	    score_records: One group's score records, or {group: records} to draw
	        groups side by side. Empty for plain atlas maps.
	    score: Score to color by.
	    colorscale: Plotly colorscale name.
	    zmin: Lower color limit, or None to take it from the data.
	    zmax: Upper color limit, or None to take it from the data.
	    extension: Output file format.
	    basename: Filename prefix.
	    selected_rids: Region ids to highlight; the rest are greyed.
	    flat_color: Single color for the selected regions instead of the colorscale.

	Returns:
	    Absolute paths of the saved files.
	"""
	figures = slice_figures(
		geometry,
		slices,
		score_records,
		score,
		colorscale,
		zmin,
		zmax,
		basename=basename,
		selected_rids=selected_rids,
		flat_color=flat_color,
	)
	return [save_figure(fig, out_dir, name, extension) for name, fig in figures]


SCORE_INPUT = (
	"animal",
	"Region ID",
	"Region name",
	"objects",
	"region_area",
	"area_unit",
)
"""Columns of the table every loader returns and scoring takes as input, in order."""

AREA_UNITS = get_args(AreaUnit.__value__)
"""mm2 for 2D sections, mm3 for 3D volumes, px2 when no pixel size is known."""

HEMISPHERES = ("left", "right")
"""Allowed values of the optional 'hemisphere' column (see #44)."""

_LOADER_COLUMNS = ("animal", "Region ID", "Region name", "objects", "region_area")
"""Columns a loader's table must provide; area_unit is added by from_table()."""


def from_table(
	df: pd.DataFrame,
	area_unit: AreaUnit,
	column_map: dict[str, str] | None = None,
) -> pd.DataFrame:
	"""
	Build the quantification table from a table a loader has read.

	Every loader ends with this function. It:
	    1. renames the columns given in column_map,
	    2. converts the columns to their expected types,
	    3. drops rows without an animal, Region ID or Region name (with a
	       warning),
	    4. combines rows of the same animal, region and hemisphere: object
	       counts are summed and region areas averaged,
	    5. adds the area_unit column and checks the result with
	       validate_quantification().

	Columns that are not part of the quantification table are dropped.

	Args:
	    df: Table read by a loader.
	    area_unit: Unit of the region area: mm2 for 2D sections, mm3 for 3D volumes,
	        px2 when no pixel size is known.
	    column_map: Maps quantification table columns to the names used in df, e.g.
	        ``{"objects": "Object count"}``. Columns that already have the
	        right name don't need an entry. The optional 'hemisphere' column
	        can be mapped too.

	Returns:
	    Columns: animal, Region ID, Region name, [hemisphere], objects,
	    region_area, area_unit.

	Raises:
	    ValueError: If area_unit is unknown, a column is missing or contains invalid
	        values.

	Example:
	    >>> raw = pd.DataFrame(
	    ...     {
	    ...         "mouse": ["M1", "M1"],
	    ...         "Region ID": [382, 382],
	    ...         "Region name": ["CA1", "CA1"],
	    ...         "cells": [4, 6],
	    ...         "area": [0.5, 0.5],
	    ...     }
	    ... )
	    >>> from_table(
	    ...     raw,
	    ...     area_unit="mm2",
	    ...     column_map={"animal": "mouse", "objects": "cells", "region_area": "area"},
	    ... )
	      animal  Region ID Region name  objects  region_area area_unit
	    0     M1        382         CA1       10          0.5       mm2
	"""
	if area_unit not in AREA_UNITS:
		raise ValueError(f"Unknown area_unit {area_unit!r}. Expected one of {list(AREA_UNITS)}.")

	df = _rename_columns(df, column_map or {})
	df = _convert_types(df)
	df = _drop_incomplete_rows(df)
	df = _combine_rows(df)
	df["area_unit"] = area_unit

	validate_quantification(df)
	return df


def validate_quantification(df: pd.DataFrame) -> None:
	"""
	Check that df is a valid score input table (see SCORE_INPUT).

	This stops bad data at loading time, with an error that names the
	problem. Without it, bad data would get through to scoring and the maps
	and give wrong numbers with no error. For example:

	    - The same region appears twice for an animal (e.g. one Region ID
	      with two names): its counts are split or counted twice.
	    - Animals measured in different units (mm2 and px2): densities mix
	      units and the map shows meaningless values.
	    - A negative count (e.g. a -1 placeholder): totals and z-scores shift.
	    - A Region ID that is not an int: the join with the slice
	      geometry fails and the region appears empty on the map.
	    - A hemisphere label other than "left" or "right" (e.g. "L"): the
	      region is split into an unknown group.
	    - A missing column: a KeyError deep inside Scorer, far from the cause.

	from_table() runs this on the table every loader builds, and
	load_quantification() runs it again on whatever a loader returns, in case
	the loader didn't use from_table().

	Args:
	    df: Table to check.

	Raises:
	    ValueError: If a required column is missing; Region ID is not int;
	        objects or region_area is not int or float; animal, Region ID, Region
	        name or objects has missing values; objects or region_area is
	        negative; area_unit is not one single known unit; hemisphere is
	        not "left", "right" or missing; or an animal has more than one row
	        for the same region and hemisphere.
	"""
	missing = [col for col in SCORE_INPUT if col not in df.columns]
	if missing:
		raise ValueError(f"Missing column(s) {missing}.")

	if not pd.api.types.is_integer_dtype(df["Region ID"]):
		raise ValueError("Column 'Region ID' must be int.")
	for col in ("objects", "region_area"):
		if not pd.api.types.is_numeric_dtype(df[col]):
			raise ValueError(f"Column {col!r} must be int or float.")

	for col in ("animal", "Region ID", "Region name", "objects"):
		if df[col].isna().any():
			raise ValueError(f"Column {col!r} has missing values.")

	for col in ("objects", "region_area"):
		if (df[col] < 0).any():
			raise ValueError(f"Column {col!r} has negative values.")

	units = set(df["area_unit"])
	if len(units) != 1 or not units <= set(AREA_UNITS):
		raise ValueError(
			f"Column 'area_unit' must contain a single unit from {list(AREA_UNITS)}, got "
			f"{sorted(map(str, units))}. Data in different units can't be combined."
		)

	keys = ["animal", "Region ID"]
	if "hemisphere" in df.columns:
		unknown = set(df["hemisphere"].dropna()) - set(HEMISPHERES)
		if unknown:
			raise ValueError(
				f"Column 'hemisphere' has unknown values {sorted(unknown)}. "
				f"Expected {list(HEMISPHERES)} or missing."
			)
		keys.append("hemisphere")

	duplicated = df[df.duplicated(keys)]
	if not duplicated.empty:
		row = duplicated.iloc[0]
		raise ValueError(
			f"Animal {row['animal']!r} has more than one row for Region ID {row['Region ID']}. "
			"Check that each Region ID has a single Region name."
		)


def _rename_columns(df: pd.DataFrame, column_map: dict[str, str]) -> pd.DataFrame:
	"""Rename to the quantification table's names and keep only its columns."""
	allowed = [*_LOADER_COLUMNS, "hemisphere"]

	unknown = [name for name in column_map if name not in allowed]
	if unknown:
		raise ValueError(f"column_map has unknown key(s) {unknown}. Allowed keys: {allowed}.")

	not_in_df = [name for name in column_map.values() if name not in df.columns]
	if not_in_df:
		raise ValueError(f"Column(s) {not_in_df} from column_map are not in the table.")

	df = df.rename(columns={source: name for name, source in column_map.items()})

	missing = [name for name in _LOADER_COLUMNS if name not in df.columns]
	if missing:
		raise ValueError(
			f"Missing column(s) {missing}. Add them to column_map, "
			f"e.g. column_map={{{missing[0]!r}: '<column in your file>'}}."
		)

	return df[[name for name in allowed if name in df.columns]].copy()


def _convert_types(df: pd.DataFrame) -> pd.DataFrame:
	"""Convert columns to str, int and float, naming any bad values."""
	df["animal"] = df["animal"].astype(str)
	df["Region name"] = df["Region name"].astype(str)
	df["Region ID"] = _to_int(df["Region ID"], "Region ID")
	df["objects"] = _to_float(df["objects"], "objects")
	df["region_area"] = _to_float(df["region_area"], "region_area")
	if "hemisphere" in df.columns:
		hemisphere = df["hemisphere"].astype(str).str.strip().str.lower()
		df["hemisphere"] = hemisphere.mask(hemisphere == "")
	return df


def _drop_incomplete_rows(df: pd.DataFrame) -> pd.DataFrame:
	"""Drop rows that can't be placed on the map: no animal, ID or name."""
	incomplete = df[["animal", "Region ID", "Region name"]].isna().any(axis=1)
	if incomplete.any():
		warnings.warn(
			f"Dropping {incomplete.sum()} row(s) without an animal, Region ID or Region name.",
			stacklevel=3,
		)
	return df[~incomplete]


def _combine_rows(df: pd.DataFrame) -> pd.DataFrame:
	"""One row per animal, region and hemisphere: sum counts, average areas."""
	if df["objects"].isna().any():
		raise ValueError("Column 'objects' has missing values.")

	keys = ["animal", "Region ID", "Region name"]
	if "hemisphere" in df.columns:
		keys.append("hemisphere")

	return (
		df.groupby(keys, dropna=False)
		.agg(objects=("objects", "sum"), region_area=("region_area", "mean"))
		.reset_index()
	)


def _to_float(values: pd.Series, column: str) -> pd.Series:
	"""Convert to int or float; raise naming a few values that are neither."""
	numbers = pd.to_numeric(values, errors="coerce")
	invalid = values[numbers.isna() & values.notna()]
	if not invalid.empty:
		examples = invalid.astype(str).unique()[:3].tolist()
		raise ValueError(f"Column {column!r} must be int or float, but has values like {examples}.")
	return numbers


def _to_int(values: pd.Series, column: str) -> pd.Series:
	"""Convert to int (nullable); raise if a value has decimals."""
	numbers = _to_float(values, column)
	if (numbers.dropna() % 1 != 0).any():
		raise ValueError(f"Column {column!r} must be int, but has values with decimals.")
	return numbers.astype("Int64")


# --- Loader registry --------------------------------------------------------
_LOADERS: dict[str, Callable[..., pd.DataFrame]] = {}


def register_loader(
	name: str,
) -> Callable[[Callable[..., pd.DataFrame]], Callable[..., pd.DataFrame]]:
	"""
	Register a loader under a source software name.

	A loader takes a file or folder path as its first argument, plus any
	keyword arguments, and returns a table built with from_table().

	Args:
	    name: Name used in load_quantification(source_software=...), e.g.
	        "QUINT".

	Raises:
	    ValueError: If a loader is already registered under name.
	"""

	def decorator(loader: Callable[..., pd.DataFrame]) -> Callable[..., pd.DataFrame]:
		if name in _LOADERS:
			raise ValueError(f"A loader is already registered for {name!r}.")
		_LOADERS[name] = loader
		return loader

	return decorator


def get_supported_source_software() -> list[str]:
	"""Return the names of the registered loaders, sorted alphabetically."""
	return sorted(_LOADERS)


def load_quantification(path: str, source_software: str, **kwargs: object) -> pd.DataFrame:
	"""
	Load quantification data with the loader registered for source_software.

	Args:
	    path: File or folder to load, as expected by that loader.
	    source_software: Name of a registered loader; see get_supported_source_software().
	    **kwargs
	        Passed on to the loader.

	Returns:
	    The quantification table (see from_table()).

	Raises:
	    ValueError: If no loader is registered for source_software, or the loader's
	        output fails validate_quantification().
	"""
	if source_software not in _LOADERS:
		supported = get_supported_source_software() or "none yet"
		raise ValueError(f"Unknown source_software {source_software!r}. Supported: {supported}.")

	df = _LOADERS[source_software](path, **kwargs)
	validate_quantification(df)
	return df
