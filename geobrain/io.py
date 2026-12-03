"""
Load and save GeoBrain data: atlases, GeoJSON, score tables, figures and
quantification data.

Quantification data (objects counted per animal and brain region) comes from
different tools. Each tool has a loader that turns its files into the same
table, SCORE_INPUT, which is what scoring uses.
"""

import glob
import json
import os
import warnings
from collections.abc import Callable
from typing import get_args

import plotly.graph_objects as go
import polars as pl

from geobrain.brainglobe_atlas import BrainGlobeAtlas
from geobrain.types import AreaUnit

# --- Atlases, scores, GeoJSON and figures -----------------------------------


def load_atlas(
	atlas_name: str = "allen_mouse_25um",
) -> BrainGlobeAtlas:
	"""
	Load a BrainGlobe atlas.

	The atlas is downloaded into BrainGlobe's local cache (~/.brainglobe)
	on first use and read from there afterwards.

	Args:
	    atlas_name : str, default="allen_mouse_25um"
	        Any BrainGlobe atlas name (see `brainglobe list`), e.g. the
	        Allen mouse atlases allen_mouse_{10,25,50,100}um.

	Returns:
	    BrainGlobeAtlas
	        Atlas exposing annotation, structure_df, voxel_size_um and
	        species for build_geojson().

	Examples:
	    >>> atlas = load_atlas("allen_mouse_25um")
	    >>> geojson = build_geojson(
	    ...     volume=atlas.annotation,
	    ...     structure_df=atlas.structure_df,
	    ...     voxel_size_um=atlas.voxel_size_um,
	    ...     species=atlas.species,
	    ...     orientation="coronal",
	    ...     coords_mm=[-2.0],
	    ... )
	"""
	return BrainGlobeAtlas(atlas_name)


def load_score(
	score_csv: str,
) -> pl.DataFrame:
	"""
	Load a region-level score table.

	Args:
	    score_csv : str
	        Path to a score table file.

	Returns:
	    pl.DataFrame
	        Score dataframe containing all saved score columns.
	"""
	# Infer column types from every row, not just the first 100.
	return pl.read_csv(score_csv, infer_schema_length=None)


def load_geojson(
	geojson_path: str,
) -> dict:
	"""
	Load a slice GeoJSON file.

	Args:
	    geojson_path : str
	        Path to a slice GeoJSON file.

	Returns:
	    dict
	        GeoJSON FeatureCollection.
	"""
	with open(geojson_path, "r", encoding="utf-8") as f:
		return json.load(f)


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
	    fig : go.Figure
	        Plotly figure to save.
	    out_dir : str
	        Output directory.
	    filename : str, default="figure"
	        Figure filename without extension.
	    extension : {"svg", "pdf", "png", "jpg", "html"}, default="svg"
	        Output file format.

	Returns:
	    str
	        Absolute path to saved file.
	"""
	os.makedirs(out_dir, exist_ok=True)

	out_path = os.path.join(
		out_dir,
		f"{filename}.{extension}",
	)

	if extension == "html":
		fig.write_html(out_path)
	else:
		fig.write_image(out_path)
	return os.path.abspath(out_path)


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
	df: pl.DataFrame,
	area_unit: AreaUnit,
	column_map: dict[str, str] | None = None,
) -> pl.DataFrame:
	"""
	Build the quantification table from a table a loader has read.

	Every loader ends with this function. It:
	    1. renames the columns given in column_map,
	    2. converts the columns to their expected types (objects stays int
	       when every count is a whole number),
	    3. drops rows without an animal, Region ID or Region name (with a
	       warning),
	    4. combines rows of the same animal, region and hemisphere: object
	       counts are summed and region areas averaged,
	    5. adds the area_unit column and checks the result with
	       validate_quantification().

	Columns that are not part of the quantification table are dropped.

	Args:
	    df : pl.DataFrame
	        Table read by a loader. A pandas DataFrame is converted to polars.
	    area_unit : {"mm2", "mm3", "px2"}
	        Unit of the region area: mm2 for 2D sections, mm3 for 3D volumes,
	        px2 when no pixel size is known.
	    column_map : dict[str, str] | None, default=None
	        Maps quantification table columns to the names used in df, e.g.
	        ``{"objects": "Object count"}``. Columns that already have the
	        right name don't need an entry. The optional 'hemisphere' column
	        can be mapped too.

	Returns:
	    pl.DataFrame
	        Columns: animal, Region ID, Region name, [hemisphere], objects,
	        region_area, area_unit.

	Raises:
	    ValueError
	        If area_unit is unknown, a column is missing or contains invalid
	        values.

	Example:
	    >>> raw = pl.DataFrame(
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
	    shape: (1, 6)
	    ┌────────┬───────────┬─────────────┬─────────┬─────────────┬───────────┐
	    │ animal ┆ Region ID ┆ Region name ┆ objects ┆ region_area ┆ area_unit │
	    │ ---    ┆ ---       ┆ ---         ┆ ---     ┆ ---         ┆ ---       │
	    │ str    ┆ i64       ┆ str         ┆ f64     ┆ f64         ┆ str       │
	    ╞════════╪═══════════╪═════════════╪═════════╪═════════════╪═══════════╡
	    │ M1     ┆ 382       ┆ CA1         ┆ 10.0    ┆ 0.5         ┆ mm2       │
	    └────────┴───────────┴─────────────┴─────────┴─────────────┴───────────┘
	"""
	if area_unit not in AREA_UNITS:
		raise ValueError(f"Unknown area_unit {area_unit!r}. Expected one of {list(AREA_UNITS)}.")

	if not isinstance(df, pl.DataFrame):
		df = pl.from_pandas(df)

	df = _rename_columns(df, column_map or {})
	df = _convert_types(df)
	df = _drop_incomplete_rows(df)
	df = _combine_rows(df)
	df = df.with_columns(area_unit=pl.lit(area_unit))

	validate_quantification(df)
	return df


def validate_quantification(df: pl.DataFrame) -> None:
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
	    - A Region ID that is not an int: the join with the GeoJSON
	      fails and the region appears empty on the map.
	    - A hemisphere label other than "left" or "right" (e.g. "L"): the
	      region is split into an unknown group.
	    - A missing column: a KeyError deep inside Scorer, far from the cause.

	from_table() runs this on the table every loader builds, and
	load_quantification() runs it again on whatever a loader returns, in case
	the loader didn't use from_table().

	Args:
	    df : pl.DataFrame
	        Table to check.

	Raises:
	    ValueError
	        If a required column is missing; Region ID is not int;
	        objects or region_area is not int or float; animal, Region ID, Region
	        name or objects has missing values; objects or region_area is
	        negative; area_unit is not one single known unit; hemisphere is
	        not "left", "right" or missing; or an animal has more than one row
	        for the same region and hemisphere.
	"""
	if not isinstance(df, pl.DataFrame):
		raise TypeError(f"Expected a polars DataFrame, got {type(df).__name__}.")

	missing = [col for col in SCORE_INPUT if col not in df.columns]
	if missing:
		raise ValueError(f"Missing column(s) {missing}.")

	if not df.schema["Region ID"].is_integer():
		raise ValueError("Column 'Region ID' must be int.")
	for col in ("objects", "region_area"):
		if not df.schema[col].is_numeric():
			raise ValueError(f"Column {col!r} must be int or float.")

	for col in ("animal", "Region ID", "Region name", "objects"):
		if _has_missing(df[col]):
			raise ValueError(f"Column {col!r} has missing values.")

	for col in ("objects", "region_area"):
		if (df[col] < 0).any():
			raise ValueError(f"Column {col!r} has negative values.")

	units = set(df["area_unit"].to_list())
	if len(units) != 1 or not units <= set(AREA_UNITS):
		raise ValueError(
			f"Column 'area_unit' must contain a single unit from {list(AREA_UNITS)}, got "
			f"{sorted(map(str, units))}. Data in different units can't be combined."
		)

	keys = ["animal", "Region ID"]
	if "hemisphere" in df.columns:
		unknown = set(df["hemisphere"].drop_nulls().to_list()) - set(HEMISPHERES)
		if unknown:
			raise ValueError(
				f"Column 'hemisphere' has unknown values {sorted(unknown)}. "
				f"Expected {list(HEMISPHERES)} or missing."
			)
		keys.append("hemisphere")

	duplicated = df.filter(df.select(keys).is_duplicated())
	if not duplicated.is_empty():
		row = duplicated.row(0, named=True)
		raise ValueError(
			f"Animal {row['animal']!r} has more than one row for Region ID {row['Region ID']}. "
			"Check that each Region ID has a single Region name."
		)


def _has_missing(values: pl.Series) -> bool:
	"""True if values has nulls, or NaN in a float column."""
	return values.null_count() > 0 or (values.dtype.is_float() and bool(values.is_nan().any()))


def _rename_columns(df: pl.DataFrame, column_map: dict[str, str]) -> pl.DataFrame:
	"""Rename to the quantification table's names and keep only its columns."""
	allowed = [*_LOADER_COLUMNS, "hemisphere"]

	unknown = [name for name in column_map if name not in allowed]
	if unknown:
		raise ValueError(f"column_map has unknown key(s) {unknown}. Allowed keys: {allowed}.")

	not_in_df = [name for name in column_map.values() if name not in df.columns]
	if not_in_df:
		raise ValueError(f"Column(s) {not_in_df} from column_map are not in the table.")

	df = df.rename({source: name for name, source in column_map.items()})

	missing = [name for name in _LOADER_COLUMNS if name not in df.columns]
	if missing:
		raise ValueError(
			f"Missing column(s) {missing}. Add them to column_map, "
			f"e.g. column_map={{{missing[0]!r}: '<column in your file>'}}."
		)

	return df.select(name for name in allowed if name in df.columns)


def _convert_types(df: pl.DataFrame) -> pl.DataFrame:
	"""Convert columns to str, int and float, naming any bad values."""
	df = df.with_columns(
		pl.col("animal").cast(pl.String),
		pl.col("Region name").cast(pl.String),
		_to_int(df["Region ID"], "Region ID"),
		_whole_as_int(_to_float(df["objects"], "objects")),
		_to_float(df["region_area"], "region_area"),
	)
	if "hemisphere" in df.columns:
		hemisphere = pl.col("hemisphere").cast(pl.String).str.strip_chars().str.to_lowercase()
		df = df.with_columns(hemisphere=pl.when(hemisphere != "").then(hemisphere))
	return df


def _drop_incomplete_rows(df: pl.DataFrame) -> pl.DataFrame:
	"""Drop rows that can't be placed on the map: no animal, ID or name."""
	incomplete = pl.any_horizontal(pl.col("animal", "Region ID", "Region name").is_null())
	n_incomplete = df.select(incomplete.sum()).item()
	if n_incomplete:
		warnings.warn(
			f"Dropping {n_incomplete} row(s) without an animal, Region ID or Region name.",
			stacklevel=3,
		)
	return df.filter(~incomplete)


def _combine_rows(df: pl.DataFrame) -> pl.DataFrame:
	"""One row per animal, region and hemisphere: sum counts, average areas."""
	if df["objects"].null_count():
		raise ValueError("Column 'objects' has missing values.")

	keys = ["animal", "Region ID", "Region name"]
	if "hemisphere" in df.columns:
		keys.append("hemisphere")

	return (
		df.group_by(keys)
		.agg(pl.col("objects").sum(), pl.col("region_area").mean())
		.sort(keys, nulls_last=True)
	)


def _to_float(values: pl.Series, column: str) -> pl.Series:
	"""Convert to float, with NaN as missing; raise naming a few values that aren't numbers."""
	if values.dtype.is_numeric():
		numbers = values.cast(pl.Float64)
	else:
		text = values.cast(pl.String)
		numbers = text.str.strip_chars().cast(pl.Float64, strict=False)
		invalid = text.filter(numbers.is_null() & text.is_not_null())
		if len(invalid):
			examples = invalid.unique(maintain_order=True).head(3).to_list()
			raise ValueError(
				f"Column {column!r} must be int or float, but has values like {examples}."
			)
	return numbers.fill_nan(None)


def _whole_as_int(numbers: pl.Series) -> pl.Series:
	"""Float numbers as int when all of them are whole (e.g. object counts), else unchanged."""
	if (numbers % 1 != 0).any():
		return numbers
	return numbers.cast(pl.Int64)


def _to_int(values: pl.Series, column: str) -> pl.Series:
	"""Convert to int; raise if a value has decimals (casting would silently cut them)."""
	if values.dtype.is_integer():
		return values.cast(pl.Int64)
	numbers = _to_float(values, column)
	if (numbers % 1 != 0).any():
		raise ValueError(f"Column {column!r} must be int, but has values with decimals.")
	return numbers.cast(pl.Int64)


# --- Loader registry --------------------------------------------------------
_LOADERS: dict[str, Callable[..., pl.DataFrame]] = {}


def register_loader(name: str):
	"""
	Register a loader under a source software name.

	A loader takes a file or folder path as its first argument, plus any
	keyword arguments, and returns a table built with from_table().

	Args:
	    name : str
	        Name used in load_quantification(source_software=...), e.g.
	        "QUINT".

	Raises:
	    ValueError
	        If a loader is already registered under name.
	"""

	def decorator(loader: Callable[..., pl.DataFrame]) -> Callable[..., pl.DataFrame]:
		if name in _LOADERS:
			raise ValueError(f"A loader is already registered for {name!r}.")
		_LOADERS[name] = loader
		return loader

	return decorator


def get_supported_source_software() -> list[str]:
	"""Return the names of the registered loaders, sorted alphabetically."""
	return sorted(_LOADERS)


def load_quantification(path: str, source_software: str, **kwargs) -> pl.DataFrame:
	"""
	Load quantification data with the loader registered for source_software.

	Args:
	    path : str
	        File or folder to load, as expected by that loader.
	    source_software : str
	        Name of a registered loader; see get_supported_source_software().
	    **kwargs
	        Passed on to the loader.

	Returns:
	    pl.DataFrame
	        The quantification table (see from_table()).

	Raises:
	    ValueError
	        If no loader is registered for source_software, or the loader's
	        output fails validate_quantification().
	"""
	if source_software not in _LOADERS:
		supported = get_supported_source_software() or "none yet"
		raise ValueError(f"Unknown source_software {source_software!r}. Supported: {supported}.")

	df = _LOADERS[source_software](path, **kwargs)
	validate_quantification(df)
	return df


# --- QUINT ------------------------------------------------------------------


@register_loader("QUINT")
def from_quint(
	path: str,
	sep: str = ";",
	pixel_size_um: float | None = None,
	col_id: str = "Region ID",
	col_name: str = "Region name",
	col_count: str = "Object count",
	col_area: str = "Region area",
) -> pl.DataFrame:
	"""
	Load QUINT (Nutil) *_RefAtlasRegions.csv exports.

	Each file holds the object counts per region for one animal (or one
	section of it). The animal ID is taken from the file name: everything
	before "_RefAtlasRegions", cut at the first "-" (e.g. "A1-s001" -> "A1").
	Rows of the same animal and region are combined by from_table().

	Nutil reports region areas in pixels (px²). With pixel_size_um, they are
	converted to mm². Without it, areas stay in px² and a warning is shown:
	densities then depend on image resolution, so they can only be compared
	between images taken at the same resolution.

	Args:
	    path : str
	        Folder containing the *_RefAtlasRegions.csv files.
	    sep : str, default=";"
	        CSV separator.
	    pixel_size_um : float | None, default=None
	        Size of one image pixel in µm, used to convert areas to mm².
	    col_id, col_name, col_count, col_area : str
	        Names of the region ID, region name, object count and region area
	        columns in the files. The defaults match Nutil's exports.

	Returns:
	    pl.DataFrame
	        The score input table (see SCORE_INPUT).

	Raises:
	    FileNotFoundError
	        If the folder has no *_RefAtlasRegions.csv files.
	"""
	raw = _read_refatlas_regions(path, sep, [col_id, col_name, col_count, col_area])

	if pixel_size_um is None:
		area_unit = "px2"
		warnings.warn(
			"QUINT region areas are in pixels (px2), so densities depend on image "
			"resolution. Pass pixel_size_um to convert them to mm2.",
			stacklevel=2,
		)
	else:
		area_unit = "mm2"
		raw = raw.with_columns(pl.col(col_area) * (pixel_size_um / 1000) ** 2)

	return from_table(
		raw,
		area_unit=area_unit,
		column_map={
			"Region ID": col_id,
			"Region name": col_name,
			"objects": col_count,
			"region_area": col_area,
		},
	)


def _read_refatlas_regions(path: str, sep: str, columns: list[str]) -> pl.DataFrame:
	"""
	Read and stack all *_RefAtlasRegions.csv files in a folder.

	Adds an 'animal' column from each file name. Values that aren't numbers
	become a missing Region ID, or a count or area of 0, as in Nutil's own
	exports.
	"""
	if len(sep) != 1:
		raise ValueError(f"sep must be a single character, got {sep!r}.")

	files = sorted(glob.glob(os.path.join(path, "*_RefAtlasRegions.csv")))
	if not files:
		raise FileNotFoundError(f"No *_RefAtlasRegions.csv files found in: {path}")

	col_id, _, col_count, col_area = columns
	tables = []
	for file in files:
		# Read everything as text: the numeric columns are converted below.
		df = pl.read_csv(file, separator=sep, infer_schema=False)
		missing = [col for col in columns if col not in df.columns]
		if missing:
			raise ValueError(f"Column(s) {missing} not found in {file}.")
		tables.append(
			df.select(columns).with_columns(
				_number(col_id),
				_number(col_count).fill_null(0),
				_number(col_area).fill_null(0),
				animal=pl.lit(_quint_animal_id(file)),
			)
		)
	return pl.concat(tables)


def _number(column: str) -> pl.Expr:
	"""A text column as float; anything that isn't a number becomes null."""
	return pl.col(column).str.strip_chars().cast(pl.Float64, strict=False).fill_nan(None)


def _quint_animal_id(filename: str) -> str:
	"""Animal ID from a QUINT file name: 'A1-s001_RefAtlasRegions.csv' -> 'A1'."""
	base = os.path.basename(filename).split("_RefAtlasRegions")[0]
	return base.split("-")[0]
