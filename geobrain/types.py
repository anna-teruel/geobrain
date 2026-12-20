from collections.abc import Sequence
from typing import Any, Literal, TypedDict

type ScoreName = Literal[
	"rel_abundance",
	"frequency",
	"density",
]

type RelAbundanceMethod = Literal[
	"within",
	"reference",
]

type ReferenceMode = Literal[
	"pooled",
	"group",
]

type Orientation = Literal[
	"coronal",
	"sagittal",
	"horizontal",
]

type PolygonMode = Literal[
	"raster",
	"contour",
]

type AreaUnit = Literal[
	"mm2",
	"mm3",
	"px2",
]

# One score-table row as ``DataFrame.to_dict("records")`` yields it.
type ScoreRecord = dict[str, Any]

# Colorscale stop: position in [0, 1] and an RGB triple.
type ColorStop = tuple[float, tuple[int, int, int]]

# Polygon ring as ``[[x, y], ...]`` screen pixels.
type Ring = Sequence[Sequence[float]]


class Region(TypedDict):
	rid: int
	name: str
	rings: Sequence[Ring]


class Dims(TypedDict):
	w: int
	h: int


class Geometry(TypedDict):
	"""Traced slices, as ``build_geometry`` returns them."""

	by_slice: dict[str, list[Region]]
	dims: Dims
	orientation: Orientation


class EncodedGeometry(TypedDict):
	"""Compact wire form of :class:`Geometry` (see ``encode_geometry``)."""

	v: int
	scale: int
	dims: Dims
	orientation: Orientation
	names: dict[str, str]
	by_slice: dict[str, list[tuple[int, str]]]


class SliceMeta(TypedDict):
	slice_index: int
	coordinate_mm: float | None
