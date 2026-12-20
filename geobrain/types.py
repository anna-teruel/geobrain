from typing import Any, Literal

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
