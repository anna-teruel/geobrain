"""
Region-level score tables from QUINT *_RefAtlasRegions.csv exports.
"""

import glob
import os
from collections.abc import Callable
from typing import ClassVar

import polars as pl

from geobrain.metadata import MetadataConfig
from geobrain.types import ReferenceMode, RelAbundanceMethod, ScoreName


def find_animal_id(filename: str) -> str:
	"""
	Extract the animal identifier from a QUINT region CSV filename.

	Args:
	    filename: Basename or full path to a QUINT
	                   *_RefAtlasRegions.csv file.

	Returns:
	    Collapsed animal ID string.
	"""
	base = os.path.basename(filename)
	base = base.split("_RefAtlasRegions")[0]

	return base.split("-")[0]


def load_refatlas_regions(
	data_dir: str,
	sep: str = ";",
	col_id: str = "Region ID",
	col_name: str = "Region name",
	col_count: str = "Object count",
	col_area: str = "Region area",
) -> pl.DataFrame:
	"""
	Load and concatenate QUINT *_RefAtlasRegions.csv files from a directory.

	Values that aren't numbers become a missing Region ID, or a count or area
	of 0. Counts stay int when every count is a whole number.

	Args:
	    data_dir: Folder containing QUINT *_RefAtlasRegions.csv exports.
	    sep: CSV separator used by QUINT exports (often ';'), a single character.
	    col_id: Column name for the Allen region ID.
	    col_name: Column name for the region name.
	    col_count: Column name for the object count.
	    col_area: Column name for the region area (typically in squared pixels).

	Returns:
	    Long-format table with columns
	    [col_id, col_name, col_count, col_area, 'animal'].

	Raises:
	    FileNotFoundError: If no matching files exist in data_dir.
	    ValueError: If sep is not a single character, a file lacks one of the
	        columns, or a Region ID has decimals.
	"""
	if len(sep) != 1:
		raise ValueError(f"sep must be a single character, got {sep!r}.")

	files = sorted(glob.glob(os.path.join(data_dir, "*_RefAtlasRegions.csv")))
	if not files:
		raise FileNotFoundError(f"No *_RefAtlasRegions.csv files found in: {data_dir}")

	columns = [col_id, col_name, col_count, col_area]
	out = []
	for file in files:
		# Read everything as text: the numeric columns are converted below.
		df = pl.read_csv(file, separator=sep, infer_schema=False)
		missing = [col for col in columns if col not in df.columns]
		if missing:
			raise ValueError(f"Column(s) {missing} not found in {file}.")
		out.append(
			df.select(columns).with_columns(
				_number(col_id),
				_number(col_count).fill_null(0),
				_number(col_area).fill_null(0),
				animal=pl.lit(find_animal_id(file)),
			)
		)
	df = pl.concat(out)

	ids, counts = df[col_id], df[col_count]
	if (ids % 1 != 0).any():
		raise ValueError(f"Column {col_id!r} must be int, but has values with decimals.")
	whole_counts = not (counts % 1 != 0).any()
	return df.with_columns(
		ids.cast(pl.Int64),
		counts.cast(pl.Int64) if whole_counts else counts,
	)


def _number(column: str) -> pl.Expr:
	"""A text column as float; anything that isn't a number becomes null."""
	return pl.col(column).str.strip_chars().cast(pl.Float64, strict=False).fill_nan(None)


def compute_animal_region_counts(
	df: pl.DataFrame,
	col_id: str = "Region ID",
	col_name: str = "Region name",
	col_count: str = "Object count",
	col_area: str = "Region area",
) -> pl.DataFrame:
	"""
	Collapse raw QUINT rows into per-animal, per-region object counts.

	In QUINT exports, the same brain region may appear multiple times for a
	given animal. For example, when a region is subdivided into anatomical
	subregions such as parts of CA1 (cornu ammonis). This function aggregates
	those rows so that each animal–region pair has a single value representing the
	total number of detected objects. For downstream analysis, having one value per
	animal and region is required. Rows without a region ID or name are left out.

	Args:
	    df: Output of load_refatlas_regions().
	    col_id: Region ID column.
	    col_name: Region name column.
	    col_count: Object count column.
	    col_area: Region area column.

	Returns:
	    DataFrame with columns: [animal, col_id, col_name, objects, region_area]
	    where 'objects' is the summed count and 'region_area' the mean area
	    per (animal, region), sorted by animal and region.
	"""
	keys = ["animal", col_id, col_name]
	return (
		df.drop_nulls(keys)
		.group_by(keys)
		.agg(
			pl.col(col_count).sum().alias("objects"),
			pl.col(col_area).mean().alias("region_area"),
		)
		.sort(keys)
	)


class Scorer:
	"""
	Compute region-level scores from a per-animal, per-region table.

	A Scorer is bound to one table, optionally restricted to one group, and
	to the settings shared by every score. Each score is a method, and
	AVAILABLE_SCORES maps the public score names to those methods.

	Args:
	    region_by_subject : pl.DataFrame
	        Per-animal, per-region table with 'animal', 'objects' and
	        'region_area' columns.
	    col_id : str, default="Region ID"
	        Column containing Allen structure IDs.
	    col_name : str, default="Region name"
	        Column containing region names.
	    rel_abundance_method : {"within", "reference"}, default="within"
	        Normalization method used for relative abundance.
	    reference_stats : dict[str, float] | None, default=None
	        Output of Scorer.compute_reference_stats(), required when
	        ``rel_abundance_method="reference"``.

	Example:
	    >>> scorer = Scorer(region_by_subject)
	    >>> scorer.compute(["rel_abundance", "density"])
	"""

	def __init__(
		self,
		region_by_subject: pl.DataFrame,
		col_id: str = "Region ID",
		col_name: str = "Region name",
		rel_abundance_method: RelAbundanceMethod = "within",
		reference_stats: dict[str, float] | None = None,
	) -> None:
		self.region_by_subject = region_by_subject
		self.col_id = col_id
		self.col_name = col_name
		self.rel_abundance_method = rel_abundance_method
		self.reference_stats = reference_stats

	def _per_region(self, *aggs: pl.Expr, df: pl.DataFrame | None = None) -> pl.DataFrame:
		"""
		Aggregate the per-animal table (or df) to one row per region, sorted
		by region. Rows without a region ID or name are left out.
		"""
		df = self.region_by_subject if df is None else df
		keys = [self.col_id, self.col_name]
		return df.drop_nulls(keys).group_by(keys).agg(*aggs).sort(keys)

	def region_counts(self) -> pl.DataFrame:
		"""
		Aggregate per-animal counts into one row per region.

		For each brain region, computes the total number of detected objects
		across all animals and the number of animals that contributed
		observations to that region.

		Returns:
		    DataFrame with columns:
		        [col_id, col_name, objects_total, n_animals]
		"""
		return self._per_region(
			pl.col("objects").sum().alias("objects_total"),
			pl.col("animal").n_unique().cast(pl.Int64).alias("n_animals"),
		)

	@classmethod
	def compute_reference_stats(
		cls,
		region_by_subject: pl.DataFrame,
		col_id: str = "Region ID",
		col_name: str = "Region name",
	) -> dict[str, float]:
		"""
		Fit a shared reference distribution for relative abundance z-scoring.

		The reference is computed from region-level total object counts
		aggregated across the supplied reference dataset.

		Args:
		    region_by_subject: Per-animal, per-region table of the reference dataset.
		    col_id: Region ID column.
		    col_name: Region name column.

		Returns:
		    dict with:
		        - reference_mean
		        - reference_std
		        - n_regions_reference

		Raises:
		    ValueError: If the reference standard deviation is 0.
		"""
		region_totals = cls(region_by_subject, col_id=col_id, col_name=col_name).region_counts()

		ref_mean = float(region_totals["objects_total"].mean())
		ref_std = float(region_totals["objects_total"].std(ddof=0))

		if ref_std == 0:
			raise ValueError("Reference standard deviation is 0; cannot compute z-scores.")

		return {
			"reference_mean": ref_mean,
			"reference_std": ref_std,
			"n_regions_reference": int(len(region_totals)),
		}

	def relative_abundance(self) -> pl.DataFrame:
		"""
		Compute region-level relative abundance of objects across animals.

		Relative abundance quantifies whether a brain region contains more or
		fewer detected objects than expected relative to the overall
		distribution of objects across the atlas. The metric is based on the
		total number of objects detected in each region across all animals and
		expresses this value as a z-score.

		Two modes are supported, set by rel_abundance_method:
		    - "within": z-score region totals within the same dataset.
		      Only meaningful inside a given cohort; not cross-cohort comparable.
		    - "reference": z-score region totals using reference_stats, a
		      shared mean/std computed from a pooled or control dataset, so
		      values are comparable across cohorts.

		Returns:
		    Region-level table with columns:
		        - col_id
		        - col_name
		        - objects_total
		        - n_animals
		        - relative_abundance_z
		        - rel_abundance_method
		        - reference_mean (if method is "reference")
		        - reference_std (if method is "reference")

		Raises:
		    ValueError: If the method is unknown, or if it is "reference" and
		        reference_stats is missing or has a standard deviation of 0.
		"""
		region_abundance = self.region_counts()
		method = self.rel_abundance_method

		totals = pl.col("objects_total")

		if method == "within":
			region_abundance = region_abundance.with_columns(
				relative_abundance_z=(totals - totals.mean()) / totals.std(ddof=0),
				rel_abundance_method=pl.lit("within"),
			)

		elif method == "reference":
			if self.reference_stats is None:
				raise ValueError("reference_stats must be provided when method='reference'.")

			ref_mean = float(self.reference_stats["reference_mean"])
			ref_std = float(self.reference_stats["reference_std"])

			if ref_std == 0:
				raise ValueError("reference_std is 0; cannot compute z-scores.")

			region_abundance = region_abundance.with_columns(
				relative_abundance_z=(totals - ref_mean) / ref_std,
				rel_abundance_method=pl.lit("reference"),
				reference_mean=pl.lit(ref_mean),
				reference_std=pl.lit(ref_std),
			)

		else:
			raise ValueError("method must be one of {'within', 'reference'}.")

		return region_abundance

	def frequency(self) -> pl.DataFrame:
		"""
		Compute region-level frequency (consistency) of object presence across animals.

		Frequency is the fraction of animals with at least one object in a
		given brain region. It measures how consistently a signal is observed
		across the cohort, independent of the absolute object counts. This
		score is cohort-dependent, so compute it for each cohort separately.

		Returns:
		    Region-level table, sorted by decreasing frequency, with columns:
		        - col_id
		        - col_name
		        - n_true_animals: Number of animals with objects > 0
		        - total_animals: Total number of animals in the dataset
		        - frequency: Fraction of animals with objects > 0
		"""
		total_animals = self.region_by_subject["animal"].n_unique()

		region_freq = self._per_region(
			(pl.col("objects") > 0).sum().cast(pl.Int64).alias("n_true_animals")
		).with_columns(
			total_animals=pl.lit(total_animals, pl.Int64),
			frequency=pl.col("n_true_animals") / total_animals,
		)

		return region_freq.sort(
			["frequency", "n_true_animals", self.col_name],
			descending=[True, True, False],
			maintain_order=True,
		)

	def density(self) -> pl.DataFrame:
		"""
		Compute region-level object density across animals.

		Density is computed per animal as objects / region_area, then averaged
		across animals, so every animal counts equally and the value does not
		grow with group size. Animals whose area for a region is zero or
		missing are left out of that region's mean.

		Interpretation:
		    - Higher density values indicate that objects are more concentrated
		      within that region.
		    - Lower density values indicate sparser signal.

		Returns:
		    Region-level table with columns:
		        - col_id
		        - col_name
		        - objects_total
		        - area_total
		        - n_animals
		        - density (NA when no animal has a positive area)
		"""
		area = pl.col("region_area")
		per_animal_density = pl.when(area > 0).then(pl.col("objects") / area)
		return self._per_region(
			pl.col("objects").sum().alias("objects_total"),
			area.sum().alias("area_total"),
			pl.col("animal").n_unique().cast(pl.Int64).alias("n_animals"),
			per_animal_density.mean().alias("density"),
		)

	# In the class body, these names are the methods defined just above.
	AVAILABLE_SCORES: ClassVar[dict[ScoreName, Callable[["Scorer"], pl.DataFrame]]] = {
		"rel_abundance": relative_abundance,
		"frequency": frequency,
		"density": density,
	}

	@classmethod
	def validate_scores(cls, scores: list[ScoreName] | None) -> list[ScoreName]:
		"""
		Return the requested score names, or all of them when scores is None.

		Raises:
		    ValueError: If scores contains unknown names.
		"""
		available = list(cls.AVAILABLE_SCORES)
		if scores is None:
			return available
		invalid = [s for s in scores if s not in cls.AVAILABLE_SCORES]
		if invalid:
			raise ValueError(f"Unknown score(s): {invalid}. Available scores: {available}")
		return list(scores)

	def compute(self, scores: list[ScoreName] | None = None) -> pl.DataFrame:
		"""
		Compute the selected scores and merge them into one table.

		Args:
		    scores : list[{"rel_abundance", "frequency", "density"}] | None
		        Scores to compute, in order. If None, all available scores
		        are computed.

		Returns:
		    pl.DataFrame
		        One row per region and the columns of every requested score.
		        Columns shared between scores are taken from the first score
		        that produces them.
		"""
		scores = self.validate_scores(scores)

		result_df = self.AVAILABLE_SCORES[scores[0]](self)
		for score_name in scores[1:]:
			score_df = self.AVAILABLE_SCORES[score_name](self)

			cols_to_add = [c for c in score_df.columns if c not in result_df.columns]

			result_df = result_df.join(
				score_df.select(self.col_id, *cols_to_add),
				on=self.col_id,
				how="full",
				coalesce=True,
			)

		if len(scores) > 1:
			result_df = result_df.sort(self.col_id)
		return result_df


def _reference_rows(
	region_by_subject: pl.DataFrame,
	grouped: bool,
	reference_mode: ReferenceMode,
	reference_group: str | list[str] | None,
	group_name_sep: str,
) -> pl.DataFrame:
	"""
	Select the rows that define the reference population for relative abundance.

	Ungrouped data and reference_mode="pooled" use every row; reference_mode="group"
	uses only the rows of reference_group.
	"""
	if not grouped or reference_mode == "pooled":
		return region_by_subject

	if reference_mode != "group":
		raise ValueError("reference_mode must be one of {'pooled', 'group'}.")

	if reference_group is None:
		raise ValueError("reference_group must be provided when reference_mode='group'.")

	if isinstance(reference_group, list):
		reference_group = group_name_sep.join(map(str, reference_group))

	ref_df = region_by_subject.filter(pl.col("group_label") == reference_group)
	if ref_df.is_empty():
		raise ValueError(f"No rows found for reference_group='{reference_group}'.")
	return ref_df


def score_table(
	data_dir: str,
	scores: list[ScoreName] | None = None,
	sep: str = ";",
	col_id: str = "Region ID",
	col_name: str = "Region name",
	col_count: str = "Object count",
	col_area: str = "Region area",
	metadata_path: str | None = None,
	metadata_sep: str | None = None,
	animal_col: str = "animal",
	group_col: str | list[str] | None = None,
	group_name_sep: str = "_",
	rel_abundance_method: RelAbundanceMethod = "within",
	reference_mode: ReferenceMode = "pooled",
	reference_group: str | list[str] | None = None,
) -> pl.DataFrame:
	"""
	Compute region-level score tables from QUINT exports.

	This function loads QUINT ``*_RefAtlasRegions.csv`` files, aggregates
	object counts per animal and region, optionally merges metadata, and
	computes one or more region-level scores. It does not save anything to
	disk.

	Args:
	    data_dir : str
	        Folder containing QUINT *_RefAtlasRegions.csv exports.
	    scores : list[{"rel_abundance", "frequency", "density"}] | None, default=None
	        Scores to compute. If None, all available scores are computed.
	    sep : str, default=";"
	        CSV separator used by QUINT exports.
	    col_id : str, default="Region ID"
	        Column containing Allen structure IDs.
	    col_name : str, default="Region name"
	        Column containing region names.
	    col_count : str, default="Object count"
	        Column containing object counts.
	    col_area : str, default="Region area"
	        Column containing region area.
	    metadata_path : str | None, default=None
	        Optional metadata CSV.
	    metadata_sep : str | None, default=None
	        Metadata file separator.
	    animal_col : str, default="animal"
	        Animal identifier column used for metadata merging.
	    group_col : str | list[str] | None, default=None
	        Metadata column(s) used to define groups.
	    group_name_sep : str, default="_"
	        Separator used when combining multiple grouping columns.
	    rel_abundance_method : {"within", "reference"}, default="within"
	        Normalization method used when computing relative abundance.
	        - ``within``: normalizes each group separately. This is useful
	        to identify enriched regions within a group/cohort, but values
	        are not directly comparable across cohorts/groups.
	        - ``reference``: normalizes each region using reference
	        statistics computed from a reference population (shared reference
	        mean and standard deviation). This makes values more comparable
	        across groups, provided the same reference is used.
	    reference_mode : {"pooled", "group"}, default="pooled"
	        How reference statistics are computed when using
	        ``rel_abundance_method="reference"``.
	        - ``pooled``: computes reference statistics from all available
	        - ``group``: computes reference statistics only from the group
	        specified by ``reference_group``.
	    reference_group : str | list[str] | None, default=None
	        Group used as the reference population when ``reference_mode = "group"``.
	        If multiple grouping columns are used, provide the group values as a
	        list in the same order as ``group_col``.

	Returns:
	    pl.DataFrame
	        Region-level score table. If grouping is used, results for all
	        groups are concatenated into a single table with group identity
	        stored in the ``group_label`` column.

	Raises:
	    ValueError
	        If one or more score names are invalid.
	    ValueError
	        If reference settings are inconsistent.
	    ValueError
	        If no rows are found for the specified reference group.
	    KeyError
	        If required metadata or grouping columns are missing.
	"""
	df = load_refatlas_regions(
		data_dir=data_dir,
		sep=sep,
		col_id=col_id,
		col_name=col_name,
		col_count=col_count,
		col_area=col_area,
	)

	region_by_subject = compute_animal_region_counts(
		df,
		col_id=col_id,
		col_name=col_name,
		col_count=col_count,
		col_area=col_area,
	)

	metadata = MetadataConfig(
		metadata_path=metadata_path,
		sep=metadata_sep,
		animal_col=animal_col,
		group_col=group_col,
		group_name_sep=group_name_sep,
	)

	region_by_subject, group_cols = metadata.merge_and_add_groups(region_by_subject)

	scores = Scorer.validate_scores(scores)

	reference_stats = None
	if "rel_abundance" in scores and rel_abundance_method == "reference":
		ref_df = _reference_rows(
			region_by_subject,
			grouped=group_cols is not None,
			reference_mode=reference_mode,
			reference_group=reference_group,
			group_name_sep=group_name_sep,
		)
		reference_stats = Scorer.compute_reference_stats(ref_df, col_id=col_id, col_name=col_name)

	def score(df: pl.DataFrame) -> pl.DataFrame:
		return Scorer(
			df,
			col_id=col_id,
			col_name=col_name,
			rel_abundance_method=rel_abundance_method,
			reference_stats=reference_stats,
		).compute(scores)

	if group_cols is None:
		return score(region_by_subject)

	groups = region_by_subject.partition_by("group_label", as_dict=True)
	return pl.concat(
		[
			score(groups[key]).select(pl.lit(key[0]).alias("group_label"), pl.all())
			for key in sorted(groups)
		],
		how="diagonal_relaxed",
	)


def save_scores(data_dir: str, out_path: str, **score_table_kwargs) -> pl.DataFrame:
	"""
	Compute region-level score tables with score_table() and save them as CSV.

	Args:
	    data_dir : str
	        Folder containing QUINT *_RefAtlasRegions.csv exports.
	    out_path : str
	        Destination CSV path. Parent folders are created if needed.
	    **score_table_kwargs
	        Any other keyword argument of score_table() (scores, sep,
	        metadata_path, group_col, rel_abundance_method, ...).

	Returns:
	    pl.DataFrame
	        The table that was saved, as returned by score_table().
	"""
	results = score_table(data_dir=data_dir, **score_table_kwargs)

	os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
	results.write_csv(out_path)
	return results
