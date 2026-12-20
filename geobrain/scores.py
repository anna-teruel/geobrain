"""
Region-level score tables from QUINT *_RefAtlasRegions.csv exports.
"""

import glob
import os
import warnings
from collections.abc import Callable
from typing import Any, ClassVar

import pandas as pd
from pandas.api.typing import DataFrameGroupBy

from geobrain.io import detect_sep
from geobrain.metadata import MetadataConfig
from geobrain.types import ReferenceMode, RelAbundanceMethod, ScoreName, ScoreRecord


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
	sep: str | None = ";",
	col_id: str = "Region ID",
	col_name: str = "Region name",
	col_count: str = "Object count",
	col_area: str = "Region area",
) -> pd.DataFrame:
	"""
	Load and concatenate QUINT *_RefAtlasRegions.csv files from a directory.

	Args:
	    data_dir: Folder containing QUINT *_RefAtlasRegions.csv exports.
	    sep: CSV separator used by QUINT exports (often ';'). None detects it
	        separately for each file (see detect_sep()).
	    col_id: Column name for the Allen region ID.
	    col_name: Column name for the region name.
	    col_count: Column name for the object count.
	    col_area: Column name for the region area (typically in squared pixels).

	Returns:
	    Long-format table with columns
	    [col_id, col_name, col_count, col_area, 'animal'].

	Raises:
	    FileNotFoundError: If no matching files exist in data_dir.
	"""
	files = sorted(glob.glob(os.path.join(data_dir, "*_RefAtlasRegions.csv")))
	if not files:
		raise FileNotFoundError(f"No *_RefAtlasRegions.csv files found in: {data_dir}")

	out = []
	for file in files:
		# The C parser is much faster; only multi-char/regex separators need "python".
		file_sep = detect_sep(file) if sep is None else sep
		df = pd.read_csv(file, sep=file_sep, engine="c" if len(file_sep) == 1 else "python")[
			[col_id, col_name, col_count, col_area]
		].copy()
		df["animal"] = find_animal_id(file)
		df[col_id] = pd.to_numeric(df[col_id], errors="coerce").astype("Int64")
		df[col_count] = pd.to_numeric(df[col_count], errors="coerce").fillna(0)
		df[col_area] = pd.to_numeric(df[col_area], errors="coerce").fillna(0)

		out.append(df)
	return pd.concat(out, ignore_index=True)


def compute_animal_region_counts(
	df: pd.DataFrame,
	col_id: str = "Region ID",
	col_name: str = "Region name",
	col_count: str = "Object count",
	col_area: str = "Region area",
) -> pd.DataFrame:
	"""
	Collapse raw QUINT rows into per-animal, per-region object counts.

	In QUINT exports, the same brain region may appear multiple times for a
	given animal. For example, when a region is subdivided into anatomical
	subregions such as parts of CA1 (cornu ammonis). This function aggregates
	those rows so that each animal–region pair has a single value representing the
	total number of detected objects. For downstream analysis, having one value per
	animal and region is required.

	Args:
	    df: Output of load_refatlas_regions().
	    col_id: Region ID column.
	    col_name: Region name column.
	    col_count: Object count column.
	    col_area: Region area column.

	Returns:
	    DataFrame with columns: [animal, col_id, col_name, objects, region_area]
	    where 'objects' is the summed count and 'region_area' the mean area
	    per (animal, region).
	"""
	return (
		df.groupby(["animal", col_id, col_name], dropna=True)
		.agg(
			objects=(col_count, "sum"),
			region_area=(col_area, "mean"),
		)
		.reset_index()
	)


class Scorer:
	"""
	Compute region-level scores from a per-animal, per-region table.

	A Scorer is bound to one table, optionally restricted to one group) and
	to the settings shared by every score. Each score is a method, and
	AVAILABLE_SCORES maps the public score names to those methods.

	Args:
	    region_by_subject: Per-animal, per-region table with 'animal', 'objects' and
	        'region_area' columns.
	    col_id: Column containing Allen structure IDs.
	    col_name: Column containing region names.
	    rel_abundance_method: Normalization method used for relative abundance.
	    reference_stats: Output of Scorer.compute_reference_stats(), required when
	        ``rel_abundance_method="reference"``.

	Example:
	    >>> scorer = Scorer(region_by_subject)
	    >>> scorer.compute(["rel_abundance", "density"])
	"""

	def __init__(
		self,
		region_by_subject: pd.DataFrame,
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

	def _by_region(self, df: pd.DataFrame | None = None) -> DataFrameGroupBy:
		"""Group the per-animal table (or df) by region."""
		df = self.region_by_subject if df is None else df
		return df.groupby([self.col_id, self.col_name], dropna=True)

	def region_counts(self) -> pd.DataFrame:
		"""
		Aggregate per-animal counts into one row per region.

		For each brain region, computes the total number of detected objects
		across all animals and the number of animals that contributed
		observations to that region.

		Returns:
		    DataFrame with columns:
		        [col_id, col_name, objects_total, n_animals]
		"""
		return (
			self._by_region()
			.agg(
				objects_total=("objects", "sum"),
				n_animals=("animal", "nunique"),
			)
			.reset_index()
		)

	@classmethod
	def compute_reference_stats(
		cls,
		region_by_subject: pd.DataFrame,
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

	def relative_abundance(self) -> pd.DataFrame:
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

		if method == "within":
			totals = region_abundance["objects_total"]
			# Population z-score; pandas skips NaN, keeps NaN positions, and gives NaN for zero variance.
			region_abundance["relative_abundance_z"] = (totals - totals.mean()) / totals.std(ddof=0)
			region_abundance["rel_abundance_method"] = "within"

		elif method == "reference":
			if self.reference_stats is None:
				raise ValueError("reference_stats must be provided when method='reference'.")

			ref_mean = float(self.reference_stats["reference_mean"])
			ref_std = float(self.reference_stats["reference_std"])

			if ref_std == 0:
				raise ValueError("reference_std is 0; cannot compute z-scores.")

			region_abundance["relative_abundance_z"] = (
				region_abundance["objects_total"] - ref_mean
			) / ref_std
			region_abundance["rel_abundance_method"] = "reference"
			region_abundance["reference_mean"] = ref_mean
			region_abundance["reference_std"] = ref_std

		else:
			raise ValueError("method must be one of {'within', 'reference'}.")

		return region_abundance

	def frequency(self) -> pd.DataFrame:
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
		total_animals = int(self.region_by_subject["animal"].nunique())

		region_freq = (
			self._by_region(self.region_by_subject.assign(has_objects=lambda d: d["objects"] > 0))
			.agg(n_true_animals=("has_objects", "sum"))
			.reset_index()
		)

		region_freq["n_true_animals"] = region_freq["n_true_animals"].astype(int)
		region_freq["total_animals"] = total_animals
		region_freq["frequency"] = region_freq["n_true_animals"] / total_animals

		return region_freq.sort_values(
			["frequency", "n_true_animals", self.col_name],
			ascending=[False, False, True],
		).reset_index(drop=True)

	def density(self) -> pd.DataFrame:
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
		df = self.region_by_subject
		area = df["region_area"]
		per_animal = df.assign(_density=(df["objects"] / area).where(area > 0))
		return (
			self._by_region(per_animal)
			.agg(
				objects_total=("objects", "sum"),
				area_total=("region_area", "sum"),
				n_animals=("animal", "nunique"),
				density=("_density", "mean"),
			)
			.reset_index()
		)

	# In the class body, these names are the methods defined just above.
	AVAILABLE_SCORES: ClassVar[dict[ScoreName, Callable[["Scorer"], pd.DataFrame]]] = {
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

	def compute(self, scores: list[ScoreName] | None = None) -> pd.DataFrame:
		"""
		Compute the selected scores and merge them into one table.

		Args:
		    scores: Scores to compute, in order. If None, all available scores
		        are computed.

		Returns:
		    One row per region and the columns of every requested score.
		    Columns shared between scores are taken from the first score
		    that produces them.
		"""
		scores = self.validate_scores(scores)

		result_df = self.AVAILABLE_SCORES[scores[0]](self)
		for score_name in scores[1:]:
			score_df = self.AVAILABLE_SCORES[score_name](self)

			cols_to_add = [c for c in score_df.columns if c not in result_df.columns]

			result_df = result_df.merge(
				score_df[[self.col_id] + cols_to_add],
				on=self.col_id,
				how="outer",
			)

		return result_df


def _reference_rows(
	region_by_subject: pd.DataFrame,
	grouped: bool,
	reference_mode: ReferenceMode,
	reference_group: str | list[str] | None,
	group_name_sep: str,
) -> pd.DataFrame:
	"""
	Select the rows that define the reference population for relative abundance.

	Ungrouped data and reference_mode="pooled" use every row; reference_mode="group"
	uses only the rows of reference_group. Animals without a group are in the group
	``MISSING_GROUP`` ("missing"), also as a component of a multi-column reference_group.
	"""
	if not grouped or reference_mode == "pooled":
		return region_by_subject

	if reference_mode != "group":
		raise ValueError("reference_mode must be one of {'pooled', 'group'}.")

	if reference_group is None:
		raise ValueError("reference_group must be provided when reference_mode='group'.")

	if isinstance(reference_group, list):
		reference_group = group_name_sep.join(map(str, reference_group))

	ref_df = region_by_subject[region_by_subject["group_label"] == reference_group]
	if ref_df.empty:
		raise ValueError(f"No rows found for reference_group='{reference_group}'.")
	return ref_df


def score_table(
	data_dir: str,
	scores: list[ScoreName] | None = None,
	sep: str | None = ";",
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
) -> pd.DataFrame:
	"""
	Compute region-level score tables from QUINT exports.

	This function loads QUINT ``*_RefAtlasRegions.csv`` files, aggregates
	object counts per animal and region, optionally merges metadata, and
	computes one or more region-level scores. It does not save anything to
	disk.

	Args:
	    data_dir: Folder containing QUINT *_RefAtlasRegions.csv exports.
	    scores: Scores to compute. If None, all available scores are computed.
	    sep: CSV separator used by QUINT exports. None detects it per file.
	    col_id: Column containing Allen structure IDs.
	    col_name: Column containing region names.
	    col_count: Column containing object counts.
	    col_area: Column containing region area.
	    metadata_path: Optional metadata CSV.
	    metadata_sep: Metadata file separator. None detects it from the file.
	    animal_col: Animal identifier column used for metadata merging.
	    group_col: Metadata column(s) used to define groups.
	    group_name_sep: Separator used when combining multiple grouping columns.
	    rel_abundance_method: Normalization method used when computing relative abundance.
	        - ``within``: normalizes each group separately. This is useful
	        to identify enriched regions within a group/cohort, but values
	        are not directly comparable across cohorts/groups.
	        - ``reference``: normalizes each region using reference
	        statistics computed from a reference population (shared reference
	        mean and standard deviation). This makes values more comparable
	        across groups, provided the same reference is used.
	    reference_mode: How reference statistics are computed when using
	        ``rel_abundance_method="reference"``.
	        - ``pooled``: computes reference statistics from all available
	        - ``group``: computes reference statistics only from the group
	        specified by ``reference_group``.
	    reference_group: Group used as the reference population when ``reference_mode = "group"``.
	        If multiple grouping columns are used, provide the group values as a
	        list in the same order as ``group_col``. Animals without a group are in the
	        group ``MISSING_GROUP`` (``"missing"``); in a multi-column group the missing
	        component is written as ``"missing"``, e.g. ``reference_group=["missing", "M"]``.

	Returns:
	    Region-level score table. If grouping is used, results for all
	    groups are concatenated into a single table with group identity
	    stored in the ``group_label`` column.

	Raises:
	    ValueError: If one or more score names are invalid.
	    ValueError: If reference settings are inconsistent.
	    ValueError: If no rows are found for the specified reference group.
	    KeyError: If required metadata or grouping columns are missing.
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

	def score(df: pd.DataFrame) -> pd.DataFrame:
		return Scorer(
			df,
			col_id=col_id,
			col_name=col_name,
			rel_abundance_method=rel_abundance_method,
			reference_stats=reference_stats,
		).compute(scores)

	if group_cols is None:
		return score(region_by_subject)

	group_score_tables = []
	for group, sub_df in region_by_subject.groupby("group_label"):
		group_score_df = score(sub_df)
		group_score_df.insert(0, "group_label", group)
		group_score_tables.append(group_score_df)

	return pd.concat(group_score_tables, ignore_index=True)


def combine_group_scores(groups: dict[str, list[ScoreRecord]]) -> pd.DataFrame:
	"""Concatenate the non-empty groups' score records into one table.

	The records are used as they are: no column is added or removed, so a grouped
	store (whose records carry ``group_label``) gives the ``score_table`` output
	and an ungrouped one gives a table without it.

	Args:
	    groups: Group label -> score records.

	Returns:
	    The combined table.

	Raises:
	    ValueError: If every group is empty (or ``groups`` is).

	Warns:
	    UserWarning: For each empty group, which is skipped.
	"""
	frames = []
	for group, records in groups.items():
		if not records:
			warnings.warn(
				f"Group {group!r} has no score records; skipping it.", UserWarning, stacklevel=2
			)
			continue
		frames.append(pd.DataFrame(records))
	if not frames:
		raise ValueError("No score records in any group; nothing to combine.")
	return pd.concat(frames, ignore_index=True)


def save_scores(
	data_dir: str,
	out_path: str,
	**score_table_kwargs: Any,  # noqa: ANN401 - forwarded verbatim to score_table()
) -> pd.DataFrame:
	"""
	Compute region-level score tables with score_table() and save them as CSV.

	Args:
	    data_dir: Folder containing QUINT *_RefAtlasRegions.csv exports.
	    out_path: Destination CSV path. Parent folders are created if needed.
	    **score_table_kwargs
	        Any other keyword argument of score_table() (scores, sep,
	        metadata_path, group_col, rel_abundance_method, ...).

	Returns:
	    The table that was saved, as returned by score_table().
	"""
	results = score_table(data_dir=data_dir, **score_table_kwargs)

	os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
	results.to_csv(out_path, index=False)
	return results
