"""
Metadata loading and grouping utilities.
"""

from dataclasses import dataclass

import polars as pl


@dataclass
class MetadataConfig:
	"""
	Configuration for loading metadata of experimental groups

	Args:
	    metadata_path : str | None, default=None
	        Path to a metadata CSV file. For now, only csv is supported.
	    sep : str | None, default=None
	        Metadata file separator (a single character). None means ",".
	    animal_col : str, default="id"
	        Column used to identify individuals and merge metadata with
	        QUINT-derived data.
	    group_col : str | list[str] | None, default=None
	        Metadata column(s) used to define experimental groups.
	    group_name_sep : str, default="_"
	        Separator used when combining multiple grouping columns into
	        a single group label.
	"""

	metadata_path: str | None = None
	sep: str | None = None
	animal_col: str = "id"
	group_col: str | list[str] | None = None
	group_name_sep: str = "_"

	def load(self) -> pl.DataFrame | None:
		"""
		Load metadata from disk.

		Returns:
		    pl.DataFrame | None
		        Metadata table. Returns None if metadata_path is None.

		Raises:
		    KeyError
		        If animal_col is not present in the metadata file.
		"""
		if self.metadata_path is None:
			return None

		meta = pl.read_csv(
			self.metadata_path,
			separator=self.sep or ",",
			infer_schema=False,  # IDs like "12" must stay text to match IDs parsed from filenames
		)
		meta = meta.rename(str.strip)  # remove whitespaces in columns
		if self.animal_col not in meta.columns:
			raise KeyError(
				f"Column '{self.animal_col}' not found in metadata file. "
				f"Available columns: {list(meta.columns)}"
			)

		return meta

	def group_cols(self) -> list[str] | None:
		"""
		Normalize group_col into a list of column names.

		Returns:
		    list[str] | None
		        Grouping columns as a list, or None if no grouping
		        was requested.
		"""
		if self.group_col is None:
			return None

		if isinstance(self.group_col, str):
			return [self.group_col]

		return self.group_col

	def merge_and_add_groups(
		self,
		df: pl.DataFrame,
	) -> tuple[pl.DataFrame, list[str] | None]:
		"""
		Merge metadata into a dataframe and create group labels.

		If metadata is available, it is merged using animal_col. If
		group_col is provided, a new column named "group_label" is
		created by concatenating the grouping columns.

		Args:
		    df : pl.DataFrame
		        Input dataframe containing one row per animal.

		Returns:
		    tuple[pl.DataFrame, list[str] | None]
		        - Dataframe with metadata merged and optional group labels.
		        - List of grouping columns used, or None.

		Raises:
		    KeyError
		        If one or more grouping columns are not present after
		        merging metadata.
		"""
		meta = self.load()

		if meta is not None:
			# QUINT-derived tables always call the ID column "animal".
			meta = meta.with_columns(pl.col(self.animal_col).str.strip_chars())
			# A left join keeps only df's "animal" column, not animal_col.
			df = df.join(
				meta,
				left_on="animal",
				right_on=self.animal_col,
				how="left",
				maintain_order="left",
			)

		group_cols = self.group_cols()

		if group_cols is None:
			return df, None

		missing = [c for c in group_cols if c not in df.columns]

		if missing:
			raise KeyError(
				f"Grouping column(s) not found after merging data: {missing}. "
				f"Available columns: {list(df.columns)}"
			)

		# Animals with no metadata match have null group values; label them
		# "nan" so they still form a group.
		df = df.with_columns(
			group_label=pl.concat_str(
				[pl.col(c).cast(pl.String).fill_null("nan") for c in group_cols],
				separator=self.group_name_sep,
			)
		)

		return df, group_cols
