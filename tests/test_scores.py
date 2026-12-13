"""Tests for scoring: loading, aggregation, and the individual score metrics."""

import os

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from geobrain.scores import (
	compute_animal_region_counts,
	find_animal_id,
	load_refatlas_regions,
	save_scores,
	score_table,
	Scorer,
)


# --- filename parsing -------------------------------------------------------


@pytest.mark.parametrize(
	"filename, expected",
	[
		("A1_RefAtlasRegions.csv", "A1"),
		("/some/path/A2_RefAtlasRegions.csv", "A2"),
		("grp1-2_RefAtlasRegions.csv", "grp1"),  # collapses on first dash
	],
)
def test_find_animal_id(filename, expected):
	assert find_animal_id(filename) == expected


# --- loading ----------------------------------------------------------------


def test_load_refatlas_regions_keeps_background_and_root(quint_dir):
	# GeoBrain no longer excludes any region by ID (see issue #40 discussion):
	# root/background aren't universal across atlases, so filtering is left
	# to the caller instead of being hardcoded here.
	df = load_refatlas_regions(quint_dir)
	assert {0, 997}.issubset(set(df["Region ID"].drop_nulls().to_list()))
	assert "animal" in df.columns
	assert set(df["animal"]) == {"A1", "A2", "A3", "A4"}


def test_load_refatlas_regions_no_files_raises(tmp_path):
	empty = tmp_path / "empty"
	empty.mkdir()
	with pytest.raises(FileNotFoundError):
		load_refatlas_regions(str(empty))


def test_load_refatlas_regions_multi_character_separator_raises(quint_dir):
	with pytest.raises(ValueError, match="single character"):
		load_refatlas_regions(quint_dir, sep=";;")


def test_load_refatlas_regions_missing_column_names_the_file(tmp_path):
	(tmp_path / "M7_RefAtlasRegions.csv").write_text(
		"Region ID;Region name\n315;Isocortex\n", encoding="utf-8"
	)
	with pytest.raises(ValueError, match=r"\['Object count', 'Region area'\] not found in .*M7"):
		load_refatlas_regions(str(tmp_path))


# --- aggregation ------------------------------------------------------------


def test_compute_animal_region_counts_sums_duplicates(quint_dir):
	df = load_refatlas_regions(quint_dir)
	rbs = compute_animal_region_counts(df)
	a1_315 = rbs.filter((pl.col("animal") == "A1") & (pl.col("Region ID") == 315))
	assert len(a1_315) == 1
	# A1 had region 315 split into rows of 4 and 6 -> summed to 10.
	assert a1_315["objects"][0] == 10


def test_region_counts(region_by_subject):
	out = Scorer(region_by_subject).region_counts()
	row_315 = out.filter(pl.col("Region ID") == 315).row(0, named=True)
	assert row_315["objects_total"] == 30
	assert row_315["n_animals"] == 3


# --- relative abundance -----------------------------------------------------


def test_relative_abundance_within(region_by_subject):
	out = Scorer(region_by_subject, rel_abundance_method="within").relative_abundance()
	z = dict(zip(out["Region ID"], out["relative_abundance_z"]))
	# totals [30, 10] -> mean 20, std(ddof=0) 10 -> z = [+1, -1].
	assert z[315] == pytest.approx(1.0)
	assert z[672] == pytest.approx(-1.0)
	assert set(out["rel_abundance_method"]) == {"within"}


def test_relative_abundance_reference_uses_supplied_stats(region_by_subject):
	stats = {"reference_mean": 0.0, "reference_std": 10.0}
	out = Scorer(
		region_by_subject, rel_abundance_method="reference", reference_stats=stats
	).relative_abundance()
	z = dict(zip(out["Region ID"], out["relative_abundance_z"]))
	assert z[315] == pytest.approx(3.0)  # (30 - 0) / 10
	assert z[672] == pytest.approx(1.0)  # (10 - 0) / 10
	assert set(out["rel_abundance_method"]) == {"reference"}
	assert "reference_mean" in out.columns


def test_relative_abundance_reference_requires_stats(region_by_subject):
	with pytest.raises(ValueError):
		Scorer(region_by_subject, rel_abundance_method="reference").relative_abundance()


def test_relative_abundance_invalid_method(region_by_subject):
	with pytest.raises(ValueError):
		Scorer(region_by_subject, rel_abundance_method="bogus").relative_abundance()


# --- reference stats --------------------------------------------------------


def test_compute_reference_stats(region_by_subject):
	stats = Scorer.compute_reference_stats(region_by_subject)
	assert stats["reference_mean"] == pytest.approx(20.0)
	assert stats["reference_std"] == pytest.approx(10.0)
	assert stats["n_regions_reference"] == 2


def test_compute_reference_stats_zero_std_raises():
	# Single region -> population std is 0 -> cannot z-score.
	df = pl.DataFrame(
		[
			{
				"animal": "A1",
				"Region ID": 315,
				"Region name": "R",
				"objects": 5,
				"region_area": 1.0,
			},
			{
				"animal": "A2",
				"Region ID": 315,
				"Region name": "R",
				"objects": 5,
				"region_area": 1.0,
			},
		]
	)
	with pytest.raises(ValueError):
		Scorer.compute_reference_stats(df)


# --- frequency / consistency ------------------------------------------------


def test_frequency(region_by_subject):
	out = Scorer(region_by_subject).frequency()
	freq = dict(zip(out["Region ID"], out["frequency"]))
	# 3 animals; region 315 positive in A1,A2 (A3=0); region 672 positive in A2,A3.
	assert freq[315] == pytest.approx(2 / 3)
	assert freq[672] == pytest.approx(2 / 3)
	assert set(out["total_animals"]) == {3}


# --- density ----------------------------------------------------------------


def test_density(region_by_subject):
	out = Scorer(region_by_subject).density()
	dens = dict(zip(out["Region ID"], out["density"]))
	# per-animal mean: 315 -> (10 + 20 + 0) / 100 / 3, 672 -> (0 + 4 + 6) / 50 / 3
	assert dens[315] == pytest.approx(0.1)
	assert dens[672] == pytest.approx(10 / 150)


def test_density_does_not_grow_with_group_size():
	row = {"Region ID": 1, "Region name": "R", "objects": 10, "region_area": 100.0}
	one = pl.DataFrame([{**row, "animal": "A1"}])
	two = pl.DataFrame([{**row, "animal": "A1"}, {**row, "animal": "A2"}])
	assert Scorer(one).density()["density"][0] == Scorer(two).density()["density"][0]


def test_density_skips_zero_area_animal():
	df = pl.DataFrame(
		[
			{
				"animal": "A1",
				"Region ID": 1,
				"Region name": "R",
				"objects": 10,
				"region_area": 100.0,
			},
			{
				"animal": "A2",
				"Region ID": 1,
				"Region name": "R",
				"objects": 30,
				"region_area": 100.0,
			},
			{"animal": "A3", "Region ID": 1, "Region name": "R", "objects": 5, "region_area": 0.0},
		]
	)
	assert Scorer(df).density()["density"][0] == pytest.approx(0.2)


def test_density_zero_area_is_na():
	df = pl.DataFrame(
		[
			{"animal": "A1", "Region ID": 1, "Region name": "Z", "objects": 5, "region_area": 0.0},
			{"animal": "A2", "Region ID": 1, "Region name": "Z", "objects": 7, "region_area": 0.0},
		]
	)
	out = Scorer(df).density()
	assert out.filter(pl.col("Region ID") == 1)["density"][0] is None


# --- Scorer ----------------------------------------------------------------


def test_scorer_available_scores_match_score_name_literal():
	from typing import get_args

	from geobrain.types import ScoreName

	assert set(Scorer.AVAILABLE_SCORES) == set(get_args(ScoreName.__value__))


def test_scorer_compute_default_is_all_scores(region_by_subject):
	out = Scorer(region_by_subject).compute()
	for col in ("relative_abundance_z", "frequency", "density"):
		assert col in out.columns
	assert out["Region ID"].is_unique().all()


def test_scorer_compute_single_score_equals_method(region_by_subject):
	scorer = Scorer(region_by_subject)
	assert_frame_equal(scorer.compute(["frequency"]), scorer.frequency())


def test_scorer_compute_does_not_duplicate_shared_columns(region_by_subject):
	out = Scorer(region_by_subject).compute(["rel_abundance", "density"])
	# objects_total and n_animals come from both scores; merged in once.
	assert list(out.columns).count("objects_total") == 1
	assert list(out.columns).count("n_animals") == 1


@pytest.mark.parametrize("bad", [["not_a_score"], ["density", "nope"]])
def test_scorer_compute_rejects_invalid_scores(region_by_subject, bad):
	with pytest.raises(ValueError):
		Scorer(region_by_subject).compute(bad)


# --- score_table integration ------------------------------------------------


def test_score_table_ungrouped_has_all_score_columns(quint_dir):
	out = score_table(quint_dir)
	for col in ("relative_abundance_z", "frequency", "density"):
		assert col in out.columns
	assert "group_label" not in out.columns
	assert set(out["Region ID"].drop_nulls()) == {0, 315, 672, 997}


def test_score_table_keeps_per_region_n_animals(quint_dir):
	"""n_animals counts the animals behind each region, not the whole cohort."""
	# A5 lists only 315, so 672 is backed by 4 of the 5 animals.
	with open(os.path.join(quint_dir, "A5_RefAtlasRegions.csv"), "w") as f:
		f.write("Region ID;Region name;Object count;Region area\n315;Isocortex;5;100.0\n")
	out = score_table(quint_dir, scores=["rel_abundance"])
	n = dict(zip(out["Region ID"], out["n_animals"]))
	assert (n[315], n[672]) == (5, 4)


def test_score_table_subset_of_scores(quint_dir):
	out = score_table(quint_dir, scores=["density"])
	assert "density" in out.columns
	assert "frequency" not in out.columns


def test_score_table_invalid_score_raises(quint_dir):
	with pytest.raises(ValueError):
		score_table(quint_dir, scores=["not_a_score"])


def test_score_table_grouped(quint_dir, metadata_csv):
	out = score_table(
		quint_dir,
		metadata_path=metadata_csv,
		metadata_sep=",",
		group_col="group",
	)
	assert "group_label" in out.columns
	assert set(out["group_label"]) == {"control", "treated"}


def test_score_table_reference_group_mode(quint_dir, metadata_csv):
	out = score_table(
		quint_dir,
		scores=["rel_abundance"],
		metadata_path=metadata_csv,
		metadata_sep=",",
		group_col="group",
		rel_abundance_method="reference",
		reference_mode="group",
		reference_group="control",
	)
	assert "relative_abundance_z" in out.columns
	assert set(out["rel_abundance_method"]) == {"reference"}


def test_score_table_reference_group_missing_raises(quint_dir, metadata_csv):
	with pytest.raises(ValueError):
		score_table(
			quint_dir,
			scores=["rel_abundance"],
			metadata_path=metadata_csv,
			metadata_sep=",",
			group_col="group",
			rel_abundance_method="reference",
			reference_mode="group",
			reference_group="nonexistent",
		)


# --- save_scores ------------------------------------------------------------


def test_save_scores_writes_table_matching_score_table(quint_dir, tmp_path):
	out_path = tmp_path / "nested" / "scores.csv"  # nested dir must be created
	returned = save_scores(quint_dir, str(out_path), scores=["density"])

	assert os.path.exists(out_path)
	reloaded = pl.read_csv(out_path)
	# The returned table equals score_table(), and the file is its serialization.
	expected = score_table(quint_dir, scores=["density"])
	assert_frame_equal(returned, expected)
	assert_frame_equal(reloaded, returned)
