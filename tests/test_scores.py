"""Tests for scoring: loading, aggregation, and the individual score metrics."""

import math
import os
from pathlib import Path

import pandas as pd
import pytest

from geobrain.metadata import MISSING_GROUP
from geobrain.scores import (
	Scorer,
	combine_group_scores,
	compute_animal_region_counts,
	find_animal_id,
	load_refatlas_regions,
	save_scores,
	score_table,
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
def test_find_animal_id(filename: str, expected: str) -> None:
	assert find_animal_id(filename) == expected


# --- loading ----------------------------------------------------------------


def test_load_refatlas_regions_keeps_background_and_root(quint_dir: str) -> None:
	# GeoBrain no longer excludes any region by ID (see issue #40 discussion):
	# root/background aren't universal across atlases, so filtering is left
	# to the caller instead of being hardcoded here.
	df = load_refatlas_regions(quint_dir)
	assert {0, 997}.issubset(set(df["Region ID"].dropna().tolist()))
	assert "animal" in df.columns
	assert set(df["animal"]) == {"A1", "A2", "A3", "A4"}


def test_load_refatlas_regions_no_files_raises(tmp_path: Path) -> None:
	empty = tmp_path / "empty"
	empty.mkdir()
	with pytest.raises(FileNotFoundError):
		load_refatlas_regions(str(empty))


# --- aggregation ------------------------------------------------------------


def test_compute_animal_region_counts_sums_duplicates(quint_dir: str) -> None:
	df = load_refatlas_regions(quint_dir)
	rbs = compute_animal_region_counts(df)
	a1_315 = rbs[(rbs["animal"] == "A1") & (rbs["Region ID"] == 315)]
	assert len(a1_315) == 1
	# A1 had region 315 split into rows of 4 and 6 -> summed to 10.
	assert a1_315["objects"].iloc[0] == 10


def test_region_counts(region_by_subject: pd.DataFrame) -> None:
	out = Scorer(region_by_subject).region_counts()
	row_315 = out[out["Region ID"] == 315].iloc[0]
	assert row_315["objects_total"] == 30
	assert row_315["n_animals"] == 3


# --- relative abundance -----------------------------------------------------


def test_relative_abundance_within(region_by_subject: pd.DataFrame) -> None:
	out = Scorer(region_by_subject, rel_abundance_method="within").relative_abundance()
	z = dict(zip(out["Region ID"], out["relative_abundance_z"]))
	# totals [30, 10] -> mean 20, std(ddof=0) 10 -> z = [+1, -1].
	assert z[315] == pytest.approx(1.0)
	assert z[672] == pytest.approx(-1.0)
	assert set(out["rel_abundance_method"]) == {"within"}


def _within_z(monkeypatch: pytest.MonkeyPatch, totals: list[float]) -> list[float]:
	"""Run the "within" z-score on given objects_total values."""
	counts = pd.DataFrame({"Region ID": range(len(totals)), "objects_total": totals})
	monkeypatch.setattr(Scorer, "region_counts", lambda self: counts)
	out = Scorer(pd.DataFrame(), rel_abundance_method="within").relative_abundance()
	return out["relative_abundance_z"].tolist()


def test_relative_abundance_within_skips_nan(monkeypatch: pytest.MonkeyPatch) -> None:
	z = _within_z(monkeypatch, [10.0, float("nan"), 30.0, 20.0])
	# Non-NaN totals [10, 30, 20] -> mean 20, std(ddof=0) sqrt(200/3); NaN stays NaN.
	std = (200 / 3) ** 0.5
	assert z[0] == pytest.approx(-10 / std)
	assert math.isnan(z[1])
	assert z[2] == pytest.approx(10 / std)
	assert z[3] == pytest.approx(0.0)


def test_relative_abundance_within_zero_variance_is_nan(monkeypatch: pytest.MonkeyPatch) -> None:
	assert all(math.isnan(v) for v in _within_z(monkeypatch, [5.0, 5.0, 5.0]))


def test_relative_abundance_reference_uses_supplied_stats(region_by_subject: pd.DataFrame) -> None:
	stats = {"reference_mean": 0.0, "reference_std": 10.0}
	out = Scorer(
		region_by_subject, rel_abundance_method="reference", reference_stats=stats
	).relative_abundance()
	z = dict(zip(out["Region ID"], out["relative_abundance_z"]))
	assert z[315] == pytest.approx(3.0)  # (30 - 0) / 10
	assert z[672] == pytest.approx(1.0)  # (10 - 0) / 10
	assert set(out["rel_abundance_method"]) == {"reference"}
	assert "reference_mean" in out.columns


def test_relative_abundance_reference_requires_stats(region_by_subject: pd.DataFrame) -> None:
	with pytest.raises(ValueError):
		Scorer(region_by_subject, rel_abundance_method="reference").relative_abundance()


def test_relative_abundance_invalid_method(region_by_subject: pd.DataFrame) -> None:
	with pytest.raises(ValueError):
		Scorer(region_by_subject, rel_abundance_method="bogus").relative_abundance()  # ty: ignore[invalid-argument-type] - on purpose


# --- reference stats --------------------------------------------------------


def test_compute_reference_stats(region_by_subject: pd.DataFrame) -> None:
	stats = Scorer.compute_reference_stats(region_by_subject)
	assert stats["reference_mean"] == pytest.approx(20.0)
	assert stats["reference_std"] == pytest.approx(10.0)
	assert stats["n_regions_reference"] == 2


def test_compute_reference_stats_zero_std_raises() -> None:
	# Single region -> population std is 0 -> cannot z-score.
	df = pd.DataFrame(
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


def test_frequency(region_by_subject: pd.DataFrame) -> None:
	out = Scorer(region_by_subject).frequency()
	freq = dict(zip(out["Region ID"], out["frequency"]))
	# 3 animals; region 315 positive in A1,A2 (A3=0); region 672 positive in A2,A3.
	assert freq[315] == pytest.approx(2 / 3)
	assert freq[672] == pytest.approx(2 / 3)
	assert set(out["total_animals"]) == {3}


# --- density ----------------------------------------------------------------


def test_density(region_by_subject: pd.DataFrame) -> None:
	out = Scorer(region_by_subject).density()
	dens = dict(zip(out["Region ID"], out["density"]))
	# per-animal mean: 315 -> (10 + 20 + 0) / 100 / 3, 672 -> (0 + 4 + 6) / 50 / 3
	assert dens[315] == pytest.approx(0.1)
	assert dens[672] == pytest.approx(10 / 150)


def test_density_does_not_grow_with_group_size() -> None:
	row = {"Region ID": 1, "Region name": "R", "objects": 10, "region_area": 100.0}
	one = pd.DataFrame([{**row, "animal": "A1"}])
	two = pd.DataFrame([{**row, "animal": "A1"}, {**row, "animal": "A2"}])
	assert Scorer(one).density()["density"].iloc[0] == Scorer(two).density()["density"].iloc[0]


def test_density_skips_zero_area_animal() -> None:
	df = pd.DataFrame(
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
	assert Scorer(df).density()["density"].iloc[0] == pytest.approx(0.2)


def test_density_zero_area_is_na() -> None:
	df = pd.DataFrame(
		[
			{"animal": "A1", "Region ID": 1, "Region name": "Z", "objects": 5, "region_area": 0.0},
			{"animal": "A2", "Region ID": 1, "Region name": "Z", "objects": 7, "region_area": 0.0},
		]
	)
	out = Scorer(df).density()
	assert pd.isna(out.loc[out["Region ID"] == 1, "density"].iloc[0])


# --- Scorer ----------------------------------------------------------------


def test_scorer_available_scores_match_score_name_literal() -> None:
	from typing import get_args

	from geobrain.types import ScoreName

	assert set(Scorer.AVAILABLE_SCORES) == set(get_args(ScoreName.__value__))


def test_scorer_compute_default_is_all_scores(region_by_subject: pd.DataFrame) -> None:
	out = Scorer(region_by_subject).compute()
	for col in ("relative_abundance_z", "frequency", "density"):
		assert col in out.columns
	assert out["Region ID"].is_unique


def test_scorer_compute_single_score_equals_method(region_by_subject: pd.DataFrame) -> None:
	scorer = Scorer(region_by_subject)
	pd.testing.assert_frame_equal(scorer.compute(["frequency"]), scorer.frequency())


def test_scorer_compute_does_not_duplicate_shared_columns(region_by_subject: pd.DataFrame) -> None:
	out = Scorer(region_by_subject).compute(["rel_abundance", "density"])
	# objects_total and n_animals come from both scores; merged in once.
	assert list(out.columns).count("objects_total") == 1
	assert list(out.columns).count("n_animals") == 1


@pytest.mark.parametrize("bad", [["not_a_score"], ["density", "nope"]])
def test_scorer_compute_rejects_invalid_scores(
	region_by_subject: pd.DataFrame, bad: list[str]
) -> None:
	with pytest.raises(ValueError):
		Scorer(region_by_subject).compute(bad)  # ty: ignore[invalid-argument-type] - on purpose


# --- separator detection ----------------------------------------------------


def test_load_refatlas_regions_sep_none_detects_per_file(tmp_path: Path) -> None:
	(tmp_path / "01_RefAtlasRegions.csv").write_text(
		"Region ID;Region name;Object count;Region area\n315;Isocortex;4;10\n", encoding="utf-8"
	)
	(tmp_path / "02_RefAtlasRegions.csv").write_text(
		"Region ID,Region name,Object count,Region area\n315,Isocortex,6,10\n", encoding="utf-8"
	)
	out = load_refatlas_regions(str(tmp_path), sep=None)
	assert list(out["Object count"]) == [4, 6]


def test_score_table_example_with_default_metadata_sep() -> None:
	example = Path(__file__).parent.parent / "examples" / "synthetic_mouse"
	out = score_table(
		str(example),
		metadata_path=str(example / "metadata.csv"),
		animal_col="animal",
		group_col="group",
	)
	assert out["group_label"].nunique() > 1


# --- score_table integration ------------------------------------------------


def test_score_table_ungrouped_has_all_score_columns(quint_dir: str) -> None:
	out = score_table(quint_dir)
	for col in ("relative_abundance_z", "frequency", "density"):
		assert col in out.columns
	assert "group_label" not in out.columns
	assert set(out["Region ID"].dropna()) == {0, 315, 672, 997}


def test_score_table_keeps_per_region_n_animals(quint_dir: str) -> None:
	"""n_animals counts the animals behind each region, not the whole cohort."""
	# A5 lists only 315, so 672 is backed by 4 of the 5 animals.
	with open(os.path.join(quint_dir, "A5_RefAtlasRegions.csv"), "w") as f:
		f.write("Region ID;Region name;Object count;Region area\n315;Isocortex;5;100.0\n")
	out = score_table(quint_dir, scores=["rel_abundance"])
	n = dict(zip(out["Region ID"], out["n_animals"]))
	assert (n[315], n[672]) == (5, 4)


def test_score_table_subset_of_scores(quint_dir: str) -> None:
	out = score_table(quint_dir, scores=["density"])
	assert "density" in out.columns
	assert "frequency" not in out.columns


def test_score_table_invalid_score_raises(quint_dir: str) -> None:
	with pytest.raises(ValueError):
		score_table(quint_dir, scores=["not_a_score"])  # ty: ignore[invalid-argument-type] - on purpose


def test_score_table_grouped(quint_dir: str, metadata_csv: str) -> None:
	out = score_table(
		quint_dir,
		metadata_path=metadata_csv,
		metadata_sep=",",
		group_col="group",
	)
	assert "group_label" in out.columns
	assert set(out["group_label"]) == {"control", "treated"}


def test_score_table_reference_group_mode(quint_dir: str, metadata_csv: str) -> None:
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


def test_score_table_reference_group_missing_raises(quint_dir: str, metadata_csv: str) -> None:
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


def test_save_scores_writes_table_matching_score_table(quint_dir: str, tmp_path: Path) -> None:
	out_path = tmp_path / "nested" / "scores.csv"  # nested dir must be created
	returned = save_scores(quint_dir, str(out_path), scores=["density"])

	assert os.path.exists(out_path)
	reloaded = pd.read_csv(out_path)
	# The returned table equals score_table(), and the file is its serialization.
	expected = score_table(quint_dir, scores=["density"])
	pd.testing.assert_frame_equal(returned.reset_index(drop=True), expected.reset_index(drop=True))
	assert set(reloaded["Region ID"].dropna()) == {0, 315, 672, 997}


# --- combine_group_scores ---------------------------------------------------


def _records(n: int) -> list[dict]:
	return [{"Region ID": i, "density": float(i)} for i in range(n)]


def test_combine_group_scores_concatenates_records_as_they_are() -> None:
	out = combine_group_scores({"a": _records(2), "b": _records(1)})
	assert list(out.columns) == ["Region ID", "density"]
	assert list(out["Region ID"]) == [0, 1, 0]
	assert list(out.index) == [0, 1, 2]


def test_combine_group_scores_keeps_existing_group_label() -> None:
	labelled = {g: [{"group_label": g, **r} for r in _records(1)] for g in ("a", "b")}
	out = combine_group_scores(labelled)
	assert list(out.columns) == ["group_label", "Region ID", "density"]
	assert list(out["group_label"]) == ["a", "b"]


def test_combine_group_scores_empty_group_warns_and_is_skipped() -> None:
	with pytest.warns(UserWarning, match="'b'"):
		out = combine_group_scores({"a": _records(2), "b": []})
	assert len(out) == 2


def test_combine_group_scores_all_empty_raises() -> None:
	with pytest.warns(UserWarning), pytest.raises(ValueError, match="No score records"):
		combine_group_scores({"a": [], "b": []})
	with pytest.raises(ValueError, match="No score records"):
		combine_group_scores({})


def test_score_table_ungrouped_animals_get_missing_sentinel(quint_dir: str, tmp_path: Path) -> None:
	path = tmp_path / "partial_meta.csv"
	path.write_text("animal,group\nA1,control\nA2,control\n", encoding="utf-8")
	out = score_table(quint_dir, metadata_path=str(path), metadata_sep=",", group_col="group")
	assert set(out["group_label"]) == {"control", MISSING_GROUP}
