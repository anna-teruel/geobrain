"""Unit tests for the pure helper functions in geobrain.app.callbacks.

These exercise the module-level helpers (delimiter resolution, column parsing,
filename building, score-store normalization, slider
config) directly, with no Dash app or callback context involved.
"""

from pathlib import Path
from typing import Any, Never

import pandas as pd
import pytest

from geobrain.app import callbacks as cb
from geobrain.app.callbacks import ScoreStore
from geobrain.types import SliceMeta


# --------------------------------------------------------------------------- #
# _resolve_sep
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
	"value, expected",
	[
		("tab", "\t"),
		("\\t", "\t"),
		("semicolon", ";"),
		("comma", ","),
		("TAB", "\t"),  # case-insensitive alias
		("|", "|"),  # unknown value passed through verbatim
	],
)
def test_resolve_sep_explicit_value(value: str, expected: str) -> None:
	# data_dir is irrelevant when a concrete value is given.
	assert cb._resolve_sep(value, "/does/not/matter") == expected


def test_resolve_sep_auto_detects_semicolon(quint_dir: str) -> None:
	# quint_dir writes ';'-separated *_RefAtlasRegions.csv files.
	assert cb._resolve_sep("auto", quint_dir) == ";"
	assert cb._resolve_sep(None, quint_dir) == ";"
	assert cb._resolve_sep("  ", quint_dir) == ";"  # blank-after-strip -> auto


def test_resolve_sep_auto_detects_comma(tmp_path: Path) -> None:
	(tmp_path / "X_RefAtlasRegions.csv").write_text(
		"Region ID,Region name,Object count\n315,Isocortex,4\n", encoding="utf-8"
	)
	assert cb._resolve_sep("auto", str(tmp_path)) == ","


def test_resolve_sep_no_files_defaults_semicolon(tmp_path: Path) -> None:
	assert cb._resolve_sep("auto", str(tmp_path)) == ";"


def test_resolve_sep_unreadable_file_defaults_semicolon(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	# A matching file exists, but opening it raises -> fall back to ';'.
	(tmp_path / "X_RefAtlasRegions.csv").write_text("Region ID,x\n1,2\n", encoding="utf-8")

	def boom(*args: Any, **kwargs: Any) -> Never:
		raise OSError("permission denied")

	monkeypatch.setattr("builtins.open", boom)
	assert cb._resolve_sep("auto", str(tmp_path)) == ";"


def test_resolve_sep_header_with_no_delimiter_defaults_semicolon(tmp_path: Path) -> None:
	# A single-column header has no ; , or tab -> falls back to ';'.
	(tmp_path / "X_RefAtlasRegions.csv").write_text("RegionID\n315\n", encoding="utf-8")
	assert cb._resolve_sep("auto", str(tmp_path)) == ";"


# --------------------------------------------------------------------------- #
# _parse_cols
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
	"text, expected",
	[
		(None, None),
		("", None),
		("   ", None),
		("  ,  ", None),  # only separators/whitespace
		("group", "group"),  # single -> bare string
		(" group ", "group"),  # stripped
		("group,sex", ["group", "sex"]),  # multiple -> list
		("group, sex ,age", ["group", "sex", "age"]),
	],
)
def test_parse_cols(text: str | None, expected: str | list[str] | None) -> None:
	assert cb._parse_cols(text) == expected


# --------------------------------------------------------------------------- #
# _scores_to_store
# --------------------------------------------------------------------------- #
def test_scores_to_store_dict_input_adds_combined_mean() -> None:
	groups = {
		"control": pd.DataFrame(
			{"Region ID": [315], "Region name": ["Isocortex"], "density": [0.2]}
		),
		"treated": pd.DataFrame(
			{"Region ID": [315], "Region name": ["Isocortex"], "density": [0.4]}
		),
	}
	store = cb._scores_to_store(groups)
	assert set(store) == {"control", "treated", cb.COMBINED_GROUP_LABEL}
	# combined entry is the per-region mean across groups
	combined = store[cb.COMBINED_GROUP_LABEL]
	assert combined[0]["Region ID"] == 315
	assert combined[0]["density"] == pytest.approx(0.3)


def test_scores_to_store_single_dataframe_no_groups() -> None:
	df = pd.DataFrame({"Region ID": [315], "Region name": ["Isocortex"], "density": [0.2]})
	store = cb._scores_to_store(df)
	assert list(store) == ["All"]
	assert cb.COMBINED_GROUP_LABEL not in store


def test_scores_to_store_dataframe_with_group_label_splits_and_combines() -> None:
	df = pd.DataFrame(
		{
			"group_label": ["control", "treated"],
			"Region ID": [315, 315],
			"Region name": ["Isocortex", "Isocortex"],
			"density": [0.2, 0.4],
		}
	)
	store = cb._scores_to_store(df)
	assert set(store) == {"control", "treated", cb.COMBINED_GROUP_LABEL}
	# the group_label column stays in the per-group records; the mean has none
	assert store["control"][0]["group_label"] == "control"
	assert store["treated"][0]["group_label"] == "treated"
	assert "group_label" not in store[cb.COMBINED_GROUP_LABEL][0]


def test_scores_to_store_single_group_label_no_combined() -> None:
	df = pd.DataFrame(
		{
			"group_label": ["control"],
			"Region ID": [315],
			"Region name": ["Isocortex"],
			"density": [0.2],
		}
	)
	store = cb._scores_to_store(df)
	assert list(store) == ["control"]
	assert cb.COMBINED_GROUP_LABEL not in store


def test_scores_to_store_nan_is_none_and_skipped_in_mean() -> None:
	# NaN isn't valid JSON, so the store must hold None; the combined mean
	# skips it instead of becoming NaN.
	df = pd.DataFrame(
		{
			"group_label": ["control", "treated"],
			"Region ID": [315, 315],
			"Region name": ["Isocortex", "Isocortex"],
			"relative_abundance_z": [float("nan"), 0.5],
		}
	)
	store = cb._scores_to_store(df)
	assert store["control"][0]["relative_abundance_z"] is None
	assert store[cb.COMBINED_GROUP_LABEL][0]["relative_abundance_z"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# _slider_config
# --------------------------------------------------------------------------- #
def test_slider_config_empty() -> None:
	assert cb._slider_config([]) == (0, 0, 0, {})


def test_slider_config_marks_use_coordinate_when_present() -> None:
	slices: list[SliceMeta] = [
		{"slice_index": 0, "coordinate_mm": -2.0},
		{"slice_index": 1, "coordinate_mm": 0.0},
		{"slice_index": 2, "coordinate_mm": 2.0},
	]
	smin, smax, sval, marks = cb._slider_config(slices)
	assert (smin, smax, sval) == (0, 2, 0)
	assert marks == {0: "-2.0", 1: "+0.0", 2: "+2.0"}


def test_slider_config_marks_fall_back_to_index_without_coordinate() -> None:
	slices: list[SliceMeta] = [{"slice_index": 10, "coordinate_mm": None}]
	_, _, _, marks = cb._slider_config(slices)
	assert marks == {0: "10"}


# --------------------------------------------------------------------------- #
# side by side: _records_for / _data_range
# --------------------------------------------------------------------------- #
_SBS_SCORES: ScoreStore = {
	"All (mean)": [{"Region ID": 1, "density": 5.0}],
	"A": [{"Region ID": 1, "density": 1.0}],
	"B": [{"Region ID": 1, "density": 3.0}],
}


def test_records_for_side_by_side_skips_combined_group() -> None:
	got = cb._records_for(_SBS_SCORES, cb.SIDE_BY_SIDE_LABEL)
	assert list(got) == ["A", "B"]


def test_records_for_single_group_falls_back_to_first() -> None:
	one = cb._records_for(_SBS_SCORES, "B")
	fallback = cb._records_for(_SBS_SCORES, "nope")
	assert isinstance(one, list) and isinstance(fallback, list)
	assert one[0]["density"] == 3.0
	assert fallback[0]["density"] == 5.0  # first group
	assert cb._records_for({}, "A") == []


def test_data_range_side_by_side_spans_every_group() -> None:
	# The combined mean (5.0) is not a panel, so the range is the real groups': 1..3.
	assert cb._data_range(_SBS_SCORES, cb.SIDE_BY_SIDE_LABEL, "density") == (1.0, 3.0)
