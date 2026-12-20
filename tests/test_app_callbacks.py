"""Browser integration tests for the Dash app, driven by ``dash.testing``.

These spin up the real ``create_app()`` in a headless Chrome via the ``dash_duo``
fixture and confirm the callbacks wire up correctly end to end - the serverside
callbacks, the background ``process_data`` worker, and the three clientside
callbacks in ``assets/render.js`` (figure / table / slice-label).

The suite is network-free: instead of downloading the Allen atlas (the
``load_raw`` callback, and ``build_geo`` which needs the downloaded volume), the
stores are seeded by driving the geometry / scores upload callbacks and the score
computation runs against the synthetic QUINT files from ``conftest``. The atlas
download path's internals are covered by the unit suite (test_geometry.py).

Run just these:        pytest tests/test_app_callbacks.py
Skip them (fast unit): pytest -m "not browser"
"""

import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from dash.testing.composite import DashComposite
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.remote.webelement import WebElement
from selenium.webdriver.support.ui import WebDriverWait

from geobrain.app.server import create_app
from geobrain.io import save_geometry
from geobrain.types import Geometry, SliceMeta

# Select-all is Cmd+A on macOS and Ctrl+A elsewhere.
SELECT_ALL = Keys.COMMAND if sys.platform == "darwin" else Keys.CONTROL

pytestmark = pytest.mark.browser


# --------------------------------------------------------------------------- #
# Fixtures: write the synthetic conftest data out to files the uploads accept.
# --------------------------------------------------------------------------- #
@pytest.fixture
def geometry_file(tmp_path: Path, sample_geometry: tuple[Geometry, list[SliceMeta]]) -> str:
	"""sample_geometry (regions 315/672/997 on slice 1) saved as a geometry file."""
	return save_geometry(*sample_geometry, str(tmp_path / "slices.json"))


@pytest.fixture
def scores_file(tmp_path: Path) -> str:
	"""Scores CSV with two groups so populate_groups also yields 'All (mean)'.

	Columns match what render.js reads (relative_abundance_z / frequency /
	density) for region ids that exist in geometry_file.
	"""
	path = tmp_path / "scores.csv"
	path.write_text(
		"group_label,Region ID,Region name,relative_abundance_z,frequency,density\n"
		"control,315,Isocortex,1.5,0.8,0.30\n"
		"control,672,Caudoputamen,-1.0,0.4,0.20\n"
		"treated,315,Isocortex,2.0,0.9,0.50\n"
		"treated,672,Caudoputamen,-0.5,0.5,0.25\n",
		encoding="utf-8",
	)
	return str(path)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _start(dash_duo: DashComposite) -> None:
	"""Start the real app, with a desktop-sized window so the stage and the regions
	panel sit side by side (the default 800x600 headless window stacks them)."""
	dash_duo.driver.set_window_size(1500, 1000)
	dash_duo.start_server(create_app())


def _set_input(dash_duo: DashComposite, cid: str, value: str) -> None:
	"""Replace the text of a controlled (dmc) input - .clear() doesn't fire the
	React onChange, so select-all then type over it. With the wrong select-all
	key, the value is appended to the default instead of replacing it."""
	el = _input(dash_duo, cid)
	el.send_keys(SELECT_ALL, "a")
	el.send_keys(value)


def _input(dash_duo: DashComposite, cid: str) -> WebElement:
	"""Return the actual <input> for a component id (dmc wraps some of them)."""
	el = dash_duo.find_element(f"#{cid}")
	if el.tag_name != "input":
		el = el.find_element(By.CSS_SELECTOR, "input")
	return el


def _number(dash_duo: DashComposite, cid: str) -> float:
	"""Numeric value of an input."""
	raw = _input(dash_duo, cid).get_attribute("value")
	assert raw is not None, f"#{cid} has no value"
	return float(raw)


def _upload(dash_duo: DashComposite, container_id: str, path: str) -> None:
	"""Send a file to a dcc.Upload's hidden <input type=file>."""
	dash_duo.find_element(f"#{container_id} input[type=file]").send_keys(path)


def _js_click(dash_duo: DashComposite, element: WebElement) -> None:
	"""Click via JS - needed for the hidden checkbox inputs behind dmc switches."""
	dash_duo.driver.execute_script("arguments[0].click()", element)


def _open(dash_duo: DashComposite, trigger: str, control_id: str) -> None:
	"""Click a trigger (CSS selector) and wait for a control in the modal step or
	popover it opens. Both are always in the DOM; the modal's hidden steps only
	catch up with callback updates once shown, so open one before reading state."""
	dash_duo.find_element(trigger).click()
	_wait(dash_duo, lambda: dash_duo.find_element(f"#{control_id}").is_displayed())


# Setup-modal nav tab for the scores step (the top bar is covered once the modal is open).
SCORES_TAB = ".gb-setup .gb-step-scores"


def _ticked(row: WebElement) -> bool:
	"""Whether a regions-list row (a role=checkbox div) is ticked."""
	return row.get_attribute("aria-checked") == "true"


def _trace_count(dash_duo: DashComposite) -> int:
	"""Number of traces currently on the brain-graph plotly figure (0 if none)."""
	return dash_duo.driver.execute_script(
		"var h=document.getElementById('brain-graph');"
		"var el=h&&h.querySelector('.js-plotly-plot');"
		"return el&&el.data?el.data.length:0;"
	)


def _color_scheme(dash_duo: DashComposite) -> str | None:
	return dash_duo.driver.execute_script(
		"return document.documentElement.getAttribute('data-mantine-color-scheme')"
	)


def _wait(dash_duo: DashComposite, predicate: Callable[[], object], timeout: float = 20) -> None:
	WebDriverWait(dash_duo.driver, timeout).until(lambda d: predicate())


def _load_geometry_and_scores(
	dash_duo: DashComposite, geometry_file: str, scores_file: str
) -> None:
	"""Common setup: load both files and wait for the brain + table to render."""
	_upload(dash_duo, "upload-geometry", geometry_file)
	dash_duo.wait_for_contains_text("#slice-label", "Slice index 1", timeout=20)
	_upload(dash_duo, "upload-scores", scores_file)
	dash_duo.wait_for_contains_text("#results-table", "Isocortex", timeout=20)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_app_boots_clean(dash_duo: DashComposite) -> None:
	"""App mounts, shows the empty state, and logs no severe errors."""
	_start(dash_duo)
	dash_duo.wait_for_element("#brain-graph", timeout=20)
	dash_duo.wait_for_contains_text("#empty-state", "Load an atlas", timeout=20)

	# Buttons that gate on stores start disabled (toggle_* callbacks).
	assert not dash_duo.find_element("#build-geo-btn").is_enabled()
	assert not dash_duo.find_element("#save-geo-btn").is_enabled()
	assert not dash_duo.find_element("#process-data-btn").is_enabled()
	assert not dash_duo.find_element("#save-scores-btn").is_enabled()

	errors = [
		e
		for e in (dash_duo.get_logs() or [])
		if e["level"] == "SEVERE" and "favicon" not in e["message"]
	]
	assert not errors, errors


def test_load_geometry_renders_brain(dash_duo: DashComposite, geometry_file: str) -> None:
	"""Upload geometry -> load_cached_geometry seeds stores -> clientside render
	draws the slice, slice-label updates, and the geometry Save button enables."""
	_start(dash_duo)
	dash_duo.wait_for_element("#brain-graph", timeout=20)

	_upload(dash_duo, "upload-geometry", geometry_file)

	dash_duo.wait_for_contains_text("#slice-label", "Slice index 1", timeout=20)
	dash_duo.wait_for_contains_text("#slice-label", "(1/1)", timeout=20)
	_wait(dash_duo, lambda: _trace_count(dash_duo) >= 2)
	# save-geo-btn is enabled by toggle_save_geo once slices exist.
	_open(dash_duo, "#chip-slices", "save-geo-btn")
	_wait(dash_duo, lambda: dash_duo.find_element("#save-geo-btn").is_enabled())


def test_load_scores_populates_groups_and_table(
	dash_duo: DashComposite, geometry_file: str, scores_file: str
) -> None:
	"""Upload scores -> load_cached_scores + populate_groups fill the group select
	(defaulting to 'All (mean)'), the clientside table lists slice regions, and the
	scores Save button enables."""
	_start(dash_duo)
	dash_duo.wait_for_element("#brain-graph", timeout=20)

	_load_geometry_and_scores(dash_duo, geometry_file, scores_file)

	assert _input(dash_duo, "group-select").get_attribute("value") == "All (mean)"
	dash_duo.wait_for_contains_text("#results-table", "Caudoputamen", timeout=20)
	_open(dash_duo, "#chip-scores", "save-scores-btn")
	_wait(dash_duo, lambda: dash_duo.find_element("#save-scores-btn").is_enabled())


def test_score_select_updates_limits(dash_duo: DashComposite) -> None:
	"""Switching the score segmented control fires default_limits, which writes the
	score's default zmin/zmax into the inputs."""
	_start(dash_duo)
	dash_duo.wait_for_element("#score-select", timeout=20)

	dash_duo.driver.find_element(
		By.XPATH, "//div[@id='score-select']//label[contains(normalize-space(.),'Frequency')]"
	).click()

	_open(dash_duo, "#color-open-btn", "zmin-input")
	_wait(dash_duo, lambda: _number(dash_duo, "zmin-input") == 0.0)
	assert _number(dash_duo, "zmax-input") == 1.0


def test_static_color_toggle_disables_picker(dash_duo: DashComposite) -> None:
	"""toggle_static_color_enabled disables the flat-color picker when the flat
	toggle is switched off."""
	_start(dash_duo)
	dash_duo.wait_for_element("#static-color-toggle", timeout=20)
	_open(dash_duo, "#color-open-btn", "static-color")

	# Starts checked -> picker enabled.
	assert _input(dash_duo, "static-color").is_enabled()
	_js_click(dash_duo, _input(dash_duo, "static-color-toggle"))
	_wait(dash_duo, lambda: not _input(dash_duo, "static-color").is_enabled())


def test_theme_toggle_switches_scheme(dash_duo: DashComposite) -> None:
	"""set_color_scheme flips the whole app between dark and light."""
	_start(dash_duo)
	dash_duo.wait_for_element("#color-scheme-toggle", timeout=20)

	_wait(dash_duo, lambda: _color_scheme(dash_duo) == "dark")
	_js_click(dash_duo, _input(dash_duo, "color-scheme-toggle"))
	_wait(dash_duo, lambda: _color_scheme(dash_duo) == "light")


def test_row_selection_and_deselect_all(
	dash_duo: DashComposite, geometry_file: str, scores_file: str
) -> None:
	"""Selecting a table row keeps the brain rendering (render.js gating) and the
	Deselect-all button (deselect_all_rows) clears every selection."""
	_start(dash_duo)
	dash_duo.wait_for_element("#brain-graph", timeout=20)
	_load_geometry_and_scores(dash_duo, geometry_file, scores_file)

	def checkboxes() -> list[WebElement]:
		return dash_duo.find_elements("#results-table [role=checkbox]")

	_wait(dash_duo, lambda: len(checkboxes()) >= 1)
	checkboxes()[0].click()
	_wait(dash_duo, lambda: any(_ticked(c) for c in checkboxes()))
	assert _trace_count(dash_duo) >= 2  # still rendering with a selection active

	dash_duo.find_element("#deselect-all-btn").click()
	_wait(dash_duo, lambda: not any(_ticked(c) for c in checkboxes()))


def test_clear_cache_resets(dash_duo: DashComposite, geometry_file: str, scores_file: str) -> None:
	"""clear_cache empties the stores, re-disables the Save buttons, and clears the
	slice label."""
	_start(dash_duo)
	dash_duo.wait_for_element("#brain-graph", timeout=20)
	_load_geometry_and_scores(dash_duo, geometry_file, scores_file)
	_open(dash_duo, "#chip-slices", "save-geo-btn")
	_wait(dash_duo, lambda: dash_duo.find_element("#save-geo-btn").is_enabled())

	dash_duo.find_element("#clear-cache-btn").click()

	# load-cached-status lives in an inactive tab (hidden -> no readable text), so
	# assert on the other resets: the Save buttons re-disable, the slice bar hides
	# and the empty state comes back.
	_wait(dash_duo, lambda: not dash_duo.find_element("#save-geo-btn").is_enabled())
	_open(dash_duo, SCORES_TAB, "save-scores-btn")
	_wait(dash_duo, lambda: not dash_duo.find_element("#save-scores-btn").is_enabled())
	_wait(dash_duo, lambda: dash_duo.find_element("#slice-label").text == "")
	dash_duo.wait_for_contains_text("#empty-state", "Load an atlas", timeout=20)


def test_downloads_emit_files(
	dash_duo: DashComposite, geometry_file: str, scores_file: str
) -> None:
	"""download_geometry / download_scores stream files to the browser."""

	_start(dash_duo)
	dash_duo.wait_for_element("#brain-graph", timeout=20)
	_load_geometry_and_scores(dash_duo, geometry_file, scores_file)
	# Each Save button lives on its own step of the setup modal.
	_open(dash_duo, "#chip-slices", "save-geo-btn")
	_wait(dash_duo, lambda: dash_duo.find_element("#save-geo-btn").is_enabled())
	dash_duo.find_element("#save-geo-btn").click()
	_open(dash_duo, SCORES_TAB, "save-scores-btn")
	_wait(dash_duo, lambda: dash_duo.find_element("#save-scores-btn").is_enabled())
	dash_duo.find_element("#save-scores-btn").click()

	def downloaded(name: str) -> bool:
		return os.path.exists(os.path.join(dash_duo.download_path, name))

	_wait(dash_duo, lambda: downloaded("brain_slices.json"), timeout=20)
	_wait(dash_duo, lambda: downloaded("region_scores.csv"), timeout=20)


def test_export_current_slice(
	dash_duo: DashComposite, geometry_file: str, scores_file: str
) -> None:
	"""export_slice builds the static figure and streams it as a browser download."""
	_start(dash_duo)
	dash_duo.wait_for_element("#brain-graph", timeout=20)
	_load_geometry_and_scores(dash_duo, geometry_file, scores_file)

	_open(dash_duo, "#chip-export", "export-btn")
	dash_duo.find_element("#export-btn").click()
	dash_duo.wait_for_contains_text("#export-status", "Downloading", timeout=60)

	path = os.path.join(dash_duo.download_path, "brain_slice.svg")
	_wait(dash_duo, lambda: os.path.exists(path), timeout=20)


def test_process_data_background(
	dash_duo: DashComposite, geometry_file: str, quint_dir: str, metadata_csv: str
) -> None:
	"""The background process_data callback runs score_table on real QUINT files
	(network-free), populating the scores store and the group select via
	populate_groups - exercising toggle_process_btn and the background worker."""
	_start(dash_duo)
	dash_duo.wait_for_element("#brain-graph", timeout=20)

	# Slices must exist for the process button gate (toggle_process_btn).
	_upload(dash_duo, "upload-geometry", geometry_file)
	dash_duo.wait_for_contains_text("#slice-label", "Slice index 1", timeout=20)

	_open(dash_duo, "#chip-scores", "score-data-dir")
	_input(dash_duo, "score-data-dir").send_keys(quint_dir)
	_input(dash_duo, "metadata-path").send_keys(metadata_csv)
	# metadata_csv is comma-separated; the metadata-sep input defaults to ';'.
	_set_input(dash_duo, "metadata-sep", ",")

	# debounced (500ms) inputs -> toggle_process_btn enables the button. JS-click
	# it (the brain-graph's transparent drag layer can sit over the button).
	_wait(dash_duo, lambda: dash_duo.find_element("#process-data-btn").is_enabled(), timeout=20)
	_js_click(dash_duo, dash_duo.find_element("#process-data-btn"))

	# Background worker spawns, imports, and computes - allow generous time.
	_wait(
		dash_duo,
		lambda: _input(dash_duo, "group-select").get_attribute("value") not in (None, "", "-"),
		timeout=90,
	)
	dash_duo.wait_for_contains_text("#results-table", "Isocortex", timeout=20)
