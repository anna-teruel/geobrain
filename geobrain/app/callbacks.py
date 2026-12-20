import base64
import glob
import io
import json
import math
import os
import subprocess
import sys
import uuid
import zipfile
from collections.abc import Callable
from typing import Any

import dash_mantine_components as dmc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import (
	ClientsideFunction,
	Dash,
	Input,
	NoUpdate,
	Output,
	State,
	dcc,
	no_update,
	set_props,
)
from dash.development.base_component import Component
from pydantic import ValidationError

import geobrain
from geobrain.app import cache, figure
from geobrain.app.layout import (
	BREGMA_DEFAULT_RANGE,
	DEFAULT_ATLAS,
	DEFAULT_ATLAS_NAME,
	OUTLINE_PRESETS,
	REL_REFERENCES,
	SelectOption,
	atlas_options,
	pick_option,
	resolution_options,
)
from geobrain.brainglobe_atlas import download_progress
from geobrain.types import Orientation, ScoreName, ScoreRecord

# Browser-side score store: {group label: records}.
type ScoreStore = dict[str, list[ScoreRecord]]
# One group's records, or {group: records} when the groups are drawn side by side.
type GroupRecords = list[ScoreRecord] | ScoreStore
# Inline status text: plain or colored by _status.
type Status = str | Component
# A background callback's ``set_progress``: one value per progress Output.
type SetProgress = Callable[[tuple[object, ...]], None]
# Slice slider (min, max, value, marks).
# Plain alias, not a `type` statement: it is star-unpacked in an annotation, and 3.12/3.13 evaluate annotations eagerly.
SliderConfig = tuple[int, int, int, dict[int, str]]

# Toast levels -> (Mantine color used for the border + icon box, default title,
# icon glyph). Dual-coded (color *and* glyph) so the level reads without relying
# on color alone.
_NOTIFY = {
	"success": ("green", "Success", "✓"),
	"info": ("teal", "Info", "ℹ"),
	"warning": ("yellow", "Warning", "⚠"),
	"error": ("red", "Error", "✕"),
}


def _notify(
	message: str, level: str = "info", title: str | None = None, autoClose: int = 4000
) -> None:
	"""Push a toast into the notifications container with a level-colored border.

	Levels map to the border color the user expects: success=green, info=teal,
	warning=yellow, error=red, each paired with a glyph icon. Errors are sticky
	(``autoClose=False``) so the one thing the user must not miss can't vanish
	before it's read; everything is dismissible via the close button. Emitted
	through ``set_props`` so any callback - including the background processing
	ones - can raise a toast without wiring an extra Output into its signature.
	"""
	color, default_title, glyph = _NOTIFY.get(level, _NOTIFY["info"])
	set_props(
		"notifications-container",
		{
			"children": dmc.Notification(
				id=str(uuid.uuid4()),
				action="show",
				color=color,
				title=title or default_title,
				message=message,
				icon=dmc.Text(glyph, c="white", fw=700, fz="lg"),
				autoClose=False if level == "error" else autoClose,
				withCloseButton=True,
				withBorder=True,
				styles={"root": {"border": f"1px solid var(--mantine-color-{color}-6)"}},
			)
		},
	)


def _status(message: str, color: str) -> dmc.Text:
	"""Inline status text colored by outcome (green=done, red=failed).

	Returned as a status component's ``children`` so completion/failure recolors
	the existing inline text in place - complementing the toast - without adding
	a separate Output for the color. ``inherit`` keeps the parent's font size.
	"""
	return dmc.Text(message, c=color, span=True, inherit=True)


def _df_records(df: pd.DataFrame) -> list[dict]:
	"""DataFrame -> JSON-safe records (NaN -> None, ints where sensible)."""
	clean = df.replace({np.nan: None}).copy()
	if "Region ID" in clean.columns:
		clean["Region ID"] = clean["Region ID"].apply(
			lambda v: int(v) if v is not None and not _is_nan(v) else None
		)
	return clean.to_dict("records")


def _is_nan(v: object) -> bool:
	return isinstance(v, float) and math.isnan(v)


def _decode_upload(contents: str) -> bytes:
	"""Decode a ``dcc.Upload`` ``contents`` data URL into raw bytes."""
	_, b64 = contents.split(",", 1)
	return base64.b64decode(b64)


def _payload_to_geojson(geometry: dict, slices: list[dict] | None) -> dict:
	"""Convert the app's geometry payload back into a GeoJSON FeatureCollection.

	Produces the same shape the "Load GeoJSON" path consumes
	(``figure.geojson_to_payload``): one feature per region-per-slice, with
	``Region ID`` / ``Region name`` / ``slice_index`` / ``coordinate_mm`` props
	and Polygon/MultiPolygon geometry built from the cached rings.
	"""
	coord_by_index = {int(s["slice_index"]): s.get("coordinate_mm") for s in (slices or [])}
	orientation = geometry.get("orientation")

	# Freshly built geometry is in pixel/screen space where y increases downward;
	# the live figure corrects this with a reversed y-range. Saved GeoJSON, by
	# contrast, is expected to be y-up (the load path applies no reversal), so we
	# flip y here. Geometry that was itself loaded from a y-up GeoJSON has no
	# dims and is already y-up, so it is left untouched to avoid a double flip.
	dims = geometry.get("dims")
	flip_h = float(dims["h"]) if dims and dims.get("h") else None

	def _ring(ring: list[list[float]]) -> list[list[float]]:
		if flip_h is None:
			return [[x, y] for x, y in ring]
		return [[x, flip_h - y] for x, y in ring]

	features: list[dict] = []
	for si_str, regions in geometry.get("by_slice", {}).items():
		si = int(si_str)
		coord_mm = coord_by_index.get(si)
		for region in regions:
			rings = region.get("rings", [])
			if not rings:
				continue
			if len(rings) == 1:
				geom = {"type": "Polygon", "coordinates": [_ring(rings[0])]}
			else:
				geom = {"type": "MultiPolygon", "coordinates": [[_ring(r)] for r in rings]}
			features.append(
				{
					"type": "Feature",
					"properties": {
						"feature_id": f"{si}_{region['rid']}",
						"Region ID": region["rid"],
						"Region name": region.get("name"),
						"slice_index": si,
						"coordinate_mm": coord_mm,
						"orientation": orientation,
					},
					"geometry": geom,
				}
			)
	return {"type": "FeatureCollection", "features": features}


# Group-select entries that are not a single group; render.js mirrors both names.
COMBINED_GROUP_LABEL = "All (mean)"
SIDE_BY_SIDE_LABEL = "Side by side"


def _records_for(scores: ScoreStore | None, group: str | None) -> GroupRecords:
	"""Score records behind a group-select choice: one group's records (falling
	back to the first group, like ``pickRecords`` in render.js), or
	``{group: records}`` for every real group when side by side is picked."""
	if not scores:
		return []
	if group == SIDE_BY_SIDE_LABEL:
		return {g: r for g, r in scores.items() if g != COMBINED_GROUP_LABEL}
	return scores[group if group in scores else next(iter(scores))]


def _combine_groups_mean(groups: dict[str, pd.DataFrame]) -> pd.DataFrame:
	"""Per-region mean of every numeric score column across all groups.

	Region name is carried over from the first group a region appears in.
	"""
	all_df = pd.concat(groups.values(), ignore_index=True)
	mean_df = all_df.groupby("Region ID", as_index=False).mean(numeric_only=True)
	names = all_df.drop_duplicates("Region ID").set_index("Region ID")["Region name"]
	mean_df["Region name"] = mean_df["Region ID"].map(names)
	return mean_df


def _scores_to_store(result: pd.DataFrame | dict[str, pd.DataFrame]) -> dict:
	"""Normalize score_table / loaded-CSV output to ``{group_label: records}``.

	Grouping is always applied: the store holds one entry per group, plus a
	combined ``"All (mean)"`` entry (per-region mean across groups) whenever
	there is more than one group. Accepts either a ``{group: df}`` dict (grouped
	``score_table`` output) or a single DataFrame - a loaded CSV is split back
	into groups on its ``group_label`` column when present.
	"""
	if isinstance(result, dict):
		groups = {str(k): v for k, v in result.items()}
	elif "group_label" in result.columns:
		groups = {
			str(g): sub.drop(columns=["group_label"])
			for g, sub in result.groupby("group_label", sort=False)
		}
	else:
		groups = {"All": result}

	store = {label: _df_records(df) for label, df in groups.items()}
	if len(groups) > 1:
		store[COMBINED_GROUP_LABEL] = _df_records(_combine_groups_mean(groups))
	return store


def _resolve_sep(value: str | None, data_dir: str) -> str:
	"""Resolve the CSV delimiter, auto-detecting from the data when unset.

	QUINT ``*_RefAtlasRegions.csv`` exports are semicolon-separated, but users
	often assume comma. Rather than trust a hand-typed field, sniff the header of
	the first file and pick the most frequent of ``; , \\t``. Common aliases
	("auto", "tab", "\\t") are also accepted.
	"""
	aliases = {"tab": "\t", "\\t": "\t", "semicolon": ";", "comma": ","}
	if value:
		v = value.strip()
		if v and v.lower() != "auto":
			return aliases.get(v.lower(), v)

	files = sorted(glob.glob(os.path.join(data_dir, "*_RefAtlasRegions.csv")))
	if not files:
		return ";"
	try:
		with open(files[0], "r", encoding="utf-8", errors="ignore") as f:
			header = f.readline()
	except OSError:
		return ";"
	counts = {";": header.count(";"), ",": header.count(","), "\t": header.count("\t")}
	best = max(counts, key=counts.__getitem__)
	return best if counts[best] > 0 else ";"


def _parse_cols(text: str | None) -> str | list[str] | None:
	if not text:
		return None
	cols = [c.strip() for c in str(text).split(",") if c.strip()]
	if not cols:
		return None
	return cols[0] if len(cols) == 1 else cols


def _slider_config(slices: list[dict]) -> SliderConfig:
	"""Return (min, max, value, marks) for the slice slider given slice metadata."""
	n = len(slices)
	if n == 0:
		return 0, 0, 0, {}
	marks = {}
	positions = sorted({0, n // 2, n - 1})
	for pos in positions:
		cm = slices[pos].get("coordinate_mm")
		marks[pos] = f"{cm:+.1f}" if cm is not None else str(slices[pos]["slice_index"])
	return 0, n - 1, 0, marks


_ORIENTATION_AXIS = {"coronal": "AP", "sagittal": "ML", "horizontal": "DV"}


def _slice_filename(
	name: str, orientation: str | None, coordinate_mm: float | None, slice_index: int
) -> str:
	"""Build a per-slice export filename embedding the slice coordinate.

	Uses the axis implied by the slicing orientation (coronal->AP, sagittal->ML,
	horizontal->DV), e.g. ``brain_slice_AP_+1.50mm``. Falls back to the slice
	index when orientation or coordinate is unavailable (e.g. loaded GeoJSON).
	"""
	axis = _ORIENTATION_AXIS.get(orientation)
	if axis is not None and coordinate_mm is not None:
		return f"{name}_{axis}_{float(coordinate_mm):+.2f}mm"
	return f"{name}_slice{slice_index}"


def _figure_bytes(fig: go.Figure, ext: str, include_plotlyjs: bool | str = True) -> bytes:
	"""Render a figure to the bytes of an ``ext`` file (html, or a kaleido image)."""
	if ext == "html":
		return fig.to_html(include_plotlyjs=include_plotlyjs).encode()
	return fig.to_image(format=ext)


# Child script for the tkinter dialog (Linux/Windows). Runs in its own process
# so tkinter can own the main thread (Dash callbacks run on worker threads). The
# dialog name (askdirectory / askopenfilename) is passed as argv[1].
_DIALOG_SCRIPT = r"""
import sys, tkinter, tkinter.filedialog

root = tkinter.Tk()
root.withdraw()
root.wm_attributes("-topmost", True)
root.lift()
root.focus_force()
root.update_idletasks()

picker = getattr(tkinter.filedialog, sys.argv[1])
sys.stdout.write(picker(parent=root) or "")
"""


def _macos_path_dialog(directory: bool) -> str | None:
	"""macOS path picker via AppleScript's built-in chooser.

	A CLI Python subprocess is a background process on macOS and cannot become
	the foreground app, so a Tk dialog would open hidden behind the browser.
	AppleScript's ``choose file``/``choose folder`` runs inside the osascript
	runtime (a real foreground app), so it reliably comes to the front, and it
	needs no Tk build or extra permissions.
	"""
	chooser = "choose folder" if directory else "choose file"
	prompt = "Select a folder" if directory else "Select a file"
	script = f'POSIX path of ({chooser} with prompt "{prompt}")'
	result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
	if result.returncode != 0:
		# Cancelling raises AppleScript error -128 ("User canceled"); that's the
		# normal no-selection path. Anything else is a real failure worth raising.
		if "-128" in result.stderr or "User canceled" in result.stderr:
			return None
		raise RuntimeError(result.stderr.strip() or "AppleScript file dialog failed")
	return result.stdout.strip() or None


def _native_path_dialog(directory: bool) -> str | None:
	"""Open a native OS dialog and return the chosen path, or None if cancelled.

	Server-side only, so this works while the app is served locally (server and
	user on the same machine). macOS uses AppleScript (see
	``_macos_path_dialog``); other platforms run a short tkinter script in a
	subprocess (tkinter must own the main thread, Dash callbacks do not).
	"""
	if sys.platform == "darwin":
		return _macos_path_dialog(directory)

	picker = "askdirectory" if directory else "askopenfilename"
	result = subprocess.run(
		[sys.executable, "-c", _DIALOG_SCRIPT, picker],
		capture_output=True,
		text=True,
	)
	if result.returncode != 0:
		# Most often: tkinter isn't available (Linux missing python3-tk, or a
		# pyenv/system Python built without Tk). Raise so the caller can surface
		# it as a toast instead of the click silently doing nothing.
		raise RuntimeError(
			f"native file dialog failed (is tkinter installed?)\n{result.stderr.strip()}"
		)
	return result.stdout.strip() or None


def _data_range(
	scores: ScoreStore | None, group: str | None, score: ScoreName
) -> tuple[float | None, float | None]:
	"""Min/max of a score's values across the selected group's records.

	Used to seed blank axis limits (e.g. ``density``) with the real data spread,
	mirroring ``autoRange`` in assets/render.js. Returns ``(None, None)`` when no
	data is loaded yet so the inputs simply stay empty.
	"""
	records = _records_for(scores, group)
	if isinstance(records, dict):  # side by side: one range across every group
		records = [row for group_records in records.values() for row in group_records]
	if not records:
		return None, None
	value_col = figure.SCORE_VALUE_COLUMN.get(score)
	nums = []
	for row in records:
		val = row.get(value_col)
		if val is None:
			continue
		try:
			num = float(val)
		except (TypeError, ValueError):
			continue
		if not math.isnan(num):
			nums.append(num)
	if not nums:
		return None, None
	lo, hi = min(nums), max(nums)
	if lo == hi:
		hi = lo + 1.0
	return round(lo, 3), round(hi, 3)


def _selected_flat(
	selected_ids: list[int] | None, static_color: str | None, use_flat: bool | None
) -> tuple[set[int], str | None]:
	"""Resolve the export gating from the live controls: the set of selected
	region ids and the flat color (``None`` when the flat toggle is off, so the
	colormap is used)."""
	selected = {int(i) for i in (selected_ids or [])}
	flat = (static_color or "#fa5252") if use_flat else None
	return selected, flat


def _browse_path(directory: bool) -> str | NoUpdate:
	"""Open the native picker for a Browse button, toasting on a real failure.

	Returns the chosen path, or ``no_update`` when the dialog was cancelled (no
	toast) or failed (an error toast is raised so the click isn't a silent no-op).
	"""
	try:
		path = _native_path_dialog(directory=directory)
	except Exception as exc:
		_notify(str(exc), "error", title="File dialog failed")
		return no_update
	return path or no_update


def register_callbacks(app: Dash) -> None:
	@app.callback(
		Output("score-data-dir", "value"),
		Input("browse-data-dir-btn", "n_clicks"),
		prevent_initial_call=True,
	)
	def browse_data_dir(n_clicks: int | None) -> str | NoUpdate:
		return _browse_path(directory=True)

	@app.callback(
		Output("metadata-path", "value"),
		Input("browse-metadata-btn", "n_clicks"),
		prevent_initial_call=True,
	)
	def browse_metadata(n_clicks: int | None) -> str | NoUpdate:
		return _browse_path(directory=False)

	@app.callback(
		Output("atlas-select", "data"),
		Output("atlas-select", "value"),
		Input("species-select", "value"),
		prevent_initial_call=True,
	)
	def update_atlas_options(species: str | None) -> tuple[list[SelectOption], str | None]:
		options = atlas_options(geobrain.list_available_atlases(), species)
		return options, pick_option(options, DEFAULT_ATLAS)

	@app.callback(
		Output("resolution-select", "data"),
		Output("resolution-select", "value"),
		Input("atlas-select", "value"),
		prevent_initial_call=True,
	)
	def update_resolution_options(atlas: str | None) -> tuple[list[SelectOption], str | None]:
		options = resolution_options(geobrain.list_available_atlases(), atlas)
		return options, pick_option(options, DEFAULT_ATLAS_NAME)

	@app.callback(
		Output("session-store", "data"),
		Output("step1-status", "children"),
		Output("build-geo-btn", "disabled"),
		Input("load-raw-btn", "n_clicks"),
		State("resolution-select", "value"),
		State("session-store", "data"),
		background=True,
		# The spinner runs for the whole load; a download swaps it for the
		# progress bar via the is-downloading class (see styles.css).
		progress=[
			Output("atlas-progress", "value"),
			Output("atlas-progress-label", "children"),
			Output("atlas-status", "className"),
		],
		progress_default=(0, "", ""),
		running=[
			(Output("load-raw-btn", "disabled"), True, False),
			(Output("step1-loader", "style"), {"display": "block"}, {"display": "none"}),
		],
		prevent_initial_call=True,
	)
	def load_raw(
		set_progress: SetProgress,
		n_clicks: int | None,
		atlas_name: str | None,
		old_session_id: str | None,
	) -> tuple[str | NoUpdate, Status | NoUpdate, bool | NoUpdate]:
		if not atlas_name:
			_notify("Pick an atlas and resolution first.", "warning")
			return no_update, no_update, no_update

		last_pct = None

		def _downloading(done: int, total: int) -> None:
			# One update per percent: big atlases come as thousands of chunk files.
			nonlocal last_pct
			pct = int(100 * done / total) if total else 0
			if pct != last_pct:
				last_pct = pct
				label = f"Downloading {atlas_name}: {done}/{total} files"
				set_progress((pct, label, "is-downloading"))

		try:
			session_id = cache.new_session()
			# BrainGlobe caches the atlas under ~/.brainglobe, so only the
			# first load of an atlas downloads anything.
			with download_progress(_downloading):
				atlas = geobrain.load_atlas(atlas_name)
				volume = atlas.annotation
			set_progress((0, "", ""))  # download (if any) is over: back to the spinner
			structure_df = atlas.structure_df
			voxel_size_um = atlas.voxel_size_um
			# Bregma offsets are curated for the Allen mouse CCF only; any other
			# atlas (even a mouse one, e.g. allen_cord) uses mm from its first slice.
			coord_species = atlas.species if atlas.name.startswith("allen_mouse") else "none"
			tissue_bounds = geobrain.labelled_slice_bounds(volume)
		except Exception as exc:  # download / disk / atlas errors
			_notify(f"Could not load atlas: {exc}", "error")
			return no_update, _status("Atlas load failed.", "red"), no_update
		# Each load starts a fresh session; drop the previous one's volume copy
		# instead of leaving it on disk until LRU eviction.
		cache.clear(old_session_id)
		cache.put(session_id, "volume", volume)
		# Stored separately so callbacks needing only the shape skip reading the volume.
		cache.put(session_id, "shape", volume.shape)
		cache.put(session_id, "structure_df", structure_df)
		# Per axis (AP, DV, LR): some atlases have anisotropic voxels.
		cache.put(session_id, "voxel_size_um", voxel_size_um)
		cache.put(session_id, "coord_species", coord_species)
		cache.put(session_id, "atlas_name", atlas.name)
		cache.put(session_id, "tissue_bounds", tissue_bounds)
		status = f"Loaded {atlas.name} - volume {volume.shape}."
		return session_id, _status(status, "green"), False

	@app.callback(
		Output("geo-start", "label"),
		Output("geo-end", "label"),
		Output("geo-range-hint", "children"),
		Output("geo-start", "value"),
		Output("geo-end", "value"),
		Output("geo-step", "value"),
		Input("session-store", "data"),
		Input("orientation-select", "value"),
		prevent_initial_call=True,
	)
	def update_slice_range_inputs(
		session_id: str | None, orientation: Orientation
	) -> tuple[str, str, str, float | NoUpdate, float | NoUpdate, float | NoUpdate]:
		shape = cache.get(session_id, "shape")
		species = cache.get(session_id, "coord_species", "none")
		if shape is None:
			return "Start (mm)", "End (mm)", "", no_update, no_update, no_update
		if geobrain.has_bregma(species):
			# Reset too: the previous values may be mm-from-edge of another atlas.
			hint = "Positions in mm relative to bregma."
			return "Start (mm)", "End (mm)", hint, *BREGMA_DEFAULT_RANGE

		axis = geobrain.slice_axis(orientation)
		res = cache.get(session_id, "voxel_size_um", (25.0, 25.0, 25.0))[axis]
		extent = geobrain.atlas_extent_mm(shape, orientation, res)
		lo, hi = cache.get(session_id, "tissue_bounds", ((0, shape[axis] - 1),) * 3)[axis]
		start, end = round(lo * res / 1000.0, 2), round(hi * res / 1000.0, 2)
		atlas_name = cache.get(session_id, "atlas_name", "This atlas")
		hint = (
			f"{atlas_name} has no bregma reference: positions are mm from the first "
			f"{orientation} slice (0 - {extent:.2f} mm); the brain spans "
			f"{start:.2f} - {end:.2f} mm."
		)
		# Always reset: this runs after loading an atlas or switching
		# orientation, and in both cases the previous mm referred to another
		# axis or atlas. Default to ~10 slices across the brain tissue.
		step = max(round((end - start) / 10, 2), res / 1000.0)
		return "Start (mm from edge)", "End (mm from edge)", hint, start, end, step

	@app.callback(
		Output("geometry-store", "data"),
		Output("slices-store", "data"),
		Output("slice-slider", "min"),
		Output("slice-slider", "max"),
		Output("slice-slider", "value"),
		Output("slice-slider", "marks"),
		Input("build-geo-btn", "n_clicks"),
		State("session-store", "data"),
		State("orientation-select", "value"),
		State("geo-start", "value"),
		State("geo-end", "value"),
		State("geo-step", "value"),
		State("outline-preset", "value"),
		background=True,
		progress=[Output("geo-progress", "value"), Output("geo-progress-label", "children")],
		running=[(Output("build-geo-btn", "disabled"), True, False)],
		prevent_initial_call=True,
	)
	def build_geo(
		set_progress: SetProgress,
		n_clicks: int | None,
		session_id: str | None,
		orientation: Orientation,
		start_mm: float | None,
		end_mm: float | None,
		step_mm: float | None,
		outline_preset: str,
	) -> tuple[dict[str, Any], list[dict[str, Any]], *SliderConfig] | tuple[NoUpdate, ...]:
		volume = cache.get(session_id, "volume")
		structure_df = cache.get(session_id, "structure_df")
		if session_id is None or volume is None or structure_df is None:
			set_progress((0, "Load raw data first (step 1)."))
			_notify("Load the atlas first (step 1).", "warning")
			return no_update, no_update, no_update, no_update, no_update, no_update

		voxel = cache.get(session_id, "voxel_size_um", (25.0, 25.0, 25.0))
		# Voxel size along the slicing axis: the only one that turns mm into
		# slice indices (and the only one there is for isotropic atlases).
		axis = geobrain.slice_axis(orientation)
		res = voxel[axis]
		species = cache.get(session_id, "coord_species", "none")
		step = float(step_mm) if step_mm else None
		try:
			if start_mm is None or end_mm is None:
				raise ValueError("enter a start and an end")
			if geobrain.has_bregma(species):
				indices = geobrain.range_mm_to_slice_indices(
					start_mm=float(start_mm),
					end_mm=float(end_mm),
					step_mm=step,
					orientation=orientation,
					resolution_um=res,
					species=species,
				)
			else:
				# No bregma for this species: mm are measured from the first slice.
				indices = geobrain.atlas_range_mm_to_slice_indices(
					start_mm=float(start_mm),
					end_mm=float(end_mm),
					volume_shape=volume.shape,
					step_mm=step,
					orientation=orientation,
					resolution_um=res,
				)
		except Exception as exc:
			set_progress((0, _status(f"Invalid slice range: {exc}", "red")))
			_notify(f"Invalid slice range: {exc}", "error")
			return no_update, no_update, no_update, no_update, no_update, no_update

		# Bregma mm can point past the atlas edge; keep only slices that exist.
		indices = [i for i in indices if 0 <= i < volume.shape[axis]]
		n = len(indices)
		if n == 0:
			set_progress((0, "That range produced no slices."))
			_notify("That start/end/step range produced no slices.", "warning")
			return no_update, no_update, no_update, no_update, no_update, no_update

		def _report(i: int, total: int, idx: int) -> None:
			set_progress((int(100 * i / total), f"Slice {i}/{total} (index {idx})"))

		try:
			geometry, slices = figure.build_slice_geometry(
				volume=volume,
				structure_df=structure_df,
				orientation=orientation,
				resolution_um=res,
				slice_indices=indices,
				**OUTLINE_PRESETS[outline_preset],
				progress=_report,
				species=species,
				voxel_size_um=voxel,
			)
		except Exception as exc:
			set_progress((0, _status(f"Could not build slices: {exc}", "red")))
			_notify(f"Could not build slices: {exc}", "error")
			return no_update, no_update, no_update, no_update, no_update, no_update

		cache.put(session_id, "geometry", geometry)

		smin, smax, sval, marks = _slider_config(slices)
		set_progress((100, _status(f"Built {n} slice(s).", "green")))
		return geometry, slices, smin, smax, sval, marks

	@app.callback(
		Output("scores-store", "data"),
		Input("process-data-btn", "n_clicks"),
		State("score-data-dir", "value"),
		State("score-sep", "value"),
		State("metadata-path", "value"),
		State("metadata-sep", "value"),
		State("animal-col", "value"),
		State("group-col", "value"),
		State("rel-ref-select", "value"),
		State("ref-group", "value"),
		background=True,
		progress=[Output("score-progress", "value"), Output("score-progress-label", "children")],
		running=[(Output("process-data-btn", "disabled"), True, False)],
		prevent_initial_call=True,
	)
	def process_data(
		set_progress: SetProgress,
		n_clicks: int | None,
		data_dir: str | None,
		sep: str | None,
		metadata_path: str | None,
		metadata_sep: str | None,
		animal_col: str | None,
		group_col: str | None,
		rel_ref: str | None,
		ref_group: str | None,
	) -> ScoreStore | NoUpdate:
		if not data_dir or not os.path.isdir(data_dir):
			set_progress((0, "Provide a valid QUINT data folder."))
			_notify("Provide a valid QUINT data folder.", "warning")
			return no_update

		files = glob.glob(os.path.join(data_dir, "*_RefAtlasRegions.csv"))
		if not files:
			set_progress((0, "No *_RefAtlasRegions.csv files in that folder."))
			_notify("No *_RefAtlasRegions.csv files in that folder.", "warning")
			return no_update
		use_sep = _resolve_sep(sep, data_dir)
		set_progress((15, f"Loading {len(files)} QUINT file(s) (sep={use_sep!r})…"))

		try:
			result = geobrain.score_table(
				data_dir=data_dir,
				scores=["rel_abundance", "frequency", "density"],
				sep=use_sep,
				metadata_path=metadata_path or None,
				metadata_sep=metadata_sep or None,
				animal_col=animal_col or "animal",
				group_col=_parse_cols(group_col),
				**REL_REFERENCES[rel_ref or "within"],
				reference_group=_parse_cols(ref_group),
			)
		except Exception as exc:  # surface a clean message instead of a traceback
			set_progress((0, _status(f"Could not compute scores: {exc}", "red")))
			_notify(f"Could not compute scores: {exc}", "error")
			return no_update

		set_progress((80, "Assembling score tables…"))
		store = _scores_to_store(result)
		set_progress((100, _status(f"Computed scores for {len(store)} group(s).", "green")))
		return store

	@app.callback(
		Output("process-data-btn", "disabled"),
		Input("slices-store", "data"),
		Input("score-data-dir", "value"),
		Input("metadata-path", "value"),
	)
	def toggle_process_btn(
		slices: list[dict[str, Any]] | None, data_dir: str | None, metadata_path: str | None
	) -> bool:
		"""Enable 'Compute scores' only once slices exist, a valid data folder is
		given, and the (required) metadata CSV exists.

		The data-folder and metadata inputs are debounced (see layout), so this
		fires after the user stops typing rather than on every keystroke.
		"""
		geojson_ready = bool(slices)
		data_dir = str(data_dir).strip() if data_dir else ""
		metadata_path = str(metadata_path).strip() if metadata_path else ""
		dir_ready = bool(data_dir) and os.path.isdir(data_dir)
		metadata_ready = bool(metadata_path) and os.path.isfile(metadata_path)
		return not (geojson_ready and dir_ready and metadata_ready)

	@app.callback(
		Output("save-geo-btn", "disabled"),
		Input("slices-store", "data"),
	)
	def toggle_save_geo(slices: list[dict[str, Any]] | None) -> bool:
		"""Enable the GeoJSON 'Save' button only once geometry exists."""
		return not bool(slices)

	@app.callback(
		Output("save-scores-btn", "disabled"),
		Input("scores-store", "data"),
	)
	def toggle_save_scores(scores: ScoreStore | None) -> bool:
		"""Enable the scores 'Save' button only once scores have been computed."""
		return not bool(scores)

	@app.callback(
		Output("download-geojson", "data"),
		Input("save-geo-btn", "n_clicks"),
		State("geometry-store", "data"),
		State("slices-store", "data"),
		prevent_initial_call=True,
	)
	def download_geojson(
		n_clicks: int | None, geometry: dict[str, Any] | None, slices: list[dict[str, Any]] | None
	) -> dict[str, object] | NoUpdate:
		"""Serialize the current geometry to GeoJSON and stream it as a download.

		Returning a ``dcc.Download`` payload triggers the browser's file download,
		so the user picks the save location via the browser's save dialog.
		"""
		if not geometry or not geometry.get("by_slice"):
			return no_update
		gj = _payload_to_geojson(geometry, slices)
		return dcc.send_string(json.dumps(gj, indent=2), "brain_slices.geojson")

	@app.callback(
		Output("download-scores", "data"),
		Input("save-scores-btn", "n_clicks"),
		State("scores-store", "data"),
		prevent_initial_call=True,
	)
	def download_scores(
		n_clicks: int | None, scores: ScoreStore | None
	) -> dict[str, object] | NoUpdate:
		"""Serialize the computed scores to CSV and stream them as a download.

		Multiple groups are concatenated into one file with a ``group_label``
		column; a single ungrouped table is written as-is. The derived
		``"All (mean)"`` entry is not persisted - it is recomputed on load.
		"""
		if not scores:
			return no_update
		groups = {k: v for k, v in scores.items() if k != COMBINED_GROUP_LABEL}
		frames = []
		for group, records in groups.items():
			df = pd.DataFrame(records)
			if len(groups) > 1:
				df.insert(0, "group_label", group)
			frames.append(df)
		out = pd.concat(frames, ignore_index=True)
		return dcc.send_data_frame(out.to_csv, "region_scores.csv", index=False)

	@app.callback(
		Output("geometry-store", "data", allow_duplicate=True),
		Output("slices-store", "data", allow_duplicate=True),
		Output("slice-slider", "min", allow_duplicate=True),
		Output("slice-slider", "max", allow_duplicate=True),
		Output("slice-slider", "value", allow_duplicate=True),
		Output("slice-slider", "marks", allow_duplicate=True),
		Output("load-cached-status", "children"),
		Output("session-store", "data", allow_duplicate=True),
		Input("upload-geojson", "contents"),
		State("upload-geojson", "filename"),
		State("session-store", "data"),
		prevent_initial_call=True,
	)
	def load_cached_geojson(
		contents: str | None, filename: str | None, session_id: str | None
	) -> tuple[object, ...]:
		if not contents:
			return (no_update,) * 6 + ("Choose a GeoJSON file to load.", no_update)
		try:
			gj = figure.SliceGeoJSON.model_validate_json(_decode_upload(contents))
			geometry, slices = figure.geojson_to_payload(gj)
		except Exception as exc:
			if isinstance(exc, ValidationError):  # name the first bad field, not a wall of text
				err = exc.errors()[0]
				exc = f"{'.'.join(map(str, err['loc'])) or 'file'}: {err['msg']}"
			_notify(f"Could not read GeoJSON: {exc}", "error")
			return (no_update,) * 6 + (_status(f"Could not read GeoJSON: {exc}", "red"), no_update)
		if not session_id:
			session_id = cache.new_session()
		if not slices:
			_notify("No slices found in that GeoJSON.", "warning")
			return (no_update,) * 6 + ("No slices found in that GeoJSON.", no_update)
		cache.put(session_id, "geometry", geometry)
		smin, smax, sval, marks = _slider_config(slices)
		return (
			geometry,
			slices,
			smin,
			smax,
			sval,
			marks,
			_status(f"Loaded {len(slices)} slice(s).", "green"),
			session_id,
		)

	@app.callback(
		Output("scores-store", "data", allow_duplicate=True),
		Output("load-cached-status", "children", allow_duplicate=True),
		Input("upload-scores", "contents"),
		State("upload-scores", "filename"),
		prevent_initial_call=True,
	)
	def load_cached_scores(
		contents: str | None, filename: str | None
	) -> tuple[ScoreStore | NoUpdate, Status]:
		if not contents:
			return no_update, "Choose a scores CSV to load."
		try:
			df = pd.read_csv(io.BytesIO(_decode_upload(contents)))
			score_cols = set(figure.SCORE_VALUE_COLUMN.values())
			if "Region ID" not in df.columns or score_cols.isdisjoint(df.columns):
				raise ValueError(
					f"expected a 'Region ID' column and at least one of {sorted(score_cols)}"
				)
		except Exception as exc:
			_notify(f"Could not read scores CSV: {exc}", "error")
			return no_update, _status(f"Could not read scores CSV: {exc}", "red")
		store = _scores_to_store(df)
		n_groups = sum(1 for k in store if k != COMBINED_GROUP_LABEL)
		return store, _status(f"Loaded scores: {len(df)} rows, {n_groups} group(s).", "green")

	@app.callback(
		Output("group-select", "data"),
		Output("group-select", "value"),
		Input("scores-store", "data"),
		prevent_initial_call=True,
	)
	def populate_groups(scores: ScoreStore | None) -> tuple[list[SelectOption], str | None]:
		if not scores:
			return [], None
		keys = list(scores.keys())
		if COMBINED_GROUP_LABEL in scores:  # i.e. more than one group to compare
			keys.append(SIDE_BY_SIDE_LABEL)
		options = [{"label": k, "value": k} for k in keys]
		default = COMBINED_GROUP_LABEL if COMBINED_GROUP_LABEL in scores else keys[0]
		return options, default

	@app.callback(
		Output("zmin-input", "value"),
		Output("zmax-input", "value"),
		Input("score-select", "value"),
		State("scores-store", "data"),
		State("group-select", "value"),
		prevent_initial_call=True,
	)
	def default_limits(
		score: ScoreName, scores: ScoreStore | None, group: str | None
	) -> tuple[float | None, float | None]:
		"""Seed the axis limits when the score changes.

		Scores with a fixed default range use it; scores without one (density)
		get the actual min/max of the loaded data so the inputs reflect real
		values. This keeps the export — which reads these inputs — colored like
		the live view instead of flattening to the colormap midpoint.
		"""
		zmin, zmax = figure.SCORE_DEFAULT_RANGE.get(score, (None, None))
		if zmin is None or zmax is None:
			lo, hi = _data_range(scores, group, score)
			zmin = lo if zmin is None else zmin
			zmax = hi if zmax is None else zmax
		return zmin, zmax

	@app.callback(
		Output("colorscale-stops-store", "data"),
		Input("colorscale-select", "value"),
	)
	def resolve_stops(name: str | None) -> list[list[Any]]:
		return figure.resolve_colorscale(name)

	@app.callback(
		Output("static-color", "disabled"),
		Input("static-color-toggle", "checked"),
	)
	def toggle_static_color_enabled(use_flat: bool | None) -> bool:
		"""Disable the flat-color picker when flat coloring is switched off."""
		return not use_flat

	@app.callback(
		Output("session-store", "data", allow_duplicate=True),
		Output("geometry-store", "data", allow_duplicate=True),
		Output("scores-store", "data", allow_duplicate=True),
		Output("slices-store", "data", allow_duplicate=True),
		Output("load-cached-status", "children", allow_duplicate=True),
		Output("build-geo-btn", "disabled", allow_duplicate=True),
		Output("save-geo-btn", "disabled", allow_duplicate=True),
		Output("process-data-btn", "disabled", allow_duplicate=True),
		Output("save-scores-btn", "disabled", allow_duplicate=True),
		Output("geo-progress", "value", allow_duplicate=True),
		Output("geo-progress-label", "children", allow_duplicate=True),
		Output("score-progress", "value", allow_duplicate=True),
		Output("score-progress-label", "children", allow_duplicate=True),
		Output("export-progress", "value", allow_duplicate=True),
		Output("export-progress-label", "children", allow_duplicate=True),
		Output("export-status", "children", allow_duplicate=True),
		Output("step1-status", "children", allow_duplicate=True),
		Output("score-data-dir", "value", allow_duplicate=True),
		Output("score-sep", "value", allow_duplicate=True),
		Output("metadata-path", "value", allow_duplicate=True),
		Output("metadata-sep", "value", allow_duplicate=True),
		Output("animal-col", "value", allow_duplicate=True),
		Output("group-col", "value", allow_duplicate=True),
		Output("ref-group", "value", allow_duplicate=True),
		Output("export-name", "value", allow_duplicate=True),
		Output("selected-rids-store", "data", allow_duplicate=True),
		Input("clear-cache-btn", "n_clicks"),
		State("session-store", "data"),
		prevent_initial_call=True,
	)
	def clear_cache(n_clicks: int | None, session_id: str | None) -> tuple[object, ...]:
		"""Drop the session's cached data from disk and reset the in-browser stores,
		buttons, progress bars, and text inputs so the app returns to a clean slate."""
		cache.clear(session_id)
		_notify("Cache cleared.", "info")
		return (
			None,  # session-store
			None,  # geometry-store
			None,  # scores-store
			None,  # slices-store
			"Cache cleared.",  # load-cached-status
			True,  # build-geo-btn disabled
			True,  # save-geo-btn disabled
			True,  # process-data-btn disabled
			True,  # save-scores-btn disabled
			0,  # geo-progress
			"",  # geo-progress-label
			0,  # score-progress
			"",  # score-progress-label
			0,  # export-progress
			"",  # export-progress-label
			"",  # export-status
			"",  # step1-status
			"",  # score-data-dir
			"auto",  # score-sep
			"",  # metadata-path
			";",  # metadata-sep
			"animal",  # animal-col
			"group",  # group-col
			"",  # ref-group
			"brain_slice",  # export-name
			[],  # selected-rids-store
		)

	@app.callback(
		Output("mantine-provider", "forceColorScheme"),
		Input("color-scheme-toggle", "checked"),
	)
	def set_color_scheme(dark: bool | None) -> str:
		"""Switch the whole app between light and dark Mantine schemes."""
		return "dark" if dark else "light"

	@app.callback(
		Output("atlas-name-store", "data"),
		Input("session-store", "data"),
	)
	def atlas_name(session_id: str | None) -> str | None:
		"""Name of the session's loaded atlas for the pipeline status (None when the
		session has no atlas, e.g. it was started from a saved GeoJSON)."""
		return cache.get(session_id, "atlas_name")

	@app.callback(
		Output("export-status", "children"),
		Output("download-slice", "data"),
		Input("export-btn", "n_clicks"),
		State("session-store", "data"),
		State("scores-store", "data"),
		State("slices-store", "data"),
		State("slice-slider", "value"),
		State("score-select", "value"),
		State("group-select", "value"),
		State("colorscale-select", "value"),
		State("zmin-input", "value"),
		State("zmax-input", "value"),
		State("export-name", "value"),
		State("export-format", "value"),
		State("selected-rids-store", "data"),
		State("static-color", "value"),
		State("static-color-toggle", "checked"),
		prevent_initial_call=True,
	)
	def export_slice(
		n_clicks: int | None,
		session_id: str | None,
		scores: ScoreStore | None,
		slices: list[dict[str, Any]] | None,
		slider_val: int,
		score: ScoreName,
		group: str | None,
		colorscale: str,
		zmin: float | None,
		zmax: float | None,
		name: str | None,
		fmt: str | None,
		selected_ids: list[int] | None,
		static_color: str | None,
		use_flat: bool | None,
	) -> tuple[Status, dict[str, object] | NoUpdate]:
		geometry = cache.get(session_id, "geometry")
		if geometry is None:
			_notify("Build or load slices first.", "warning")
			return "No geometry in memory - build or load slices first.", no_update
		if not slices:
			_notify("Nothing to export yet.", "warning")
			return "Nothing to export yet.", no_update

		records = _records_for(scores, group)
		slice_index = int(slices[int(slider_val)]["slice_index"])
		title = f"{score} - slice {slice_index}" if scores else None

		# Match the live view: the row selection narrows coloring and the flat
		# color carries over. The table's text filter is browse-only.
		selected, flat = _selected_flat(selected_ids, static_color, use_flat)

		try:
			fig = figure.build_export_figure(
				geometry_payload=geometry,
				score_records=records,
				slice_index=slice_index,
				score=score,
				colorscale=colorscale,
				zmin=zmin,
				zmax=zmax,
				title=title,
				selected_rids=selected,
				flat_color=flat,
			)
			ext = fmt or "svg"
			fname = f"{name or 'brain_slice'}.{ext}"
			download = dcc.send_bytes(_figure_bytes(fig, ext), fname)
		except Exception as exc:  # missing kaleido, etc.
			_notify(f"Export failed: {exc}", "error")
			return _status(f"Export failed: {exc}", "red"), no_update
		_notify(f"Downloading {fname}", "success")
		return _status(f"✓ Downloading {fname}", "green"), download

	@app.callback(
		Output("export-status", "children", allow_duplicate=True),
		Output("download-pub", "data"),
		Input("export-pub-btn", "n_clicks"),
		State("session-store", "data"),
		State("scores-store", "data"),
		State("slices-store", "data"),
		State("score-select", "value"),
		State("colorscale-select", "value"),
		State("zmin-input", "value"),
		State("zmax-input", "value"),
		State("export-name", "value"),
		State("export-format", "value"),
		State("selected-rids-store", "data"),
		State("static-color", "value"),
		State("static-color-toggle", "checked"),
		State("pub-from", "value"),
		State("pub-to", "value"),
		background=True,  # rendering can take a minute; keep the page responsive
		running=[
			(Output("export-pub-btn", "loading"), True, False),
			(Output("export-progress", "value"), 100, 0),
			(Output("export-progress", "animated"), True, False),
			(
				Output("export-progress-label", "children"),
				"Rendering grid, this can take a minute...",
				"",
			),
		],
		prevent_initial_call=True,
	)
	def export_publication(
		n_clicks: int | None,
		session_id: str | None,
		scores: ScoreStore | None,
		slices: list[dict[str, Any]] | None,
		score: ScoreName,
		colorscale: str,
		zmin: float | None,
		zmax: float | None,
		name: str | None,
		fmt: str | None,
		selected_ids: list[int] | None,
		static_color: str | None,
		use_flat: bool | None,
		lo: float | None,
		hi: float | None,
	) -> tuple[Status, dict[str, object] | NoUpdate]:
		geometry = cache.get(session_id, "geometry")
		if geometry is None or not slices:
			_notify("Build or load slices first.", "warning")
			return "No geometry in memory - build or load slices first.", no_update
		if lo is None or hi is None:
			_notify("Enter a From and To value for the grid.", "warning")
			return "Enter a From and To value.", no_update
		lo, hi = sorted((lo, hi))
		# Same rule as the figure's axis: coordinates when every slice has one.
		use_coords = all(m.get("coordinate_mm") is not None for m in slices)
		key = "coordinate_mm" if use_coords else "slice_index"
		chosen = [m for m in slices if lo <= m[key] <= hi]
		if not chosen:
			_notify("No slices fall in that range.", "warning")
			return "No slices fall in that range.", no_update

		groups = {g: r for g, r in (scores or {}).items() if g != COMBINED_GROUP_LABEL}
		selected, flat = _selected_flat(selected_ids, static_color, use_flat)
		try:
			fig = figure.build_publication_figure(
				geometry,
				groups,
				chosen,
				score,
				colorscale,
				zmin,
				zmax,
				selected_rids=selected,
				flat_color=flat,
			)
			ext = fmt or "svg"
			fname = f"{name or 'brain_slice'}_grid.{ext}"
			download = dcc.send_bytes(_figure_bytes(fig, ext), fname)
		except Exception as exc:  # missing kaleido, etc.
			_notify(f"Export failed: {exc}", "error")
			return _status(f"Export failed: {exc}", "red"), no_update
		_notify(f"Downloading {fname}", "success")
		return _status(f"✓ Downloading {fname}", "green"), download

	@app.callback(
		Output("export-status", "children", allow_duplicate=True),
		Output("download-all", "data"),
		Input("export-all-btn", "n_clicks"),
		State("session-store", "data"),
		State("scores-store", "data"),
		State("slices-store", "data"),
		State("score-select", "value"),
		State("group-select", "value"),
		State("colorscale-select", "value"),
		State("zmin-input", "value"),
		State("zmax-input", "value"),
		State("export-name", "value"),
		State("export-format", "value"),
		State("selected-rids-store", "data"),
		State("static-color", "value"),
		State("static-color-toggle", "checked"),
		background=True,
		progress=[Output("export-progress", "value"), Output("export-progress-label", "children")],
		running=[
			(Output("export-all-btn", "disabled"), True, False),
			(Output("export-btn", "disabled"), True, False),
		],
		prevent_initial_call=True,
	)
	def export_all_slices(
		set_progress: SetProgress,
		n_clicks: int | None,
		session_id: str | None,
		scores: ScoreStore | None,
		slices: list[dict[str, Any]] | None,
		score: ScoreName,
		group: str | None,
		colorscale: str,
		zmin: float | None,
		zmax: float | None,
		name: str | None,
		fmt: str | None,
		selected_ids: list[int] | None,
		static_color: str | None,
		use_flat: bool | None,
	) -> tuple[Status, dict[str, object] | NoUpdate]:
		geometry = cache.get(session_id, "geometry")
		if geometry is None:
			_notify("Build or load slices first.", "warning")
			return "No geometry in memory - build or load slices first.", no_update
		if not slices:
			_notify("Nothing to export yet.", "warning")
			return "Nothing to export yet.", no_update

		records = _records_for(scores, group)
		orientation = geometry.get("orientation")

		# Match the live view: the row selection narrows coloring and the flat
		# color carries over, applied across all slices. The text filter is
		# browse-only, so it does not affect the exported coloring.
		selected, flat = _selected_flat(selected_ids, static_color, use_flat)

		n = len(slices)
		ext = fmt or "svg"
		buf = io.BytesIO()
		try:
			with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
				for i, meta in enumerate(slices, start=1):
					slice_index = int(meta["slice_index"])
					set_progress((int(i / n * 100), f"Exporting slice {i}/{n}…"))
					fig = figure.build_export_figure(
						geometry_payload=geometry,
						score_records=records,
						slice_index=slice_index,
						score=score,
						colorscale=colorscale,
						zmin=zmin,
						zmax=zmax,
						title=f"{score} - slice {slice_index}" if scores else None,
						selected_rids=selected,
						flat_color=flat,
					)
					filename = _slice_filename(
						name or "brain_slice", orientation, meta.get("coordinate_mm"), slice_index
					)
					# Embedded plotly.js is ~5 MB per file; the zip would not fit in a browser download.
					zf.writestr(
						f"{filename}.{ext}", _figure_bytes(fig, ext, include_plotlyjs="cdn")
					)
		except Exception as exc:  # missing kaleido, etc.
			set_progress((0, _status(f"Export failed: {exc}", "red")))
			_notify(f"Export failed: {exc}", "error")
			return _status(f"Export failed: {exc}", "red"), no_update

		set_progress((100, ""))
		fname = f"{name or 'brain_slice'}_slices.zip"
		_notify(f"Downloading {n} slice(s) as {fname}", "success")
		return (
			_status(f"✓ Downloading {n} slice(s) as {fname}", "green"),
			dcc.send_bytes(buf.getvalue(), fname),
		)

	# Clear the last result (and its checkmark) the moment a new export starts.
	app.clientside_callback(
		ClientsideFunction(namespace="geobrain", function_name="clearStatus"),
		Output("export-status", "children", allow_duplicate=True),
		Input("export-btn", "n_clicks"),
		Input("export-pub-btn", "n_clicks"),
		Input("export-all-btn", "n_clicks"),
		prevent_initial_call=True,
	)

	app.clientside_callback(
		ClientsideFunction(namespace="geobrain", function_name="render"),
		Output("brain-graph", "figure"),
		Input("slice-slider", "value"),
		Input("score-select", "value"),
		Input("group-select", "value"),
		Input("colorscale-stops-store", "data"),
		Input("zmin-input", "value"),
		Input("zmax-input", "value"),
		Input("geometry-store", "data"),
		Input("scores-store", "data"),
		Input("slices-store", "data"),
		Input("color-scheme-toggle", "checked"),
		Input("selected-rids-store", "data"),
		Input("static-color", "value"),
		Input("static-color-toggle", "checked"),
		Input("score-columns-store", "data"),
	)

	app.clientside_callback(
		ClientsideFunction(namespace="geobrain", function_name="table"),
		Output("results-table", "children"),
		Input("slice-slider", "value"),
		Input("score-select", "value"),
		Input("group-select", "value"),
		Input("geometry-store", "data"),
		Input("scores-store", "data"),
		Input("slices-store", "data"),
		Input("score-columns-store", "data"),
		Input("colorscale-stops-store", "data"),
		Input("zmin-input", "value"),
		Input("zmax-input", "value"),
		Input("selected-rids-store", "data"),
		Input("static-color", "value"),
		Input("static-color-toggle", "checked"),
		Input("region-filter", "value"),
	)

	app.clientside_callback(
		"(ref) => ref !== 'group'",
		Output("ref-group", "disabled"),
		Input("rel-ref-select", "value"),
	)

	app.clientside_callback(
		ClientsideFunction(namespace="geobrain", function_name="clearSelection"),
		Output("selected-rids-store", "data"),
		Input("deselect-all-btn", "n_clicks"),
		prevent_initial_call=True,
	)

	app.clientside_callback(
		ClientsideFunction(namespace="geobrain", function_name="sliceLabel"),
		Output("slice-label", "children"),
		Input("slice-slider", "value"),
		Input("slices-store", "data"),
	)

	app.clientside_callback(
		ClientsideFunction(namespace="geobrain", function_name="stepSlice"),
		Output("slice-slider", "value", allow_duplicate=True),
		Input("slice-prev-btn", "n_clicks"),
		Input("slice-next-btn", "n_clicks"),
		State("slice-slider", "value"),
		State("slice-slider", "min"),
		State("slice-slider", "max"),
		prevent_initial_call=True,
	)

	# Shell chrome: all clientside, so opening a modal or reading the pipeline
	# status never waits on the server.
	app.clientside_callback(
		ClientsideFunction(namespace="geobrain", function_name="openSetup"),
		Output("setup-modal", "opened"),
		Output("setup-tabs", "value"),
		Input("chip-atlas", "n_clicks"),
		Input("chip-slices", "n_clicks"),
		Input("chip-scores", "n_clicks"),
		Input("chip-export", "n_clicks"),
		Input("empty-setup-btn", "n_clicks"),
		prevent_initial_call=True,
	)

	app.clientside_callback(
		ClientsideFunction(namespace="geobrain", function_name="pipeline"),
		Output("app-root", "className"),
		Output("chip-atlas-value", "children"),
		Output("chip-slices-value", "children"),
		Output("chip-scores-value", "children"),
		Output("chip-export-value", "children"),
		Output("nav-atlas-value", "children"),
		Output("nav-slices-value", "children"),
		Output("nav-scores-value", "children"),
		Output("nav-export-value", "children"),
		Input("atlas-name-store", "data"),
		Input("slices-store", "data"),
		Input("geometry-store", "data"),
		Input("scores-store", "data"),
		Input("export-status", "children"),
	)

	app.clientside_callback(
		ClientsideFunction(namespace="geobrain", function_name="legend"),
		Output("legend-bar", "style"),
		Input("colorscale-stops-store", "data"),
	)

	app.clientside_callback(
		ClientsideFunction(namespace="geobrain", function_name="togglePanel"),
		Output("regions-panel", "className"),
		Input("regions-toggle-btn", "n_clicks"),
		prevent_initial_call=True,
	)
