from typing import Any, TypedDict

import dash_mantine_components as dmc
import pandas as pd
import plotly.express as px
from dash import dcc, html
from dash.development.base_component import Component

from geobrain.app.figure import SCORE_VALUE_COLUMN
from geobrain.brainglobe_atlas import list_available_atlases
from geobrain.colormaps import CUSTOM_COLORSCALES
from geobrain.types import PolygonMode, ReferenceMode, RelAbundanceMethod


class OutlinePreset(TypedDict):
	"""``mask_to_polygon`` options for one slice-outline preset."""

	polygon_mode: PolygonMode
	min_area_px: float
	simplify_px: float
	smooth_sigma: float


class RelReference(TypedDict):
	"""``score_table`` options for one relative-abundance reference."""

	rel_abundance_method: RelAbundanceMethod
	reference_mode: ReferenceMode


DEFAULT_SPECIES = "mouse"
DEFAULT_ATLAS = "allen_mouse"
DEFAULT_ATLAS_NAME = "allen_mouse_25um"
# Start, end, step (mm relative to bregma) for atlases with a bregma reference.
BREGMA_DEFAULT_RANGE = (-3.0, 3.0, 0.5)
ORIENTATIONS = [
	{"label": "Coronal", "value": "coronal"},
	{"label": "Sagittal", "value": "sagittal"},
	{"label": "Horizontal", "value": "horizontal"},
]
# Slice-outline presets -> mask_to_polygon kwargs. Fast/Smooth are the old
# raster/contour defaults; shortcut: Detailed values are untuned, check on a real atlas.
OUTLINE_PRESETS: dict[str, OutlinePreset] = {
	"fast": {"polygon_mode": "raster", "min_area_px": 5.0, "simplify_px": 0.8, "smooth_sigma": 1.0},
	"smooth": {
		"polygon_mode": "contour",
		"min_area_px": 5.0,
		"simplify_px": 0.8,
		"smooth_sigma": 1.0,
	},
	"detailed": {
		"polygon_mode": "contour",
		"min_area_px": 2.0,
		"simplify_px": 0.3,
		"smooth_sigma": 0.5,
	},
}
OUTLINE_OPTIONS = [{"label": k.capitalize(), "value": k} for k in OUTLINE_PRESETS]
SCORES = [
	{"label": "Rel. abundance", "value": "rel_abundance"},
	{"label": "Frequency", "value": "frequency"},
	{"label": "Density", "value": "density"},
]
COLORSCALES = [{"label": name, "value": name} for name in CUSTOM_COLORSCALES] + [
	{"label": name, "value": name}
	for name in dir(px.colors.sequential)
	if not name.startswith("_") and isinstance(getattr(px.colors.sequential, name), list)
]
# Rel. abundance reference -> score_table kwargs; the group itself comes from ref-group.
REL_REFERENCES: dict[str, RelReference] = {
	"within": {"rel_abundance_method": "within", "reference_mode": "pooled"},
	"pooled": {"rel_abundance_method": "reference", "reference_mode": "pooled"},
	"group": {"rel_abundance_method": "reference", "reference_mode": "group"},
}
REL_REFERENCE_OPTIONS = [
	{"label": "Within", "value": "within"},
	{"label": "All animals", "value": "pooled"},
	{"label": "One group", "value": "group"},
]
EXPORT_FORMATS = [{"label": f.upper(), "value": f} for f in ("svg", "png", "pdf", "html")]

# Pipeline steps: (key, title, value shown until the step can run). The key ties
# together a top-bar chip, a setup-modal tab and the `has-<key>` class that
# render.js `pipeline` puts on #app-root (styles.css turns the dots into checks).
PIPELINE = [
	("atlas", "Atlas", "Not loaded"),
	("slices", "Slices", "Not built"),
	("scores", "Scores", "Not computed"),
	("export", "Export", "Nothing to export"),
]

# Palette anchored on the logo: its violet is the primary color, and the dark and
# gray ramps are tinted towards it so surfaces and borders sit with the mark.
# In Mantine's dark scheme dark[7] is the body, [6] inputs, [4] borders, [2] dimmed text.
THEME = {
	"primaryColor": "brand",
	"primaryShade": 6,
	"black": "#17163a",
	"defaultRadius": "md",
	"fontFamily": "Inter, system-ui, sans-serif",
	"colors": {
		"brand": [
			"#f1efff",
			"#e0dcff",
			"#c0b8ff",
			"#b0a5ff",
			"#8f80fa",
			"#7868f5",
			"#6554f0",
			"#5646db",
			"#4638b8",
			"#372c94",
		],
		"dark": [
			"#edecfa",
			"#cfcee6",
			"#b1b0d2",
			"#9492be",
			"#34345c",
			"#2d2d52",
			"#262649",
			"#1b1b38",
			"#14142b",
			"#0d0d1f",
		],
		"gray": [
			"#f6f6fc",
			"#f0effa",
			"#e6e5f3",
			"#d6d5ea",
			"#c9c8e0",
			"#a9a8c6",
			"#65648a",
			"#4a4970",
			"#2e2d55",
			"#17163a",
		],
	},
}


type SelectOption = dict[str, str]


def pick_option(options: list[SelectOption], preferred: str) -> str | None:
	"""``preferred`` if it is one of the select ``options``, else the first one."""
	values = [o["value"] for o in options]
	if preferred in values:
		return preferred
	return values[0] if values else None


def species_options(catalog: pd.DataFrame) -> list[SelectOption]:
	"""Select options for each species in the BrainGlobe atlas catalog."""
	return [{"label": sp.capitalize(), "value": sp} for sp in sorted(catalog["species"].unique())]


def atlas_options(catalog: pd.DataFrame, species: str | None) -> list[SelectOption]:
	"""Select options for the atlases (name without resolution) of one species."""
	atlases = catalog.loc[catalog["species"] == species, "atlas"].unique()
	return [{"label": a, "value": a} for a in sorted(atlases)]


def resolution_options(catalog: pd.DataFrame, atlas: str | None) -> list[SelectOption]:
	"""Select options for one atlas's resolutions; values are full atlas names."""
	rows = catalog[catalog["atlas"] == atlas]
	return [
		{
			"label": f"{row.resolution_um:g} µm" + (" (downloaded)" if row.downloaded else ""),
			"value": row.name,
		}
		for row in rows.itertuples(index=False)
	]


def _dot(step: int) -> html.Span:
	"""Numbered step marker; becomes a check once its step is done (styles.css)."""
	return html.Span(str(step), className="gb-dot")


def _browse_field(
	input_id: str,
	button_id: str,
	label: str,
	**input_kwargs: Any,  # noqa: ANN401 - forwarded verbatim to dmc.TextInput
) -> dmc.Flex:
	"""Path text input with its native-dialog Browse button."""
	return dmc.Flex(
		[
			dmc.TextInput(id=input_id, label=label, style={"flex": 1}, **input_kwargs),
			dmc.Button("Browse", id=button_id, variant="default"),
		],
		gap="xs",
		align="flex-end",
		style={"flex": 1},
	)


# setup modal: the four pipeline steps
def _step(
	title: str,
	blurb: str,
	body: list[Component],
	status: Component | list[Component],
	actions: list[Component],
) -> html.Div:
	"""One setup step: its form on top, status/progress and actions pinned below."""
	return html.Div(
		[
			html.Div(
				[
					html.Div(
						[
							dmc.Text(title, fw=600, size="lg"),
							dmc.Text(blurb, size="sm", c="dimmed"),
						]
					),
					*body,
				],
				className="gb-step-body",
			),
			html.Div(
				[html.Div(status, className="gb-step-status"), dmc.Group(actions, gap="xs")],
				className="gb-step-foot",
			),
		],
		className="gb-step",
	)


def _dropzone(upload_id: str, accept: str, title: str) -> dcc.Upload:
	return dcc.Upload(
		id=upload_id,
		accept=accept,
		multiple=False,
		className="gb-drop",
		children=[
			dmc.Text(title, fw=600, size="sm"),
			dmc.Text(f"Drop a file or click to browse ({accept})", size="xs", c="dimmed"),
		],
	)


def _step_atlas() -> html.Div:
	catalog = list_available_atlases()
	species_opts = species_options(catalog)
	species = pick_option(species_opts, DEFAULT_SPECIES)
	atlas_opts = atlas_options(catalog, species)
	atlas = pick_option(atlas_opts, DEFAULT_ATLAS)
	res_opts = resolution_options(catalog, atlas)
	return _step(
		"Atlas",
		"Choose a BrainGlobe atlas, or reopen files saved from an earlier session.",
		[
			dmc.Tabs(
				[
					dmc.TabsList(
						[
							dmc.TabsTab("BrainGlobe atlas", value="atlas"),
							dmc.TabsTab("Saved files", value="processed"),
						]
					),
					dmc.TabsPanel(
						dmc.SimpleGrid(
							[
								dmc.Select(
									id="species-select",
									label="Species",
									data=species_opts,
									value=species,
									searchable=True,
									allowDeselect=False,
								),
								dmc.Select(
									id="atlas-select",
									label="Atlas",
									data=atlas_opts,
									value=atlas,
									searchable=True,
									allowDeselect=False,
								),
								dmc.Select(
									id="resolution-select",
									label="Resolution",
									data=res_opts,
									value=pick_option(res_opts, DEFAULT_ATLAS_NAME),
									allowDeselect=False,
								),
							],
							cols=3,
							spacing="sm",
						),
						value="atlas",
						pt="md",
					),
					dmc.TabsPanel(
						dmc.Stack(
							[
								dmc.SimpleGrid(
									[
										_dropzone(
											"upload-geojson", ".geojson,.json", "Slice GeoJSON"
										),
										_dropzone("upload-scores", ".csv", "Scores"),
									],
									cols=2,
									spacing="sm",
								),
								dmc.Text(
									"Loading saved files skips the Slices and Scores steps.",
									size="xs",
									c="dimmed",
								),
								dmc.Text(id="load-cached-status", size="sm", c="dimmed"),
							],
							gap="xs",
						),
						value="processed",
						pt="md",
					),
				],
				value="atlas",
				variant="pills",
				keepMountedMode="display-none",  # see setup-tabs
			),
		],
		# While an atlas downloads, load_raw's progress puts is-downloading on
		# this box: styles.css then shows the bar and its label instead of the
		# spinner, which covers reading an atlas that is already on disk.
		html.Div(
			[
				dmc.Group(
					[
						dmc.Loader(id="step1-loader", size="sm", style={"display": "none"}),
						dmc.Text(id="step1-status", size="xs", c="dimmed"),
					],
					gap="xs",
				),
				dmc.Text(id="atlas-progress-label", size="xs", c="dimmed"),
				dmc.Progress(id="atlas-progress", value=0, animated=True, striped=True),
			],
			id="atlas-status",
		),
		[dmc.Button("Load atlas", id="load-raw-btn")],
	)


def _step_slices() -> html.Div:
	return _step(
		"Slices",
		"Cut the atlas into region outlines at regular positions.",
		[
			dmc.Group(
				[
					dmc.Stack(
						[
							dmc.Text("Orientation", size="sm", fw=500),
							dmc.SegmentedControl(
								id="orientation-select", data=ORIENTATIONS, value="coronal"
							),
						],
						gap=4,
						align="flex-start",
					),
					dmc.Stack(
						[
							dmc.Text("Outline resolution", size="sm", fw=500),
							dmc.SegmentedControl(
								id="outline-preset", data=OUTLINE_OPTIONS, value="smooth"
							),
						],
						gap=4,
						align="flex-start",
					),
				],
				gap="lg",
				align="flex-start",
			),
			dmc.SimpleGrid(
				[
					dmc.NumberInput(
						id="geo-start",
						label="Start (mm)",
						value=BREGMA_DEFAULT_RANGE[0],
						step=0.1,
					),
					dmc.NumberInput(
						id="geo-end",
						label="End (mm)",
						value=BREGMA_DEFAULT_RANGE[1],
						step=0.1,
					),
					dmc.NumberInput(
						id="geo-step",
						label="Step (mm)",
						value=BREGMA_DEFAULT_RANGE[2],
						min=0.0,
						step=0.05,
					),
				],
				cols=3,
				spacing="sm",
			),
			dmc.Text(id="geo-range-hint", size="xs", c="dimmed"),
		],
		[
			dmc.Text(id="geo-progress-label", size="xs", c="dimmed"),
			dmc.Progress(id="geo-progress", value=0, animated=False, striped=True),
		],
		[
			dmc.Button("Save GeoJSON", id="save-geo-btn", variant="default", disabled=True),
			dmc.Button("Build slices", id="build-geo-btn", disabled=True),
		],
	)


def _step_scores() -> html.Div:
	return _step(
		"Region scores",
		"Point to the QUINT output and the animal metadata to compute a score per region.",
		[
			dmc.Flex(
				[
					_browse_field(
						"score-data-dir",
						"browse-data-dir-btn",
						"QUINT data folder",
						placeholder="Folder with *_RefAtlasRegions.csv",
						debounce=500,
					),
					dmc.TextInput(
						id="score-sep", label="Separator", value="auto", placeholder="auto", w=96
					),
				],
				gap="xs",
				align="flex-end",
			),
			dmc.Flex(
				[
					_browse_field(
						"metadata-path",
						"browse-metadata-btn",
						"Metadata CSV",
						placeholder="Path to the metadata .csv",
						debounce=500,
					),
					dmc.TextInput(id="metadata-sep", label="Separator", value=";", w=96),
				],
				gap="xs",
				align="flex-end",
			),
			dmc.SimpleGrid(
				[
					dmc.TextInput(id="animal-col", label="Animal column", value="animal"),
					dmc.TextInput(
						id="group-col",
						label="Group column(s)",
						value="group",
						placeholder="Comma-separate several",
					),
				],
				cols=2,
				spacing="sm",
			),
			dmc.Stack(
				[
					dmc.Text("Rel. abundance reference", size="sm", fw=500),
					dmc.Group(
						[
							dmc.SegmentedControl(
								id="rel-ref-select", data=REL_REFERENCE_OPTIONS, value="within"
							),
							# Enabled only for "One group" (clientside callback).
							dmc.TextInput(
								id="ref-group",
								placeholder="Reference group",
								disabled=True,
								style={"flex": 1},
								**{"aria-label": "Reference group"},
							),
						],
						gap="sm",
						wrap="nowrap",
					),
				],
				gap=4,
			),
		],
		[
			dmc.Text(id="score-progress-label", size="xs", c="dimmed"),
			dmc.Progress(id="score-progress", value=0, animated=False, striped=True),
		],
		[
			dmc.Button("Save CSV", id="save-scores-btn", variant="default", disabled=True),
			dmc.Button("Compute scores", id="process-data-btn", disabled=True),
		],
	)


def _step_export() -> html.Div:
	return _step(
		"Export figure",
		"Save the current slice, every slice, or a publication grid of groups x slices.",
		[
			dmc.Flex(
				[
					dmc.TextInput(
						id="export-name", label="File name", value="brain_slice", style={"flex": 1}
					),
					dmc.Stack(
						[
							dmc.Text("Format", size="sm", fw=500),
							dmc.SegmentedControl(
								id="export-format", data=EXPORT_FORMATS, value="svg"
							),
						],
						gap=4,
					),
				],
				gap="sm",
				align="flex-end",
			),
			dmc.Divider(),
			html.Div(
				[
					dmc.Text("Publication grid", fw=600, size="sm"),
					dmc.Text(
						"Rows = groups, columns = slices in the range. Range is in mm from "
						"bregma, or slice index when the atlas has no bregma.",
						size="xs",
						c="dimmed",
					),
				]
			),
			dmc.Flex(
				[
					dmc.NumberInput(id="pub-from", label="From", step=0.5, style={"flex": 1}),
					dmc.NumberInput(id="pub-to", label="To", step=0.5, style={"flex": 1}),
					dmc.Button("Export grid", id="export-pub-btn", variant="default"),
				],
				gap="sm",
				align="flex-end",
			),
		],
		[
			dmc.Text(id="export-progress-label", size="xs", c="dimmed"),
			dmc.Progress(id="export-progress", value=0, animated=False, striped=True),
			dmc.Text(id="export-status", size="xs", c="dimmed"),
		],
		[
			dmc.Button("All slices", id="export-all-btn", variant="default"),
			dmc.Button("This slice", id="export-btn"),
		],
	)


def _setup_modal() -> dmc.Modal:
	return dmc.Modal(
		dmc.Tabs(
			[
				dmc.TabsList(
					[
						*[
							dmc.TabsTab(
								html.Div(
									[
										dmc.Text(title, fw=600, size="sm"),
										dmc.Text(
											empty, id=f"nav-{step}-value", size="xs", c="dimmed"
										),
									]
								),
								value=step,
								leftSection=_dot(i),
								className=f"gb-step-{step}",
							)
							for i, (step, title, empty) in enumerate(PIPELINE, start=1)
						],
						dmc.Button(
							"Clear session",
							id="clear-cache-btn",
							variant="subtle",
							color="red",
							justify="flex-start",
							mt="auto",
						),
					]
				),
				dmc.TabsPanel(_step_atlas(), value="atlas"),
				dmc.TabsPanel(_step_slices(), value="slices"),
				dmc.TabsPanel(_step_scores(), value="scores"),
				dmc.TabsPanel(_step_export(), value="export"),
			],
			id="setup-tabs",
			value="atlas",
			# Not the default "activity": React <Activity> pauses hidden panels, so a
			# background callback (e.g. atlas load enabling Build slices) could be missed.
			keepMountedMode="display-none",
			orientation="vertical",
			className="gb-setup",
		),
		id="setup-modal",
		title="Data setup",
		size=880,
		centered=True,
		# Mounted while closed so every callback can reach the step controls, and
		# inline (no portal) so the has-<step> classes on #app-root reach the nav dots.
		keepMounted=True,
		withinPortal=False,
		styles={
			"body": {"padding": 0},
			"header": {"borderBottom": "1px solid var(--gb-line)"},
			"title": {"fontWeight": 600},
		},
	)


def _popover(trigger: Component, body: Component, width: int) -> html.Div:
	"""Dropdown under a top-bar/toolbar button.

	Plain markup, always in the DOM, opened and closed by a delegated click
	handler in render.js (the ``is-open`` class on the wrapper). Mantine's Popover
	mounts its content a moment after first paint, and a control that mounts after
	a callback has updated it shows its original layout value instead.
	"""
	return html.Div(
		[trigger, html.Div(body, className="gb-pop", style={"width": width})],
		className="gb-popwrap",
	)


# top bar: brand, pipeline status, global actions
def _header() -> html.Header:
	return html.Header(
		[
			html.Div(
				html.Img(src="/assets/GeoBrain_logo_wide.png", alt="GeoBrain", className="gb-mark"),
				className="gb-brand",
			),
			html.Nav(
				[
					html.Button(
						[
							_dot(i),
							html.Span(title, className="gb-chip-label"),
							html.Span(empty, id=f"chip-{step}-value"),
						],
						id=f"chip-{step}",
						className=f"gb-chip gb-step-{step}",
					)
					for i, (step, title, empty) in enumerate(PIPELINE, start=1)
				],
				className="gb-pipe",
				**{"aria-label": "Data pipeline"},
			),
			dmc.Group(
				[
					dmc.ActionIcon(
						html.Span(className="gb-icon-panel"),
						id="regions-toggle-btn",
						variant="subtle",
						color="gray",
						size="lg",
						**{"aria-label": "Toggle regions panel"},
					),
					dmc.Switch(
						id="color-scheme-toggle",
						size="lg",
						color="gray",
						checked=True,
						onLabel="🌙",
						offLabel="☀️",
						styles={"track": {"cursor": "pointer"}, "trackLabel": {"fontSize": "1rem"}},
						**{"aria-label": "Dark theme"},
					),
				],
				gap="sm",
				ml="auto",
			),
		],
		className="gb-top",
	)


# stage: the slice figure with its view controls
def _color_popover() -> html.Div:
	return _popover(
		dmc.Button(
			html.Span(id="legend-bar", className="gb-legend-bar"),
			id="color-open-btn",
			variant="default",
			rightSection="▾",
			**{"aria-label": "Color settings"},
		),
		dmc.Stack(
			[
				dmc.Text("Color", fw=600, size="sm"),
				# Dropdowns stay inside the popover (no portal) so picking
				# an option doesn't count as a click outside and close it.
				dmc.Select(
					id="colorscale-select",
					label="Colorscale",
					data=COLORSCALES,
					value="Aurora",
					searchable=True,
					allowDeselect=False,
					comboboxProps={"withinPortal": False},
				),
				dmc.Group(
					[
						dmc.NumberInput(id="zmin-input", label="Min", value=-3.0, step=0.5),
						dmc.NumberInput(id="zmax-input", label="Max", value=3.0, step=0.5),
					],
					grow=True,
					gap="sm",
				),
				dmc.Divider(),
				dmc.Group(
					[
						dmc.Switch(
							id="static-color-toggle",
							label="Flat color for selected regions",
							checked=True,
							size="sm",
						),
						dmc.ColorInput(
							id="static-color",
							value="#fa5252",
							format="hex",
							w=120,
							popoverProps={"withinPortal": False},
							**{"aria-label": "Flat color"},
						),
					],
					justify="space-between",
					wrap="nowrap",
					gap="xs",
				),
				dmc.Text(
					"Only applies while rows are selected in the regions list.",
					size="xs",
					c="dimmed",
				),
			],
			gap="sm",
		),
		340,
	)


def _stage() -> html.Main:
	return html.Main(
		[
			html.Div(
				[
					dmc.SegmentedControl(id="score-select", data=SCORES, value="rel_abundance"),
					_color_popover(),
					dmc.Select(
						id="group-select",
						data=[],
						placeholder="Group",
						clearable=False,
						w=180,
						**{"aria-label": "Group"},
					),
				],
				className="gb-toolbar",
			),
			html.Div(
				[
					dcc.Graph(
						id="brain-graph",
						responsive=True,
						config={
							"displayModeBar": False,
							"scrollZoom": True,
						},
					),
					html.Div(
						[
							html.Img(src="/assets/GeoBrain_logo2.png", alt="GeoBrain logo"),
							dmc.Title("Load an atlas to get started", order=2, size="h3"),
							dmc.Text(
								"Pick a BrainGlobe atlas, build slices and compute region "
								"scores, or reopen GeoJSON and score files saved from an "
								"earlier session.",
								size="sm",
								c="dimmed",
								maw=440,
							),
							dmc.Button("Set up data", id="empty-setup-btn"),
						],
						id="empty-state",
						className="gb-empty",
					),
				],
				className="gb-canvas",
			),
			html.Div(
				[
					dmc.Text(id="slice-label", size="sm"),
					dmc.ActionIcon(
						"‹",
						fz=24,
						id="slice-prev-btn",
						variant="subtle",
						color="gray",
						size="lg",
						**{"aria-label": "Previous slice"},
					),
					html.Div(
						dcc.Slider(
							id="slice-slider",
							min=0,
							max=0,
							step=1,
							value=0,
							updatemode="drag",
							included=False,
							marks={},
							allow_direct_input=False,
						),
						id="slice-slider-wrap",
					),
					dmc.ActionIcon(
						"›",
						fz=24,
						id="slice-next-btn",
						variant="subtle",
						color="gray",
						size="lg",
						**{"aria-label": "Next slice"},
					),
				],
				className="gb-slicebar",
			),
		],
		className="gb-stage",
	)


def _regions_panel() -> html.Aside:
	return html.Aside(
		[
			html.Div(
				[
					dmc.Group(
						[
							dmc.Text("Regions in this slice", fw=600, size="sm"),
							dmc.Text(id="regions-count", size="xs", c="dimmed"),
						],
						justify="space-between",
						wrap="nowrap",
					),
					dmc.TextInput(
						id="region-filter",
						placeholder="Filter by name or ID",
						debounce=200,
						leftSection="⌕",
						**{"aria-label": "Filter regions"},
					),
					dmc.Group(
						[
							dmc.Text(id="regions-sel-text", size="xs", c="dimmed"),
							dmc.Button(
								"Clear", id="deselect-all-btn", variant="subtle", size="compact-xs"
							),
						],
						justify="space-between",
						wrap="nowrap",
					),
				],
				className="gb-panel-head",
			),
			# Filled by render.js `table`: a header row plus one row per region
			# (checkbox, color swatch, ID, name, value). Selected ids live in
			# selected-rids-store; the wrapper is the only scroll container, so the
			# sticky header stays put.
			html.Div(id="results-table", className="gb-regions"),
		],
		id="regions-panel",
		className="gb-panel",
	)


def _stores() -> list[Component]:
	return [
		dcc.Store(id="session-store", storage_type="memory"),
		dcc.Store(id="atlas-name-store", storage_type="memory"),
		dcc.Store(id="geometry-store", storage_type="memory"),
		dcc.Store(id="scores-store", storage_type="memory"),
		dcc.Store(id="slices-store", storage_type="memory"),
		# Region ids ticked in the regions list; render.js keeps its own copy in sync.
		dcc.Store(id="selected-rids-store", storage_type="memory", data=[]),
		dcc.Store(id="colorscale-stops-store", storage_type="memory"),
		# Single source for render.js's score -> value column lookup.
		dcc.Store(id="score-columns-store", data=SCORE_VALUE_COLUMN),
		dcc.Download(id="download-geojson"),
		dcc.Download(id="download-scores"),
		dcc.Download(id="download-pub"),
		dcc.Download(id="download-slice"),
		dcc.Download(id="download-all"),
	]


def build_layout() -> dmc.MantineProvider:
	return dmc.MantineProvider(
		id="mantine-provider",
		forceColorScheme="dark",
		theme=THEME,  # ty: ignore[invalid-argument-type] - dmc's stub says list; it takes a dict
		# Single full-viewport page: top bar, then the stage beside the regions
		# panel. Everything else lives in the setup modal and the color popover.
		children=html.Div(
			[
				*_stores(),
				dmc.NotificationProvider(position="top-center", zIndex=2000),
				html.Div(id="notifications-container"),
				_header(),
				html.Div([_stage(), _regions_panel()], className="gb-body"),
				_setup_modal(),
			],
			id="app-root",
			className="gb",
		),
	)
