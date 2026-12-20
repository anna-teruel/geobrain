import os

import diskcache
import multiprocess
from dash import Dash, DiskcacheManager, _dash_renderer

from geobrain.app.layout import build_layout

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".geobrain_cache")


def create_app() -> Dash:
	"""Create and configure the Dash app (layout + callbacks registered)."""
	# Dash's diskcache background-callback worker is a multiprocess.Process, which
	# forks on Linux/macOS. Forking the multithreaded Flask server can deadlock
	# (BLAS pools, logging locks) and crashes outright on macOS, whose
	# Objective-C fork-safety guard kills the worker before the callback runs.
	# Spawn re-execs a clean interpreter on every platform (as Windows already does).
	multiprocess.set_start_method("spawn", force=True)  # ty: ignore[missing-attribute] - set at runtime by multiprocess's context

	cache = diskcache.Cache(_CACHE_DIR)
	background_manager = DiskcacheManager(cache)

	# dash-mantine-components 3 requires React 19; Dash ships it but still
	# defaults to 18 - https://www.dash-mantine-components.com/migration
	_dash_renderer._set_react_version("19.2.4")

	app = Dash(
		__name__,
		assets_folder=ASSETS_DIR,
		background_callback_manager=background_manager,
		title="geobrain",
		suppress_callback_exceptions=True,
		update_title=None,  # ty: ignore[invalid-argument-type] - None disables it (Dash docs)
	)

	app.layout = build_layout()

	# Imported for the side effect of registering callbacks against `app`.
	from geobrain.app import callbacks  # noqa: F401

	callbacks.register_callbacks(app)
	return app
