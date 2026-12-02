"""The seam every Data Viewer module shares (P0-07).

``app.py`` builds one :class:`ViewerContext` per launch and hands it to each
module's ``components(vctx)`` (layout pieces) and ``register(app, vctx)``
(callbacks), so a module reads what it shares with the others from one frozen
object instead of from a closure in ``build_dash_app``. The parameter is named
``vctx`` because the callbacks already use ``ctx`` for Dash's callback context.

Also here: the runtime :class:`DashboardConfig`, the verbose-logging switch, the
primary panel ids, and the small dropdown / colour / layout primitives several
modules build with. Like every dashboard module, the top level imports no Dash
package; the component builders import them when called.
"""

from __future__ import annotations

import itertools
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from bfs2.ui.dashboard.modes import ALL_SCENES

if TYPE_CHECKING:
    from bfs2.analytics.dataset_traits import DatasetTraits
    from bfs2.ui.dashboard.modes import ResolvedMode

__all__ = [
    "DashboardConfig",
    "ViewerContext",
    "debug_env_enabled",
    "dv_verbose",
    "make_color_map",
    "make_color_map_fn",
    "set_dv_verbose",
]


def debug_env_enabled(value: str | None) -> bool:
    """Return True when an env-var string means "enabled" (pure, testable).

    Empty/unset and the usual falsey spellings ("0", "false", "no", "off")
    are False; anything else (e.g. "1", "true") is True.
    """
    return (value or "").strip().lower() not in ("", "0", "false", "no", "off")


# Process-global verbose flag. A 1-element list (not a bare bool) so the runtime
# toggle threads in launch.py can flip it IN PLACE without a module reassign, and
# every callback reads the live value via dv_verbose(). Seeded from BFS_DV_DEBUG.
_DV_VERBOSE: list[bool] = [debug_env_enabled(os.environ.get("BFS_DV_DEBUG"))]


def dv_verbose() -> bool:
    """Return the live process-global verbose-logging flag."""
    return _DV_VERBOSE[0]


def set_dv_verbose(on: bool) -> None:
    """Flip the process-global verbose flag AND the root logger level.

    Verbose ON => root logger at DEBUG (so the gated diagnostics below, emitted
    via log.debug, reach the configured JSONL/console handlers); OFF => INFO.
    werkzeug per-request access noise stays suppressed in both modes.
    """
    _DV_VERBOSE[0] = bool(on)
    level = logging.DEBUG if on else logging.INFO
    root = logging.getLogger()
    root.setLevel(level)
    # Also set the HANDLER levels: configure_logging() created the console + JSONL
    # handlers at INFO (the app starts with debug OFF), so a DEBUG record passes the
    # root logger but is dropped AT THE HANDLER unless we lower these too. Without
    # this, toggling verbose ON printed the INFO "verbose ON" line but no DEBUG
    # [DV chart]/[DV grey]/[DV cb] diagnostics (the reported "doesn't work").
    for _h in root.handlers:
        _h.setLevel(level)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    logging.getLogger(__name__).info("[DV] verbose logging %s", "ON" if on else "OFF")


# Module logger for the dashboard. Records flow to the JSONL/console handlers
# configured by launch.main() (see configure_logging). The double-click->napari
# and per-callback diagnostics below emit through this at DEBUG, gated on
# dv_verbose(), so they appear only when --debug / BFS_DV_DEBUG is on.
log = logging.getLogger(__name__)


def _cb_log(name: str) -> None:
    """Verbose per-callback entry log (which callback fired + its trigger).

    Gated by dv_verbose() so it is a no-op unless debug mode is on. Imported
    lazily-safe: ``ctx`` is only available inside a Dash callback context, so
    failures to read it are swallowed.
    """
    if not dv_verbose():
        return
    try:
        from dash import ctx

        trig = ctx.triggered_id
    except Exception:  # noqa: BLE001 - diagnostics must never crash a callback
        trig = None
    log.debug("[DV cb] %s triggered_id=%s", name, trig)


# Sentinel value for "no column selected" in single-Select controls.
NONE_OPTION = "(none)"


# The DraggableWrapper ids of the two PRIMARY (singleton) panels. F35: every panel
# — primaries INCLUDED — now lives in ONE unified ``dv-grid`` so the lineage (and
# the editable chart) can be dragged/resized ANYWHERE. The primaries keep stable
# ids so their singleton graphs (``dv-chart`` / ``dv-lineage``) survive grid
# patches; a full grid rebuild re-mounts them, and Dash then re-runs their figure
# callbacks, so a panel add/move/remove never blanks them.
PRIMARY_CHART_PANEL_ID = "panel-chart"
PRIMARY_LINEAGE_PANEL_ID = "panel-lineage"
PRIMARY_PANEL_IDS = (PRIMARY_CHART_PANEL_ID, PRIMARY_LINEAGE_PANEL_ID)


# Plotly's default qualitative palette (Plotly category10-ish), inlined to avoid
# importing plotly.express just for the color list.
_PALETTE = (
    "#636EFA",
    "#EF553B",
    "#00CC96",
    "#AB63FA",
    "#FFA15A",
    "#19D3F3",
    "#FF6692",
    "#B6E880",
    "#FF97FF",
    "#FECB52",
)


@dataclass
class DashboardConfig:
    """Runtime context the dashboard needs to talk to napari over IPC."""

    project_root: str = ""
    session_id: str = ""
    source_type: str = "tif"
    image_dirs: list[str] = field(default_factory=list)
    mask_dirs: list[str] = field(default_factory=list)
    # Annotation mode: when on, the launched napari opens the cell-annotation
    # interface + loads the training set (object_id_to_track_id.csv LUT) so a
    # clicked mis-classified cell can be re-labeled. Fixed at napari first launch.
    annotation_mode: bool = False
    annotation_classes: str = ""
    annotation_save_name: str = "annotations"
    annotation_add_timestamp: bool = True
    # The specific annotation file picked in the Visualize tab (loaded verbatim).
    annotation_file: str = ""
    # The ``--mode`` view-mode override (tracking / timelapse / plate / single);
    # "" detects the mode from the data (see bfs2.ui.dashboard.modes.resolve_mode).
    mode: str = ""
    # A multi-project viewer (P3-10): the compared project roots, the saved
    # workspace they came from ("" for an ad hoc set) and the features chain they
    # are read on. project_root is then the workspace's own folder (presets, logs,
    # IPC), never one of the projects. Empty for a single-project viewer.
    project_roots: list[str] = field(default_factory=list)
    workspace: str = ""
    chain: str = ""
    # Guards against spawning a SECOND napari window when clicks land during the
    # multi-second cold start (Dash callbacks run on threads). Not init/compare
    # fields so existing DashboardConfig(...) constructions are unaffected.
    _launch_lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)
    _last_launch_ts: list[float] = field(default_factory=lambda: [0.0], repr=False, compare=False)


def make_color_map(categories: list[str]) -> dict[str, str]:
    """Return a stable category->color mapping (consistent across reruns)."""
    palette = itertools.cycle(_PALETTE)
    return {cat: next(palette) for cat in categories}


def make_track_color_map(track_ids) -> dict[str, str]:
    """Return a stable per-track color map (str(track_id) -> palette color).

    Used when coloring by ``track_id`` (a numeric column, so it never lands in the
    categorical set fed to :func:`make_color_map`). Built from the DISTINCT track
    ids actually plotted (bounded by the chart's track cap), keyed by ``str`` to
    match :func:`bfs2.analytics.track_plots._marker_colors`, which looks colors up
    by ``str(value)``.
    """
    palette = itertools.cycle(_PALETTE)
    return {str(int(t)): next(palette) for t in dict.fromkeys(track_ids)}


def make_color_map_fn(store) -> Callable[[str | None], dict[str, str]]:
    """Return ``column -> {value: colour}`` over ``store``'s values of that column ({} for none)."""

    def _color_map(column: str | None) -> dict[str, str]:
        return make_color_map(store.category_values(column)) if column else {}

    return _color_map


def _normalize_dropdown(value: str | None) -> str | None:
    # ALL_SCENES ("All scenes" in the scene picker) means no scene filter until the
    # filter state carries several scenes.
    return None if value in (None, "", NONE_OPTION, ALL_SCENES) else value


def _dropdown_options(values: list[str], include_none: bool = False) -> list[dict]:
    opts = [{"label": "(none)", "value": NONE_OPTION}] if include_none else []
    opts.extend({"label": str(v), "value": str(v)} for v in values)
    return opts


# Wrap full control/header labels so long names are never truncated: normal
# white-space + break-word, and explicitly clear any line clamp/ellipsis.
_WRAP_STYLE = {
    "whiteSpace": "normal",
    "wordBreak": "break-word",
    "overflowWrap": "anywhere",
    "textOverflow": "clip",
    "overflow": "visible",
}


def _label(text: str):
    import dash_mantine_components as dmc

    return dmc.Text(text, size="xs", fw=600, c="dimmed", tt="uppercase", style=_WRAP_STYLE)


def _field(text: str, control):
    import dash_mantine_components as dmc

    return dmc.Stack([_label(text), control], gap=4)


def _maximize_control(panel_id: str):
    """A per-panel maximize toggle button (F38).

    The pattern-matching id ``{"type": "dv-maximize", "panel": id}`` lets one
    callback flip the ``dv-maximized`` store for ANY panel. ``className`` marks
    it ``dv-no-drag`` so clicking it doesn't start a grid drag.
    """
    import dash_mantine_components as dmc
    from dash_iconify import DashIconify

    return dmc.ActionIcon(
        DashIconify(icon="tabler:maximize", width=14),
        id={"type": "dv-maximize", "panel": panel_id},
        n_clicks=0,
        size="sm",
        variant="subtle",
        color="gray",
        className="dv-no-drag",
    )


@dataclass(frozen=True)
class ViewerContext:
    """What every dashboard module's ``components`` / ``register`` shares (P0-07).

    Built once per launch by :func:`bfs2.ui.dashboard.app.build_viewer_context`. The
    first five fields are the seam's contract (store, config, the shared FilterSpec
    builder, a column's colour map, the napari push); the rest are the launch-time
    facts about the project that more than one module reads. ``default_panels`` is
    the one list the grid, the ``dv-panels`` store and the preset fallback share.
    ``traits`` are the dataset facts the view mode is detected from and ``view_mode``
    the mode the viewer opened in; a mode the user switches to later lives in the
    ``dv-mode-resolved`` store (see :mod:`bfs2.ui.dashboard.mode_state`).
    """

    store: Any
    cfg: DashboardConfig
    filter_spec_fn: Callable[..., Any]
    color_map_fn: Callable[[str | None], dict[str, str]]
    push_to_napari: Callable[..., None]
    axis_context_fn: Callable[[str | None], Any]
    numeric_cols: list[str]
    categorical_cols: list[str]
    all_cols: list[str]
    scenes: list[str]
    default_scene: str | None
    has_confidence: bool
    classifier_opts: list[dict[str, str]]
    active_primary: str | None
    active_extras: list[str]
    has_predictions: bool
    default_color: str | None
    tracked: bool
    presets_root: str
    tp_b: dict
    tp_min: int
    tp_max: int
    volume_col: str | None
    size_col: str | None
    default_panels: list[dict]
    traits: DatasetTraits
    view_mode: ResolvedMode

    def filter_state(self, data: Any) -> Any:
        """The :class:`~bfs2.ui.dashboard.filter_state.FilterState` in a ``dv-filter-state``
        payload, or ``None`` before the collector has written one."""
        from bfs2.ui.dashboard.filter_state import FilterState

        return FilterState.from_store(data)

    def filter_spec(self, state: Any) -> Any:
        """The shared FilterSpec every view narrows by, for a FilterState."""
        return state.to_filter_spec(self.filter_spec_fn)
