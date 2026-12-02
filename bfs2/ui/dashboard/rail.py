"""The control rail (AppShell navbar), rail v2: accordion sections that fit the data.

The rail is a multi-open accordion, top to bottom: Data, Filters, Quality control
(collapsed, with a state badge), Chart, Tracks, Classifier and Advanced
(collapsed). Filters sits second so its first control is in view without
scrolling. Which fields show comes from the view mode the header resolved
(``dv-mode-resolved``) and the dataset's traits
(:func:`bfs2.ui.dashboard.modes.field_visibility`): a single-timepoint plate shows
no track, timepoint or 3-D controls, and a section whose every field is hidden is
hidden with them. Gated fields are wrapped in
``{"type": "dv-modal", "key": <rail key>}`` Divs and only HIDDEN, never removed:
other modules take their controls as callback Inputs, and Dash 4.5 never fires a
callback whose Input is absent from the layout.

Also the rail's callbacks: collapse/width, the scene's track list, the classifier
run switch, the category filter values, Reset filters, the QC badge, and the one
visibility callback, which re-reads the store when it is rebuilt (``dv-store-rev``)
or the view mode changes (``dv-mode-resolved``) and refreshes the gated fields, the
sections and every option list either can change. The rail's own rebuilds (a
classifier switch, a plate-map save), and the heartbeat's refresh after the launcher
swapped the store (``projects_rail``), also reset a picker naming a column the new
store dropped (:func:`stale_picks`) and remove a filter row on one, with a note
(:func:`stale_filter_rows`). The X that suits the chart type is the mode
axis resolver's (``chart_callbacks._resolve_rail_axes``). A page load shows the
classifier runs the store reads (:func:`classifier_picks_from_store`), not the
launch runs the layout was built with.
In a comparison of several projects the classifier pickers stay hidden: each project
keeps its own run.

The Data section also holds the plate-map editor (:mod:`bfs2.ui.dashboard.plate_map_editor`):
a save rebuilds the store with the same classifier runs and bumps ``dv-store-rev``.
A plate-map tile click sets the scene, and the napari button is disabled on "All
scenes", since napari opens one scene at a time.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from bfs2.analytics.dataset_traits import DatasetTraits, natural_sort_key
from bfs2.analytics.store_filters import QC_EDGE
from bfs2.analytics.track_data import list_prediction_sources
from bfs2.analytics.track_plots import CHART_TYPES, ChartSpec, pick_default_y
from bfs2.ui.dashboard import feature_browser, filter_rows, plate_map_editor, plate_map_panel, projects_rail
from bfs2.ui.dashboard.chart_spec import DEFAULT_MAX_TRACKS, default_chart_controls, read_frame_interval_min
from bfs2.ui.dashboard.context import (
    _WRAP_STYLE,
    NONE_OPTION,
    ViewerContext,
    _dropdown_options,
    _field,
    _normalize_dropdown,
)
from bfs2.ui.dashboard.export_callbacks import MP4_FPS_DEFAULT, MP4_FPS_MAX, MP4_FPS_MIN
from bfs2.ui.dashboard.filter_chips import drop_unknown_columns
from bfs2.ui.dashboard.filter_spec_builder import QC_FILTER_DEFAULTS, slider_bounds
from bfs2.ui.dashboard.filter_state import (
    CATEGORICAL_SPEC_ID,
    FILTER_STATE_ID,
    NUMERIC_SPEC_ID,
    OBJECT_KEYS_ID,
    ROWS_PID,
    FilterState,
    filter_rows_wiring,
)
from bfs2.ui.dashboard.mode_state import mode_from_store
from bfs2.ui.dashboard.modes import ALL_SCENES, MODE_SPECS, ModeSpec, ViewMode, detect_mode, field_visibility

__all__ = [
    "BROWSE_TARGETS",
    "COLOR_BROWSE_CONFIG_ID",
    "DV_MODAL",
    "DV_RAIL_SECTION",
    "FILTERS_DROPPED_ID",
    "PLATE_MAP_EDITOR_MODES",
    "RAIL_ACCORDION_ID",
    "RAIL_OWN_KEYS",
    "RAIL_SECTIONS",
    "RailSection",
    "active_classifier_text",
    "browse_targets_ctx",
    "clamp_navbar_width",
    "classifier_full_path",
    "classifier_options",
    "classifier_picks_from_store",
    "classifier_select_options",
    "color_browse_columns",
    "components",
    "control_options",
    "dropped_filters_text",
    "napari_disabled",
    "qc_badge",
    "rail_mode_spec",
    "rail_refresh",
    "rail_visibility",
    "rebuild_reset_outputs",
    "rebuild_reset_states",
    "rebuild_resets",
    "register",
    "scene_from_plate_selection",
    "scene_options",
    "section_visibility",
    "short_classifier_label",
    "stale_filter_rows",
    "stale_picks",
    "store_control_options",
    "store_holds_runs",
    "timepoint_slider_props",
]


# Control-rail (AppShell navbar) widths in px, keyed by the Rail width
# SegmentedControl values. "wide" is the default (widened from the old 330 so long
# labels don't truncate); "wider" gives extra room for the longest header names.
NAVBAR_WIDTHS = {"narrow": 330, "wide": 400, "wider": 480}

# F70: the control rail is also drag-resizable via a thin handle on the navbar's
# right edge. The dragged px width is CLAMPED to this range so the rail can't be
# dragged uselessly narrow or so wide it eats the main area. The preset
# SegmentedControl widths above stay as quick options (all within this range).
NAVBAR_MIN_PX = 280
NAVBAR_MAX_PX = 640

# Pattern-id types: a gated field's wrapper ({"type": DV_MODAL, "key": <rail key>},
# the keys of modes.RAIL_KEYS) and an accordion section ({"type": DV_RAIL_SECTION,
# "key": <RailSection.key>}).
DV_MODAL = "dv-modal"
DV_RAIL_SECTION = "dv-rail-section"
RAIL_ACCORDION_ID = "dv-rail-sections"
# The note under the filter rows naming the rows a store rebuild removed (stale_filter_rows).
FILTERS_DROPPED_ID = "dv-filters-dropped"
# Gated fields the rail decides itself rather than the view mode (modes.RAIL_KEYS):
# "datasets" is the Projects selector of a multi-project store, "plate_map_editor"
# the Data section's "Edit plate map" button.
RAIL_OWN_KEYS = ("datasets", "plate_map_editor")
# The view modes whose data a plate map describes (wells, conditions, doses): not
# tracking, where a scene is a tracked movie.
PLATE_MAP_EDITOR_MODES = ("plate", "single", "timelapse")

_HIDDEN = {"display": "none"}
_ALL_SCENES_LABEL = "All scenes"
# Room under a slider for its mark labels, which Mantine positions below the track.
_MARKS_MB = "lg"

# The repo-wide versioned-name stamp (classification/annotation_versioning.py:
# ``{stem}_{%Y%m%d_%H%M%S}``) a classifier run directory ends with.
_RUN_STAMP_RE = re.compile(r"^(?P<stem>.+?)[_-](?P<date>\d{8})(?:[_-](?P<time>\d{6}))?$")


@dataclass(frozen=True)
class RailSection:
    """One accordion section of the rail.

    ``gated_keys`` are the :data:`bfs2.ui.dashboard.modes.RAIL_KEYS` of the gated
    fields it holds. A section with ``ungated`` controls (shown in every mode) is
    always shown; one without is hidden when all of its gated fields are.
    ``opened`` says whether it starts expanded.
    """

    key: str
    title: str
    gated_keys: tuple[str, ...] = ()
    ungated: bool = True
    opened: bool = True


RAIL_SECTIONS: tuple[RailSection, ...] = (
    # A multi-project viewer's dataset selector (projects_rail); parked hidden for one project.
    RailSection("projects", "Projects", ("datasets",), ungated=False),
    RailSection("data", "Data", ("scene", "plate_map_editor")),
    RailSection("filters", "Filters", ("class", "confidence", "tp_filter")),
    RailSection("qc", "Quality control", ("outlier", "min_track_length"), opened=False),
    RailSection("chart", "Chart", ("trellis_cols", "interval", "x_units")),
    RailSection(
        "tracks",
        "Tracks",
        ("max_tracks", "tracks", "nn", "3d_mode", "3d_timepoint", "unselected_3d", "zone", "mp4"),
        ungated=False,
    ),
    RailSection("classifier", "Classifier", ("classifier", "compare"), ungated=False),
    RailSection("advanced", "Advanced", opened=False),
)


def clamp_navbar_width(px: float | int | None) -> int:
    """Clamp a dragged rail width to ``[NAVBAR_MIN_PX, NAVBAR_MAX_PX]`` (pure, F70).

    The drag handle reports a raw px width; this coerces it to an int clamped to
    the sensible range so the rail can't be dragged uselessly narrow or wide
    enough to eat the main area. A ``None`` / non-numeric width falls back to the
    default ("wide") preset. Mirrors the clamp the clientside drag callback applies
    live, so the server-side reconciliation can't drift out of range.
    """
    if px is None:
        return NAVBAR_WIDTHS["wide"]
    try:
        value = int(round(float(px)))
    except (TypeError, ValueError):
        return NAVBAR_WIDTHS["wide"]
    return max(NAVBAR_MIN_PX, min(NAVBAR_MAX_PX, value))


def classifier_options(project_root: str | None) -> list[dict[str, str]]:
    """Build the Classifier Select options from the project's prediction runs (pure, F39).

    Wraps :func:`bfs2.analytics.track_data.list_prediction_sources` (``(name, path)``
    pairs, newest first) into ``[{"label": name, "value": name}]`` for the
    ``dv-classifier`` Select / the ``dv-compare-classifiers`` MultiSelect. Only the
    run NAME is exposed as the value (the path is internal); a missing project root
    or a project with no predictions yields an empty list (the controls are hidden).
    The rail shows :func:`classifier_select_options` (short labels) built from these.
    """
    sources = list_prediction_sources(project_root) if project_root else []
    return [{"label": name, "value": name} for name, _path in sources]


def short_classifier_label(name: str, mtime: float | None = None) -> str:
    """A classifier run's short label: ``<run> · <YYYY-MM-DD HH:MM>`` (pure).

    ``name`` is the run directory relative to the project root
    (``classifier_predictions/random_forest_classifier_20260414_133003``). The
    label keeps the last path component and turns its trailing
    ``_YYYYMMDD[_HHMMSS]`` stamp into a date: ``random_forest_classifier ·
    2026-04-14 13:30``. A name with no stamp is dated from ``mtime`` (epoch
    seconds) when given, else shown as is.
    """
    base = re.split(r"[\\/]", str(name).rstrip("\\/"))[-1] or str(name)
    match = _RUN_STAMP_RE.match(base)
    if match:
        stamp = match["date"] + (match["time"] or "000000")
        try:
            when = datetime.strptime(stamp, "%Y%m%d%H%M%S")
        except ValueError:
            when = None
        if when is not None:
            fmt = "%Y-%m-%d %H:%M" if match["time"] else "%Y-%m-%d"
            return f"{match['stem']} · {when.strftime(fmt)}"
    if mtime:
        return f"{base} · {datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M')}"
    return base


def classifier_full_path(name: str | None, project_root: str | None) -> str:
    """The run directory's full path for the classifier tooltip (pure); ``""`` for no run."""
    if not name:
        return ""
    return os.path.normpath(os.path.join(project_root or ".", str(name)))


def _run_mtime(name: str, project_root: str | None) -> float | None:
    try:
        return os.path.getmtime(classifier_full_path(name, project_root))
    except OSError:
        return None


def classifier_select_options(classifier_opts: Sequence[Mapping], project_root: str | None) -> list[dict[str, str]]:
    """``dv-classifier`` / ``dv-compare-classifiers`` data with short run labels.

    The value stays the run name the store rebuild selects by; the label is
    :func:`short_classifier_label`. Two runs whose short labels collide (same
    model, same minute) keep their full names so the list never shows two
    identical entries.
    """
    names = [str(o["value"]) for o in classifier_opts]
    labels = []
    for name in names:
        label = short_classifier_label(name)
        if label == name.replace("\\", "/").rsplit("/", 1)[-1]:
            label = short_classifier_label(name, _run_mtime(name, project_root))
        labels.append(label)
    return [
        {"label": label if labels.count(label) == 1 else name, "value": name}
        for name, label in zip(names, labels, strict=True)
    ]


def active_classifier_text(primary_name: str | None, extra_names: list[str] | None = None) -> str:
    """Describe the active classifier selection for the status badge (pure, F39/F40).

    ``primary_name`` is the run driving ``predicted_class``/``confidence``;
    ``extra_names`` are the additional runs merged for side-by-side comparison
    (F40). Returns e.g. ``"Classifier: rf_v2"`` or, with comparisons,
    ``"Classifier: rf_v2 (+2 compared)"``. A missing primary yields
    ``"Classifier: none"``.
    """
    if not primary_name:
        return "Classifier: none"
    extras = [n for n in (extra_names or []) if n and n != primary_name]
    if extras:
        return f"Classifier: {primary_name} (+{len(extras)} compared)"
    return f"Classifier: {primary_name}"


NAPARI_ALL_SCENES_HINT = "Pick one scene to open it in napari."


def napari_disabled(scene: Any) -> bool:
    """True when the scene picker holds "All scenes": napari opens one scene at a time (pure)."""
    return scene == ALL_SCENES


def scene_from_plate_selection(selection: Any, option_values: Sequence[Any]) -> str | None:
    """The ``dv-scene`` value a plate-map tile click asks for, or ``None`` to leave the picker (pure).

    ``selection`` is the plate map's selected-scene payload (``{"scene": ..., "scenes":
    [...], ...}``, or ``None`` once the tile is cleared). A selected tile picks its
    first scene when the picker offers it; a cleared one goes back to "All scenes"
    where the picker offers that.
    """
    values = [str(v) for v in option_values or []]
    if isinstance(selection, Mapping):
        scene = selection.get("scene")
        return str(scene) if scene is not None and str(scene) in values else None
    return ALL_SCENES if ALL_SCENES in values else None


def scene_options(
    scenes: Sequence[str], allow_all: bool, labels: Mapping[str, str] | None = None
) -> list[dict[str, str]]:
    """``dv-scene`` data: the scenes in natural order (``S2`` before ``S10``) (pure).

    With ``allow_all`` (a mode whose ``ModeSpec.all_scenes`` is set) and more than
    one scene, an ``All scenes (n)`` option with value
    :data:`~bfs2.ui.dashboard.modes.ALL_SCENES` comes first. Until the filter
    state takes several scenes, that value means no scene filter at all
    (``context._normalize_dropdown`` maps it to ``None``). ``labels`` names a
    value's option (a multi-project ``<dataset>::S0`` reads ``<project> :: S0``).
    """
    ordered = sorted(dict.fromkeys(str(s) for s in scenes if s), key=natural_sort_key)
    names = labels or {}
    opts = [{"label": names.get(s, s), "value": s} for s in ordered]
    if allow_all and len(ordered) > 1:
        opts.insert(0, {"label": f"{_ALL_SCENES_LABEL} ({len(ordered)})", "value": ALL_SCENES})
    return opts


def timepoint_slider_props(tp_min: int, tp_max: int) -> dict:
    """``dv-tp-filter`` RangeSlider props: whole timepoints, either end selectable alone (pure).

    ``step`` 1 and ``minRange`` 0 (Mantine's default minimum range is 10, which
    kept the two thumbs ten frames apart). The value spans ``[tp_min, tp_max]``;
    a single-timepoint project (whose slider the rail hides) still gets a
    one-frame track so the slider is well-defined.
    """
    lo = int(tp_min)
    hi = max(int(tp_max), lo)
    top = hi if hi > lo else lo + 1
    return {
        "min": lo,
        "max": top,
        "step": 1,
        "minRange": 0,
        "value": [lo, hi],
        "mb": _MARKS_MB,
        "marks": [{"value": lo, "label": str(lo)}, {"value": top, "label": str(top)}],
    }


def rail_mode_spec(traits: DatasetTraits, mode: ViewMode | None = None) -> ModeSpec:
    """The view mode the rail shows: ``mode`` (the resolved one) when given, else the mode the data implies."""
    return MODE_SPECS[mode or detect_mode(traits)]


def rail_visibility(
    spec: ModeSpec, traits: DatasetTraits, *, n_classifier_runs: int, has_primary: bool
) -> dict[str, bool]:
    """Map every rail key to whether its field shows (pure).

    :func:`modes.field_visibility` decides by mode and data. The classifier picker
    additionally needs a run to show (several runs, or the one driving
    ``predicted_class``) and the compare picker a second run, which only the
    prediction runs on disk can say; neither shows in a comparison of several projects.
    """
    vis = field_visibility(spec, traits)
    # A comparison reads each project's own run, and a switch rebuilds ONE project's
    # store, so neither picker shows there (its runs are not in the workspace folder).
    multi = getattr(traits, "n_datasets", 1) > 1
    vis["classifier"] = vis["classifier"] and not multi and (n_classifier_runs > 1 or has_primary)
    vis["compare"] = vis["compare"] and not multi and n_classifier_runs > 1
    # RAIL_OWN_KEYS: the Projects selector shows in every mode once the store holds
    # several projects; the plate-map editor edits one project's plate map, in a
    # mode a plate map describes.
    vis["datasets"] = multi
    vis["plate_map_editor"] = spec.mode in PLATE_MAP_EDITOR_MODES and not multi
    return vis


def section_visibility(field_vis: Mapping[str, bool]) -> dict[str, bool]:
    """Map every :data:`RAIL_SECTIONS` key to whether the section shows (pure).

    A section with ungated controls always shows; one holding only gated fields
    shows when at least one of them does (Tracks on a plate has none).
    """
    return {s.key: s.ungated or any(field_vis.get(k, False) for k in s.gated_keys) for s in RAIL_SECTIONS}


def qc_badge(outlier_direction: Any, min_track_length: Any, qc_mode: Any, qc_edge: Any = None) -> tuple[str, str]:
    """The Quality control header badge as ``(text, colour)`` (pure).

    The section starts collapsed, so the badge says whether a rule is active:
    ``off`` with neither the size-outlier rule, a minimum track length over 1 nor
    the edge rule, else ``hiding flagged`` or, in Show-only mode, ``only flagged``.
    """
    rule_on = outlier_direction not in (None, "", "off") or qc_edge == "on"
    try:
        length_on = min_track_length is not None and int(min_track_length) > 1
    except (TypeError, ValueError):
        length_on = False
    if not (rule_on or length_on):
        return "off", "gray"
    if qc_mode == "show_only":
        return "only flagged", "orange"
    return "hiding flagged", "orange"


def control_options(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    all_cols: Sequence[str],
    class_values: Sequence[str],
) -> dict[str, list[dict]]:
    """The rail's column / value option lists, keyed by control id (pure).

    Built from the launch-time column lists for the layout and from the rebuilt
    store by the visibility callback, so a classifier switch (new ``class__<run>``
    columns, a different class vocabulary) reaches every picker.
    """
    # track_id is numeric (not in categorical_cols) but is a valid discrete
    # colour / facet, so both offer it. A multi-project store's dataset_name comes
    # first after "(none)", labelled "Dataset" (the colour that tells projects apart).
    dataset_col = projects_rail.DATASET_COLOR_COLUMN
    lead = [dataset_col] if dataset_col in categorical_cols else []
    rest = [c for c in categorical_cols if c != dataset_col]
    discrete = _dropdown_options([*lead, "track_id", *rest], include_none=True)
    for option in discrete:
        if option["value"] == dataset_col:
            option["label"] = "Dataset"
    return {
        "dv-x": _dropdown_options(list(all_cols)),
        "dv-y": _dropdown_options(list(numeric_cols)),
        "dv-color": discrete,
        "dv-facet": list(discrete),
        "dv-class-filter": _dropdown_options(list(class_values)),
        "dv-cat-filter-col": _dropdown_options(list(categorical_cols), include_none=True),
    }


# The option lists the visibility callback refreshes, in its Output order.
_REFRESHED_OPTIONS = (
    "dv-x",
    "dv-y",
    "dv-color",
    "dv-facet",
    "dv-class-filter",
    "dv-cat-filter-col",
)

# The pickers whose value names store columns (the class chips: class values). A
# rail rebuild that drops what one names resets it (stale_picks).
_COLUMN_PICKERS = ("dv-x", "dv-y", "dv-color", "dv-facet", "dv-class-filter")

# The feature browser instances beside the X, Y and Color pickers, and what a pick
# does to its picker: X and Color take the column, Y adds it to the selection.
BROWSE_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("dv-x-browse", "dv-x", "replace"),
    ("dv-y-browse", "dv-y", "append"),
    ("dv-color-browse", "dv-color", "replace"),
)
# The Color browser lists the Color options (an explicit column list, not a live
# source), so the visibility callback rewrites it with them.
COLOR_BROWSE_CONFIG_ID = feature_browser.fb_id("config", "dv-color-browse")


def color_browse_columns(options: Mapping[str, Sequence[Mapping]]) -> list[str]:
    """The Color browser's columns: the ``dv-color`` options of :func:`control_options` but "(none)" (pure)."""
    return [str(o["value"]) for o in options["dv-color"] if o["value"] != NONE_OPTION]


def stale_picks(
    picks: Mapping[str, Any], columns: Sequence[str], options: Mapping[str, Sequence[Mapping]]
) -> dict[str, Any]:
    """The :data:`_COLUMN_PICKERS` a store rebuild invalidated, and the value each resets to (pure).

    ``picks`` are the pickers' values on the page, ``columns`` the rebuilt store's
    columns and ``options`` its :func:`control_options`. A picker naming a column the
    store no longer has (a dropped compared run's ``class__`` / ``conf__`` columns, a
    ``Metadata_*`` column a plate-map save removed) is read by every view, which
    then fails on the missing column. X resets to ``timepoint`` (the chart draws the
    X its type suits), Y keeps the features it still has (else the default feature),
    Color and Facet go to "(none)", and the class chips keep the classes the new run
    has. A picker whose value still holds is left out.
    """
    have = {str(c) for c in columns}

    def gone(value: Any, cid: str) -> bool:
        offered = {str(o["value"]) for o in options.get(cid, ())}
        return value not in (None, "", NONE_OPTION) and str(value) not in have | offered

    out: dict[str, Any] = {}
    if gone(picks.get("dv-x"), "dv-x"):
        out["dv-x"] = "timepoint" if "timepoint" in have else next(iter(columns), None)
    y = picks.get("dv-y")
    ys = [y] if isinstance(y, str) else list(y or [])
    kept_y = [c for c in ys if not gone(c, "dv-y")]
    if kept_y != ys:
        fallback = pick_default_y([str(o["value"]) for o in options.get("dv-y", ())])
        out["dv-y"] = kept_y or ([fallback] if fallback else [])
    for cid in ("dv-color", "dv-facet"):
        if gone(picks.get(cid), cid):
            out[cid] = NONE_OPTION
    classes = list(picks.get("dv-class-filter") or [])
    offered_classes = {str(o["value"]) for o in options.get("dv-class-filter", ())}
    kept_classes = [c for c in classes if str(c) in offered_classes]
    if kept_classes != classes:
        out["dv-class-filter"] = kept_classes
    return out


def stale_filter_rows(filter_data: Any, columns: Sequence[str]) -> tuple[list[dict], list[dict], list[dict], list[str]]:
    """The feature and category filter rows a store rebuild leaves, when it dropped a column one filters on (pure).

    ``filter_data`` is the collected ``dv-filter-state`` and ``columns`` the rebuilt
    store's. A row on a column the store no longer has (a dropped compared run's
    ``class__`` / ``conf__`` column, a ``Metadata_*`` column a plate-map save
    removed) made every view raise "Invalid column name(s)". Returns ``(restore,
    numeric, categorical, dropped)``: the rows to rebuild (the filter rows' restore
    list), the predicates they publish, and the columns left out; ``dropped`` is
    empty when every row's column holds.
    """
    state = FilterState.from_store(filter_data)
    if state is None:
        return [], [], [], []
    kept, dropped = drop_unknown_columns(state, columns)
    if not dropped:
        return [], [], [], []
    payload = kept.to_store()
    return [*payload["numeric"], *payload["categorical"]], payload["numeric"], payload["categorical"], dropped


def dropped_filters_text(dropped: Sequence[str]) -> str:
    """The rail's notice for filter rows a store rebuild removed (pure); ``""`` for none."""
    if not dropped:
        return ""
    which = "that column" if len(dropped) == 1 else "those columns"
    return f"Removed the filters on {', '.join(dropped)}: the data no longer has {which}."


def rebuild_reset_outputs() -> tuple:
    """The Outputs a store rebuild resets: each :data:`_COLUMN_PICKERS` value, then the filter rows.

    The rows are their restore list, the predicates they publish and the rail's note
    under them. Every callback that bumps dv-store-rev after a rebuild (the
    classifier switch, a plate-map save, the heartbeat's refresh after the launcher
    swapped the store) sends these in the same response: Dash does not order a view
    after an ``allow_duplicate`` writer of its Input, so a reset sent by a later
    callback reached the views after they had already queried the dropped column
    (an HTTP 500 per view).
    """
    from dash import Output

    return (
        *(Output(cid, "value", allow_duplicate=True) for cid in _COLUMN_PICKERS),
        Output(filter_rows.fr_id("restore", ROWS_PID), "data", allow_duplicate=True),
        Output(NUMERIC_SPEC_ID, "data", allow_duplicate=True),
        Output(CATEGORICAL_SPEC_ID, "data", allow_duplicate=True),
        Output(FILTERS_DROPPED_ID, "children", allow_duplicate=True),
    )


def rebuild_reset_states() -> tuple:
    """The States :func:`rebuild_resets` reads: each column picker's value, then the collected filter state."""
    from dash import State

    return (*(State(cid, "value") for cid in _COLUMN_PICKERS), State(FILTER_STATE_ID, "data"))


def rebuild_resets(store: Any, states: Sequence[Any], *, clear_note: bool = True) -> tuple:
    """The :func:`rebuild_reset_outputs` values for ``store`` as it is now; ``no_update`` where nothing changes.

    ``states`` are the :func:`rebuild_reset_states` values. A picker naming a column
    the store no longer has is reset (:func:`stale_picks`), and the filter rows on one
    are removed, with a note (:func:`stale_filter_rows`). When no row goes the note is
    cleared, unless ``clear_note`` is False: the heartbeat's refresh also follows the
    rail's own rebuild, and must not wipe the note that rebuild just wrote.
    """
    from dash import no_update

    *picks, filter_data = states
    columns = store.all_columns()
    options = store_control_options(store, store.dataset_traits().has_predictions)
    stale = stale_picks(dict(zip(_COLUMN_PICKERS, picks, strict=True)), columns, options)
    restore, numeric, categorical, dropped = stale_filter_rows(filter_data, columns)
    rows = (
        (restore, numeric, categorical, dropped_filters_text(dropped))
        if dropped
        else (no_update, no_update, no_update, "" if clear_note else no_update)
    )
    return (*(stale.get(cid, no_update) for cid in _COLUMN_PICKERS), *rows)


def _held_runs(sources: Any) -> tuple[str | None, list[str]]:
    """The classifier run a store's resolved ``sources`` read and the runs they compare."""
    extras = getattr(sources, "extra_predictions", ()) or ()
    return getattr(sources, "predictions_name", None), [str(s.name) for s in extras]


def store_holds_runs(sources: Any, primary: Any, extras: Sequence[str] | None) -> bool:
    """True when ``sources`` (a store's) already read run ``primary`` with exactly ``extras`` compared (pure).

    The classifier switch then has nothing to rebuild: a page reload set the pickers
    to the runs the store reads (:func:`classifier_picks_from_store`).
    """
    if sources is None:
        return False
    held_primary, held_extras = _held_runs(sources)
    wanted = [str(e) for e in extras or []]
    return held_primary is not None and held_primary == _normalize_dropdown(primary) and held_extras == wanted


def classifier_picks_from_store(
    sources: Any, primary: Any, extras: Sequence[str] | None
) -> tuple[str | None, list[str] | None]:
    """The Classifier and Compare values that show the runs ``sources`` (the store's) read (pure).

    A page reload gets the layout the server built at launch, so the pickers show the
    launch runs while the store may read others: a run picked since, or the runs an
    "Update Data Viewer" kept. Returns ``(primary, compare)``, each ``None`` where the
    picker (``primary`` / ``extras``) already shows the store's; a store that reads no
    run leaves the Classifier picker alone.
    """
    if sources is None:
        return None, None
    held_primary, held_extras = _held_runs(sources)
    primary_out = held_primary if held_primary and held_primary != _normalize_dropdown(primary) else None
    extras_out = held_extras if held_extras != [str(e) for e in extras or []] else None
    return primary_out, extras_out


def browse_targets_ctx(store: Any) -> Any:
    """The feature-browser context that writes each :data:`BROWSE_TARGETS` pick into its picker."""
    from types import SimpleNamespace

    from dash import Output

    return SimpleNamespace(
        store=store,
        browse_targets={
            pid: (Output(target, "value"), "append") if mode == "append" else Output(target, "value")
            for pid, target, mode in BROWSE_TARGETS
        },
    )


def _with_browse(control: Any, pid: str, *, source: str = "numeric", columns: Sequence[str] | None = None) -> Any:
    """``control`` with a feature-browser "Browse" button beside it."""
    import dash_mantine_components as dmc
    from dash import html

    button = feature_browser.feature_browser(
        pid, show_value=False, button_text="Browse", source=source, columns=columns
    )
    return dmc.Group(
        [html.Div(control, style={"flex": 1, "minWidth": 0}), button], gap=4, wrap="nowrap", align="flex-start"
    )


def _shown(visible: bool) -> dict:
    return {} if visible else dict(_HIDDEN)


def _rail_view(vctx: ViewerContext, mode: ViewMode) -> tuple[DatasetTraits, ModeSpec, dict[str, bool]]:
    """Traits, mode spec and field visibility for ``vctx``'s store as it is now, in view ``mode``.

    The traits come from a store METHOD: the viewer's store proxy locks method calls
    but evaluates a property (``store.has_predictions``) unlocked, and a query run
    there collides with another callback's query on the shared DuckDB connection
    (``ResourceInUseException``, an HTTP 500).
    """
    traits = vctx.store.dataset_traits()
    spec = rail_mode_spec(traits, mode)
    vis = rail_visibility(
        spec, traits, n_classifier_runs=len(vctx.classifier_opts), has_primary=bool(vctx.active_primary)
    )
    return traits, spec, vis


def store_control_options(store: Any, has_predictions: bool) -> dict[str, list[dict]]:
    """:func:`control_options` for ``store`` as it is now (its class values only when it has predictions)."""
    class_values = store.category_values("predicted_class") if has_predictions else []
    return control_options(
        store.numeric_feature_columns(), store.categorical_columns(), store.all_columns(), class_values
    )


def rail_refresh(
    vctx: ViewerContext, modal_keys: Sequence[str], section_keys: Sequence[str], mode: ViewMode | None = None
) -> tuple:
    """The visibility callback's outputs for ``vctx``'s store as it is now, in view ``mode``.

    ``modal_keys`` / ``section_keys`` are the keys of the gated-field wrappers and
    of the sections, in the callback's ALL-output order. ``mode`` defaults to the
    launch mode (``vctx.view_mode``). Returns the wrapper styles, the section
    styles, the ``dv-scene`` data, then each list of :data:`_REFRESHED_OPTIONS`.
    """
    store = vctx.store
    traits, spec, vis = _rail_view(vctx, mode or vctx.view_mode.mode)
    sections = section_visibility(vis)
    options = store_control_options(store, traits.has_predictions)
    return (
        [_shown(vis.get(key, True)) for key in modal_keys],
        [_shown(sections.get(key, True)) for key in section_keys],
        scene_options(store.scenes(), spec.all_scenes, projects_rail.scene_labels(store)),
        *(options[cid] for cid in _REFRESHED_OPTIONS),
    )


def components(vctx: ViewerContext) -> list:
    """The AppShell navbar holding the rail's accordion sections."""
    import dash_mantine_components as dmc
    from dash import dcc, html
    from dash_iconify import DashIconify

    store = vctx.store
    cfg = vctx.cfg
    numeric_cols = vctx.numeric_cols
    categorical_cols = vctx.categorical_cols
    all_cols = vctx.all_cols
    tracked = vctx.tracked
    tp_min = vctx.tp_min
    tp_max = vctx.tp_max
    volume_col = vctx.volume_col
    size_col = vctx.size_col

    traits, spec, vis = _rail_view(vctx, vctx.view_mode.mode)
    merge_col = filter_rows.find_merge_column(numeric_cols)
    qc_flags = getattr(store, "available_qc_flags", None)
    edge_available = callable(qc_flags) and QC_EDGE in qc_flags()

    def gated(key: str, *children):
        """Wrap a gated field so the visibility callback can hide it (never remove it)."""
        return html.Div(list(children), id={"type": DV_MODAL, "key": key}, style=_shown(vis[key]))

    class_values = store.category_values("predicted_class") if traits.has_predictions else []
    options = control_options(numeric_cols, categorical_cols, all_cols, class_values)
    classifier_data = classifier_select_options(vctx.classifier_opts, cfg.project_root)
    # F4: default Y is the nuclear-volume column (matched by the gpu_volume_um3
    # substring, regardless of preprocessing suffix), falling back to the first
    # numeric column.
    default_primary_y = pick_default_y(numeric_cols)
    default_y = [default_primary_y] if default_primary_y else []
    default_chart_type, default_x = default_chart_controls(all_cols, numeric_cols, default_primary_y, tracked)
    # F32: the timelapse interval (minutes/frame) seeds the in-dashboard control,
    # read from the project's persisted analysis param (else 1.0 = per-frame). The
    # X-units toggle scales the timepoint axis by it when set to Minutes.
    default_interval_min = read_frame_interval_min(cfg.project_root)
    # F17: 3D zone-selection bounds come from the per-track centroid ranges.
    # tracks_in_zone reuses get_track_centroids_3d, whose output axis columns are
    # named centroid_{x,y,z}; derive each axis' slider bounds from that frame so
    # the zone box spans the actual centroid extent.
    centroids_df = store.get_track_centroids_3d()
    zone_axes: dict[str, dict] = {}
    for axis in ("x", "y", "z"):
        acol = f"centroid_{axis}"
        cols = getattr(centroids_df, "columns", [])
        if acol in cols and len(centroids_df):
            series = centroids_df[acol].dropna()
            if len(series):
                zone_axes[axis] = slider_bounds(float(series.min()), float(series.max()))

    data_children = [
        gated(
            "scene",
            _field(
                "Scene",
                dmc.Select(
                    id="dv-scene",
                    data=scene_options(vctx.scenes, spec.all_scenes, projects_rail.scene_labels(store)),
                    value=vctx.default_scene,
                    searchable=True,
                    clearable=False,
                    allowDeselect=False,
                    placeholder="Scene",
                ),
            ),
        ),
        dmc.Button(
            "Visualize in napari",
            id="dv-napari-btn",
            n_clicks=0,
            leftSection=DashIconify(icon="tabler:eye"),
            fullWidth=True,
            disabled=napari_disabled(vctx.default_scene),
        ),
        # napari opens one scene; on "All scenes" the button is disabled and this says why.
        dmc.Text(
            NAPARI_ALL_SCENES_HINT,
            id="dv-napari-hint",
            size="xs",
            c="dimmed",
            style=_shown(napari_disabled(vctx.default_scene)),
        ),
        # The plate-map editor: its button, the (portaled) modal, its save counter and
        # its download. Shown in the modes a plate map describes and for one project
        # at a time (rail_visibility), so hidden in tracking mode and in comparisons.
        gated("plate_map_editor", *plate_map_editor.components(vctx)),
    ]

    filter_children = [
        # The class and confidence controls always exist (their ids are stable
        # callback Inputs) but show only with predictions / confidence values;
        # hidden empty values map to "no filter" in build_filter_spec.
        gated(
            "class",
            _field(
                "Class",
                dmc.MultiSelect(
                    id="dv-class-filter",
                    data=options["dv-class-filter"],
                    value=[],
                    searchable=True,
                    clearable=True,
                    placeholder="All classes",
                ),
            ),
        ),
        gated(
            "confidence",
            _field(
                "Confidence",
                dmc.RangeSlider(id="dv-conf-filter", min=0.0, max=1.0, step=0.01, value=[0.0, 1.0]),
            ),
        ),
        # Whole timepoints only, and only on a timelapse.
        gated(
            "tp_filter",
            _field("Timepoint", dmc.RangeSlider(id="dv-tp-filter", **timepoint_slider_props(tp_min, tp_max))),
        ),
        # Feature filter rows (typed bounds, percentile presets, a mini histogram,
        # missing values, invert) added from the feature browser, and category filter
        # rows (several, ANDed with each other and the class chips). F1: a
        # merge-named column opens with an untouched row (the "merged object" filter).
        _field(
            "Feature and category filters",
            filter_rows.filter_rows(
                ROWS_PID, rows=filter_rows.initial_rows(store, ROWS_PID, [c for c in [merge_col] if c])
            ),
        ),
        dmc.Text("", id=FILTERS_DROPPED_ID, size="xs", c="orange", style=_WRAP_STYLE),
        # The v1 single category filter, parked hidden: the category rows above
        # replace it, and a saved view's category filter loads into a row. Its ids
        # stay mounted because presets and the assistant bridge still write them.
        html.Div(
            [
                dmc.Select(
                    id="dv-cat-filter-col",
                    data=options["dv-cat-filter-col"],
                    value=NONE_OPTION,
                    searchable=True,
                    clearable=False,
                ),
                dmc.MultiSelect(id="dv-cat-filter-vals", data=[], value=[], searchable=True, clearable=True),
            ],
            style=dict(_HIDDEN),
        ),
        dmc.Button(
            "Reset filters",
            id="dv-reset-filters",
            variant="light",
            color="gray",
            leftSection=DashIconify(icon="tabler:filter-off"),
            fullWidth=True,
        ),
    ]

    # F14/F15/F16: both rules FLAG objects: the size rule flags objects whose size
    # (volume, or area in 2-D) is N x above / below the median, and the min track
    # length flags the rows of shorter tracks. The QC mode hides the flagged rows or
    # shows only them. The size rule is OFF until a direction is picked.
    qc_children = [
        gated(
            "outlier",
            _field(
                "Size outlier rule",
                dmc.SegmentedControl(
                    id="dv-outlier-direction",
                    data=[
                        {"label": "Off", "value": "off"},
                        {"label": "Above", "value": "above"},
                        {"label": "Below", "value": "below"},
                        {"label": "Both", "value": "both"},
                    ],
                    value=QC_FILTER_DEFAULTS["outlier_direction"],
                    fullWidth=True,
                    size="xs",
                ),
            ),
            _field(
                f"Outlier factor (× median {'area' if size_col and size_col != volume_col else 'volume'})",
                dmc.Slider(
                    id="dv-outlier-factor",
                    min=1.5,
                    max=10.0,
                    step=0.1,
                    value=QC_FILTER_DEFAULTS["outlier_factor"],
                    mb=_MARKS_MB,
                    marks=[
                        {"value": 1.5, "label": "1.5"},
                        {"value": 2.5, "label": "2.5"},
                        {"value": 5.0, "label": "5"},
                        {"value": 10.0, "label": "10"},
                    ],
                ),
            ),
        ),
        gated(
            "min_track_length",
            _field(
                "Min track length",
                dmc.Slider(
                    id="dv-min-track-length",
                    min=1,
                    max=max(2, tp_max - tp_min + 1),
                    step=1,
                    value=QC_FILTER_DEFAULTS["min_track_length"],
                    mb=_MARKS_MB,
                    marks=[{"value": 1, "label": "1"}],
                ),
            ),
        ),
        # Objects whose bounding box touches the image border (hidden without
        # gpu_bbox_* columns, where the store cannot judge it). A Select, not a
        # SegmentedControl: one more SegmentedControl in this collapsed section set
        # off React 19's "Maximum update depth exceeded" on 2-4 of every 10 page loads
        # (0 of 14 with a Select), as each measures its indicator while hidden.
        html.Div(
            _field(
                "Edge objects",
                dmc.Select(
                    id="dv-qc-edge",
                    data=[
                        {"label": "Off", "value": "off"},
                        {"label": "Flag edge-touching objects", "value": "on"},
                    ],
                    value=QC_FILTER_DEFAULTS["qc_edge"],
                    allowDeselect=False,
                    clearable=False,
                    size="xs",
                ),
            ),
            style={} if edge_available else dict(_HIDDEN),
        ),
        _field(
            "QC mode",
            dmc.SegmentedControl(
                id="dv-qc-mode",
                data=[
                    {"label": "Hide flagged", "value": "exclude"},
                    {"label": "Show only flagged", "value": "show_only"},
                ],
                value=QC_FILTER_DEFAULTS["qc_mode"],
                fullWidth=True,
                size="xs",
            ),
        ),
        dmc.Button(
            "Export outliers (CSV)",
            id="dv-export-outliers-btn",
            n_clicks=0,
            variant="light",
            color="orange",
            leftSection=DashIconify(icon="tabler:alert-triangle"),
            fullWidth=True,
        ),
        dmc.Text(id="dv-export-outliers-status", size="xs", c="dimmed"),
    ]

    chart_children = [
        # F23: a searchable Select shows every chart type regardless of rail width.
        _field(
            "Type",
            dmc.Select(
                id="dv-chart-type",
                data=[{"label": ct, "value": ct} for ct in CHART_TYPES],
                value=default_chart_type,
                searchable=True,
                clearable=False,
                # Mantine deselects on a click of the picked option, which left no type and froze the chart.
                allowDeselect=False,
            ),
        ),
        # Each axis picker has a feature browser beside it (grouped, searchable by
        # short names): X and Color take the pick, Y adds it to its features.
        _field(
            "X axis",
            _with_browse(
                dmc.Select(
                    id="dv-x",
                    data=options["dv-x"],
                    value=default_x,
                    searchable=True,
                    clearable=False,
                    allowDeselect=False,
                ),
                "dv-x-browse",
                source="all",
            ),
        ),
        _field(
            "Y (features)",
            _with_browse(
                dmc.MultiSelect(
                    id="dv-y",
                    data=options["dv-y"],
                    value=default_y,
                    searchable=True,
                    clearable=False,
                    placeholder="Pick one or more features",
                ),
                "dv-y-browse",
            ),
        ),
        _field(
            "Color by",
            _with_browse(
                dmc.Select(
                    id="dv-color",
                    data=options["dv-color"],
                    value=vctx.default_color or NONE_OPTION,
                    searchable=True,
                    clearable=False,
                    allowDeselect=False,
                ),
                "dv-color-browse",
                columns=color_browse_columns(options),
            ),
        ),
        _field(
            "Facet by",
            dmc.Select(
                id="dv-facet",
                data=options["dv-facet"],
                value="track_id",
                searchable=True,
                clearable=False,
                allowDeselect=False,
            ),
        ),
        _field(
            "Marker size",
            dmc.Slider(
                id="dv-marker-size",
                min=2,
                max=20,
                step=1,
                value=6,
                mb=_MARKS_MB,
                marks=[
                    {"value": 2, "label": "2"},
                    {"value": 6, "label": "6"},
                    {"value": 12, "label": "12"},
                    {"value": 20, "label": "20"},
                ],
            ),
        ),
        # F13: fixed trellis column count. Panels keep a constant size; extra
        # facets extend the figure DOWNWARD and the right-pane scroll reveals them.
        gated(
            "trellis_cols",
            _field(
                "Trellis columns",
                dmc.NumberInput(
                    id="dv-trellis-cols",
                    value=ChartSpec().trellis_cols,
                    min=1,
                    max=12,
                    step=1,
                    clampBehavior="strict",
                    description="Fixed grid columns — panels keep their size; scroll for more rows",
                ),
            ),
        ),
        # F32: timelapse interval (min/frame) + X-units toggle. Switching X-units to
        # Minutes scales the timepoint axis by the interval (label "Time (min)") and
        # reports fit slopes in physical units (e.g. um^3/min).
        gated(
            "interval",
            _field(
                "Timelapse interval (min/frame)",
                dmc.NumberInput(
                    id="dv-interval-min",
                    value=default_interval_min,
                    min=0.0,
                    step=0.1,
                    decimalScale=4,
                    description="Minutes per frame — used when X-units is Minutes or Hours",
                ),
            ),
        ),
        gated(
            "x_units",
            _field(
                "X units (timepoint)",
                dmc.SegmentedControl(
                    id="dv-x-units",
                    data=[
                        {"label": "Frames", "value": "frames"},
                        {"label": "Minutes", "value": "minutes"},
                        {"label": "Hours", "value": "hours"},
                    ],
                    value="frames",
                    fullWidth=True,
                    size="xs",
                ),
            ),
        ),
        # F11: export the current chart. HTML always works; PNG/SVG need the
        # optional kaleido backend and degrade with a clear status message. Every
        # export writes into <project_root>/visualizations/exports/ AND triggers a
        # browser download; the status line reports the written path.
        _field(
            "Export chart",
            dmc.Group(
                [
                    dmc.Button(
                        "HTML",
                        id="dv-export-btn",
                        n_clicks=0,
                        variant="default",
                        leftSection=DashIconify(icon="tabler:file-code"),
                        style={"flex": 1},
                    ),
                    dmc.Button(
                        "PNG",
                        id="dv-export-png-btn",
                        n_clicks=0,
                        variant="default",
                        leftSection=DashIconify(icon="tabler:photo"),
                        style={"flex": 1},
                    ),
                    dmc.Button(
                        "SVG",
                        id="dv-export-svg-btn",
                        n_clicks=0,
                        variant="default",
                        leftSection=DashIconify(icon="tabler:vector"),
                        style={"flex": 1},
                    ),
                ],
                grow=True,
                gap="xs",
            ),
        ),
        dmc.Text(id="dv-export-status", size="xs", c="dimmed"),
    ]

    track_children = [
        gated(
            "max_tracks",
            _field(
                "Max tracks to plot",
                dmc.NumberInput(
                    id="dv-max-tracks",
                    value=DEFAULT_MAX_TRACKS,
                    min=1,
                    step=25,
                    max=500,
                    clampBehavior="strict",
                    description="Cap on line traces / trellis facets — raise to see more tracks",
                ),
            ),
        ),
        gated(
            "tracks",
            _field(
                "Tracks",
                dmc.MultiSelect(
                    id="dv-tracks",
                    data=[],
                    value=[],
                    searchable=True,
                    clearable=True,
                    placeholder="All tracks — type a track id to find one",
                    description="Search any of the scene's tracks by id; pick one or more to isolate them",
                ),
            ),
        ),
        # F6: 3D spatial selection — clicking a scatter3d point selects that track;
        # "Add" expands the selection to the K spatially nearest tracks (KNN on
        # per-track centroids) and cross-filters all plots + pushes to napari.
        gated(
            "nn",
            _field(
                "± N nearest neighbours",
                dmc.Group(
                    [
                        dmc.NumberInput(
                            id="dv-nn-k",
                            value=5,
                            min=1,
                            max=50,
                            step=1,
                            clampBehavior="strict",
                            style={"flex": 1},
                        ),
                        dmc.Button(
                            "Add",
                            id="dv-nn-add",
                            n_clicks=0,
                            size="sm",
                            variant="light",
                            leftSection=DashIconify(icon="tabler:affiliate"),
                        ),
                    ],
                    gap="xs",
                    wrap="nowrap",
                ),
            ),
        ),
        # F26/F17: 3D mode. "Trajectory" (the DEFAULT) plots one continuous path per
        # track; "Mean" one point per track at its mean centroid; "Time" per-object
        # centroids at the selected timepoint so the slider/Play animate through time.
        gated(
            "3d_mode",
            _field(
                "3D mode",
                dmc.SegmentedControl(
                    id="dv-3d-mode",
                    data=[
                        {"label": "Trajectory", "value": "trajectory"},
                        {"label": "Mean", "value": "mean"},
                        {"label": "Time", "value": "time"},
                    ],
                    value="trajectory",
                    fullWidth=True,
                ),
            ),
        ),
        # F17: 3D playback. In Time mode, a timepoint slider plus a Play toggle
        # (driving a dcc.Interval) steps the per-object centroids through time.
        gated(
            "3d_timepoint",
            _field(
                "3D timepoint",
                dmc.Group(
                    [
                        dmc.Slider(
                            id="dv-3d-timepoint",
                            min=tp_min,
                            max=tp_max,
                            step=1,
                            value=tp_min,
                            style={"flex": 1},
                        ),
                        dmc.Switch(
                            id="dv-3d-play",
                            checked=False,
                            onLabel=DashIconify(icon="tabler:player-pause", width=14),
                            offLabel=DashIconify(icon="tabler:player-play", width=14),
                            size="md",
                            color="indigo",
                        ),
                    ],
                    gap="xs",
                    wrap="nowrap",
                ),
            ),
        ),
        # The centroids of the UNSELECTED tracks as grey, semi-transparent context
        # dots behind the colored selection. Off by default.
        gated(
            "unselected_3d",
            _field(
                "Unselected centroids (3D)",
                dmc.Stack(
                    [
                        dmc.Checkbox(
                            id="dv-3d-show-unselected",
                            checked=False,
                            label="Grey context dots",
                            size="xs",
                        ),
                        dmc.Slider(
                            id="dv-3d-unselected-opacity",
                            min=0.05,
                            max=1.0,
                            step=0.05,
                            value=0.3,
                            mb=_MARKS_MB,
                            marks=[{"value": 0.3, "label": "0.3"}, {"value": 1.0, "label": "1"}],
                        ),
                    ],
                    gap=4,
                ),
            ),
        ),
        # F17: zone selection. Plotly 3D has no box/lasso, so x/y/z RangeSliders
        # define a 3D bounding box whose tracks become the selection. All three
        # sliders ALWAYS exist (stable callback States); an axis with no centroid
        # data is hidden (an unbounded None/None in the zone).
        gated(
            "zone",
            *(
                html.Div(
                    _field(
                        f"Zone {axis.upper()}",
                        dmc.RangeSlider(
                            id=f"dv-zone-{axis}",
                            min=zone_axes.get(axis, {}).get("min", 0.0),
                            max=zone_axes.get(axis, {}).get("max", 1.0),
                            step=zone_axes.get(axis, {}).get("step", 1.0),
                            value=zone_axes.get(axis, {}).get("value", [0.0, 1.0]),
                        ),
                    ),
                    style={} if axis in zone_axes else dict(_HIDDEN),
                )
                for axis in ("x", "y", "z")
            ),
            dmc.Button(
                "Select zone",
                id="dv-zone-select",
                n_clicks=0,
                size="sm",
                variant="light",
                leftSection=DashIconify(icon="tabler:box"),
                fullWidth=True,
                style={} if zone_axes else dict(_HIDDEN),
            ),
        ),
        # F72: MP4 playback rate, a SLOW default so per-track movies don't race past.
        gated(
            "mp4",
            dmc.Group(
                [
                    dmc.Button(
                        "Export MP4 (selected track)",
                        id="dv-mp4-btn",
                        n_clicks=0,
                        variant="default",
                        leftSection=DashIconify(icon="tabler:movie"),
                        style={"flex": 1},
                    ),
                    dmc.NumberInput(
                        id="dv-mp4-fps",
                        label="FPS",
                        value=MP4_FPS_DEFAULT,
                        min=MP4_FPS_MIN,
                        max=MP4_FPS_MAX,
                        step=1,
                        size="xs",
                        style={"width": 80},
                    ),
                ],
                gap="xs",
                align="flex-end",
                wrap="nowrap",
            ),
            dmc.Text(id="dv-mp4-status", size="xs", c="dimmed"),
        ),
    ]

    # F39: WHICH classifier run drives predicted_class / confidence (newest first;
    # changing it rebuilds the store). Labels are short (model + run date); the
    # tooltip holds the selected run's full path. F40: compared runs are merged as
    # per-run class__<run> columns for per-panel colouring.
    classifier_children = [
        gated(
            "classifier",
            _field(
                "Classifier",
                dmc.Tooltip(
                    dmc.Select(
                        id="dv-classifier",
                        data=classifier_data,
                        value=vctx.active_primary,
                        searchable=True,
                        clearable=False,
                        allowDeselect=False,
                        placeholder="Prediction run",
                        description="Which classifier run drives predicted_class / confidence",
                    ),
                    id="dv-classifier-tooltip",
                    label=classifier_full_path(vctx.active_primary, cfg.project_root),
                    multiline=True,
                    w=360,
                    position="right",
                    withArrow=True,
                    openDelay=400,
                ),
            ),
            dmc.Text(
                active_classifier_text(vctx.active_primary, vctx.active_extras),
                id="dv-classifier-status",
                size="xs",
                c="dimmed",
                style=_WRAP_STYLE,
            ),
        ),
        gated(
            "compare",
            _field(
                "Compare classifiers",
                dmc.MultiSelect(
                    id="dv-compare-classifiers",
                    data=classifier_data,
                    value=vctx.active_extras,
                    searchable=True,
                    clearable=True,
                    placeholder="Add runs to compare",
                    description="Merge other runs for side-by-side per-panel coloring",
                ),
            ),
        ),
    ]

    # Rail width: the SegmentedControl (Narrow/Wide/Wider) gives quick PRESET widths
    # and F70's drag handle on the rail's right edge resizes continuously. Both feed
    # one px store (dv-navbar-px) that _toggle_navbar maps to the AppShell navbar
    # width (single owner of dv-appshell.navbar — Dash forbids two writers).
    advanced_children = [
        _field(
            "Rail width",
            dmc.SegmentedControl(
                id="dv-navbar-width",
                data=[
                    {"label": "Narrow", "value": "narrow"},
                    {"label": "Wide", "value": "wide"},
                    {"label": "Wider", "value": "wider"},
                ],
                value="wide",
                fullWidth=True,
                size="xs",
            ),
        ),
    ]

    qc_text, qc_color = qc_badge(
        QC_FILTER_DEFAULTS["outlier_direction"], QC_FILTER_DEFAULTS["min_track_length"], QC_FILTER_DEFAULTS["qc_mode"]
    )
    section_titles = {
        "qc": dmc.Group(
            [
                dmc.Text("Quality control", size="sm", fw=700),
                dmc.Badge(qc_text, id="dv-qc-badge", color=qc_color, variant="light", size="sm"),
            ],
            justify="space-between",
            gap="xs",
            wrap="nowrap",
            pr="xs",
        ),
    }
    section_children = {
        "projects": [gated("datasets", *projects_rail.components(vctx))],
        "data": data_children,
        "filters": filter_children,
        "qc": qc_children,
        "chart": chart_children,
        "tracks": track_children,
        "classifier": classifier_children,
        "advanced": advanced_children,
    }
    shown_sections = section_visibility(vis)
    accordion = dmc.Accordion(
        [
            dmc.AccordionItem(
                [
                    dmc.AccordionControl(section_titles.get(section.key) or dmc.Text(section.title, size="sm", fw=700)),
                    dmc.AccordionPanel(dmc.Stack(section_children[section.key], gap="sm")),
                ],
                value=section.key,
                id={"type": DV_RAIL_SECTION, "key": section.key},
                style=_shown(shown_sections[section.key]),
            )
            for section in RAIL_SECTIONS
        ],
        id=RAIL_ACCORDION_ID,
        multiple=True,
        value=[s.key for s in RAIL_SECTIONS if s.opened],
        chevronPosition="right",
        # The open sections survive a page reload.
        persistence=True,
        persistence_type="local",
        styles={
            "control": {"paddingLeft": 4, "paddingRight": 4},
            "label": {"paddingTop": 10, "paddingBottom": 10},
            "content": {"paddingLeft": 6, "paddingRight": 12},
        },
    )

    # F70: a thin draggable handle pinned to the navbar's right edge. The clientside
    # drag callback (below) updates the AppShell navbar CSS var live while dragging
    # (clamped NAVBAR_MIN_PX..NAVBAR_MAX_PX) and writes the final px into
    # dv-navbar-px on release so the server reconciles dv-appshell.navbar.
    rail_resizer = html.Div(
        id="dv-rail-resizer",
        title="Drag to resize the rail",
        style={
            "position": "absolute",
            "top": 0,
            "right": 0,
            "width": "6px",
            "height": "100%",
            "cursor": "col-resize",
            "zIndex": 200,
            # A faint hairline so the handle is discoverable without dominating.
            "background": "linear-gradient(to right, transparent, var(--mantine-color-default-border))",
        },
    )

    navbar = dmc.AppShellNavbar(
        id="dv-navbar",
        p="sm",
        # F73: do NOT override the navbar's position. Mantine's AppShell gives the
        # navbar ``position: fixed`` so it sits BESIDE the main area; forcing
        # ``position: relative`` STACKED it above <main>. ``position: fixed`` is
        # itself a valid containing block for the absolutely-positioned resizer.
        children=dmc.Stack(
            [
                # The sections scroll inside the rail so every filter row is
                # reachable instead of clipped.
                dmc.ScrollArea(accordion, type="hover", style={"flex": "1 1 auto", "minHeight": 0}),
                rail_resizer,
                # F70: px width store fed by the SegmentedControl (preset) and the
                # drag handle; the single Input the server _toggle_navbar reconciles.
                dcc.Store(id="dv-navbar-px", data=NAVBAR_WIDTHS["wide"]),
            ],
            gap="sm",
            style={"height": "100%", "overflowY": "auto"},
        ),
    )
    return [navbar]


def register(app, vctx: ViewerContext) -> None:
    """Register the rail's callbacks."""
    from dash import ALL, Input, Output, State, callback, clientside_callback, ctx, no_update

    store = vctx.store
    cfg = vctx.cfg
    tp_reset = timepoint_slider_props(vctx.tp_min, vctx.tp_max)["value"]

    # One server callback owns the AppShell navbar config (collapse + width) since
    # Dash forbids two callbacks writing the same Output. The burger toggles
    # collapse; F70: the px width comes from dv-navbar-px (fed by BOTH the Rail-width
    # SegmentedControl preset and the right-edge drag handle), clamped server-side.
    @callback(
        Output("dv-appshell", "navbar"),
        Input("dv-burger", "opened"),
        Input("dv-navbar-px", "data"),
        State("dv-appshell", "navbar"),
    )
    def _toggle_navbar(opened, width_px, navbar_cfg):
        navbar_cfg["collapsed"] = {"desktop": not opened, "mobile": not opened}
        navbar_cfg["width"] = clamp_navbar_width(width_px)
        return navbar_cfg

    # F70: the Rail-width SegmentedControl preset maps to a px width in the shared
    # store (NAVBAR_WIDTHS); a clientside callback keeps it instant.
    clientside_callback(
        f"""
        (key) => {{
            const widths = {{"narrow": {NAVBAR_WIDTHS["narrow"]}, "wide": {NAVBAR_WIDTHS["wide"]}, "wider": {NAVBAR_WIDTHS["wider"]}}};
            return widths[key] || {NAVBAR_WIDTHS["wide"]};
        }}
        """,
        Output("dv-navbar-px", "data", allow_duplicate=True),
        Input("dv-navbar-width", "value"),
        prevent_initial_call=True,
    )

    # F70: drag the navbar's right-edge handle to resize the rail. On mousedown the
    # handler attaches mousemove/mouseup listeners; mousemove sets the AppShell
    # navbar CSS var live (clamped NAVBAR_MIN_PX..NAVBAR_MAX_PX) for a smooth drag,
    # and mouseup writes the final px into dv-navbar-px so the server reconciles
    # dv-appshell.navbar. Guarded so the listeners are wired only once.
    clientside_callback(
        f"""
        (handleId) => {{
            const MIN = {NAVBAR_MIN_PX}, MAX = {NAVBAR_MAX_PX};
            const handle = document.getElementById('dv-rail-resizer');
            const navbar = document.getElementById('dv-navbar');
            if (!handle || !navbar || handle.dataset.bfsResizeWired) {{
                return window.dash_clientside.no_update;
            }}
            handle.dataset.bfsResizeWired = '1';
            const clamp = (v) => Math.max(MIN, Math.min(MAX, Math.round(v)));
            const setVar = (px) => document.documentElement.style.setProperty('--app-shell-navbar-width', px + 'px');
            let dragging = false;
            const onMove = (e) => {{
                if (!dragging) return;
                const left = navbar.getBoundingClientRect().left;
                setVar(clamp(e.clientX - left));
                e.preventDefault();
            }};
            const onUp = (e) => {{
                if (!dragging) return;
                dragging = false;
                document.body.style.userSelect = '';
                const left = navbar.getBoundingClientRect().left;
                const px = clamp(e.clientX - left);
                const store = window.dash_clientside.set_props;
                if (store) {{ store('dv-navbar-px', {{data: px}}); }}
            }};
            handle.addEventListener('mousedown', (e) => {{
                dragging = true;
                document.body.style.userSelect = 'none';
                e.preventDefault();
            }});
            document.addEventListener('mousemove', onMove);
            document.addEventListener('mouseup', onUp);
            return window.dash_clientside.no_update;
        }}
        """,
        Output("dv-rail-resizer", "title"),
        Input("dv-rail-resizer", "id"),
    )

    # The feature and category filter rows, reading the other filters from the
    # collected filter state; and the Browse buttons beside the axis pickers.
    filter_rows.register(app, filter_rows_wiring(vctx))
    feature_browser.register(app, browse_targets_ctx(store))

    # The scene's track list, for the scene the filter state resolved (All scenes:
    # every track). Unchanged options are not re-sent.
    @callback(
        Output("dv-tracks", "data"),
        Input(FILTER_STATE_ID, "data"),
        State("dv-tracks", "data"),
        prevent_initial_call=True,
    )
    def _update_track_options(filter_data, current):
        state = FilterState.from_store(filter_data) or FilterState()
        options = _dropdown_options([str(t) for t in store.track_ids(state.scene)])
        return no_update if options == current else options

    def _rebuild_store_source(primary_name, extra_names):
        """Rebuild the backing store for a new classifier selection (F39/F40).

        Re-discovers the project's artifacts with ``predictions_name`` (the PRIMARY
        run driving ``predicted_class``/``confidence``) and
        ``extra_predictions_names`` (additional runs merged as
        ``class__<run>`` comparison columns), builds a fresh
        :class:`TrackDataStore`, and swaps it into the proxy in place so every
        callback sees the new merged columns. Returns ``True`` on a successful
        swap. A store without ``swap`` (e.g. a plain test store) or a missing
        project root is a no-op (``False``) — the selection still drives the
        per-panel coloring, but the merge isn't rebuilt.
        """
        swap = getattr(store, "swap", None)
        if not callable(swap) or not cfg.project_root:
            return False
        from bfs2.analytics.track_data import TrackDataStore, discover_sources

        sources = discover_sources(
            cfg.project_root,
            predictions_name=_normalize_dropdown(primary_name),
            extra_predictions_names=list(extra_names or []),
        )
        swap(TrackDataStore(sources))
        return True

    # Each column picker's value and the filter rows (rebuild_reset_outputs): a picker
    # or a filter row on a column a rebuilt store dropped is reset or removed in the
    # response that bumps dv-store-rev.
    reset_outputs = rebuild_reset_outputs()

    # F39/F40: changing the PRIMARY classifier or the COMPARE set rebuilds the
    # backing store (re-merging predictions → new class__<run> columns) and bumps
    # dv-store-rev so the figure/table/KPI/lineage callbacks (and the rail's own
    # visibility + options refresh) re-query the new store AFTER the swap. The
    # status text reports the active run(s); the tooltip the primary run's path.
    # A picker or a filter row on a column the new store dropped (a compared run's
    # class__/conf__) is reset or removed in the same response. Runs the store reads
    # already (a page reload's _seed_classifier_from_store) need no rebuild. A swap
    # records the store generation it swapped in, so the heartbeat
    # (projects_rail._refresh_on_store_swap) does not take it for an outside swap and
    # bump dv-store-rev again: that second bump re-queried every view and, as a view
    # change, cleared a panel's dropped-column note the rebuild had just drawn.
    @callback(
        Output("dv-store-rev", "data"),
        Output("dv-classifier-status", "children"),
        Output("dv-classifier-tooltip", "label"),
        Output(projects_rail.STORE_GEN_ID, "data", allow_duplicate=True),
        *reset_outputs,
        Input("dv-classifier", "value"),
        Input("dv-compare-classifiers", "value"),
        State("dv-store-rev", "data"),
        *rebuild_reset_states(),
        prevent_initial_call=True,
    )
    def _select_classifier(primary_name, extra_names, rev, *states):
        current = store_holds_runs(getattr(store, "sources", None), primary_name, extra_names)
        swapped = not current and _rebuild_store_source(primary_name, extra_names)
        return (
            int(rev or 0) + 1,
            active_classifier_text(primary_name, extra_names),
            classifier_full_path(_normalize_dropdown(primary_name), cfg.project_root),
            projects_rail.store_generation(store) if swapped else no_update,
            *(rebuild_resets(store, states) if current or swapped else (no_update,) * len(reset_outputs)),
        )

    # A page reload gets the layout built at launch, whose Classifier and Compare
    # pickers show the launch runs while the store may read others (a run picked
    # since, the runs an "Update Data Viewer" kept). Once per page load (the picker's
    # own id never changes), show the store's runs; _select_classifier then finds the
    # store reading them and rebuilds nothing. A comparison keeps each project's run.
    @callback(
        Output("dv-classifier", "value", allow_duplicate=True),
        Output("dv-compare-classifiers", "value", allow_duplicate=True),
        Input("dv-classifier", "id"),
        State("dv-classifier", "value"),
        State("dv-compare-classifiers", "value"),
        prevent_initial_call="initial_duplicate",
    )
    def _seed_classifier_from_store(_picker_id, primary_name, extra_names):
        if projects_rail.is_multi_project(store):
            return no_update, no_update
        primary, extras = classifier_picks_from_store(getattr(store, "sources", None), primary_name, extra_names)
        return (no_update if primary is None else primary), (no_update if extras is None else extras)

    # A saved plate map (the editor bumps its counter) rebuilds the store with the
    # same classifier runs, so the per-scene metadata join picks the sidecar up, and
    # bumps dv-store-rev: every view re-queries, and _refresh_rail refreshes the
    # axis, colour, facet and category option lists with the new Metadata_* columns.
    # A picker or a filter row on a Metadata_* column the save removed is reset or
    # removed in the same response, and the store generation is recorded as for a
    # classifier switch, so the heartbeat does not refresh the views a second time.
    @callback(
        Output("dv-store-rev", "data", allow_duplicate=True),
        Output(projects_rail.STORE_GEN_ID, "data", allow_duplicate=True),
        *reset_outputs,
        Input(plate_map_editor.REV_STORE_ID, "data"),
        State("dv-classifier", "value"),
        State("dv-compare-classifiers", "value"),
        State("dv-store-rev", "data"),
        *rebuild_reset_states(),
        prevent_initial_call=True,
    )
    def _rebuild_after_plate_map(_saved, primary_name, extra_names, rev, *states):
        if not _rebuild_store_source(primary_name, extra_names):
            return (no_update,) * (2 + len(reset_outputs))
        return (int(rev or 0) + 1, projects_rail.store_generation(store), *rebuild_resets(store, states))

    # A plate-map tile click picks its scene in the scene picker; clearing the tile
    # goes back to "All scenes" where the picker offers it.
    @callback(
        Output("dv-scene", "value", allow_duplicate=True),
        Input(plate_map_panel.SELECTED_STORE_ID, "data"),
        State("dv-scene", "data"),
        prevent_initial_call=True,
    )
    def _scene_from_plate_map(selection, options):
        scene = scene_from_plate_selection(selection, [o.get("value") for o in options or []])
        return no_update if scene is None else scene

    # The ONE visibility callback. A store rebuild (dv-store-rev) can change what the
    # data supports (predictions, confidence) and every column / value list, and a
    # view-mode change (dv-mode-resolved) which fields the mode shows and whether the
    # scene picker offers "All scenes", so it re-derives the traits and refreshes the
    # gated fields, the sections and the option lists together, and the Color
    # browser's list with them (read as a State, so rewriting it fires nothing).
    # Gated fields are only hidden, never removed. The layout is built in the launch
    # mode, so the callback does not run on load.
    @callback(
        Output({"type": DV_MODAL, "key": ALL}, "style"),
        Output({"type": DV_RAIL_SECTION, "key": ALL}, "style"),
        Output("dv-scene", "data"),
        *(Output(cid, "data") for cid in _REFRESHED_OPTIONS),
        Output(COLOR_BROWSE_CONFIG_ID, "data"),
        Input("dv-store-rev", "data"),
        Input("dv-mode-resolved", "data"),
        State(COLOR_BROWSE_CONFIG_ID, "data"),
        prevent_initial_call=True,
    )
    def _refresh_rail(_store_rev, mode_data, browse_config):
        refreshed = rail_refresh(
            vctx,
            [o["id"]["key"] for o in ctx.outputs_list[0]],
            [o["id"]["key"] for o in ctx.outputs_list[1]],
            mode_from_store(mode_data, vctx.view_mode.mode),
        )
        browse = color_browse_columns(dict(zip(_REFRESHED_OPTIONS, refreshed[3:], strict=True)))
        browse_update = (
            {**browse_config, "columns": browse}
            if isinstance(browse_config, Mapping) and browse_config.get("columns") != browse
            else no_update
        )
        return (*refreshed, browse_update)

    # The Quality control section starts collapsed, so its header badge says
    # whether a QC rule is filtering the views.
    @callback(
        Output("dv-qc-badge", "children"),
        Output("dv-qc-badge", "color"),
        Input("dv-outlier-direction", "value"),
        Input("dv-min-track-length", "value"),
        Input("dv-qc-mode", "value"),
        Input("dv-qc-edge", "value"),
        prevent_initial_call=True,
    )
    def _update_qc_badge(direction, min_track_length, qc_mode, qc_edge):
        return qc_badge(direction, min_track_length, qc_mode, qc_edge)

    # F1/F3: when a category-filter COLUMN is chosen, populate its value
    # MultiSelect with that column's distinct values (and reveal it); clearing the
    # column hides + empties the value picker so it contributes no filter.
    # REVIEW-MED3: when a view config is being restored, the column change carries a
    # pending set of category VALUES (dv-cat-vals-pending); re-apply those that are
    # valid for the column so a loaded preset reproduces the category filter (the
    # pending store is consumed/cleared so a later manual column change clears as
    # usual).
    @callback(
        Output("dv-cat-filter-vals", "data"),
        Output("dv-cat-filter-vals", "value"),
        Output("dv-cat-filter-vals", "style"),
        Output("dv-cat-vals-pending", "data"),
        Input("dv-cat-filter-col", "value"),
        State("dv-cat-vals-pending", "data"),
        prevent_initial_call=True,
    )
    def _update_cat_filter_values(col, pending):
        norm = _normalize_dropdown(col)
        if not norm:
            return [], [], dict(_HIDDEN), None
        valid = [str(v) for v in store.category_values(norm)]
        restored = [str(v) for v in (pending or []) if str(v) in valid]
        return _dropdown_options(valid), restored, {}, None

    @callback(
        Output("dv-class-filter", "value"),
        Output("dv-tp-filter", "value"),
        Output("dv-conf-filter", "value"),
        Output("dv-tracks", "value"),
        Output("dv-cat-filter-col", "value"),
        Output("dv-outlier-factor", "value"),
        Output("dv-outlier-direction", "value"),
        Output("dv-min-track-length", "value"),
        Output("dv-qc-edge", "value"),
        Output("dv-qc-mode", "value"),
        Output(OBJECT_KEYS_ID, "data", allow_duplicate=True),
        Output(filter_rows.fr_id("restore", ROWS_PID), "data", allow_duplicate=True),
        Output(NUMERIC_SPEC_ID, "data", allow_duplicate=True),
        Output(CATEGORICAL_SPEC_ID, "data", allow_duplicate=True),
        Input("dv-reset-filters", "n_clicks"),
        prevent_initial_call=True,
    )
    def _reset_filters(_n):
        # Clear class chips + restore the timepoint/confidence sliders to their
        # full ranges, clear dv-tracks so a prior click-isolation is released (reset
        # returns to ALL tracks, not the one isolated track), clear the v1 category
        # filter column (its values clear via the cascade), restore the QC controls
        # (F14-F16) to their open defaults (outlier and edge rules off, Hide flagged),
        # drop the object selection and remove every feature and category filter row.
        # The rows' published predicates are cleared in this same response, so the
        # filter state changes once and every view redraws once.
        qc = QC_FILTER_DEFAULTS
        return (
            [],
            list(tp_reset),
            [0.0, 1.0],
            [],
            NONE_OPTION,
            qc["outlier_factor"],
            qc["outlier_direction"],
            qc["min_track_length"],
            qc["qc_edge"],
            qc["qc_mode"],
            None,
            [],
            [],
            [],
        )
