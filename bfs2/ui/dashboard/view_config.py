"""View configs: presets, the saved default view, and applying a config to the controls.

:func:`view_config_outputs` resolves the output tuple that applies a view config, so
anything that sets a whole view (the preset Load, the launch default, a view-mode
switch, the assistant bridge) goes through one function. Every config it applies is
first adapted to the view mode (:func:`bfs2.ui.dashboard.modes.sanitize_view_config`),
and the default view is kept per mode (``__default__:<mode>``).
"""

from __future__ import annotations

import ntpath
import uuid
from collections.abc import Callable, Iterable, Mapping
from pathlib import PureWindowsPath
from typing import Any

from bfs2.analytics.presets import delete_preset, import_preset, load_presets, save_preset
from bfs2.analytics.track_plots import pick_default_y
from bfs2.ui.dashboard import projects_rail
from bfs2.ui.dashboard.context import (
    NONE_OPTION,
    PRIMARY_LINEAGE_PANEL_ID,
    PRIMARY_PANEL_IDS,
    ViewerContext,
    _dropdown_options,
    _normalize_dropdown,
)
from bfs2.ui.dashboard.embedding_panel import PANEL_TYPE as EMBEDDING_TYPE
from bfs2.ui.dashboard.embedding_panel import merge_embedding_settings, normalize_settings, panel_id_for
from bfs2.ui.dashboard.filter_spec_builder import QC_FILTER_DEFAULTS, slider_bounds
from bfs2.ui.dashboard.filter_state import (
    CATEGORICAL_SPEC_ID,
    NUMERIC_SPEC_ID,
    ROWS_PID,
    NumericRow,
    category_rows,
    numeric_rows,
)
from bfs2.ui.dashboard.kpi_row import KPI_SETTINGS_ID
from bfs2.ui.dashboard.kpi_row import KPI_SETTINGS_KEY as KPI_VIEW_KEY
from bfs2.ui.dashboard.mode_state import lineage_allowed, mode_from_store
from bfs2.ui.dashboard.modes import (
    MODE_SPECS,
    VIEW_CONFIG_SCHEMA,
    ViewMode,
    adaptation_notice,
    default_preset_key,
    default_view_config,
    is_default_preset_name,
    sanitize_view_config,
)
from bfs2.ui.dashboard.panels import (
    EMBEDDING_MODEL_KEY,
    NO_BIN,
    PANEL_CLASSIFIER_DEFAULT,
    PANEL_DEFAULT_H,
    PANEL_DEFAULT_W,
    PANEL_TYPES,
    VALID_PANEL_MODEL_TYPES,
    _normalize_bin,
    clear_dropped_columns,
    even_tile_layout,
    merge_panel_classifiers,
    merge_panels_with_primaries,
    panel_config_map,
    panel_type_map,
    sync_layout,
)
from bfs2.ui.dashboard.plate_map_panel import MODEL_KEY as PLATE_MAP_MODEL_KEY
from bfs2.ui.dashboard.plate_map_panel import PANEL_TYPE as PLATE_MAP_TYPE

__all__ = [
    "clamp_timepoint",
    "components",
    "extra_panels_from_view_config",
    "filter_rows_from_view_config",
    "filters_from_view_config",
    "fit_settings_from_view_config",
    "kpi_settings_from_view_config",
    "layout_from_view_config",
    "loaded_view_config",
    "migrate_view_config_filters",
    "mode_default_view_config",
    "numeric_filters_from_preset",
    "numeric_filters_from_view_config",
    "numeric_filters_to_preset",
    "panel_classifiers_from_config",
    "panels_from_view_config",
    "preset_from_controls",
    "preset_to_control_values",
    "qc_reset_notice",
    "register",
    "resolve_classifier_restore",
    "saved_default_view",
    "serialize_view_config",
    "stamp_embedding_restores",
    "strip_forced_lineage",
    "published_filter_rows",
    "v1_numeric_windows",
    "view_config_outputs",
    "view_rows_outputs",
    "view_settings_states",
    "visible_preset_names",
]


# The ordered set of control values a preset captures (F12). Each entry maps a
# stable preset key to the Dash control id whose ``value`` it serializes/restores.
# REVIEW-MED3: a preset must reproduce the FULL filtered view, so beyond the
# chart/scene controls it also captures the generalized category-filter VALUES
# (``cat_filter_vals``) and the whole QC block (outlier rule + direction,
# min-track-length, QC mode). The per-feature numeric range filters are
# pattern-matching components, so they are serialized separately under the
# :data:`NUMERIC_FILTERS_KEY` (see :func:`numeric_filters_to_preset`).
# The view settings after ``qc_mode`` (time units and interval, the classifier runs,
# the 3D mode and timepoint, the lineage view) are part of the view too: a preset
# that left them out reloaded with whatever the session happened to show.
PRESET_CONTROL_IDS: dict[str, str] = {
    "scene": "dv-scene",
    "chart_type": "dv-chart-type",
    "x": "dv-x",
    "y": "dv-y",
    "color_by": "dv-color",
    "facet_by": "dv-facet",
    "marker_size": "dv-marker-size",
    "trellis_cols": "dv-trellis-cols",
    "max_tracks": "dv-max-tracks",
    "tracks": "dv-tracks",
    "class_filter": "dv-class-filter",
    "tp_filter": "dv-tp-filter",
    "conf_filter": "dv-conf-filter",
    "cat_filter_col": "dv-cat-filter-col",
    "cat_filter_vals": "dv-cat-filter-vals",
    "outlier_factor": "dv-outlier-factor",
    "outlier_direction": "dv-outlier-direction",
    "min_track_length": "dv-min-track-length",
    "qc_edge": "dv-qc-edge",
    "qc_mode": "dv-qc-mode",
    "x_units": "dv-x-units",
    "interval_min": "dv-interval-min",
    "primary_classifier": "dv-classifier",
    "compare_classifiers": "dv-compare-classifiers",
    "three_d_mode": "dv-3d-mode",
    "three_d_timepoint": "dv-3d-timepoint",
    "lineage_view": "dv-lineage-view",
}
PRESET_CONTROL_KEYS = tuple(PRESET_CONTROL_IDS)

# REVIEW-MED3: the v1 preset key of the per-feature numeric range filters, a
# ``{column: [lo, hi]}`` map of the old slider rows. Read on load only: it is
# migrated into feature filter rows (:func:`filter_rows_from_view_config`).
NUMERIC_FILTERS_KEY = "numeric_filters"

# The filter rows a view saves: the feature filter rows as FilterSpec v2 numeric
# predicates and the category filter rows as ``{"column", "values", "exclude"}``.
NUMERIC_ROWS_KEY = "numeric"
CATEGORY_ROWS_KEY = "categorical"

# Version stamped on every saved view config, under FILTERS_VERSION_KEY. Version 2
# fixed the QC block's polarity (before it, "Exclude" showed ONLY the outliers and
# the outlier rule was always on), so an unversioned config has its QC block reset
# on load (:func:`migrate_view_config_filters`).
FILTERS_VERSION_KEY = "filters_version"
FILTERS_VERSION = 2


QC_PRESET_KEYS = tuple(QC_FILTER_DEFAULTS)

# The curve-fit card's settings in a view config (fit_panel.fit_settings_from_controls):
# mode, models, grouping, readouts and options, never the fitted results. The fit
# card restores them when the view is loaded; the dv-fit-settings store holds them.
FIT_SETTINGS_KEY = "fit"
FIT_SETTINGS_STORE_ID = "dv-fit-settings"


# F30: the reserved preset name under which "Set as default" stores the current
# view config; auto-loaded on the dashboard's initial render so the user does not
# rebuild the layout each session.
DEFAULT_PRESET_NAME = "__default__"


def numeric_filters_to_preset(numeric_filters: list[tuple[str, float, float]] | None) -> dict[str, list[float]]:
    """Serialize the per-feature numeric range filters into a preset map (pure, REVIEW-MED3).

    Turns ``(column, lo, hi)`` windows (:func:`v1_numeric_windows` of the feature
    filter rows) into the v1 JSON-able ``{column: [lo, hi]}`` map, which readers that
    predate the rows (the assistant's view tools, older viewers) understand.
    Malformed entries (missing column or a non-2-element range) are skipped; a later
    duplicate column overwrites an earlier one.
    """
    out: dict[str, list[float]] = {}
    for entry in numeric_filters or []:
        try:
            col, lo, hi = entry
        except (TypeError, ValueError):
            continue
        if not col:
            continue
        out[str(col)] = [float(lo), float(hi)]
    return out


def numeric_filters_from_preset(preset: dict | None) -> dict[str, list[float]]:
    """Restore the per-feature numeric range filters from a view config (pure, REVIEW-MED3).

    Reads the :data:`NUMERIC_FILTERS_KEY` block (written by
    :func:`numeric_filters_to_preset`) back into a ``{column: [lo, hi]}`` map, which a
    load migrates into feature filter rows (:func:`filter_rows_from_view_config`).
    Tolerates a missing block, non-dict values, and malformed ranges (those entries
    are dropped).
    """
    block = (preset or {}).get(NUMERIC_FILTERS_KEY)
    if not isinstance(block, dict):
        return {}
    out: dict[str, list[float]] = {}
    for col, rng in block.items():
        if not col or not isinstance(rng, (list, tuple)) or len(rng) != 2:
            continue
        try:
            out[str(col)] = [float(rng[0]), float(rng[1])]
        except (TypeError, ValueError):
            continue
    return out


def _upload_file_name(filename: Any, default: str = "imported_view.json") -> str:
    """``filename`` when it is a plain file name every OS can create, else ``default`` (pure).

    The browser sends an upload's file name, and a crafted request can make it anything (``../x``,
    ``C:x``, an absolute path, ``CON``). It may name the imported preset (``import_preset`` names a
    bare config after the file), so a plain one is kept, but a name with a path in it (Windows
    rules on every OS) or a device name is never used.
    """
    name = str(filename or "")
    if not name or name == ".." or PureWindowsPath(name).name != name or ntpath.isreserved(name):
        return default
    return name


def visible_preset_names(names: Iterable[str]) -> list[str]:
    """The preset names the Views menu lists: sorted, without any ``__default__`` view (pure)."""
    return sorted(str(n) for n in names if not is_default_preset_name(n))


def saved_default_view(presets: Mapping[str, Any], mode: ViewMode) -> tuple[dict | None, str | None]:
    """The saved default view to open ``mode`` with, and its preset name (pure).

    ``__default__:<mode>`` first, then the legacy ``__default__`` saved before
    defaults were kept per mode; ``(None, None)`` when neither holds a view.
    """
    for name in (default_preset_key(mode), DEFAULT_PRESET_NAME):
        config = presets.get(name)
        if isinstance(config, dict) and config:
            return config, name
    return None, None


def mode_default_view_config(vctx: ViewerContext, mode: ViewMode) -> dict:
    """The built-in default view of ``mode`` on this project (:func:`bfs2.ui.dashboard.modes.default_view_config`).

    A plate opens on "All scenes" wherever the rail's scene picker offers it (more than one scene),
    and a comparison of several projects on the Dataset colour.
    """
    config = default_view_config(
        MODE_SPECS[mode],
        # The store's traits now: a plate map saved this session can add dose_response.
        vctx.store.dataset_traits(),
        numeric_cols=vctx.numeric_cols,
        primary_y=pick_default_y(vctx.numeric_cols),
        registered_panel_types=PANEL_TYPES,
        all_scenes=len(vctx.scenes) > 1,
    )
    return projects_rail.with_dataset_colour(config, vctx.store)


def strip_forced_lineage(config: dict | None, include_lineage: bool) -> dict:
    """Drop the primary lineage a config saved before view modes could not leave out (pure).

    Such a config (no ``mode`` key) always carried the lineage panel, so removing it
    in a mode without tracking is expected, not something to announce; a config
    saved in a mode keeps it for :func:`~bfs2.ui.dashboard.modes.sanitize_view_config`
    to remove with a note.
    """
    config = dict(config or {})
    layout = config.get("layout")
    if include_lineage or "mode" in config or not isinstance(layout, list):
        return config
    config["layout"] = [
        item
        for item in layout
        if not (isinstance(item, dict) and (item.get("i") or item.get("id")) == PRIMARY_LINEAGE_PANEL_ID)
    ]
    return config


def preset_from_controls(values: dict) -> dict:
    """Serialize the current control values into a JSON-able preset dict (F12).

    ``values`` maps each :data:`PRESET_CONTROL_KEYS` key to its control's current
    value. Only known keys are kept (so an unrelated key can't bloat the preset),
    and values are passed through unchanged (all are already JSON-serializable
    scalars/lists). Missing keys are dropped rather than stored as ``None`` so a
    later :func:`preset_to_control_values` leaves those controls untouched.
    """
    return {k: values[k] for k in PRESET_CONTROL_KEYS if k in values and values[k] is not None}


def preset_to_control_values(preset: dict) -> dict:
    """Restore a preset dict to a ``{key: value}`` map for the controls (F12).

    The inverse of :func:`preset_from_controls`: keeps only recognized
    :data:`PRESET_CONTROL_KEYS` so a hand-edited/foreign preset can't inject
    arbitrary control values. Keys absent from the preset are omitted (the caller
    leaves those controls at their current value).
    """
    preset = preset or {}
    return {k: preset[k] for k in PRESET_CONTROL_KEYS if k in preset}


def qc_reset_notice(label: str, note: str) -> str:
    """The preset notice for a loaded view whose QC block was reset (pure).

    ``note`` is the explanation :func:`migrate_view_config_filters` returns (what
    was reset and why); ``label`` names the view ("Preset “x”", "The saved default
    view") so the user knows which one the notice is about.
    """
    return f"{label} was saved by an older Data Viewer. {note}"


def resolve_classifier_restore(
    saved_primary: str | None,
    saved_compare: list[str] | None,
    current_primary: str | None,
    current_compare: list[str] | None,
    valid_names: list[str],
) -> tuple[str | None, list[str] | None]:
    """Decide which classifier selections a loaded view changes (pure).

    Setting ``dv-classifier`` or ``dv-compare-classifiers`` rebuilds the store,
    and Dash re-fires every callback on a prop a response sets, even to an equal
    value. So the primary run is returned only when the project still has it and
    it differs from the current one, and the compare set (runs the project no
    longer has are dropped) only when it differs from the current set. ``None``
    means "leave that control alone"; a saved view without the key is ``None``.
    """
    valid = {str(n) for n in valid_names}
    primary = _normalize_dropdown(saved_primary)
    primary_out = primary if primary in valid and primary != _normalize_dropdown(current_primary) else None
    compare_out: list[str] | None = None
    if isinstance(saved_compare, (list, tuple)):
        kept = [str(n) for n in saved_compare if str(n) in valid]
        if set(kept) != {str(n) for n in (current_compare or [])}:
            compare_out = kept
    return primary_out, compare_out


def clamp_timepoint(value: Any, lo: int, hi: int) -> int | None:
    """Round a restored timepoint and clamp it onto ``[lo, hi]`` (pure); None if not a number."""
    try:
        tp = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return max(int(lo), min(int(hi), tp))


def panel_classifiers_from_config(config: dict | None) -> dict[str, str]:
    """Extract the ``{panel_id: classifier}`` map from a view config (pure, F69).

    The mirror of :func:`merge_panel_classifiers`: reads each restored panel's
    ``classifier`` (via :func:`panels_from_view_config`) into a map the Load
    callback drives back into the per-panel ``dv-panel-classifier`` widgets, so a
    loaded/shared view restores each panel's classifier override. Panels with the
    default sentinel are INCLUDED (so the widget is explicitly reset to default on
    load); id-less entries are skipped.
    """
    out: dict[str, str] = {}
    for panel in panels_from_view_config(config):
        pid = panel.get("id")
        if pid:
            out[str(pid)] = panel.get("classifier") or PANEL_CLASSIFIER_DEFAULT
    return out


def serialize_view_config(
    panels: list[dict] | None,
    current_layout: list[dict] | None,
    controls: dict | None,
    numeric_filters: list | None = None,
    *,
    category_filters: list | None = None,
    column_range: Callable[[str], tuple[float, float]] | None = None,
    mode: str | None = None,
    dims: str | None = None,
    fit: dict | None = None,
    kpi: dict | None = None,
    columns: Iterable[str] | None = None,
) -> dict:
    """Serialize the FULL dashboard view into a shareable config dict (pure, F24).

    The config captures BOTH the panel layout (each panel's plot type and its
    grid position/size) AND the filter/control settings, so a collaborator who
    loads it sees the same panels + filters without re-setting anything::

        {
          "layout": [{"i": "panel-1", "type": "scatter", "x": 0, "y": 0, "w": 6, "h": 8}, ...],
          "filters": {<PRESET_CONTROL_KEYS subset>, "numeric": [<predicate>, ...], "categorical": [...]},
          "filters_version": FILTERS_VERSION,
        }

    ``numeric_filters`` are the feature filter rows' published predicates (the
    ``dvfr-spec`` list; v1 ``(column, lo, hi)`` triples are converted) and
    ``category_filters`` the category rows' (``dvfr-cspec``). With ``column_range``
    (the store's) the value rows a v1 window can express also go under the v1
    :data:`NUMERIC_FILTERS_KEY` map, open sides filled with the column's range, for
    readers that only know that map (the assistant's view tools, older viewers);
    a load reads ``numeric`` when it is there.

    The ``layout`` merges the panel MODEL (id + type) with the live grid geometry
    via :func:`sync_layout` so positions/sizes reflect the user's latest
    drag/resize. ``filters`` keeps only recognized control keys
    (:func:`preset_from_controls`) PLUS — for REVIEW-MED3 — the per-feature
    numeric range filters under :data:`NUMERIC_FILTERS_KEY` (via
    :func:`numeric_filters_to_preset`), so a loaded/shared config reproduces the
    SAME filtered view (category values + QC block live in ``controls``; numeric
    ranges come from ``numeric_filters``). The result is JSON-serializable and
    round-trips through :func:`panels_from_view_config` /
    :func:`layout_from_view_config` / :func:`filters_from_view_config`.

    The config is stamped with :data:`FILTERS_VERSION` (under
    :data:`FILTERS_VERSION_KEY`) so a later load can tell it from a view saved
    while the QC values were applied inverted (:func:`migrate_view_config_filters`).
    With ``mode`` (the view mode it was saved in) it also carries ``mode``, ``dims``
    and ``schema``, so a load in another mode can say what it adapted. ``fit`` (the
    curve-fit card's settings, from the ``dv-fit-settings`` store) is kept under
    :data:`FIT_SETTINGS_KEY` and ``kpi`` (the KPI strip's cards and assay settings,
    the ``dv-kpi-settings`` store) under :data:`KPI_VIEW_KEY`. A plate-map panel's
    item also carries its settings (its ``pmp-config``) under ``plate_map``, and an
    embedding panel's item its settings (``dv-embed-config``, folded into the panel
    model by :func:`~bfs2.ui.dashboard.embedding_panel.merge_embedding_settings`)
    under ``embedding``.

    With ``columns`` (the store's), a panel's own X / Y / Color, or its "Color by
    classifier" run, on a column the store no longer has is saved cleared
    (:func:`~bfs2.ui.dashboard.panels.clear_dropped_columns`): the panel draws the
    rail's column there with a note, and the saved view does not keep the name.
    """
    if columns is not None:
        primary = (controls or {}).get("primary_classifier")
        cleared = clear_dropped_columns(panels, columns, primary_classifier=primary, classifiers=True)
        panels = panels if cleared is None else cleared
    geom = {item["i"]: item for item in sync_layout(panels, current_layout)}
    type_by_id = panel_type_map(panels)
    cfg_by_id = panel_config_map(panels)
    layout: list[dict] = []
    for panel in panels or []:
        pid = str(panel.get("id"))
        g = geom.get(pid, {"x": 0, "y": 0, "w": PANEL_DEFAULT_W, "h": PANEL_DEFAULT_H})
        # F65/F66/F68/F69: the per-panel AXIS + classifier config
        # (x/y/color/binning/classifier) lives under cfg_* keys so it never collides
        # with the grid GEOMETRY x/y. An old config without these restores with
        # global-defaulted axes and the default classifier sentinel (back-compat).
        pcfg = cfg_by_id.get(pid, {})
        layout.append(
            {
                "i": pid,
                "type": type_by_id.get(pid, "line"),
                "x": int(g.get("x", 0)),
                "y": int(g.get("y", 0)),
                "w": int(g.get("w", PANEL_DEFAULT_W)),
                "h": int(g.get("h", PANEL_DEFAULT_H)),
                "cfg_x": pcfg.get("x"),
                "cfg_y": pcfg.get("y"),
                "cfg_color_by": pcfg.get("color_by"),
                "cfg_classifier": pcfg.get("classifier", PANEL_CLASSIFIER_DEFAULT),
                "x_bin": pcfg.get("x_bin", dict(NO_BIN)),
                "y_bin": pcfg.get("y_bin", dict(NO_BIN)),
            }
        )
        # A plate-map panel's own settings (its pmp-config, kept in the panel model).
        if isinstance(panel.get(PLATE_MAP_MODEL_KEY), dict):
            layout[-1][PLATE_MAP_MODEL_KEY] = dict(panel[PLATE_MAP_MODEL_KEY])
        # An embedding panel's settings, normalized (a load's restore token is not a setting).
        if isinstance(panel.get(EMBEDDING_MODEL_KEY), dict):
            layout[-1][EMBEDDING_MODEL_KEY] = normalize_settings(panel[EMBEDDING_MODEL_KEY])
    filters = preset_from_controls(controls or {})
    rows = numeric_rows(_numeric_row_dicts(numeric_filters))
    if rows:
        filters[NUMERIC_ROWS_KEY] = [row.to_dict() for row in rows]
    if column_range is not None:
        nf = numeric_filters_to_preset(v1_numeric_windows(rows, column_range))
        if nf:
            filters[NUMERIC_FILTERS_KEY] = nf
    categorical = [row.to_dict() for row in category_rows(category_filters)]
    if categorical:
        filters[CATEGORY_ROWS_KEY] = categorical
    config: dict[str, Any] = {"layout": layout, "filters": filters, FILTERS_VERSION_KEY: FILTERS_VERSION}
    if mode:
        config.update(mode=mode, dims=dims, schema=VIEW_CONFIG_SCHEMA)
    if isinstance(fit, dict) and fit:
        config[FIT_SETTINGS_KEY] = dict(fit)
    if isinstance(kpi, dict) and kpi:
        config[KPI_VIEW_KEY] = dict(kpi)
    return config


def fit_settings_from_view_config(config: dict | None) -> dict | None:
    """The curve-fit settings a view config carries (its :data:`FIT_SETTINGS_KEY` block), or ``None`` (pure)."""
    block = (config or {}).get(FIT_SETTINGS_KEY) if isinstance(config, dict) else None
    return dict(block) if isinstance(block, dict) and block else None


def kpi_settings_from_view_config(config: dict | None) -> dict | None:
    """The KPI strip settings a view config carries (its :data:`KPI_VIEW_KEY` block), or ``None`` (pure).

    The block is a ``dv-kpi-settings`` payload (``{"cards": {mode: [...]}, "settings": {...}}``); a view
    saved without one leaves the strip as it is.
    """
    block = (config or {}).get(KPI_VIEW_KEY) if isinstance(config, dict) else None
    return dict(block) if isinstance(block, dict) and block else None


def loaded_view_config(
    presets: Mapping[str, Any],
    trigger: Any,
    *,
    selected: str | None = None,
    mode: ViewMode | None = None,
    applied: Any = None,
    applied_trigger: str | None = None,
) -> dict | None:
    """The view config a view load applies, for the settings restored beside it (pure).

    ``trigger`` is the id of the Input that fired: the preset Load button
    (``dv-preset-load``: the ``selected`` preset), ``applied_trigger`` (the assistant
    bridge's applied-command store: ``applied["config"]``), or anything else (the
    launch bootstrap, a view-mode switch): ``mode``'s saved default view. ``None``
    when that view holds nothing.
    """
    if trigger == "dv-preset-load":
        config = presets.get(selected) if selected else None
    elif applied_trigger is not None and trigger == applied_trigger:
        config = applied.get("config") if isinstance(applied, Mapping) else None
    elif mode is not None:
        config, _name = saved_default_view(presets, mode)
    else:
        config = None
    return dict(config) if isinstance(config, Mapping) else None


def view_settings_states() -> tuple:
    """The States a saved view reads beside the controls: the fit card's and the KPI strip's
    settings, then every embedding panel's settings and their ids."""
    from dash import ALL, State

    return (
        State(FIT_SETTINGS_STORE_ID, "data"),
        State(KPI_SETTINGS_ID, "data"),
        State(panel_id_for("config", ALL), "data"),
        State(panel_id_for("config", ALL), "id"),
    )


def stamp_embedding_restores(panels: Iterable[Mapping[str, Any]], token: str) -> list[dict]:
    """``panels`` with each embedding panel's saved settings stamped with a load ``token`` (pure).

    The grid keeps a mounted panel whose item signature did not change
    (:func:`~bfs2.ui.dashboard.panel_render.grid_item_signature`), and an embedding
    panel's signature is taken over its settings. The token makes every load rebuild
    the embedding panels it restores, so loading the same view again after the user
    changed a panel's settings restores them; :func:`normalize_settings` drops it.
    """
    out = []
    for panel in panels:
        entry = dict(panel)
        settings = entry.get(EMBEDDING_MODEL_KEY)
        if entry.get("type") == EMBEDDING_TYPE and isinstance(settings, Mapping):
            entry[EMBEDDING_MODEL_KEY] = {**normalize_settings(settings), "restore": token}
        out.append(entry)
    return out


def panels_from_view_config(config: dict | None) -> list[dict]:
    """Restore the panel MODEL list from a view config (pure, F24).

    Reads the config's ``layout`` (written by :func:`serialize_view_config`) into
    the ``[{"id", "type", "x", "y", "color_by", "x_bin", "y_bin"}, ...]`` panel
    list the grid rebuilds from. Entries with no id are skipped and an
    unrecognized type falls back to ``"line"`` so a hand-edited / foreign config
    can never inject a panel the renderer doesn't handle. An older (F12)
    flat-control preset with no ``layout`` yields ``[]``.

    F65/F66/F68/F69: the per-panel AXIS + classifier config is restored from the
    serialized ``cfg_x`` / ``cfg_y`` / ``cfg_color_by`` / ``cfg_classifier`` /
    ``x_bin`` / ``y_bin`` keys (kept distinct from the grid GEOMETRY ``x`` /
    ``y``). An older config without these restores each entry with
    ``x``/``y``/``color_by`` = ``None``, unbinned axes, and the default classifier
    sentinel; the figure callbacks then default those from the global controls via
    :func:`normalize_panels`. A plate-map or embedding panel also gets back the
    settings saved with it (``plate_map`` / ``embedding``).
    """
    panels: list[dict] = []
    for item in (config or {}).get("layout") or []:
        if not isinstance(item, dict):
            continue
        pid = item.get("i") or item.get("id")
        if not pid:
            continue
        ptype = item.get("type", "line")
        if ptype not in VALID_PANEL_MODEL_TYPES:
            ptype = "line"
        panels.append(
            {
                "id": str(pid),
                "type": str(ptype),
                "x": item.get("cfg_x"),
                "y": item.get("cfg_y"),
                "color_by": item.get("cfg_color_by"),
                "classifier": item.get("cfg_classifier") or PANEL_CLASSIFIER_DEFAULT,
                "x_bin": _normalize_bin(item.get("x_bin")),
                "y_bin": _normalize_bin(item.get("y_bin")),
            }
        )
        if ptype == PLATE_MAP_TYPE and isinstance(item.get(PLATE_MAP_MODEL_KEY), dict):
            panels[-1][PLATE_MAP_MODEL_KEY] = dict(item[PLATE_MAP_MODEL_KEY])
        if ptype == EMBEDDING_TYPE and isinstance(item.get(EMBEDDING_MODEL_KEY), dict):
            panels[-1][EMBEDDING_MODEL_KEY] = normalize_settings(item[EMBEDDING_MODEL_KEY])
    return panels


def extra_panels_from_view_config(config: dict | None) -> list[dict]:
    """Restore only the EXTRA (palette-added) panels from a view config (REVIEW-MED4).

    The two PRIMARY panels live in a static grid and are never stored in the
    ``dv-panels`` model, so loading a saved view must drive ONLY the extras into
    that store. This drops the reserved primary ids (:data:`PRIMARY_PANEL_IDS`)
    from :func:`panels_from_view_config`, preserving order, so a loaded config
    restores the extra panels without ever duplicating a primary singleton.
    """
    return [p for p in panels_from_view_config(config) if p.get("id") not in PRIMARY_PANEL_IDS]


def layout_from_view_config(config: dict | None) -> list[dict]:
    """Restore the DashGridLayout ``itemLayout`` from a view config (pure, F24).

    Maps the config's ``layout`` to the ``{"i", "x", "y", "w", "h"}`` grid items
    the component positions from (dropping the panel ``type``, which lives in the
    panel model). Skips entries with no id; coerces geometry to ints with sane
    defaults so a partial config still lays out.
    """
    out: list[dict] = []
    for item in (config or {}).get("layout") or []:
        if not isinstance(item, dict):
            continue
        pid = item.get("i") or item.get("id")
        if not pid:
            continue
        out.append(
            {
                "i": str(pid),
                "x": int(item.get("x", 0)),
                "y": int(item.get("y", 0)),
                "w": int(item.get("w", PANEL_DEFAULT_W)),
                "h": int(item.get("h", PANEL_DEFAULT_H)),
            }
        )
    return out


def filters_from_view_config(config: dict | None) -> dict:
    """Restore the filter/control values from a view config (pure, F24).

    Reads the config's ``filters`` block back into a ``{key: value}`` control map
    (only recognized :data:`PRESET_CONTROL_KEYS`, via
    :func:`preset_to_control_values`). Falls back to treating the WHOLE config as
    a flat control dict when it has no ``filters`` block — so an older (F12)
    preset (just control values, no layout) still restores its filters.
    """
    config = config or {}
    block = config.get("filters")
    if isinstance(block, dict):
        return preset_to_control_values(block)
    return preset_to_control_values(config)


def migrate_view_config_filters(config: dict | None) -> tuple[dict, str | None]:
    """Reset the QC block of a view config saved before :data:`FILTERS_VERSION` 2 (pure).

    Before version 2 the store applied the QC block with the opposite polarity to
    its labels ("Exclude" kept only the outliers) and dropped every row with a
    NULL size, so an old config's QC values do not mean what they say. Rather than
    guess what the user saw, an unversioned config that carries any QC value
    other than :data:`QC_FILTER_DEFAULTS` has those keys reset to the defaults
    (rule off, hide flagged) and is stamped with the current version.

    Returns ``(config, note)``: a copy of the config (the stored preset is never
    mutated) and a user-facing note, or ``None`` when nothing was reset. A
    versioned config, or one without a QC block (e.g. the built-in default), is
    returned unchanged with no note. Handles both the ``{"layout", "filters"}``
    shape and the older flat (F12) preset.
    """
    config = dict(config or {})
    version = config.get(FILTERS_VERSION_KEY)
    if isinstance(version, int) and version >= FILTERS_VERSION:
        return config, None
    nested = isinstance(config.get("filters"), dict)
    block = dict(config["filters"]) if nested else config
    stale = [k for k, default in QC_FILTER_DEFAULTS.items() if k in block and block[k] != default]
    if not stale:
        return config, None
    block.update(QC_FILTER_DEFAULTS)
    if nested:
        config["filters"] = block
    config[FILTERS_VERSION_KEY] = FILTERS_VERSION
    note = (
        "Its QC settings were saved before the QC filter fix, when they acted the opposite way "
        "to their labels, so they were reset: outlier rule off, min track length 1, QC mode "
        "Hide flagged. Set them again and save the view to keep them."
    )
    return config, note


def numeric_filters_from_view_config(config: dict | None) -> dict[str, list[float]]:
    """Restore the per-feature numeric range filters from a view config (pure, REVIEW-MED3).

    Pulls the :data:`NUMERIC_FILTERS_KEY` block from the config's ``filters``
    section (or the flat config, for an older preset) via
    :func:`numeric_filters_from_preset`, yielding the v1 ``{column: [lo, hi]}`` map
    (the assistant's view tools read it; the viewer loads ``filters.numeric`` rows
    when a config has them).
    """
    config = config or {}
    block = config.get("filters")
    source = block if isinstance(block, dict) else config
    return numeric_filters_from_preset(source)


def _numeric_row_dicts(items: Iterable | None) -> list[Any]:
    """Feature filter predicates as dicts; a v1 ``(column, lo, hi)`` triple becomes a value row."""
    out: list[Any] = []
    for item in items or []:
        if isinstance(item, (Mapping, NumericRow)):
            out.append(item)
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            column, lo, hi = item
            out.append({"column": column, "lo": lo, "hi": hi, "mode": "value"})
    return out


def v1_numeric_windows(
    rows: Iterable[NumericRow], column_range: Callable[[str], tuple[float, float]]
) -> list[tuple[str, float, float]]:
    """The ``(column, lo, hi)`` v1 windows of the rows a v1 slider row could express (pure but for ``column_range``).

    A value row that keeps missing values or is inverted, and a percentile row, have
    no v1 window and are left out; an open side becomes the column's end.
    """
    out = []
    for row in rows:
        if row.mode != "value" or row.include_missing or row.invert or (row.lo is None and row.hi is None):
            continue
        cmin, cmax = column_range(row.column)
        out.append((row.column, cmin if row.lo is None else row.lo, cmax if row.hi is None else row.hi))
    return out


def _v1_row(column: str, window: list[float], column_range: Callable[[str], tuple[float, float]] | None) -> dict:
    """A v1 slider window as a value row; a window at the slider's ends (v1: no clause) is an untouched row."""
    lo, hi = float(window[0]), float(window[1])
    if column_range is not None:
        bounds = slider_bounds(*column_range(column))
        half_step = bounds["step"] / 2.0
        if lo <= bounds["min"] + half_step and hi >= bounds["max"] - half_step:
            return {"column": column, "lo": None, "hi": None, "mode": "value"}
    return {"column": column, "lo": lo, "hi": hi, "mode": "value"}


def filter_rows_from_view_config(
    config: dict | None,
    column_range: Callable[[str], tuple[float, float]] | None = None,
    columns: Iterable[str] | None = None,
) -> tuple[list[dict], list[str]]:
    """The filter rows a view config restores, and the columns it names that this project lacks (pure).

    Returns the ``dvfr-restore`` list: the feature filter rows (``filters.numeric``,
    else the v1 ``{column: [lo, hi]}`` map migrated into value rows, a window at the
    v1 slider's ends becoming an untouched row as v1 applied no clause for it), then
    the category rows (``filters.categorical`` plus the v1 single category filter,
    ``cat_filter_col``/``cat_filter_vals``). With ``columns`` a row on a column the
    project does not have is dropped and its column reported.
    """
    config = config or {}
    block = config.get("filters")
    source: Mapping[str, Any] = block if isinstance(block, dict) else config
    if NUMERIC_ROWS_KEY in source:
        saved = source.get(NUMERIC_ROWS_KEY)
    else:
        saved = [_v1_row(c, w, column_range) for c, w in numeric_filters_from_preset(dict(source)).items()]
    numeric = [row.to_dict() for row in numeric_rows(saved)]
    cats = [row.to_dict() for row in category_rows(source.get(CATEGORY_ROWS_KEY))]
    legacy_col, legacy_vals = _normalize_dropdown(source.get("cat_filter_col")), source.get("cat_filter_vals")
    cats += [row.to_dict() for row in category_rows([{"column": legacy_col, "values": legacy_vals or []}])]
    rows = [*numeric, *cats]
    if columns is None:
        return rows, []
    known = {str(c) for c in columns}
    dropped = list(dict.fromkeys(str(r["column"]) for r in rows if str(r["column"]) not in known))
    return [r for r in rows if str(r["column"]) in known], dropped


def published_filter_rows(
    rows: Iterable[Mapping[str, Any]], column_range: Callable[[str], tuple[float, float]] | None = None
) -> tuple[list[dict], list[dict]]:
    """``(dvfr-spec, dvfr-cspec)``: what the rows rebuilt from ``rows`` will publish (pure but for ``column_range``).

    A value bound at or beyond its column's range is an open side (as the row
    normalizes it) and a row with no bound publishes nothing, so a load can write the
    rows' predicates in the same response as everything else and the filter state
    changes once.
    """
    numeric: list[dict] = []
    for row in numeric_rows([r for r in rows if "values" not in r]):
        lo, hi = row.lo, row.hi
        if row.mode == "value":
            if lo is not None and hi is not None and lo > hi:
                lo, hi = hi, lo
            if column_range is not None:
                cmin, cmax = column_range(row.column)
                lo = None if lo is not None and lo <= cmin else lo
                hi = None if hi is not None and hi >= cmax else hi
        if lo is None and hi is None:
            continue
        numeric.append(row._replace(lo=lo, hi=hi).to_dict())
    cats = [row.to_dict() for row in category_rows([r for r in rows if "values" in r])]
    return numeric, cats


def _names_filter_rows(config: Mapping[str, Any]) -> bool:
    """True when a view config names the filter rows (any of their keys, even with no rows)."""
    block = config.get("filters")
    source = block if isinstance(block, Mapping) else config
    return any(key in source for key in (NUMERIC_ROWS_KEY, CATEGORY_ROWS_KEY, NUMERIC_FILTERS_KEY))


def view_rows_outputs() -> tuple:
    """The filter-row Outputs a view config drives, in :func:`view_config_outputs` order.

    The rows' restore list, then the feature and category predicates they publish
    (written with the rest of the view so the filter state changes once).
    """
    from dash import Output

    restore = {"type": "dvfr-restore", "pid": ROWS_PID}
    return (
        Output(restore, "data", allow_duplicate=True),
        Output(NUMERIC_SPEC_ID, "data", allow_duplicate=True),
        Output(CATEGORICAL_SPEC_ID, "data", allow_duplicate=True),
    )


# Order of the scalar control outputs applied from a view config (shared by
# Load and the F30 default bootstrap). The category VALUES are applied through
# dv-cat-vals-pending instead, after the column's options are repopulated.
_LOAD_ORDER = tuple(k for k in PRESET_CONTROL_KEYS if k != "cat_filter_vals")


def view_config_outputs(
    vctx: ViewerContext,
    config,
    *,
    force_even=False,
    clear_numeric=True,
    current_classifier=None,
    current_compare=None,
    label="This view",
    mode: ViewMode | None = None,
    preset_name: str | None = None,
    current_scene: Any = None,
):
    """Resolve the full output tuple that applies ``config`` to the dashboard.

    Returns the scalar control values (in :data:`_LOAD_ORDER`), then the v1
    category-filter values pending store (always ``no_update``: a saved category
    filter loads into a category row), the filter rows' restore list
    (:func:`filter_rows_from_view_config`) with the feature and category predicates
    those rows publish (:func:`published_filter_rows`), the FULL unified panel set,
    the grid ``currentLayout``, and the preset notice (its text and its ``hide``
    flag) — restoring the COMPLETE
    filtered view (REVIEW-MED3) plus the saved/even layout (F35). _render_grid
    folds that currentLayout into the grid's itemLayout when the panels change.
    Missing keys map to ``no_update`` so a partial / older flat preset leaves
    those controls as-is.

    F35: ``dv-panels`` now holds the FULL panel model, so the config's EXTRA
    panels (a saved config stores the extras + primaries; older ones stored only
    extras) are re-merged with the two primary singletons FIRST
    (:func:`merge_panels_with_primaries`) so the unified grid always has the
    editable chart + lineage, with the main chart's saved right-click overrides.

    F64: the grid OPENS evenly tiled. ``force_even`` (the built-in minimal default
    — no user-saved layout) lays every panel out via :func:`even_tile_layout`; a
    saved preset instead restores its own geometry (falling back to an even tile if
    it carried none).

    ``clear_numeric`` (Load) rebuilds the numeric filter rows from the config
    even when it has none, so rows added since are cleared rather than kept. A
    view saved before FILTERS_VERSION 2 has its QC block reset to
    :data:`QC_FILTER_DEFAULTS` by :func:`migrate_view_config_filters` and the
    notice explains it (``label`` names the view in it); otherwise the notice
    is hidden. The classifier runs are set only when the project still has
    them and they differ from ``current_classifier`` / ``current_compare``
    (setting them rebuilds the store); the 3D timepoint is clamped onto the
    project's range.

    The config is adapted to ``mode`` (default: the launch mode) first: panels and
    chart types the mode does not offer, hidden controls and columns this project
    lacks are dropped (:func:`~bfs2.ui.dashboard.modes.sanitize_view_config`), and
    the lineage is left out where the mode parks it. What was adapted joins the
    notice, naming ``preset_name``. ``current_scene`` is the scene picker's value: the
    picker stays on it, where the mode still offers it, when the config's scene is not.
    """
    from dash import no_update

    tp_min, tp_max = vctx.tp_min, vctx.tp_max
    _valid_classifiers = [str(o["value"]) for o in vctx.classifier_opts]
    mode = mode or vctx.view_mode.mode
    # The store's traits and columns NOW: a saved plate map rebuilds the store with new
    # Metadata_* columns (and dose_response), which the launch-time vctx never sees.
    traits = vctx.store.dataset_traits()
    include_lineage = lineage_allowed(mode, traits)
    # A partial config that names the filter rows (an assistant's change) sets them even
    # to none: removing the last row is a change too. Read before sanitize drops empty lists.
    names_rows = _names_filter_rows(config or {})
    config, qc_note = migrate_view_config_filters(config)
    from bfs2.ui.dashboard.rail import scene_options

    config, mode_notes = sanitize_view_config(
        strip_forced_lineage(config, include_lineage),
        MODE_SPECS[mode],
        traits,
        columns=list(vctx.store.all_columns()),
        registered_panel_types=PANEL_TYPES,
        # What the scene picker offers in this mode, so it never ends on a value it lacks.
        scenes=[o["value"] for o in scene_options(vctx.store.scenes(), MODE_SPECS[mode].all_scenes)],
        current_scene=current_scene,
    )
    values = filters_from_view_config(config)
    primary, compare = resolve_classifier_restore(
        values.pop("primary_classifier", None),
        values.pop("compare_classifiers", None),
        current_classifier,
        current_compare,
        _valid_classifiers,
    )
    if primary is not None:
        values["primary_classifier"] = primary
    if compare is not None:
        values["compare_classifiers"] = compare
    if "three_d_timepoint" in values:
        tp = clamp_timepoint(values.pop("three_d_timepoint"), tp_min, tp_max)
        if tp is not None:
            values["three_d_timepoint"] = tp
    # The filter rows: the feature rows (a v1 numeric map migrates into value rows)
    # and the category rows, the v1 single category filter included. They restore
    # with the predicates they will publish, so the filter state changes once.
    rows, dropped = filter_rows_from_view_config(config, vctx.store.column_range, vctx.store.all_columns())
    if _normalize_dropdown(values.get("cat_filter_col")):
        values["cat_filter_col"] = NONE_OPTION
    values.pop("cat_filter_vals", None)
    scalars = [values.get(k, no_update) for k in _LOAD_ORDER]
    cat_pending: Any = no_update
    restore_out: Any = rows if (rows or clear_numeric or names_rows) else no_update
    spec_out: Any = no_update
    cspec_out: Any = no_update
    if restore_out is not no_update:
        spec_out, cspec_out = published_filter_rows(rows, vctx.store.column_range)
    # Each embedding panel the view restores is rebuilt from its saved settings, even
    # where the grid already shows that panel id (stamp_embedding_restores).
    extras = stamp_embedding_restores(extra_panels_from_view_config(config), uuid.uuid4().hex[:12])
    # F69: the full restored panel list carries each panel's saved classifier
    # (and the primaries' config too); pass the primaries so the main chart's
    # classifier and right-click overrides are restored, and the extras keep
    # their config verbatim.
    all_panels = panels_from_view_config(config)
    primaries = [p for p in all_panels if p.get("id") in PRIMARY_PANEL_IDS]
    # Always set panels (primaries + extras) when the config carries a layout, so
    # loading a layout-less primary view clears any leftover extra panels.
    has_layout = bool(config.get("layout"))
    panels_out: Any = (
        merge_panels_with_primaries(extras, primaries, include_lineage=include_lineage) if has_layout else no_update
    )
    layout_out: Any = no_update
    if has_layout:
        ids = [str(p["id"]) for p in (panels_out or []) if p.get("id")]
        if ids:
            # currentLayout the grid opens at: an even tile for the builtin default,
            # the preset's own geometry otherwise. _render_grid (firing on the
            # dv-panels change) reads this and folds it into the grid itemLayout.
            layout_out = (
                even_tile_layout(ids) if force_even else (layout_from_view_config(config) or even_tile_layout(ids))
            )
    lines = [qc_reset_notice(label, qc_note) if qc_note else ""]
    lines.append(adaptation_notice(preset_name or DEFAULT_PRESET_NAME, config.get("mode"), mode_notes))
    if dropped:
        lines.append(f"Filters on columns this project does not have were left out: {', '.join(dropped)}.")
    text = " ".join(line for line in lines if line)
    return (*scalars, cat_pending, restore_out, spec_out, cspec_out, panels_out, layout_out, text, not text)


def components(vctx: ViewerContext) -> list:
    """The preset notice above the grid (hidden until a loaded view needs explaining)."""
    import dash_mantine_components as dmc

    # The preset notice is hidden until a loaded view needs explaining: a view
    # saved by an older build gets its QC block reset (migrate_view_config_filters),
    # and a view saved in another view mode is adapted to this one.
    preset_notice = dmc.Alert(
        "",
        id="dv-preset-notice",
        title="Loaded view adjusted",
        color="yellow",
        withCloseButton=True,
        hide=True,
    )
    return [preset_notice]


def register(app, vctx: ViewerContext) -> None:
    """Register preset save/delete/load/import, Set as default, and the launch and mode-switch default views."""
    from dash import ALL, Input, Output, State, callback, ctx, no_update

    presets_root = vctx.presets_root
    launch_mode = vctx.view_mode.mode
    _default_panels = vctx.default_panels
    n_controls = len(PRESET_CONTROL_IDS)

    def _classifier_map(clf_ids, clf_vals):
        """Zip the per-panel classifier widget ids+values into a {panel_id: choice} map."""
        return {str(cid.get("panel")): val for cid, val in zip(clf_ids or [], clf_vals or [], strict=False)}

    def _split_mode_state(rest):
        """``(controls, mode_data, settings)``: the preset control values, the dv-mode-resolved
        State, then the :func:`view_settings_states` values (``None`` for any a caller leaves out)."""
        controls = dict(zip(PRESET_CONTROL_KEYS, rest[:n_controls], strict=True))
        tail = (*rest[n_controls:], *([None] * 5))
        return controls, tail[0], tail[1:5]

    def _serialize_current_view(
        panels,
        grid_layout,
        controls,
        numeric,
        categorical,
        clf_ids=None,
        clf_vals=None,
        mode_data=None,
        settings=(None, None, None, None),
    ):
        """Serialize the FULL current view into a config (F35/F69).

        The unified panel model (``dv-panels``) now stores EVERY panel — the two
        primary singletons plus the extras — and they all live in the single
        ``dv-grid``, so the panel set and the grid geometry come straight from
        those two States. REVIEW-MED3: the controls dict carries the QC block, and
        the feature and category filter rows' predicates (``numeric`` /
        ``categorical``) are folded in separately. F69: each panel's "Color by classifier" choice lives
        in a separate ``dv-panel-classifier`` widget, so it is folded into the
        panel model (:func:`merge_panel_classifiers`) before serialization so the
        saved/shared view restores every panel's classifier override too. The
        config records the view mode it was saved in, and ``settings`` (the
        :func:`view_settings_states` values): the curve-fit card's and the KPI
        strip's settings, and each embedding panel's, folded into its panel entry.
        """
        fit, kpi, embed_vals, embed_ids = settings
        merged = merge_panel_classifiers(panels or _default_panels, _classifier_map(clf_ids, clf_vals))
        merged = merge_embedding_settings(merged, embed_ids or [], embed_vals or [])
        dims = mode_data.get("dims") if isinstance(mode_data, dict) else None
        return serialize_view_config(
            merged,
            grid_layout,
            controls,
            numeric_filters=numeric,
            category_filters=categorical,
            column_range=vctx.store.column_range,
            mode=mode_from_store(mode_data, launch_mode),
            # The header's dims, else the store's (a comparison can swap 2-D for 3-D data).
            dims=dims or vctx.store.dataset_traits().dims,
            fit=fit,
            kpi=kpi,
            columns=vctx.store.all_columns(),
        )

    def _default_view_outputs(mode, current_classifier, current_compare, current_scene=None, *, clear_numeric=False):
        """Apply ``mode``'s saved default view, else its built-in one (even-tiled).

        At launch the filter rows are already the launch defaults, so they are rebuilt
        only when the default carries filter rows; a mode switch passes
        ``clear_numeric`` so the previous mode's rows do not stay applied.
        """
        saved, name = saved_default_view(load_presets(presets_root), mode)
        return view_config_outputs(
            vctx,
            saved or mode_default_view_config(vctx, mode),
            force_even=saved is None,
            clear_numeric=clear_numeric,
            current_classifier=current_classifier,
            current_compare=current_compare,
            label="The saved default view",
            mode=mode,
            preset_name=name,
            current_scene=current_scene,
        )

    # The States every Save / Set-as-default reads: the panel model, grid geometry,
    # numeric filter rows and per-panel classifiers, then one per preset control in
    # PRESET_CONTROL_IDS order, then the view mode and view_settings_states (the fit
    # card's, the KPI strip's and the embedding panels' settings). The callbacks
    # receive the controls and the rest as *rest and split them with _split_mode_state.
    _PRESET_SAVE_STATES = (
        State("dv-panels", "data"),
        State("dv-grid", "currentLayout"),
        State(NUMERIC_SPEC_ID, "data"),
        State(CATEGORICAL_SPEC_ID, "data"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "value"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "id"),
        *(State(cid, "value") for cid in PRESET_CONTROL_IDS.values()),
        State("dv-mode-resolved", "data"),
        *view_settings_states(),
    )

    # F12/F24/REVIEW-MED3: preset Save / Delete refresh the Select option list. Save
    # serializes the FULL view config — the panel layout (each panel's plot type +
    # grid position/size) AND the FULL filter/control state (chart controls, the
    # category-filter values, the QC block, the per-feature numeric ranges, the time
    # units and interval, the classifier runs, the 3D mode/timepoint and the lineage
    # view) — so a loaded preset reproduces the exact same panels + filtered view.
    # It also runs once at page load: the layout is built when the server starts, so
    # its list would miss every view saved since (in this tab before a reload, in
    # another tab, or by the assistant).
    @callback(
        Output("dv-preset-select", "data"),
        Output("dv-preset-select", "value"),
        Input("dv-preset-save", "n_clicks"),
        Input("dv-preset-delete", "n_clicks"),
        State("dv-preset-name", "value"),
        State("dv-preset-select", "value"),
        *_PRESET_SAVE_STATES,
    )
    def _manage_presets(
        _save,
        _delete,
        name,
        selected,
        panels,
        grid_layout,
        numeric,
        categorical,
        clf_vals,
        clf_ids,
        *rest,
    ):
        trigger = ctx.triggered_id
        if trigger is None:  # the page loaded: list the views saved now
            return _dropdown_options(visible_preset_names(load_presets(presets_root))), no_update
        if trigger == "dv-preset-delete":
            if selected:
                delete_preset(presets_root, selected)
            return _dropdown_options(visible_preset_names(load_presets(presets_root))), None
        # Save: a name is required.
        if not name:
            return no_update, no_update
        controls, mode_data, settings = _split_mode_state(rest)
        config = _serialize_current_view(
            panels, grid_layout, controls, numeric, categorical, clf_ids, clf_vals, mode_data, settings
        )
        saved = save_preset(presets_root, name, config)
        return _dropdown_options(visible_preset_names(load_presets(presets_root))), saved

    # The outputs a view config drives (shared by Load and the F30 default bootstrap),
    # in the order _apply_view_config returns them.
    _LOAD_OUTPUTS = (
        *(Output(PRESET_CONTROL_IDS[k], "value", allow_duplicate=True) for k in _LOAD_ORDER),
        Output("dv-cat-vals-pending", "data", allow_duplicate=True),
        *view_rows_outputs(),
        Output("dv-panels", "data", allow_duplicate=True),
        Output("dv-grid", "currentLayout", allow_duplicate=True),
        Output("dv-preset-notice", "children", allow_duplicate=True),
        Output("dv-preset-notice", "hide", allow_duplicate=True),
    )

    # F12/F24/REVIEW-MED3: Load applies the selected view config back onto the
    # controls AND the panel grid — restoring the FULL filter state (chart controls,
    # category values, QC block, per-feature numeric ranges) and the EXTRA panel
    # layout — adapted to the current view mode. An older flat (F12) preset restores
    # its filters and leaves the grid.
    @callback(
        *_LOAD_OUTPUTS,
        Input("dv-preset-load", "n_clicks"),
        State("dv-preset-select", "value"),
        State("dv-classifier", "value"),
        State("dv-compare-classifiers", "value"),
        State("dv-mode-resolved", "data"),
        State("dv-scene", "value"),
        prevent_initial_call=True,
    )
    def _load_preset(_n, selected, current_classifier, current_compare, mode_data=None, current_scene=None):
        if not selected:
            return tuple(no_update for _ in _LOAD_OUTPUTS)
        config = load_presets(presets_root).get(selected, {})
        # Restore the preset's OWN saved geometry (not a forced even tile); the nonce
        # is keyed to the click so reloading the same preset still re-applies it.
        return view_config_outputs(
            vctx,
            config,
            force_even=False,
            current_classifier=current_classifier,
            current_compare=current_compare,
            label=f"Preset “{selected}”",
            mode=mode_from_store(mode_data, launch_mode),
            preset_name=selected,
            current_scene=current_scene,
        )

    # F30: on launch, apply the launch mode's SAVED default view config (panels +
    # layout + filters) so the user doesn't rebuild the layout each session: the
    # per-mode __default__:<mode>, else a legacy __default__, else the mode's
    # built-in default. Fires once via dv-bootstrap (max_intervals=1).
    @callback(
        *_LOAD_OUTPUTS,
        Input("dv-bootstrap", "n_intervals"),
        State("dv-classifier", "value"),
        State("dv-compare-classifiers", "value"),
        State("dv-scene", "value"),
        prevent_initial_call=True,
    )
    def _apply_default_on_launch(_n, current_classifier, current_compare, current_scene=None):
        return _default_view_outputs(launch_mode, current_classifier, current_compare, current_scene)

    # A view-mode change from the header applies that mode's default view the same
    # way: its saved default first, else its built-in one. The store only changes on
    # a user choice that changes the mode, so the initial load never fires this. The
    # scene picker's value comes along: leaving plate mode drops "All scenes" from its
    # options, so it moves to a scene the new mode offers.
    @callback(
        *_LOAD_OUTPUTS,
        Input("dv-mode-resolved", "data"),
        State("dv-classifier", "value"),
        State("dv-compare-classifiers", "value"),
        State("dv-scene", "value"),
        prevent_initial_call=True,
    )
    def _apply_mode_default(mode_data, current_classifier, current_compare, current_scene=None):
        mode = mode_from_store(mode_data, launch_mode)
        return _default_view_outputs(mode, current_classifier, current_compare, current_scene, clear_numeric=True)

    # F30: "Set as default" saves the CURRENT full view config as the current view
    # mode's default (__default__:<mode>) so the next launch in that mode auto-loads
    # it. Reuses the same serialization as Save (panels + layout + full filter state).
    @callback(
        Output("dv-set-default", "n_clicks"),
        Input("dv-set-default", "n_clicks"),
        *_PRESET_SAVE_STATES,
        prevent_initial_call=True,
    )
    def _set_as_default(_n, panels, grid_layout, numeric, categorical, clf_vals, clf_ids, *rest):
        controls, mode_data, settings = _split_mode_state(rest)
        config = _serialize_current_view(
            panels, grid_layout, controls, numeric, categorical, clf_ids, clf_vals, mode_data, settings
        )
        save_preset(presets_root, default_preset_key(mode_from_store(mode_data, launch_mode)), config)
        return 0

    # F24: "Import" reads an uploaded view-config JSON into the preset store and
    # selects it, so a collaborator can load it to see the same panels + filters.
    @callback(
        Output("dv-preset-select", "data", allow_duplicate=True),
        Output("dv-preset-select", "value", allow_duplicate=True),
        Input("dv-preset-import", "contents"),
        State("dv-preset-import", "filename"),
        prevent_initial_call=True,
    )
    def _import_config(contents, filename):
        if not contents:
            return no_update, no_update
        import base64
        import tempfile
        from pathlib import Path as _Path

        try:
            _header, _, b64 = str(contents).partition(",")
            raw = base64.b64decode(b64)
        except (ValueError, TypeError):
            return no_update, no_update
        # A folder of its own, so the upload never lands on (and is never deleted as) another file.
        with tempfile.TemporaryDirectory(prefix="bfs2-view-import-") as folder:
            tmp = _Path(folder) / _upload_file_name(filename)
            tmp.write_bytes(raw)
            try:
                name = import_preset(presets_root, tmp)
            except ValueError:
                return no_update, no_update
        return _dropdown_options(visible_preset_names(load_presets(presets_root))), name

    # The curve-fit card's settings (FIT_SETTINGS_KEY) are restored with the view a
    # preset Load, the launch default, a mode switch or the assistant applies, and the
    # KPI strip's (KPI_VIEW_KEY) with the view a preset Load, the launch default or the
    # assistant applies. Registered after the loaders above, which take the same Inputs.
    from bfs2.ui.dashboard import fit_panel, kpi_row

    fit_panel.register_settings_restore(vctx)
    kpi_row.register_settings_restore(vctx)
