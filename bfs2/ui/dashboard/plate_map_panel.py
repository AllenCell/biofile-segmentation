"""Plate-map panel for the Data Viewer: one heatmap tile per well (or scene) of a per-well statistic.

A ``plate_map`` panel lays the plate out as rows A..P x columns 1..24 (any standard
format from 6 to 1536 wells) from the merged table's ``Metadata_Well`` column, or as a
natural-ordered scene grid when the project carries no well metadata. Each tile shows
one statistic, aggregated object -> site (scene) -> well by
:func:`bfs2.analytics.viewer_kpis.group_summary`:

- objects per well;
- the median or mean of any numeric feature (the median / mean of the site values);
- the within-site CV of a feature (median over a well's sites, in %);
- the fraction of classified objects in one class (pooled over the well's sites, %);
- the positivity rate of a feature against a threshold (typed, or the 90th
  percentile of the shown objects when left blank; pooled, %).

Hovering a tile shows its object and site counts and its robust z across the plate;
tiles with ``|robust z|`` at or above the panel's threshold (3 by default) are
outlined. A colour-scale popover picks the scale, reverses it and clips it to the
2nd-98th percentile. Clicking a tile writes its scene(s) to :data:`SELECTED_STORE_ID`
(clicking it again clears it); the app connects that store to its scene filter.

The map always covers the whole plate: the app's scene and track filters are dropped
(:func:`plate_scope`), every other filter applies.

Seam contract (``ROADMAP.md`` section 2.2): :func:`components` returns the layout
pieces the app places once, :func:`register` registers the callbacks,
:func:`panel_types` names the panel type and :func:`panel_body` builds one panel.
Everything that depends on the rest of the app is in the adapter section below. As
in ``app.py``, Dash, DMC and Plotly are imported inside the functions that need them.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import MISSING, asdict, dataclass, fields, replace
from typing import Any

import pandas as pd

from bfs2.analytics.dataset_traits import SCENE_KEY_COLUMN, class_columns_from_schema, well_column_from_schema
from bfs2.analytics.feature_semantics import classify_column, grouped_select_data
from bfs2.analytics.multi_store import encode_scene
from bfs2.analytics.plate_plots import (
    COLOR_RANGE_MODES,
    SCENE_GRID_LABEL,
    build_plate_heatmap,
    color_range,
    hover_number,
    plate_geometry,
    robust_z,
    tile_key,
    tile_lookup,
)
from bfs2.analytics.store_filters import FilterSpec
from bfs2.analytics.track_plots import _empty_figure, _natural_key
from bfs2.analytics.viewer_kpis import FilteredRelation, PositiveSpec, group_summary, relation_for_spec
from bfs2.ui.dashboard.filter_state import FILTER_STATE_ID
from bfs2.ui.dashboard.panel_render import named_input_fanout_js

logger = logging.getLogger(__name__)

__all__ = [
    "COLORSCALES",
    "MODEL_KEY",
    "PANEL_LABEL",
    "PANEL_TYPE",
    "SELECTED_STORE_ID",
    "STATISTICS",
    "STORE_REV_ID",
    "PlateMapSettings",
    "PlateSummary",
    "ViewerPanelContext",
    "auto_threshold",
    "components",
    "compute_plate_summary",
    "config_is_stale",
    "control_visibility",
    "ctx_filter_inputs",
    "current_filter_spec",
    "panel_body",
    "panel_types",
    "plate_columns",
    "plate_map_figure",
    "plate_options",
    "plate_scope",
    "register",
    "selection_from_click",
    "settings_from_controls",
    "stale_panel_ids",
    "status_text",
    "store_has_predictions",
    "store_relation",
    "sync_panel_configs",
    "viewer_panel_context",
]

PANEL_TYPE = "plate_map"
PANEL_LABEL = "Plate map"

# Every component id this module creates starts with this prefix.
ID_PREFIX = "pmp"
# The ONE app-level component: the scene(s) of the last clicked tile (see selection_from_click).
SELECTED_STORE_ID = f"{ID_PREFIX}-selected-scene"
# The viewer's store-rebuild counter: a saved plate map rebuilds the store, which can add wells.
STORE_REV_ID = "dv-store-rev"
# The panel-model (``dv-panels``) key holding a plate-map panel's settings, saved with a view.
MODEL_KEY = "plate_map"

# Each panel's own input store (``pmp-in``): the tile selection and the app's filter
# inputs, copied in by one clientside fan-out (panel_render.named_input_fanout_js) as
# ``{"ready": true, "values": {name: value}}``. The render callback takes ONLY
# per-panel Inputs: a render queued while a mode switch or a loaded view removes the
# panel is then dropped by Dash (every Input missing) instead of raising "A
# nonexistent object was used in an Input" because a global Input still existed
# (see bfs2.ui.dashboard.panel_render.PANEL_INPUT_TYPE).
INPUT_KIND = "in"

STATISTICS = ("count", "median", "mean", "cv", "class_fraction", "positive")
_STAT_OPTIONS = (
    ("count", "Objects"),
    ("median", "Median"),
    ("mean", "Mean"),
    ("cv", "CV % (within site)"),
    ("class_fraction", "Class %"),
    ("positive", "Positive %"),
)
_FEATURE_STATS = ("median", "mean", "cv", "positive")
COLORSCALES = ("Viridis", "Cividis", "Plasma", "Inferno", "Magma", "Turbo", "Blues", "Greens", "Reds", "RdBu", "PiYG")
DEFAULT_Z_THRESHOLD = 3.0
# Positivity threshold when none is typed: this quantile of the shown objects' values.
AUTO_THRESHOLD_QUANTILE = 0.9

# FilterSpec fields that narrow the view to one scene or to tracks in it. The plate map
# always shows every scene, so these are reset (only the ones the spec has).
_SCENE_SCOPED_FIELDS = ("scene", "scenes", "track_ids")
_PLATE_SUFFIX = "plate"
_DATASET_COLUMN = "dataset_id"

# Per-panel controls, in callback argument order: (id kind, property, settings key).
_CONTROLS = (
    ("stat", "value", "statistic"),
    ("feature", "value", "feature"),
    ("class-col", "value", "class_col"),
    ("class-value", "value", "class_value"),
    ("threshold", "value", "threshold"),
    ("direction", "value", "direction"),
    ("colorscale", "value", "colorscale"),
    ("reverse", "checked", "reverse"),
    ("range", "value", "range_mode"),
    ("zthr", "value", "z_threshold"),
    ("plate", "value", "plate"),
)

_HIDDEN = {"display": "none"}
_SHOWN: dict[str, str] = {}
_GRAPH_MIN_HEIGHT = 280


# --------------------------------------------------------------------------
# Adapter: everything this module reads from the rest of the app
# --------------------------------------------------------------------------
# ``ctx`` is duck-typed. Read: ``ctx.store`` (required: the TrackDataStore or the
# viewer's locking proxy of it), ``ctx.filter_inputs`` (optional: a sequence of
# ``(name, dash.Input)`` pairs for the app's filter controls) and
# ``ctx.filter_spec_fn`` (optional: ``values: dict[name, value] -> FilterSpec``).
# Without them the panel maps every object (an empty FilterSpec).


def ctx_filter_inputs(ctx: Any) -> list[tuple[str, Any]]:
    """The app's filter controls as ``(name, dash.Input)`` pairs; none when ``ctx`` has no ``filter_inputs``."""
    return [(str(name), dep) for name, dep in (getattr(ctx, "filter_inputs", None) or ())]


def current_filter_spec(ctx: Any, values: Mapping[str, Any]) -> FilterSpec:
    """The app's FilterSpec for these filter-control values, widened to the whole plate."""
    fn = getattr(ctx, "filter_spec_fn", None)
    spec = fn(dict(values)) if callable(fn) else FilterSpec()
    return plate_scope(spec)


def store_has_predictions(store: Any) -> bool:
    """Whether a classifier run labels the store's objects, asked through a store METHOD.

    The viewer's store proxy locks method calls but evaluates a property unlocked, and
    ``has_predictions`` runs a query on first use, which collides with another
    callback's query on the shared connection (an HTTP 500). ``dataset_traits()`` is a
    locked, memoized method; a store without it answers through the property.
    """
    traits = getattr(store, "dataset_traits", None)
    if callable(traits):
        return bool(traits().has_predictions)
    return bool(getattr(store, "has_predictions", False))


@dataclass(frozen=True)
class ViewerPanelContext:
    """The adapter :func:`register` builds from the viewer's ``ViewerContext``.

    The panels re-render on the one ``dv-filter-state`` store and on a store rebuild
    (``dv-store-rev``: a saved plate map can add wells); ``filter_spec_fn`` turns those
    values into the viewer's shared FilterSpec.
    """

    store: Any
    filter_inputs: tuple[tuple[str, Any], ...]
    filter_spec_fn: Any


def viewer_panel_context(vctx: Any) -> Any:
    """``vctx`` itself when it already names its filter inputs, else the adapter over a ViewerContext.

    A ViewerContext reads its filters from ``dv-filter-state`` (``vctx.filter_state`` /
    ``vctx.filter_spec``); before the filter collector's first run the panel maps every object.
    """
    if getattr(vctx, "filter_inputs", None) is not None or not callable(getattr(vctx, "filter_state", None)):
        return vctx
    from dash import Input

    def _spec(values: Mapping[str, Any]) -> FilterSpec:
        state = vctx.filter_state(values.get("filter_state"))
        return FilterSpec() if state is None else vctx.filter_spec(state)

    return ViewerPanelContext(
        store=vctx.store,
        filter_inputs=(("filter_state", Input(FILTER_STATE_ID, "data")), ("store_rev", Input(STORE_REV_ID, "data"))),
        filter_spec_fn=_spec,
    )


def _settings_values(config: Mapping[str, Any] | None) -> dict[str, Any]:
    return PlateMapSettings.from_dict(config).to_dict()


def config_is_stale(model: Mapping[str, Any] | None, live: Mapping[str, Any] | None) -> bool:
    """True when a panel model's saved settings disagree with what the mounted panel shows (pure).

    Only the settings ``model`` names are compared, so a partial default
    (``{"statistic": "median", "feature": ...}``) is not stale against the panel it
    built, which resolved the rest from the data. No saved settings is never stale.
    """
    if not model:
        return False
    want, have = _settings_values(model), _settings_values(live)
    return any(want[key] != have[key] for key in model if key in want)


def stale_panel_ids(
    panels: Sequence[Mapping[str, Any]] | None, config_ids: Sequence[Any], configs: Sequence[Any]
) -> set[str]:
    """Ids of the mounted plate-map panels whose model settings (:data:`MODEL_KEY`) are not what they show (pure).

    ``config_ids`` / ``configs`` are the ``pmp-config`` stores' ids and data (an ALL
    pattern). A loaded view whose plate map keeps its panel id rebuilds that panel
    from these, instead of keeping the settings it was showing.
    """
    live = {str(cid.get("panel")): cfg for cid, cfg in zip(config_ids or [], configs or [], strict=False)}
    return {
        str(p.get("id"))
        for p in panels or []
        if p.get("type") == PANEL_TYPE
        and str(p.get("id")) in live
        and config_is_stale(p.get(MODEL_KEY), live[str(p.get("id"))])
    }


def sync_panel_configs(
    panels: Sequence[Mapping[str, Any]] | None, config_ids: Sequence[Any], configs: Sequence[Any]
) -> list[dict] | None:
    """Fold each plate-map panel's live settings into its panel-model entry (pure).

    Returns the new panel list when any plate-map entry's :data:`MODEL_KEY` differs
    from its ``pmp-config``, else ``None`` (nothing to write). Keeping the model in
    step is what lets a saved view carry the settings, and what keeps
    :func:`stale_panel_ids` from rebuilding a panel the user has since changed.
    """
    live = {str(cid.get("panel")): cfg for cid, cfg in zip(config_ids or [], configs or [], strict=False)}
    out: list[dict] = []
    changed = False
    for panel in panels or []:
        entry = dict(panel)
        cfg = live.get(str(entry.get("id")))
        if entry.get("type") == PANEL_TYPE and isinstance(cfg, Mapping) and entry.get(MODEL_KEY) != dict(cfg):
            entry[MODEL_KEY] = dict(cfg)
            changed = True
        out.append(entry)
    return out if changed else None


@contextmanager
def store_relation(store: Any, spec: Any) -> Iterator[FilteredRelation]:
    """A :class:`FilteredRelation` over the store's ``merged`` table for ``spec``, on its own cursor.

    The cursor is a separate DuckDB connection to the store's database, so this panel's
    queries are safe to run from a Dash worker thread next to the store's own. The WHERE
    comes from ``store._where`` (locked like every store method by the viewer's proxy).
    """
    con = store._con.cursor()
    try:
        yield relation_for_spec(con, spec, store._where)
    finally:
        con.close()


# --------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------


def panel_types() -> tuple[str, ...]:
    """The panel types this module renders."""
    return (PANEL_TYPE,)


def plate_scope(spec: Any) -> Any:
    """``spec`` with its scene and track filters reset, so the map covers every scene of the plate.

    Every other filter (class, numeric ranges, QC, datasets, ...) is kept. Works on
    any FilterSpec version: only the fields the spec has are reset.
    """
    changes: dict[str, Any] = {}
    for f in fields(spec):
        if f.name not in _SCENE_SCOPED_FIELDS:
            continue
        default = f.default_factory() if f.default_factory is not MISSING else f.default
        if getattr(spec, f.name) != default:
            changes[f.name] = default
    return replace(spec, **changes) if changes else spec


def plate_columns(columns: Sequence[str]) -> tuple[str | None, tuple[str, ...]]:
    """``(well column, plate key columns)`` of a merged schema.

    The well column is ``Metadata_Well`` (any capitalisation) or ``None``. The plate
    key is ``dataset_id`` (a multi-project store) and ``Metadata_Plate`` where present:
    wells repeat across plates, so one map shows one plate.
    """
    plate = next((c for c in columns if c.lower() == f"metadata_{_PLATE_SUFFIX}"), None)
    keys = tuple(c for c in (_DATASET_COLUMN, plate) if c and c in columns)
    return well_column_from_schema(columns), keys


def _plate_value(values: Sequence[object]) -> str:
    return json.dumps([None if v is None else str(v) for v in values])


def _decode_plate(value: object, n_keys: int) -> list[str | None] | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        decoded = json.loads(value)
    except ValueError:
        return None
    if not isinstance(decoded, list) or len(decoded) != n_keys:
        return None
    return [None if v is None else str(v) for v in decoded]


def plate_options(rel: FilteredRelation, plate_cols: Sequence[str]) -> list[dict[str, str]]:
    """One ``{"value", "label"}`` per distinct plate (``plate_cols`` combination) in ``rel``, naturally ordered."""
    if not plate_cols:
        return []
    cols = ", ".join(_quote(c) for c in plate_cols)
    sel, params = rel.select(f"DISTINCT {cols}")
    rows = sorted(rel.fetchall(sel, params), key=lambda r: tuple(_natural_key("" if v is None else v) for v in r))
    return [
        {"value": _plate_value(row), "label": " · ".join("(none)" if v is None else str(v) for v in row)}
        for row in rows
    ]


def _quote(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _float_or_none(value: object) -> float | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _str_or_none(value: object) -> str | None:
    return str(value) if value not in (None, "") else None


@dataclass(frozen=True)
class PlateMapSettings:
    """One plate-map panel's choices (saved in its ``pmp-config`` store).

    ``statistic`` is one of :data:`STATISTICS`. ``feature`` is the numeric column for
    median/mean/cv/positive; ``class_col``/``class_value`` the class for
    ``class_fraction``; ``threshold``/``above`` the positivity rule (``threshold=None``:
    the 90th percentile of the shown objects). ``z_threshold=None`` turns the outlier
    outlines off. ``plate`` picks one plate when the project holds several.
    """

    statistic: str = "count"
    feature: str | None = None
    class_col: str | None = None
    class_value: str | None = None
    threshold: float | None = None
    above: bool = True
    colorscale: str = "Viridis"
    reverse: bool = False
    range_mode: str = "full"
    z_threshold: float | None = DEFAULT_Z_THRESHOLD
    plate: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> PlateMapSettings:
        """Settings from a saved dict. Unknown or invalid values fall back to the defaults, so a stale config never fails."""
        data = dict(data or {})
        default = cls()
        z_raw = data.get("z_threshold", default.z_threshold)
        z = _float_or_none(z_raw)
        return cls(
            statistic=data.get("statistic") if data.get("statistic") in STATISTICS else default.statistic,
            feature=_str_or_none(data.get("feature")),
            class_col=_str_or_none(data.get("class_col")),
            class_value=_str_or_none(data.get("class_value")),
            threshold=_float_or_none(data.get("threshold")),
            above=bool(data.get("above", default.above)),
            colorscale=data.get("colorscale") if data.get("colorscale") in COLORSCALES else default.colorscale,
            reverse=bool(data.get("reverse", default.reverse)),
            range_mode=data.get("range_mode") if data.get("range_mode") in COLOR_RANGE_MODES else default.range_mode,
            z_threshold=z if z is not None and z > 0 else None,
            plate=_str_or_none(data.get("plate")),
        )


def settings_from_controls(values: Mapping[str, Any]) -> PlateMapSettings:
    """Settings from the panel's control values, keyed by settings name (``direction`` is ``"above"``/``"below"``)."""
    data = {k: v for k, v in values.items() if k != "direction"}
    data["above"] = values.get("direction", "above") != "below"
    if "z_threshold" in data and data["z_threshold"] in (None, ""):
        data["z_threshold"] = 0
    return PlateMapSettings.from_dict(data)


def control_visibility(statistic: str | None) -> tuple[dict, dict, dict]:
    """Styles for the (feature, class, threshold) control groups: only those the statistic uses are shown."""
    return (
        _SHOWN if statistic in _FEATURE_STATS else _HIDDEN,
        _SHOWN if statistic == "class_fraction" else _HIDDEN,
        _SHOWN if statistic == "positive" else _HIDDEN,
    )


@dataclass(frozen=True)
class PlateSummary:
    """One statistic per tile, ready for :func:`build_plate_heatmap`.

    ``frame`` has one row per group: ``group_col``, ``value``, ``n_objects`` (objects
    with a value), ``n_sites`` and ``robust_z`` (plus ``n_positive`` for the % stats).
    ``scenes`` maps each group (as text) to its scenes as the scene picker's values
    (``<dataset_id>::<scene_key>`` in a multi-project store), naturally ordered. A
    ``message`` instead of rows says why nothing can be mapped.
    """

    frame: pd.DataFrame
    group_col: str
    stat_label: str
    is_plate: bool
    layout_label: str
    scenes: dict[str, list[str]]
    plate: str | None = None
    plate_values: dict[str, str | None] | None = None
    threshold: float | None = None
    threshold_auto: bool = False
    message: str | None = None

    @property
    def noun(self) -> str:
        return "well" if self.is_plate or self.group_col != SCENE_KEY_COLUMN else "scene"


def _feature_label(column: str) -> str:
    return classify_column(column).short_label or column


def auto_threshold(rel: FilteredRelation, feature: str, quantile: float = AUTO_THRESHOLD_QUANTILE) -> float | None:
    """The ``quantile`` of ``feature`` over the shown objects (``None`` when none has a finite value)."""
    num = f"TRY_CAST({_quote(feature)} AS DOUBLE)"
    sel, params = rel.select(f"quantile_cont({num}, {float(quantile)!r}) FILTER (WHERE isfinite({num}))")
    value = rel.fetchall(sel, params)[0][0]
    return None if value is None else float(value)


def _scenes_by_group(
    rel: FilteredRelation, group_col: str, site_col: str, dataset_col: str | None = None
) -> dict[str, list[str]]:
    """Each group's scenes as the scene picker lists them: ``<dataset_id>::<scene>`` with ``dataset_col``.

    A scene key is only unique within its project, so a multi-project store's picker
    offers the composite value (:func:`~bfs2.analytics.multi_store.encode_scene`); a
    raw key would match no option and the tile click would pick nothing.
    """
    cols = [group_col, *([dataset_col] if dataset_col else []), site_col]
    sel, params = rel.select("DISTINCT " + ", ".join(_quote(c) for c in cols))
    out: dict[str, list[str]] = {}
    for row in rel.fetchall(sel, params):
        group, scene = row[0], row[-1]
        if group is None or scene is None:
            continue
        dataset = row[1] if dataset_col else None
        value = str(scene) if dataset is None else encode_scene(str(dataset), str(scene))
        out.setdefault(str(group), []).append(value)
    return {g: sorted(s, key=_natural_key) for g, s in out.items()}


def _cv_by_group(rel: FilteredRelation, feature: str, group_col: str, site_col: str, well_col: str | None):
    """Within-site CV (%) of ``feature``, then the median over each well's sites (one row per site without wells)."""
    sites = group_summary(
        rel, feature, (), "mean", level="site", site_col=site_col, well_cols=(well_col,) if well_col else ()
    )
    mean = sites["value"].astype(float)
    sites = sites.assign(cv=(sites["sd"].astype(float) / mean.abs() * 100.0).where(mean != 0))
    if not well_col:
        return sites.assign(value=sites["cv"])[[group_col, "value", "n_objects", "n_sites"]]
    grouped = sites[sites[well_col].notna()].groupby(well_col, sort=False)
    return grouped.agg(value=("cv", "median"), n_objects=("n_objects", "sum"), n_sites=("cv", "size")).reset_index()


def _empty_summary(group_col: str, stat_label: str, message: str) -> PlateSummary:
    return PlateSummary(
        frame=pd.DataFrame(columns=[group_col, "value", "n_objects", "n_sites", "robust_z"]),
        group_col=group_col,
        stat_label=stat_label,
        is_plate=False,
        layout_label=SCENE_GRID_LABEL,
        scenes={},
        message=message,
    )


def compute_plate_summary(
    rel: FilteredRelation,
    settings: PlateMapSettings,
    *,
    well_col: str | None,
    plate_cols: Sequence[str] = (),
    site_col: str = SCENE_KEY_COLUMN,
) -> PlateSummary:
    """Aggregate the shown objects to one value per well (or per scene without ``well_col``).

    With ``plate_cols`` the relation is first narrowed to ``settings.plate`` (the first
    plate when that is unset or no longer present). Percent statistics are scaled to
    0-100. Raises ``ValueError`` for a column ``rel`` does not have.
    """
    group_col = well_col or site_col
    plate = None
    plate_values = None
    if plate_cols:
        options = plate_options(rel, plate_cols)
        chosen = _decode_plate(settings.plate, len(plate_cols))
        if chosen is None or _plate_value(chosen) not in {o["value"] for o in options}:
            chosen = _decode_plate(options[0]["value"], len(plate_cols)) if options else None
        if chosen is not None:
            plate = _plate_value(chosen)
            plate_values = dict(zip(plate_cols, chosen, strict=True))
            clause = " AND ".join(f"CAST({_quote(c)} AS VARCHAR) IS NOT DISTINCT FROM ?" for c in plate_cols)
            rel = rel.narrowed(clause, chosen)

    stat = settings.statistic
    level = "well" if well_col else "site"
    well_cols = (well_col,) if well_col else ()
    feature = settings.feature
    threshold = None
    threshold_auto = False
    if stat in _FEATURE_STATS and not feature:
        return _empty_summary(group_col, stat, "Pick a feature to map.")
    if stat == "count":
        frame = group_summary(rel, None, (), "count", level=level, site_col=site_col, well_cols=well_cols)
        label = "Objects"
    elif stat in ("median", "mean"):
        frame = group_summary(rel, feature, (), stat, level=level, site_col=site_col, well_cols=well_cols)
        label = f"{stat.capitalize()} {_feature_label(str(feature))}"
    elif stat == "cv":
        frame = _cv_by_group(rel, str(feature), group_col, site_col, well_col)
        label = f"CV % {_feature_label(str(feature))}"
    elif stat == "class_fraction":
        if not settings.class_col or settings.class_value is None:
            return _empty_summary(group_col, stat, "Pick a class column and a class to map (needs a classifier run).")
        rule = PositiveSpec(column=settings.class_col, kind="class", value=settings.class_value)
        frame = group_summary(
            rel, None, (), "fraction_positive", positive=rule, level=level, site_col=site_col, well_cols=well_cols
        )
        frame = frame.assign(value=frame["value"] * 100.0)
        label = f"% {settings.class_value}"
    else:
        threshold = settings.threshold
        if threshold is None:
            threshold = auto_threshold(rel, str(feature))
            threshold_auto = True
        if threshold is None:
            return _empty_summary(group_col, stat, "The feature has no values in this selection to threshold.")
        rule = PositiveSpec(column=str(feature), kind="threshold", value=threshold, above=settings.above)
        frame = group_summary(
            rel, None, (), "fraction_positive", positive=rule, level=level, site_col=site_col, well_cols=well_cols
        )
        frame = frame.assign(value=frame["value"] * 100.0)
        op = ">" if settings.above else "<"
        label = f"% {_feature_label(str(feature))} {op} {hover_number(threshold)}"

    keep = [group_col, "value", "n_objects", "n_sites", *(["n_positive"] if "n_positive" in frame.columns else [])]
    frame = frame[keep].reset_index(drop=True)
    frame = frame.assign(robust_z=robust_z(frame["value"].tolist()))
    groups = [g for g in frame[group_col].tolist() if g is not None and g == g]
    geometry = plate_geometry(groups) if well_col and groups else None
    return PlateSummary(
        frame=frame,
        group_col=group_col,
        stat_label=label,
        is_plate=geometry is not None,
        layout_label=geometry.label if geometry is not None else SCENE_GRID_LABEL,
        scenes=_scenes_by_group(rel, group_col, site_col, _DATASET_COLUMN if _DATASET_COLUMN in plate_cols else None),
        plate=plate,
        plate_values=plate_values,
        threshold=threshold,
        threshold_auto=threshold_auto,
    )


def status_text(summary: PlateSummary, z_threshold: float | None) -> str:
    """One line under the map: groups, objects, the plate median of the values, outliers, the threshold used."""
    if summary.message:
        return summary.message
    frame = summary.frame
    n = len(frame)
    parts = [f"{n:,} {summary.noun}{'s' if n != 1 else ''}", f"{int(frame['n_objects'].sum()):,} objects"]
    if summary.plate_values:
        parts.insert(0, "plate " + " · ".join("(none)" if v is None else str(v) for v in summary.plate_values.values()))
    values = frame["value"].dropna()
    if len(values):
        parts.append(f"plate median {hover_number(float(values.median()))}")
    if z_threshold:
        z = frame["robust_z"].dropna().abs()
        n_out = int((z >= z_threshold).sum())
        parts.append(f"{n_out} outlier{'s' if n_out != 1 else ''} (|robust z| ≥ {z_threshold:g})")
    if summary.threshold is not None:
        how = f"auto: p{round(AUTO_THRESHOLD_QUANTILE * 100)} of shown objects" if summary.threshold_auto else "typed"
        parts.append(f"threshold {hover_number(summary.threshold)} ({how})")
    return " · ".join(parts)


_NO_CHANGE = object()


def selection_from_click(
    click_data: Mapping[str, Any] | None,
    tiles: Mapping[str, Any] | None,
    current: Mapping[str, Any] | None,
    panel_id: str,
) -> Any:
    """The new :data:`SELECTED_STORE_ID` value for a click on a tile.

    The clicked tile is found from the point's ``y``/``x`` labels in ``tiles["cells"]``
    (``dcc.Graph`` drops a heatmap's customdata from ``clickData``), else from its
    customdata. Returns a dict ``{"scene", "scenes", "group", "group_col", "plate",
    "panel"}``: ``scene`` is the tile's first scene key (what a single-scene filter
    takes), ``scenes`` all of them (a well imaged at several sites), ``group`` the
    well or scene the tile shows and ``plate`` the ``{plate column: value}`` the map
    was narrowed to. A click on the tile already selected returns ``None`` (clears
    the selection). A click that hit no tile (an empty well) returns :data:`_NO_CHANGE`.
    """
    points = (click_data or {}).get("points") or []
    if not points:
        return _NO_CHANGE
    tiles = tiles or {}
    point = points[0]
    group = (tiles.get("cells") or {}).get(tile_key(point.get("y"), point.get("x")))
    if group is None:
        custom = point.get("customdata")
        group = custom[0] if isinstance(custom, list) and custom else custom
    if group is None or isinstance(group, (list, dict)):
        return _NO_CHANGE
    group_col = tiles.get("group_col") or SCENE_KEY_COLUMN
    scenes = list(
        (tiles.get("scenes") or {}).get(str(group)) or ([str(group)] if group_col == SCENE_KEY_COLUMN else [])
    )
    if not scenes:
        return _NO_CHANGE
    plate = dict(tiles.get("plate_values") or {})
    if (
        current
        and current.get("group") == str(group)
        and current.get("group_col") == group_col
        and (current.get("plate") or {}) == plate
    ):
        return None
    return {
        "scene": scenes[0],
        "scenes": scenes,
        "group": str(group),
        "group_col": group_col,
        "plate": plate,
        "panel": str(panel_id),
    }


def _selected_group(selection: Mapping[str, Any] | None, summary: PlateSummary) -> str | None:
    """The tile to outline: the selection's group when it was made on a map of this grouping and plate."""
    if not selection or selection.get("group_col") != summary.group_col:
        return None
    if (selection.get("plate") or {}) != (summary.plate_values or {}):
        return None
    group = selection.get("group")
    return str(group) if group is not None else None


def plate_map_figure(summary: PlateSummary, settings: PlateMapSettings, selected: str | None = None):
    """The panel's figure for ``summary`` (a themed message figure when there is nothing to map)."""
    if summary.message:
        return _empty_figure(summary.message)
    frame = summary.frame.assign(**{summary.group_col: summary.frame[summary.group_col].map(_text_or_none)})
    hover = [("n_objects", "objects"), ("n_sites", "sites")]
    if "n_positive" in frame.columns:
        hover.insert(1, ("n_positive", "positive"))
    fig = build_plate_heatmap(
        frame,
        summary.group_col,
        "value",
        stat_label=summary.stat_label,
        hover=tuple(hover),
        z_col="robust_z",
        z_threshold=settings.z_threshold,
        selected=selected,
        colorscale=settings.colorscale,
        reverse_scale=settings.reverse,
        zrange=color_range(frame["value"].tolist(), settings.range_mode),
    )
    fig.update_layout(
        title={"font": {"size": 12}, "x": 0.01, "xanchor": "left"},
        margin={"l": 40, "r": 16, "t": 64 if summary.is_plate else 40, "b": 16},
        clickmode="event",
        dragmode=False,
    )
    return fig


def _text_or_none(value: object) -> str | None:
    if value is None or (isinstance(value, float) and value != value):
        return None
    return str(value)


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------


def _pid(kind: str, panel: Any) -> dict[str, Any]:
    """The pattern-matching id of one per-panel component. ``panel`` is the panel id, or MATCH / ALL as is."""
    return {"type": f"{ID_PREFIX}-{kind}", "panel": panel}


def components(ctx: Any) -> list:
    """Layout pieces the app places once: the selected-scene store."""
    from dash import dcc

    return [dcc.Store(id=SELECTED_STORE_ID)]


def _initial_settings(ctx: Any, config: Mapping[str, Any] | None) -> tuple[PlateMapSettings, dict[str, Any]]:
    """Settings for a new panel (saved ``config`` first, then the store's defaults) and the option lists."""
    store = ctx.store
    settings = PlateMapSettings.from_dict(config)
    columns = list(store.all_columns())
    numeric = list(store.numeric_feature_columns())
    feature = settings.feature if settings.feature in numeric else (store.size_column() or next(iter(numeric), None))
    class_cols = list(class_columns_from_schema(columns, store_has_predictions(store)))
    class_col = settings.class_col if settings.class_col in class_cols else next(iter(class_cols), None)
    class_values = list(store.category_values(class_col)) if class_col else []
    class_value = settings.class_value if settings.class_value in class_values else next(iter(class_values), None)
    _, plate_cols = plate_columns(columns)
    plates: list[dict[str, str]] = []
    if plate_cols:
        with store_relation(store, FilterSpec()) as rel:
            plates = plate_options(rel, plate_cols)
    plate_vals = [p["value"] for p in plates]
    plate = settings.plate if settings.plate in plate_vals else next(iter(plate_vals), None)
    settings = replace(settings, feature=feature, class_col=class_col, class_value=class_value, plate=plate)
    options = {"numeric": numeric, "class_cols": class_cols, "class_values": class_values, "plates": plates}
    return settings, options


def panel_body(panel_id: str, ctx: Any, config: Mapping[str, Any] | None = None, *, header_extra: Sequence = ()):
    """One plate-map panel: header, controls, the map and a status line.

    ``config`` is a saved :class:`PlateMapSettings` dict (the panel's ``pmp-config``
    store); ``header_extra`` are components the app adds to the header (e.g. its
    maximize control). Every id is ``{"type": "pmp-<kind>", "panel": panel_id}``.
    """
    import dash_mantine_components as dmc
    from dash import dcc, html
    from dash_iconify import DashIconify

    pid = str(panel_id)
    settings, opts = _initial_settings(ctx, config)
    feature_style, class_style, threshold_style = control_visibility(settings.statistic)
    has_classes = bool(opts["class_cols"])
    stat_data = [
        {"value": v, "label": label, **({"disabled": True} if v == "class_fraction" and not has_classes else {})}
        for v, label in _STAT_OPTIONS
    ]
    small = {"size": "xs"}
    controls = dmc.Group(
        [
            dmc.Select(
                id=_pid("stat", pid),
                data=stat_data,
                value=settings.statistic,
                allowDeselect=False,
                w=150,
                **small,
            ),
            html.Div(
                dmc.Select(
                    id=_pid("feature", pid),
                    data=grouped_select_data(opts["numeric"]),
                    value=settings.feature,
                    searchable=True,
                    allowDeselect=False,
                    placeholder="Feature",
                    nothingFoundMessage="No matching feature",
                    limit=200,
                    w=240,
                    **small,
                ),
                id=_pid("feature-wrap", pid),
                style=feature_style,
            ),
            html.Div(
                dmc.Group(
                    [
                        dmc.Select(
                            id=_pid("class-col", pid),
                            data=[{"value": c, "label": c} for c in opts["class_cols"]],
                            value=settings.class_col,
                            allowDeselect=False,
                            placeholder="Class column",
                            w=170,
                            **small,
                        ),
                        dmc.Select(
                            id=_pid("class-value", pid),
                            data=[{"value": c, "label": c} for c in opts["class_values"]],
                            value=settings.class_value,
                            allowDeselect=False,
                            placeholder="Class",
                            w=130,
                            **small,
                        ),
                    ],
                    gap=4,
                    wrap="nowrap",
                ),
                id=_pid("class-wrap", pid),
                style=class_style,
            ),
            html.Div(
                dmc.Group(
                    [
                        dmc.SegmentedControl(
                            id=_pid("direction", pid),
                            data=[{"value": "above", "label": ">"}, {"value": "below", "label": "<"}],
                            value="above" if settings.above else "below",
                            **small,
                        ),
                        dmc.NumberInput(
                            id=_pid("threshold", pid),
                            value=settings.threshold if settings.threshold is not None else "",
                            placeholder=f"auto (p{round(AUTO_THRESHOLD_QUANTILE * 100)})",
                            debounce=400,
                            hideControls=True,
                            w=120,
                            **small,
                        ),
                    ],
                    gap=4,
                    wrap="nowrap",
                ),
                id=_pid("threshold-wrap", pid),
                style=threshold_style,
            ),
            html.Div(
                dmc.Select(
                    id=_pid("plate", pid),
                    data=opts["plates"],
                    value=settings.plate,
                    allowDeselect=False,
                    placeholder="Plate",
                    w=180,
                    **small,
                ),
                style=_SHOWN if len(opts["plates"]) > 1 else _HIDDEN,
            ),
        ],
        gap=6,
        wrap="wrap",
        px="xs",
    )
    colour = dmc.Popover(
        [
            dmc.PopoverTarget(
                dmc.ActionIcon(
                    DashIconify(icon="tabler:palette", width=16),
                    id=_pid("colour-button", pid),
                    variant="subtle",
                    size="sm",
                    **{"aria-label": "Colour scale and outliers"},
                )
            ),
            dmc.PopoverDropdown(
                dmc.Stack(
                    [
                        dmc.Select(
                            id=_pid("colorscale", pid),
                            label="Colour scale",
                            data=list(COLORSCALES),
                            value=settings.colorscale,
                            allowDeselect=False,
                            # Inside a popover the list must not portal out, or picking
                            # an option counts as a click outside and closes the popover.
                            comboboxProps={"withinPortal": False},
                            **small,
                        ),
                        dmc.Switch(id=_pid("reverse", pid), label="Reverse", checked=settings.reverse, **small),
                        dmc.SegmentedControl(
                            id=_pid("range", pid),
                            data=[{"value": "full", "label": "Full range"}, {"value": "robust", "label": "2-98 %"}],
                            value=settings.range_mode,
                            fullWidth=True,
                            **small,
                        ),
                        dmc.NumberInput(
                            id=_pid("zthr", pid),
                            label="Outline outliers at |robust z| ≥",
                            description="Blank or 0 turns outlines off",
                            value=settings.z_threshold if settings.z_threshold is not None else "",
                            min=0,
                            step=0.5,
                            decimalScale=2,
                            debounce=400,
                            **small,
                        ),
                    ],
                    gap="xs",
                )
            ),
        ],
        position="bottom-end",
        withArrow=True,
        shadow="md",
        width=240,
    )
    header = dmc.Group(
        [
            dmc.Group(
                [
                    dmc.Text(PANEL_LABEL, fw=600, size="sm"),
                    dmc.Badge(id=_pid("badge", pid), children="", color="grape", variant="light", size="sm"),
                ],
                gap="xs",
            ),
            dmc.Group(
                [
                    colour,
                    dmc.Tooltip(
                        dmc.ActionIcon(
                            DashIconify(icon="tabler:x", width=16),
                            id=_pid("clear", pid),
                            variant="subtle",
                            size="sm",
                            n_clicks=0,
                            **{"aria-label": "Clear the selected tile"},
                        ),
                        label="Clear the selected tile",
                    ),
                    *header_extra,
                ],
                gap=4,
            ),
        ],
        justify="space-between",
        px="xs",
    )
    graph = html.Div(
        dcc.Graph(
            id=_pid("graph", pid),
            style={"height": "100%", "width": "100%", "minHeight": _GRAPH_MIN_HEIGHT},
            config={"displaylogo": False, "responsive": True, "modeBarButtonsToRemove": ["select2d", "lasso2d"]},
        ),
        style={"flex": "1 1 auto", "minHeight": 0, "height": "100%"},
    )
    return dmc.Stack(
        [
            header,
            controls,
            graph,
            dmc.Text(id=_pid("status", pid), size="xs", c="dimmed", px="xs"),
            dcc.Store(id=_pid("tiles", pid), data=None),
            dcc.Store(id=_pid("config", pid), data=settings.to_dict()),
            # The selection and the app's filter inputs, copied in by INPUT_FANOUT_JS.
            dcc.Store(id=_pid(INPUT_KIND, pid), data={}),
        ],
        gap=4,
        style={"height": "100%"},
    )


# --------------------------------------------------------------------------
# Callbacks
# --------------------------------------------------------------------------


def _render(ctx: Any, settings: PlateMapSettings, filter_values: Mapping[str, Any], selection: Any):
    """``(figure, status, badge, tiles, config)`` for one panel. Errors become a message figure, never a 500."""
    import duckdb

    t0 = time.perf_counter()
    store = ctx.store
    try:
        spec = current_filter_spec(ctx, filter_values)
        well_col, plate_cols = plate_columns(list(store.all_columns()))
        with store_relation(store, spec) as rel:
            summary = compute_plate_summary(rel, settings, well_col=well_col, plate_cols=plate_cols)
        figure = plate_map_figure(summary, settings, _selected_group(selection, summary))
    except (ValueError, TypeError, KeyError, duckdb.Error) as exc:
        logger.warning("Plate map could not be drawn: %s", exc)
        message = f"Plate map could not be drawn: {exc}"
        return _empty_figure(message), message, "", None, settings.to_dict()
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    logger.debug("Plate map rendered in %.1f ms (%d tiles)", ms, len(summary.frame))
    badge = "" if summary.message else (summary.layout_label if summary.is_plate else "Scene grid")
    tiles = {
        "group_col": summary.group_col,
        "cells": {key: str(group) for key, group in tile_lookup(figure).items()},
        "scenes": summary.scenes,
        "plate": summary.plate,
        "plate_values": summary.plate_values or {},
        "n_tiles": len(summary.frame),
        "render_ms": ms,
    }
    saved = replace(settings, plate=summary.plate or settings.plate).to_dict()
    return figure, status_text(summary, settings.z_threshold), badge, tiles, saved


def register(app: Any, ctx: Any) -> None:
    """Register the plate-map callbacks on ``app``.

    Per panel (MATCH on ``panel``): render the map from its controls, the app's filter
    inputs (``ctx.filter_inputs``) and the selection, the last two copied into the
    panel's own input store by a clientside fan-out; show only the controls the
    statistic uses; refresh the class values when the class column changes. Across
    panels (ALL): a tile click or the clear button writes :data:`SELECTED_STORE_ID`.
    """
    from dash import ALL, MATCH, Input, Output, State, no_update
    from dash import ctx as dash_ctx

    ctx = viewer_panel_context(ctx)
    filter_deps = ctx_filter_inputs(ctx)
    filter_names = [name for name, _ in filter_deps]
    control_inputs = [Input(_pid(kind, MATCH), prop) for kind, prop, _ in _CONTROLS]
    # The selection travels under a name no filter input can take.
    selection_name = "__selection__"

    # The global inputs reach each panel through its own input store (INPUT_KIND).
    app.clientside_callback(
        named_input_fanout_js([selection_name, *filter_names]),
        Output(_pid(INPUT_KIND, ALL), "data"),
        Input(SELECTED_STORE_ID, "data"),
        *(dep for _, dep in filter_deps),
        State(_pid(INPUT_KIND, ALL), "id"),
        State(_pid(INPUT_KIND, ALL), "data"),
    )

    @app.callback(
        Output(_pid("graph", MATCH), "figure"),
        Output(_pid("status", MATCH), "children"),
        Output(_pid("badge", MATCH), "children"),
        Output(_pid("tiles", MATCH), "data"),
        Output(_pid("config", MATCH), "data"),
        *control_inputs,
        Input(_pid(INPUT_KIND, MATCH), "data"),
        State(_pid("config", MATCH), "data"),
    )
    def _render_panel(*args):
        n = len(_CONTROLS)
        controls = {key: value for (_, _, key), value in zip(_CONTROLS, args[:n], strict=True)}
        panel_in = args[n] or {}
        if not panel_in.get("ready"):  # the fan-out has not filled this panel's store yet
            return (no_update,) * 5
        values = panel_in.get("values") or {}
        selection = values.get(selection_name)
        filter_values = {name: values.get(name) for name in filter_names}
        figure, status, badge, tiles, config = _render(ctx, settings_from_controls(controls), filter_values, selection)
        # The settings are written only when they change, so a filter change does not
        # fan out to the panel-model sync (see sync_panel_configs).
        return figure, status, badge, tiles, (no_update if config == args[-1] else config)

    @app.callback(
        Output(_pid("feature-wrap", MATCH), "style"),
        Output(_pid("class-wrap", MATCH), "style"),
        Output(_pid("threshold-wrap", MATCH), "style"),
        Input(_pid("stat", MATCH), "value"),
    )
    def _toggle_controls(statistic):
        return control_visibility(statistic)

    @app.callback(
        Output(_pid("class-value", MATCH), "data"),
        Output(_pid("class-value", MATCH), "value"),
        Input(_pid("class-col", MATCH), "value"),
        State(_pid("class-value", MATCH), "value"),
        prevent_initial_call=True,
    )
    def _class_values(class_col, current):
        values = [str(v) for v in ctx.store.category_values(class_col)] if class_col else []
        value = current if current in values else next(iter(values), None)
        return [{"value": v, "label": v} for v in values], value

    @app.callback(
        Output(SELECTED_STORE_ID, "data"),
        Input(_pid("graph", ALL), "clickData"),
        Input(_pid("clear", ALL), "n_clicks"),
        State(_pid("tiles", ALL), "data"),
        State(SELECTED_STORE_ID, "data"),
        prevent_initial_call=True,
    )
    def _select_tile(clicks, _clears, tiles, current):
        trig = dash_ctx.triggered_id
        if not isinstance(trig, Mapping):
            return no_update
        pid = str(trig.get("panel"))
        if trig.get("type") == f"{ID_PREFIX}-clear":
            return None if current and dash_ctx.triggered[0].get("value") else no_update
        index = next((i for i, item in enumerate(dash_ctx.inputs_list[0]) if str(item["id"]["panel"]) == pid), None)
        if index is None:
            return no_update
        tile_index = next(
            (i for i, item in enumerate(dash_ctx.states_list[0]) if str(item["id"]["panel"]) == pid), None
        )
        result = selection_from_click(
            clicks[index], tiles[tile_index] if tile_index is not None else None, current, pid
        )
        return no_update if result is _NO_CHANGE else result
