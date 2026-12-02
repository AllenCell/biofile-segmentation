"""
View-mode registry for the Data Viewer (pure).

The viewer presents four kinds of dataset differently:

- **tracking**: a tracked timelapse (track and lineage analysis);
- **timelapse**: an untracked timelapse (population dynamics over time);
- **plate**: a fixed / immunostained endpoint, several scenes or wells at one
  timepoint (per-well and per-condition analysis);
- **single**: one sample, e.g. a spheroid (object-level analysis);

with an orthogonal 2D | 3D flag taken from the data. :func:`detect_mode` picks the
mode from a :class:`~bfs2.analytics.dataset_traits.DatasetTraits` record, which
aggregates every scene, never just the first one. Each mode's :class:`ModeSpec`
says which rail controls, chart types and panel types it offers, its default view
and its KPI cards; the helpers below turn that into Select options, rail
visibility, valid chart axes, default and sanitized view configs.

Nothing here imports Dash, the DuckDB store or numpy, so the module is cheap to
import and every rule unit-tests on plain data. Constants that mirror
:mod:`bfs2.ui.dashboard.app` (panel ids, ``"(none)"``, ``"__default__"``) are
duplicated rather than imported because ``app`` imports this module; a test pins
them equal.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from bfs2.analytics.dataset_traits import DatasetTraits, natural_sort_key
from bfs2.analytics.track_plots import CHART_TYPES, DOSE_RESPONSE_CHART, POPULATION_CHART_TYPE

__all__ = [
    "ALL_SCENES",
    "AUTO_MODE",
    "CONTROL_RAIL_KEYS",
    "DEFAULT_PRESET_NAME",
    "MODE_SPECS",
    "RAIL_KEYS",
    "VIEW_CONFIG_SCHEMA",
    "VIEW_MODES",
    "AxisContext",
    "ModeSpec",
    "ResolvedAxes",
    "ResolvedMode",
    "ViewMode",
    "adaptation_notice",
    "allowed_chart_types",
    "allowed_panel_types",
    "default_preset_key",
    "default_view_config",
    "detect_mode",
    "dose_column",
    "field_visibility",
    "is_default_preset_name",
    "mode_options",
    "mode_unavailable_reason",
    "offered_scene",
    "resolve_axes",
    "resolve_mode",
    "sanitize_view_config",
    "subtitle_text",
]

ViewMode = Literal["tracking", "timelapse", "plate", "single"]
VIEW_MODES: tuple[ViewMode, ...] = ("tracking", "timelapse", "plate", "single")

# The dv-mode Select value meaning "no override: detect from the data".
AUTO_MODE = "auto"

# Schema version written into view configs that carry ``mode``/``dims``. Configs
# saved before modes existed have no ``schema`` key.
VIEW_CONFIG_SCHEMA = 2

# The dv-scene value meaning "every scene" (FilterSpec.scene=None). Only modes with
# ``ModeSpec.all_scenes`` offer it: track ids collide across scenes.
ALL_SCENES = "__all__"

# Mirrors of bfs2.ui.dashboard.app constants (pinned equal by a test).
DEFAULT_PRESET_NAME = "__default__"
NONE_OPTION = "(none)"
PANEL_CLASSIFIER_DEFAULT = "(default)"
PRIMARY_CHART_PANEL_ID = "panel-chart"
PRIMARY_LINEAGE_PANEL_ID = "panel-lineage"
PRIMARY_CHART_PANEL_TYPE = "chart"
GRID_COLS = 12

TIME_COLUMN = "timepoint"
TRACK_COLUMN = "track_id"

_GRID_ROWS = 12
# The primary chart takes ~60% of the grid width when extra panels sit beside it.
_PRIMARY_W = 7
_NO_BIN = {"mode": "none"}
# Charts over time: X is always the timepoint, and they need more than one frame. The
# population line (objects / median Y per frame) is the untracked timelapse's line chart.
_LINE_FAMILY = ("line", "line+markers", "trellis", POPULATION_CHART_TYPE)
_DISTRIBUTION_TYPES = ("box", "violin")
_FALLBACK_CHARTS = ("box", "scatter")
_STACKED_AREA_REASON = "needs a classifier run or a category column"
_PLATE_MAP_REASON = "needs several scenes or well metadata"
_DOSE_REASON = "needs a plate map with concentrations"
_METADATA_PREFIX = "metadata_"
# A Metadata_* column named like a dose (bfs2.analytics.dose_response._DOSE_NAME), not its unit.
_DOSE_NAME = re.compile(r"conc|dose", re.IGNORECASE)
_COMPOUND_COLUMN = "Metadata_Compound"

# Gated rail controls, one key per wrapped field in the app's control rail:
# scene picker, track caps/selection, classifier pickers, trellis columns, time
# axis, the 3-D group (nearest neighbours, 3-D mode / timepoint / context dots,
# zone), class / confidence / timepoint filters, the QC outlier rule and
# min-track-length, the MP4 export and the KPI settings popover. Controls every
# mode shows (type, X, Y, colour, facet, marker, numeric/category filters, QC
# mode, napari, figure export, reset) are not listed.
RAIL_KEYS = (
    "scene",
    "max_tracks",
    "tracks",
    "classifier",
    "compare",
    "trellis_cols",
    "interval",
    "x_units",
    "nn",
    "3d_mode",
    "3d_timepoint",
    "unselected_3d",
    "zone",
    "class",
    "confidence",
    "tp_filter",
    "outlier",
    "min_track_length",
    "mp4",
    "kpi_settings",
)

# Saved-preset control keys (app.PRESET_CONTROL_KEYS) whose rail field is gated.
# A loaded config drops these when the field is hidden, so a stale hidden filter
# can never narrow the data with no visible control.
CONTROL_RAIL_KEYS = {
    "max_tracks": "max_tracks",
    "tracks": "tracks",
    "trellis_cols": "trellis_cols",
    "class_filter": "class",
    "tp_filter": "tp_filter",
    "conf_filter": "confidence",
    "outlier_factor": "outlier",
    "outlier_direction": "outlier",
    "min_track_length": "min_track_length",
}

# Control keys naming one column, and the {column: [lo, hi]} range-filter block
# (app.NUMERIC_FILTERS_KEY).
_COLUMN_CONTROL_KEYS = ("x", "color_by", "facet_by", "cat_filter_col")
_NUMERIC_FILTERS_KEY = "numeric_filters"
# The filter rows a view config saves (view_config.NUMERIC_ROWS_KEY / CATEGORY_ROWS_KEY).
_FILTER_ROW_KEYS = ("numeric", "categorical")


def _tracked(t: DatasetTraits) -> bool:
    return t.tracked_scenes > 0


def _timelapse(t: DatasetTraits) -> bool:
    return t.max_timepoints > 1


def _volumetric(t: DatasetTraits) -> bool:
    return t.is_3d


# Data gates on top of the mode matrix: a field shows only when its mode lists it
# AND the data can feed it. "classifier"/"compare" have no gate here: the app
# gates them on the prediction runs found on disk, which the merged table cannot
# see (a run that matched no rows must still be switchable).
_RAIL_GATES: dict[str, Callable[[DatasetTraits], bool]] = {
    "max_tracks": _tracked,
    "tracks": _tracked,
    "trellis_cols": _tracked,
    "min_track_length": _tracked,
    "mp4": _tracked,
    "interval": _timelapse,
    "x_units": _timelapse,
    "tp_filter": _timelapse,
    "nn": _volumetric,
    "3d_mode": _volumetric,
    "3d_timepoint": _volumetric,
    "unselected_3d": _volumetric,
    "zone": _volumetric,
    "class": lambda t: t.has_predictions,
    "confidence": lambda t: t.has_confidence,
    "outlier": lambda t: t.size_col is not None,
}

_PANEL_LABELS = {"lineage": "Lineage", "plate_map": "Plate map", "embedding": "Embedding"}


@dataclass(frozen=True)
class ModeSpec:
    """Everything the viewer varies per mode.

    ``chart_types`` are the primary chart's types; ``panel_types`` are the types
    the Add-panel menu offers (chart types plus ``lineage``/``table``/
    ``plate_map``/``embedding``). ``default_extras`` are the nominal extra panels of the default
    view (:func:`default_view_config` substitutes ones the data cannot feed).
    ``kpis`` are the KPI card keys, in display order. ``all_scenes`` says whether
    the scene picker offers :data:`ALL_SCENES`.
    """

    mode: ViewMode
    label: str
    short_label: str
    subtitle: str
    rail_keys: frozenset[str]
    chart_types: tuple[str, ...]
    panel_types: tuple[str, ...]
    default_chart: str
    default_extras: tuple[str, ...]
    kpis: tuple[str, ...]
    all_scenes: bool


_COMMON_RAIL = frozenset({"classifier", "compare", "class", "confidence", "outlier"})
_TRACKING_CHARTS = CHART_TYPES
_POPULATION_CHARTS = ("scatter", "scatter3d", "histogram", "box", "violin", "bar", "stacked_area")
# The timelapse modes' primary chart also offers the population line; it is not a panel type.
_TIMELAPSE_CHARTS = (*_POPULATION_CHARTS, POPULATION_CHART_TYPE)
_SINGLE_CHARTS = ("scatter", "scatter3d", "histogram", "box", "violin", "bar")

MODE_SPECS: dict[ViewMode, ModeSpec] = {
    "tracking": ModeSpec(
        mode="tracking",
        label="Tracking timelapse",
        short_label="Tracking",
        subtitle="Track & lineage analysis",
        rail_keys=_COMMON_RAIL
        | {
            "scene",
            "max_tracks",
            "tracks",
            "trellis_cols",
            "interval",
            "x_units",
            "nn",
            "3d_mode",
            "3d_timepoint",
            "unselected_3d",
            "zone",
            "tp_filter",
            "min_track_length",
            "mp4",
        },
        chart_types=(*_TRACKING_CHARTS, POPULATION_CHART_TYPE),
        panel_types=(*_TRACKING_CHARTS, "lineage", "table", "embedding"),
        default_chart="line",
        default_extras=("line",),
        kpis=("objects", "tracks", "divisions", "mean_track_length", "full_movie", "objects_first_last", "median_y"),
        all_scenes=False,
    ),
    "timelapse": ModeSpec(
        mode="timelapse",
        label="Timelapse (untracked)",
        short_label="Timelapse",
        subtitle="Population dynamics over time",
        rail_keys=_COMMON_RAIL | {"scene", "interval", "x_units", "tp_filter", "kpi_settings"},
        chart_types=_TIMELAPSE_CHARTS,
        panel_types=(*_POPULATION_CHARTS, "plate_map", "table", "embedding"),
        default_chart="stacked_area",
        default_extras=("histogram", "table"),
        kpis=("objects", "timepoints", "objects_per_frame", "fold_change", "median_y_trend", "class_shift"),
        all_scenes=True,
    ),
    "plate": ModeSpec(
        mode="plate",
        label="Plate / endpoint",
        short_label="Plate",
        subtitle="Per-well & per-condition analysis",
        rail_keys=_COMMON_RAIL | {"scene", "kpi_settings"},
        # dose_response is a primary chart only: it is drawn from per-well readouts.
        chart_types=(*_POPULATION_CHARTS, DOSE_RESPONSE_CHART),
        panel_types=(*_POPULATION_CHARTS, "plate_map", "table", "embedding"),
        default_chart="box",
        default_extras=("plate_map", "stacked_area", "table"),
        kpis=("objects", "groups", "objects_per_group", "median_y", "class_mix", "positive_pct", "z_prime"),
        all_scenes=True,
    ),
    "single": ModeSpec(
        mode="single",
        label="Single sample",
        short_label="Single",
        subtitle="Object-level analysis",
        rail_keys=_COMMON_RAIL | {"kpi_settings"},
        chart_types=_SINGLE_CHARTS,
        panel_types=(*_SINGLE_CHARTS, "table", "embedding"),
        default_chart="scatter",
        default_extras=("histogram", "scatter3d", "table"),
        kpis=("objects", "median_y", "class_mix", "positive_pct", "low_confidence"),
        all_scenes=False,
    ),
}


# ----------------------------------------------------------------- detection
def detect_mode(traits: DatasetTraits) -> ViewMode:
    """Pick the view mode from the data (pure).

    1. tracked in any scene and more than one timepoint -> ``tracking``;
    2. more than one timepoint -> ``timelapse``;
    3. more than one scene, or well metadata -> ``plate``;
    4. otherwise -> ``single``.
    """
    if traits.tracked_scenes > 0 and traits.max_timepoints > 1:
        return "tracking"
    if traits.max_timepoints > 1:
        return "timelapse"
    if traits.n_scenes > 1 or traits.well_col:
        return "plate"
    return "single"


def mode_unavailable_reason(mode: str, traits: DatasetTraits) -> str | None:
    """Why ``mode`` cannot show this data, or ``None`` when it can.

    Tracking needs tracking results over more than one timepoint; timelapse needs
    more than one timepoint. Plate and single show any data.
    """
    if mode == "tracking":
        if traits.tracked_scenes == 0:
            return "no tracking results"
        if traits.max_timepoints <= 1:
            return "single timepoint"
    if mode == "timelapse" and traits.max_timepoints <= 1:
        return "single timepoint"
    return None


def _dims_label(traits: DatasetTraits) -> str:
    return traits.dims.upper()


def mode_options(traits: DatasetTraits) -> list[dict]:
    """``dv-mode`` Select data: ``Auto (<detected> · <dims>)`` first, then each mode.

    A mode the data cannot fill is listed disabled with the reason in its label,
    e.g. ``Tracking timelapse — no tracking results``.
    """
    auto = MODE_SPECS[detect_mode(traits)]
    opts: list[dict] = [{"value": AUTO_MODE, "label": f"Auto ({auto.short_label} · {_dims_label(traits)})"}]
    for mode in VIEW_MODES:
        spec = MODE_SPECS[mode]
        reason = mode_unavailable_reason(mode, traits)
        if reason:
            opts.append({"value": mode, "label": f"{spec.label} — {reason}", "disabled": True})
        else:
            opts.append({"value": mode, "label": spec.label})
    return opts


@dataclass(frozen=True)
class ResolvedMode:
    """The mode the viewer shows, where it came from, and any refused overrides.

    ``source`` is ``"cli"`` (the ``--mode`` launch argument), ``"settings"`` (the
    project's persisted viewer setting) or ``"auto"``. ``notices`` explain each
    override that was ignored.
    """

    mode: ViewMode
    auto_mode: ViewMode
    source: str
    dims: str
    notices: tuple[str, ...] = ()

    @property
    def spec(self) -> ModeSpec:
        return MODE_SPECS[self.mode]


def resolve_mode(cli_mode: str | None, persisted: str | None, traits: DatasetTraits) -> ResolvedMode:
    """Apply the override precedence ``--mode`` > persisted setting > auto (pure).

    ``None``, ``""`` and ``"auto"`` mean "no override". An unknown mode, or one the
    data cannot fill (:func:`mode_unavailable_reason`), is ignored with a notice
    and the next level applies.
    """
    auto = detect_mode(traits)
    notices: list[str] = []
    for raw, source, origin in (
        (cli_mode, "cli", "the --mode launch argument"),
        (persisted, "settings", "the saved viewer setting"),
    ):
        value = str(raw or "").strip().lower()
        if not value or value == AUTO_MODE:
            continue
        if value not in VIEW_MODES:
            valid = ", ".join((AUTO_MODE, *VIEW_MODES))
            notices.append(f"Ignored view mode {raw!r} from {origin}: expected one of {valid}.")
            continue
        reason = mode_unavailable_reason(value, traits)
        if reason:
            notices.append(f"Ignored view mode {value!r} from {origin}: {reason}.")
            continue
        mode = next(m for m in VIEW_MODES if m == value)
        return ResolvedMode(mode=mode, auto_mode=auto, source=source, dims=traits.dims, notices=tuple(notices))
    return ResolvedMode(mode=auto, auto_mode=auto, source="auto", dims=traits.dims, notices=tuple(notices))


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def subtitle_text(spec: ModeSpec, traits: DatasetTraits) -> str:
    """Header subtitle: ``<mode label> · <2D|3D> · <scenes> · <objects | tracks · frames>``.

    For example ``Plate / endpoint · 3D · 25 scenes · 9,815 objects`` or
    ``Tracking timelapse · 3D · 1 scene · 393 tracks · 30 frames``.
    """
    parts = [spec.label, _dims_label(traits), _count(traits.n_scenes, "scene")]
    if spec.mode == "tracking":
        parts += [_count(traits.n_tracks, "track"), _count(traits.max_timepoints, "frame")]
    elif spec.mode == "timelapse":
        parts += [_count(traits.n_objects, "object"), _count(traits.max_timepoints, "frame")]
    else:
        parts.append(_count(traits.n_objects, "object"))
    return " · ".join(parts)


# --------------------------------------------------------- rail, charts, panels
def field_visibility(spec: ModeSpec, traits: DatasetTraits) -> dict[str, bool]:
    """Map every :data:`RAIL_KEYS` key to whether its field is shown (pure).

    A field is visible when the mode lists it AND its data gate holds: class /
    confidence need predictions / confidence values, the outlier rule needs a size
    column, the 3-D group needs 3-D data, the time axis and timepoint filter need
    more than one timepoint, and the track controls need tracking results.
    """
    out: dict[str, bool] = {}
    for key in RAIL_KEYS:
        gate = _RAIL_GATES.get(key)
        out[key] = key in spec.rail_keys and (gate is None or gate(traits))
    return out


def _has_class_source(traits: DatasetTraits) -> bool:
    return bool(traits.class_cols) or any(c.lower().startswith(_METADATA_PREFIX) for c in traits.group_cols)


def _type_status(ptype: str, offered: tuple[str, ...], traits: DatasetTraits) -> tuple[bool, str | None]:
    """``(listed, reason)``: unlisted types are omitted; a reason means disabled."""
    if ptype not in offered:
        return False, None
    if ptype == "scatter3d" and not traits.is_3d:
        return False, None
    if ptype in _LINE_FAMILY and traits.max_timepoints <= 1:
        return False, None
    if ptype == "lineage" and traits.tracked_scenes == 0:
        return False, None
    if ptype == "stacked_area" and not _has_class_source(traits):
        return True, _STACKED_AREA_REASON
    if ptype == "plate_map" and traits.n_scenes <= 1 and traits.well_col is None:
        return True, _PLATE_MAP_REASON
    if ptype == DOSE_RESPONSE_CHART and dose_column(traits) is None:
        return True, _DOSE_REASON
    return True, None


def dose_column(traits: DatasetTraits) -> str | None:
    """The dose column the data offers: the first ``Metadata_*`` grouping column named like a dose (pure).

    A plate map's ``Metadata_Concentration`` (text, so it ranks among the condition
    columns of ``traits.group_cols``) qualifies; its unit column does not. Whether its
    values parse as doses is the chart's to say.
    """
    for col in traits.group_cols:
        suffix = col.lower()
        if suffix.startswith(_METADATA_PREFIX) and "unit" not in suffix and _DOSE_NAME.search(suffix):
            return col
    return None


def _type_options(offered: tuple[str, ...], traits: DatasetTraits, registered: Collection[str] | None) -> list[dict]:
    opts: list[dict] = []
    for ptype in offered:
        if registered is not None and ptype not in registered:
            continue
        listed, reason = _type_status(ptype, offered, traits)
        if not listed:
            continue
        if reason:
            opts.append({"label": f"{ptype} ({reason})", "value": ptype, "disabled": True})
        else:
            opts.append({"label": ptype, "value": ptype})
    return opts


def allowed_chart_types(spec: ModeSpec, traits: DatasetTraits) -> list[dict]:
    """``dv-chart-type`` Select data for this mode (pure).

    Types outside the mode are omitted, as are ``scatter3d`` on 2-D data and the
    per-track line types on single-timepoint data. A type the mode offers but the
    data cannot feed is listed disabled with the reason, e.g.
    ``stacked_area (needs a classifier run or a category column)``.
    """
    return _type_options(spec.chart_types, traits, None)


def allowed_panel_types(spec: ModeSpec, traits: DatasetTraits, registered: Collection[str] | None = None) -> list[dict]:
    """Add-panel options for this mode, same shape as :func:`allowed_chart_types`.

    ``registered`` (the app's ``PANEL_TYPES``) drops types the app does not render
    yet, e.g. ``plate_map`` until its panel lands.
    """
    return _type_options(spec.panel_types, traits, registered)


def _enabled(ptype: str, offered: tuple[str, ...], traits: DatasetTraits, registered: Collection[str] | None) -> bool:
    if registered is not None and ptype not in registered:
        return False
    listed, reason = _type_status(ptype, offered, traits)
    return listed and reason is None


def _default_chart(spec: ModeSpec, traits: DatasetTraits) -> str:
    candidates = (spec.default_chart, *_FALLBACK_CHARTS)
    return next((c for c in candidates if _enabled(c, spec.chart_types, traits, None)), spec.default_chart)


# ------------------------------------------------------------------- axes
@dataclass(frozen=True)
class AxisContext:
    """What :func:`resolve_axes` needs to know about the data and the view.

    ``numeric_cols`` are the plottable numeric features; ``group_cols`` the ranked
    grouping columns; ``category_cols`` any other categorical column the colour /
    facet pickers offer; ``class_cols`` the class columns, best first. ``y`` is the
    primary Y (a scatter X avoids it) and ``last_numeric_x`` the numeric X to
    restore when switching back to a scatter.
    """

    mode: str
    numeric_cols: tuple[str, ...] = ()
    group_cols: tuple[str, ...] = ()
    category_cols: tuple[str, ...] = ()
    class_cols: tuple[str, ...] = ()
    max_timepoints: int = 1
    y: str | None = None
    last_numeric_x: str | None = None

    @classmethod
    def from_traits(
        cls,
        mode: str,
        traits: DatasetTraits,
        numeric_cols: Iterable[str] = (),
        *,
        category_cols: Iterable[str] = (),
        y: str | None = None,
        last_numeric_x: str | None = None,
    ) -> AxisContext:
        return cls(
            mode=mode,
            numeric_cols=tuple(numeric_cols),
            group_cols=traits.group_cols,
            category_cols=tuple(category_cols),
            class_cols=traits.class_cols,
            max_timepoints=traits.max_timepoints,
            y=y,
            last_numeric_x=last_numeric_x,
        )


@dataclass(frozen=True)
class ResolvedAxes:
    """Valid X / colour / facet for a chart type; ``None`` means "no column".

    ``changed`` names the fields that differ from the input (empty when the input
    was already valid), so a callback writes only those. ``last_numeric_x`` is the
    numeric X to remember for a later switch back to a scatter.
    """

    x: str | None
    color_by: str | None
    facet_by: str | None
    changed: tuple[str, ...] = ()
    last_numeric_x: str | None = None


def _norm_column(value: str | None) -> str | None:
    return None if value in (None, "", NONE_OPTION) else value


def _scatter_x(ctx: AxisContext) -> str | None:
    if ctx.last_numeric_x in ctx.numeric_cols:
        return ctx.last_numeric_x
    others = [c for c in ctx.numeric_cols if c != ctx.y]
    if others:
        return others[0]
    if ctx.numeric_cols:
        return ctx.numeric_cols[0]
    return TIME_COLUMN if ctx.max_timepoints > 1 else None


def _group_x(ctx: AxisContext, *, time_first: bool) -> str | None:
    """The default grouping X: the best group column, or time / class by mode."""
    time = TIME_COLUMN if ctx.max_timepoints > 1 else None
    if ctx.mode == "plate":
        return ctx.group_cols[0] if ctx.group_cols else time
    if ctx.mode == "timelapse":
        if time_first:
            return time or (ctx.group_cols[0] if ctx.group_cols else None)
        return ctx.group_cols[0] if ctx.group_cols else time
    return ctx.class_cols[0] if ctx.class_cols else None


def _stack_class(ctx: AxisContext, x: str | None) -> str | None:
    metadata = [c for c in ctx.group_cols if c.lower().startswith(_METADATA_PREFIX)]
    return next((c for c in (*ctx.class_cols, *metadata, *ctx.category_cols) if c != x), None)


def resolve_axes(
    chart_type: str,
    x: str | None,
    color_by: str | None,
    facet_by: str | None,
    ctx: AxisContext,
) -> ResolvedAxes:
    """Return axes that are valid for ``chart_type``, keeping every valid input (pure).

    Rules (an input that is already valid is kept):

    - scatter: X numeric (or time on a timelapse), else the remembered numeric X,
      else the first numeric that is not Y;
    - line / line+markers / trellis: X is forced to ``timepoint``;
    - bar: X categorical (or time); else the best group column on plate /
      timelapse, the class column on tracking / single, else none. The colour is
      cleared when it equals X;
    - stacked_area: X is time on tracking / timelapse and the best group column on
      plate; the colour must be a class or category column other than X;
    - box / violin: X categorical (or time); else the best group column on plate,
      time on timelapse, the class column (else none) on tracking / single;
    - histogram / scatter3d: X is not used and is left alone.

    Outside tracking a ``track_id`` facet is cleared: there are no tracks.
    """
    x0, color0, facet0 = _norm_column(x), _norm_column(color_by), _norm_column(facet_by)
    new_x, new_color, new_facet = x0, color0, facet0
    time_ok = ctx.max_timepoints > 1
    is_time = x0 == TIME_COLUMN and time_ok
    categorical = {*ctx.group_cols, *ctx.category_cols, *ctx.class_cols}
    by_class = ctx.mode in ("tracking", "single")

    if chart_type == "scatter":
        if not (x0 in ctx.numeric_cols or is_time):
            new_x = _scatter_x(ctx)
    elif chart_type in _LINE_FAMILY:
        new_x = TIME_COLUMN
    elif chart_type == "bar":
        if not (x0 in categorical or is_time or (x0 is None and by_class)):
            new_x = _group_x(ctx, time_first=False)
        if new_color is not None and new_color == new_x:
            new_color = None
    elif chart_type == "stacked_area":
        if ctx.mode in ("tracking", "timelapse"):
            valid_x = is_time or (x0 in categorical and x0 not in ctx.class_cols)
            if not valid_x:
                new_x = TIME_COLUMN if time_ok else _group_x(ctx, time_first=False)
        elif not (x0 in categorical and x0 not in ctx.class_cols):
            new_x = _group_x(ctx, time_first=False)
        stackable = {*ctx.class_cols, *ctx.category_cols} | {
            c for c in ctx.group_cols if c.lower().startswith(_METADATA_PREFIX)
        }
        if new_color not in stackable or new_color == new_x:
            new_color = _stack_class(ctx, new_x)
    elif chart_type in _DISTRIBUTION_TYPES:
        if not (x0 in categorical or is_time or (x0 is None and by_class)):
            new_x = _group_x(ctx, time_first=True)

    if ctx.mode != "tracking" and new_facet == TRACK_COLUMN:
        new_facet = None

    changed = tuple(
        name
        for name, before, after in (("x", x0, new_x), ("color_by", color0, new_color), ("facet_by", facet0, new_facet))
        if before != after
    )
    last_numeric = x0 if x0 in ctx.numeric_cols else ctx.last_numeric_x
    return ResolvedAxes(new_x, new_color, new_facet, changed, last_numeric)


# ---------------------------------------------------------- view configs
def default_preset_key(mode: str) -> str:
    """Preset name of the saved default view for ``mode``: ``__default__:<mode>``."""
    if mode not in VIEW_MODES:
        raise ValueError(f"Unknown view mode {mode!r}. Valid modes: {', '.join(VIEW_MODES)}")
    return f"{DEFAULT_PRESET_NAME}:{mode}"


def is_default_preset_name(name: object) -> bool:
    """True for the legacy ``__default__`` and every per-mode ``__default__:<mode>``."""
    return isinstance(name, str) and name.startswith(DEFAULT_PRESET_NAME)


def _layout_entry(
    pid: str,
    ptype: str,
    geom: dict,
    *,
    x: str | None = None,
    y: str | None = None,
    color_by: str | None = None,
    plate_map: dict | None = None,
) -> dict:
    """One ``layout`` item in :func:`bfs2.ui.dashboard.app.serialize_view_config` shape.

    ``plate_map`` is a plate-map panel's saved settings (the panel's ``pmp-config``).
    """
    item = {
        "i": pid,
        "type": ptype,
        **geom,
        "cfg_x": x,
        "cfg_y": y,
        "cfg_color_by": color_by,
        "cfg_classifier": PANEL_CLASSIFIER_DEFAULT,
        "x_bin": dict(_NO_BIN),
        "y_bin": dict(_NO_BIN),
    }
    if plate_map is not None:
        item["plate_map"] = dict(plate_map)
    return item


def _primary_first_geometry(n_panels: int) -> list[dict]:
    """Primary chart on the left (~60% width), the other panels stacked on the right."""
    if n_panels <= 1:
        return [{"x": 0, "y": 0, "w": GRID_COLS, "h": _GRID_ROWS}]
    n_side = n_panels - 1
    base_h, extra_h = divmod(_GRID_ROWS, n_side)
    geoms = [{"x": 0, "y": 0, "w": _PRIMARY_W, "h": _GRID_ROWS}]
    y = 0
    for k in range(n_side):
        h = max(1, base_h + (1 if k < extra_h else 0))
        geoms.append({"x": _PRIMARY_W, "y": y, "w": GRID_COLS - _PRIMARY_W, "h": h})
        y += h
    return geoms


def default_view_config(
    spec: ModeSpec,
    traits: DatasetTraits,
    *,
    numeric_cols: Sequence[str] = (),
    primary_y: str | None = None,
    registered_panel_types: Collection[str] | None = None,
    all_scenes: bool = False,
) -> dict:
    """Built-in default view for ``spec`` on this data (pure).

    Same shape as :func:`bfs2.ui.dashboard.app.serialize_view_config` (``layout`` +
    ``filters``) plus ``mode``, ``dims`` and ``schema``, so it round-trips through
    the app's ``panels_from_view_config`` / ``layout_from_view_config`` /
    ``filters_from_view_config``. Unlike the old built-in it sets the chart
    controls too:

    - tracking: line of Y over time faceted by track, coloured by class when a
      classifier ran, beside the lineage and a line panel;
    - timelapse: class fractions over time (a box of Y per timepoint without a
      class column), a histogram of Y and a table;
    - plate: a box of Y per group beside a plate map, class fractions per group (a
      bar of mean Y per group without classes) and a table; with a dose column
      (:func:`dose_column`), the dose-response chart of Y beside a plate map instead;
    - single: a scatter of the first other feature against Y, a histogram of Y, the
      3-D objects (3-D only) and a table.

    Y is ``primary_y``, else the size column, else the first of ``numeric_cols``.
    Panels outside ``registered_panel_types`` (the app's ``PANEL_TYPES``) are left
    out. ``all_scenes`` opens the plate default on :data:`ALL_SCENES`; pass it once
    the scene picker offers that option.
    """
    y = primary_y or traits.size_col or (numeric_cols[0] if numeric_cols else None)
    if spec.mode == "plate" and _enabled(DOSE_RESPONSE_CHART, spec.chart_types, traits, None):
        return _dose_view_config(spec, traits, y, registered_panel_types, all_scenes)
    ctx = AxisContext.from_traits(spec.mode, traits, numeric_cols, y=y)
    chart = _default_chart(spec, traits)
    group = traits.group_cols[0] if traits.group_cols else None
    class_col = traits.class_col

    filters: dict = {"chart_type": chart}
    if spec.mode == "tracking":
        filters.update(x=TIME_COLUMN, color_by=class_col or NONE_OPTION, facet_by=TRACK_COLUMN)
    else:
        axes = resolve_axes(chart, None, None, None, ctx)
        if axes.x is not None:
            filters["x"] = axes.x
        color = class_col if chart == "scatter" else axes.color_by
        filters.update(color_by=color or NONE_OPTION, facet_by=NONE_OPTION)
    if y:
        filters["y"] = [y]
    if all_scenes and spec.mode == "plate":
        filters["scene"] = ALL_SCENES

    # (type, x, y, color_by) for each extra panel; None axes follow the rail.
    extras: list[tuple[str, str | None, str | None, str | None]] = []
    for ptype in spec.default_extras:
        if ptype == "stacked_area" and not _enabled(ptype, spec.panel_types, traits, registered_panel_types):
            extras.append(("bar", group, y, None))
        elif ptype == "stacked_area":
            extras.append((ptype, group, None, _stack_class(ctx, group)))
        elif ptype == "histogram":
            extras.append((ptype, None, y, None))
        else:
            extras.append((ptype, None, None, None))
    extras = [e for e in extras if _enabled(e[0], spec.panel_types, traits, registered_panel_types)]

    primaries: list[tuple[str, str]] = [(PRIMARY_CHART_PANEL_ID, PRIMARY_CHART_PANEL_TYPE)]
    if _enabled("lineage", spec.panel_types, traits, registered_panel_types):
        primaries.append((PRIMARY_LINEAGE_PANEL_ID, "lineage"))
    geoms = _primary_first_geometry(len(primaries) + len(extras))
    layout = [_layout_entry(pid, ptype, geom) for (pid, ptype), geom in zip(primaries, geoms, strict=False)]
    for n, ((ptype, px, py, pcolor), geom) in enumerate(zip(extras, geoms[len(primaries) :], strict=True), start=1):
        layout.append(_layout_entry(f"panel-default-{n}", ptype, geom, x=px, y=py, color_by=pcolor))
    return {"mode": spec.mode, "dims": traits.dims, "schema": VIEW_CONFIG_SCHEMA, "layout": layout, "filters": filters}


def _dose_view_config(
    spec: ModeSpec,
    traits: DatasetTraits,
    y: str | None,
    registered_panel_types: Collection[str] | None,
    all_scenes: bool,
) -> dict:
    """The plate default when the data has doses: the dose-response chart beside a plate map (pure).

    The chart plots the per-well median of Y against dose, one curve per compound when
    ``Metadata_Compound`` is a grouping column; the plate map shows the same median per
    well. The curve-fit card under the grid fits the chart.
    """
    compound = _COMPOUND_COLUMN if _COMPOUND_COLUMN in traits.group_cols else None
    filters: dict = {"chart_type": DOSE_RESPONSE_CHART, "color_by": compound or NONE_OPTION, "facet_by": NONE_OPTION}
    if y:
        filters["y"] = [y]
    if all_scenes:
        filters["scene"] = ALL_SCENES
    with_map = _enabled("plate_map", spec.panel_types, traits, registered_panel_types)
    geoms = _primary_first_geometry(2 if with_map else 1)
    layout = [_layout_entry(PRIMARY_CHART_PANEL_ID, PRIMARY_CHART_PANEL_TYPE, geoms[0])]
    if with_map:
        settings = {"statistic": "median", "feature": y} if y else None
        layout.append(_layout_entry("panel-default-1", "plate_map", geoms[1], plate_map=settings))
    return {"mode": spec.mode, "dims": traits.dims, "schema": VIEW_CONFIG_SCHEMA, "layout": layout, "filters": filters}


def _missing(value: object, columns: Collection[str] | None) -> bool:
    return columns is not None and isinstance(value, str) and _norm_column(value) is not None and value not in columns


def _sanitize_panel(
    item: dict,
    spec: ModeSpec,
    traits: DatasetTraits,
    columns: Collection[str] | None,
    registered: Collection[str] | None,
    notes: list[str],
    missing: set[str],
) -> dict | None:
    """Adapt one ``layout`` item; ``None`` drops it."""
    ptype = str(item.get("type", "line"))
    pid = item.get("i") or item.get("id")
    if ptype != PRIMARY_CHART_PANEL_TYPE and pid != PRIMARY_CHART_PANEL_ID:
        if not _enabled(ptype, spec.panel_types, traits, registered):
            if ptype in _LINE_FAMILY and _enabled("scatter", spec.panel_types, traits, registered):
                item["type"] = "scatter"
                notes.append(f"{ptype} → scatter")
            else:
                notes.append(f"removed {_PANEL_LABELS.get(ptype, ptype)}")
                return None
    for key in ("cfg_x", "cfg_color_by"):
        if _missing(item.get(key), columns):
            missing.add(str(item[key]))
            item[key] = None
    cfg_y = item.get("cfg_y")
    if columns is not None and cfg_y is not None:
        ys = [cfg_y] if isinstance(cfg_y, str) else list(cfg_y)
        kept = [c for c in ys if c in columns]
        missing.update(str(c) for c in ys if c not in columns)
        if len(kept) != len(ys):
            item["cfg_y"] = (kept[0] if kept else None) if isinstance(cfg_y, str) else (kept or None)
    return item


def offered_scene(wanted: object, offered: Sequence[str], current: object = None) -> str | None:
    """The scene picker value to show: ``wanted`` when ``offered`` holds it, else ``current``
    when it does, else the first offered value; ``None`` when nothing is offered (pure)."""
    values = [str(v) for v in offered]
    for value in (wanted, current):
        if value is not None and str(value) in values:
            return str(value)
    return values[0] if values else None


def _sanitize_scene(
    block: dict, spec: ModeSpec, scenes: Sequence[str] | None, current_scene: object, notes: list[str]
) -> None:
    """Leave the scene picker on a value it offers once ``block`` is applied (in place).

    ``scenes`` are the picker's option values in this mode and ``current_scene`` its value now
    (``None``: unknown). Without ``scenes``, "All scenes" is dropped where the mode cannot show it.
    """
    if scenes is None:
        if block.get("scene") == ALL_SCENES and not spec.all_scenes:
            del block["scene"]
            notes.append("All scenes → current scene")
        return
    named = "scene" in block
    shown = block["scene"] if named else current_scene
    if shown is None or str(shown) in [str(s) for s in scenes]:
        return
    picked = offered_scene(shown, scenes, current_scene)
    if picked is None:
        return
    block["scene"] = picked
    if named:
        what = "All scenes" if shown == ALL_SCENES else f"scene {shown}"
        notes.append(f"{what} → {'current scene' if picked == current_scene else picked}")


def _sanitize_controls(
    block: dict,
    spec: ModeSpec,
    traits: DatasetTraits,
    columns: Collection[str] | None,
    notes: list[str],
    missing: set[str],
    scenes: Sequence[str] | None = None,
    current_scene: object = None,
) -> None:
    """Adapt a control block in place (a ``filters`` block or a flat legacy preset)."""
    ctype = block.get("chart_type")
    if ctype is not None and not _enabled(str(ctype), spec.chart_types, traits, None):
        block["chart_type"] = _default_chart(spec, traits)
        notes.append(f"chart type {ctype} → {block['chart_type']}")
    _sanitize_scene(block, spec, scenes, current_scene, notes)
    visible = field_visibility(spec, traits)
    for key, rail_key in CONTROL_RAIL_KEYS.items():
        if key in block and not visible[rail_key]:
            del block[key]
    for key in _COLUMN_CONTROL_KEYS:
        if _missing(block.get(key), columns):
            missing.add(str(block.pop(key)))
            if key == "cat_filter_col":
                block.pop("cat_filter_vals", None)
    y = block.get("y")
    if columns is not None and y is not None:
        ys = [y] if isinstance(y, str) else list(y)
        kept = [c for c in ys if c in columns]
        missing.update(str(c) for c in ys if c not in columns)
        if not kept:
            block.pop("y")
        elif len(kept) != len(ys):
            block["y"] = kept
    numeric = block.get(_NUMERIC_FILTERS_KEY)
    if columns is not None and isinstance(numeric, dict):
        missing.update(str(c) for c in numeric if c not in columns)
        kept_ranges = {c: rng for c, rng in numeric.items() if c in columns}
        if kept_ranges:
            block[_NUMERIC_FILTERS_KEY] = kept_ranges
        else:
            block.pop(_NUMERIC_FILTERS_KEY)
    # The feature and category filter rows (filters_version 2) name their column too.
    for key in _FILTER_ROW_KEYS:
        rows = block.get(key)
        if columns is None or not isinstance(rows, list):
            continue
        kept_rows = [r for r in rows if isinstance(r, dict) and r.get("column") in columns]
        missing.update(str(r.get("column")) for r in rows if isinstance(r, dict) and r.get("column") not in columns)
        if kept_rows:
            block[key] = kept_rows
        else:
            block.pop(key)


def sanitize_view_config(
    config: dict | None,
    spec: ModeSpec,
    traits: DatasetTraits,
    *,
    columns: Collection[str] | None = None,
    registered_panel_types: Collection[str] | None = None,
    scenes: Sequence[str] | None = None,
    current_scene: object = None,
) -> tuple[dict, list[str]]:
    """Adapt a saved view config to ``spec`` and this data; return it with notes (pure).

    Works on every config the viewer has saved: a mode-tagged one, a pre-mode one
    with ``layout`` + ``filters``, and a flat legacy control preset. The input is
    not modified.

    - Panels the mode does not offer are removed (the lineage outside tracking,
      ``scatter3d`` on 2-D data, a plate map without groups), except per-track
      line types, which become scatters when the mode offers no lines.
    - An unusable chart type falls back to the mode default; controls whose rail
      field is hidden are dropped silently so they cannot filter invisibly.
    - With ``scenes`` (the scene picker's option values in this mode) the picker
      ends on a value it offers: the config's scene, else ``current_scene`` (the
      picker's value now; ``None`` is unknown), else the first offered one, so
      ``All scenes`` saved in plate mode, or left in the picker by it, becomes a
      scene in tracking or single mode. Without ``scenes``, ``All scenes`` is
      dropped in a mode that cannot show it.
    - With ``columns`` (the project's columns) given, every axis, colour, facet,
      category or numeric filter naming a column the project lacks is dropped; a
      panel's own axis falls back to the rail.

    Notes are short phrases (``removed Lineage``, ``line → scatter``) for
    :func:`adaptation_notice`; a config that already fits returns none.
    """
    cfg: dict = copy.deepcopy(config) if isinstance(config, dict) else {}
    notes: list[str] = []
    missing: set[str] = set()
    layout = cfg.get("layout")
    if isinstance(layout, list):
        kept: list = []
        for item in layout:
            if not isinstance(item, dict):
                kept.append(item)
                continue
            adapted = _sanitize_panel(item, spec, traits, columns, registered_panel_types, notes, missing)
            if adapted is not None:
                kept.append(adapted)
        cfg["layout"] = kept
    block = cfg.get("filters")
    _sanitize_controls(
        block if isinstance(block, dict) else cfg, spec, traits, columns, notes, missing, scenes, current_scene
    )
    if missing:
        notes.append("dropped columns not in this project: " + ", ".join(sorted(missing, key=natural_sort_key)))
    return cfg, list(dict.fromkeys(notes))


def adaptation_notice(preset_name: str | None, saved_mode: str | None, notes: Sequence[str]) -> str:
    """One ``dv-mode-notice`` line for a loaded config, or ``""`` when nothing changed.

    E.g. ``Adapted preset 'qc' (saved in Tracking timelapse mode): removed
    Lineage; line → scatter``.
    """
    if not notes:
        return ""
    what = "the saved default view" if is_default_preset_name(preset_name) else f"preset {preset_name!r}"
    saved = next((spec.label for mode, spec in MODE_SPECS.items() if mode == saved_mode), None)
    origin = f" (saved in {saved} mode)" if saved else ""
    return f"Adapted {what}{origin}: " + "; ".join(notes)
