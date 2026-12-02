"""The KPI strip at the top of the main area, its settings popover, and the track / object count texts.

The strip shows the KPI cards of the current view mode (:data:`~bfs2.analytics.viewer_kpis.MODE_KPI_KEYS`:
no tracking cards on a plate) computed by :func:`~bfs2.analytics.viewer_kpis.compute_kpis`
over the rows the shared filter state selects. Every mode opens on **Objects**, whose
sub-line says how many of the objects in scope the filters and the QC rules hide.

The settings popover picks which cards each mode shows and, where the mode offers it,
the positivity marker and threshold, the control groups for Z′ and the focus class.
The choice lives in the ``dv-kpi-settings`` store and in the project's
``.data_viewer/viewer_settings.json`` (key ``kpi``), so it survives a relaunch. A saved
view carries it too (its ``kpi`` block): a preset Load, the launch default and a view
the assistant applies restore it (:func:`kpi_restore_values`).

The frame interval only reaches a rate or a duration when the project recorded it
(:func:`read_recorded_interval_min`) or the user typed one in the rail: the rail's
fallback of 1 min/frame is shown as "not recorded", never as a cadence.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from bfs2.analytics.feature_semantics import classify_column
from bfs2.analytics.presets import load_viewer_settings, save_viewer_settings
from bfs2.analytics.track_plots import track_keys
from bfs2.analytics.viewer_kpis import (
    AUTO_NEG_P99,
    MODE_KPI_KEYS,
    Z_METRICS,
    ControlSpec,
    KpiCard,
    KpiSettings,
    compute_kpis,
    roles_from_traits,
)
from bfs2.ui.dashboard.assistant_bridge import APPLIED_ID
from bfs2.ui.dashboard.chart_spec import DEFAULT_MAX_OBJECTS
from bfs2.ui.dashboard.context import ViewerContext
from bfs2.ui.dashboard.mode_state import mode_from_store, mode_store_data
from bfs2.ui.dashboard.modes import MODE_SPECS, ViewMode

__all__ = [
    "KPI_CARD_LABELS",
    "KPI_CONTROLS",
    "KPI_SETTINGS_ID",
    "KPI_SETTINGS_KEY",
    "SCENE_CONTROL",
    "ViewKpis",
    "cards_for_mode",
    "components",
    "interval_text",
    "kpi_card",
    "kpi_interval_min",
    "kpi_restore_values",
    "kpi_scope_text",
    "kpi_settings_from_store",
    "kpi_settings_payload",
    "kpi_strip",
    "load_kpi_store",
    "object_count_text",
    "plotted_track_count",
    "read_recorded_interval_min",
    "register",
    "register_settings_restore",
    "track_count_text",
    "view_kpis",
]

log = logging.getLogger(__name__)

# The store holding the KPI choices, and its key in viewer_settings.json.
KPI_SETTINGS_ID = "dv-kpi-settings"
KPI_SETTINGS_KEY = "kpi"

# The control-column choice meaning "explicit scene lists" (ControlSpec.column=None).
SCENE_CONTROL = "__scenes__"

# The settings popover's controls, as (component id, property), in the order the
# settings collector reads them and a restored view writes them.
KPI_CONTROLS: tuple[tuple[str, str], ...] = (
    ("dv-kpi-cards", "value"),
    ("dv-kpi-marker", "value"),
    ("dv-kpi-threshold", "value"),
    ("dv-kpi-threshold-auto", "checked"),
    ("dv-kpi-above", "value"),
    ("dv-kpi-control-col", "value"),
    ("dv-kpi-neg", "value"),
    ("dv-kpi-pos", "value"),
    ("dv-kpi-zmetric", "value"),
    ("dv-kpi-focus-class", "value"),
)

# What the rail's Interval field shows when the project recorded no interval
# (chart_spec.read_frame_interval_min's fallback): a placeholder, not a cadence.
FALLBACK_INTERVAL_MIN = 1.0

# Card names for the card chooser, by viewer_kpis card key.
KPI_CARD_LABELS: dict[str, str] = {
    "objects": "Objects",
    "tracks": "Tracks",
    "divisions": "Divisions",
    "mean_track_length": "Mean track length",
    "full_movie": "Full-movie tracks",
    "objects_first_last": "Objects first → last",
    "median_y": "Median Y",
    "timepoints": "Timepoints",
    "objects_per_frame": "Objects / frame",
    "fold_change": "Fold change",
    "median_y_trend": "Y trend",
    "class_shift": "Class shift",
    "groups": "Wells / scenes",
    "objects_per_group": "Objects / well",
    "class_mix": "Class mix",
    "positive_pct": "Positive %",
    "z_prime": "Z′",
    "low_confidence": "Low confidence",
}

_TONE_COLORS = {"ok": "teal", "warn": "yellow", "bad": "red"}
_TIME_MODES = ("tracking", "timelapse")
_HIDDEN = {"display": "none"}


# ------------------------------------------------------------------ counts (chart badges)
def plotted_track_count(df, fallback: int) -> int:
    """Count distinct tracks present in a chart DataFrame (pure).

    Uses the ``track_id`` column when present (the timeseries/trellis case);
    otherwise returns ``fallback`` (distribution/stacked-area frames carry no
    per-track column, so the caller's requested cap is the best estimate).
    A frame over several scenes counts each scene's track once
    (:func:`~bfs2.analytics.track_plots.track_keys`): track ids repeat per scene.
    """
    cols = getattr(df, "columns", [])
    if "track_id" in cols:
        return int(track_keys(df, "track_id").nunique())
    return int(fallback)


def track_count_text(
    shown: int,
    total: int,
    explicit_selection: bool = False,
    scene_total: int | None = None,
) -> str:
    """Build the "Showing N of M tracks" badge text (pure).

    ``shown`` is the number of tracks actually plotted and ``total`` the number
    of tracks that pass the filters. ``scene_total`` is the number of tracks in
    the scene; when the filters leave fewer, the badge says so, e.g. "Showing 5
    of 52 matching tracks (393 in scene)", so both numbers count the same rows.
    When fewer than ``total`` are shown and the user has not picked specific
    tracks, the "Max tracks to plot" cap is the reason, so a hint to raise it or
    pick tracks is appended. ``explicit_selection`` flags that the count
    reflects a user track selection (so we don't nag them to raise the cap).
    """
    shown = max(int(shown), 0)
    total = max(int(total), 0)
    base = f"Showing {shown:,} of {total:,} tracks"
    if scene_total is not None and int(scene_total) > total:
        base = f"Showing {shown:,} of {total:,} matching tracks ({int(scene_total):,} in scene)"
    if shown < total and not explicit_selection:
        return f"{base} — raise “Max tracks to plot” or pick specific tracks to see more"
    return base


def object_count_text(shown: int | None) -> str:
    """Build the chart badge text for a scene with no tracking results (pure).

    ``shown`` is the number of objects plotted, or ``None`` when the chart's frame
    is aggregated (histogram/box/stacked area) and has no per-object rows.
    """
    if shown is None:
        return "Showing objects (no tracking results)"
    shown = max(int(shown), 0)
    base = f"Showing {shown:,} objects (no tracking results)"
    if shown >= DEFAULT_MAX_OBJECTS:
        return f"{base} — capped at {DEFAULT_MAX_OBJECTS:,}; filter to narrow"
    return base


# ------------------------------------------------------------------ interval
def _positive(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def read_recorded_interval_min(project_root: str | None) -> float | None:
    """The project's ``frame_interval_min`` from ``configs/processing_parameters.csv``, or ``None``.

    Unlike :func:`~bfs2.ui.dashboard.chart_spec.read_frame_interval_min` there is
    no 1.0 fallback: a missing, blank, non-numeric or non-positive value means the
    cadence is unknown.
    """
    if not project_root:
        return None
    from pathlib import Path

    from bfs2.config.params_io import load_params_csv

    params = load_params_csv(Path(project_root) / "configs" / "processing_parameters.csv")
    return _positive(params.get("frame_interval_min"))


def kpi_interval_min(recorded: float | None, rail_value: Any) -> float | None:
    """Minutes per frame for the KPI rates: the rail's Interval unless it is the unrecorded fallback (pure).

    The rail opens on the recorded interval, or on 1 min/frame when none is
    recorded. A rail value of 1.0 with nothing recorded is that placeholder, so the
    cadence stays unknown (``None``); any other positive rail value is one the user
    entered and is used.
    """
    value = _positive(rail_value)
    if value is None:
        return _positive(recorded)
    if recorded is None and value == FALLBACK_INTERVAL_MIN:
        return None
    return value


def interval_text(interval_min: float | None) -> str:
    """``"Δt 5 min/frame"`` or ``"Δt not recorded"`` (pure)."""
    if interval_min is None:
        return "Δt not recorded"
    return f"Δt {interval_min:g} min/frame"


# ------------------------------------------------------------------ settings
def cards_for_mode(mode: str, chosen: Mapping[str, Sequence[str]] | None = None) -> list[str]:
    """The card keys ``mode`` shows: the user's choice for it (in the mode's order), else all (pure)."""
    keys = list(MODE_KPI_KEYS.get(mode, ()))
    picked = (chosen or {}).get(mode)
    if picked is None:
        return keys
    wanted = set(picked)
    return [k for k in keys if k in wanted]


def kpi_settings_from_store(data: Any) -> tuple[KpiSettings, dict[str, list[str]]]:
    """``(KpiSettings, cards per mode)`` from a ``dv-kpi-settings`` payload; bad values give defaults."""
    data = data if isinstance(data, Mapping) else {}
    cards_raw = data.get("cards")
    cards = (
        {str(m): [str(k) for k in keys] for m, keys in cards_raw.items() if isinstance(keys, (list, tuple))}
        if isinstance(cards_raw, Mapping)
        else {}
    )
    try:
        settings = KpiSettings.from_dict(data.get("settings") if isinstance(data.get("settings"), Mapping) else None)
    except ValueError as exc:
        log.info("[DV kpi] ignoring invalid KPI settings: %s", exc)
        settings = KpiSettings()
    return settings, cards


def kpi_settings_payload(
    current: Any,
    mode: str,
    cards: Sequence[str] | None,
    *,
    marker: str | None = None,
    threshold: Any = None,
    auto_threshold: bool = False,
    above: Any = "above",
    control_col: str | None = None,
    negative: Sequence[str] | None = None,
    positive: Sequence[str] | None = None,
    z_metric: str | None = None,
    focus_class: str | None = None,
) -> dict:
    """The ``dv-kpi-settings`` payload after the popover's controls changed (pure).

    ``cards`` is the card chooser's value for ``mode``; the other modes keep their
    choice. A blank threshold with Auto off leaves positivity unset.
    """
    _settings, chosen = kpi_settings_from_store(current)
    chosen = dict(chosen)
    if cards is not None and mode in MODE_KPI_KEYS:
        picked = [k for k in MODE_KPI_KEYS[mode] if k in set(cards)]
        # Every card is the default, so it is not stored as a choice.
        if picked == list(MODE_KPI_KEYS[mode]):
            chosen.pop(mode, None)
        else:
            chosen[mode] = picked
    settings = KpiSettings(
        marker=marker or None,
        threshold=AUTO_NEG_P99 if auto_threshold else _finite_or_none(threshold),
        above=str(above) != "below",
        controls=ControlSpec(
            negative=tuple(negative or ()),
            positive=tuple(positive or ()),
            column=None if control_col in (None, "", SCENE_CONTROL) else control_col,
        )
        if negative or positive
        else None,
        z_metric=z_metric if z_metric in Z_METRICS else "median_y",
        focus_class=focus_class or None,
    )
    return {"cards": chosen, "settings": settings.to_dict()}


def _normalized_payload(data: Any) -> dict:
    """``data`` in the shape :func:`kpi_settings_payload` returns, to compare against it."""
    settings, chosen = kpi_settings_from_store(data)
    return {"cards": chosen, "settings": settings.to_dict()}


def _finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_kpi_store(project_root: str | None) -> dict:
    """The saved KPI choices of the project (``{}`` when none are saved)."""
    if not project_root:
        return {}
    saved = load_viewer_settings(project_root).get(KPI_SETTINGS_KEY)
    return dict(saved) if isinstance(saved, Mapping) else {}


def _save_kpi_store(project_root: str | None, data: dict) -> None:
    if not project_root:
        return
    try:
        settings = load_viewer_settings(project_root)
        settings[KPI_SETTINGS_KEY] = data
        save_viewer_settings(project_root, settings)
    except OSError as exc:  # a read-only project still gets the choice for this session
        log.info("[DV kpi] could not save the KPI settings: %s", exc)


def kpi_restore_values(
    data: Any,
    mode: str,
    *,
    numeric: Sequence[str],
    categorical: Sequence[str],
    options_for: Callable[[str], Sequence[str]],
    classes: Sequence[str],
) -> tuple[list, dict]:
    """The popover values that show a saved KPI payload in ``mode``, and the store payload they make (pure).

    ``data`` is a view's ``kpi`` block (a ``dv-kpi-settings`` payload). The values are in
    :data:`KPI_CONTROLS` order, read the way the popover is built. A name this project
    lacks is dropped: a marker that is not one of ``numeric``, a control column that is
    not one of ``categorical`` (the controls fall back to scene lists, and their values
    with it), control values ``options_for(column)`` does not offer, and a focus class not
    in ``classes``. The payload is :func:`kpi_settings_payload` of those values, so the
    settings collector, which runs on them next, finds nothing to change.
    """
    settings, chosen = kpi_settings_from_store(data)
    controls = settings.controls
    column = (controls.column if controls else None) or SCENE_CONTROL
    negative, positive = (list(controls.negative), list(controls.positive)) if controls else ([], [])
    if column != SCENE_CONTROL and column not in categorical:
        column, negative, positive = SCENE_CONTROL, [], []
    offered = {str(v) for v in options_for(column)}
    negative = [v for v in negative if v in offered]
    positive = [v for v in positive if v in offered]
    marker = settings.marker if settings.marker in numeric else None
    focus = settings.focus_class if settings.focus_class in classes else None
    auto = settings.threshold == AUTO_NEG_P99
    threshold = settings.threshold if isinstance(settings.threshold, float) else ""
    above = "above" if settings.above else "below"
    cards = cards_for_mode(mode, chosen)
    values = [cards, marker, threshold, auto, above, column, negative, positive, settings.z_metric, focus]
    payload = kpi_settings_payload(
        data,
        mode,
        cards,
        marker=marker,
        threshold=threshold,
        auto_threshold=auto,
        above=above,
        control_col=column,
        negative=negative,
        positive=positive,
        z_metric=settings.z_metric,
        focus_class=focus,
    )
    return values, payload


# ------------------------------------------------------------------ rendering
def kpi_scope_text(mode_label: str, spec: Any, n_scenes: int) -> str:
    """The strip caption: ``"Plate KPIs · all 25 scenes"`` / ``"Tracking KPIs · scene S0"`` (pure)."""
    scenes = tuple(getattr(spec, "scenes", ()) or ())
    scene = getattr(spec, "scene", None)
    datasets = tuple(getattr(spec, "datasets", ()) or ())
    if scene:
        scope = f"scene {scene}"
    elif scenes:
        scope = f"{len(scenes)} of {n_scenes} scenes"
    else:
        scope = f"all {n_scenes} scenes" if n_scenes != 1 else "1 scene"
    if datasets:
        scope += f" · {len(datasets)} project{'s' if len(datasets) != 1 else ''}"
    return f"{mode_label} KPIs · {scope}"


def kpi_card(card: KpiCard):
    """One KPI card: label, value (in its tone colour) and sub-line, with the card's tooltip."""
    import dash_mantine_components as dmc
    from dash_iconify import DashIconify

    color = _TONE_COLORS.get(card.tone)
    border = f"3px solid var(--mantine-color-{color}-6)" if color else "3px solid transparent"
    clip = {"minWidth": 0, "overflow": "hidden", "textOverflow": "ellipsis", "whiteSpace": "nowrap"}
    tone = {"c": f"{color}.4"} if color else {}
    body = dmc.Paper(
        dmc.Stack(
            [
                dmc.Group(
                    [
                        DashIconify(icon=card.icon or "tabler:chart-dots", width=14, style={"flex": "0 0 auto"}),
                        dmc.Text(card.label, size="xs", c="dimmed", style=clip),
                    ],
                    gap=6,
                    wrap="nowrap",
                    style={"minWidth": 0},
                ),
                dmc.Text(
                    card.value,
                    id={"type": "dv-kpi-value", "key": card.key},
                    size="lg",
                    fw=700,
                    lh=1.2,
                    style=clip,
                    **tone,
                ),
                dmc.Text(card.sub or " ", size="xs", c="dimmed", lh=1.25),
            ],
            gap=2,
        ),
        id={"type": "dv-kpi-card", "key": card.key},
        withBorder=True,
        radius="md",
        px="sm",
        py=6,
        style={"borderLeft": border, "minWidth": 0, "overflow": "hidden", "height": "100%"},
    )
    if not card.tooltip:
        return body
    return dmc.Tooltip(body, label=card.tooltip, multiline=True, w=280, withArrow=True, openDelay=400)


def kpi_strip(cards: Sequence[KpiCard], caption: str, interval: str | None = None) -> list:
    """The ``dv-kpis`` children: a caption line (plus the interval badge in time modes) and the cards."""
    import dash_mantine_components as dmc
    from dash import html

    head = [dmc.Text(caption, size="xs", c="dimmed", fw=600)]
    if interval is not None:
        known = "not recorded" not in interval
        head.append(
            dmc.Tooltip(
                dmc.Badge(interval, size="xs", variant="light", color="indigo" if known else "gray", tt="none"),
                label=(
                    "Minutes per frame used for rates and durations."
                    if known
                    else "No frame interval is recorded (frame_interval_min in configs/processing_parameters.csv), "
                    "so rates and durations are per frame. Set Interval in the rail to use one."
                ),
                multiline=True,
                w=280,
                withArrow=True,
            )
        )
    grid = html.Div(
        [kpi_card(c) for c in cards],
        style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(150px, 1fr))", "gap": "8px"},
    )
    return [dmc.Group(head, gap="xs"), grid]


def _option(value: str, label: str | None = None) -> dict:
    return {"value": str(value), "label": str(label if label is not None else value)}


def _card_options(mode: str) -> list[dict]:
    return [_option(k, KPI_CARD_LABELS.get(k, k)) for k in MODE_KPI_KEYS.get(mode, ())]


def _assay_style(mode_data: Any, mode: ViewMode) -> dict:
    """The positivity / controls section shows where the mode's rail offers KPI settings."""
    visible = mode_data.get("visible") if isinstance(mode_data, Mapping) else None
    if isinstance(visible, Mapping) and "kpi_settings" in visible:
        return {} if visible["kpi_settings"] else dict(_HIDDEN)
    return {} if "kpi_settings" in MODE_SPECS[mode].rail_keys else dict(_HIDDEN)


def _control_options(store: Any, column: str | None, scenes: Sequence[str]) -> list[dict]:
    if column in (None, "", SCENE_CONTROL):
        return [_option(s) for s in scenes]
    return [_option(v) for v in store.category_values(column)]


def _settings_popover(vctx: ViewerContext, data: dict):
    import dash_mantine_components as dmc
    from dash_iconify import DashIconify

    mode = vctx.view_mode.mode
    settings, chosen = kpi_settings_from_store(data)
    controls = settings.controls
    control_col = (controls.column if controls else None) or SCENE_CONTROL
    control_opts = _control_options(vctx.store, control_col, vctx.scenes)
    class_col = vctx.traits.class_cols[0] if getattr(vctx.traits, "class_cols", ()) else None
    no_portal = {"withinPortal": False}
    assay = dmc.Stack(
        [
            dmc.Divider(label="Positive % and Z′", labelPosition="left"),
            dmc.Select(
                id="dv-kpi-marker",
                label="Marker feature",
                data=[_option(c) for c in vctx.numeric_cols],
                value=settings.marker,
                searchable=True,
                clearable=True,
                size="xs",
                comboboxProps=no_portal,
            ),
            dmc.Group(
                [
                    dmc.NumberInput(
                        id="dv-kpi-threshold",
                        label="Threshold",
                        value=settings.threshold if isinstance(settings.threshold, float) else "",
                        size="xs",
                        style={"flex": 1, "minWidth": 0},
                    ),
                    dmc.SegmentedControl(
                        id="dv-kpi-above",
                        data=[_option("above", ">"), _option("below", "<")],
                        value="above" if settings.above else "below",
                        size="xs",
                        style={"flex": "0 0 auto"},
                    ),
                ],
                align="flex-end",
                gap="xs",
                wrap="nowrap",
            ),
            dmc.Switch(
                id="dv-kpi-threshold-auto",
                label="Auto: 99th percentile of the negative controls",
                checked=settings.threshold == AUTO_NEG_P99,
                size="xs",
            ),
            dmc.Select(
                id="dv-kpi-control-col",
                label="Controls are",
                data=[_option(SCENE_CONTROL, "Scenes (pick below)"), *(_option(c) for c in vctx.categorical_cols)],
                value=control_col,
                allowDeselect=False,
                size="xs",
                comboboxProps=no_portal,
            ),
            dmc.MultiSelect(
                id="dv-kpi-neg",
                label="Negative controls",
                data=control_opts,
                value=list(controls.negative) if controls else [],
                searchable=True,
                clearable=True,
                size="xs",
                comboboxProps=no_portal,
            ),
            dmc.MultiSelect(
                id="dv-kpi-pos",
                label="Positive controls",
                data=control_opts,
                value=list(controls.positive) if controls else [],
                searchable=True,
                clearable=True,
                size="xs",
                comboboxProps=no_portal,
            ),
            dmc.Select(
                id="dv-kpi-zmetric",
                label="Z′ compares",
                data=[
                    _option("median_y", "median Y per group"),
                    _option("positive_pct", "positive % per group"),
                    _option("class_pct", "focus class % per group"),
                ],
                value=settings.z_metric,
                allowDeselect=False,
                size="xs",
                comboboxProps=no_portal,
            ),
            dmc.Select(
                id="dv-kpi-focus-class",
                label="Focus class (class cards)",
                data=[_option(v) for v in (vctx.store.category_values(class_col) if class_col else [])],
                value=settings.focus_class,
                placeholder="Most frequent class",
                clearable=True,
                size="xs",
                comboboxProps=no_portal,
            ),
        ],
        id="dv-kpi-assay",
        gap=6,
        style=_assay_style(mode_store_data(vctx.view_mode, vctx.traits), mode),
    )
    body = dmc.Stack(
        [
            dmc.Text("KPI cards", size="xs", fw=600, c="dimmed", tt="uppercase"),
            dmc.MultiSelect(
                id="dv-kpi-cards",
                label="Cards shown in this mode",
                data=_card_options(mode),
                value=cards_for_mode(mode, chosen),
                clearable=True,
                size="xs",
                comboboxProps=no_portal,
            ),
            assay,
        ],
        gap="xs",
    )
    return dmc.Popover(
        [
            dmc.PopoverTarget(
                dmc.ActionIcon(
                    DashIconify(icon="tabler:adjustments-horizontal", width=16),
                    id="dv-kpi-settings-button",
                    variant="subtle",
                    color="gray",
                    size="md",
                )
            ),
            dmc.PopoverDropdown(body),
        ],
        id="dv-kpi-settings-menu",
        position="bottom-end",
        width=320,
        shadow="md",
        withArrow=True,
        keepMounted=True,
        trapFocus=False,
    )


@dataclass(frozen=True)
class ViewKpis:
    """The KPI strip's content: the chosen cards, the scope caption and the interval badge (time modes)."""

    cards: list[KpiCard]
    caption: str
    interval: str | None


def view_kpis(
    vctx: ViewerContext,
    filter_data: Any,
    y: Any,
    mode_data: Any = None,
    kpi_data: Any = None,
    rail_interval: Any = None,
    recorded_interval: float | None = None,
) -> ViewKpis | None:
    """The cards the strip shows for this filter state, Y, mode and KPI settings (``None`` before the first filter state).

    The relation runs on its own DuckDB cursor, so the cards compute outside the
    store lock. ``recorded_interval`` is :func:`read_recorded_interval_min` of the project.
    """
    state = vctx.filter_state(filter_data)
    if state is None:
        return None
    store = vctx.store
    primary = (y or [None])[0] if isinstance(y, list) else y
    mode = mode_from_store(mode_data, vctx.view_mode.mode)
    settings, chosen = kpi_settings_from_store(kpi_data)
    fspec = vctx.filter_spec(state)
    rel = store.run_filtered(fspec)
    interval = kpi_interval_min(recorded_interval, rail_interval) if mode in _TIME_MODES else None
    roles = roles_from_traits(store.dataset_traits())
    y_label = classify_column(primary).short_label if primary else None
    cards = compute_kpis(rel, mode, roles, primary, settings, interval, y_label=y_label)
    wanted = set(cards_for_mode(mode, chosen))
    return ViewKpis(
        cards=[c for c in cards if c.key in wanted],
        caption=kpi_scope_text(MODE_SPECS[mode].short_label, fspec, len(store.scenes())),
        interval=interval_text(interval) if mode in _TIME_MODES else None,
    )


def components(vctx: ViewerContext) -> list:
    """The KPI strip (cards filled by the ``dv-kpis`` callback), its settings popover and store."""
    from dash import dcc, html

    saved = load_kpi_store(vctx.cfg.project_root)
    return [
        html.Div(
            [
                html.Div(id="dv-kpis", style={"flex": "1 1 auto", "minWidth": 0}),
                _settings_popover(vctx, saved),
                dcc.Store(id=KPI_SETTINGS_ID, data=saved),
            ],
            id="dv-kpi-strip",
            style={"display": "flex", "gap": "8px", "alignItems": "flex-start", "flex": "0 0 auto"},
        )
    ]


def register(app, vctx: ViewerContext) -> None:
    """Register the KPI strip, the card chooser's per-mode options and the settings collector."""
    from dash import Input, Output, State, callback, no_update

    store = vctx.store
    launch_mode = vctx.view_mode.mode
    project_root = vctx.cfg.project_root
    recorded_interval = read_recorded_interval_min(project_root)

    @callback(
        Output("dv-kpis", "children"),
        # P1-05: every rail filter, as the one collected filter state.
        Input("dv-filter-state", "data"),
        Input("dv-y", "value"),
        # F39/F40: re-fire after a classifier rebuild swaps the store.
        Input("dv-store-rev", "data"),
        Input("dv-mode-resolved", "data"),
        Input(KPI_SETTINGS_ID, "data"),
        Input("dv-interval-min", "value"),
    )
    def _update_kpis(filter_data, y, _store_rev, mode_data=None, kpi_data=None, rail_interval=None):
        view = view_kpis(vctx, filter_data, y, mode_data, kpi_data, rail_interval, recorded_interval)
        if view is None:  # the filter collector has not run yet
            return no_update
        return kpi_strip(view.cards, view.caption, view.interval)

    # A mode switch shows that mode's cards in the chooser, and the positivity /
    # controls section only where the mode offers it.
    @callback(
        Output("dv-kpi-cards", "data"),
        Output("dv-kpi-cards", "value"),
        Output("dv-kpi-assay", "style"),
        Input("dv-mode-resolved", "data"),
        State(KPI_SETTINGS_ID, "data"),
        prevent_initial_call=True,
    )
    def _kpi_cards_for_mode(mode_data, kpi_data):
        mode = mode_from_store(mode_data, launch_mode)
        _settings, chosen = kpi_settings_from_store(kpi_data)
        return _card_options(mode), cards_for_mode(mode, chosen), _assay_style(mode_data, mode)

    @callback(
        Output("dv-kpi-neg", "data"),
        Output("dv-kpi-pos", "data"),
        Output("dv-kpi-neg", "value"),
        Output("dv-kpi-pos", "value"),
        Input("dv-kpi-control-col", "value"),
        State("dv-kpi-neg", "value"),
        State("dv-kpi-pos", "value"),
        prevent_initial_call=True,
    )
    def _kpi_control_options(column, negative, positive):
        options = _control_options(store, column, store.scenes())
        valid = {o["value"] for o in options}
        return (
            options,
            options,
            [v for v in negative or [] if v in valid],
            [v for v in positive or [] if v in valid],
        )

    @callback(
        Output(KPI_SETTINGS_ID, "data"),
        *(Input(cid, prop) for cid, prop in KPI_CONTROLS),
        State("dv-mode-resolved", "data"),
        State(KPI_SETTINGS_ID, "data"),
        prevent_initial_call=True,
    )
    def _collect_kpi_settings(
        cards, marker, threshold, auto, above, control_col, negative, positive, z_metric, focus, mode_data, current
    ):
        payload = kpi_settings_payload(
            current,
            mode_from_store(mode_data, launch_mode),
            cards,
            marker=marker,
            threshold=threshold,
            auto_threshold=bool(auto),
            above=above,
            control_col=control_col,
            negative=negative,
            positive=positive,
            z_metric=z_metric,
            focus_class=focus,
        )
        if payload == _normalized_payload(current):
            return no_update
        _save_kpi_store(project_root, payload)
        return payload


def register_settings_restore(vctx: ViewerContext) -> None:
    """Register the callback that restores the strip's settings from a loaded view.

    A view a preset Load, the launch default or the assistant applies brings its KPI
    settings (its ``kpi`` block) back: the popover's controls and the store, saved for
    the project like a choice made in the popover. A view saved without them leaves
    the strip alone. A view-mode switch keeps the strip's choice, which is already
    kept per mode. :func:`bfs2.ui.dashboard.view_config.register` calls this after
    registering its own view loaders, which share these Inputs.
    """
    from dash import Input, Output, State, callback, ctx, no_update

    from bfs2.analytics.presets import load_presets
    from bfs2.ui.dashboard.view_config import kpi_settings_from_view_config, loaded_view_config

    store = vctx.store
    launch_mode = vctx.view_mode.mode
    project_root = vctx.cfg.project_root

    @callback(
        *(Output(cid, prop, allow_duplicate=True) for cid, prop in KPI_CONTROLS),
        Output(KPI_SETTINGS_ID, "data", allow_duplicate=True),
        Input("dv-preset-load", "n_clicks"),
        Input("dv-bootstrap", "n_intervals"),
        Input(APPLIED_ID, "data"),
        State("dv-preset-select", "value"),
        State("dv-mode-resolved", "data"),
        prevent_initial_call=True,
    )
    def _restore_kpi_settings(_load, _boot, applied, selected, mode_data):
        config = loaded_view_config(
            load_presets(vctx.presets_root),
            ctx.triggered_id,
            selected=selected,
            mode=launch_mode,
            applied=applied,
            applied_trigger=APPLIED_ID,
        )
        block = kpi_settings_from_view_config(config)
        if block is None:
            return (no_update,) * (len(KPI_CONTROLS) + 1)
        traits = store.dataset_traits()
        values, payload = kpi_restore_values(
            block,
            mode_from_store(mode_data, launch_mode),
            numeric=store.numeric_feature_columns(),
            categorical=store.categorical_columns(),
            options_for=lambda column: [o["value"] for o in _control_options(store, column, store.scenes())],
            classes=store.category_values(traits.class_col) if traits.class_col else [],
        )
        _save_kpi_store(project_root, payload)
        return (*values, payload)
