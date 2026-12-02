"""Active-filter chips, undo/redo of filter states, and saved filter sets (P1-10).

A row above the main chart reads "N of M objects" and shows one chip per active
clause of the filter state, each with the rows that clause alone removes
(``store.filter_impacts``, leave-one-out). The ``x`` on a chip clears exactly that
clause by writing its control (or row), and a selection chip clears the object
selection. Undo and Redo walk a bounded history of filter states. Filter sets are
named filter states saved per project in ``<project>/.data_viewer/filter_sets.json``,
independent of the layout and the scene: applying one restores its filters (its
rows through the filter rows' restore store) wherever it is applied.

Every change these make goes through :func:`control_writes`: it writes only the
controls whose value changes, and the filter rows' published predicates in the
same response, so the collector sees one change and every view redraws once.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from bfs2.analytics.presets import PRESETS_DIRNAME, _atomic_write_json, sanitize_preset_name
from bfs2.ui.dashboard.context import ViewerContext
from bfs2.ui.dashboard.filter_spec_builder import QC_FILTER_DEFAULTS
from bfs2.ui.dashboard.filter_state import (
    CATEGORICAL_SPEC_ID,
    FILTER_STATE_ID,
    NUMERIC_SPEC_ID,
    OBJECT_KEYS_ID,
    ROWS_PID,
    FilterState,
)
from bfs2.ui.dashboard.modes import ALL_SCENES, offered_scene

log = logging.getLogger(__name__)

__all__ = [
    "CHIPS_ID",
    "COUNT_ID",
    "FILTER_SETS_FILENAME",
    "HISTORY_ID",
    "HISTORY_LIMIT",
    "KEEP",
    "PENDING_TRACKS",
    "REDO_ID",
    "UNDO_ID",
    "WRITES",
    "Chip",
    "apply_filter_set",
    "chips_for",
    "components",
    "control_writes",
    "count_text",
    "delete_filter_set",
    "drop_unknown_columns",
    "filter_set_payload",
    "filter_sets_path",
    "history_push",
    "history_step",
    "load_filter_sets",
    "pending_tracks",
    "register",
    "resume_tracks",
    "save_filter_set",
    "with_offered_scene",
]

CHIPS_ID = "dv-filter-chips"
COUNT_ID = "dv-filter-count"
HISTORY_ID = "dv-filter-history"
UNDO_ID = "dv-filter-undo"
REDO_ID = "dv-filter-redo"
CHIP_X = "dv-chip-x"
SETS_OPEN_ID = "dv-filtersets-btn"
SETS_NAME_ID = "dv-filterset-name"
SETS_SAVE_ID = "dv-filterset-save"
SETS_SELECT_ID = "dv-filterset-select"
SETS_APPLY_ID = "dv-filterset-apply"
SETS_DELETE_ID = "dv-filterset-delete"
SETS_STATUS_ID = "dv-filterset-status"

# The most filter states Undo can walk back through.
HISTORY_LIMIT = 50
# The history entry holding tracks an undo/redo restores across a scene change (pending_tracks).
PENDING_TRACKS = "pending_tracks"
FILTER_SETS_FILENAME = "filter_sets.json"
_SETS_VERSION = 1
_RESTORE_ID = {"type": "dvfr-restore", "pid": ROWS_PID}

# The controls a filter state is written back to, as (key, component id, property),
# in the Output order of every callback that writes them.
WRITES: tuple[tuple[str, Any, str], ...] = (
    ("scene", "dv-scene", "value"),
    ("tracks", "dv-tracks", "value"),
    ("classes", "dv-class-filter", "value"),
    ("tp_range", "dv-tp-filter", "value"),
    ("conf", "dv-conf-filter", "value"),
    ("restore", _RESTORE_ID, "data"),
    ("numeric", NUMERIC_SPEC_ID, "data"),
    ("categorical", CATEGORICAL_SPEC_ID, "data"),
    ("outlier_factor", "dv-outlier-factor", "value"),
    ("outlier_direction", "dv-outlier-direction", "value"),
    ("min_track_length", "dv-min-track-length", "value"),
    ("qc_edge", "dv-qc-edge", "value"),
    ("qc_mode", "dv-qc-mode", "value"),
    ("object_keys", OBJECT_KEYS_ID, "data"),
    # The multi-project Projects selection (C2): undo/redo walk it back like the scene.
    ("datasets", "dv-datasets", "value"),
)
_WRITE_KEYS = tuple(key for key, _cid, _prop in WRITES)


class _Keep:
    """The :func:`control_writes` marker for "leave this control as it is"."""

    def __repr__(self) -> str:
        return "KEEP"


KEEP = _Keep()
_QC_KEYS = ("outlier_factor", "outlier_direction", "min_track_length", "qc_edge", "qc_mode")

# What a filter set leaves to the view it is applied in: the scene, the projects
# and the track/object selections belong to one dataset, not to a reusable filter.
_SET_SKIPPED = ("scene", "tracks", "object_keys", "datasets")


# ------------------------------------------------------------------ chips (pure)
@dataclass(frozen=True)
class Chip:
    """One active clause: its ``filter_impacts`` key, its label, and whether ``x`` can clear it."""

    key: str
    label: str
    removable: bool = True


def _number(value: float) -> str:
    av = abs(value)
    if av != 0 and (av >= 1e5 or av < 1e-3):
        return f"{value:.3g}"
    return f"{value:,.4g}" if av < 1000 else f"{value:,.0f}"


def _range_text(lo: float | None, hi: float | None, percentile: bool) -> str:
    def show(v: float) -> str:
        return f"p{_number(v)}" if percentile else _number(v)

    if lo is not None and hi is not None:
        return f"{show(lo)} – {show(hi)}"
    if lo is not None:
        return f"≥ {show(lo)}"
    return f"≤ {show(hi)}" if hi is not None else "any"


def _values_text(values: Sequence[str], limit: int = 3) -> str:
    shown = ", ".join(str(v) for v in values[:limit])
    return shown if len(values) <= limit else f"{shown} +{len(values) - limit}"


def _full(value: Any, full: Sequence[float] | None) -> bool:
    """True when the window ``value`` covers ``full`` (the control at its default)."""
    if not isinstance(value, (list, tuple)) or len(value) != 2 or full is None:
        return value is None
    try:
        return float(value[0]) <= float(full[0]) and float(value[1]) >= float(full[1])
    except (TypeError, ValueError):
        return False


def chips_for(
    state: FilterState,
    labels: Mapping[str, str] | None = None,
    *,
    tp_full: Sequence[float] | None = None,
    scene_removable: bool = False,
) -> list[Chip]:
    """One chip per active clause of ``state``, keyed like ``store.filter_impacts`` (pure).

    ``labels`` maps feature columns to short names. A timepoint window that covers
    ``tp_full`` and a confidence window of [0, 1] are no clause. The scene chip shows
    only where the scene picker offers "All scenes" (``scene_removable``), which its
    ``x`` selects.
    """
    labels = labels or {}
    chips: list[Chip] = []
    if state.scene is not None and scene_removable:
        chips.append(Chip("scene", f"Scene: {state.scene}"))
    elif len(state.scenes) > 1:
        chips.append(Chip("scenes", f"Scenes: {_values_text(state.scenes)}"))
    if state.tracks:
        n = len(state.tracks)
        chips.append(Chip("track_ids", f"Track{'s' if n != 1 else ''}: {_values_text([str(t) for t in state.tracks])}"))
    if state.classes:
        chips.append(Chip("classes", f"Class: {_values_text([str(c) for c in state.classes])}"))
    if state.tp_range is not None and not _full(state.tp_range, tp_full):
        lo, hi = state.tp_range
        chips.append(Chip("timepoint", f"Timepoints: {_number(float(lo))} – {_number(float(hi))}"))
    if not _full(state.conf, (0.0, 1.0)):
        lo, hi = state.conf or (0.0, 1.0)
        chips.append(Chip("confidence", f"Confidence: {_number(float(lo))} – {_number(float(hi))}"))
    for row in state.numeric:
        if row.lo is None and row.hi is None:
            continue
        label = labels.get(row.column, row.column)
        text = _range_text(row.lo, row.hi, row.mode == "percentile")
        missing = " (+missing)" if row.include_missing else ""
        chips.append(Chip(f"numeric:{row.column}", f"{label}: {'not ' if row.invert else ''}{text}{missing}"))
    seen: dict[str, int] = {}
    for cat in state.categorical:
        seen[cat.column] = seen.get(cat.column, 0) + 1
        key = f"categorical:{cat.column}" + (f"#{seen[cat.column]}" if seen[cat.column] > 1 else "")
        chips.append(Chip(key, f"{cat.column}: {'not ' if cat.exclude else ''}{_values_text(list(cat.values))}"))
    if state.object_keys:
        n = len(state.object_keys)
        extra = f" · {state.selection_label}" if state.selection_label else ""
        chips.append(Chip("object_keys", f"Selection: {n:,} object{'s' if n != 1 else ''}{extra}"))
    names = {"size_outlier": "size outliers", "short_track": "short tracks", "edge": "edge objects"}
    flags = state.qc_flags()
    if flags and flags[0][1] == "only":
        chips.append(Chip("qc:only", f"Only flagged: {', '.join(names[f] for f, _ in flags)}"))
    else:
        for flag, _mode in flags:
            text = names[flag]
            if flag == "short_track":
                text += f" (< {int(state.min_track_length)} frames)"
            chips.append(Chip(f"qc:{flag}", f"Hiding {text}"))
    return chips


def count_text(shown: int, total: int) -> str:
    """The chip row's lead: ``"N of M objects"``, and how many the filters hide (pure)."""
    hidden = total - shown
    lead = f"{shown:,} of {total:,} objects"
    return f"{lead} · {hidden:,} hidden" if hidden > 0 else lead


# ------------------------------------------------------------ writes (pure)
def _control_values(state: FilterState, tp_full: Sequence[int]) -> dict[str, Any]:
    """Each written control's value for ``state`` (unset controls at their open defaults)."""
    payload = state.to_store()
    numeric = payload["numeric"]
    categorical = payload["categorical"]
    values = {
        "scene": ALL_SCENES if not state.scenes else payload["scene"],
        "tracks": [str(t) for t in state.tracks],
        "classes": list(state.classes),
        "tp_range": list(state.tp_range) if state.tp_range is not None else [int(tp_full[0]), int(tp_full[1])],
        "conf": list(state.conf) if state.conf is not None else [0.0, 1.0],
        "restore": [*numeric, *categorical],
        "numeric": numeric,
        "categorical": categorical,
        "object_keys": payload["object_keys"],
        "datasets": list(state.datasets),
    }
    for key in _QC_KEYS:
        values[key] = QC_FILTER_DEFAULTS[key] if payload[key] is None else payload[key]
    return values


def _picker_scene(state: FilterState) -> Any:
    """The scene picker's value for ``state``: one scene, or "All scenes" for none."""
    return state.scene if state.scenes else ALL_SCENES


def with_offered_scene(target: FilterState, current: FilterState | None, scene_options: Any) -> FilterState:
    """``target`` with a scene the scene picker offers (pure).

    Undo/Redo restores the scene a past state held, which the picker may no longer
    offer: "All scenes" from plate mode after a switch to tracking or single mode
    (one scene at a time). The picker then stays on ``current``'s scene where it is
    offered, else takes the first one offered. ``scene_options`` is the picker's
    ``data``; without it ``target`` is returned unchanged.
    """
    values = [str(o.get("value")) for o in scene_options or [] if isinstance(o, Mapping)]
    wanted = _picker_scene(target)
    if not values or len(target.scenes) > 1 or wanted in values:
        return target
    picked = offered_scene(wanted, values, None if current is None else _picker_scene(current))
    if picked is None:
        return target
    return replace(target, scenes=() if picked == ALL_SCENES else (picked,))


def control_writes(target: FilterState, current: FilterState | None, *, tp_full: Sequence[int]) -> list[Any]:
    """The values to write to :data:`WRITES` to turn ``current`` into ``target``; :data:`KEEP` = leave it (pure).

    Only controls whose value changes are written: Dash re-fires every callback on a
    property a response sets, even to an equal value (a scene set to itself would
    re-fit the lineage). ``None`` is a real value here (no object selection). The
    filter rows are rebuilt (``restore``) together with the predicates they publish,
    so the filter state changes once.
    """
    new = _control_values(target, tp_full)
    old = _control_values(current or FilterState(), tp_full) if current is not None else {}
    out: list[Any] = []
    rows_changed = new["numeric"] != old.get("numeric") or new["categorical"] != old.get("categorical")
    for key in _WRITE_KEYS:
        if key in ("restore", "numeric", "categorical"):
            out.append(new[key] if rows_changed else KEEP)
        elif key not in old or new[key] != old[key]:
            out.append(new[key])
        else:
            out.append(KEEP)
    return out


# ----------------------------------------------------------- history (pure)
def history_push(history: Mapping[str, Any] | None, payload: dict, limit: int = HISTORY_LIMIT) -> dict | None:
    """The history after the filter state became ``payload``; ``None`` when it is the current entry.

    A new state drops whatever Redo could have reached and is appended; the oldest
    entries fall off past ``limit``.
    """
    stack = list((history or {}).get("stack") or [])
    pos = int((history or {}).get("pos", len(stack) - 1))
    if stack and 0 <= pos < len(stack) and stack[pos] == payload:
        return None
    stack = [*stack[: pos + 1], payload][-limit:]
    return {"stack": stack, "pos": len(stack) - 1}


def history_step(history: Mapping[str, Any] | None, step: int) -> tuple[dict, dict] | None:
    """``(new history, the state to restore)`` after ``step`` (-1 undo, +1 redo); ``None`` at either end."""
    stack = list((history or {}).get("stack") or [])
    pos = int((history or {}).get("pos", len(stack) - 1)) + step
    if not stack or not 0 <= pos < len(stack):
        return None
    return {"stack": stack, "pos": pos}, stack[pos]


def history_buttons(history: Mapping[str, Any] | None) -> tuple[bool, bool]:
    """``(undo disabled, redo disabled)`` for ``history``."""
    stack = list((history or {}).get("stack") or [])
    pos = int((history or {}).get("pos", len(stack) - 1))
    return pos <= 0, pos >= len(stack) - 1


def pending_tracks(history: Mapping[str, Any], target: FilterState, current: FilterState | None) -> dict:
    """``history`` holding ``target``'s tracks when an undo/redo to it also changes the scene (pure).

    The scene picker clears the track selection on every scene change (they belong to
    the old scene: ``selection._clear_tracks_on_scene_change``), after the response
    that wrote the scene and the tracks together, so the tracks are kept here and put
    back once the filter state reaches ``target``'s scene (:func:`resume_tracks`).
    """
    out = {k: v for k, v in history.items() if k != PENDING_TRACKS}
    if target.tracks and current is not None and _picker_scene(target) != _picker_scene(current):
        out[PENDING_TRACKS] = {"scene": _picker_scene(target), "tracks": [str(t) for t in target.tracks]}
    return out


def resume_tracks(history: Any, state: FilterState | None) -> tuple[Any, FilterState | None]:
    """``(history without its pending tracks, state with them back)`` for the collected ``state`` (pure).

    The state is ``None`` (nothing to write) unless ``history`` holds tracks pending
    for ``state``'s scene and ``state`` has none. The pending entry is dropped either
    way, so it applies once and a later scene change by hand still clears the tracks.
    """
    if not isinstance(history, Mapping) or PENDING_TRACKS not in history:
        return history, None
    pending = history[PENDING_TRACKS] or {}
    rest = {k: v for k, v in history.items() if k != PENDING_TRACKS}
    if state is None or state.tracks or _picker_scene(state) != pending.get("scene"):
        return rest, None
    return rest, replace(state, tracks=tuple(str(t) for t in pending.get("tracks") or ()))


# ------------------------------------------------------- filter sets (files)
def filter_sets_path(project_root: str | os.PathLike[str]) -> Path:
    """``<project_root>/.data_viewer/filter_sets.json`` (not created here)."""
    return Path(project_root) / PRESETS_DIRNAME / FILTER_SETS_FILENAME


def load_filter_sets(project_root: str | os.PathLike[str] | None, *, strict: bool = False) -> dict[str, dict]:
    """The project's saved filter sets, ``{name: filter state payload}``; a missing file is ``{}``.

    An unreadable or malformed file is ``{}`` too, unless ``strict`` (what a save or a
    delete reads with): then it raises ``ValueError`` naming the file, so rewriting it
    never drops the sets it could not read.
    """
    if not project_root:
        return {}
    path = filter_sets_path(project_root)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        if strict:
            raise ValueError(f"Could not read {path} ({exc}); fix or remove that file first.") from exc
        return {}
    sets = (data.get("sets") or {}) if isinstance(data, dict) else None
    if not isinstance(sets, dict):
        if strict:
            raise ValueError(f"{path} does not hold filter sets; fix or remove that file first.")
        return {}
    return {str(k): dict(v) for k, v in sets.items() if isinstance(v, dict)}


def _write_sets(project_root: str | os.PathLike[str], sets: Mapping[str, dict]) -> None:
    path = filter_sets_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(path, {"version": _SETS_VERSION, "sets": dict(sorted(sets.items()))})


def filter_set_payload(state: FilterState) -> dict:
    """What a filter set keeps of ``state``: its filters, not the scene or the track/object selections."""
    payload = state.to_store()
    for key in _SET_SKIPPED:
        payload.pop(key, None)
    return payload


def save_filter_set(project_root: str | os.PathLike[str], name: str, state: FilterState) -> str:
    """Save ``state``'s filters as the set ``name`` (replacing one of that name); returns the stored name."""
    clean = sanitize_preset_name(name)
    sets = load_filter_sets(project_root, strict=True)
    sets[clean] = filter_set_payload(state)
    _write_sets(project_root, sets)
    return clean


def delete_filter_set(project_root: str | os.PathLike[str], name: str) -> bool:
    """Delete the set ``name``; ``False`` when there was none."""
    sets = load_filter_sets(project_root, strict=True)
    if name not in sets:
        return False
    del sets[name]
    _write_sets(project_root, sets)
    return True


def apply_filter_set(
    current: FilterState,
    payload: Mapping[str, Any],
    *,
    columns: Sequence[str],
    class_values: Sequence[str],
) -> tuple[FilterState, list[str]]:
    """``current`` with the set's filters, and notes on what this project cannot apply (pure).

    The scene and the track/object selections stay as they are. A feature or category
    row on a column this project lacks is skipped, and so are classes it does not
    have (all of them when it has no classifier predictions).
    """
    saved = FilterState.from_store({**dict(payload), "version": payload.get("version", 2)}) or FilterState()
    saved, missing = drop_unknown_columns(saved, columns)
    notes: list[str] = []
    if missing:
        notes.append(f"Skipped filters on columns this project does not have: {', '.join(missing)}.")
    valid_classes = {str(c) for c in class_values}
    classes = tuple(c for c in saved.classes if str(c) in valid_classes)
    if len(classes) != len(saved.classes):
        lost = [str(c) for c in saved.classes if str(c) not in valid_classes]
        notes.append(f"Skipped classes this project does not have: {', '.join(lost)}.")
    target = replace(
        saved,
        scenes=current.scenes,
        tracks=current.tracks,
        object_keys=current.object_keys,
        selection_source=current.selection_source,
        selection_label=current.selection_label,
        datasets=current.datasets,
        classes=classes,
        version=current.version,
    )
    return target, notes


def drop_unknown_columns(state: FilterState, columns: Sequence[str]) -> tuple[FilterState, list[str]]:
    """``state`` without its feature and category rows on columns not in ``columns``, and those columns (pure)."""
    known = {str(c) for c in columns}
    columns_used = [*(r.column for r in state.numeric), *(r.column for r in state.categorical)]
    missing = list(dict.fromkeys(c for c in columns_used if c not in known))
    if not missing:
        return state, []
    numeric = tuple(r for r in state.numeric if r.column in known)
    categorical = tuple(r for r in state.categorical if r.column in known)
    return replace(state, numeric=numeric, categorical=categorical), missing


# ------------------------------------------------------------------ layout
def _chip_component(chip: Chip, impact: int | None):
    import dash_mantine_components as dmc
    from dash import html
    from dash_iconify import DashIconify

    text = chip.label if impact is None else f"{chip.label}  −{impact:,}"
    remove = (
        dmc.ActionIcon(
            DashIconify(icon="tabler:x", width=12),
            id={"type": CHIP_X, "key": chip.key},
            n_clicks=0,
            size="xs",
            variant="transparent",
            color="gray",
            **{"aria-label": f"Remove {chip.label}"},
        )
        if chip.removable
        else None
    )
    badge = dmc.Badge(
        text, rightSection=remove, variant="light", color="indigo", size="lg", radius="sm", tt="none", fw=500
    )
    hint = f"{chip.label}: removes {impact:,} objects given the other filters" if impact is not None else chip.label
    return html.Span(badge, title=hint)


def components(vctx: ViewerContext) -> list:
    """The chip row above the grid: counts, chips, Undo/Redo and the filter sets popover."""
    import dash_mantine_components as dmc
    from dash import dcc, html
    from dash_iconify import DashIconify

    set_names = sorted(load_filter_sets(vctx.cfg.project_root))
    sets_panel = dmc.Stack(
        [
            dmc.Text("Filter sets", size="sm", fw=600),
            dmc.Group(
                [
                    dmc.TextInput(id=SETS_NAME_ID, placeholder="Name this filter set", size="xs", style={"flex": 1}),
                    dmc.Button("Save", id=SETS_SAVE_ID, n_clicks=0, size="xs"),
                ],
                gap=4,
                wrap="nowrap",
            ),
            dmc.Group(
                [
                    dmc.Select(
                        id=SETS_SELECT_ID,
                        data=[{"label": n, "value": n} for n in set_names],
                        value=None,
                        placeholder="Saved filter sets",
                        size="xs",
                        searchable=True,
                        style={"flex": 1},
                        comboboxProps={"withinPortal": False},
                    ),
                    dmc.Button("Apply", id=SETS_APPLY_ID, n_clicks=0, size="xs", variant="light"),
                    dmc.ActionIcon(
                        DashIconify(icon="tabler:trash", width=14),
                        id=SETS_DELETE_ID,
                        n_clicks=0,
                        size="md",
                        variant="subtle",
                        color="red",
                        **{"aria-label": "Delete the selected filter set"},
                    ),
                ],
                gap=4,
                wrap="nowrap",
            ),
            dmc.Text(id=SETS_STATUS_ID, size="xs", c="dimmed"),
        ],
        gap=6,
    )
    controls = dmc.Group(
        [
            dmc.Tooltip(
                dmc.ActionIcon(
                    DashIconify(icon="tabler:arrow-back-up", width=16),
                    id=UNDO_ID,
                    n_clicks=0,
                    disabled=True,
                    variant="subtle",
                    **{"aria-label": "Undo the last filter change"},
                ),
                label="Undo filter change",
            ),
            dmc.Tooltip(
                dmc.ActionIcon(
                    DashIconify(icon="tabler:arrow-forward-up", width=16),
                    id=REDO_ID,
                    n_clicks=0,
                    disabled=True,
                    variant="subtle",
                    **{"aria-label": "Redo the filter change"},
                ),
                label="Redo filter change",
            ),
            dmc.Popover(
                [
                    dmc.PopoverTarget(
                        dmc.Button(
                            "Filter sets",
                            id=SETS_OPEN_ID,
                            n_clicks=0,
                            size="xs",
                            variant="default",
                            leftSection=DashIconify(icon="tabler:bookmarks", width=14),
                        )
                    ),
                    dmc.PopoverDropdown(sets_panel),
                ],
                id="dv-filtersets-popover",
                width=340,
                position="bottom-end",
                shadow="md",
                # Kept mounted like the Views menu: a dropdown that unmounted on close came
                # back with its name, status and Save shown blank and dead (Save clicks
                # stopped registering) the second time it was opened.
                keepMounted=True,
                trapFocus=False,
            ),
        ],
        gap=4,
        wrap="nowrap",
    )
    bar = dmc.Group(
        [
            dmc.Text("", id=COUNT_ID, size="sm", fw=600, style={"whiteSpace": "nowrap"}),
            html.Div(
                [],
                id=CHIPS_ID,
                style={"display": "flex", "flexWrap": "wrap", "gap": "6px", "flex": 1, "minWidth": 0},
            ),
            controls,
        ],
        gap="sm",
        wrap="nowrap",
        align="center",
    )
    return [html.Div([bar, dcc.Store(id=HISTORY_ID, data=None)], id="dv-filter-chipbar")]


# --------------------------------------------------------------- callbacks
def _impacts(vctx: ViewerContext, state: FilterState) -> tuple[dict[str, int], int, int]:
    """``(impacts, shown, total)`` of ``state`` on the store; empty and zero when the store fails."""
    from bfs2.analytics.viewer_kpis import filter_impact

    store = vctx.store
    spec = vctx.filter_spec(state)
    try:
        impacts = store.filter_impacts(spec)
        counts = filter_impact(store.run_filtered(spec))
    except Exception as exc:  # noqa: BLE001 - the chip row must never 500 the page
        log.warning("[DV chips] could not count the filters' impact: %s", exc)
        return {}, 0, 0
    return impacts, int(counts.shown), int(counts.total)


def register(app, vctx: ViewerContext) -> None:
    """Register the chip row, the chip ``x``, Undo/Redo and the filter set callbacks."""
    from dash import ALL, Input, Output, State, callback, no_update
    from dash import ctx as dash_ctx

    from bfs2.ui.dashboard.feature_browser import display_labels

    tp_full = (vctx.tp_min, vctx.tp_max)
    root = vctx.cfg.project_root
    write_outputs = tuple(Output(cid, prop, allow_duplicate=True) for _key, cid, prop in WRITES)

    def _writes(target: FilterState, current: FilterState | None) -> list[Any]:
        return [no_update if v is KEEP else v for v in control_writes(target, current, tp_full=tp_full)]

    skip_writes = [no_update] * len(WRITES)

    @callback(
        Output(CHIPS_ID, "children"),
        Output(COUNT_ID, "children"),
        Input(FILTER_STATE_ID, "data"),
        Input("dv-store-rev", "data"),
        State("dv-scene", "data"),
        prevent_initial_call=True,
    )
    def _render_chips(filter_data, _store_rev, scene_options):
        state = FilterState.from_store(filter_data)
        if state is None:
            return no_update, no_update
        offers_all = any(isinstance(o, Mapping) and o.get("value") == ALL_SCENES for o in scene_options or [])
        labels = display_labels(vctx.store.numeric_feature_columns())
        chips = chips_for(state, labels, tp_full=tp_full, scene_removable=offers_all)
        impacts, shown, total = _impacts(vctx, state)
        children = [_chip_component(chip, impacts.get(chip.key)) for chip in chips]
        return children, count_text(shown, total)

    @callback(
        *write_outputs,
        Input({"type": CHIP_X, "key": ALL}, "n_clicks"),
        State(FILTER_STATE_ID, "data"),
        prevent_initial_call=True,
    )
    def _remove_chip(_clicks, filter_data):
        trig = dash_ctx.triggered_id
        clicked = dash_ctx.triggered and dash_ctx.triggered[0].get("value")
        state = FilterState.from_store(filter_data)
        if not isinstance(trig, Mapping) or not clicked or state is None:
            return skip_writes
        return _writes(state.without(str(trig["key"])), state)

    @callback(
        Output(HISTORY_ID, "data"),
        Output(UNDO_ID, "disabled"),
        Output(REDO_ID, "disabled"),
        *write_outputs,
        Input(FILTER_STATE_ID, "data"),
        Input(UNDO_ID, "n_clicks"),
        Input(REDO_ID, "n_clicks"),
        State(HISTORY_ID, "data"),
        State("dv-scene", "data"),
        prevent_initial_call=True,
    )
    def _history(filter_data, _undo, _redo, history, scene_options=None):
        trig = dash_ctx.triggered_id
        if trig in (UNDO_ID, REDO_ID):
            stepped = history_step(history, -1 if trig == UNDO_ID else 1)
            if stepped is None:
                return no_update, *history_buttons(history), *skip_writes
            new_history, payload = stepped
            # A store swap since (a dropped comparison classifier or project) can have
            # removed a column an older state filtered on: rebuilding that row would query it.
            target, dropped = drop_unknown_columns(
                FilterState.from_store(payload) or FilterState(), vctx.store.all_columns()
            )
            if dropped:
                log.warning("[DV chips] undo/redo left out filters on columns the data no longer has: %s", dropped)
            current = FilterState.from_store(filter_data)
            shown = with_offered_scene(target, current, scene_options)
            restored = shown.to_store()
            if restored != payload:
                # The controls will hold ``shown`` (another scene, or rows on dropped columns
                # left out): record it at this step, so the collector's echo of it is no new
                # entry and Redo still reaches the later ones.
                stack = list(new_history["stack"])
                stack[new_history["pos"]] = restored
                new_history = {**new_history, "stack": stack}
            return pending_tracks(new_history, shown, current), *history_buttons(new_history), *_writes(shown, current)
        if not isinstance(filter_data, Mapping):
            return no_update, no_update, no_update, *skip_writes
        collected = FilterState.from_store(filter_data)
        resumed, put_back = resume_tracks(history, collected)
        if put_back is not None:
            return resumed, *history_buttons(resumed), *_writes(put_back, collected)
        new_history = history_push(resumed, dict(filter_data))
        if new_history is None:
            return (no_update if resumed == history else resumed), *history_buttons(resumed), *skip_writes
        return new_history, *history_buttons(new_history), *skip_writes

    @callback(
        Output(SETS_SELECT_ID, "data"),
        Output(SETS_SELECT_ID, "value"),
        Output(SETS_STATUS_ID, "children"),
        *write_outputs,
        Input(SETS_OPEN_ID, "n_clicks"),
        Input(SETS_SAVE_ID, "n_clicks"),
        Input(SETS_APPLY_ID, "n_clicks"),
        Input(SETS_DELETE_ID, "n_clicks"),
        State(SETS_NAME_ID, "value"),
        State(SETS_SELECT_ID, "value"),
        State(FILTER_STATE_ID, "data"),
        prevent_initial_call=True,
    )
    def _filter_sets(_open, _save, _apply, _delete, name, selected, filter_data):
        trig = dash_ctx.triggered_id
        state = FilterState.from_store(filter_data) or FilterState()

        def options() -> list[dict]:
            return [{"label": n, "value": n} for n in sorted(load_filter_sets(root))]

        if not root:
            return no_update, no_update, "Filter sets need a project folder.", *skip_writes
        if trig == SETS_OPEN_ID:
            # The layout is built once per launch: re-read the file each time the
            # popover opens, so sets saved since (or in another tab) are listed.
            return options(), no_update, no_update, *skip_writes
        if trig == SETS_SAVE_ID:
            if not str(name or "").strip():
                return no_update, no_update, "Type a name for the filter set first.", *skip_writes
            try:
                saved = save_filter_set(root, str(name), state)
            except (OSError, ValueError) as exc:
                return no_update, no_update, f"Could not save the filter set: {exc}", *skip_writes
            return options(), saved, f"Saved “{saved}”.", *skip_writes
        if not selected:
            return no_update, no_update, "Pick a saved filter set first.", *skip_writes
        if trig == SETS_DELETE_ID:
            try:
                deleted = delete_filter_set(root, str(selected))
            except (OSError, ValueError) as exc:
                return no_update, no_update, f"Could not delete the filter set: {exc}", *skip_writes
            if not deleted:
                return options(), None, f"“{selected}” is no longer saved.", *skip_writes
            return options(), None, f"Deleted “{selected}”.", *skip_writes
        payload = load_filter_sets(root).get(str(selected))
        if payload is None:
            return options(), None, f"“{selected}” is no longer saved.", *skip_writes
        store = vctx.store
        traits = store.dataset_traits()
        classes = store.category_values("predicted_class") if traits.has_predictions else []
        target, notes = apply_filter_set(state, payload, columns=store.all_columns(), class_values=classes)
        status = " ".join([f"Applied “{selected}”.", *notes])
        return no_update, no_update, status, *_writes(target, state)
