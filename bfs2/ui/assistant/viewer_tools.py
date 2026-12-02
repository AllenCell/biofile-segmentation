"""Tools that read and set what the Data Viewer shows, and open it when the user asks.

A mixin of ``AssistantTools`` (see ``tool_base``). The viewer and these tools talk through files under
``<project>/.napari_ipc/<session>/`` (:mod:`bfs2.visualization.ipc`; the viewer side is
``bfs2/ui/dashboard/assistant_bridge.py``): the viewer publishes its whole view config every 1.5 s, and
applies a view command, then acknowledges it.

- **bfs_viewer_state** summarizes the published view (view mode and dims, scene, main chart, filters,
  panels, selection) in at most :data:`MAX_STATE_CHARS` characters; ``render`` draws the main chart with
  ``bfs_plot``. ``request`` instead returns a view the user sent with the viewer's "Ask Claude" button
  (:mod:`~bfs2.ui.assistant.viewer_inbox`), with the charts as they saw them as images.
- **bfs_set_viewer_view** checks every name against what the viewer offers (``view_schema.json``), saves
  the user's view as ``Before Claude <time>`` and the new one as ``Claude: <name>`` (both ordinary viewer
  presets, so the user can load either back), sends the change and waits for the viewer's
  acknowledgement. Only the controls named change; the user's other filters stay. ``mode`` switches the
  header's view mode first, as the user's own pick there would (the mode's default view, then the
  change on top of it).
- **bfs_open_data_viewer** opens the window only with ``confirm_window=True``, which the prompt allows
  only when the user's message asked for it (decision D16). In app mode it presses the Visualization
  page's Open button with ``ToolMixin.press_tool_button``, never ``bfs_press_button``; in background mode
  it starts the viewer process itself.
"""

from __future__ import annotations

import difflib
import json
import math
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar, Literal, get_args

from pydantic import BaseModel, ConfigDict

from bfs2.visualization import ipc

from .tool_base import (
    CallToolResult,
    TextContent,
    ToolMixin,
    _image_block,
    content_result,
    structured_content_errors,
    structured_errors,
)

#: Characters a bfs_viewer_state result aims to stay under (about 1k tokens).
MAX_STATE_CHARS = 4000
#: Items of one list a result shows; the rest are counted.
MAX_LIST_ITEMS = 12
MAX_TRACKS_SHOWN = 20
#: Seconds bfs_set_viewer_view waits for the viewer to acknowledge a change (the viewer polls every 1.5 s).
ACK_WAIT_SECONDS = 5.0
#: A view-mode switch is acknowledged only once the mode's default view has landed (two more ticks).
MODE_ACK_WAIT_SECONDS = 10.0
#: Seconds bfs_open_data_viewer waits for a window it opened to come alive.
OPEN_WAIT_SECONDS = 45.0
#: "Before Claude" presets kept; older ones are deleted when a new one is saved.
MAX_BEFORE_PRESETS = 5
CLAUDE_PRESET_PREFIX = "Claude: "
BEFORE_PRESET_PREFIX = "Before Claude "
#: The session id of a viewer this tool starts in background mode.
ASSISTANT_SESSION = "assistant"
_MAX_NAME = 60
_NONE_WORDS = frozenset({"none", "(none)", ""})
#: What bfs_set_viewer_view reads as the scene picker's "All scenes".
_ALL_WORDS = frozenset({"all", "all scenes", "*"})

ViewModeChoice = Literal["", "auto", "tracking", "timelapse", "plate", "single"]

ViewerChart = Literal[
    "scatter", "line", "line+markers", "trellis", "scatter3d", "histogram", "box", "violin", "bar", "stacked_area"
]
PanelType = Literal[
    "scatter",
    "line",
    "line+markers",
    "trellis",
    "scatter3d",
    "histogram",
    "box",
    "violin",
    "bar",
    "stacked_area",
    "table",
    "lineage",
    "plate_map",
    "embedding",
]
#: The viewer charts bfs_plot can draw, and what it draws a viewer-only one as.
_PLOT_CHARTS = {"line+markers": "line"}
_PLOTTABLE = frozenset({"scatter", "line", "histogram", "box", "violin", "bar", "stacked_area", "scatter3d", "trellis"})


def _drop_titles(schema: dict[str, Any]) -> None:
    """Leave pydantic's titles (they repeat the field names) out of a model's schema: it is tool-definition text."""
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)


# A panel to add: its type and, optionally, its own x, y and colour (an unset one follows the main chart).
# No docstring: pydantic would put it in every tool definition.
class ViewerPanel(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra=_drop_titles)
    type: PanelType
    x: str = ""
    y: str = ""
    color_by: str = ""


#: The keys a ``filter_rows`` entry may carry: a feature row's bounds (percents with ``pct``) and
#: options, or a category row's ``values``. A plain dict rather than a model keeps the tool
#: definition small (each typed optional field costs its JSON schema in every request).
FILTER_ROW_KEYS = frozenset({"column", "lo", "hi", "pct", "invert", "missing", "values", "exclude"})


# --------------------------------------------------------------------------- pure helpers


def round_sig(value: Any, digits: int = 4) -> Any:
    """``value`` to ``digits`` significant digits when it is a finite float; anything else unchanged."""
    if isinstance(value, float) and math.isfinite(value) and value != 0:
        return round(value, digits - 1 - int(math.floor(math.log10(abs(value)))))
    return value


def capped(values: Sequence[Any] | None, limit: int = MAX_LIST_ITEMS) -> Any:
    """``values`` as a list, or ``{"first": ..., "total": n}`` when there are more than ``limit``."""
    items = list(values or [])
    return items if len(items) <= limit else {"first": items[:limit], "total": len(items)}


def resolve_name(name: str, options: Sequence[str], what: str) -> str:
    """The option ``name`` means: exact, then case-insensitive, then the one option it is a prefix of.

    The data tools shorten long columns by dropping the preprocessing suffix they share, so a name
    without its ``_<chain>`` suffix resolves when one option carries it. Raises ``ValueError`` naming
    close matches otherwise.
    """
    if name in options:
        return name
    folded = name.casefold()
    for option in options:
        if option.casefold() == folded:
            return option
    prefixed = [o for o in options if o.casefold().startswith(folded + "_")]
    if len(prefixed) == 1:
        return prefixed[0]
    if prefixed:
        shown = ", ".join(prefixed[:5])
        raise ValueError(f"{what} {name!r} matches {len(prefixed)} columns ({shown}, ...); give the full name.")
    close = difflib.get_close_matches(name, list(options), n=5, cutoff=0.6)
    hint = f" Close: {', '.join(close)}." if close else ""
    raise ValueError(f"Unknown {what} {name!r}: the Data Viewer does not offer it.{hint}")


def resolve_scene(name: str, scenes: Sequence[str]) -> str:
    """The viewer scene ``name`` means: as given, or its ``S<n>`` token (``Position_S3`` is ``S3``)."""
    from bfs2.analytics.track_data import norm_scene_value
    from bfs2.ui.dashboard.modes import ALL_SCENES

    if name.strip().casefold() in _ALL_WORDS or name == ALL_SCENES:
        return ALL_SCENES
    if not scenes:
        return name
    try:
        return resolve_name(name, scenes, "scene")
    except ValueError:
        token = norm_scene_value(name)
        if token in scenes:
            return token
        raise ValueError(f"Unknown scene {name!r}; the viewer has {', '.join(list(scenes)[:10])}...") from None


def scene_label(scene: Any) -> Any:
    """The published scene as the tools report it: the scene picker's "All scenes" reads ``"all scenes"``."""
    from bfs2.ui.dashboard.modes import ALL_SCENES

    return "all scenes" if scene == ALL_SCENES else scene


def plot_scene(scene: Any) -> str | None:
    """The scene bfs_plot draws for a published one: None (every scene) for "All scenes" or none."""
    from bfs2.ui.dashboard.modes import ALL_SCENES

    return None if scene in (None, "", ALL_SCENES) else str(scene)


def check_view_mode(mode: str, schema: Mapping[str, Any]) -> str:
    """``mode`` when the viewer can show it ("auto" always), else ``ValueError`` naming the modes it can.

    ``schema["view_modes"]`` maps each mode to why this project's data cannot fill it (None: it can);
    a schema from before the viewer published that is not checked here, and the viewer refuses then.
    """
    offered = schema.get("view_modes")
    if mode == "auto" or not isinstance(offered, Mapping):
        return mode
    reason = offered.get(mode, "this viewer does not offer it")
    if reason:
        usable = ", ".join(["auto", *(m for m, why in offered.items() if not why)])
        raise ValueError(f"The {mode} view mode cannot show this project: {reason}. Use one of {usable}.")
    return mode


def check_all_scenes(scene: Any, mode: Any) -> None:
    """Refuse "All scenes" in a view mode that shows one scene at a time (tracking: track ids repeat)."""
    from bfs2.ui.dashboard.modes import ALL_SCENES, MODE_SPECS

    spec = next((s for m, s in MODE_SPECS.items() if m == mode), None)
    if scene == ALL_SCENES and spec is not None and not spec.all_scenes:
        raise ValueError(f"The {mode} view shows one scene at a time; name a scene.")


def color_options(schema: Mapping[str, Any]) -> list[str]:
    """What the viewer's Color by offers: track ids and every categorical column."""
    return ["track_id", *schema.get("categorical", [])]


def pick_viewer(project_root: Path) -> tuple[ipc.DashboardSession, dict[str, Any] | None] | None:
    """The live Data Viewer the user last changed (newest published view), with that view, or None."""
    live = ipc.live_dashboards(project_root)
    if not live:
        return None
    states = [(s, ipc.read_view_state(project_root, s.session_id)) for s in live]
    return max(states, key=lambda pair: float((pair[1] or {}).get("updated", 0) or 0))


def latest_saved(project_root: Path, reader: Any) -> dict[str, Any] | None:
    """The newest file ``reader`` returns across every session folder, live or not (by its ``ts``)."""
    try:
        sessions = [p.name for p in (project_root / ".napari_ipc").iterdir() if p.is_dir()]
    except OSError:
        return None
    found = [d for d in (reader(project_root, s) for s in sessions) if isinstance(d, dict)]
    return max(found, key=lambda d: float(d.get("ts", 0) or 0), default=None)


def timepoints_narrow(window: Sequence[Any], full: Sequence[Any] | None) -> bool:
    """True when the timepoint window leaves out part of the project's timepoints ``full`` (pure).

    The slider of a single-timepoint project spans a made-up [t, t+1], so only a window that starts
    after the first timepoint or ends before the last one narrows the view.
    """
    if not full or len(full) != 2:
        return True
    return float(window[0]) > float(full[0]) or float(window[1]) < float(full[1])


def view_filter_rows(config: Mapping[str, Any] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(feature rows, category rows)`` of a view config, as the viewer restores them (pure).

    The feature rows are FilterSpec v2 predicate dicts (``column``, ``lo``, ``hi``, ``mode``,
    ``include_missing``, ``invert``) and the category rows ``{column, values, exclude}``. A config
    saved before the rows existed has its v1 ``numeric_filters`` map and single category filter read
    into rows.
    """
    from bfs2.ui.dashboard.view_config import filter_rows_from_view_config

    rows, _dropped = filter_rows_from_view_config(dict(config or {}))
    return [r for r in rows if "values" not in r], [r for r in rows if "values" in r]


def is_plain_range(row: Mapping[str, Any]) -> bool:
    """True for a feature row a ``numeric_ranges`` entry expresses: both bounds, values, nothing else (pure)."""
    return (
        row.get("mode", "value") == "value"
        and row.get("lo") is not None
        and row.get("hi") is not None
        and not row.get("include_missing")
        and not row.get("invert")
    )


def row_spec(row: Mapping[str, Any]) -> dict[str, Any]:
    """A filter row in the shape ``bfs_set_viewer_view(filter_rows=...)`` takes, defaults left out (pure)."""
    if "values" in row:
        out: dict[str, Any] = {"column": row["column"], "values": capped(row.get("values"))}
        if row.get("exclude"):
            out["exclude"] = True
        return out
    out = {"column": row["column"]}
    for key in ("lo", "hi"):
        if row.get(key) is not None:
            out[key] = round_sig(float(row[key]))
    if row.get("mode") == "percentile":
        out["pct"] = True
    for key, name in (("invert", "invert"), ("include_missing", "missing")):
        if row.get(key):
            out[name] = True
    return out


def summarize_view(state: Mapping[str, Any], schema: Mapping[str, Any] | None, *, now: float) -> dict[str, Any]:
    """The compact summary of a published view that bfs_viewer_state returns (pure).

    Lists are capped (:func:`capped`), floats rounded to 4 significant digits, and a filter at its
    default is left out, so the summary says only what narrows the view. The rail's filter rows are
    described in the shapes ``bfs_set_viewer_view`` takes: a feature row with both bounds and nothing
    else under ``numeric_ranges``, every other row (open-sided, percentile, inverted, keeping missing
    values, or a category row) under ``filter_rows``. A box/lasso object selection the viewer published
    is ``selected_objects``.
    """
    config = state.get("config") or {}
    f = config.get("filters") or {}
    schema = schema or {}

    def _none(value: Any) -> Any:
        return None if value in (None, "", "(none)") else value

    chart: dict[str, Any] = {
        "type": f.get("chart_type"),
        "x": f.get("x"),
        "y": capped(f.get("y") if isinstance(f.get("y"), list) else [f.get("y")] if f.get("y") else []),
        "color_by": _none(f.get("color_by")),
    }
    if f.get("chart_type") == "trellis":
        chart["facet_by"] = _none(f.get("facet_by"))
    filters: dict[str, Any] = {}
    if f.get("class_filter"):
        filters["classes"] = capped(f["class_filter"])
    tp = f.get("tp_filter")
    full_tp = schema.get("timepoints")
    if isinstance(tp, list) and len(tp) == 2 and timepoints_narrow(tp, full_tp):
        filters["timepoints"] = [round_sig(float(v)) for v in tp]
    conf = f.get("conf_filter")
    if isinstance(conf, list) and len(conf) == 2 and [float(c) for c in conf] != [0.0, 1.0]:
        filters["confidence"] = [round_sig(float(v)) for v in conf]
    numeric, categories = view_filter_rows(config)
    items = [
        (r["column"], [round_sig(float(r["lo"])), round_sig(float(r["hi"]))]) for r in numeric if is_plain_range(r)
    ]
    if items:
        filters["numeric_ranges"] = dict(items[:MAX_LIST_ITEMS])
        if len(items) > MAX_LIST_ITEMS:
            filters["numeric_ranges_total"] = len(items)
    rows = [
        row_spec(r) for r in numeric if not is_plain_range(r) and (r.get("lo") is not None or r.get("hi") is not None)
    ]
    rows += [row_spec(r) for r in categories]
    if rows:
        filters["filter_rows"] = capped(rows)
    rule_on = f.get("outlier_direction") not in (None, "off")
    min_length = int(f.get("min_track_length") or 1)
    edge_on = f.get("qc_edge") == "on"
    if rule_on or min_length > 1 or edge_on:
        qc = {"qc_mode": f.get("qc_mode")}
        if rule_on:
            qc.update({"outlier_direction": f.get("outlier_direction"), "outlier_factor": f.get("outlier_factor")})
        if min_length > 1:
            qc["min_track_length"] = min_length
        if edge_on:
            qc["edge_objects"] = "flagged"
        filters["qc"] = qc
    panels = []
    for item in config.get("layout") or []:
        if not isinstance(item, dict):
            continue
        entry = {"id": item.get("i"), "type": item.get("type")}
        for key in ("x", "y", "color_by"):
            value = _none(item.get(f"cfg_{key}"))
            if value:
                entry[key] = value
        panels.append(entry)
    summary: dict[str, Any] = {
        "view_mode": config.get("mode"),
        "dims": config.get("dims"),
        "scene": scene_label(f.get("scene")),
        "chart": chart,
        "filters": filters or "none",
        "panels": capped(panels),
        "panel_note": "A panel without x, y or color_by follows the main chart's.",
    }
    tracks = f.get("tracks") or []
    if tracks:
        summary["selected_tracks"] = capped(tracks, MAX_TRACKS_SHOWN)
    selection = state.get("selection")
    if isinstance(selection, Mapping) and selection.get("n_objects"):
        summary["selected_objects"] = {
            k: selection.get(k) for k in ("n_objects", "n_scenes", "source", "label") if selection.get(k) is not None
        }
        keys = list(selection.get("keys") or [])
        summary["selected_objects"]["first_keys"] = keys[:MAX_LIST_ITEMS]
        summary["selected_objects"]["key_fields"] = ["scene", "timepoint", "object_id"]
    if f.get("primary_classifier") or f.get("compare_classifiers"):
        summary["classifier"] = {"run": f.get("primary_classifier"), "compared": f.get("compare_classifiers") or []}
    updated = state.get("updated")
    if isinstance(updated, (int, float)):
        summary["changed_seconds_ago"] = max(0, round(now - float(updated)))
    return summary


def fit_summary(payload: dict[str, Any], limit: int = MAX_STATE_CHARS) -> dict[str, Any]:
    """Drop the least useful parts of a viewer summary until it is under ``limit`` characters."""
    for key in ("panel_note", "presets", "panels", "classifier", "selected_objects", "selected_tracks"):
        if len(json.dumps(payload, default=str)) <= limit:
            break
        if key in payload:
            payload = {**payload, key: "(left out: the result was too long)"}
    return payload


def preset_name(prefix: str, name: str) -> str:
    """A preset name the presets file accepts: ``prefix`` + ``name`` without path separators, capped."""
    cleaned = re.sub(r"[\\/]+", "-", name).strip() or datetime.now().strftime("%H:%M:%S")
    return (prefix + cleaned)[: len(prefix) + _MAX_NAME]


def panel_layout_entry(panel_id: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    """A saved view config's layout entry for a new panel (geometry is set by the caller)."""
    from bfs2.ui.dashboard.panels import NO_BIN, PANEL_CLASSIFIER_DEFAULT

    y = spec.get("y")
    return {
        "i": panel_id,
        "type": spec["type"],
        "cfg_x": spec.get("x"),
        "cfg_y": [y] if isinstance(y, str) else y,
        "cfg_color_by": spec.get("color_by"),
        "cfg_classifier": PANEL_CLASSIFIER_DEFAULT,
        "x_bin": dict(NO_BIN),
        "y_bin": dict(NO_BIN),
    }


def merge_view(
    base: Mapping[str, Any] | None,
    filters: Mapping[str, Any],
    panels: Sequence[Mapping[str, Any]],
    *,
    replace_panels: bool,
    stamp: str,
) -> dict[str, Any]:
    """The whole view after a change: ``base``'s view with ``filters`` set and ``panels`` added (pure).

    ``replace_panels`` keeps only the two primary panels before adding. A change to the main chart
    (chart type, x, y or colour) clears the main chart panel's own overrides so it shows the change.
    Every panel is then tiled evenly. The result is stamped with the current filters version.
    """
    from bfs2.ui.dashboard.context import PRIMARY_CHART_PANEL_ID, PRIMARY_PANEL_IDS
    from bfs2.ui.dashboard.panels import default_unified_panels, even_tile_layout
    from bfs2.ui.dashboard.view_config import FILTERS_VERSION, FILTERS_VERSION_KEY

    base = dict(base or {})
    merged_filters = {**(base.get("filters") or {}), **filters}
    layout = [dict(i) for i in base.get("layout") or [] if isinstance(i, dict)]
    if not layout and panels:
        layout = [{"i": p["id"], "type": p["type"]} for p in default_unified_panels()]
    if replace_panels:
        layout = [i for i in layout if i.get("i") in PRIMARY_PANEL_IDS]
    if any(k in filters for k in ("chart_type", "x", "y", "color_by")):
        for item in layout:
            if item.get("i") == PRIMARY_CHART_PANEL_ID:
                item.update({"type": "chart", "cfg_x": None, "cfg_y": None, "cfg_color_by": None})
    layout += [panel_layout_entry(f"panel-claude-{stamp}-{n}", spec) for n, spec in enumerate(panels, start=1)]
    if panels or replace_panels:
        geometry = {g["i"]: g for g in even_tile_layout([str(i.get("i")) for i in layout])}
        for item in layout:
            item.update({k: geometry[str(item.get("i"))][k] for k in ("x", "y", "w", "h")})
    out: dict[str, Any] = {**base, "filters": merged_filters, FILTERS_VERSION_KEY: FILTERS_VERSION}
    if layout:
        out["layout"] = layout
    return out


def _feature_row(column: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    """A ``filter_rows`` entry with a bound as the viewer's feature row dict; ``ValueError`` when it is not one."""
    pct = bool(spec.get("pct"))
    try:
        lo, hi = (None if spec.get(k) is None else float(spec[k]) for k in ("lo", "hi"))
    except (TypeError, ValueError):
        lo = hi = math.nan
    for bound in (lo, hi):
        if bound is not None and not (math.isfinite(bound) and (not pct or 0.0 <= bound <= 100.0)):
            raise ValueError(f"filter_rows[{column!r}]: lo and hi are finite numbers (percents 0-100 with pct).")
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"filter_rows[{column!r}]: lo must not be above hi (invert keeps the outside).")
    return {
        "column": column,
        "lo": lo,
        "hi": hi,
        "mode": "percentile" if pct else "value",
        "include_missing": bool(spec.get("missing")),
        "invert": bool(spec.get("invert")),
    }


def changed_filter_rows(
    base: Mapping[str, Any] | None,
    numeric_ranges: Mapping[str, Sequence[float]],
    rows: Sequence[Mapping[str, Any]],
    resolve: Callable[[str, str], str],
) -> dict[str, Any]:
    """The view-config filters that set the rail's filter rows after a change (pure but for ``resolve``).

    Starts from ``base``'s rows (:func:`view_filter_rows`), so every row the change does not name stays
    as the user set it, percentile, inverted and category rows included. A ``numeric_ranges`` entry
    replaces the feature rows on its column with a value row ``[lo, hi]`` (``[]`` removes them); a
    ``filter_rows`` entry replaces the rows of its kind on its column (a category row with ``values``, a
    feature row with ``lo``/``hi``), and one with neither removes every row on the column.
    ``resolve(name, kind)`` checks a column name for kind ``"numeric"``, ``"category"`` or ``"any"``.

    Returns the whole row lists (``numeric``, ``categorical``), the v1 ``numeric_filters`` map of the
    rows it can express for older readers, and, when ``base`` still had the v1 single category filter
    (now one of the category rows), that filter cleared so the row is not restored twice.
    """
    from bfs2.ui.dashboard.view_config import CATEGORY_ROWS_KEY, NUMERIC_FILTERS_KEY, NUMERIC_ROWS_KEY

    numeric, categories = view_filter_rows(base)
    for column, rng in numeric_ranges.items():
        resolved = resolve(column, "numeric")
        if rng and (len(rng) != 2 or rng[0] > rng[1]):
            raise ValueError(f"numeric_ranges[{column!r}] is [low, high] with low <= high, or [] to remove it.")
        numeric = [r for r in numeric if r["column"] != resolved]
        if rng:
            numeric.append(_feature_row(resolved, {"lo": rng[0], "hi": rng[1]}))
    for row in rows:
        spec = dict(row) if isinstance(row, Mapping) else {}
        unknown = sorted(set(spec) - FILTER_ROW_KEYS)
        if not spec.get("column") or unknown:
            raise ValueError(
                f"A filter_rows entry is {{column, lo, hi, pct, invert, missing}} or {{column, values, exclude}}; "
                f"got {row!r}."
            )
        bounded = spec.get("lo") is not None or spec.get("hi") is not None
        if spec.get("values") and bounded:
            raise ValueError(f"filter_rows[{spec.get('column')!r}] has values and a bound; a row is one or the other.")
        if spec.get("values"):
            if not isinstance(spec["values"], (list, tuple)):
                raise ValueError(f"filter_rows[{spec['column']!r}]: values is a list of the values to keep.")
            resolved = resolve(str(spec["column"]), "category")
            categories = [r for r in categories if r["column"] != resolved]
            values = [str(v) for v in spec["values"]]
            categories.append({"column": resolved, "values": values, "exclude": bool(spec.get("exclude"))})
        elif bounded:
            resolved = resolve(str(spec["column"]), "numeric")
            numeric = [r for r in numeric if r["column"] != resolved]
            numeric.append(_feature_row(resolved, spec))
        else:
            if any(spec.get(k) for k in ("pct", "invert", "missing", "exclude")):
                raise ValueError(f"filter_rows[{spec.get('column')!r}] sets options but no lo, hi or values.")
            resolved = resolve(str(spec["column"]), "any")
            numeric = [r for r in numeric if r["column"] != resolved]
            categories = [r for r in categories if r["column"] != resolved]
    out: dict[str, Any] = {
        NUMERIC_ROWS_KEY: numeric,
        CATEGORY_ROWS_KEY: categories,
        NUMERIC_FILTERS_KEY: {r["column"]: [r["lo"], r["hi"]] for r in numeric if is_plain_range(r)},
    }
    legacy = ((base or {}).get("filters") or {}).get("cat_filter_col")
    if legacy not in (None, "", "(none)"):
        out.update(cat_filter_col="(none)", cat_filter_vals=[])
    return out


# --------------------------------------------------------------------------- the mixin


class ViewerTools(ToolMixin):
    """Tools that drive the Data Viewer."""

    TOOL_NAMES: ClassVar[tuple[str, ...]] = ("bfs_viewer_state", "bfs_set_viewer_view", "bfs_open_data_viewer")

    # ---------------------------------------------------------------- helpers
    def _viewer_schema(self, session: str | None) -> dict[str, Any] | None:
        """What the viewer offers: the live one's, else the last any viewer of this project published,
        else the columns of the explore engine's view of the project."""
        if session is not None and (schema := ipc.read_view_schema(self.project_root, session)) is not None:
            return schema
        if (saved := latest_saved(self.project_root, ipc.read_view_schema)) is not None:
            return saved
        plot_views = getattr(self, "_plot_views", None)
        if plot_views is None:
            return None
        (view,) = plot_views(None)
        numeric = ("DOUBLE", "FLOAT", "REAL", "DECIMAL", "BIGINT", "INTEGER", "SMALLINT", "TINYINT", "HUGEINT")
        return {
            "columns": list(view.columns),
            "numeric": [c for c, t in view.columns.items() if str(t).upper().startswith(numeric)],
            "categorical": [c for c, t in view.columns.items() if str(t).upper() == "VARCHAR"],
            "scenes": [],
            "classes": [],
        }

    def _presets(self) -> dict[str, Any]:
        from bfs2.analytics.presets import load_presets

        return load_presets(self.project_root)

    def _send(self, session: str, *, timeout: float | None = None, **command: Any) -> dict[str, Any]:
        """Send one view command and wait up to ``timeout`` seconds (default :data:`ACK_WAIT_SECONDS`)
        for the viewer's acknowledgement."""
        seq = ipc.write_view_command(self.project_root, session, **command)
        ack = ipc.wait_for_view_ack(self.project_root, session, seq, ACK_WAIT_SECONDS if timeout is None else timeout)
        if ack is None:
            return {"status": "not_acknowledged", "seq": seq}
        return {"status": "applied" if ack.get("status") == "applied" else "failed", "seq": seq, **ack}

    # ---------------------------------------------------------------- tools
    @structured_content_errors
    def bfs_viewer_state(self, render: bool = False, request: str = "") -> CallToolResult:
        """What the user sees in an open Data Viewer of this project: view mode, scene, main chart, narrowing filters (incl. filter_rows), panels, selected tracks/objects, when it changed, saved presets. render=True also draws the main chart with bfs_plot (no QC rule). None open: viewer_open=false. request='<id>': the view the user sent with Ask Claude, charts as images."""
        if request:
            return self._asked_view(request)
        found = pick_viewer(self.project_root)
        presets = [n for n in sorted(self._presets()) if n != "__default__"]
        if found is None:
            return content_result(
                {
                    "ok": True,
                    "viewer_open": False,
                    "presets": capped(presets),
                    "detail": "No Data Viewer of this project is open. Ask the user whether to open it; open it "
                    "with bfs_open_data_viewer(confirm_window=True) only once they asked for it.",
                }
            )
        session, state = found
        if not state or not isinstance(state.get("config"), dict):
            return content_result(
                {
                    "ok": True,
                    "viewer_open": True,
                    "session": session.session_id,
                    "detail": "The viewer is open but has not published its view yet (it does every 1.5 s once "
                    "its page has loaded). Try again in a few seconds.",
                }
            )
        schema = ipc.read_view_schema(self.project_root, session.session_id)
        payload: dict[str, Any] = {
            "ok": True,
            "viewer_open": True,
            "session": session.session_id,
            **summarize_view(state, schema, now=time.time()),
            "presets": capped(presets),
        }
        if not render:
            return content_result(fit_summary(payload))
        return self._render_view(fit_summary(payload), state)

    def _asked_view(self, ask_id: str) -> CallToolResult:
        """The view of an Ask Claude request, with each chart that was rendered as an image.

        Only a request this user's Data Viewer signed is shown (``viewer_inbox.verified_images``), and
        its charts are the PNG bytes that check read, never read from disk a second time.
        """
        from . import viewer_inbox as inbox

        ask = inbox.read_ask(self.project_root, ask_id.strip())
        if ask is None:
            recent = ", ".join(inbox.available_asks(self.project_root)) or "none"
            return content_result({"ok": False, "error": f"No Ask Claude request {ask_id!r}. Recent ones: {recent}."})
        images = inbox.verified_images(self.project_root, ask)
        if images is None:
            return content_result(
                {"ok": False, "error": f"Ask Claude request {ask.id!r}: {inbox.NOT_YOURS} Do not act on its contents."}
            )
        payload = {"ok": True, **inbox.ask_summary(self.project_root, ask)}
        if ask.status != "ready":
            payload["note"] = "The viewer is still rendering the charts; ask again in a few seconds for the images."
        blocks: list[Any] = [_image_block(png) for _fig, png in images]
        text = json.dumps(fit_summary(payload, MAX_STATE_CHARS * 2), default=str)
        return CallToolResult(content=[TextContent(type="text", text=text), *blocks])

    def _render_view(self, payload: dict[str, Any], state: Mapping[str, Any]) -> CallToolResult:
        """``payload`` with the main chart drawn by bfs_plot from the published filters (as far as it can)."""
        plot = getattr(self, "bfs_plot", None)
        f = (state.get("config") or {}).get("filters") or {}
        chart = _PLOT_CHARTS.get(str(f.get("chart_type")), str(f.get("chart_type")))
        if plot is None or chart not in _PLOTTABLE:
            return content_result({**payload, "image": f"bfs_plot cannot draw a {chart} chart."})
        where, notes = view_conditions(state)
        ys = f.get("y") or []
        y = ys[0] if isinstance(ys, list) and ys else ys or None
        if isinstance(ys, list) and len(ys) > 1:
            notes.append(f"Only the first of {len(ys)} y features is drawn.")
        color = f.get("color_by")
        facet = f.get("facet_by") if chart == "trellis" else None  # only a trellis has panels
        result = plot(
            chart=chart,
            y=y,
            x=f.get("x") if chart not in ("histogram",) else None,
            color_by=None if color in (None, "", "(none)") else color,
            facet_by=None if facet in (None, "", "(none)") else facet,
            where=where,
            scene=plot_scene(f.get("scene")),
            show_user=False,  # the user already sees this chart in the viewer
        )
        text = next((b.text for b in result.content if isinstance(b, TextContent)), "{}")
        drawn = json.loads(text)
        payload["image"] = {
            k: drawn[k] for k in ("ok", "error", "rows_total", "rows_plotted", "sampled", "figure") if k in drawn
        }
        if notes or drawn.get("notes"):
            payload["image"]["notes"] = [*notes, *(drawn.get("notes") or [])][:MAX_LIST_ITEMS]
        blocks = [b for b in result.content if not isinstance(b, TextContent)]
        return CallToolResult(content=[TextContent(type="text", text=json.dumps(payload, default=str)), *blocks])

    @structured_errors
    def bfs_set_viewer_view(
        self,
        name: str = "",
        chart: ViewerChart | None = None,
        x: str = "",
        y: list[str] | None = None,
        color_by: str = "",
        scene: str = "",
        classes: list[str] | None = None,
        timepoints: list[float] | None = None,
        numeric_ranges: dict[str, list[float]] | None = None,
        filter_rows: list[dict[str, Any]] | None = None,
        panels: list[ViewerPanel] | None = None,
        replace_panels: bool = False,
        select_tracks: list[int] | None = None,
        preset: str = "",
        mode: ViewModeChoice = "",
    ) -> dict[str, Any]:
        """Change what the Data Viewer shows, only when the user asked to see something there. mode first switches the view mode (its default view). chart, x, y, color_by ('none' clears) set the main chart; scene ('all'), classes, timepoints [lo, hi], numeric_ranges {column: [lo, hi], [] removes}, filter_rows [{column, lo, hi, pct, invert, missing} or {column, values, exclude}] (pct: percentiles, invert: keep the outside, missing: keep blanks; each replaces its column's rows, {column} removes) filter, other filters stay; panels adds charts or tables (replace_panels drops other added ones); select_tracks selects tracks; preset applies a saved one ('Before Claude' ones undo). Unknown names change nothing. Saved as preset 'Claude: <name>' after the user's view is saved as 'Before Claude <time>'. Returns status applied, saved_only (no viewer open), not_acknowledged or failed."""
        started = time.monotonic()
        found = pick_viewer(self.project_root)
        session, state = found if found is not None else (None, None)
        sid = session.session_id if session is not None else None
        base = (state or {}).get("config") or (latest_saved(self.project_root, ipc.read_view_state) or {}).get("config")
        all_presets = self._presets()
        schema = self._viewer_schema(sid) or {}
        target_mode = check_view_mode(mode, schema) if mode else None
        filters: dict[str, Any] = {}
        specs: list[dict[str, Any]] = []
        config: dict[str, Any] | None = None
        target: str | None = None
        if preset:
            if preset not in all_presets:
                names = ", ".join(n for n in sorted(all_presets) if n != "__default__")
                return {"ok": False, "error": f"No preset {preset!r}. Saved presets: {names or 'none'}."}
            config, target = all_presets[preset], preset
        else:
            filters, specs = self._checked_change(
                schema,
                chart,
                x,
                y,
                color_by,
                scene,
                classes,
                timepoints,
                numeric_ranges,
                panels,
                select_tracks,
                base,
                filter_rows=filter_rows,
            )
            if not filters and not specs and not replace_panels and not mode:
                return {
                    "ok": False,
                    "error": "Nothing to change: give a view mode, a chart setting, a filter, panels or a preset.",
                }
            check_all_scenes(filters.get("scene"), target_mode or (base or {}).get("mode"))
        changes_view = bool(preset or filters or specs or replace_panels)
        if sid is None:
            result: dict[str, Any] = {
                "ok": True,
                "status": "saved_only",
                "detail": "No Data Viewer of this project is open.",
            }
            if changes_view:
                merged = self._merged(base, filters, specs, replace_panels)
                result["preset"] = target or self._save_preset(preset_name(CLAUDE_PRESET_PREFIX, name or ""), merged)
                result["detail"] = "Saved; no Data Viewer of this project is open."
            if mode:
                result["mode"] = "not set: the view mode changes only in an open Data Viewer."
            return result
        published_mode = ((state or {}).get("config") or {}).get("mode")
        switch = bool(target_mode) and (mode == "auto" or target_mode != published_mode)
        if not switch and not changes_view:
            return {"ok": True, "status": "applied", "mode": target_mode, "detail": "The viewer already shows it."}
        result = {"ok": True}
        if isinstance(base, dict) and (state or {}).get("config"):
            result["before"] = self._save_before(base)
            undo_mode = f"mode={published_mode!r}, " if target_mode and published_mode else ""
            result["undo"] = f"bfs_set_viewer_view({undo_mode}preset={result['before']!r})"
        acks: list[dict[str, Any]] = []
        if switch:
            acks.append(self._send(sid, action="set_mode", mode=mode, timeout=MODE_ACK_WAIT_SECONDS))
            if acks[-1]["status"] == "applied":
                # The mode's default view replaced the old one: build the change on top of it.
                base = (ipc.read_view_state(self.project_root, sid) or {}).get("config") or base
                target_mode = (base or {}).get("mode") or target_mode
        if changes_view and (not acks or acks[-1]["status"] == "applied"):
            if not preset:
                config = self._merged(base, filters, specs, replace_panels)
                target = self._save_preset(preset_name(CLAUDE_PRESET_PREFIX, name or ""), config)
            for command in self._commands(preset, config or {}, filters, specs, replace_panels):
                acks.append(self._send(sid, **command, preset=target))
                if acks[-1]["status"] != "applied":
                    break
        last = acks[-1]
        if target is not None:
            result["preset"] = target
        if target_mode:
            result["mode"] = target_mode
        result.update(
            {
                "status": last["status"],
                "viewer": {"session": sid, "port": session.port if session else None},
                "seconds": round(time.monotonic() - started, 2),
            }
        )
        if last["status"] == "failed":
            result["ok"] = False
            result["error"] = f"The viewer could not apply it: {last.get('detail')}"
        elif last["status"] == "not_acknowledged":
            result["detail"] = "The viewer did not confirm in time (its page may be closed or busy)" + (
                "; the preset is saved for the user to load." if target else "."
            )
        return result

    @staticmethod
    def _merged(
        base: Mapping[str, Any] | None, filters: dict[str, Any], specs: list[dict[str, Any]], replace_panels: bool
    ) -> dict[str, Any]:
        """The whole view a change makes from ``base``, for its 'Claude: <name>' preset."""
        saved_filters = dict(filters)
        if "scene" in filters and "tracks" not in filters:
            saved_filters["tracks"] = []  # the viewer clears the selection when the scene changes
        return merge_view(
            base, saved_filters, specs, replace_panels=replace_panels, stamp=datetime.now().strftime("%H%M%S")
        )

    def _checked_change(
        self,
        schema: Mapping[str, Any],
        chart: str | None,
        x: str,
        y: list[str] | None,
        color_by: str,
        scene: str,
        classes: list[str] | None,
        timepoints: list[float] | None,
        numeric_ranges: dict[str, list[float]] | None,
        panels: Sequence[ViewerPanel | Mapping[str, Any]] | None,
        select_tracks: list[int] | None,
        base: Mapping[str, Any] | None,
        *,
        filter_rows: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """The view-config filter values and panel specs a change asks for, every name resolved."""
        from bfs2.analytics.track_plots import CHART_TYPES

        columns = list(schema.get("columns") or [])
        numeric = list(schema.get("numeric") or [])
        colours = color_options(schema)
        checked = bool(columns)

        def _column(value: str, options: list[str], what: str) -> str:
            return resolve_name(value, options, what) if checked else value

        def _colour(value: str) -> str:
            return "(none)" if value.strip().casefold() in _NONE_WORDS else _column(value, colours, "color_by column")

        filters: dict[str, Any] = {}
        if chart is not None:
            if chart not in CHART_TYPES:
                raise ValueError(f"Unknown chart {chart!r}; use one of {', '.join(CHART_TYPES)}.")
            filters["chart_type"] = chart
        if x:
            filters["x"] = _column(x, columns, "x column")
        if y is not None:
            if not y:
                raise ValueError("y needs at least one feature.")
            filters["y"] = [_column(v, numeric, "numeric y column") for v in y]
        if color_by:
            filters["color_by"] = _colour(color_by)
        if scene:
            filters["scene"] = resolve_scene(scene, list(schema.get("scenes") or []))
        if classes is not None:
            known = list(schema.get("classes") or [])
            if classes and checked and not schema.get("has_predictions", bool(known)):
                raise ValueError("This project has no classifier predictions to filter by class.")
            filters["class_filter"] = [resolve_name(c, known, "class") if known else c for c in classes]
        if timepoints is not None:
            if len(timepoints) != 2 or timepoints[0] > timepoints[1]:
                raise ValueError("timepoints is [first, last] with first <= last.")
            filters["tp_filter"] = [float(timepoints[0]), float(timepoints[1])]
        if numeric_ranges is not None or filter_rows is not None:
            from bfs2.ui.dashboard.filter_rows import category_columns

            row_columns = {
                "numeric": numeric,
                "category": category_columns(schema.get("categorical") or []),
                "any": columns,
            }
            whats = {"numeric": "feature filter column", "category": "category filter column", "any": "filter column"}

            def _resolve(name: str, kind: str) -> str:
                return _column(name, row_columns[kind], whats[kind])

            filters.update(changed_filter_rows(base, numeric_ranges or {}, filter_rows or [], _resolve))
        if select_tracks is not None:
            filters["tracks"] = [int(t) for t in select_tracks]
        specs: list[dict[str, Any]] = []
        for panel in panels or []:
            spec = panel.model_dump() if isinstance(panel, ViewerPanel) else dict(panel)
            if spec.get("type") not in schema.get("panel_types", get_args(PanelType)):
                raise ValueError(f"Unknown panel type {spec.get('type')!r}.")
            for key, options, what in (("x", columns, "panel x"), ("y", numeric, "panel y")):
                if spec.get(key):
                    spec[key] = _column(spec[key], options, what)
            if spec.get("color_by"):
                spec["color_by"] = _colour(spec["color_by"])
            specs.append({k: v for k, v in spec.items() if v})
        return filters, specs

    def _commands(
        self,
        preset: str,
        config: dict[str, Any],
        filters: dict[str, Any],
        specs: list[dict[str, Any]],
        replace_panels: bool,
    ) -> list[dict[str, Any]]:
        """The view commands that make the change, in order (a scene change clears the selection, so a
        selection that comes with one is sent after it)."""
        if preset or replace_panels:
            return [{"action": "apply_view", "config": config}]
        tracks = filters.get("tracks")
        rest = {k: v for k, v in filters.items() if k != "tracks" or "scene" not in filters}
        steps: list[dict[str, Any]] = []
        if specs:
            steps.append({"action": "add_panel", "config": {"filters": rest} if rest else None, "panels": specs})
        elif set(rest) - {"tracks"}:
            steps.append({"action": "set_filters", "config": {"filters": rest}})
        if tracks is not None and ("scene" in filters or not steps):
            steps.append({"action": "select_objects", "tracks": tracks})
        return steps

    def _save_preset(self, name: str, config: dict[str, Any]) -> str:
        from bfs2.analytics.presets import save_preset

        return save_preset(self.project_root, name, config)

    def _save_before(self, config: dict[str, Any]) -> str:
        """Save the user's current view as 'Before Claude <time>'; keep the newest MAX_BEFORE_PRESETS of them."""
        from bfs2.analytics.presets import delete_preset

        saved = self._save_preset(preset_name(BEFORE_PRESET_PREFIX, datetime.now().strftime("%m-%d %H:%M:%S")), config)
        older = sorted(n for n in self._presets() if n.startswith(BEFORE_PRESET_PREFIX))
        for stale in older[:-MAX_BEFORE_PRESETS]:
            delete_preset(self.project_root, stale)
        return saved

    @structured_errors
    def bfs_open_data_viewer(self, confirm_window: bool = False, view: str = "") -> dict[str, Any]:
        """Open the Data Viewer window for this project, showing saved preset view if given. Pass confirm_window=True only when the user's message asked for the viewer; otherwise it is refused and you ask. An open viewer is reused. Returns status opened, already_open, launching, refused, or the Open button press's."""
        if not confirm_window:
            return {
                "ok": False,
                "status": "refused",
                "detail": "Opening a window is the user's decision. Ask them; call again with confirm_window=True "
                "only once their message asks for the Data Viewer.",
            }
        if view and view not in self._presets():
            return {"ok": False, "error": f"No preset {view!r}; save one with bfs_set_viewer_view first."}
        found = pick_viewer(self.project_root)
        if found is not None:
            result: dict[str, Any] = {"ok": True, "status": "already_open", "session": found[0].session_id}
            if view:
                result["view"] = self.bfs_set_viewer_view(preset=view)
            return result
        if self.run_mode() == "app":
            result = self.press_tool_button("open_data_viewer")
            if result.get("status") != "pressed":
                return result
        else:
            result = self._spawn_viewer()
            if not result.get("ok"):
                return result
        deadline = time.monotonic() + OPEN_WAIT_SECONDS
        while (found := pick_viewer(self.project_root)) is None and time.monotonic() < deadline:
            time.sleep(0.5)
        if found is None:
            return {**result, "status": "launching", "detail": "The window is still starting; check bfs_viewer_state."}
        result.update({"status": "opened", "session": found[0].session_id})
        if view:
            result["view"] = self.bfs_set_viewer_view(preset=view)
        return result

    def _spawn_viewer(self) -> dict[str, Any]:
        """Start the Data Viewer process for this project (background run mode), like the page's Open button."""
        from bfs2.analytics.track_data import discover_sources
        from bfs2.ui.streamlit_app.pages.data_viewer_panel import build_dashboard_launch_args

        if not discover_sources(self.project_root).has_features:
            return {
                "ok": False,
                "status": "failed",
                "error": "This project has no features table; the Data Viewer needs Feature Extraction's output.",
            }
        args = build_dashboard_launch_args(self.project_root, [], [], "tif", ASSISTANT_SESSION)
        flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        subprocess.Popen([sys.executable, *args], creationflags=flags)  # noqa: S603 - our own module, fixed args
        return {"ok": True, "status": "launching", "session": ASSISTANT_SESSION}


def row_conditions(row: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    """One viewer filter row as bfs_plot ``where`` conditions, or a note when they cannot express it (pure).

    The conditions are ANDed and drop missing values, so a row that keeps objects without a value,
    keeps the outside of a two-sided window, or is in percentiles of the project, is noted instead.
    """
    column = row["column"]
    if "values" in row:
        return [{"column": column, "op": "not_in" if row.get("exclude") else "in", "value": list(row["values"])}], None
    lo, hi = row.get("lo"), row.get("hi")
    if lo is None and hi is None:
        return [], None
    if row.get("mode") == "percentile":
        return [], f"{column} is filtered by percentile in the viewer; this image is not."
    if row.get("include_missing"):
        return [], f"The viewer keeps objects without a {column} value; this image does not filter {column}."
    if row.get("invert"):
        if lo is not None and hi is not None:
            return [], f"The viewer keeps {column} outside [{lo}, {hi}]; this image does not filter {column}."
        return [
            {"column": column, "op": "<", "value": lo} if lo is not None else {"column": column, "op": ">", "value": hi}
        ], None
    if lo is not None and hi is not None:
        return [{"column": column, "op": "between", "value": [lo, hi]}], None
    return [
        {"column": column, "op": ">=", "value": lo} if lo is not None else {"column": column, "op": "<=", "value": hi}
    ], None


def view_conditions(state: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """The published view's filters as bfs_plot ``where`` conditions, and notes on what cannot be drawn (pure)."""
    config = state.get("config") or {}
    f = config.get("filters") or {}
    where: list[dict[str, Any]] = []
    notes: list[str] = []
    if f.get("class_filter"):
        where.append({"column": "predicted_class", "op": "in", "value": list(f["class_filter"])})
    tp = f.get("tp_filter")
    if isinstance(tp, list) and len(tp) == 2:
        where.append({"column": "timepoint", "op": "between", "value": [float(tp[0]), float(tp[1])]})
    conf = f.get("conf_filter")
    if isinstance(conf, list) and len(conf) == 2 and [float(c) for c in conf] != [0.0, 1.0]:
        where.append({"column": "confidence", "op": "between", "value": [float(conf[0]), float(conf[1])]})
    numeric, categories = view_filter_rows(config)
    for row in [*numeric, *categories]:
        conditions, note = row_conditions(row)
        where.extend(conditions)
        if note:
            notes.append(note)
    if f.get("tracks"):
        where.append({"column": "track_id", "op": "in", "value": [int(t) for t in f["tracks"]]})
    selection = state.get("selection")
    if isinstance(selection, Mapping) and selection.get("n_objects"):
        notes.append(f"The viewer's selection of {selection['n_objects']} objects is not applied to this image.")
    qc_on = f.get("outlier_direction") not in (None, "off") or int(f.get("min_track_length") or 1) > 1
    if qc_on or f.get("qc_edge") == "on":
        notes.append(
            "The viewer's QC rule (outliers, minimum track length, edge objects) is not applied to this image."
        )
    return where, notes


__all__ = ["ViewerPanel", "ViewerTools"]
