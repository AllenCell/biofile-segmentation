"""The assistant's viewer bridge (P4-06): the Data Viewer publishes its view and applies the assistant's changes.

Files under ``<project>/.napari_ipc/<session>/`` carry it (:mod:`bfs2.visualization.ipc`):

- **view_state.json** (viewer to assistant). Every ``dv-assistant-poll`` tick, :func:`_sync_with_assistant`
  serializes the whole view with :func:`~bfs2.ui.dashboard.view_config.serialize_view_config`, the config a
  preset saves (the fit card's, the KPI strip's and each embedding panel's settings included), plus the
  object selection (:func:`selection_summary`), and writes it when it changed. ``view_schema.json`` lists
  what the controls offer (columns, scenes, classes, chart and panel types, view modes), read from the store
  as it is now and rewritten after the store is swapped, so the assistant checks names against what this
  viewer can show.
- **view_command.json** (assistant to viewer). The same tick reads it; a command newer than the last one
  this tab took, not yet acknowledged by another tab and younger than ``ipc.VIEW_COMMAND_TTL_S`` goes to
  ``dv-assistant-command``, and ONE callback, :func:`_apply_view_command`, applies it through
  :func:`~bfs2.ui.dashboard.view_config.view_config_outputs` (the path the preset Load takes) and writes
  ``view_ack.json``. A config carrying fit or KPI settings also lands in :data:`APPLIED_ID`, which the
  fit card's and the KPI strip's restores take as an Input, like a preset Load.

The published view carries the header's view ``mode`` and ``dims`` (``dv-mode-resolved``).

The actions (``ipc.VIEW_ACTIONS``): ``apply_view`` sets a whole view config, ``set_filters`` only the
controls and numeric ranges its config names, ``add_panel`` appends panels, ``select_objects`` selects
tracks and ``set_mode`` switches the header's view mode exactly as picking it there does (the choice is
saved for the project and the mode's default view applied). A ``set_mode`` is acknowledged by the first
tick at least :data:`MODE_SETTLE_S` after it was applied once the header shows the new mode, so the
assistant's next command lands on that mode's default view instead of racing it. After ``add_panel`` a
later tick presses Even split once the grid has mounted the new panels:
writing the tiled geometry together with the new panels raced the grid component, whose debounced layout
handlers wrote the previous geometry back (seen live, intermittently). A partial change (every action but ``apply_view``) to the rail chart,
X, Y or colour also clears the main chart's right-click overrides, so the main chart shows what was
asked for; an ``apply_view`` config is applied as it is, so restoring a saved view keeps its overrides.

One callback publishes and polls, because a callback on ``dv-heartbeat`` fires twice per beat (the
heartbeat callback writes ``n_intervals`` back). With no session (a viewer served without IPC) the poll
is disabled and nothing is written.

**Ask Claude about this view** (P4-10): the header's "Ask Claude" button (:func:`ask_button`) opens a
box for an optional question. Sending it writes a request to the assistant's viewer inbox
(:mod:`bfs2.ui.assistant.viewer_inbox`): the question, the view mode and dims, the scene and filters as
FilterSpec text, the main chart, the panels, the KPI cards and the saved view config, then each chart
as a PNG rendered on a thread (:func:`~bfs2.ui.assistant.viewer_inbox.finish_ask`). BFS2's Claude panel
picks it up; with no BFS2 tab open on the project the box says so and how to ask from a terminal. Then
``dv-ask-poll`` reads the question's ``result.json`` until BFS2 has dealt with it and the box says what
became of it (:func:`ask_result_text`): taken, failed, or refused because this user's BFS2 did not find
the signature of its own Data Viewer on it. A comparison window asks nothing and says why
(:func:`ask_unavailable_reason`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import threading
import time
from typing import TYPE_CHECKING, Any

from bfs2.ui.dashboard.context import (
    _WRAP_STYLE,
    PRIMARY_CHART_PANEL_ID,
    DashboardConfig,
    ViewerContext,
    _dropdown_options,
    _normalize_dropdown,
)
from bfs2.ui.dashboard.modes import ALL_SCENES

if TYPE_CHECKING:
    from bfs2.ui.assistant.viewer_inbox import ViewerAsk
    from bfs2.ui.dashboard.modes import ViewMode

__all__ = [
    "ASK_BUTTON_ID",
    "POLL_INTERVAL_MS",
    "RAIL_KEYS",
    "APPLIED_ID",
    "applied_settings",
    "ask_button",
    "ask_result_text",
    "ask_status_text",
    "ask_unavailable_reason",
    "bridge_enabled",
    "build_ask",
    "clear_main_chart_overrides",
    "command_is_due",
    "command_outputs",
    "command_seq",
    "component_texts",
    "components",
    "kpi_lines",
    "mode_ack_due",
    "mode_command_target",
    "narrowing_spec",
    "register",
    "selection_summary",
    "tile_due",
    "view_digest",
    "viewer_schema",
]

log = logging.getLogger(__name__)

#: How often the viewer publishes its view and looks for a command (ms).
POLL_INTERVAL_MS = 1500
#: The view-config control keys that drive the rail chart: changing one makes the main chart follow the rail.
RAIL_KEYS = ("chart_type", "x", "y", "color_by")
#: Most classes the schema lists (a free-text column would otherwise flood it).
MAX_SCHEMA_CLASSES = 200
#: The panel ids the bridge gives the panels it adds; ``panel-<seq>`` stays the palette's.
ASSISTANT_PANEL_PREFIX = "panel-claude-"

#: Seconds a ``set_mode`` waits after it was applied before it is acknowledged: the header's mode switch
#: applies the mode's default view through two more callbacks, which must land first.
MODE_SETTLE_S = 1.2
#: Seconds after which a ``set_mode`` the header never showed is acknowledged as failed.
MODE_TIMEOUT_S = 15.0
#: The most charts an Ask Claude request carries (the main chart first).
MAX_ASK_FIGURES = 4
#: The most object-selection keys the published view lists (it gives the count of the rest).
MAX_PUBLISHED_KEYS = 20

POLL_ID = "dv-assistant-poll"
SEQ_ID = "dv-assistant-seq"
COMMAND_ID = "dv-assistant-command"
PUBLISHED_ID = "dv-assistant-published"
TILE_ID = "dv-assistant-tile"
#: ``{"seq", "mode", "ts"}`` of a ``set_mode`` that was applied and is not acknowledged yet.
MODE_WAIT_ID = "dv-assistant-mode-wait"
#: ``{"seq", "config"}`` of the last command applied whose config carries settings the view's
#: other cards keep (the fit card's ``fit`` and the KPI strip's ``kpi`` blocks); their restore
#: callbacks take it as an Input, like a preset Load.
APPLIED_ID = "dv-assistant-applied"

ASK_MENU_ID = "dv-ask-menu"
ASK_BUTTON_ID = "dv-ask-claude"
ASK_QUESTION_ID = "dv-ask-question"
ASK_IMAGES_ID = "dv-ask-images"
ASK_SEND_ID = "dv-ask-send"
ASK_STATUS_ID = "dv-ask-status"
#: Polls the last question this tab sent for what BFS2 did with it; enabled by Send, off once it knows.
ASK_POLL_ID = "dv-ask-poll"
#: ``{"id", "ts"}`` of the last question this tab sent.
ASK_SENT_ID = "dv-ask-sent"


def bridge_enabled(cfg: DashboardConfig) -> bool:
    """True when this viewer has an IPC session to publish to (a launched viewer always has one)."""
    return bool(cfg.project_root and cfg.session_id)


def view_digest(config: dict[str, Any]) -> str:
    """A stable digest of a view config, so the viewer writes ``view_state.json`` only when the view changed."""
    return hashlib.sha1(json.dumps(config, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def viewer_schema(vctx: ViewerContext) -> dict[str, Any]:
    """What this viewer's controls offer, for the assistant to check names against (no Dash needed).

    Read from the store as it is now, not from the launch: a classifier run selected
    this session adds the classes and ``predicted_class`` as a colour, a plate map
    saved in the editor adds ``Metadata_*`` columns and can enable a view mode, and
    an "Update comparison" swaps the projects. The poll rewrites the schema after
    each such swap (:func:`register`).
    """
    from bfs2.analytics.track_plots import CHART_TYPES
    from bfs2.ui.dashboard.modes import VIEW_MODES, mode_unavailable_reason
    from bfs2.ui.dashboard.panels import PANEL_TYPES

    store = vctx.store
    traits = store.dataset_traits()
    classes: list[str] = []
    if traits.has_predictions:
        try:
            classes = list(store.category_values("predicted_class"))[:MAX_SCHEMA_CLASSES]
        except Exception as exc:  # noqa: BLE001 - the schema is advisory; the viewer must still start
            log.info("[DV assistant] could not list the classes: %s", exc)
    return {
        "columns": list(store.all_columns()),
        "numeric": list(store.numeric_feature_columns()),
        "categorical": list(store.categorical_columns()),
        "scenes": list(store.scenes()),
        "classes": classes,
        "classifier_runs": [str(o["value"]) for o in vctx.classifier_opts],
        "chart_types": list(CHART_TYPES),
        "panel_types": list(PANEL_TYPES),
        "timepoints": [vctx.tp_min, vctx.tp_max],
        "tracked": bool(vctx.tracked),
        "has_predictions": bool(traits.has_predictions),
        # Each view mode, with why this data cannot fill it (None: it can).
        "view_modes": {m: mode_unavailable_reason(m, traits) for m in VIEW_MODES},
    }


def selection_summary(object_keys: Any, limit: int = MAX_PUBLISHED_KEYS) -> dict[str, Any] | None:
    """The object selection (a ``dv-object-keys`` payload) as the published view reports it, or None (pure).

    The count, where it was drawn (``source``) and its label, how many scenes it spans,
    and its first ``limit`` ``[scene, timepoint, object_id]`` keys: a box on a big map
    selects up to 10,000 objects, more than the assistant needs to read.
    """
    from bfs2.ui.dashboard.filter_state import FilterState

    state = FilterState.from_controls(object_keys=object_keys)
    keys = state.object_keys
    if not keys:
        return None
    return {
        "n_objects": len(keys),
        "source": state.selection_source,
        "label": state.selection_label,
        "n_scenes": len({scene for scene, _tp, _oid in keys}),
        "keys": [list(key) for key in keys[:limit]],
    }


def command_seq(command: Any) -> int:
    """The ``seq`` of a view command, or 0 for no command or a malformed one (a hand-edited file)."""
    try:
        return int(command.get("seq", 0) or 0) if isinstance(command, dict) else 0
    except (TypeError, ValueError):
        return 0


def command_is_due(command: dict | None, *, last_seq: int, ack: dict | None, now: float, ttl: float) -> bool:
    """True when ``command`` should be applied by this tab now (pure).

    It must be a known action, newer than the last command this tab took (``last_seq``), not already
    acknowledged (another tab of the same viewer applied it, or this tab before a reload), and younger
    than ``ttl`` seconds, so a viewer opened later never replays an old change.
    """
    from bfs2.visualization.ipc import VIEW_ACTIONS

    if not isinstance(command, dict) or command.get("action") not in VIEW_ACTIONS:
        return False
    try:
        seq = int(command.get("seq", 0))
        age = now - float(command.get("ts", 0))
    except (TypeError, ValueError):
        return False
    if seq <= int(last_seq or 0):
        return False
    if isinstance(ack, dict) and int(ack.get("seq", 0) or 0) >= seq:
        return False
    return age <= ttl


def clear_main_chart_overrides(panels: list[dict]) -> list[dict] | None:
    """``panels`` with the main chart's own type, x, y and colour unset, or None when none is set (pure).

    The main chart then shows the rail, and the rail's own X adjustment for the chart type applies.
    Unlike the right-click "Follow rail" it pins nothing: the bridge cannot see the X the rail is about
    to switch to, so a pin made here would hold the main chart on a different X than the rail shows.
    """
    out = [dict(p) for p in panels]
    for panel in out:
        if panel.get("id") != PRIMARY_CHART_PANEL_ID:
            continue
        if panel.get("type", "chart") == "chart" and all(panel.get(k) is None for k in ("x", "y", "color_by")):
            return None
        panel.update({"type": "chart", "x": None, "y": None, "color_by": None})
        return out
    return None


def tile_due(pending: Any, mounted_ids: list[str] | None, panels: list[dict] | None) -> bool:
    """True when panels the bridge added should be tiled now: the grid has mounted exactly the panel set."""
    from bfs2.ui.dashboard.panels import grid_items_match_panels

    return bool(pending) and grid_items_match_panels(mounted_ids, panels)


def mode_command_target(command: dict, traits) -> tuple[str, ViewMode]:
    """The header Select value a ``set_mode`` command picks and the mode the header will then show (pure).

    Raises ``ValueError`` for an unknown mode or one this data cannot fill, the same modes the
    header's Select shows disabled.
    """
    from bfs2.ui.dashboard.modes import AUTO_MODE, VIEW_MODES, mode_unavailable_reason, resolve_mode

    value = str(command.get("mode") or "").strip().lower()
    if value == AUTO_MODE:
        return AUTO_MODE, resolve_mode(None, None, traits).mode
    if value not in VIEW_MODES:
        raise ValueError(f"Unknown view mode {value!r}; use one of {', '.join((AUTO_MODE, *VIEW_MODES))}.")
    reason = mode_unavailable_reason(value, traits)
    if reason:
        raise ValueError(f"The {value} view mode cannot show this data: {reason}.")
    return value, resolve_mode(value, None, traits).mode


def applied_settings(command: dict) -> dict | None:
    """``{"seq", "config"}`` for :data:`APPLIED_ID` when an applied command's config carries the fit
    card's or the KPI strip's settings, else None (nothing for their restores to do) (pure).

    The view config's own cards restore those two from it, as they do from a loaded preset.
    """
    from bfs2.ui.dashboard.view_config import fit_settings_from_view_config, kpi_settings_from_view_config

    config = command.get("config")
    if not isinstance(config, dict):
        return None
    if fit_settings_from_view_config(config) is None and kpi_settings_from_view_config(config) is None:
        return None
    return {"seq": command_seq(command), "config": config}


def mode_ack_due(wait: Any, current_mode: str | None, ack: Any, now: float) -> str | None:
    """The status to acknowledge a pending ``set_mode`` with now, or None to keep waiting (pure).

    ``wait`` is the ``{"seq", "mode", "ts"}`` the apply callback stored. It is ``"applied"`` once the
    header shows the mode and :data:`MODE_SETTLE_S` have passed (the mode's default view has landed),
    ``"failed"`` after :data:`MODE_TIMEOUT_S` without it, and None when ``ack`` already covers it.
    """
    seq = command_seq(wait)
    if seq <= 0 or command_seq(ack) >= seq:
        return None
    try:
        age = now - float(wait.get("ts", 0) or 0)
    except (TypeError, ValueError):
        return None
    if current_mode == wait.get("mode") and age >= MODE_SETTLE_S:
        return "applied"
    return "failed" if age >= MODE_TIMEOUT_S else None


# --------------------------------------------------------------------------- Ask Claude about this view


def ask_unavailable_reason(cfg: DashboardConfig) -> str | None:
    """Why this viewer cannot ask Claude, as the Ask box says it, or None when it can (pure).

    A question goes to the inbox of the project the viewer serves, where the BFS2 window
    open on that project picks it up. A viewer without a project folder has no inbox. A
    comparison of several projects keeps its files in its workspace folder, never in a
    compared project, and BFS2 listens in one project's folder only, so nothing would ever
    answer a question written there.
    """
    if len(cfg.project_roots) > 1:
        return (
            f"This window compares {len(cfg.project_roots)} projects. BFS2's Claude panel answers questions "
            "from one project's Data Viewer only, so nothing would pick up a question asked here. Open the "
            "project you want to ask about in BFS2 and use the Ask Claude button of its own Data Viewer."
        )
    if not cfg.project_root:
        return "This viewer was started without a project folder, so it cannot ask Claude."
    return None


def component_texts(node: Any) -> list[str]:
    """Every text in a Dash component tree, as the browser sends it back (``{"props": ...}`` dicts) or
    as components built on the server (pure)."""
    if node is None or isinstance(node, bool):
        return []
    if isinstance(node, (str, int, float)):
        text = str(node).strip()
        return [text] if text else []
    if isinstance(node, (list, tuple)):
        return [text for child in node for text in component_texts(child)]
    if isinstance(node, dict):
        return component_texts((node.get("props") or {}).get("children"))
    return component_texts(getattr(node, "children", None))


def kpi_lines(children: Any) -> list[str]:
    """One line per KPI card in ``dv-kpis``' children: ``"<label>: <value>"`` (pure).

    Read off what the cards show, so it stays right whatever computes them.
    """
    cards = children if isinstance(children, (list, tuple)) else [children]
    lines = []
    for card in cards:
        texts = component_texts(card)
        if len(texts) == 2:
            lines.append(f"{texts[0]}: {texts[1]}")
        elif texts:
            lines.append(" ".join(texts))
    return lines


def _chart_of(config: dict) -> dict[str, Any]:
    """The main chart a view config shows: the rail's chart, with the main chart panel's own overrides."""
    f = config.get("filters") or {}
    chart = {key: f.get(key) for key in ("chart_type", "x", "y", "color_by")}
    for item in config.get("layout") or []:
        if isinstance(item, dict) and item.get("i") == PRIMARY_CHART_PANEL_ID:
            for key in ("x", "y", "color_by"):
                if item.get(f"cfg_{key}") not in (None, "", []):
                    chart[key] = item[f"cfg_{key}"]
    chart["type"] = chart.pop("chart_type")
    return {k: v for k, v in chart.items() if v not in (None, "", [], "(none)")}


def _panels_of(config: dict) -> list[dict[str, Any]]:
    """The panels of a view config: id, type and the axes each one sets itself."""
    out = []
    for item in config.get("layout") or []:
        if not isinstance(item, dict):
            continue
        entry = {"id": item.get("i"), "type": item.get("type")}
        for key in ("x", "y", "color_by"):
            if item.get(f"cfg_{key}") not in (None, "", [], "(none)"):
                entry[key] = item[f"cfg_{key}"]
        out.append(entry)
    return out


def narrowing_spec(spec: Any, tp_min: Any, tp_max: Any) -> Any:
    """``spec`` without a timepoint window that spans the project's whole range, which narrows nothing (pure)."""
    window = getattr(spec, "timepoint_range", None)
    try:
        full = window is not None and float(window[0]) <= float(tp_min) and float(window[1]) >= float(tp_max)
    except (TypeError, ValueError, IndexError):
        return spec
    return dataclasses.replace(spec, timepoint_range=None) if full else spec


def build_ask(
    *,
    ask_id: str,
    question: str,
    now: float,
    cfg: DashboardConfig,
    config: dict,
    mode_data: Any,
    scene: str | None,
    filter_spec: Any,
    kpis: list[str],
    figures: list[tuple[str, str, Any]],
) -> ViewerAsk:
    """The inbox request for the view the user is asking about, charts still to render (pure).

    ``figures`` are ``(panel id, title, figure)``; each gets its JSON summary here and its PNG later.
    """
    from bfs2.ui.assistant.viewer_inbox import (
        MAX_QUESTION_CHARS,
        STATUS_READY,
        STATUS_RENDERING,
        AskFigure,
        ViewerAsk,
        figure_digest,
        filter_spec_lines,
    )

    mode = mode_data if isinstance(mode_data, dict) else {}
    asked = [AskFigure(panel=pid, title=title, summary=figure_digest(fig)) for pid, title, fig in figures]
    return ViewerAsk(
        id=ask_id,
        question=str(question or "").strip()[:MAX_QUESTION_CHARS],
        created=now,
        project_root=str(cfg.project_root),
        session_id=str(cfg.session_id),
        status=STATUS_RENDERING if asked else STATUS_READY,
        mode=mode.get("mode"),
        dims=mode.get("dims"),
        mode_label=str(mode.get("label") or ""),
        scene=scene,
        filters=tuple(filter_spec_lines(filter_spec)),
        chart=_chart_of(config),
        panels=tuple(_panels_of(config)),
        kpis=tuple(kpis),
        figures=tuple(asked),
        view_config=config,
    )


def ask_status_text(*, listening: bool, project_root: str, ask_id: str, n_charts: int) -> str:
    """What the Ask Claude box says after sending (pure)."""
    from bfs2.ui.assistant.viewer_inbox import cli_hint

    if listening:
        charts = f" with {n_charts} chart(s), attached as they finish rendering" if n_charts else ""
        return (
            f"Sent{charts}. Claude answers in BFS2's Claude panel (the Home page or the Claude window) "
            "in a few seconds."
        )
    return f"Saved as {ask_id}, but BFS2 is not open on this project, so nothing answers it yet. " + cli_hint(
        project_root, ask_id
    )


def ask_result_text(result: Any) -> str | None:
    """What the Ask Claude box says once BFS2 has dealt with the question (its ``result.json``), or None
    while it waits (pure)."""
    if not isinstance(result, dict):
        return None
    status, error = result.get("status"), str(result.get("error") or "")
    if status == "submitted":
        return "Claude has the question and answers in BFS2's Claude panel (the Home page or the Claude window)."
    if status == "failed":
        return f"Claude could not take the question: {error}"
    if status == "refused":
        return f"BFS2 refused the question: {error}"
    return None


def _figures_to_send(chart_figure: Any, panel_figures: list | None, panel_ids: list | None, panels: list | None):
    """``(panel id, title, figure)`` for the main chart, then each other chart panel in grid order."""
    types = {str(p.get("id")): str(p.get("type")) for p in panels or [] if isinstance(p, dict)}
    order = [str(p.get("id")) for p in panels or [] if isinstance(p, dict)]
    found: list[tuple[str, str, Any]] = []
    if isinstance(chart_figure, dict) and chart_figure.get("data") is not None:
        found.append((PRIMARY_CHART_PANEL_ID, "Main chart", chart_figure))
    by_id = {
        str(i.get("panel")): fig
        for i, fig in zip(panel_ids or [], panel_figures or [], strict=False)
        if isinstance(i, dict) and isinstance(fig, dict)
    }
    for pid in sorted(by_id, key=lambda p: order.index(p) if p in order else len(order)):
        found.append((pid, f"{types.get(pid, 'chart')} panel", by_id[pid]))
    return found[:MAX_ASK_FIGURES]


def ask_button(vctx: ViewerContext):
    """The header's "Ask Claude" button and its box: an optional question, the images switch, Send."""
    import dash_mantine_components as dmc
    from dash_iconify import DashIconify

    reason = ask_unavailable_reason(vctx.cfg)
    body = dmc.Stack(
        [
            dmc.Text("Ask Claude about this view", size="sm", fw=600),
            dmc.Text(
                "Claude gets the view mode, scene, filters, panels, KPI cards and the charts, and answers in "
                "BFS2's Claude panel.",
                size="xs",
                c="dimmed",
                style=_WRAP_STYLE,
            ),
            dmc.Textarea(
                id=ASK_QUESTION_ID,
                placeholder="Your question (optional), e.g. why do some scenes have fewer nuclei?",
                autosize=True,
                minRows=2,
                maxRows=6,
                size="xs",
            ),
            dmc.Checkbox(id=ASK_IMAGES_ID, label="Attach the charts as images", checked=True, size="xs"),
            dmc.Button(
                "Send to Claude",
                id=ASK_SEND_ID,
                size="xs",
                disabled=reason is not None,
                leftSection=DashIconify(icon="tabler:send", width=14),
            ),
            dmc.Text(
                reason or "",
                id=ASK_STATUS_ID,
                size="xs",
                c="dimmed",
                style=_WRAP_STYLE,
            ),
        ],
        gap="xs",
    )
    return dmc.Popover(
        [
            dmc.PopoverTarget(
                dmc.Button(
                    "Ask Claude",
                    id=ASK_BUTTON_ID,
                    size="xs",
                    variant="light",
                    color="grape",
                    leftSection=DashIconify(icon="tabler:message-chatbot", width=14),
                )
            ),
            dmc.PopoverDropdown(body),
        ],
        id=ASK_MENU_ID,
        position="bottom-end",
        width=360,
        shadow="md",
        withArrow=True,
        keepMounted=True,
        trapFocus=False,
    )


def _new_panels(
    vctx: ViewerContext, command: dict, panels: list[dict], grid_layout, rail: dict, mode: ViewMode
) -> list[dict]:
    """Append the command's panels to ``panels`` (ids ``panel-claude-<seq>-<n>``), seeded like the palette.

    Like the Add-panel menu, only the types view ``mode`` offers on this data are added, and
    their axes seed by the mode's rules. Both read the store's traits as they are now, as the
    menu does (a classifier run or a plate map saved this session can enable a type).
    """
    from bfs2.ui.dashboard.mode_state import addable_panel_types, mode_axis_context
    from bfs2.ui.dashboard.panels import PANEL_TYPES, add_panel, panel_axis_seed, sync_layout

    seq = int(command.get("seq", 0))
    traits = vctx.store.dataset_traits()
    actx = vctx.axis_context_fn(rail.get("scene"))
    mode_axes = mode_axis_context(mode, traits, vctx.numeric_cols, vctx.categorical_cols, y=rail.get("y"))
    addable = addable_panel_types(mode, traits, PANEL_TYPES)
    out = list(panels)
    for n, spec in enumerate(command.get("panels") or [], start=1):
        if not isinstance(spec, dict) or spec.get("type") not in PANEL_TYPES:
            raise ValueError(f"Unknown panel type {spec!r}; use one of {', '.join(PANEL_TYPES)}.")
        ptype = str(spec["type"])
        if ptype not in addable:
            raise ValueError(
                f"The {mode} view does not offer a {ptype} panel on this data; use one of {', '.join(sorted(addable))}."
            )
        seed = panel_axis_seed(ptype, rail, actx, mode_axes)
        for key in ("x", "y", "color_by"):
            if spec.get(key):
                seed[key] = [spec[key]] if key == "y" and isinstance(spec[key], str) else spec[key]
        out, _ = add_panel(out, sync_layout(out, grid_layout), ptype, f"{ASSISTANT_PANEL_PREFIX}{seq}-{n}", seed)
    return out


def command_outputs(
    vctx: ViewerContext,
    command: dict,
    *,
    current_classifier: str | None,
    current_compare: list[str] | None,
    panels: list[dict] | None,
    grid_layout: list[dict] | None,
    rail: dict[str, Any],
    mode: ViewMode | None = None,
) -> tuple:
    """The values the apply callback returns for ``command`` (pure but for ``dash.no_update``).

    The tuple is :func:`view_config_outputs`'s (the scalar controls in ``_LOAD_ORDER``, the pending
    category values, the filter rows' restore list and predicates, ``dv-panels``, the grid ``currentLayout``, the preset
    notice text and its ``hide``). ``rail`` holds the current ``type``/``x``/``y``/``color_by``/``scene``
    and ``panels``/``grid_layout`` the current panel model and geometry, which ``add_panel`` builds on.
    The view is adapted to ``mode``, the header's view mode (default: the launch mode), the same way a
    loaded preset is.
    """
    from dash import no_update

    from bfs2.ui.dashboard.view_config import view_config_outputs

    mode = mode or vctx.view_mode.mode
    action = command.get("action")
    config = dict(command.get("config") or {})
    if action == "select_objects":
        config = {"filters": {"tracks": [int(t) for t in command.get("tracks") or []]}}
    whole = action == "apply_view"
    out = list(
        view_config_outputs(
            vctx,
            config,
            force_even=False,
            clear_numeric=whole,
            current_classifier=current_classifier,
            current_compare=current_compare,
            label="The view Claude set",
            mode=mode,
        )
    )
    if not whole and out[-1] is True:
        out[-2:] = [no_update, no_update]  # a partial change leaves a shown notice alone
    filters = config.get("filters") if isinstance(config.get("filters"), dict) else {}
    scene = filters.get("scene", rail.get("scene"))
    new_rail = {
        "type": filters.get("chart_type", rail.get("type")),
        "x": filters.get("x", rail.get("x")),
        "y": filters.get("y", rail.get("y")),
        "color_by": _normalize_dropdown(filters.get("color_by", rail.get("color_by"))),
        "scene": None if scene == ALL_SCENES else scene,  # "All scenes" is no scene, as in the FilterState
    }
    panels_out = out[-4]
    current = panels if panels_out is no_update else panels_out
    current = list(current or vctx.default_panels)
    changed = panels_out is not no_update
    if action == "add_panel":
        current = _new_panels(vctx, command, current, grid_layout, new_rail, mode)
        changed = True
    if not whole and any(key in filters for key in RAIL_KEYS):
        cleared = clear_main_chart_overrides(current)
        if cleared is not None:
            current, changed = cleared, True
    out[-4] = current if changed else no_update
    return tuple(out)


def components(vctx: ViewerContext) -> list:
    """The poll interval and the stores the bridge keeps (in the hidden container)."""
    from dash import dcc

    return [
        dcc.Interval(id=POLL_ID, interval=POLL_INTERVAL_MS, n_intervals=0, disabled=not bridge_enabled(vctx.cfg)),
        # The seq of the last command this tab took (applied or skipped as stale).
        dcc.Store(id=SEQ_ID, data=0),
        # The command to apply: written by the poll, read by the one apply callback.
        dcc.Store(id=COMMAND_ID),
        # The digest of the view this tab last published (it publishes only a changed view).
        dcc.Store(id=PUBLISHED_ID, data=None),
        # Set when the bridge added panels: a later tick presses Even split once they are mounted.
        dcc.Store(id=TILE_ID, data=None),
        # A set_mode applied and waiting for the header to show the mode (mode_ack_due).
        dcc.Store(id=MODE_WAIT_ID, data=None),
        # The last applied command whose config carries fit or KPI settings (their restores read it).
        # Not null at mount: a store mounted with data=None reports a change at page load.
        dcc.Store(id=APPLIED_ID, data={}),
        # Ask Claude: the question this tab sent last, polled for its result until BFS2 has dealt with it.
        dcc.Interval(id=ASK_POLL_ID, interval=POLL_INTERVAL_MS, n_intervals=0, disabled=True),
        dcc.Store(id=ASK_SENT_ID),
    ]


def register(app, vctx: ViewerContext) -> None:
    """Register the publish-and-poll callback, the one callback that applies a command, and Ask Claude."""
    from dash import ALL, Input, Output, State, callback, no_update

    from bfs2.analytics.presets import load_presets
    from bfs2.ui.dashboard.embedding_panel import merge_embedding_settings
    from bfs2.ui.dashboard.filter_state import CATEGORICAL_SPEC_ID, FILTER_STATE_ID, NUMERIC_SPEC_ID, OBJECT_KEYS_ID
    from bfs2.ui.dashboard.mode_state import mode_from_store
    from bfs2.ui.dashboard.panels import merge_panel_classifiers
    from bfs2.ui.dashboard.projects_rail import store_generation
    from bfs2.ui.dashboard.view_config import (
        _LOAD_ORDER,
        PRESET_CONTROL_IDS,
        PRESET_CONTROL_KEYS,
        serialize_view_config,
        view_rows_outputs,
        view_settings_states,
        visible_preset_names,
    )
    from bfs2.visualization import ipc

    cfg = vctx.cfg
    launch_mode = vctx.view_mode.mode
    n_controls = len(PRESET_CONTROL_IDS)
    settings_states = view_settings_states()
    n_settings = len(settings_states)
    # The store generation the schema on disk describes: a swap (a classifier run, a saved plate
    # map, an "Update comparison") changes what the controls offer, so the poll rewrites it.
    schema_generation = [store_generation(vctx.store)]
    if bridge_enabled(cfg):
        ipc.write_view_schema(cfg.project_root, cfg.session_id, viewer_schema(vctx))

    def _view_config(
        panels, grid_layout, numeric, categorical, clf_ids, clf_vals, control_values, mode_data, settings=()
    ) -> dict:
        """The whole view as a preset saves it, stamped with the header's view mode and dims.

        ``settings`` are the :func:`~bfs2.ui.dashboard.view_config.view_settings_states` values: the
        fit card's and the KPI strip's settings, and the embedding panels' (data, then ids).
        """
        fit, kpi, embed_vals, embed_ids = (*settings, None, None, None, None)[:4]
        classifiers = {str(i.get("panel")): v for i, v in zip(clf_ids or [], clf_vals or [], strict=False)}
        merged = merge_panel_classifiers(panels or vctx.default_panels, classifiers)
        dims = mode_data.get("dims") if isinstance(mode_data, dict) else vctx.view_mode.dims
        return serialize_view_config(
            merge_embedding_settings(merged, embed_ids or [], embed_vals or []),
            grid_layout,
            dict(zip(PRESET_CONTROL_KEYS, control_values, strict=True)),
            numeric_filters=numeric,
            category_filters=categorical,
            column_range=vctx.store.column_range,
            mode=mode_from_store(mode_data, launch_mode),
            dims=dims,
            fit=fit,
            kpi=kpi,
            # As the preset Save: a panel axis on a column the store dropped is published cleared.
            columns=vctx.store.all_columns(),
        )

    # The view-state States both the poll and Ask Claude read: panels, geometry, the filter rows'
    # numeric and category predicates, panel classifiers, then the preset controls.
    view_states = (
        State("dv-panels", "data"),
        State("dv-grid", "currentLayout"),
        State(NUMERIC_SPEC_ID, "data"),
        State(CATEGORICAL_SPEC_ID, "data"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "value"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "id"),
        *(State(cid, "value") for cid in PRESET_CONTROL_IDS.values()),
    )

    @callback(
        Output(PUBLISHED_ID, "data"),
        Output(COMMAND_ID, "data"),
        Output(SEQ_ID, "data"),
        Output("dv-even-split", "n_clicks", allow_duplicate=True),
        Output(TILE_ID, "data", allow_duplicate=True),
        Input(POLL_ID, "n_intervals"),
        State(SEQ_ID, "data"),
        State(PUBLISHED_ID, "data"),
        State(TILE_ID, "data"),
        State("dv-grid-item-ids", "data"),
        *view_states,
        # After the preset controls: a pending set_mode and the header's mode, the settings
        # a preset saves beside the controls, and the object selection.
        State(MODE_WAIT_ID, "data"),
        State("dv-mode-resolved", "data"),
        *settings_states,
        State(OBJECT_KEYS_ID, "data"),
        prevent_initial_call=True,
    )
    def _sync_with_assistant(
        n,
        last_seq,
        published,
        tile_pending,
        mounted_ids,
        panels,
        grid_layout,
        numeric,
        categorical,
        clf_vals,
        clf_ids,
        *rest,
    ):
        if not bridge_enabled(cfg):
            return no_update, no_update, no_update, no_update, no_update
        control_values = rest[:n_controls]
        tail = (*rest[n_controls:], *([None] * (3 + n_settings)))
        mode_wait, mode_data = tail[0], tail[1]
        settings, object_keys = tail[2 : 2 + n_settings], tail[2 + n_settings]
        root, session = cfg.project_root, cfg.session_id
        published_out: Any = no_update
        tile: tuple[Any, Any] = (n, None) if tile_due(tile_pending, mounted_ids, panels) else (no_update, no_update)
        try:
            config = _view_config(
                panels, grid_layout, numeric, categorical, clf_ids, clf_vals, control_values, mode_data, settings
            )
            selection = selection_summary(object_keys)
            digest = view_digest({"config": config, "selection": selection})
            generation = store_generation(vctx.store)
            if published is None or generation != schema_generation[0]:
                # A tab's first publish, or the store was swapped since the schema was written.
                ipc.write_view_schema(root, session, viewer_schema(vctx))
                schema_generation[0] = generation
            if digest != published:
                state = {"session_id": session, "pid": os.getpid(), "digest": digest, "updated": time.time()}
                if ipc.write_view_state(root, session, {**state, "config": config, "selection": selection}):
                    published_out = digest
        except Exception as exc:  # noqa: BLE001 - publishing is best effort; the poll must never 500
            log.info("[DV assistant] could not publish the view: %s", exc)
        ack = ipc.read_view_ack(root, session)
        if mode_wait is not None:
            status = mode_ack_due(mode_wait, mode_from_store(mode_data, launch_mode), ack, time.time())
            if status is not None:
                detail = f"set_mode {mode_wait.get('mode')}" + (
                    "" if status == "applied" else ": the header did not switch"
                )
                ipc.write_view_ack(root, session, command_seq(mode_wait), status=status, detail=detail)
                ack = ipc.read_view_ack(root, session)
        command = ipc.read_view_command(root, session)
        seq = command_seq(command)
        if seq <= int(last_seq or 0):
            return published_out, no_update, no_update, *tile
        due = command_is_due(command, last_seq=int(last_seq or 0), ack=ack, now=time.time(), ttl=ipc.VIEW_COMMAND_TTL_S)
        return published_out, (command if due else no_update), seq, *tile

    # Every output the preset Load drives, in view_config_outputs order, then the preset list (so the
    # presets Claude saved appear) and its selection, the tile flag, the header's mode Select with
    # the set_mode it waits on, and the applied config the fit and KPI restores read.
    apply_outputs = (
        *(Output(PRESET_CONTROL_IDS[k], "value", allow_duplicate=True) for k in _LOAD_ORDER),
        Output("dv-cat-vals-pending", "data", allow_duplicate=True),
        *view_rows_outputs(),
        Output("dv-panels", "data", allow_duplicate=True),
        Output("dv-grid", "currentLayout", allow_duplicate=True),
        Output("dv-preset-notice", "children", allow_duplicate=True),
        Output("dv-preset-notice", "hide", allow_duplicate=True),
        Output("dv-preset-select", "data", allow_duplicate=True),
        Output("dv-preset-select", "value", allow_duplicate=True),
        Output(TILE_ID, "data", allow_duplicate=True),
        Output("dv-mode", "value"),
        Output(MODE_WAIT_ID, "data"),
        Output(APPLIED_ID, "data"),
    )

    @callback(
        *apply_outputs,
        Input(COMMAND_ID, "data"),
        State("dv-classifier", "value"),
        State("dv-compare-classifiers", "value"),
        State("dv-panels", "data"),
        State("dv-grid", "currentLayout"),
        State("dv-chart-type", "value"),
        State("dv-x", "value"),
        State("dv-y", "value"),
        State("dv-color", "value"),
        # The scene as every view reads it (None = all scenes), not the raw rail picker.
        State(FILTER_STATE_ID, "data"),
        # The header's view mode: the command is adapted to it like a loaded preset.
        State("dv-mode-resolved", "data"),
        prevent_initial_call=True,
    )
    def _apply_view_command(
        command, classifier, compare, panels, grid_layout, chart_type, x, y, color, filter_data, mode_data=None
    ):
        skip = tuple(no_update for _ in apply_outputs)
        if not isinstance(command, dict) or not bridge_enabled(cfg):
            return skip
        seq = int(command.get("seq", 0))
        started = time.perf_counter()
        try:
            if command.get("action") == "set_mode":
                # The modes the store's data can fill now, as the header's Select offers them.
                value, target = mode_command_target(command, vctx.store.dataset_traits())
                wait = {"seq": seq, "mode": target, "ts": time.time()}
                return (*skip[:-3], value, wait, no_update)
            state = vctx.filter_state(filter_data)
            values = command_outputs(
                vctx,
                command,
                current_classifier=classifier,
                current_compare=compare,
                panels=panels,
                grid_layout=grid_layout,
                rail={
                    "type": chart_type,
                    "x": x,
                    "y": y,
                    "color_by": color,
                    "scene": state.scene if state is not None else vctx.default_scene,
                },
                mode=mode_from_store(mode_data, launch_mode),
            )
            # The Views menu's list: no __default__ / __default__:<mode> entries.
            names = visible_preset_names(load_presets(vctx.presets_root))
            preset = command.get("preset")
            selected = preset if preset in names else no_update
        except Exception as exc:  # noqa: BLE001 - a bad command is reported to the assistant, never a 500
            log.warning("[DV assistant] could not apply view command %s: %s", seq, exc)
            ipc.write_view_ack(cfg.project_root, cfg.session_id, seq, status="failed", detail=f"{exc}")
            return skip
        detail = f"{command.get('action')} in {time.perf_counter() - started:.3f} s"
        ipc.write_view_ack(cfg.project_root, cfg.session_id, seq, status="applied", detail=detail)
        tile = True if command.get("action") == "add_panel" else no_update
        applied = applied_settings(command)
        return (*values, _dropdown_options(names), selected, tile, no_update, no_update, applied or no_update)

    @callback(
        Output(ASK_STATUS_ID, "children"),
        Output(ASK_QUESTION_ID, "value"),
        Output(ASK_SENT_ID, "data"),
        Output(ASK_POLL_ID, "disabled"),
        Input(ASK_SEND_ID, "n_clicks"),
        State(ASK_QUESTION_ID, "value"),
        State(ASK_IMAGES_ID, "checked"),
        State(FILTER_STATE_ID, "data"),
        State("dv-mode-resolved", "data"),
        State("dv-kpis", "children"),
        State("dv-chart", "figure"),
        State({"type": "dv-panel-graph", "panel": ALL}, "figure"),
        State({"type": "dv-panel-graph", "panel": ALL}, "id"),
        *view_states,
        *settings_states,
        prevent_initial_call=True,
    )
    def _ask_claude(
        n_clicks,
        question,
        with_images,
        filter_data,
        mode_data,
        kpi_children,
        chart_figure,
        panel_figures,
        panel_ids,
        panels,
        grid_layout,
        numeric,
        categorical,
        clf_vals,
        clf_ids,
        *rest,
    ):
        from bfs2.ui.assistant import viewer_inbox

        if not n_clicks:
            return no_update, no_update, no_update, no_update
        # Read at the click: an "Update comparison" can turn this window into a comparison.
        reason = ask_unavailable_reason(cfg)
        if reason is not None:
            return reason, no_update, no_update, no_update
        control_values, settings = rest[:n_controls], rest[n_controls:]
        root = cfg.project_root
        try:
            state = vctx.filter_state(filter_data)
            config = _view_config(
                panels, grid_layout, numeric, categorical, clf_ids, clf_vals, control_values, mode_data, settings
            )
            figures = _figures_to_send(chart_figure, panel_figures, panel_ids, panels or vctx.default_panels)
            now = time.time()
            ask = build_ask(
                ask_id=viewer_inbox.new_ask_id(now),
                question=question or "",
                now=now,
                cfg=cfg,
                config=config,
                mode_data=mode_data,
                scene=state.scene if state is not None else None,
                filter_spec=narrowing_spec(vctx.filter_spec(state), vctx.tp_min, vctx.tp_max) if state else None,
                kpis=kpi_lines(kpi_children),
                figures=figures if with_images else [],
            )
            viewer_inbox.write_ask(root, ask)
            viewer_inbox.prune_asks(root)
        except Exception as exc:  # noqa: BLE001 - the box reports the failure; the viewer must not 500
            log.warning("[DV assistant] could not write the Ask Claude request: %s", exc)
            return f"Could not send the question: {exc}", no_update, no_update, no_update
        if ask.figures:
            sources = [figure for _pid, _title, figure in figures]
            threading.Thread(
                target=viewer_inbox.finish_ask, args=(root, ask, sources), daemon=True, name="bfs2-ask-render"
            ).start()
        log.info("[DV assistant] Ask Claude request %s written (%d charts)", ask.id, len(ask.figures))
        text = ask_status_text(
            listening=viewer_inbox.listener_alive(root),
            project_root=str(root),
            ask_id=ask.id,
            n_charts=len(ask.figures),
        )
        return text, "", {"id": ask.id, "ts": now}, False

    @callback(
        Output(ASK_STATUS_ID, "children", allow_duplicate=True),
        Output(ASK_POLL_ID, "disabled", allow_duplicate=True),
        Input(ASK_POLL_ID, "n_intervals"),
        State(ASK_SENT_ID, "data"),
        prevent_initial_call=True,
    )
    def _ask_outcome(_n, sent):
        """Say what BFS2 did with the question once its result is written, then stop polling."""
        from bfs2.ui.assistant import viewer_inbox

        if not isinstance(sent, dict):
            return no_update, True
        try:
            text = ask_result_text(viewer_inbox.read_result(cfg.project_root, str(sent.get("id"))))
            # A question older than ASK_MAX_AGE_S is never taken any more.
            expired = time.time() - float(sent.get("ts") or 0) > viewer_inbox.ASK_MAX_AGE_S
        except (TypeError, ValueError):  # not an Ask Claude request id, or no time
            return no_update, True
        if text is not None:
            return text, True
        return no_update, True if expired else no_update
