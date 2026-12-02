"""The Claude assistant in the GUI: a Claude window, a compact panel on Home, and page banners.

The conversation runs on the router's worker thread (``bfs2.ui.assistant``); this
module only draws it and applies what reaches the page. There are two kinds of tab
on the same Streamlit process, sharing one router per project:

* the **Claude window** (``?view=claude``, opened from Home): the whole conversation,
  the model and effort pickers, changes and Claude's jobs. It renders no BFS widgets and
  never follows Claude's page changes;
* the **BFS tab**: Home carries a compact panel (latest exchange, prompt, launcher); every
  page runs :func:`render_assistant_watcher`, which reruns the app when Claude opens a page
  or saves settings, and :func:`render_page_changes` shows what Claude changed on that page
  with Undo. :func:`consume_assistant_updates` applies both before any widget renders.

Parameter writes go through the params CSV and ``reload_params_from_csv``, like any stage
action, so every page's widgets rehydrate from the saved values. Buttons that rerun the app
stay outside the timed fragments.
"""

from __future__ import annotations

import contextlib
import io
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pandas as pd
import streamlit as st

from bfs2.config.params_io import update_params_in_csv

from .assistant_layout import chat_pane, inject_assistant_css, reading_column
from .params import batch_update_params, get_cached_params_csv_path, reload_params_from_csv
from .stage_jobs import render_job_panel
from .state import get_state, set_state
from .ui_kit import BadgeKind, advanced_expander, page_header, section, status_badge

logger = logging.getLogger(__name__)

CLAUDE_VIEW = "claude"

EXAMPLE_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "Set up my data",
        "My images are at <paste a file or folder path>. Inspect them, set up the channels and calibration, "
        "and tell me what you found.",
    ),
    (
        "Check contrast",
        "Check the preprocessing contrast on one file and two timepoints. If bright nuclei saturate or dim "
        "nuclei are clipped, sweep the self-calibrated settings and set the best one.",
    ),
    (
        "Segment nuclei",
        "Set up 3D nuclei segmentation for my data, then test it on one file and the first two timepoints "
        "and summarize the result.",
    ),
    (
        "Tune tracking",
        "Estimate tracking parameters from my segmented nuclei and set the ones you are confident about.",
    ),
    ("Run everything", "Check my setup, then run the full pipeline on all my files."),
    (
        "Check my results",
        "Describe my results (objects, scenes, classes, missing values), run the quality checks, and tell me "
        "what needs attention before I compare anything.",
    ),
    (
        "Compare projects for batch effects",
        "Compare these projects for batch effects: check first whether their processing settings differ, then "
        "tell me which features differ between them and what I should do about it. The projects: <paste the "
        "project folders>.",
    ),
)

_JOB_LABELS = {
    "assistant_run": "Claude's pipeline run",
    "assistant_tune": "Claude's tuning sweep",
    "assistant_preprocess": "Claude's preprocessing check",
    "assistant_autotune": "Claude's tracking auto-tune",
}
_REQUEST_BADGES: dict[str, tuple[str, BadgeKind]] = {
    "queued": ("Queued", "neutral"),
    "routing": ("Working", "running"),
    "answered": ("Answered", "success"),
    "failed": ("Failed", "error"),
}
_JOB_BADGES: dict[str, tuple[str, BadgeKind]] = {
    "running": ("Running", "running"),
    "completed": ("Done", "success"),
    "failed": ("Failed", "error"),
    "stopped": ("Stopped", "warning"),
}
_INPUT_KEYS = frozenset({"raw", "input_mode", "file_list_csv"})
_PROMPT_KEY = "assistant_prompt"
_FOLLOW_KEY = "assistant_follow"
_SUGGESTED_PAGE_KEY = "_assistant_suggested_page"
_FEEDBACK_KEY = "_assistant_feedback"
_PRESS_KEY = "_assistant_press"
#: The saved settings when a press started, to list what its page saved itself (``_settle_press_settings``).
_PRESS_SETTINGS_KEY = "_assistant_press_settings"
_REPORT_KEY = "_assistant_problem_report"
_RUN_MODE_KEY = "assistant_run_mode"
#: How the run-mode picker and the meta line name each mode (``session.RUN_MODES``).
RUN_MODE_LABELS = {"app": "Drive the app", "background": "Run in the background"}


def is_claude_window() -> bool:
    """True in the tab opened by "Open Claude window"."""
    return st.query_params.get("view") == CLAUDE_VIEW


def claude_window_url(project_root: str) -> str:
    return "?" + urlencode({"view": CLAUDE_VIEW, "project": project_root})


def current_router() -> Any:
    """The router for the open project; with no project chosen, for BFS2's default folder.

    Claude can start before the user picks a project: it moves the conversation to a
    project folder for the data with ``bfs_set_project`` before it runs anything.
    """
    project_root = get_state("project_root", "")
    if not str(project_root).strip():
        from bfs2.ui.assistant.project import default_project_root

        project_root = str(default_project_root())
    from bfs2.ui.assistant import get_router

    # The Claude window follows whichever file the BFS tab edits instead of re-pointing Claude.
    return get_router(project_root, None if is_claude_window() else get_cached_params_csv_path())


def consume_assistant_updates() -> None:
    """Apply what Claude changed since the last run: a page to open, a params CSV it wrote.

    Called in ``app.main()`` of a BFS tab (never the Claude window, which must not take the
    navigation) before the widget-state sync, so a reload lands before any widget renders.
    """
    try:
        router = current_router()
    except Exception:  # noqa: BLE001 - the assistant must never take the app down
        logger.exception("Could not open the Claude assistant for this project")
        return
    if router is None:
        return
    session = router.session
    session.mark_tab_polled()
    if (kept := st.session_state.get(_PRESS_KEY)) and kept.get("values"):
        if session.press_result(kept["id"]) is not None:
            # Claude already got an outcome (timed out or replaced): never set widgets late.
            st.session_state.pop(_PRESS_KEY, None)
        else:
            _advance_widget_press(kept)
    press = session.take_press()
    page, page_tab = session.take_navigation_with_tab()
    if press is not None:
        # Claude was asked to click: open the button's page even with following off. A press
        # kept across a page rerun (see ``app.main``) is superseded by the new one.
        if leftover := st.session_state.get(_PRESS_KEY):
            _report_press(leftover, "replaced", "A newer press replaced it.")
        page = None
        opening = get_state("current_page", "home") != press["page"]
        set_state("current_page", press["page"])
        st.session_state.pop(_SUGGESTED_PAGE_KEY, None)
        st.session_state[_PRESS_KEY] = press
        if press.get("values") or press.get("track_settings"):
            # A Run button saves its page's widgets as it does for the user; only the settings a
            # widget Claude set, or a button that saves settings (an Apply, a preset), made the
            # page save are Claude's doing.
            _start_press_settings(session, press)
        if press.get("tab"):
            # Open the button's tab, so the user sees the click and the progress drawn under it.
            tabs_key, label = press["tab"]
            st.session_state[tabs_key] = label
        if press.get("values"):
            # A widget's on_change is only known once the page has drawn it: open the page first.
            press["step"] = "open" if opening else "set"
            if not opening:
                _advance_widget_press(press)
    if page:
        if st.session_state.get(_FOLLOW_KEY, True):
            set_state("current_page", page)
            st.session_state.pop(_SUGGESTED_PAGE_KEY, None)
            if page_tab:
                # The tab drawing the settings Claude is about to change, so the user sees each one land.
                st.session_state[page_tab[0]] = page_tab[1]
        else:
            # Not following: stay put (a half-typed value survives) and offer the page instead.
            st.session_state[_SUGGESTED_PAGE_KEY] = page
    if session.params_revision != st.session_state.get("_assistant_params_revision", 0):
        st.session_state["_assistant_params_revision"] = session.params_revision
        old = dict(st.session_state.get("params", {}))
        before = {k: str(old.get(k, "")) for k in _INPUT_KEYS}
        params = reload_params_from_csv()
        _reset_for_new_input(before, params)
        # A press waiting in this run already opened its button's tab, where its progress shows: keep it.
        if not (st.session_state.get(_PRESS_KEY) or {}).get("tab") and not page_tab:
            _show_changed_tab({k for k in set(old) | set(params) if old.get(k) != params.get(k)})


def _show_changed_tab(changed: set[str]) -> None:
    """Open the tab of the current page that shows the settings Claude just saved, so none changes out of sight."""
    from .pages.pipeline import PIPELINE_TAB_KEY, pipeline_tab_for
    from .setting_tabs import tab_for_changes

    page = get_state("current_page", "home")
    if page == "pipeline":
        # The steps win there: they decide what a run does.
        label = pipeline_tab_for(changed)
        if label is not None:
            st.session_state[PIPELINE_TAB_KEY] = label
        return
    tab = tab_for_changes(changed, page)
    if tab is not None:
        st.session_state[tab.tabs_key] = tab.label


def assistant_press_waiting() -> bool:
    """True when Claude asked for a click no tab took yet; a tab blocked on a job reruns to take it.

    Reads only a router that already exists (``bfs2.ui.assistant`` imported and the project's
    router made by ``consume_assistant_updates``), so polling it never starts the assistant.
    """
    module = sys.modules.get("bfs2.ui.assistant")
    project_root = get_state("project_root", "")
    if module is None or not project_root or is_claude_window():
        return False
    router = module.existing_router(project_root)
    return router is not None and router.session.press_waiting()


def _report_press(
    press: dict[str, Any], status: str, detail: str = "", *, settings: dict[str, list[str]] | None = None
) -> bool:
    """Record a press's outcome, with its widgets' when it set any; False when Claude already
    settled it (timed out or replaced)."""
    try:
        router = current_router()
    except Exception:  # noqa: BLE001 - the assistant must never take the app down
        logger.exception("Could not report a button press to the Claude assistant")
        return False
    return router is not None and router.session.finish_press(
        press["id"], status, detail, widgets=press.get("results"), settings=settings
    )


def _press_names(pressed: str | None, key: str) -> bool:
    """True when a press asked for the button with widget ``key``. A press names the exact key, or for
    a button only a tool presses (``tools.TOOL_BUTTONS``) the ``re:`` pattern of a key a tab draws once
    (``dv_open_<this tab's session>``)."""
    if pressed is None:
        return False
    if pressed.startswith("re:"):
        return re.match(pressed[3:], key) is not None
    return pressed == key


def pressed_by_assistant(key: str, *, disabled: bool = False) -> bool:
    """True once when Claude asked this run to click the button with widget ``key``.

    Use as ``st.button(..., key=key, disabled=d) or pressed_by_assistant(key, disabled=d)``:
    Streamlit cannot set a button's value, so the button's own code reads the click instead. A
    disabled button is reported failed, never clicked: the user could not click it either. A
    press that sets widgets first clicks only once they are set (``_advance_widget_press``).
    """
    press = st.session_state.get(_PRESS_KEY)
    if not press or not _press_names(press["key"], key) or press.get("step", "click") != "click":
        return False
    del st.session_state[_PRESS_KEY]
    if disabled:
        hint = f" It is enabled when {press['hint']}." if press.get("hint") else ""
        _report_press(press, "failed", f"The button is disabled on the {press['page']} page.{hint}")
        return False
    # False when Claude already gave up on it (timed out or replaced): never click late.
    return _report_press(press, "pressed")


# ------------------------------------------------------------------ widgets Claude sets
#: A widget key that had no value before Claude set it (session state holds plain values only).
_ABSENT = "\0bfs-absent"


def _advance_widget_press(press: dict[str, Any]) -> None:
    """The next step of a press that sets widgets, before the page draws (``consume_assistant_updates``).

    ``set``: put each value in place (``widget_driver.set_value``); the page then draws with them
    and ``finish_assistant_press`` checks which held. ``callbacks``: put back the values that did
    not hold, run the ``on_change`` of those that did, as the browser would, then click (``click``)
    or finish (``done``). ``open`` waits for the page to have drawn once.
    """
    from .widget_driver import run_callback, set_value

    step = press.get("step")
    if step == "set":
        press["previous"] = {k: st.session_state.get(k, _ABSENT) for k in press["values"]}
        press["set"], press["errors"] = {}, {}
        for key, value in press["values"].items():
            try:
                press["set"][key] = set_value(key, value)
            except Exception as exc:  # noqa: BLE001 - one widget must never stick the press or take the page down
                logger.exception("Could not set widget %s for Claude", key)
                press["set"][key] = "failed"
                press["errors"][key] = f"Streamlit refused the value: {exc}"
        press["step"] = "check"
    elif step == "callbacks":
        for key, result in press["results"].items():
            held = result["status"] in ("set", "unverified")
            if held and press["previous"][key] != press["values"][key]:
                try:
                    run_callback(key)
                except Exception as exc:  # noqa: BLE001 - one widget must never stick the press or take the page down
                    logger.exception("A widget Claude set failed in its on_change: %s", key)
                    detail = f"Its on_change failed ({exc}), so nothing was saved; its previous value is back."
                    press["results"][key] = {"status": "failed", "detail": detail}
                    held = False  # the page must not show a value it never saved
            if held or press["set"][key] in ("disabled", "failed"):
                continue  # kept, or Claude's value never went in
            previous = press["previous"][key]
            try:
                if previous == _ABSENT:
                    st.session_state.pop(key, None)
                else:
                    set_value(key, previous)
            except Exception:  # noqa: BLE001 - one widget must never stick the press or take the page down
                logger.exception("Could not put back widget %s after Claude's value did not hold", key)
        press["step"] = "click" if press["key"] else "done"


def _check_widget_press(press: dict[str, Any]) -> None:
    """After the page drew with Claude's values: which widgets drew, and which kept their value."""
    from .widget_driver import drawn_this_run, shown_as, value_held

    results: dict[str, dict[str, Any]] = {}
    for key, value in press["values"].items():
        outcome = press["set"][key]
        drawn = drawn_this_run(key)
        if outcome == "failed":
            results[key] = {"status": "failed", "detail": press["errors"][key]}
        elif outcome == "disabled":
            results[key] = {"status": "disabled", "detail": "The widget is disabled on the page."}
        elif drawn is False:
            results[key] = {"status": "not_shown", "detail": "The page did not draw this widget."}
        elif value_held(key, value):
            results[key] = {"status": "set" if outcome == "set" else "unverified"}
            if (shown := shown_as(key, value)) is not None:
                results[key]["shows"] = shown  # a row index Inspect shows as its file name
            if outcome != "set":
                results[key]["detail"] = "Set, but its on_change could not run on this Streamlit version."
        else:
            results[key] = {
                "status": "rejected",
                "value": st.session_state.get(key),
                "detail": "Not one of the widget's options (or outside its range): the page reset it, "
                "and its previous value is back.",
            }
    press["results"] = results
    press["step"] = "callbacks"


def _start_press_settings(session: Any, press: dict[str, Any]) -> None:
    """Remember the saved settings as a press starts, to list what its page saves (see below)."""
    import time

    st.session_state[_PRESS_SETTINGS_KEY] = {
        "id": press["id"],
        "page": press["page"],
        "before": session.current_params(),
        "since": time.time(),
    }


def _settle_press_settings(session: Any) -> dict[str, list[str]] | None:
    """List the settings the page saved while Claude drove it (a widget's on_change, a button),
    with Undo, once its press is finished; None while it is still going."""
    record = st.session_state.get(_PRESS_SETTINGS_KEY)
    if record is None or (st.session_state.get(_PRESS_KEY) or {}).get("id") == record["id"]:
        return None
    del st.session_state[_PRESS_SETTINGS_KEY]
    from .params import DEFAULT_PARAMS
    from .stage_jobs import PAGE_NAMES

    outcome = session.record_page_changes(
        record["before"],
        stages={e["Parameter"]: e["Stage"] for e in DEFAULT_PARAMS},
        reason=f"Saved by the {PAGE_NAMES.get(record['page'], record['page'])} page while Claude used it.",
        since=record["since"],
    )
    if outcome["needs_approval"]:
        # Put back in the CSV: the page must not act on them from its params mirror meanwhile.
        reload_params_from_csv()
    session.add_press_settings(record["id"], outcome)
    return outcome


def _publish_page_widgets(session: Any) -> None:
    """Tell Claude which keyed widgets this run drew on the current page, and their values."""
    from .widget_catalog import page_widgets
    from .widget_driver import drawn_this_run

    page = get_state("current_page", "home")
    catalog = [w for w in page_widgets() if w.page == page]
    if not catalog:
        return
    values = {
        key: st.session_state[key]
        for key in list(st.session_state.keys())
        if isinstance(key, str) and any(w.matches(key) for w in catalog) and drawn_this_run(key) is not False
    }
    session.set_page_widgets(page, values)


def apply_assistant_preview_scene(scene_opts: list[str]) -> None:
    """Select the scene Claude asked Load Preview to show, before the scene selectbox renders.

    ``scene_opts`` are that selectbox's options, or empty for a single-scene file (no selectbox).
    """
    press = st.session_state.get(_PRESS_KEY)
    if not press or press["key"] != "load_preview_btn" or press.get("scene") is None:
        return
    scene = int(press["scene"])
    if scene < len(scene_opts):
        st.session_state["preview_scene"] = scene_opts[scene]
    elif scene != 0 or scene_opts:
        del st.session_state[_PRESS_KEY]
        count = len(scene_opts) or 1
        _report_press(press, "failed", f"Scene {scene} does not exist: this file has {count} (0 to {count - 1}).")


def finish_assistant_press() -> None:
    """Report a press whose button this run never drew, and tell Claude this BFS tab finished
    drawing its page (call after the page renders)."""
    try:
        router = current_router()
    except Exception:  # noqa: BLE001 - the assistant must never take the app down
        router = None
    if router is not None:
        router.session.mark_tab_drawn(int(st.session_state.get("_assistant_params_revision", 0)))
        _publish_page_widgets(router.session)
    press = st.session_state.get(_PRESS_KEY)
    if press and press.get("step") in ("open", "check"):
        # Claude's widget values take one more run: set them on the open page, or check what held.
        if press["step"] == "open":
            press["step"] = "set"
        else:
            _check_widget_press(press)
        st.rerun()
    press = st.session_state.pop(_PRESS_KEY, None)
    if press and press.get("step") == "done":
        failed = {k: r for k, r in press["results"].items() if r["status"] not in ("set", "unverified")}
        settings = _settle_press_settings(router.session) if router is not None else None
        detail = "; ".join(f"{k}: {r['status']}" for k, r in failed.items())
        _report_press(press, "failed" if failed else "set", detail, settings=settings)
    elif press:
        when = (
            f"it is drawn when {press['hint']}."
            if press.get("hint")
            else "it needs its section to be open (for example a file loaded, a channel selected, the matching "
            "input mode, or crop enabled)."
        )
        _report_press(press, "not_shown", f"The {press['page']} page did not draw this button: {when}")
    if router is not None:
        _settle_press_settings(router.session)


def _reset_for_new_input(before: dict[str, str], params: dict[str, str]) -> None:
    """A new input invalidates Load Data's cached metadata, previews and channel picks, as typing a path there does."""
    changed = {k for k in _INPUT_KEYS if str(params.get(k, "")) != before.get(k, "")}
    if not changed:
        return
    from .pages.load_data import _load_file_list_csv_into_state, clear_dataset_state, clear_file_caches

    clear_file_caches()
    clear_dataset_state()
    file_list = str(params.get("file_list_csv", ""))
    if params.get("input_mode") == "CSV File of Paths" and file_list and "file_list_csv" in changed:
        _load_file_list_csv_into_state(Path(file_list), show_feedback=True)


def _signature(session: Any) -> tuple[int, int, int, int, bool]:
    """What the parts of a page outside the timed fragments depend on."""
    snapshot = session.snapshot()
    finished = sum(1 for r in snapshot["requests"] if r["status"] in ("answered", "failed"))
    applied = len(session.applied_changes())
    return (finished, len(snapshot["proposals"]), applied, snapshot["params_revision"], session.busy())


def _rerun_if_changed(session: Any, seen: tuple[int, int, int, int, bool], *, follow_navigation: bool) -> None:
    """Rerun the app when something outside the fragment changed.

    Only a BFS tab follows a page change: the Claude window never consumes it, so reacting to it
    there would rerun the window forever.
    """
    if (follow_navigation and session.snapshot()["navigation"]) or _signature(session) != seen:
        st.rerun(scope="app")


# ------------------------------------------------------------------ callbacks
def _send(router: Any) -> None:
    """Send button callback: runs before the rerun, so the prompt box can be cleared."""
    text = str(st.session_state.get(_PROMPT_KEY, "")).strip()
    if _submit(router, text):
        st.session_state[_PROMPT_KEY] = ""


def _submit(router: Any, text: str) -> bool:
    try:
        router.submit(text, model=router.session.model, effort=router.session.effort, run_mode=router.session.run_mode)
    except ValueError as exc:
        st.session_state[_FEEDBACK_KEY] = ("error", str(exc))
        return False
    st.session_state.pop(_FEEDBACK_KEY, None)
    return True


def _use_example(text: str) -> None:
    st.session_state[_PROMPT_KEY] = text


def _save_choices(router: Any) -> None:
    router.session.set_choices(
        model=st.session_state.get("assistant_model") or None, effort=st.session_state.get("assistant_effort") or None
    )


def _save_run_mode(router: Any) -> None:
    router.session.set_run_mode(st.session_state.get(_RUN_MODE_KEY) or "app")


def _check_sign_in(router: Any) -> None:
    try:
        outcome = router.verify(model=router.session.model)
    except ValueError as exc:
        outcome = {"ok": False, "message": str(exc)}
    st.session_state[_FEEDBACK_KEY] = ("success" if outcome["ok"] else "error", outcome["message"])


# ------------------------------------------------------------------ conversation
def _request_badge(status: str) -> tuple[str, BadgeKind]:
    """Badge text and kind for a request's status."""
    return _REQUEST_BADGES.get(status, (status.capitalize(), "neutral"))


def _job_badge(status: str) -> tuple[str, BadgeKind]:
    """Badge text and kind for a background job's status."""
    return _JOB_BADGES.get(status, (status.capitalize(), "neutral"))


def _model_label(request: dict[str, Any]) -> str:
    """The model that ran, by name, with the alias that was asked for: "Sonnet 5.5 (sonnet)"."""
    from bfs2.ui.assistant.router import model_display_name

    resolved = (request.get("summary") or {}).get("model")
    alias = request.get("model")
    if not resolved:
        return alias or "default model"
    name = model_display_name(resolved)
    return f"{name} ({alias})" if alias else name


def last_run_model(requests: list[dict[str, Any]], alias: str | None) -> str | None:
    """The name of the model the latest run with this alias (None: the CLI default) resolved to."""
    from bfs2.ui.assistant.router import model_display_name

    for request in reversed(requests):
        resolved = (request.get("summary") or {}).get("model")
        if resolved and (request.get("model") or None) == (alias or None):
            return model_display_name(resolved)
    return None


def _meta_line(request: dict[str, Any]) -> str:
    summary = request.get("summary") or {}
    parts = [
        _model_label(request),
        f"{summary.get('effort') or request.get('effort') or 'default'} effort",
    ]
    if request.get("run_mode") in RUN_MODE_LABELS:
        parts.append(RUN_MODE_LABELS[request["run_mode"]].lower())
    if summary.get("duration_ms"):
        parts.append(f"{summary['duration_ms'] / 1000:.0f} s")
    if summary.get("num_turns"):
        parts.append(f"{summary['num_turns']} turns")
    if summary.get("total_cost_usd"):
        parts.append(f"USD {summary['total_cost_usd']:.2f} reported cost")
    return ", ".join(parts)


def _render_request(request: dict[str, Any]) -> None:
    with st.chat_message("user"):
        st.markdown(request["text"])
    with st.chat_message("assistant"):
        notes = request.get("notes") or []
        badge_text, badge_kind = _request_badge(request["status"])
        if request["status"] in ("queued", "routing"):
            with st.container(horizontal=True, vertical_alignment="center"):
                status_badge(badge_text, badge_kind)
                st.markdown("**Claude is working...**" if request["status"] == "routing" else "*Waiting for Claude...*")
            for note in notes[-6:]:
                st.caption(note)
            return
        if request["status"] == "answered":
            st.markdown(request["answer"] or "")
        else:
            st.error(request.get("error") or "Claude could not answer.")
        _render_reply_figures(request)
        _render_grounding(request)
        if notes:
            with st.expander(f"Steps ({len(notes)})", icon=":material/format_list_bulleted:"):
                for note in notes:
                    st.caption(note)
        with st.container(horizontal=True, vertical_alignment="center"):
            status_badge(badge_text, badge_kind)
            st.caption(_meta_line(request))
        _render_reply_memory(request)


def _render_reply_figures(request: dict[str, Any]) -> None:
    """The figures Claude's tools showed it while answering (``AssistantSession.attach_figure``)."""
    figures = request.get("figures") or []
    if not figures:
        return
    try:
        router = current_router()
    except Exception:  # noqa: BLE001 - the assistant must never take a page down
        return
    if router is None:
        return
    for figure in figures:
        path = router.session.figure_path(figure)
        if path.is_file():
            st.image(str(path), caption=figure.get("caption") or None)
        else:
            st.caption(":material/hide_image: A figure shown here is no longer on disk.")


#: Ungrounded numbers listed under a reply; the rest are counted.
_UNGROUNDED_SHOWN = 8


def _render_grounding(request: dict[str, Any]) -> None:
    """A warning under a reply quoting numbers that no tool returned (``AssistantSession.record_grounding``)."""
    ungrounded = [str(n) for n in (request.get("grounding") or {}).get("ungrounded") or []]
    if not ungrounded:
        return
    shown = ", ".join(ungrounded[:_UNGROUNDED_SHOWN])
    more = f" and {len(ungrounded) - _UNGROUNDED_SHOWN} more" if len(ungrounded) > _UNGROUNDED_SHOWN else ""
    with st.container(horizontal=True, vertical_alignment="center"):
        status_badge("Check these numbers", "warning")
        st.caption(f"Not found in any tool result: {shown}{more}. Ask Claude where they come from.")


def _render_conversation(router: Any, *, limit: int, always_poll: bool, follow_navigation: bool) -> None:
    session = router.session
    seen = _signature(session)

    def body() -> None:
        if follow_navigation:
            # Only a BFS tab takes Claude's pages; the Claude window polling says nothing about one.
            session.mark_tab_polled()
        for request in session.snapshot()["requests"][-limit:]:
            _render_request(request)
        _rerun_if_changed(session, seen, follow_navigation=follow_navigation)

    st.fragment(run_every=2 if always_poll or seen[-1] else None)(body)()


# ------------------------------------------------------------------ proposals and changes
def _render_proposals(router: Any) -> None:
    proposals = router.session.pending_proposals()
    if not proposals:
        return
    from bfs2.ui.assistant.tools import PARAM_STAGE_PAGES

    with st.container(horizontal=True, vertical_alignment="center"):
        status_badge("Waiting for you", "warning")
        st.markdown(f"**Claude proposes {len(proposals)} change(s).** Nothing is saved until you apply it.")
    frame = pd.DataFrame(
        [
            {
                "Apply": True,
                "Parameter": p.name,
                "Page": PARAM_STAGE_PAGES.get(p.stage, p.stage),
                "Current": p.current,
                "Proposed": p.value,
                "Why": p.reason,
                "Evidence": p.evidence,
                "id": p.id,
            }
            for p in proposals
        ]
    )
    edited = st.data_editor(
        frame,
        key=f"assistant_proposals_{'_'.join(p.id for p in proposals)}",
        hide_index=True,
        width="stretch",
        column_config={"id": None, "Apply": st.column_config.CheckboxColumn("Apply", width="small")},
        disabled=["Parameter", "Page", "Current", "Proposed", "Why", "Evidence"],
    )
    chosen = [str(i) for i in edited.loc[edited["Apply"], "id"]]
    apply_col, reject_col, _ = st.columns([1, 1, 3])
    if apply_col.button(
        f"Apply {len(chosen)} selected",
        type="primary",
        icon=":material/check:",
        disabled=not chosen,
        key="assistant_apply",
        width="stretch",
    ):
        apply_proposals(router, chosen)
        st.rerun()
    if reject_col.button(
        "Reject selected", icon=":material/close:", disabled=not chosen, key="assistant_reject", width="stretch"
    ):
        router.session.take_proposals(chosen, "rejected")
        st.rerun()


def apply_proposals(router: Any, ids: list[str]) -> dict[str, str]:
    """Save the chosen proposals to the params CSV and reload every page's widgets from it."""
    wanted = set(ids)
    chosen = [p for p in router.session.pending_proposals() if p.id in wanted]
    updates = {p.name: p.value for p in chosen}
    if not updates:
        return updates
    before = {k: str(st.session_state.get("params", {}).get(k, "")) for k in _INPUT_KEYS}
    previous = router.session.current_params()
    target = Path(router.session.params_csv)
    # The router's CSV is the one the BFS tab runs with. This tab may have another cached (the
    # Claude window opens on the project's default CSV), and then must not write there.
    same_csv = target.resolve() == Path(get_cached_params_csv_path()).resolve()
    # Save first: if the write fails (the CSV open in Excel), the proposals stay pending, unlogged.
    if same_csv:
        batch_update_params(updates, save=True, backup=True)
    else:
        update_params_in_csv(target, updates, backup=True)
    router.session.take_proposals([p.id for p in chosen], "applied", previous=previous)
    if same_csv:
        if not is_claude_window():
            # This tab reloads now; do not reload it again for its own write.
            st.session_state["_assistant_params_revision"] = router.session.params_revision
        _reset_for_new_input(before, reload_params_from_csv())
    logger.info("Applied %d Claude proposal(s): %s", len(updates), ", ".join(updates))
    return updates


def _stages_for_page(page: str) -> set[str]:
    from bfs2.ui.assistant.tools import PARAM_STAGE_PAGES

    return {stage for stage, owner in PARAM_STAGE_PAGES.items() if owner == page}


def _render_changes_table(router: Any, changes: list[dict[str, Any]], *, key: str, show_page: bool) -> None:
    from bfs2.ui.assistant.tools import PARAM_STAGE_PAGES

    rows = []
    for change in changes:
        row = {
            "Undo": False,
            "Setting": change["name"],
            "Before": change["old"] or "(empty)",
            "Now": change["new"] or "(empty)",
            "Why": change["reason"],
            "Evidence": change["evidence"],
            "When": datetime.fromtimestamp(change["at"]).strftime("%H:%M"),
            "id": change["id"],
        }
        if show_page:
            row["Page"] = PARAM_STAGE_PAGES.get(change["stage"], change["stage"])
        rows.append(row)
    edited = st.data_editor(
        pd.DataFrame(rows),
        key=f"{key}_{'_'.join(c['id'] for c in changes)}",
        hide_index=True,
        width="stretch",
        column_config={"id": None, "Undo": st.column_config.CheckboxColumn("Undo", width="small")},
        disabled=[c for c in rows[0] if c != "Undo"],
    )
    chosen = [str(i) for i in edited.loc[edited["Undo"], "id"]]
    undo_col, keep_col, _ = st.columns([1, 1, 3])
    if undo_col.button(
        f"Undo {len(chosen)} selected",
        type="primary",
        icon=":material/undo:",
        disabled=not chosen,
        key=f"{key}_undo",
        width="stretch",
    ):
        restored, skipped = router.session.undo_changes(chosen)
        message = f"Restored {len(restored)} setting(s)."
        if skipped:
            message += f" Left {', '.join(skipped)} alone: changed again since Claude set it."
        st.session_state[_FEEDBACK_KEY] = ("success", message)
        st.rerun()
    if keep_col.button("Keep, hide these", icon=":material/check:", key=f"{key}_keep", width="stretch"):
        router.session.dismiss_changes([c["id"] for c in changes])
        st.rerun()


def render_page_changes(page: str) -> None:
    """Banner at the top of a page listing the settings Claude changed there, with Undo."""
    stages = _stages_for_page(page)
    if not stages:
        return
    try:
        router = current_router()
    except Exception:  # noqa: BLE001
        return
    if router is None:
        return
    changes = router.session.applied_changes(stages=stages)
    if not changes:
        _feedback()
        return
    with st.container(border=True):
        st.markdown(
            f"**Claude changed {len(changes)} setting(s) on this page.** The widgets below show the new values."
        )
        _render_changes_table(router, changes, key=f"page_changes_{page}", show_page=False)
        _feedback()


def _render_jobs(router: Any, project_root: Path) -> None:
    from .background_jobs import get_job

    jobs = [(stage, label, get_job(stage, project_root)) for stage, label in _JOB_LABELS.items()]
    jobs = [(stage, label, job) for stage, label, job in jobs if job is not None]
    if not jobs:
        return
    section("Claude's jobs")
    for stage, label, job in jobs:
        with st.container(horizontal=True, vertical_alignment="center"):
            status_badge(*_job_badge(job.status))
            st.markdown(f"**{label}**")
        render_job_panel(stage, project_root, label=label, stoppable=stage != "assistant_autotune")
        if job.is_active and stage != "assistant_autotune":
            if st.button("Stop Processing", key=f"stop_{stage}", icon=":material/stop:"):
                router.tools.stop(stage)
                st.rerun()
        if not job.is_active and job.result.get("log"):
            st.caption(f"Output: {job.result.get('output_dir', '')}, log: {job.result['log']}")


# ------------------------------------------------------------------ controls
def _render_controls(router: Any, info: dict[str, Any], *, prompt_box: bool) -> None:
    session = router.session
    models = ["", *info["model_choices"]]
    efforts = ["", *info["effort_choices"]]
    # The session holds the choices (another tab, a reload or a restart may have changed them; the
    # pickers' on_change saves to it first). Seeded only once, the model and effort pickers kept the
    # "CLI default" of the default folder's session when the window then opened the project in the
    # same browser session, whose widget state survives a reload.
    st.session_state["assistant_model"] = session.model if session.model in models else ""
    st.session_state["assistant_effort"] = session.effort if session.effort in efforts else ""
    st.session_state[_RUN_MODE_KEY] = session.run_mode
    # Only a label change: the keyed selectbox keeps its value when its label changes.
    last_run = last_run_model(session.snapshot()["requests"], st.session_state["assistant_model"])
    can_run = info["cli_found"] and info["available"]
    cols = st.columns([3, 3, 3, 2, 2, 2] if prompt_box else [2, 2, 2, 1, 1], vertical_alignment="bottom")
    cols[0].selectbox(
        f"Model (last run: {last_run})" if last_run else "Model",
        models,
        key="assistant_model",
        format_func=lambda m: m or "CLI default",
        on_change=_save_choices,
        args=(router,),
    )
    cols[1].selectbox(
        "Effort",
        efforts,
        key="assistant_effort",
        format_func=lambda e: e or "CLI default",
        on_change=_save_choices,
        args=(router,),
    )
    cols[2].selectbox(
        "Runs",
        list(RUN_MODE_LABELS),
        key=_RUN_MODE_KEY,
        format_func=RUN_MODE_LABELS.__getitem__,
        on_change=_save_run_mode,
        args=(router,),
        help=(
            "Drive the app: Claude runs stages and the pipeline by pressing their buttons on the pages, so you "
            "watch each run. Run in the background: Claude may also start its own runs, shown in the sidebar. They "
            "write into this project, and the app marks each stage done; only a separate trial you ask for goes to "
            "assistant_trials/."
        ),
    )
    rest = cols[3:]
    if prompt_box:
        rest[0].button(
            "Send",
            type="primary",
            icon=":material/send:",
            key="assistant_send",
            width="stretch",
            disabled=not can_run,
            shortcut="Ctrl+Enter",
            on_click=_send,
            args=(router,),
        )
        rest = rest[1:]
    if session.busy():
        if rest[0].button(
            "Stop",
            key="assistant_stop",
            icon=":material/stop:",
            width="stretch",
            help="Stop Claude's reply; its background jobs keep running.",
        ):
            router.cancel()
    else:
        rest[0].button(
            "Check sign-in",
            key="assistant_check",
            width="stretch",
            disabled=not can_run,
            on_click=_check_sign_in,
            args=(router,),
        )
    if rest[1].button(
        "New chat",
        key="assistant_new",
        icon=":material/add_comment:",
        width="stretch",
        help="Start a new conversation; Claude forgets the previous messages.",
    ):
        session.new_conversation()
        st.toast("Claude will start a new conversation with your next message.")
    # The session is the source of truth (another tab may have changed it); the widget only writes on a click.
    st.session_state["assistant_auto_apply"] = session.auto_apply
    st.toggle(
        "Apply Claude's settings as it goes",
        key="assistant_auto_apply",
        on_change=lambda: session.set_auto_apply(bool(st.session_state["assistant_auto_apply"])),
        help="On: each change is saved at once and listed on its page with Undo. Off: changes wait for you to apply them.",
    )


def _feedback() -> None:
    feedback = st.session_state.pop(_FEEDBACK_KEY, None)
    if feedback:
        (st.success if feedback[0] == "success" else st.error)(feedback[1])


def _open_router() -> Any:
    try:
        return current_router()
    except Exception as exc:  # noqa: BLE001 - the assistant must never take a page down
        logger.exception("Could not open the Claude assistant for this project")
        st.error(f"The Claude assistant could not start for this project: {exc}")
        return None


# ------------------------------------------------------------------ Home
def render_assistant_panel() -> None:
    """Home: launch the Claude window, pick model and effort, and a compact chat (latest exchange)."""
    inject_assistant_css()
    with st.container(border=True):
        title_col, launch_col = st.columns([3, 1], vertical_alignment="center")
        with title_col:
            section("Ask Claude to set up your analysis")
        project_root = get_state("project_root", "")
        router = _open_router()
        if router is None:
            if not project_root:
                st.info("Choose a project folder in the sidebar, then describe your data and what you want to measure.")
            return
        launch_col.link_button(
            "Open Claude window",
            claude_window_url(str(router.session.project_root)),
            type="primary",
            icon=":material/open_in_new:",
            width="stretch",
            help="Opens the full conversation in a new tab. Put it beside this one to watch Claude change the pages.",
        )
        info = router.describe()
        st.caption(
            f"{info['hint']} Claude inspects your data, sets and tests settings on a small subset, and can run "
            "the pipeline. Each setting it changes is listed on its page with Undo; its figures come from BFS2's tools."
        )
        from bfs2.ui.assistant.project import is_default_project_root

        if is_default_project_root(router.session.project_root):
            st.caption(
                "No project folder is chosen yet. Tell Claude where your images are: before it runs anything it "
                "creates a project folder next to them (or where you say) and opens it here."
            )
        requests = router.session.snapshot()["requests"]
        if len(requests) > 1:
            st.caption(f"Latest of {len(requests)} messages; the Claude window shows the whole conversation.")
        with chat_pane("home"):
            _render_conversation(router, limit=1, always_poll=False, follow_navigation=True)
        _render_proposals(router)
        _render_jobs(router, Path(router.session.project_root))
        st.caption("Examples:")
        # Wraps onto a second row: seven equal columns squeeze the longer labels onto three lines.
        with st.container(horizontal=True):
            for label, text in EXAMPLE_PROMPTS:
                st.button(label, key=f"assistant_example_{label}", on_click=_use_example, args=(text,))
        st.text_area(
            "Message to Claude",
            key=_PROMPT_KEY,
            height=100,
            placeholder="Describe your images and what you want to measure, or ask about a setting.",
        )
        _render_controls(router, info, prompt_box=True)
        _feedback()


# ------------------------------------------------------------------ recipes
_RECIPE_KEY = "assistant_recipe_choice"


def _approver() -> str:
    """Who approved a recipe: the user name only. The host name used to be added, and exports shipped it."""
    import getpass

    return getpass.getuser()


def _render_recipes() -> None:
    """Recipes Claude saved: the user validates a candidate here (Claude cannot) or retires one."""
    from bfs2.recipes import MemoryStore, RecipeRefused, describe_fingerprint, env_changes

    store = MemoryStore()
    try:
        recipes = [r for r in store.recipes() if r.get("status") != "retired"]
        runs = store.runs()
    except OSError as exc:
        st.caption(f"Recipes: the store at {store.root} cannot be read ({exc}).")
        return
    to_review = sum(1 for r in recipes if r.get("status") == "candidate")
    label = f"Recipes ({len(recipes)}" + (f", {to_review} to review)" if to_review else ")")
    with advanced_expander(label, expanded=bool(to_review)):
        st.caption(
            f"Settings saved from successful runs, which Claude reuses for the same kind of data in later sessions. "
            f"Claude saves candidates; only you can validate one. Store: {store.root} "
            "(set BFS_MEMORY_DIR to share it between workstations)."
        )
        if not recipes:
            st.info("No recipes yet. After a successful trial, ask Claude to save its settings as a recipe.")
            return
        rows = []
        for recipe in recipes:
            stats = store.validation(recipe, runs)
            rows.append(
                {
                    "Recipe": recipe["recipe_id"],
                    "Status": recipe.get("status"),
                    "Data": describe_fingerprint(recipe.get("fingerprint") or {}),
                    "Runs ok": stats["n_runs_ok"],
                    "Runs failed": stats["n_runs_failed"] + stats["n_runs_qc_fail"],
                    "Last ok": stats["last_ok"] or "",
                    "Environment since": "; ".join(env_changes(stats["last_ok_env"] or {})) or "unchanged",
                    "Notes": recipe.get("notes", ""),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        ids = [r["recipe_id"] for r in recipes]
        if st.session_state.get(_RECIPE_KEY) not in ids:
            st.session_state[_RECIPE_KEY] = ids[0]
        choice = st.selectbox("Recipe", ids, key=_RECIPE_KEY)
        chosen = next(r for r in recipes if r["recipe_id"] == choice)
        validate_col, retire_col, _ = st.columns([1, 1, 3])
        if validate_col.button(
            "Validate",
            type="primary",
            key="assistant_recipe_validate",
            disabled=chosen.get("status") != "candidate",
            width="stretch",
            help="Claude then reuses it for matching data without re-optimizing. BFS2 first checks that its run "
            "finished with every stage succeeding and still passes the QC thresholds in config.json.",
        ):
            try:
                store.promote(choice, approved_by=_approver())
                st.session_state[_FEEDBACK_KEY] = ("success", f"{choice} is validated.")
            except (RecipeRefused, OSError, ValueError) as exc:
                st.session_state[_FEEDBACK_KEY] = ("error", f"{choice} was not validated: {exc}")
            st.rerun()
        if retire_col.button(
            "Retire", key="assistant_recipe_retire", width="stretch", help="Claude stops offering it; the file stays."
        ):
            try:
                store.retire(choice)
                st.session_state[_FEEDBACK_KEY] = ("success", f"{choice} is retired.")
            except (OSError, ValueError) as exc:
                st.session_state[_FEEDBACK_KEY] = ("error", f"{choice} was not retired: {exc}")
            st.rerun()


# ------------------------------------------------------------------ notes
_SCOPE_LABELS = {"project": "this project", "all_projects": "all projects"}
_EXPORT_KEY = "_assistant_memory_export"


def memory_lines(request: dict[str, Any], live_ids: set[str]) -> list[tuple[str, str | None]]:
    """What a reply saved to or removed from Claude's notes, one line each, with the id of a saved note
    that still exists (it gets a Forget button) or None."""
    memory = request.get("memory") or {}
    lines: list[tuple[str, str | None]] = []
    for note in memory.get("saved", []):
        scope = _SCOPE_LABELS.get(note["scope"], note["scope"])
        if note["note_id"] in live_ids:
            lines.append((f"Saved to memory ({scope}): {note['text']}", note["note_id"]))
        else:
            lines.append((f"Saved to memory ({scope}), since deleted: {note['text']}", None))
    for note in memory.get("removed", []):
        lines.append((f"Removed from memory ({_SCOPE_LABELS.get(note['scope'], note['scope'])}): {note['text']}", None))
    return lines


def _forget_note(project_root: Path, note_id: str) -> None:
    from bfs2.ui.assistant.notes import remove_note

    with contextlib.suppress(ValueError):  # already deleted, in another tab or by Claude
        remove_note(project_root, note_id)


def _save_reply_feedback(session: Any, request_id: str, key: str) -> None:
    value = st.session_state.get(key)
    session.set_feedback(request_id, None if value is None else ("up" if value == 1 else "down"))


def _render_reply_memory(request: dict[str, Any]) -> None:
    """Under a finished reply: the notes it saved or removed (with Forget), and thumbs up or down.

    A thumbs-down makes Claude's next message record what went wrong (``notes.learning_nudge``).
    """
    try:
        router = current_router()
    except Exception:  # noqa: BLE001 - the assistant must never take a page down
        return
    if router is None:
        return
    from bfs2.ui.assistant.notes import list_notes

    project_root = Path(router.session.project_root)
    if request.get("memory"):
        try:
            live = {n.note_id for n in list_notes(project_root)}
        except OSError:
            live = set()
        for text, note_id in memory_lines(request, live):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption(f":material/bookmark: {text}")
                if note_id:
                    st.button(
                        "Forget",
                        key=f"assistant_forget_{request['id']}_{note_id}",
                        type="tertiary",
                        on_click=_forget_note,
                        args=(project_root, note_id),
                        help="Delete this note; Claude stops following it from the next message.",
                    )
    if request["status"] != "answered":
        return
    key = f"assistant_reply_feedback_{request['id']}"
    verdict = request.get("feedback")
    st.feedback(
        "thumbs",
        key=key,
        default={"up": 1, "down": 0}.get(verdict) if verdict else None,
        on_change=_save_reply_feedback,
        args=(router.session, request["id"], key),
    )
    if verdict == "down":
        st.caption("Say what was wrong in your next message: Claude fixes it and saves the lesson as a note.")


def _render_memory_transfer() -> None:
    """Where the memory that is not tied to a project lives, and moving it to another workstation."""
    from bfs2.recipes import MEMORY_ENV, memory_root
    from bfs2.ui.assistant.memory_bundle import export_bytes

    st.markdown("**Move to another workstation**")
    st.caption(
        f"Notes for all projects, recipes, run logs and known-bad settings are kept in {memory_root()}. Export them "
        f"here and merge the file on the new workstation, or point {MEMORY_ENV} at a synced folder or network share "
        "on every workstation to share one memory automatically. This project's notes are in the project folder and "
        "move with it."
    )
    export_col, download_col = st.columns(2, vertical_alignment="bottom")
    if export_col.button("Export memory", key="assistant_memory_export", icon=":material/archive:", width="stretch"):
        try:
            st.session_state[_EXPORT_KEY] = export_bytes()
        except OSError as exc:
            st.session_state[_FEEDBACK_KEY] = ("error", f"The memory could not be exported: {exc}")
    if st.session_state.get(_EXPORT_KEY):
        download_col.download_button(
            "Download memory export",
            data=st.session_state[_EXPORT_KEY],
            file_name=f"bfs_memory_{datetime.now():%Y%m%d}.zip",
            mime="application/zip",
            key="assistant_memory_download",
            width="stretch",
        )
    upload = st.file_uploader("Merge a memory export", type=["zip"], key="assistant_memory_upload")
    if st.button("Merge into this workstation's memory", key="assistant_memory_merge", icon=":material/merge:"):
        st.session_state[_FEEDBACK_KEY] = merge_memory_upload(None if upload is None else upload.getvalue())
        st.rerun()


def merge_memory_upload(data: bytes | None) -> tuple[str, str]:
    """Merge an uploaded memory export; the feedback to show (kind, message)."""
    from bfs2.ui.assistant.memory_bundle import import_memory

    if data is None:
        return ("error", "Choose a memory export (.zip) first.")
    try:
        return ("success", import_memory(io.BytesIO(data)).summary())
    except (OSError, ValueError) as exc:
        return ("error", f"Nothing was merged: {exc}")


def _render_notes(project_root: Path) -> None:
    """What Claude remembers between sessions: the user reads, adds and deletes notes here."""
    from bfs2.ui.assistant.notes import SCOPES, add_note, list_notes, notes_path, remove_note

    try:
        notes = list_notes(project_root)
    except OSError as exc:
        st.caption(f"Notes: cannot be read ({exc}).")
        return
    with advanced_expander(f"Notes Claude keeps ({len(notes)})"):
        st.caption(
            "Claude reads these with every message, so you do not re-explain things in a new session. It saves one "
            "when you correct it, answer its question or explain how you work, and each reply shows what it saved; "
            "add or delete them here. This project's notes: "
            f"{notes_path(project_root, 'project')}; notes for all projects: {notes_path(project_root, 'all_projects')}."
        )
        if notes:
            rows = [
                {"Id": n.note_id, "Note": n.text, "Applies to": n.scope.replace("_", " "), "Saved": n.created}
                for n in notes
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            doomed = st.multiselect("Delete notes", [n.note_id for n in notes], key="assistant_notes_delete")
            # Never disabled on the widget's value: a browser commits the value on the same click, so
            # the button would still read "disabled" and swallow it. Empty input is answered instead.
            if st.button("Delete selected", key="assistant_notes_delete_btn"):
                if not doomed:
                    st.session_state[_FEEDBACK_KEY] = ("error", "Pick the notes to delete first.")
                for note_id in doomed:
                    with contextlib.suppress(ValueError):
                        remove_note(project_root, note_id)
                st.session_state.pop("assistant_notes_delete", None)
                st.rerun()
        text_col, scope_col = st.columns([4, 1], vertical_alignment="bottom")
        text = text_col.text_input("New note", key="assistant_note_text")
        scope = scope_col.selectbox(
            "Applies to", SCOPES, key="assistant_note_scope", format_func=lambda s: s.replace("_", " ")
        )
        if st.button("Add note", key="assistant_note_add"):
            try:
                add_note(project_root, text, scope, by="user")
                st.session_state[_FEEDBACK_KEY] = ("success", "Note saved.")
            except (OSError, ValueError) as exc:
                st.session_state[_FEEDBACK_KEY] = ("error", f"The note was not saved: {exc}")
            st.session_state.pop("assistant_note_text", None)
            st.rerun()
        _render_memory_transfer()


# ------------------------------------------------------------------ problem report
def _render_problem_report(router: Any) -> None:
    """Bundle what Claude did into one zip the user hands to whoever fixes BFS2."""
    from bfs2.ui.assistant.report import build_problem_report

    with advanced_expander("Report a problem"):
        st.caption(
            "Describe what went wrong. BFS2 writes one zip with your description, this conversation, every setting "
            "Claude changed, its notes, the parameters file, recent app logs and Claude Code's transcripts. It stays "
            "in this project folder; nothing is sent anywhere."
        )
        st.text_area("What went wrong?", key="assistant_problem_text", height=100)
        if st.button("Create report", key="assistant_problem_create"):
            try:
                path = build_problem_report(router.session, str(st.session_state.get("assistant_problem_text", "")))
                st.session_state[_REPORT_KEY] = str(path)
            except OSError as exc:
                st.session_state[_FEEDBACK_KEY] = ("error", f"The report could not be written: {exc}")
        report = st.session_state.get(_REPORT_KEY)
        if report and Path(report).is_file():
            st.success("Report written. Give this path to whoever fixes BFS2 (or paste it to Claude Code):")
            st.code(report, language="text")
            st.download_button(
                "Download report",
                data=Path(report).read_bytes(),
                file_name=Path(report).name,
                mime="application/zip",
                key="assistant_problem_download",
            )


# ------------------------------------------------------------------ Claude window
def open_claude_window_project() -> None:
    """Point the Claude window's session at the project named in its URL."""
    project = st.query_params.get("project")
    # Claude set the project folder after this window opened (bfs_set_project): follow it.
    from .assistant_sync import assistant_moved_project

    # A window opened without ?project (a typed URL) is on its session's folder: it follows a move too,
    # or its next message would start a second conversation on the folder Claude left.
    if moved := assistant_moved_project(project or str(get_state("project_root", "") or "")):
        st.query_params["project"] = project = moved
    if project and Path(project).is_dir():
        st.session_state["project_root"] = project
        st.session_state["_project_root_restored"] = True


def render_claude_window() -> None:
    """The Claude tab: the whole conversation, every change with Undo, Claude's jobs, and a pinned prompt."""
    project_root = get_state("project_root", "")
    inject_assistant_css()
    with reading_column():
        header = st.container()
        router = _open_router()
        if router is None:
            with header:
                page_header("Claude for BFS2")
            if not project_root:
                st.info("Open this window from the Home page of a BFS2 project.")
            return
        info = router.describe()
        with header:
            page_header("Claude for BFS2", subtitle=f"Project: {project_root}. {info['hint']}")
        # The Data Viewer's "Ask Claude" questions also reach a Claude window open on its own.
        st.fragment(run_every=2)(lambda: deliver_viewer_questions(router))()
        if not router.session.snapshot()["requests"]:
            st.caption("No messages yet. Describe your images below and Claude's reply appears here.")
        with chat_pane("window"):
            _render_conversation(router, limit=30, always_poll=True, follow_navigation=False)
        _render_proposals(router)
        st.text_area(
            "Message to Claude",
            key=_PROMPT_KEY,
            height=120,
            placeholder="Describe your images and what you want to measure, or ask about a setting.",
        )
        _render_controls(router, info, prompt_box=True)
        _feedback()
        _render_jobs(router, Path(router.session.project_root))
        changes = router.session.applied_changes()
        if changes:
            with advanced_expander(f"Settings Claude changed ({len(changes)})"):
                _render_changes_table(router, changes, key="window_changes", show_page=True)
        _render_recipes()
        _render_notes(Path(project_root))
        _render_problem_report(router)


# ------------------------------------------------------------------ Data Viewer questions
def deliver_viewer_questions(router: Any) -> list[dict[str, Any]]:
    """Submit the questions sent with the Data Viewer's "Ask Claude" button, charts attached.

    Runs in the two-second fragments of every BFS tab and of the Claude window, which also tells the
    viewer that BFS2 is listening (``viewer_inbox.touch_listener``). One tab takes each question. A
    question Claude cannot take (not signed in, too many waiting), and one refused because this user's
    Data Viewer did not write it, shows as the panel's error.
    """
    from bfs2.ui.assistant.viewer_inbox import deliver_pending_asks

    def _report(message: str) -> None:
        st.session_state[_FEEDBACK_KEY] = ("error", message)

    try:
        return deliver_pending_asks(router, on_error=_report)
    except Exception as exc:  # noqa: BLE001 - a broken inbox must never take a page down
        logger.warning("Could not take the Data Viewer's questions: %s", exc)
        return []


# ------------------------------------------------------------------ watcher
def render_assistant_watcher(current_page: str) -> None:
    """Sidebar block in a BFS tab: follows Claude from any page.

    Polls every two seconds and reruns the app when Claude opens a page, saves settings, or
    finishes, so the user sees each change land. Away from Home it also shows what Claude is doing.
    """
    try:
        router = current_router()
    except Exception:  # noqa: BLE001
        return
    if router is None:
        return
    session = router.session
    seen = _signature(session)

    def body() -> None:
        session.mark_tab_polled()
        deliver_viewer_questions(router)
        if current_page != "home":
            now = session.snapshot()
            latest = now["requests"][-1] if now["requests"] else None
            if latest is not None or now["proposals"]:
                section("Claude")
            if latest is not None and latest["status"] in ("queued", "routing"):
                status_badge("Claude is working", "running")
                if latest["notes"]:
                    st.caption(latest["notes"][-1])
            elif latest is not None and latest["status"] == "answered":
                finished = datetime.fromtimestamp(latest.get("finished_at") or latest["created_at"]).strftime("%H:%M")
                text = latest["answer"] or ""
                status_badge("Answered", "success")
                st.caption(f"Replied at {finished}: {text[:220]}{'...' if len(text) > 220 else ''}")
            elif latest is not None and latest["status"] == "failed":
                status_badge("Request failed", "error")
            if now["proposals"]:
                status_badge(f"{len(now['proposals'])} change(s) wait on Home", "warning")
            if latest is not None:
                st.caption(f"Runs: {RUN_MODE_LABELS.get(now['run_mode'], now['run_mode'])}")
        _rerun_if_changed(session, seen, follow_navigation=True)

    if current_page != "home":
        inject_assistant_css()
    st.fragment(run_every=2)(body)()
    if not session.snapshot()["requests"]:
        return
    if _FOLLOW_KEY not in st.session_state:
        st.session_state[_FOLLOW_KEY] = True
    st.toggle(
        "Follow Claude to each page",
        key=_FOLLOW_KEY,
        help=(
            "On: this tab opens each page Claude works on, so you watch the settings change. Off: it stays "
            "where you are (switch off while you type, since opening another page drops an unsaved entry); "
            "Claude's settings are still saved and listed on their pages."
        ),
    )
    suggested = st.session_state.get(_SUGGESTED_PAGE_KEY)
    if suggested == current_page:
        st.session_state.pop(_SUGGESTED_PAGE_KEY, None)
    elif suggested:
        from .stage_jobs import PAGE_NAMES

        name = PAGE_NAMES.get(suggested, suggested)
        st.caption(f"Claude opened {name}.")
        if st.button(f"Go to {name}", key="assistant_go_suggested", width="stretch"):
            st.session_state.pop(_SUGGESTED_PAGE_KEY, None)
            set_state("current_page", suggested)
            st.rerun()
    if current_page != "home":
        st.link_button(
            "Open Claude window",
            claude_window_url(str(get_state("project_root", ""))),
            icon=":material/open_in_new:",
            width="stretch",
        )


__all__ = [
    "CLAUDE_VIEW",
    "EXAMPLE_PROMPTS",
    "RUN_MODE_LABELS",
    "apply_proposals",
    "assistant_press_waiting",
    "claude_window_url",
    "consume_assistant_updates",
    "current_router",
    "deliver_viewer_questions",
    "is_claude_window",
    "open_claude_window_project",
    "render_assistant_panel",
    "render_assistant_watcher",
    "render_claude_window",
    "render_page_changes",
]
