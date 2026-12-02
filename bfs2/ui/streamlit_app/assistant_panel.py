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
import logging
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
_REPORT_KEY = "_assistant_problem_report"


def is_claude_window() -> bool:
    """True in the tab opened by "Open Claude window"."""
    return st.query_params.get("view") == CLAUDE_VIEW


def claude_window_url(project_root: str) -> str:
    return "?" + urlencode({"view": CLAUDE_VIEW, "project": project_root})


def current_router() -> Any:
    """The router for the open project, or None before a project folder is chosen."""
    project_root = get_state("project_root", "")
    if not project_root:
        return None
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
    press = session.take_press()
    page = session.take_navigation()
    if press is not None:
        # Claude was asked to click: open the button's page even with following off. A press
        # kept across a page rerun (see ``app.main``) is superseded by the new one.
        if leftover := st.session_state.get(_PRESS_KEY):
            _report_press(leftover, "replaced", "A newer press replaced it.")
        page = None
        set_state("current_page", press["page"])
        st.session_state.pop(_SUGGESTED_PAGE_KEY, None)
        st.session_state[_PRESS_KEY] = press
    if page:
        if st.session_state.get(_FOLLOW_KEY, True):
            set_state("current_page", page)
            st.session_state.pop(_SUGGESTED_PAGE_KEY, None)
        else:
            # Not following: stay put (a half-typed value survives) and offer the page instead.
            st.session_state[_SUGGESTED_PAGE_KEY] = page
    if session.params_revision != st.session_state.get("_assistant_params_revision", 0):
        st.session_state["_assistant_params_revision"] = session.params_revision
        before = {k: str(st.session_state.get("params", {}).get(k, "")) for k in _INPUT_KEYS}
        params = reload_params_from_csv()
        _reset_for_new_input(before, params)


def _report_press(press: dict[str, Any], status: str, detail: str = "") -> bool:
    """Record a press's outcome; False when Claude already settled it (timed out or replaced)."""
    try:
        router = current_router()
    except Exception:  # noqa: BLE001 - the assistant must never take the app down
        logger.exception("Could not report a button press to the Claude assistant")
        return False
    return router is not None and router.session.finish_press(press["id"], status, detail)


def pressed_by_assistant(key: str) -> bool:
    """True once when Claude asked this run to click the button with widget ``key``.

    Use as ``st.button(..., key=key) or pressed_by_assistant(key)``: Streamlit cannot set a
    button's value, so the button's own code reads the click instead.
    """
    press = st.session_state.get(_PRESS_KEY)
    if not press or press["key"] != key:
        return False
    del st.session_state[_PRESS_KEY]
    # False when Claude already gave up on it (timed out or replaced): never click late.
    return _report_press(press, "pressed")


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
    """Report a press whose button this run never drew (call after the page renders)."""
    press = st.session_state.pop(_PRESS_KEY, None)
    if press:
        _report_press(
            press,
            "not_shown",
            f"The {press['page']} page did not draw this button: it needs its section to be open "
            "(for example a file loaded, a channel selected, the matching input mode, or crop enabled).",
        )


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
        router.submit(text, model=router.session.model, effort=router.session.effort)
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


def _meta_line(request: dict[str, Any]) -> str:
    summary = request.get("summary") or {}
    parts = [
        summary.get("model") or request.get("model") or "default model",
        f"{summary.get('effort') or request.get('effort') or 'default'} effort",
    ]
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
        if notes:
            with st.expander(f"Steps ({len(notes)})", icon=":material/format_list_bulleted:"):
                for note in notes:
                    st.caption(note)
        with st.container(horizontal=True, vertical_alignment="center"):
            status_badge(badge_text, badge_kind)
            st.caption(_meta_line(request))


def _render_conversation(router: Any, *, limit: int, always_poll: bool, follow_navigation: bool) -> None:
    session = router.session
    seen = _signature(session)

    def body() -> None:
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
    if st.session_state.get("assistant_model") not in models:
        st.session_state["assistant_model"] = session.model or ""
    if st.session_state.get("assistant_effort") not in efforts:
        st.session_state["assistant_effort"] = session.effort or ""
    cols = st.columns([3, 3, 2, 2, 2] if prompt_box else [2, 2, 1, 1], vertical_alignment="bottom")
    cols[0].selectbox(
        "Model",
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
    rest = cols[2:]
    if prompt_box:
        rest[0].button(
            "Send",
            type="primary",
            icon=":material/send:",
            key="assistant_send",
            width="stretch",
            disabled=not info["cli_found"],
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
            disabled=not info["cli_found"],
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
            claude_window_url(str(project_root)),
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
        requests = router.session.snapshot()["requests"]
        if len(requests) > 1:
            st.caption(f"Latest of {len(requests)} messages; the Claude window shows the whole conversation.")
        with chat_pane("home"):
            _render_conversation(router, limit=1, always_poll=False, follow_navigation=True)
        _render_proposals(router)
        _render_jobs(router, Path(project_root))
        st.caption("Examples:")
        example_cols = st.columns(len(EXAMPLE_PROMPTS))
        for col, (label, text) in zip(example_cols, EXAMPLE_PROMPTS, strict=True):
            col.button(label, key=f"assistant_example_{label}", on_click=_use_example, args=(text,), width="stretch")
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
    import getpass
    import socket

    return f"{getpass.getuser()}@{socket.gethostname()}"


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
            "when you correct it or explain how you work; add or delete them here. This project's notes: "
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
        _render_jobs(router, Path(project_root))
        changes = router.session.applied_changes()
        if changes:
            with advanced_expander(f"Settings Claude changed ({len(changes)})"):
                _render_changes_table(router, changes, key="window_changes", show_page=True)
        _render_recipes()
        _render_notes(Path(project_root))
        _render_problem_report(router)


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
    "apply_proposals",
    "claude_window_url",
    "consume_assistant_updates",
    "current_router",
    "is_claude_window",
    "open_claude_window_project",
    "render_assistant_panel",
    "render_assistant_watcher",
    "render_claude_window",
    "render_page_changes",
]
