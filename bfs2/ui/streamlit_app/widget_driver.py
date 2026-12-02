"""Set a widget for Claude the way the browser does: its value, then its ``on_change``.

Streamlit has no public API for this. When the user changes a widget, the browser sends the new
value at the start of a run and Streamlit calls the widget's callback before the script draws
anything, with the callback, its arguments and ``disabled`` the widget registered on the previous
run. Setting ``st.session_state`` alone shows the value but skips that callback, so a widget whose
``on_change`` saves a setting would never save it.

The browser only ever sends a value the widget offers; Claude can send any. So a value is set
first (:func:`set_value`, before the page draws) and the page draws with it: Streamlit resets a
value that is not one of the options, and the page's own guards snap stale ones, which
:func:`value_held` then shows. Only a value that held gets its callback (:func:`run_callback`),
before the next run draws, as the browser's would.

The private attributes read here are guarded: on a Streamlit that moved them the value is still
set, no callback runs and the outcome says so (``"unverified"``).
"""

from __future__ import annotations

from typing import Any, Literal

import streamlit as st

#: ``set``: the value is in place; ``disabled``: the widget is disabled on the page, so nothing was
#: set; ``unverified``: set, but Streamlit's widget records could not be read, so its on_change
#: cannot run.
SetOutcome = Literal["set", "disabled", "unverified"]


def _session_state() -> tuple[Any, Any]:
    """The run context and its inner ``SessionState``, or ``(None, None)`` outside a script run."""
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    ctx = get_script_run_ctx()
    if ctx is None:
        return None, None
    return ctx, getattr(ctx.session_state, "_state", None)


def _widget_id(state: Any, key: str) -> str | None:
    try:
        return state._key_id_mapper.get_id_from_key(key, None)
    except AttributeError:
        return None


def _metadata(key: str) -> tuple[bool, Any]:
    """(Streamlit's widget records are readable, the widget's metadata from the previous run or None)."""
    _ctx, state = _session_state()
    if state is None:
        return False, None
    try:
        records = state._new_widget_state.widget_metadata
    except AttributeError:
        return False, None
    widget_id = _widget_id(state, key)
    return True, records.get(widget_id) if widget_id else None


def set_value(key: str, value: Any) -> SetOutcome:
    """Give widget ``key`` the value ``value``; call before the page draws it in this run."""
    readable, metadata = _metadata(key)
    if metadata is not None and getattr(metadata, "disabled", False):
        return "disabled"
    st.session_state[key] = value
    return "set" if readable else "unverified"


def run_callback(key: str) -> bool:
    """Run widget ``key``'s ``on_change`` with its current value, before the page draws it; False when it has none."""
    _readable, metadata = _metadata(key)
    callback = getattr(metadata, "callback", None)
    if callback is None:
        return False
    callback(*(getattr(metadata, "callback_args", None) or ()), **(getattr(metadata, "callback_kwargs", None) or {}))
    return True


def drawn_this_run(key: str) -> bool | None:
    """True once widget ``key`` has drawn in this run, False if not (yet), None when it cannot be told."""
    ctx, state = _session_state()
    if state is None:
        return None
    try:
        drawn = ctx.shared.widget_ids_this_run
    except AttributeError:
        return None
    widget_id = _widget_id(state, key)
    return widget_id is not None and widget_id in drawn


def shown_as(key: str, value: Any) -> str | None:
    """What widget ``key`` displays for ``value`` when that differs from the value itself: a selectbox
    whose options are row numbers shows each row's file name (its format_func), which is what the
    widget's serializer sends the browser. None when it shows the value as is, or cannot be told."""
    _readable, metadata = _metadata(key)
    try:
        shown = metadata.serializer(value) if metadata is not None else None
    except Exception:  # noqa: BLE001 - a display hint must never fail the press
        return None
    return shown if isinstance(shown, str) and shown != str(value) else None


def value_held(key: str, value: Any) -> bool:
    """True when widget ``key`` drew in this run still holding ``value`` (not reset to a default or snapped)."""
    return st.session_state.get(key, object()) == value


__all__ = ["SetOutcome", "drawn_this_run", "run_callback", "set_value", "shown_as", "value_held"]
