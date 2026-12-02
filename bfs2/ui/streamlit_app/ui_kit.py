"""Shared look-and-feel helpers for the Streamlit pages.

Pages import from here and never write CSS inline. The theme itself (colours, radius, Inter
fonts) lives in ``bfs2/ui/.streamlit/config.toml``; this module adds only what a theme cannot
express: the zoom-safe media cap, the content width, focus rings and the page-level building blocks.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal, NamedTuple

import streamlit as st

BadgeKind = Literal["success", "error", "warning", "info", "running", "neutral"]

#: Height cap of a media frame per size, in vh. vh (not px) is what keeps the on-screen size
#: constant under browser zoom: the CSS viewport shrinks as the page zooms, and vh shrinks with it.
MEDIA_SIZES_VH: dict[str, int] = {"S": 30, "M": 45, "L": 60, "XL": 80}

_MEDIA_SIZE_STATE = "media_size_"
_BADGES: dict[str, tuple[str, str]] = {
    "success": (":material/check_circle:", "green"),
    "error": (":material/error:", "red"),
    "warning": (":material/warning:", "orange"),
    "info": (":material/info:", "blue"),
    "running": (":material/sync:", "violet"),
    "neutral": (":material/radio_button_unchecked:", "gray"),
}


def _media_frame_css() -> str:
    return "".join(
        f'div.stVerticalBlock[class*="st-key-media_"][class*="__sz-{size.lower()}"]{{--bfs-frame-cap:{vh}vh}}'
        for size, vh in MEDIA_SIZES_VH.items()
    )


_GLOBAL_CSS = """
:is(.stApp, [data-testid="stSidebar"]) { --bfs-focus: light-dark(#0E7490, #22D3EE); --bfs-frame-border: light-dark(#7C8BA1, #5A6A96); }

[data-testid="stMainBlockContainer"] { max-width: 1600px; margin-inline: auto; }

[data-testid="stTab"] p { font-size: 1rem; font-weight: 600; }

[data-testid^="stBaseButton-primary"]:not(:disabled), [data-testid^="stBaseButton-primary"]:not(:disabled) p { color: light-dark(#FFFFFF, #081428) !important; }
[data-testid^="stBaseButton-primary"]:disabled, [data-testid^="stBaseButton-primary"]:disabled p { color: light-dark(#64748B, #94A3B8) !important; }

:is(button, a, summary, input, textarea, [role="tab"], [role="switch"], [role="combobox"], [role="slider"]):focus-visible {
  outline: 2px solid var(--bfs-focus) !important; outline-offset: 2px !important;
}

[data-testid="stSidebar"] [class*="st-key-nav_"] { width: 100% !important; }
[data-testid="stSidebar"] [class*="st-key-nav_"] button { width: 100%; justify-content: flex-start; text-align: left; min-height: 2.125rem; padding-block: 0.125rem; }
[data-testid="stSidebar"] [class*="st-key-nav_"] button > div { width: 100%; justify-content: flex-start; }
[data-testid="stSidebar"] [class*="st-key-nav_"] button > div > span { justify-content: flex-start; }

[data-testid="stImage"] img { max-height: var(--bfs-media-h, 60vh) !important; width: auto !important; max-width: 100%; object-fit: contain; }

div.stVerticalBlock[class*="st-key-media_"] {
  flex: none; resize: both; overflow: auto; max-width: 100%; min-width: 12rem; min-height: 4rem;
  max-height: var(--bfs-frame-cap, 45vh); align-items: center;
  border: 1px solid var(--bfs-frame-border); border-radius: 0.5rem; padding: 0.25rem;
}
div.stVerticalBlock[class*="st-key-media_"] :is([data-testid="stElementContainer"], [data-testid="stFullScreenFrame"], [data-testid="stFullScreenFrame"] > div, [data-testid="stImage"], [data-testid="stImageContainer"]) {
  width: 100% !important;
}
div.stVerticalBlock[class*="st-key-media_"] [data-testid="stImage"] img {
  width: 100% !important; height: auto !important; max-width: 100% !important; object-fit: contain;
  max-height: calc(var(--bfs-frame-cap, 45vh) - 0.5rem - 2px) !important;
}
div.stVerticalBlock[class*="st-key-media_"][style*="height"] { max-height: none; container-type: size; }
div.stVerticalBlock[class*="st-key-media_"][style*="height"] [data-testid="stImage"] img {
  height: calc(100cqh - 4px) !important; max-height: none !important;
}
[data-testid="stFullScreenFrame"]:has(button[aria-label="Close fullscreen"]) [data-testid="stImage"] img,
div.stVerticalBlock[class*="st-key-media_"] [data-testid="stFullScreenFrame"]:has(button[aria-label="Close fullscreen"]) [data-testid="stImage"] img {
  width: auto !important; height: auto !important; max-height: 92vh !important;
}
""" + _media_frame_css()


def inject_global_css() -> None:
    """``inject_global_css() -> None``. Add the app-wide stylesheet; call once per run from ``configure_page()``.

    Caps images and plots at ``60vh`` (zoom-safe), limits content width to 1600 px, gives every
    focusable control an accent focus ring, contrasts primary-button text in both themes and
    left-aligns full-width sidebar nav buttons (widget keys starting ``nav_``).
    """
    st.html(f"<style>{_GLOBAL_CSS}</style>")


def _icon_markup(icon: str | None) -> str:
    if not icon:
        return ""
    return f"{icon if icon.startswith(':') else f':material/{icon}:'} "


def page_header(title: str, subtitle: str | None = None, icon: str | None = None) -> None:
    """``page_header(title, subtitle=None, icon=None) -> None``. The page's one H1 plus an optional caption.

    ``icon`` is a Material Symbols name (``"tune"``) or a ready ``":material/tune:"`` string.
    """
    st.title(f"{_icon_markup(icon)}{title}", anchor=False)
    if subtitle:
        st.caption(subtitle)


def section(title: str, help: str | None = None) -> None:
    """``section(title, help=None) -> None``. The single in-page section heading (an H2); ``help`` adds a tooltip."""
    st.header(title, anchor=False, help=help)


def subsection(title: str, help: str | None = None) -> None:
    """``subsection(title, help=None) -> None``. A heading nested under a ``section`` (an H3); ``help`` adds a tooltip."""
    st.subheader(title, anchor=False, help=help)


def advanced_expander(
    label: str = "Advanced & diagnostics", *, expanded: bool = False
) -> st.delta_generator.DeltaGenerator:
    """``advanced_expander(label="Advanced & diagnostics", *, expanded=False)``. Collapsed expander; use as ``with``."""
    return st.expander(label, expanded=expanded, icon=":material/tune:")


def status_badge(text: str, kind: BadgeKind = "info") -> None:
    """``status_badge(text, kind="info") -> None``. A badge carrying an icon as well as a colour.

    ``kind`` is one of ``success``, ``error``, ``warning``, ``info``, ``running``, ``neutral``.
    """
    if kind not in _BADGES:
        raise ValueError(f"Unknown badge kind {kind!r}. Valid kinds: {', '.join(_BADGES)}")
    icon, color = _BADGES[kind]
    st.badge(text, icon=icon, color=color)  # type: ignore[arg-type]


class RunBarResult(NamedTuple):
    save: bool
    run: bool
    stop: bool


def run_bar(
    run_key: str,
    *,
    run_label: str = "Run",
    save_key: str | None = None,
    save_label: str = "Save",
    stop_key: str | None = None,
    stop_label: str = "Stop",
    run_disabled: bool = False,
    stop_disabled: bool = False,
    run_help: str | None = None,
    save_help: str | None = None,
    stop_help: str | None = None,
) -> RunBarResult:
    """``run_bar(run_key, *, run_label="Run", save_key=None, save_label="Save", stop_key=None, stop_label="Stop", run_disabled=False, stop_disabled=False, run_help=None, save_help=None, stop_help=None) -> RunBarResult``.

    One row: Save (when ``save_key`` is given), Run (the only primary button) and Stop (when
    ``stop_key`` is given). Widget keys are passed in, never derived, so a page keeps its existing
    keys. Returns which buttons were clicked this run. Run and Stop also take a click the Claude
    assistant asked for (``pressed_by_assistant``), so every run bar is pressable by its key.
    """
    # Lazy: assistant_panel imports this module.
    from .assistant_panel import pressed_by_assistant

    with st.container(horizontal=True):
        save = (
            st.button(save_label, key=save_key, icon=":material/save:", help=save_help)
            if save_key is not None
            else False
        )
        run = st.button(
            run_label,
            key=run_key,
            type="primary",
            icon=":material/play_arrow:",
            disabled=run_disabled,
            help=run_help,
        ) or pressed_by_assistant(run_key, disabled=run_disabled)
        stop = (
            st.button(stop_label, key=stop_key, icon=":material/stop:", disabled=stop_disabled, help=stop_help)
            or pressed_by_assistant(stop_key, disabled=stop_disabled)
            if stop_key is not None
            else False
        )
    return RunBarResult(save=save, run=run, stop=stop)


def _css_safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", key)


def media_size(key: str, default: str = "M") -> str:
    """``media_size(key, default="M") -> str``. Render the S/M/L/XL control and return the chosen size name.

    The choice lives in ``st.session_state["media_size_<key>"]`` (UI state only, never a params-CSV
    key). Use it directly to share one control between several ``media_frame(..., size_key=key)``.
    """
    if default not in MEDIA_SIZES_VH:
        raise ValueError(f"Unknown media size {default!r}. Valid sizes: {', '.join(MEDIA_SIZES_VH)}")
    with st.container(horizontal=True, horizontal_alignment="right"):
        return st.segmented_control(
            "Preview size",
            list(MEDIA_SIZES_VH),
            default=default,
            required=True,
            key=f"{_MEDIA_SIZE_STATE}{key}",
            label_visibility="collapsed",
        )


@contextmanager
def media_frame(key: str, default: str = "M", *, size_key: str | None = None) -> Iterator[None]:
    """``media_frame(key, default="M", *, size_key=None)`` context manager: a resizable image/plot viewport.

    Renders the S/M/L/XL size control (skipped when ``size_key`` names a control already rendered
    with ``media_size(size_key)``), then a bordered frame whose height is a ``vh`` share, so its
    on-screen size holds under browser zoom. Images inside fill the frame height; drag the
    bottom-right corner to resize. Picking a preset resets a dragged size. ``key`` must be unique
    per frame on the page.
    """
    size = (
        media_size(key, default)
        if size_key is None
        else st.session_state.get(f"{_MEDIA_SIZE_STATE}{size_key}", default)
    )
    if size not in MEDIA_SIZES_VH:
        size = default
    with st.container(key=f"media_{_css_safe(key)}__sz-{size.lower()}"):
        yield
