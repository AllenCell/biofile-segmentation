"""Layout primitives for the Claude assistant that ``ui_kit`` does not provide.

Each one is a keyed container styled by ``st-key-*`` class rules, so it reaches only the assistant and leaves
the app-wide content width alone. Heights are viewport units (``vh``), not pixels: the CSS viewport shrinks
as the browser zooms, so a ``vh`` height keeps the same share of the screen at any zoom level.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import streamlit as st

#: Widest the Claude window grows, in px: a comfortable line length for reading answers.
READING_WIDTH_PX = 960

#: Height of the conversation pane per place, in vh. The window's is fixed so the prompt below it stays
#: put; Home's is a cap, so a short exchange takes only the room it needs.
CHAT_PANE_VH: dict[str, int] = {"window": 46, "home": 45}

ChatPane = Literal["window", "home"]

_READING_KEY = "claude_reading"


_CSS = f"""
div.stVerticalBlock.st-key-{_READING_KEY} {{ width: 100%; max-width: {READING_WIDTH_PX}px; margin-inline: auto; }}

div.stVerticalBlock.st-key-claude_chat_window, div.stVerticalBlock.st-key-claude_chat_home {{
  flex: none; flex-direction: column-reverse; justify-content: flex-start; overflow-y: auto; overscroll-behavior: contain;
}}
div.stVerticalBlock.st-key-claude_chat_window {{
  border: 1px solid var(--bfs-frame-border, #7C8BA1); border-radius: 0.5rem; padding: 0.5rem 0.75rem;
}}
div.stVerticalBlock.st-key-claude_chat_window > *, div.stVerticalBlock.st-key-claude_chat_home > * {{ flex: none; }}
div.stVerticalBlock.st-key-claude_chat_window {{ height: {CHAT_PANE_VH["window"]}vh; }}
div.stVerticalBlock.st-key-claude_chat_home {{ max-height: {CHAT_PANE_VH["home"]}vh; }}
"""


def inject_assistant_css() -> None:
    """``inject_assistant_css() -> None``. Add the reading-width and conversation-pane rules once per run."""
    st.html(f"<style>{_CSS}</style>")


@contextmanager
def reading_column() -> Iterator[None]:
    """``reading_column()`` context manager: content capped at ``READING_WIDTH_PX`` and centred, on this view only."""
    with st.container(key=_READING_KEY):
        yield


@contextmanager
def chat_pane(place: ChatPane) -> Iterator[None]:
    """``chat_pane(place)`` context manager: a scrolling conversation frame whose newest message is in view.

    The frame lays its single child out bottom-up (``column-reverse``), so it opens scrolled to the end
    while the messages inside keep their normal top-down order.
    """
    if place not in CHAT_PANE_VH:
        raise ValueError(f"Unknown chat pane {place!r}. Valid panes: {', '.join(CHAT_PANE_VH)}")
    with st.container(key=f"claude_chat_{place}"):
        with st.container():
            yield
