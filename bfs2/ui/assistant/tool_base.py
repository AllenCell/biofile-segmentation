"""What ``AssistantTools`` and its per-theme mixins share: failures returned as data, figures as images.

``AssistantTools`` (``tools.py``) is composed from one mixin per theme (``data_tools``,
``plot_tools``, ``viewer_tools``, ``batch_tools``, ``analysis_guide``), so a theme adds its tools by
editing only its own file. A mixin subclasses :class:`ToolMixin`, names its tool methods in
``TOOL_NAMES`` and wraps each in :func:`structured_errors` (a dict result) or
:func:`structured_content_errors` (a ``CallToolResult``, such as one carrying a figure from
:meth:`ToolMixin.figure_reply`). A mixin never imports ``tools.py``, which imports the mixins.

mcp reads a tool's return annotation from its module's globals when the tool is registered, so a
module whose tools return ``CallToolResult`` imports it at run time, not under ``TYPE_CHECKING``: from
here. The package must still import when mcp cannot (on Windows it loads pywin32, which can fail), so
a project switch works and ``AssistantRouter.unavailable`` can say why Claude cannot start; only
``server.py``, which imports mcp itself, registers the tools.
"""

from __future__ import annotations

import base64
import functools
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from mcp.types import CallToolResult, ContentBlock, ImageContent, TextContent
else:
    try:
        from mcp.types import CallToolResult, ContentBlock, ImageContent, TextContent
    except ImportError:  # AssistantRouter.unavailable() reports why
        CallToolResult = ContentBlock = ImageContent = TextContent = None

from .session import AssistantSession

logger = logging.getLogger(__name__)

#: Largest image a tool may return: the Claude API refuses an image over 5 MB, which fails the whole turn.
MAX_FIGURE_BYTES = 5 * 1024 * 1024


def structured_errors(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Return a tool failure as ``{"ok": False, "error": ...}`` so Claude can read and correct it."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - every failure goes back to the model as data
            logger.info("Assistant tool %s failed: %s", fn.__name__, exc)
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    return wrapper


def structured_content_errors(fn: Callable[..., CallToolResult]) -> Callable[..., CallToolResult]:
    """:func:`structured_errors` for a tool that returns a ``CallToolResult``: a failure comes back as
    its text, ``{"ok": false, "error": ...}``, not as an MCP error Claude cannot act on."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> CallToolResult:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - every failure goes back to the model as data
            logger.info("Assistant tool %s failed: %s", fn.__name__, exc)
            return content_result({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    return wrapper


def _image_block(png: bytes) -> ImageContent:
    if len(png) > MAX_FIGURE_BYTES:
        raise ValueError(
            f"The figure is {len(png) / 1e6:.1f} MB; Claude accepts at most {MAX_FIGURE_BYTES / 1e6:.1f} MB. "
            "Render it smaller (width, height) or with fewer points."
        )
    return ImageContent(type="image", data=base64.b64encode(png).decode("ascii"), mime_type="image/png")


def content_result(payload: dict[str, Any], png: bytes | None = None) -> CallToolResult:
    """A tool result Claude reads: ``payload`` as JSON text, then ``png`` (when given) as an image it sees."""
    content: list[ContentBlock] = [TextContent(type="text", text=json.dumps(payload, default=str))]
    if png is not None:
        content.append(_image_block(png))
    return CallToolResult(content=content)


class ToolMixin:
    """The base of ``AssistantTools`` and of each theme's mixin: what a tool method may use.

    ``AssistantTools.__init__`` sets ``session`` and ``request_id``. Tools run on the MCP server's
    worker threads and never call Streamlit.
    """

    #: The tool methods this class defines; ``AssistantTools.TOOL_NAMES`` joins every class's.
    TOOL_NAMES: ClassVar[tuple[str, ...]] = ()
    session: AssistantSession
    #: The id of the request Claude is answering, or None for a call outside one.
    request_id: Callable[[], str | None]

    @property
    def project_root(self) -> Path:
        return self.session.project_root

    def run_mode(self) -> str:
        """The run mode of the request being answered ("app" or "background")."""
        return self.session.request_run_mode(self.request_id())

    def press_tool_button(self, name: str) -> dict[str, Any]:
        """Click a button only tools press (``tools.TOOL_BUTTONS``) in the user's BFS2 tab, after the
        checks every press makes. The calling tool makes its own first (a desktop window opens only
        when the user's message asked). ``AssistantTools`` implements it."""
        raise NotImplementedError

    def figure_reply(
        self, payload: dict[str, Any], png: bytes | None, *, caption: str = "", show_user: bool = True
    ) -> CallToolResult:
        """``payload`` as the result's text and ``png`` as an image Claude sees. With ``show_user`` the
        image is also kept with the request Claude is answering and shown under its reply.

        ``payload["figure"]`` says whether the user sees it, so Claude never points the user at a
        figure that is not there (a call outside a request has no reply to show it under). With no
        image (None: no render backend) the text comes back alone.
        """
        if png is None:
            return content_result(payload)
        block = _image_block(png)  # an image Claude cannot take is refused before it is kept
        request_id = self.request_id()
        figure: dict[str, Any] = {"shown_to_user": bool(show_user and request_id is not None)}
        if figure["shown_to_user"] and request_id is not None:
            entry = self.session.attach_figure(request_id, png, caption)
            figure["file"] = str(self.session.figure_path(entry))
        text = TextContent(type="text", text=json.dumps({**payload, "figure": figure}, default=str))
        return CallToolResult(content=[text, block])


__all__ = [
    "MAX_FIGURE_BYTES",
    "ToolMixin",
    "content_result",
    "structured_content_errors",
    "structured_errors",
]
