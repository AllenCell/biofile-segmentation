"""Claude assistant for the BFS2 GUI: natural-language setup, tuning and runs.

``get_router`` keeps one router per project for the life of the Streamlit
process, like the background-job registry, so a page reload re-attaches to the
conversation and to a request Claude is still working on.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from .router import EFFORT_CHOICES, MODEL_CHOICES, AssistantRouter
from .session import AssistantSession

_routers: dict[str, AssistantRouter] = {}
_lock = threading.Lock()


def get_router(project_root: Path | str, params_csv: Path | str | None = None) -> AssistantRouter:
    """The project's router, created on first use.

    A BFS tab passes the params CSV it edits (the sidebar can load another file), and Claude
    follows it. The Claude window passes None: it must not re-point Claude at a different file.
    """
    key = str(Path(project_root).resolve())
    default_csv = Path(project_root) / "configs" / "processing_parameters.csv"
    with _lock:
        router = _routers.get(key)
        if router is None:
            router = AssistantRouter(AssistantSession(project_root, params_csv or default_csv))
            _routers[key] = router
        elif params_csv is not None and Path(project_root).resolve() == router.session.project_root.resolve():
            # Not after Claude moved the conversation to another folder: the old root's tab
            # would point Claude back at the old project's settings until it opens the new one.
            router.session.params_csv = Path(params_csv)
        return router


def existing_router(project_root: Path | str) -> AssistantRouter | None:
    """The project's router if one was created, without creating one."""
    with _lock:
        return _routers.get(str(Path(project_root).resolve()))


#: Scratch project root -> the folder Claude moved its conversation to (bfs_set_project), so a tab
#: still on the scratch folder follows it.
_moved: dict[str, str] = {}


def move_router(old_root: Path | str, new_root: Path | str, relocate: Callable[[], object] | None = None) -> None:
    """Re-key the router of ``old_root`` under ``new_root`` and record the move for open tabs.

    Raises ValueError when ``new_root`` already has a router of its own (its conversation is open in
    another tab): two conversations cannot share one project. ``relocate`` (moving the session's
    files) runs after that check and before the re-key; if it raises, nothing is moved.
    """
    old_key, new_key = str(Path(old_root).resolve()), str(Path(new_root).resolve())
    with _lock:
        router = _routers.get(old_key)
        existing = _routers.get(new_key)
        if existing is not None and existing is not router:
            raise ValueError(
                f"{new_root} is already open with its own Claude conversation; choose another folder, "
                "or ask the user to open that project from the sidebar."
            )
        if relocate is not None:
            relocate()
        if router is not None:
            _routers[new_key] = _routers.pop(old_key)
        _moved[old_key] = str(new_root)


def moved_project(project_root: Path | str) -> str | None:
    """The folder Claude moved the conversation of ``project_root`` to, if it did."""
    with _lock:
        return _moved.get(str(Path(project_root).resolve()))


__all__ = [
    "EFFORT_CHOICES",
    "MODEL_CHOICES",
    "AssistantRouter",
    "AssistantSession",
    "existing_router",
    "get_router",
    "move_router",
    "moved_project",
]
