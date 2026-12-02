"""Claude assistant for the BFS2 GUI: natural-language setup, tuning and runs.

``get_router`` keeps one router per project for the life of the Streamlit
process, like the background-job registry, so a page reload re-attaches to the
conversation and to a request Claude is still working on.
"""

from __future__ import annotations

import threading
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
        elif params_csv is not None:
            router.session.params_csv = Path(params_csv)
        return router


__all__ = ["EFFORT_CHOICES", "MODEL_CHOICES", "AssistantRouter", "AssistantSession", "get_router"]
