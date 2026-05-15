"""
FastAPI Service for BFS2.

This package provides an optional REST API for BFS2 functionality.
Requires the 'fastapi' optional dependency.

Usage:
    # Run the service
    uvicorn bfs2.service.app:app --reload

    # Or from CLI
    bfs service --port 8000
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

_LAZY_IMPORTS = {
    "create_app": (".app", "create_app"),
    "app": (".app", "app"),
}

if TYPE_CHECKING:
    from .app import app, create_app


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_path, __package__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(_LAZY_IMPORTS.keys())


__all__ = list(_LAZY_IMPORTS.keys())
