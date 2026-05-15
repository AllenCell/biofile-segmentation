"""
BFS2 Streamlit Application.

This package provides the modular Streamlit GUI for BFS2.
The application is organized into:
- app.py: Main entry point and routing
- state.py: Centralized session state management
- pages/: Individual page modules
- components/: Reusable UI components
- actions/: Button handlers that call bfs2.api
"""

from __future__ import annotations

from .app import main

__all__ = ["main"]
