"""
BFS2 Plugin System.

Provides auto-discovery of postprocessing plugins that users place in a
project's plugins/ directory. Each plugin subclasses BFS2Plugin and
declares its GUI widgets and analysis logic.

Public API:
    BFS2Plugin - Abstract base class for plugins
    PluginWidget - Declarative widget definition dataclass
    PluginResult - Plugin execution result dataclass
    discover_plugins - Scan a directory for valid plugins
    validate_plugin - Validate a plugin class
"""

from .base import BFS2Plugin, PluginResult, PluginWidget
from .discovery import discover_plugins, validate_plugin

__all__ = [
    "BFS2Plugin",
    "PluginResult",
    "PluginWidget",
    "discover_plugins",
    "validate_plugin",
]
