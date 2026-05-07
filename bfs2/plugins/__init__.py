"""
BFS2 Plugin System.

Provides auto-discovery of postprocessing plugins that users place in a
project's plugins/ directory. Each plugin subclasses BFS2Plugin and
declares its GUI widgets and analysis logic.

Public API:
    BFS2Plugin - Abstract base class for plugins
    PluginWidget - Declarative widget definition dataclass
    PluginResult - Plugin execution result dataclass
    PluginArtifact - Single artifact entry with kind classification
    PluginOutputLayout - Canonical output directory layout helper
    ARTIFACT_KINDS - Tuple of valid artifact kind strings
    discover_plugins - Scan a directory for valid plugins
    discover_all_plugins - Scan multiple directories, project plugins override built-ins
    builtin_plugins_dir - Return the path to the installed bfs2/plugins/ package dir
    validate_plugin - Validate a plugin class
"""

from .base import BFS2Plugin, PluginArtifact, PluginResult, PluginWidget
from .discovery import (
    builtin_plugins_dir,
    discover_all_plugins,
    discover_plugins,
    validate_plugin,
)
from .output_layout import ARTIFACT_KINDS, ArtifactKind, PluginOutputLayout

__all__ = [
    "ARTIFACT_KINDS",
    "ArtifactKind",
    "BFS2Plugin",
    "PluginArtifact",
    "PluginOutputLayout",
    "PluginResult",
    "PluginWidget",
    "builtin_plugins_dir",
    "discover_all_plugins",
    "discover_plugins",
    "validate_plugin",
]
