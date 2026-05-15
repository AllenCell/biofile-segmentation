"""
BFS2 Plugin Discovery and Validation.

Scans a directory for Python files containing BFS2Plugin subclasses,
validates them at discovery time, and returns instantiated plugin objects.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

from .base import BFS2Plugin, PluginWidget

logger = logging.getLogger(__name__)


def validate_plugin(plugin_class: type) -> list[str]:
    """Validate a plugin class at discovery time.

    Checks that the class is a proper BFS2Plugin subclass with required
    metadata, can be instantiated, and returns valid widgets.

    Args:
        plugin_class: The class to validate.

    Returns:
        List of error messages. Empty list means the plugin is valid.
    """
    errors: list[str] = []

    if not (isinstance(plugin_class, type) and issubclass(plugin_class, BFS2Plugin)):
        errors.append(f"{plugin_class} is not a subclass of BFS2Plugin")
        return errors

    if plugin_class is BFS2Plugin:
        errors.append("Cannot use BFS2Plugin base class directly")
        return errors

    # Check name is overridden
    if not getattr(plugin_class, "name", None) or plugin_class.name == "Unnamed Plugin":
        errors.append("Plugin must set a 'name' class attribute")

    # Try instantiation and widget validation
    try:
        instance = plugin_class()
        widgets = instance.get_widgets()

        if not isinstance(widgets, list):
            errors.append("get_widgets() must return a list")
        else:
            keys_seen: set[str] = set()
            for widget in widgets:
                if not isinstance(widget, PluginWidget):
                    errors.append(f"Widget {widget!r} is not a PluginWidget instance")
                elif widget.key in keys_seen:
                    errors.append(f"Duplicate widget key: {widget.key!r}")
                else:
                    keys_seen.add(widget.key)
    except Exception as exc:
        errors.append(f"Failed to instantiate or call get_widgets(): {exc}")

    return errors


def builtin_plugins_dir() -> Path:
    """Return the path to the built-in ``bfs2/plugins/`` package directory.

    Used by the UI and CLI as a fallback plugin source so that headless runs
    work even when the user's ``project_root / "plugins"`` directory does not
    exist yet (for example when the project output path is created during the
    run itself).
    """
    return Path(__file__).resolve().parent


def discover_all_plugins(*plugins_dirs: Path | str | None) -> dict[str, BFS2Plugin]:
    """Discover plugins from multiple directories, preserving override order.

    The first directory has the highest priority — if two directories expose a
    plugin with the same ``name``, the one from the earlier directory wins.
    This lets a project-local ``<project>/plugins/my_plugin.py`` override a
    built-in ``bfs2/plugins/plugin_my_plugin.py`` of the same display name.

    ``None`` entries and non-existent directories are silently skipped, so the
    caller can always pass something like ``(project_root / "plugins",
    builtin_plugins_dir())`` without having to check existence first.
    """
    merged: dict[str, BFS2Plugin] = {}
    for raw in plugins_dirs:
        if raw is None:
            continue
        plugins_dir = Path(raw)
        if not plugins_dir.is_dir():
            continue
        for name, plugin in discover_plugins(plugins_dir).items():
            if name in merged:
                # First occurrence wins (project dirs come before built-ins).
                continue
            merged[name] = plugin
    return merged


_NON_PLUGIN_MODULES = frozenset({"base.py", "discovery.py", "output_layout.py"})


def discover_plugins(plugins_dir: Path) -> dict[str, BFS2Plugin]:
    """Scan a directory for Python files containing BFS2Plugin subclasses.

    Only files matching the documented ``plugin_<snake_case_name>.py``
    convention are imported. Infrastructure modules (``base.py``,
    ``discovery.py``, ``output_layout.py``) that live next to plugins in
    the built-in ``bfs2/plugins/`` directory are skipped explicitly — they
    use relative imports that would fail when loaded as standalone
    modules and they don't define plugins anyway.

    User-provided plugin directories (``<project>/plugins/``) are free to
    use any ``plugin_*.py`` filename.

    Args:
        plugins_dir: Directory to scan (e.g. project_root / "plugins").

    Returns:
        Dict mapping plugin name to instantiated plugin object.
    """
    discovered: dict[str, BFS2Plugin] = {}

    if not plugins_dir.is_dir():
        return discovered

    for py_file in sorted(plugins_dir.glob("plugin_*.py")):
        if py_file.name.startswith("_") or py_file.name in _NON_PLUGIN_MODULES:
            continue

        module_name = f"bfs2_plugin_{py_file.stem}"

        try:
            spec = importlib.util.spec_from_file_location(module_name, py_file)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        except Exception as exc:
            logger.warning("Failed to import plugin %s: %s", py_file.name, exc)
            continue

        # Find BFS2Plugin subclasses in the module
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if not (isinstance(attr, type) and issubclass(attr, BFS2Plugin) and attr is not BFS2Plugin):
                continue

            errors = validate_plugin(attr)
            if errors:
                logger.warning(
                    "Plugin %s in %s is invalid: %s",
                    attr_name,
                    py_file.name,
                    "; ".join(errors),
                )
                continue

            try:
                instance = attr()
                discovered[instance.name] = instance
            except Exception as exc:
                logger.warning("Failed to instantiate %s: %s", attr_name, exc)

    return discovered
