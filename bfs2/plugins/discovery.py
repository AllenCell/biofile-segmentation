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


def discover_plugins(plugins_dir: Path) -> dict[str, BFS2Plugin]:
    """Scan a directory for Python files containing BFS2Plugin subclasses.

    Each .py file (excluding _-prefixed files) is imported and inspected
    for BFS2Plugin subclasses. Valid plugins are instantiated and returned.
    Invalid plugins are logged as warnings and skipped.

    Args:
        plugins_dir: Directory to scan (e.g. project_root / "plugins").

    Returns:
        Dict mapping plugin name to instantiated plugin object.
    """
    discovered: dict[str, BFS2Plugin] = {}

    if not plugins_dir.is_dir():
        return discovered

    for py_file in sorted(plugins_dir.glob("*.py")):
        if py_file.name.startswith("_"):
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
