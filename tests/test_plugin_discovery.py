"""
Unit tests for bfs2.plugins.discovery and bfs2.plugins.base.

Tests the plugin discovery system, validation, and base class behavior
introduced with the plugin system in the label-free prediction pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Tests for _slugify helper
# ---------------------------------------------------------------------------


class TestSlugify:
    """Tests for the plugin name slug generation."""

    @pytest.mark.unit
    def test_simple_name(self):
        from bfs2.plugins.base import _slugify

        assert _slugify("Intensity Statistics") == "intensity_statistics"

    @pytest.mark.unit
    def test_single_word(self):
        from bfs2.plugins.base import _slugify

        assert _slugify("Threshold") == "threshold"

    @pytest.mark.unit
    def test_special_characters_replaced(self):
        from bfs2.plugins.base import _slugify

        assert _slugify("My-Plugin (v2)") == "my_plugin_v2"

    @pytest.mark.unit
    def test_leading_trailing_underscores_stripped(self):
        from bfs2.plugins.base import _slugify

        result = _slugify("  My Plugin  ")
        assert not result.startswith("_")
        assert not result.endswith("_")

    @pytest.mark.unit
    def test_numbers_preserved(self):
        from bfs2.plugins.base import _slugify

        result = _slugify("Plugin 3D Analysis")
        assert "3" in result


# ---------------------------------------------------------------------------
# Tests for PluginWidget dataclass
# ---------------------------------------------------------------------------


class TestPluginWidget:
    """Tests for the PluginWidget dataclass."""

    @pytest.mark.unit
    def test_basic_creation(self):
        from bfs2.plugins.base import PluginWidget

        w = PluginWidget(key="threshold", label="Threshold", default=0.5)
        assert w.key == "threshold"
        assert w.label == "Threshold"
        assert w.default == 0.5

    @pytest.mark.unit
    def test_default_widget_type(self):
        from bfs2.plugins.base import PluginWidget

        w = PluginWidget(key="val", label="Value")
        assert w.widget_type == "number_input"

    @pytest.mark.unit
    def test_checkbox_widget_type(self):
        from bfs2.plugins.base import PluginWidget

        w = PluginWidget(key="enabled", label="Enable", widget_type="checkbox", default=True)
        assert w.widget_type == "checkbox"
        assert w.default is True

    @pytest.mark.unit
    def test_selectbox_with_options(self):
        from bfs2.plugins.base import PluginWidget

        w = PluginWidget(key="method", label="Method", widget_type="selectbox", options=["a", "b"])
        assert w.options == ["a", "b"]


# ---------------------------------------------------------------------------
# Tests for PluginResult dataclass
# ---------------------------------------------------------------------------


class TestPluginResult:
    """Tests for the PluginResult dataclass."""

    @pytest.mark.unit
    def test_default_success(self):
        from bfs2.plugins.base import PluginResult

        r = PluginResult()
        assert r.success is True
        assert r.error_message is None
        assert r.output_paths == {}
        assert r.summary == {}

    @pytest.mark.unit
    def test_failure_result(self):
        from bfs2.plugins.base import PluginResult

        r = PluginResult(success=False, error_message="File not found")
        assert r.success is False
        assert r.error_message == "File not found"

    @pytest.mark.unit
    def test_output_paths(self):
        from bfs2.plugins.base import PluginResult

        r = PluginResult(output_paths={"csv": Path("/tmp/output.csv")})
        assert r.output_paths["csv"] == Path("/tmp/output.csv")

    @pytest.mark.unit
    def test_summary_dict(self):
        from bfs2.plugins.base import PluginResult

        r = PluginResult(summary={"count": 42, "mean": 3.14})
        assert r.summary["count"] == 42


# ---------------------------------------------------------------------------
# Concrete plugin implementation for testing
# ---------------------------------------------------------------------------


class _ConcretePlugin:
    """Concrete plugin that can be used in tests without importing bfs2.plugins."""

    pass


def _make_concrete_plugin_class(name="Test Plugin", duplicate_keys=False):
    """Create a concrete BFS2Plugin subclass for testing."""
    from bfs2.plugins.base import BFS2Plugin, PluginResult, PluginWidget

    _dup = duplicate_keys

    class ConcreteTestPlugin(BFS2Plugin):
        def get_widgets(self):
            widgets = [
                PluginWidget(key="threshold", label="Threshold", default=0.5),
                PluginWidget(key="enabled", label="Enable", widget_type="checkbox", default=True),
            ]
            if _dup:
                widgets.append(PluginWidget(key="threshold", label="Duplicate"))
            return widgets

        def run(self, params, project_root, input_images):
            return PluginResult(success=True)

    ConcreteTestPlugin.name = name
    return ConcreteTestPlugin


# ---------------------------------------------------------------------------
# Tests for BFS2Plugin base class
# ---------------------------------------------------------------------------


class TestBFS2Plugin:
    """Tests for BFS2Plugin base class behavior."""

    @pytest.mark.unit
    def test_plugin_id_derived_from_name(self):
        plugin_class = _make_concrete_plugin_class("Intensity Statistics")
        plugin = plugin_class()
        assert plugin.plugin_id == "intensity_statistics"

    @pytest.mark.unit
    def test_csv_key_format(self):
        plugin_class = _make_concrete_plugin_class("My Plugin")
        plugin = plugin_class()
        key = plugin.csv_key("threshold")
        assert key == "plugin_my_plugin_threshold"

    @pytest.mark.unit
    def test_get_default_params(self):
        plugin_class = _make_concrete_plugin_class()
        plugin = plugin_class()
        defaults = plugin.get_default_params()
        assert "threshold" in defaults
        assert defaults["threshold"] == 0.5
        assert "enabled" in defaults
        assert defaults["enabled"] is True

    @pytest.mark.unit
    def test_validate_inputs_returns_none_by_default(self):
        plugin_class = _make_concrete_plugin_class()
        plugin = plugin_class()
        result = plugin.validate_inputs({}, {})
        assert result is None

    @pytest.mark.unit
    def test_version_default(self):
        plugin_class = _make_concrete_plugin_class()
        plugin = plugin_class()
        assert plugin.version == "0.1.0"


# ---------------------------------------------------------------------------
# Tests for validate_plugin
# ---------------------------------------------------------------------------


class TestValidatePlugin:
    """Tests for the validate_plugin function."""

    @pytest.mark.unit
    def test_valid_plugin_no_errors(self):
        from bfs2.plugins.discovery import validate_plugin

        plugin_class = _make_concrete_plugin_class("Valid Plugin")
        errors = validate_plugin(plugin_class)
        assert errors == []

    @pytest.mark.unit
    def test_non_plugin_class_rejected(self):
        from bfs2.plugins.discovery import validate_plugin

        class NotAPlugin:
            pass

        errors = validate_plugin(NotAPlugin)
        assert len(errors) > 0
        assert any("BFS2Plugin" in e for e in errors)

    @pytest.mark.unit
    def test_base_class_directly_rejected(self):
        from bfs2.plugins.base import BFS2Plugin
        from bfs2.plugins.discovery import validate_plugin

        errors = validate_plugin(BFS2Plugin)
        assert len(errors) > 0

    @pytest.mark.unit
    def test_unnamed_plugin_rejected(self):
        from bfs2.plugins.base import BFS2Plugin, PluginResult, PluginWidget
        from bfs2.plugins.discovery import validate_plugin

        class UnnamedPlugin(BFS2Plugin):
            def get_widgets(self):
                return []

            def run(self, params, project_root, input_images):
                return PluginResult()

        errors = validate_plugin(UnnamedPlugin)
        assert len(errors) > 0
        assert any("name" in e.lower() for e in errors)

    @pytest.mark.unit
    def test_duplicate_widget_keys_rejected(self):
        from bfs2.plugins.discovery import validate_plugin

        plugin_class = _make_concrete_plugin_class("Duplicate Plugin", duplicate_keys=True)
        errors = validate_plugin(plugin_class)
        assert any("Duplicate" in e for e in errors)

    @pytest.mark.unit
    def test_non_list_widgets_rejected(self):
        from bfs2.plugins.base import BFS2Plugin, PluginResult
        from bfs2.plugins.discovery import validate_plugin

        class BadWidgetsPlugin(BFS2Plugin):
            name = "Bad Widgets"

            def get_widgets(self):
                return "not a list"  # Wrong return type

            def run(self, params, project_root, input_images):
                return PluginResult()

        errors = validate_plugin(BadWidgetsPlugin)
        assert len(errors) > 0


# ---------------------------------------------------------------------------
# Tests for discover_plugins
# ---------------------------------------------------------------------------


class TestDiscoverPlugins:
    """Tests for the discover_plugins directory scanner."""

    @pytest.mark.unit
    def test_empty_directory_returns_empty_dict(self, tmp_path):
        from bfs2.plugins.discovery import discover_plugins

        result = discover_plugins(tmp_path)
        assert result == {}

    @pytest.mark.unit
    def test_nonexistent_directory_returns_empty_dict(self, tmp_path):
        from bfs2.plugins.discovery import discover_plugins

        result = discover_plugins(tmp_path / "nonexistent")
        assert result == {}

    @pytest.mark.unit
    def test_discovers_valid_plugin(self, tmp_path):
        from bfs2.plugins.discovery import discover_plugins

        # Write a minimal valid plugin file
        plugin_code = """
from bfs2.plugins.base import BFS2Plugin, PluginWidget, PluginResult

class HelloPlugin(BFS2Plugin):
    name = "Hello World"
    description = "A test plugin"

    def get_widgets(self):
        return [PluginWidget(key="value", label="Value", default=1.0)]

    def run(self, params, project_root, input_images):
        return PluginResult(success=True)
"""
        (tmp_path / "plugin_hello.py").write_text(plugin_code)

        result = discover_plugins(tmp_path)
        assert "Hello World" in result

    @pytest.mark.unit
    def test_skips_underscore_prefixed_files(self, tmp_path):
        from bfs2.plugins.discovery import discover_plugins

        # Write a plugin in a private file
        plugin_code = """
from bfs2.plugins.base import BFS2Plugin, PluginWidget, PluginResult

class PrivatePlugin(BFS2Plugin):
    name = "Private"

    def get_widgets(self):
        return []

    def run(self, params, project_root, input_images):
        return PluginResult()
"""
        (tmp_path / "_private_plugin.py").write_text(plugin_code)

        result = discover_plugins(tmp_path)
        assert "Private" not in result

    @pytest.mark.unit
    def test_skips_invalid_plugin_with_syntax_error(self, tmp_path):
        from bfs2.plugins.discovery import discover_plugins

        (tmp_path / "plugin_broken.py").write_text("this is not valid python !!!")

        # Should not raise - bad plugins are skipped
        result = discover_plugins(tmp_path)
        assert result == {}

    @pytest.mark.unit
    def test_skips_files_not_matching_plugin_prefix(self, tmp_path, caplog):
        """Infrastructure modules next to plugins (base.py, discovery.py,
        helper modules) must not be mis-imported as plugins, which would
        spam warnings on every discovery call."""
        from bfs2.plugins.discovery import discover_plugins

        # These files use bfs2-internal relative imports and would raise if
        # loaded by the discovery scanner. With the plugin_*.py filter they
        # should be silently skipped — no warnings, no errors.
        (tmp_path / "base.py").write_text("from .missing import Anything\n")
        (tmp_path / "discovery.py").write_text("from .also_missing import X\n")
        (tmp_path / "helpers.py").write_text("from .nope import Y\n")

        plugin_code = """
from bfs2.plugins.base import BFS2Plugin, PluginResult

class OkPlugin(BFS2Plugin):
    name = "Ok"

    def get_widgets(self):
        return []

    def run(self, params, project_root, input_images):
        return PluginResult()
"""
        (tmp_path / "plugin_ok.py").write_text(plugin_code)

        import logging

        with caplog.at_level(logging.WARNING, logger="bfs2.plugins.discovery"):
            result = discover_plugins(tmp_path)

        assert list(result.keys()) == ["Ok"]
        assert not caplog.records, f"Unexpected warnings: {[r.message for r in caplog.records]}"

    @pytest.mark.unit
    def test_discovers_multiple_plugins(self, tmp_path):
        from bfs2.plugins.discovery import discover_plugins

        for i in range(3):
            plugin_code = f"""
from bfs2.plugins.base import BFS2Plugin, PluginWidget, PluginResult

class Plugin{i}(BFS2Plugin):
    name = "Plugin {i}"

    def get_widgets(self):
        return [PluginWidget(key="val{i}", label="Val {i}", default=0)]

    def run(self, params, project_root, input_images):
        return PluginResult(success=True)
"""
            (tmp_path / f"plugin_{i}.py").write_text(plugin_code)

        result = discover_plugins(tmp_path)
        assert len(result) == 3
        for i in range(3):
            assert f"Plugin {i}" in result

    @pytest.mark.unit
    def test_plugin_instances_are_bfs2plugin(self, tmp_path):
        from bfs2.plugins.base import BFS2Plugin
        from bfs2.plugins.discovery import discover_plugins

        plugin_code = """
from bfs2.plugins.base import BFS2Plugin, PluginWidget, PluginResult

class ConcretePlugin(BFS2Plugin):
    name = "Concrete"

    def get_widgets(self):
        return [PluginWidget(key="x", label="X", default=0)]

    def run(self, params, project_root, input_images):
        return PluginResult()
"""
        (tmp_path / "plugin_concrete.py").write_text(plugin_code)

        result = discover_plugins(tmp_path)
        assert "Concrete" in result
        assert isinstance(result["Concrete"], BFS2Plugin)


# ---------------------------------------------------------------------------
# Tests for built-in plugin discovery from bfs2.plugins package
# ---------------------------------------------------------------------------


class TestBuiltinPluginDiscovery:
    """Tests that the built-in plugins are discoverable via the package."""

    @pytest.mark.unit
    def test_builtin_plugins_package_importable(self):
        import bfs2.plugins

        assert hasattr(bfs2.plugins, "BFS2Plugin")
        assert hasattr(bfs2.plugins, "PluginWidget")
        assert hasattr(bfs2.plugins, "PluginResult")

    @pytest.mark.unit
    def test_discover_plugins_from_package_dir(self):
        import bfs2.plugins
        from bfs2.plugins.discovery import discover_plugins

        plugins_dir = Path(bfs2.plugins.__file__).parent
        result = discover_plugins(plugins_dir)
        # The built-in plugins should be discovered
        assert isinstance(result, dict)
        # Should find at least the 6 built-in plugins
        assert len(result) >= 4


@pytest.mark.unit
class TestDiscoverAllPlugins:
    """discover_all_plugins merges multiple directories and lets project
    plugins override built-in ones so that headless runs work even when the
    project output directory does not exist yet.
    """

    def test_builtin_plugins_dir_returns_package_path(self):
        import bfs2.plugins
        from bfs2.plugins import builtin_plugins_dir

        expected = Path(bfs2.plugins.__file__).resolve().parent
        assert builtin_plugins_dir() == expected

    def test_discover_all_handles_missing_project_dir(self, tmp_path):
        """Missing project dir + valid built-in dir should still return built-ins."""
        from bfs2.plugins import builtin_plugins_dir, discover_all_plugins

        missing = tmp_path / "does_not_exist"
        assert not missing.exists()
        result = discover_all_plugins(missing, builtin_plugins_dir())
        # Built-in plugins should still come through.
        assert "Spheroid Thickness Metrics" in result

    def test_discover_all_none_entries_are_skipped(self):
        from bfs2.plugins import builtin_plugins_dir, discover_all_plugins

        result = discover_all_plugins(None, builtin_plugins_dir(), None)
        assert "Spheroid Thickness Metrics" in result

    def test_discover_all_project_overrides_builtin(self, tmp_path):
        """A project-local plugin with the same name as a built-in must win."""
        from bfs2.plugins import builtin_plugins_dir, discover_all_plugins

        override = tmp_path / "plugin_override.py"
        override.write_text(
            "from bfs2.plugins.base import BFS2Plugin, PluginResult, PluginWidget\n"
            "class OverridePlugin(BFS2Plugin):\n"
            '    name = "Spheroid Thickness Metrics"\n'
            '    version = "99.0.0"\n'
            "    def get_widgets(self):\n"
            "        return []\n"
            "    def run(self, params, project_root, input_images):\n"
            "        return PluginResult(success=True)\n"
        )

        result = discover_all_plugins(tmp_path, builtin_plugins_dir())
        # The project version wins on name collision.
        assert result["Spheroid Thickness Metrics"].version == "99.0.0"

    def test_discover_all_empty_call_returns_empty(self):
        from bfs2.plugins import discover_all_plugins

        assert discover_all_plugins() == {}
