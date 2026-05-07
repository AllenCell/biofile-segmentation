"""Tests for the BFS2 plugin system.

Covers plugin base classes, validation, auto-discovery, naming convention,
CSV key generation, and default parameter extraction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from bfs2.plugins.base import BFS2Plugin, PluginResult, PluginWidget, _slugify
from bfs2.plugins.discovery import discover_plugins, validate_plugin

# ============================================================================
# Test Fixtures
# ============================================================================


class ValidPlugin(BFS2Plugin):
    """A minimal valid plugin for testing."""

    name = "Test Plugin"
    description = "A test plugin"
    version = "1.0.0"
    author = "Test Author"

    def get_widgets(self) -> list[PluginWidget]:
        return [
            PluginWidget(
                key="threshold",
                label="Threshold",
                widget_type="slider",
                default=0.5,
                min_value=0.0,
                max_value=1.0,
                step=0.1,
            ),
            PluginWidget(
                key="enabled",
                label="Enable feature",
                widget_type="checkbox",
                default=True,
            ),
        ]

    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        return PluginResult(
            success=True,
            summary={"threshold": params.get("threshold", 0.5)},
        )


class NoNamePlugin(BFS2Plugin):
    """Plugin with default name (invalid)."""

    def get_widgets(self) -> list[PluginWidget]:
        return []

    def run(self, params, project_root, input_images):
        return PluginResult()


class DuplicateKeyPlugin(BFS2Plugin):
    """Plugin with duplicate widget keys (invalid)."""

    name = "Duplicate Keys"

    def get_widgets(self) -> list[PluginWidget]:
        return [
            PluginWidget(key="x", label="X"),
            PluginWidget(key="x", label="X again"),
        ]

    def run(self, params, project_root, input_images):
        return PluginResult()


class BadWidgetsPlugin(BFS2Plugin):
    """Plugin that returns non-list from get_widgets (invalid)."""

    name = "Bad Widgets"

    def get_widgets(self):
        return "not a list"

    def run(self, params, project_root, input_images):
        return PluginResult()


class ValidatingPlugin(BFS2Plugin):
    """Plugin that validates its inputs."""

    name = "Validating Plugin"

    def get_widgets(self) -> list[PluginWidget]:
        return [
            PluginWidget(
                key="source",
                label="Source",
                widget_type="selectbox",
                options=["raw", "preprocessed"],
                default="raw",
            ),
        ]

    def validate_inputs(self, params, input_images):
        source = params.get("source", "raw")
        if source not in input_images:
            return f"Source '{source}' not found"
        return None

    def run(self, params, project_root, input_images):
        return PluginResult(success=True)


# ============================================================================
# PluginWidget Tests
# ============================================================================


@pytest.mark.unit
class TestPluginWidget:
    def test_default_values(self):
        w = PluginWidget(key="test", label="Test")
        assert w.widget_type == "number_input"
        assert w.default == 0
        assert w.min_value is None
        assert w.max_value is None
        assert w.options is None
        assert w.help == ""

    def test_slider_widget(self):
        w = PluginWidget(
            key="val",
            label="Value",
            widget_type="slider",
            default=50.0,
            min_value=0.0,
            max_value=100.0,
            step=5.0,
            help="A slider",
        )
        assert w.widget_type == "slider"
        assert w.default == 50.0
        assert w.min_value == 0.0
        assert w.step == 5.0

    def test_selectbox_widget(self):
        w = PluginWidget(
            key="choice",
            label="Choice",
            widget_type="selectbox",
            options=["a", "b", "c"],
            default="b",
        )
        assert w.options == ["a", "b", "c"]
        assert w.default == "b"


# ============================================================================
# PluginResult Tests
# ============================================================================


@pytest.mark.unit
class TestPluginResult:
    def test_default_success(self):
        r = PluginResult()
        assert r.success is True
        assert r.error_message is None
        assert r.output_paths == {}
        assert r.summary == {}

    def test_failure_result(self):
        r = PluginResult(success=False, error_message="Something broke")
        assert r.success is False
        assert r.error_message == "Something broke"

    def test_result_with_outputs(self):
        r = PluginResult(
            success=True,
            output_paths={"csv": Path("/tmp/out.csv")},
            summary={"count": 42},
        )
        assert r.output_paths["csv"] == Path("/tmp/out.csv")
        assert r.summary["count"] == 42


# ============================================================================
# Validation Tests
# ============================================================================


@pytest.mark.unit
class TestValidatePlugin:
    def test_valid_plugin(self):
        errors = validate_plugin(ValidPlugin)
        assert errors == []

    def test_not_a_class(self):
        errors = validate_plugin("not_a_class")
        assert len(errors) == 1
        assert "not a subclass" in errors[0]

    def test_base_class_rejected(self):
        errors = validate_plugin(BFS2Plugin)
        assert len(errors) == 1
        assert "base class directly" in errors[0]

    def test_no_name_rejected(self):
        errors = validate_plugin(NoNamePlugin)
        assert any("name" in e.lower() for e in errors)

    def test_duplicate_keys_rejected(self):
        errors = validate_plugin(DuplicateKeyPlugin)
        assert any("Duplicate widget key" in e for e in errors)

    def test_bad_widgets_rejected(self):
        errors = validate_plugin(BadWidgetsPlugin)
        assert any("must return a list" in e for e in errors)


# ============================================================================
# BFS2Plugin Tests
# ============================================================================


@pytest.mark.unit
class TestBFS2Plugin:
    def test_run(self):
        plugin = ValidPlugin()
        result = plugin.run({"threshold": 0.7}, Path("/tmp"), {})
        assert result.success is True
        assert result.summary["threshold"] == 0.7

    def test_validate_inputs_default(self):
        plugin = ValidPlugin()
        assert plugin.validate_inputs({}, {}) is None

    def test_validate_inputs_custom(self):
        plugin = ValidatingPlugin()
        assert plugin.validate_inputs({"source": "raw"}, {"raw": Path("/tmp")}) is None
        error = plugin.validate_inputs({"source": "raw"}, {})
        assert error is not None
        assert "not found" in error

    def test_metadata(self):
        plugin = ValidPlugin()
        assert plugin.name == "Test Plugin"
        assert plugin.version == "1.0.0"
        assert plugin.author == "Test Author"
        assert plugin.description == "A test plugin"


# ============================================================================
# Discovery Tests
# ============================================================================


@pytest.mark.unit
class TestDiscoverPlugins:
    def test_empty_directory(self, tmp_path):
        result = discover_plugins(tmp_path)
        assert result == {}

    def test_nonexistent_directory(self, tmp_path):
        result = discover_plugins(tmp_path / "nonexistent")
        assert result == {}

    def test_discover_valid_plugin(self, tmp_path):
        plugin_file = tmp_path / "plugin_my_test.py"
        plugin_file.write_text(
            "from bfs2.plugins.base import BFS2Plugin, PluginWidget, PluginResult\n"
            "from pathlib import Path\n"
            "from typing import Any\n"
            "\n"
            "class MyPlugin(BFS2Plugin):\n"
            '    name = "My Test Plugin"\n'
            '    description = "Test"\n'
            "\n"
            "    def get_widgets(self):\n"
            "        return [\n"
            '            PluginWidget(key="val", label="Val", widget_type="slider",\n'
            "                         default=1.0, min_value=0.0, max_value=10.0),\n"
            "        ]\n"
            "\n"
            "    def run(self, params, project_root, input_images):\n"
            "        return PluginResult(success=True)\n"
        )

        result = discover_plugins(tmp_path)
        assert "My Test Plugin" in result
        plugin = result["My Test Plugin"]
        assert plugin.name == "My Test Plugin"
        assert len(plugin.get_widgets()) == 1

    def test_skip_underscore_files(self, tmp_path):
        helper = tmp_path / "_helper.py"
        helper.write_text("# This should be skipped\nx = 1\n")

        result = discover_plugins(tmp_path)
        assert result == {}

    def test_skip_invalid_plugin(self, tmp_path):
        plugin_file = tmp_path / "plugin_bad.py"
        plugin_file.write_text(
            "from bfs2.plugins.base import BFS2Plugin, PluginWidget, PluginResult\n"
            "\n"
            "class BadPlugin(BFS2Plugin):\n"
            "    # No name set\n"
            "    def get_widgets(self):\n"
            "        return []\n"
            "\n"
            "    def run(self, params, project_root, input_images):\n"
            "        return PluginResult()\n"
        )

        result = discover_plugins(tmp_path)
        assert result == {}

    def test_skip_syntax_error_file(self, tmp_path):
        bad_file = tmp_path / "plugin_broken.py"
        bad_file.write_text("def broken(\n")

        result = discover_plugins(tmp_path)
        assert result == {}

    def test_multiple_plugins(self, tmp_path):
        for i in range(3):
            plugin_file = tmp_path / f"plugin_{i}.py"
            plugin_file.write_text(
                "from bfs2.plugins.base import BFS2Plugin, PluginWidget, PluginResult\n"
                "\n"
                f"class Plugin{i}(BFS2Plugin):\n"
                f'    name = "Plugin {i}"\n'
                "\n"
                "    def get_widgets(self):\n"
                "        return []\n"
                "\n"
                "    def run(self, params, project_root, input_images):\n"
                "        return PluginResult()\n"
            )

        result = discover_plugins(tmp_path)
        assert len(result) == 3
        for i in range(3):
            assert f"Plugin {i}" in result


# ============================================================================
# Slugify Tests
# ============================================================================


@pytest.mark.unit
class TestSlugify:
    def test_basic(self):
        assert _slugify("Intensity Statistics") == "intensity_statistics"

    def test_special_characters(self):
        assert _slugify("My Custom Plugin!") == "my_custom_plugin"

    def test_multiple_spaces(self):
        assert _slugify("  Lots   Of   Spaces  ") == "lots_of_spaces"

    def test_numbers(self):
        assert _slugify("Analysis V2.0") == "analysis_v2_0"

    def test_already_snake(self):
        assert _slugify("simple_name") == "simple_name"

    def test_hyphens(self):
        assert _slugify("mask-overlay-export") == "mask_overlay_export"


# ============================================================================
# Plugin ID and CSV Key Tests
# ============================================================================


@pytest.mark.unit
class TestPluginIdAndCsvKey:
    def test_plugin_id(self):
        plugin = ValidPlugin()
        assert plugin.plugin_id == "test_plugin"

    def test_csv_key(self):
        plugin = ValidPlugin()
        assert plugin.csv_key("threshold") == "plugin_test_plugin_threshold"
        assert plugin.csv_key("enabled") == "plugin_test_plugin_enabled"

    def test_get_default_params(self):
        plugin = ValidPlugin()
        defaults = plugin.get_default_params()
        assert defaults == {"threshold": 0.5, "enabled": True}

    def test_get_default_params_empty(self):
        plugin = ValidatingPlugin()
        defaults = plugin.get_default_params()
        assert defaults == {"source": "raw"}

    def test_csv_key_with_special_name(self):
        """Verify CSV keys are stable across sessions."""

        class SpecialPlugin(BFS2Plugin):
            name = "My Custom Analysis V2"

            def get_widgets(self):
                return [PluginWidget(key="x", label="X")]

            def run(self, params, project_root, input_images):
                return PluginResult()

        plugin = SpecialPlugin()
        assert plugin.plugin_id == "my_custom_analysis_v2"
        assert plugin.csv_key("x") == "plugin_my_custom_analysis_v2_x"


# ============================================================================
# Regression Guard: every built-in plugin must have internally consistent
# numeric widget types (default/min/max/step all int OR all float). Mixing
# them raises StreamlitMixedNumericTypesError at widget render time. The
# state_manager coerces at runtime as a safety net, but the declarations
# themselves should be clean so the widgets stay type-stable in session state.
# ============================================================================


@pytest.mark.unit
def test_all_builtin_plugins_have_consistent_numeric_types():
    """Scan every plugin_*.py in bfs2/plugins/ and fail on mixed int/float."""
    import importlib.util
    import sys

    plugins_dir = Path(__file__).resolve().parents[1] / "bfs2" / "plugins"
    offenders: list[str] = []

    for py in sorted(plugins_dir.glob("plugin_*.py")):
        spec = importlib.util.spec_from_file_location(f"_audit_{py.stem}", py)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)

        plugin_cls = next(
            (
                obj
                for obj in vars(mod).values()
                if isinstance(obj, type) and issubclass(obj, BFS2Plugin) and obj is not BFS2Plugin
            ),
            None,
        )
        assert plugin_cls is not None, f"No BFS2Plugin subclass found in {py.name}"

        instance = plugin_cls()
        for w in instance.get_widgets():
            if w.widget_type not in ("number_input", "slider"):
                continue
            types: set[type] = set()
            for v in (w.default, w.min_value, w.max_value, w.step):
                if v is None or isinstance(v, bool):
                    continue
                if isinstance(v, (int, float)):
                    types.add(type(v))
            if len(types) > 1:
                offenders.append(f"{py.name}::{plugin_cls.__name__}.{w.key} mixes {sorted(t.__name__ for t in types)}")

    assert not offenders, "Mixed numeric widget types found:\n  " + "\n  ".join(offenders)
