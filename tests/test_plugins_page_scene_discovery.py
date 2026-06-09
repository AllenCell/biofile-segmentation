"""Tests for the Plugins page per-scene data discovery.

The "Available pipeline data" panel used to list only the top-level stage
folders (e.g. ``<project>/tracked``), so users never saw the per-scene leaf
folders (e.g. ``tracked/<masks>_tracked/<scene>_S0``) where the actual
``tracking_data.json`` / mask files live. ``_scene_subfolders`` walks the
stage tree and surfaces those leaf folders.
"""

from __future__ import annotations

import pytest

from bfs2.ui.streamlit_app.pages.plugins import (
    _gpu_labels_and_id_map,
    _parse_range_value,
    _scene_subfolders,
    _serialize_plugin_params_for_save,
)


class _StubPlugin:
    def __init__(self, plugin_id: str):
        self.plugin_id = plugin_id

    def csv_key(self, widget_key: str) -> str:
        return f"plugin_{self.plugin_id}_{widget_key}"


@pytest.mark.unit
class TestSerializePluginParamsForSave:
    def test_selection_and_value_serialization(self):
        plugins = {"My Plugin": _StubPlugin("my_plugin")}
        widget_params = {"My Plugin": {"voxel_size_z": 0.5, "use_gpu": True, "families": ["a", "b"], "note": None}}
        updates = _serialize_plugin_params_for_save(["My Plugin"], widget_params, plugins)
        assert updates["plugin_selected"] == "My Plugin"
        assert updates["plugin_my_plugin_voxel_size_z"] == "0.5"
        assert updates["plugin_my_plugin_use_gpu"] == "true"  # bool -> lowercase
        assert updates["plugin_my_plugin_families"] == "a,b"  # list -> comma-joined
        assert updates["plugin_my_plugin_note"] == ""  # None -> empty

    def test_multiple_selection_joined(self):
        plugins = {"A": _StubPlugin("a"), "B": _StubPlugin("b")}
        updates = _serialize_plugin_params_for_save(["A", "B"], {"A": {}, "B": {}}, plugins)
        assert updates["plugin_selected"] == "A,B"

    def test_missing_plugin_skipped(self):
        updates = _serialize_plugin_params_for_save(["Gone"], {"Gone": {"k": 1}}, {})
        assert updates == {"plugin_selected": "Gone"}


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    """``_scene_subfolders`` is wrapped in ``@st.cache_data``; reset per test."""
    _scene_subfolders.clear()


@pytest.mark.unit
class TestSceneSubfolders:
    def test_nonexistent_root_returns_empty(self, tmp_path):
        assert _scene_subfolders(tmp_path / "missing") == []

    def test_finds_per_scene_leaf_folders(self, tmp_path):
        tracked = tmp_path / "tracked"
        for scene in ("spheroid_S0", "spheroid_S1"):
            leaf = tracked / "FixedOffsetCorrected_3d_flows_tracked" / scene
            leaf.mkdir(parents=True)
            (leaf / "tracking_data.json").write_text("{}")

        found = _scene_subfolders(tracked)
        names = {p.name for p in found}
        assert names == {"spheroid_S0", "spheroid_S1"}

    def test_empty_intermediate_dirs_excluded(self, tmp_path):
        """A directory with only subdirectories (no files) is not listed."""
        tracked = tmp_path / "tracked"
        mid = tracked / "masks_tracked"
        leaf = mid / "scene_S0"
        leaf.mkdir(parents=True)
        (leaf / "tracking_data.json").write_text("{}")

        found = _scene_subfolders(tracked)
        assert found == [leaf]

    def test_respects_max_results(self, tmp_path):
        tracked = tmp_path / "tracked"
        for i in range(5):
            leaf = tracked / f"scene_S{i}"
            leaf.mkdir(parents=True)
            (leaf / "data.json").write_text("{}")

        found = _scene_subfolders(tracked, max_results=3)
        assert len(found) == 3

    def test_respects_max_depth(self, tmp_path):
        tracked = tmp_path / "tracked"
        deep = tracked / "a" / "b" / "c" / "d"
        deep.mkdir(parents=True)
        (deep / "data.json").write_text("{}")

        # Depth-1 walk cannot reach the file four levels down.
        assert _scene_subfolders(tracked, max_depth=1) == []


@pytest.mark.unit
class TestParseRangeValue:
    def test_csv_string(self):
        assert _parse_range_value("3,8", 0, 10, (0, 10)) == (3, 8)

    def test_tuple(self):
        assert _parse_range_value((3, 8), 0, 10, (0, 10)) == (3, 8)

    def test_clamps_to_bounds(self):
        assert _parse_range_value("-5,99", 2, 20, (2, 20)) == (2, 20)

    def test_orders_low_high(self):
        assert _parse_range_value("8,3", 0, 10, (0, 10)) == (3, 8)

    def test_blank_falls_back_to_default(self):
        assert _parse_range_value("", 0, 10, (1, 4)) == (1, 4)
        assert _parse_range_value(None, 0, 10, (1, 4)) == (1, 4)

    def test_partial_falls_back_to_default(self):
        assert _parse_range_value("5", 0, 10, (1, 4)) == (1, 4)


@pytest.mark.unit
class TestGpuLabelsAndIdMap:
    def test_labels_and_mapping(self):
        detected = [(0, "RTX 6000", 48 * 1024**3), (1, "A100", 80 * 1024**3)]
        labels, id_by_label = _gpu_labels_and_id_map(detected)
        assert labels == ["GPU 0: RTX 6000 (48 GB)", "GPU 1: A100 (80 GB)"]
        assert id_by_label["GPU 0: RTX 6000 (48 GB)"] == 0
        assert id_by_label["GPU 1: A100 (80 GB)"] == 1

    def test_empty(self):
        assert _gpu_labels_and_id_map([]) == ([], {})
