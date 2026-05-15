"""Unit tests for bfs2.io.scene_resolver."""

from __future__ import annotations

import pytest

from bfs2.io.scene_resolver import SceneSelectionError, resolve_selected_scenes


@pytest.mark.unit
class TestResolveSelectedScenes:
    SCENE_NAMES = ["D9_1", "E10_1", "F11_1", "G12_1"]

    def test_none_returns_all_indices(self):
        result = resolve_selected_scenes(None, n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 1, 2, 3]

    def test_empty_string_returns_all_indices(self):
        result = resolve_selected_scenes("", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 1, 2, 3]

    def test_all_keyword_returns_all_indices(self):
        result = resolve_selected_scenes("all", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 1, 2, 3]

    def test_all_keyword_case_insensitive(self):
        result = resolve_selected_scenes("ALL", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 1, 2, 3]

    def test_csv_indices(self):
        result = resolve_selected_scenes("0,2", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_csv_names(self):
        result = resolve_selected_scenes("D9_1,F11_1", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_mixed_indices_and_names(self):
        result = resolve_selected_scenes("0,F11_1", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_whitespace_tolerated(self):
        result = resolve_selected_scenes(" 0 , 2 ", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_duplicates_collapsed(self):
        result = resolve_selected_scenes("0,0,2", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_unsorted_input_returns_sorted(self):
        result = resolve_selected_scenes("3,0,2", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2, 3]

    def test_python_list_form_with_ints(self):
        result = resolve_selected_scenes([0, 2], n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_python_list_form_with_strings(self):
        result = resolve_selected_scenes(["0", "F11_1"], n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_out_of_range_index_raises(self):
        with pytest.raises(SceneSelectionError, match="out of range"):
            resolve_selected_scenes("4", n_scenes=4, scene_names=self.SCENE_NAMES)

    def test_negative_index_raises(self):
        with pytest.raises(SceneSelectionError, match="non-negative"):
            resolve_selected_scenes("-1", n_scenes=4, scene_names=self.SCENE_NAMES)

    def test_unknown_name_raises_with_helpful_message(self):
        with pytest.raises(SceneSelectionError) as exc_info:
            resolve_selected_scenes("ZZZ_99", n_scenes=4, scene_names=self.SCENE_NAMES)
        msg = str(exc_info.value)
        assert "ZZZ_99" in msg
        assert "D9_1" in msg

    def test_zero_scenes_raises(self):
        with pytest.raises(SceneSelectionError, match="positive"):
            resolve_selected_scenes("0", n_scenes=0, scene_names=[])

    def test_only_whitespace_returns_all(self):
        result = resolve_selected_scenes("   ", n_scenes=3, scene_names=["a", "b", "c"])
        assert result == [0, 1, 2]

    def test_single_scene_file(self):
        result = resolve_selected_scenes(None, n_scenes=1, scene_names=["solo"])
        assert result == [0]

    def test_long_scene_names_truncated_in_error(self):
        many_names = [f"Scene_{i}" for i in range(50)]
        with pytest.raises(SceneSelectionError) as exc_info:
            resolve_selected_scenes("nope", n_scenes=50, scene_names=many_names)
        assert "..." in str(exc_info.value)
