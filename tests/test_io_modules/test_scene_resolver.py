"""Unit tests for bfs2.io.scene_resolver."""

from __future__ import annotations

import pytest

from bfs2.io.scene_resolver import SceneSelectionError, resolve_selected_scenes


@pytest.mark.unit
class TestResolveSelectedScenes:
    SCENE_NAMES = ["D9_1", "E10_1", "F11_1", "G12_1"]

    def test_resolve_selected_scenes_none_input_returns_all_indices(self):
        """None means 'no filter' — every scene index is returned."""
        result = resolve_selected_scenes(None, n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 1, 2, 3]

    def test_resolve_selected_scenes_empty_string_returns_all_indices(self):
        """Empty string is treated as a select-all sentinel."""
        result = resolve_selected_scenes("", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 1, 2, 3]

    def test_resolve_selected_scenes_all_keyword_returns_all_indices(self):
        """The literal 'all' keyword maps to every scene index."""
        result = resolve_selected_scenes("all", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 1, 2, 3]

    def test_resolve_selected_scenes_all_keyword_case_insensitive(self):
        """The 'all' keyword is matched case-insensitively."""
        result = resolve_selected_scenes("ALL", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 1, 2, 3]

    def test_resolve_selected_scenes_csv_indices_returns_listed_indices(self):
        """A comma-separated index list resolves to those exact indices."""
        result = resolve_selected_scenes("0,2", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_resolve_selected_scenes_csv_names_resolved_against_scene_names(self):
        """Scene-name tokens are resolved against the supplied ``scene_names`` list."""
        result = resolve_selected_scenes("D9_1,F11_1", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_resolve_selected_scenes_mixed_indices_and_names_resolves_both(self):
        """Mixed integer-string and name tokens resolve in the same call."""
        result = resolve_selected_scenes("0,F11_1", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_resolve_selected_scenes_whitespace_is_tolerated(self):
        """Surrounding/internal whitespace around tokens is stripped before parsing."""
        result = resolve_selected_scenes(" 0 , 2 ", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_resolve_selected_scenes_duplicates_are_collapsed(self):
        """Repeated tokens collapse to a single output entry per index."""
        result = resolve_selected_scenes("0,0,2", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_resolve_selected_scenes_unsorted_input_returns_sorted_output(self):
        """Output indices are always returned in ascending order."""
        result = resolve_selected_scenes("3,0,2", n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2, 3]

    def test_resolve_selected_scenes_python_list_of_ints_accepted(self):
        """A Python list of ints is accepted (not just a CSV string)."""
        result = resolve_selected_scenes([0, 2], n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_resolve_selected_scenes_python_list_of_strings_accepted(self):
        """A Python list mixing index strings and scene names is accepted."""
        result = resolve_selected_scenes(["0", "F11_1"], n_scenes=4, scene_names=self.SCENE_NAMES)
        assert result == [0, 2]

    def test_resolve_selected_scenes_out_of_range_index_raises(self):
        """Index >= ``n_scenes`` raises with a helpful range message."""
        with pytest.raises(SceneSelectionError, match="out of range"):
            resolve_selected_scenes("4", n_scenes=4, scene_names=self.SCENE_NAMES)

    def test_resolve_selected_scenes_negative_index_raises(self):
        """Negative scene indices are rejected with a 'non-negative' message."""
        with pytest.raises(SceneSelectionError, match="non-negative"):
            resolve_selected_scenes("-1", n_scenes=4, scene_names=self.SCENE_NAMES)

    def test_resolve_selected_scenes_unknown_name_raises_with_helpful_message(self):
        """Unknown scene names raise an error listing valid names so the user can fix the input."""
        with pytest.raises(SceneSelectionError) as exc_info:
            resolve_selected_scenes("ZZZ_99", n_scenes=4, scene_names=self.SCENE_NAMES)
        msg = str(exc_info.value)
        assert "ZZZ_99" in msg
        assert "D9_1" in msg

    def test_resolve_selected_scenes_zero_n_scenes_raises(self):
        """``n_scenes=0`` is rejected — caller must supply a positive scene count."""
        with pytest.raises(SceneSelectionError, match="positive"):
            resolve_selected_scenes("0", n_scenes=0, scene_names=[])

    def test_resolve_selected_scenes_only_whitespace_returns_all_indices(self):
        """A whitespace-only argument is treated like an empty string (select all)."""
        result = resolve_selected_scenes("   ", n_scenes=3, scene_names=["a", "b", "c"])
        assert result == [0, 1, 2]

    def test_resolve_selected_scenes_single_scene_file_returns_index_zero(self):
        """A 1-scene file returns ``[0]`` when no explicit selection is given."""
        result = resolve_selected_scenes(None, n_scenes=1, scene_names=["solo"])
        assert result == [0]

    def test_resolve_selected_scenes_long_scene_names_truncated_in_error(self):
        """Error messages for unknown names truncate long lists with an ellipsis."""
        many_names = [f"Scene_{i}" for i in range(50)]
        with pytest.raises(SceneSelectionError) as exc_info:
            resolve_selected_scenes("nope", n_scenes=50, scene_names=many_names)
        assert "..." in str(exc_info.value)
