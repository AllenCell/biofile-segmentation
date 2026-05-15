"""
Tests for BFS2 Streamlit state management (state.py).

Covers _load_last_project_root() and save_last_project_root().
"""

from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.unit
class TestLastProjectRootPersistence:
    """Tests for save_last_project_root / _load_last_project_root round-trip."""

    def test_save_and_load_round_trip(self, tmp_path):
        """Test that saving and loading project root persists across calls."""
        from bfs2.ui.streamlit_app.state import (
            _load_last_project_root,
            save_last_project_root,
        )

        sentinel_file = tmp_path / ".last_project_root"
        project_dir = tmp_path / "my_project"
        project_dir.mkdir()

        with patch("bfs2.ui.streamlit_app.state._LAST_PROJECT_FILE", sentinel_file):
            save_last_project_root(str(project_dir))
            loaded = _load_last_project_root()

        assert loaded == str(project_dir)

    def test_load_returns_none_when_file_missing(self, tmp_path):
        """Test that loading returns None when the persistence file doesn't exist."""
        from bfs2.ui.streamlit_app.state import _load_last_project_root

        sentinel_file = tmp_path / "nonexistent_file"

        with patch("bfs2.ui.streamlit_app.state._LAST_PROJECT_FILE", sentinel_file):
            result = _load_last_project_root()

        assert result is None

    def test_load_returns_none_for_nonexistent_path(self, tmp_path):
        """Test that loading returns None when the stored path no longer exists."""
        from bfs2.ui.streamlit_app.state import (
            _load_last_project_root,
            save_last_project_root,
        )

        sentinel_file = tmp_path / ".last_project_root"
        bogus_path = tmp_path / "deleted_project"

        with patch("bfs2.ui.streamlit_app.state._LAST_PROJECT_FILE", sentinel_file):
            save_last_project_root(str(bogus_path))
            result = _load_last_project_root()

        assert result is None

    def test_load_returns_none_for_empty_file(self, tmp_path):
        """Test that loading returns None when the file is empty."""
        from bfs2.ui.streamlit_app.state import _load_last_project_root

        sentinel_file = tmp_path / ".last_project_root"
        sentinel_file.write_text("")

        with patch("bfs2.ui.streamlit_app.state._LAST_PROJECT_FILE", sentinel_file):
            result = _load_last_project_root()

        assert result is None

    def test_save_overwrites_previous_value(self, tmp_path):
        """Test that saving a new project root overwrites the old one."""
        from bfs2.ui.streamlit_app.state import (
            _load_last_project_root,
            save_last_project_root,
        )

        sentinel_file = tmp_path / ".last_project_root"
        first = tmp_path / "project_a"
        second = tmp_path / "project_b"
        first.mkdir()
        second.mkdir()

        with patch("bfs2.ui.streamlit_app.state._LAST_PROJECT_FILE", sentinel_file):
            save_last_project_root(str(first))
            save_last_project_root(str(second))
            loaded = _load_last_project_root()

        assert loaded == str(second)
