"""Tests for bfs2.cli_launcher._find_install_root()."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest


@pytest.mark.unit
class TestFindInstallRoot:
    """Tests for _find_install_root detection logic."""

    def test_case1_dot_venv_sibling(self, tmp_path, monkeypatch):
        """Case 1: script lives next to a .venv directory."""
        (tmp_path / ".venv").mkdir()
        fake_script = tmp_path / "cli_launcher.py"
        fake_script.touch()

        import bfs2.cli_launcher as m

        monkeypatch.setattr(m, "__file__", str(fake_script))
        result = m._find_install_root()
        assert result == tmp_path

    def test_case3_venv_ancestor_detected(self, tmp_path, monkeypatch):
        """Case 3: script is inside .venv/Lib/site-packages/bfs2/ — returns project root."""
        venv_dir = tmp_path / ".venv"
        site_packages = venv_dir / "Lib" / "site-packages" / "bfs2"
        site_packages.mkdir(parents=True)
        fake_script = site_packages / "cli_launcher.py"
        fake_script.touch()

        import bfs2.cli_launcher as m

        monkeypatch.setattr(m, "__file__", str(fake_script))
        result = m._find_install_root()
        assert result == tmp_path

    def test_fallback_when_no_venv_found(self, tmp_path, monkeypatch):
        """Fallback: emits warning and returns cwd when no .venv ancestor found."""
        orphan_dir = tmp_path / "orphan"
        orphan_dir.mkdir()
        fake_script = orphan_dir / "cli_launcher.py"
        fake_script.touch()

        import bfs2.cli_launcher as m

        monkeypatch.setattr(m, "__file__", str(fake_script))
        monkeypatch.chdir(tmp_path)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = m._find_install_root()

        assert result == tmp_path
        assert len(caught) == 1
        assert "Could not detect BFS2 install root" in str(caught[0].message)
