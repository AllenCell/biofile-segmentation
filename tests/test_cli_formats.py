"""Tests for the `bfs formats` CLI command."""

from __future__ import annotations

import pytest

from bfs2.cli import BFS2CLI


@pytest.mark.unit
def test_formats_lists_native_and_plugin_backed_formats(capsys):
    """Test that `bfs formats` reports native formats and install state."""
    BFS2CLI().formats()
    out = capsys.readouterr().out

    assert "Supported input formats" in out
    # Native formats need no plugin.
    for ext in (".nd2", ".czi", ".ome.tiff"):
        assert ext in out
    # Opt-in extras are named with the command that enables them.
    assert "bfs2[bioformats]" in out
    assert "pip install" in out
    assert "Installed bioio reader plugins:" in out


@pytest.mark.unit
def test_formats_warns_about_bioformats_licence_when_not_installed(capsys, monkeypatch):
    """Test that the GPL/JVM caveat shows only while Bio-Formats is absent."""
    from bfs2.io import formats as fmt

    monkeypatch.setattr(fmt, "_reader_installed", lambda ext: False)
    BFS2CLI().formats()
    out = capsys.readouterr().out
    assert "GPL-licensed" in out
    assert "Java" in out


@pytest.mark.unit
def test_formats_reports_no_plugins_without_bioio(capsys, monkeypatch):
    """Test that the command still runs when bioio is unavailable."""
    from bfs2.io import formats as fmt

    monkeypatch.setattr(fmt, "describe_installed_plugins", lambda: [])
    BFS2CLI().formats()
    out = capsys.readouterr().out
    assert "none detected" in out
