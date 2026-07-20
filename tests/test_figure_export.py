"""Unit tests for Data Viewer figure export helpers (bfs2.analytics.figure_export)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import plotly.graph_objects as go
import pytest

from bfs2.analytics.figure_export import (
    default_export_dir,
    export_figure_html,
    export_figure_image,
)

_HAS_KALEIDO = importlib.util.find_spec("kaleido") is not None


def _figure() -> go.Figure:
    return go.Figure(data=[go.Scatter(x=[0, 1, 2], y=[1, 3, 2])])


@pytest.mark.unit
def test_default_export_dir_uses_visualizations_exports_convention():
    """Test that default_export_dir nests visualizations/exports under the root."""
    assert default_export_dir("/proj") == Path("/proj") / "visualizations" / "exports"


@pytest.mark.unit
def test_export_figure_html_writes_standalone_plotly_file(tmp_path):
    """Test that export_figure_html writes a file whose contents reference plotly."""
    out = export_figure_html(_figure(), tmp_path / "exports", "chart")

    assert out == tmp_path / "exports" / "chart.html"
    assert out.exists()
    contents = out.read_text(encoding="utf-8")
    assert "plotly" in contents.lower()


@pytest.mark.unit
def test_export_figure_html_accepts_dict_input(tmp_path):
    """Test that export_figure_html coerces a figure dict into a Figure."""
    out = export_figure_html(_figure().to_dict(), tmp_path, "from_dict")

    assert out.exists()
    assert "plotly" in out.read_text(encoding="utf-8").lower()


@pytest.mark.unit
def test_export_figure_html_creates_missing_directories(tmp_path):
    """Test that export_figure_html creates nested out_dir parents."""
    nested = tmp_path / "a" / "b" / "c"
    out = export_figure_html(_figure(), nested, "deep")

    assert out.exists()
    assert out.parent == nested


@pytest.mark.unit
@pytest.mark.skipif(_HAS_KALEIDO, reason="kaleido installed; covers the None-degrade path only")
def test_export_figure_image_returns_none_when_kaleido_missing(tmp_path):
    """Test that export_figure_image returns None (no raise) when kaleido is absent."""
    result = export_figure_image(_figure(), tmp_path, "img", fmt="png")

    assert result is None


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_KALEIDO, reason="requires kaleido for static image export")
def test_export_figure_image_writes_png_when_kaleido_available(tmp_path):
    """Test that export_figure_image writes a PNG when kaleido is available."""
    out = export_figure_image(_figure(), tmp_path / "exports", "img", fmt="png")

    assert out == tmp_path / "exports" / "img.png"
    assert out.exists()
    assert out.stat().st_size > 0


@pytest.mark.unit
def test_export_figure_image_rejects_unsupported_format(tmp_path):
    """Test that export_figure_image raises ValueError for an unsupported format."""
    with pytest.raises(ValueError, match="png.*svg"):
        export_figure_image(_figure(), tmp_path, "img", fmt="pdf")


@pytest.mark.unit
def test_export_figure_html_traversal_basename_stays_inside_out_dir(tmp_path):
    """Test that a "../x" basename cannot escape out_dir."""
    out_dir = tmp_path / "exports"
    out = export_figure_html(_figure(), out_dir, "../escape")

    assert out == out_dir / "escape.html"
    assert out.parent == out_dir
    assert not (tmp_path / "escape.html").exists()


@pytest.mark.unit
def test_export_figure_html_absolute_basename_stays_inside_out_dir(tmp_path):
    """Test that an absolute basename is reduced to its filename component."""
    out_dir = tmp_path / "exports"
    out = export_figure_html(_figure(), out_dir, "/etc/passwd")

    assert out == out_dir / "passwd.html"
    assert out.parent == out_dir


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["", "..", "../.."])
def test_export_figure_html_rejects_empty_or_traversal_basename(tmp_path, bad):
    """Test that empty/dot/traversal-only basenames raise ValueError."""
    with pytest.raises(ValueError, match="basename"):
        export_figure_html(_figure(), tmp_path, bad)
