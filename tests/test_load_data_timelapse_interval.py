"""Unit tests for the Load Data timelapse-interval default helper (F32).

The Streamlit widget itself (``render_timelapse_interval_widget``) needs the
Streamlit runtime; this covers the pure ``interval_min_from_metadata`` helper
it composes.
"""

from __future__ import annotations

import pytest


def _import():
    # Lazy import: avoid pulling Streamlit at collection time.
    try:
        from bfs2.ui.streamlit_app.pages.load_data import interval_min_from_metadata
    except ImportError as exc:  # pragma: no cover - import guard
        pytest.skip(f"load_data page unavailable: {exc}")
    return interval_min_from_metadata


@pytest.mark.unit
def test_interval_min_from_metadata_ms_present_normalizes_to_minutes():
    """time_interval_ms is divided by 60000 to yield minutes."""
    helper = _import()
    # 300000 ms = 5 minutes between frames.
    assert helper({"time_interval_ms": 300000}) == pytest.approx(5.0)
    # 60000 ms = 1 minute.
    assert helper({"time_interval_ms": 60000.0}) == pytest.approx(1.0)


@pytest.mark.unit
def test_interval_min_from_metadata_ms_absent_defaults_to_one():
    """Missing/None/empty metadata falls back to 1.0 (per-frame)."""
    helper = _import()
    assert helper({}) == pytest.approx(1.0)
    assert helper(None) == pytest.approx(1.0)
    assert helper({"time_interval_ms": None}) == pytest.approx(1.0)


@pytest.mark.unit
def test_interval_min_from_metadata_non_positive_defaults_to_one():
    """A non-positive interval is treated as unset (1.0 = frames)."""
    helper = _import()
    assert helper({"time_interval_ms": 0}) == pytest.approx(1.0)
    assert helper({"time_interval_ms": -5}) == pytest.approx(1.0)


@pytest.mark.unit
def test_interval_min_from_metadata_unparseable_defaults_to_one():
    """A non-numeric value falls back to 1.0 rather than raising."""
    helper = _import()
    assert helper({"time_interval_ms": "not-a-number"}) == pytest.approx(1.0)
