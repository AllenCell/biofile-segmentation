"""Unit tests for orchestrator geff-export failure surfacing (_export_position_geff)."""

from __future__ import annotations

import builtins
import json
import logging

import pytest

from bfs2.tracking.orchestrator import _export_position_geff

_MINIMAL_TRACKING_DATA = {
    "tracks": {
        "1": [
            {
                "timepoint": 0,
                "object_id": 1,
                "centroid": [1.0, 2.0, 3.0],
                "track_id": 1,
                "parent_id": None,
            }
        ]
    },
    "next_track_id": 2,
}


@pytest.mark.unit
def test_export_position_geff_success_returns_none(tmp_path):
    """A valid tracking_data.json exports to a geff store and returns None."""
    pytest.importorskip("geff")  # CI's lightweight env omits geff; skip the real-write path
    json_path = tmp_path / "tracking_data.json"
    json_path.write_text(json.dumps(_MINIMAL_TRACKING_DATA))
    geff_path = tmp_path / "tracking_graph.geff"

    error = _export_position_geff(json_path, geff_path, voxel_xy_um=0.1, voxel_z_um=0.5)

    assert error is None
    assert geff_path.exists()


@pytest.mark.unit
def test_export_position_geff_missing_json_returns_error(tmp_path, caplog):
    """A missing tracking_data.json is surfaced as a logged ERROR and message."""
    json_path = tmp_path / "tracking_data.json"  # never created
    geff_path = tmp_path / "tracking_graph.geff"

    with caplog.at_level(logging.ERROR):
        error = _export_position_geff(json_path, geff_path, voxel_xy_um=None, voxel_z_um=None)

    assert error is not None
    assert "nothing to export" in error
    assert not geff_path.exists()
    assert any(record.levelno == logging.ERROR for record in caplog.records)


@pytest.mark.unit
def test_export_position_geff_import_error_is_actionable(tmp_path, caplog, monkeypatch):
    """When geff is not installed, the error names the package and the install fix."""
    json_path = tmp_path / "tracking_data.json"
    json_path.write_text(json.dumps(_MINIMAL_TRACKING_DATA))
    geff_path = tmp_path / "tracking_graph.geff"

    real_import = builtins.__import__

    def _fail_geff_import(name, *args, **kwargs):
        if name == "geff" or name.startswith("geff."):
            raise ImportError("No module named 'geff'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fail_geff_import)

    with caplog.at_level(logging.ERROR):
        error = _export_position_geff(json_path, geff_path, voxel_xy_um=None, voxel_z_um=None)

    assert error is not None
    assert "not installed" in error
    assert "pip install geff" in error
    assert any(record.levelno == logging.ERROR for record in caplog.records)


@pytest.mark.unit
def test_export_position_geff_invalid_data_returns_error(tmp_path, caplog):
    """A malformed tracking_data.json surfaces a logged ERROR rather than raising."""
    json_path = tmp_path / "tracking_data.json"
    json_path.write_text("{ this is not valid json")
    geff_path = tmp_path / "tracking_graph.geff"

    with caplog.at_level(logging.ERROR):
        error = _export_position_geff(json_path, geff_path, voxel_xy_um=None, voxel_z_um=None)

    assert error is not None
    assert "failed" in error
    assert any(record.levelno == logging.ERROR for record in caplog.records)
