"""A 2-D file's unknown Z spacing must reach the params as blank, never as "None".

A 2-D CZI reports ``voxel_size_z_um = None``. The Load Data metadata sync checked
only that the key was present and then called ``str()``, which stored the literal
string "None" in ``voxel_z_um`` -- a value that is neither a measurement nor blank,
so it survives into the project CSV and fails wherever Z spacing is parsed.
"""

from __future__ import annotations

import pytest

from bfs2.ui.streamlit_app.pages import load_data

pytestmark = pytest.mark.unit


def _sync(monkeypatch, meta, params=None):
    written: dict[str, str] = {}
    monkeypatch.setattr(load_data, "get_state", lambda key: meta if key == "bio_metadata" else None)
    monkeypatch.setattr(load_data, "get_params", lambda: dict(params or {}))
    monkeypatch.setattr(load_data, "set_param", lambda key, value: written.__setitem__(key, value))
    load_data.sync_metadata_to_params()
    return written


def test_sync_metadata_clears_the_previous_files_z_spacing_for_a_2d_file(monkeypatch):
    """3-D file (Z 0.3) then a 2-D file: 0.3 must not survive as the 2-D file's spacing.

    Skipping the write kept the earlier file's value -- a real-looking number that
    measures nothing about this file -- and str(None) stored "None". Blank is how
    this codebase says "unknown".
    """
    written = _sync(
        monkeypatch,
        {"channels": [], "num_channels": 0, "voxel_size_x_um": 1.083, "voxel_size_z_um": None},
        {"voxel_xy_um": "0.145", "voxel_z_um": "0.3", "anisotropy_ratio": "2.0689655172413794"},
    )

    assert written.get("voxel_xy_um") == "1.083"
    assert written.get("voxel_z_um") == "", f"voxel_z_um={written.get('voxel_z_um')!r} for an unknown Z spacing"
    assert written.get("anisotropy_ratio") == "", "a ratio derived from the previous file's Z must not survive"


def test_sync_metadata_still_writes_a_real_z_spacing(monkeypatch):
    written = _sync(monkeypatch, {"channels": [], "num_channels": 0, "voxel_size_x_um": 0.145, "voxel_size_z_um": 0.3})

    assert written["voxel_z_um"] == "0.3"
