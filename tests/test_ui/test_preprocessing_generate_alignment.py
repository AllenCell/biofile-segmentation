"""Unit tests for the preprocessing page's bead-alignment helper.

Exercises ``run_generate_alignment`` (the pure, Streamlit-free helper behind the
"Generate alignment matrix from bead stack" button) without a running Streamlit
session: ``generate_channel_alignment`` is stubbed so we assert only the input
resolution (bead path, moving FL channels, voxel spacing, out path) and the
fail-loud behaviour.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.ui.streamlit_app.pages import preprocessing as page


@pytest.mark.unit
def test_run_generate_alignment_resolves_channels_voxel_and_out_path(tmp_path, monkeypatch):
    """Resolves moving FL channels + voxel + out path from params and calls the generator."""
    captured: dict = {}

    def _stub(bead_path, out_json_path, **kwargs):
        captured["bead_path"] = bead_path
        captured["out_json_path"] = out_json_path
        captured["kwargs"] = kwargs
        return {"channels": ["488", "640"], "bf_channel": "TL", "out_path": str(out_json_path)}

    monkeypatch.setattr(page, "generate_channel_alignment", _stub)

    params = {
        "bead_path": "/data/beads/3500001234.nd2",
        "ch0_name": "TL",
        "ch1_name": "488",
        "ch2_name": "640",
        "voxel_z_um": "0.5",
        "voxel_xy_um": "0.16",
    }
    summary = page.run_generate_alignment(tmp_path, params)

    assert captured["bead_path"] == "/data/beads/3500001234.nd2"
    assert captured["out_json_path"] == tmp_path / "configs" / "channel_alignment.json"
    kwargs = captured["kwargs"]
    # Only the FL channels (488=cyto, 640=nuclei) move; brightfield TL is the reference.
    assert kwargs["moving_channels"] == ["488", "640"]
    assert kwargs["channel_names"] == ["TL", "488", "640"]
    assert kwargs["transform_kind"] == "translation"
    assert kwargs["voxel_um"] == (0.5, 0.16, 0.16)
    assert summary["out_path"] == str(tmp_path / "configs" / "channel_alignment.json")


@pytest.mark.unit
def test_run_generate_alignment_no_bead_path_raises(tmp_path, monkeypatch):
    """Fail loud: no bead_path param and no beads_source sidecar -> ValueError, generator not called."""
    monkeypatch.setattr(
        page,
        "generate_channel_alignment",
        lambda *a, **k: pytest.fail("generate_channel_alignment must not be called without a bead path"),
    )
    params = {"ch0_name": "TL", "ch1_name": "488"}
    with pytest.raises(ValueError, match="No bead stack path"):
        page.run_generate_alignment(tmp_path, params)


@pytest.mark.unit
def test_run_generate_alignment_no_moving_channels_raises(tmp_path, monkeypatch):
    """Fail loud: bead path resolves but no FL channels among ch{i}_name -> ValueError."""
    monkeypatch.setattr(
        page,
        "generate_channel_alignment",
        lambda *a, **k: pytest.fail("generate_channel_alignment must not be called with no moving channels"),
    )
    params = {"bead_path": "/data/beads.nd2", "ch0_name": "TL", "ch1_name": "Dummy"}
    with pytest.raises(ValueError, match="No moving fluorescence channels"):
        page.run_generate_alignment(tmp_path, params)


@pytest.mark.unit
def test_resolve_bead_path_reads_beads_source_sidecar(tmp_path):
    """Falls back to <barcode>.beads_source.json when the bead_path param is absent."""
    import json

    project = tmp_path / "3500009999"
    project.mkdir()
    sidecar = project / f"{project.name}.beads_source.json"
    sidecar.write_text(json.dumps({"linux": "/mnt/beads/x.nd2", "windows": "Z:/beads/x.nd2"}))

    resolved = page._resolve_bead_path(project, {"ch0_name": "TL"})
    assert resolved in ("/mnt/beads/x.nd2", "Z:/beads/x.nd2")
