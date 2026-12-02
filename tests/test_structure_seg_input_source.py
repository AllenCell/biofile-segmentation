"""The Run Structure Segmentation button must honour seg_structure_input_source.

Its private source->folder map lacked every "+ Attenuation" option, so
"Black Ref + Attenuation + Denoised" silently fell back to ``Raw_Crop``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest


@pytest.mark.unit
def test_run_structure_segmentation_action_attenuation_source_resolves_folder(tmp_path, monkeypatch):
    from bfs2.ui.streamlit_app.pages import segment

    scene = tmp_path / "preprocessed" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop" / "S0"
    scene.mkdir(parents=True)
    (tmp_path / "preprocessed" / "Raw_Crop" / "S0").mkdir(parents=True)
    params = {
        "seg_structure_input_source": "Black Ref + Attenuation + Denoised",
        "seg_structure_channels": "0",
        "crop_enabled": "true",
        "seg_structure_model": "megaseg",
    }
    monkeypatch.setattr(segment, "get_params", lambda: params)
    monkeypatch.setattr(segment, "get_state", lambda key, default=None: str(tmp_path))
    fake_st = MagicMock()
    fake_st.error.side_effect = pytest.fail
    monkeypatch.setattr(segment, "st", fake_st)

    seen: list = []

    def fake_batch(*, structure_input_dir, **_kwargs):
        seen.append(structure_input_dir)
        return {"processed": 1, "failed": 0}

    import bfs2.segmentation.structure_segmentation as structure_segmentation

    monkeypatch.setattr(structure_segmentation, "run_structure_segmentation_batch", fake_batch)

    segment.run_structure_segmentation_action(params)

    assert seen == [scene]
