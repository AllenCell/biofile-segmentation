"""The registered segmentation input source follows the preprocessing a project enables.

The registry defaulted ``seg_nuclei_input_source`` to "Raw Denoised" while denoising is
off by default, so a default project segmented from a folder nothing wrote:
"Could not resolve segmentation input source 'Raw Denoised'". The default is now
``auto``, resolved from the enabled chain; an explicit source is used as written.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.utils.folder_naming import AUTO_INPUT_SOURCE, PREPROC_SOURCE_FOLDERS, resolve_seg_input_source

REGISTRY = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}


@pytest.mark.unit
def test_registry_defaults_resolve_to_the_folder_a_default_project_writes():
    assert REGISTRY["seg_nuclei_input_source"] == AUTO_INPUT_SOURCE
    assert REGISTRY["seg_cell_input_source"] == AUTO_INPUT_SOURCE
    assert REGISTRY["denoise_enabled"] == "False"
    label = resolve_seg_input_source(REGISTRY)
    assert label == "Raw (no preprocessing)"
    assert PREPROC_SOURCE_FOLDERS[label] == "Raw"
    assert resolve_seg_input_source(REGISTRY, "seg_cell_input_source") == "Raw (no preprocessing)"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("flags", "nuclei", "cell"),
    [
        ({"denoise_enabled": "True"}, "Raw Denoised", "Raw (no preprocessing)"),
        ({"zatt_enabled": "True"}, "Raw + Attenuation Corrected", "Raw + Attenuation Corrected"),
        (
            {"blackref_enabled": "True", "zatt_enabled": "True", "denoise_enabled": "True"},
            "Fixed Offset + Attenuation + Denoised",
            "Fixed Offset + Attenuation Corrected",
        ),
        (
            {"blackref_enabled": "True", "blackref_mode": "image", "denoise_enabled": "TRUE"},
            "Black Ref Subtracted Denoised",
            "Black Ref Subtracted",
        ),
        ({"blackref_enabled": "False", "blackref_mode": "image"}, "Raw (no preprocessing)", "Raw (no preprocessing)"),
    ],
)
def test_auto_follows_the_enabled_chain(flags, nuclei, cell):
    params = {"seg_nuclei_input_source": "auto", "seg_cell_input_source": "Auto", **flags}
    assert resolve_seg_input_source(params) == nuclei
    assert resolve_seg_input_source(params, "seg_cell_input_source") == cell


@pytest.mark.unit
@pytest.mark.parametrize("explicit", ["Raw Denoised", "Label-Free", "AttenuationCorrected", ""])
def test_an_explicit_or_blank_source_is_returned_as_written(explicit):
    params = {"seg_nuclei_input_source": explicit, "denoise_enabled": "False"}
    assert resolve_seg_input_source(params) == explicit


def _cli_params(**overrides: str) -> dict[str, str]:
    params = dict(REGISTRY)
    params.update(
        {
            "seg_skip_if_exists": "true",
            "anisotropy_ratio": "3.125",
            "nuclei_channel_index": "0",
            "scene": "0",
            "seg_anisotropy_override": "true",
            "seg_anisotropy_override_value": "3.125",
            "seg_gpu_auto_tune": "false",
        }
    )
    params.update(overrides)
    return params


def _project_with(tmp_path: Path, folder: str) -> Path:
    project = tmp_path / "project"
    scene = project / "preprocessed" / folder / "sample_S0"
    scene.mkdir(parents=True)
    (scene / "sample_S0_C0_T0001.tif").touch()
    existing = project / "segmented" / f"{folder}_3d_flows" / "sample_S0"
    existing.mkdir(parents=True)
    (existing / "sample_S0_C0_T0001_cp_masks.tif").touch()  # the mask of the scene's one input file
    return project


@pytest.mark.unit
@pytest.mark.parametrize("cell", ["auto", ""])
@patch("bfs2.cli.run_segmentation")
def test_bfs_batch_segments_a_default_project_from_raw(_run, cell, tmp_path, capsys):
    """A blank cell means the registry default too (it used to abort as a missing value)."""
    from bfs2.cli import BFS2CLI

    project = _project_with(tmp_path, "Raw")
    ok = BFS2CLI()._run_batch_pipeline(
        input_path=str(tmp_path / "sample.nd2"),
        output_dir=str(project),
        stages=["segment"],
        params=_cli_params(seg_nuclei_input_source=cell),
        gpu=False,
        verbose=False,
    )
    out = capsys.readouterr().out
    assert ok is not False, out
    assert "Segmentation input source auto: 'Raw (no preprocessing)'" in out
    assert f"Segmentation input (Raw (no preprocessing)): {project / 'preprocessed' / 'Raw' / 'sample_S0'}" in out


@pytest.mark.unit
@patch("bfs2.cli.run_segmentation")
def test_bfs_batch_keeps_an_explicit_source(_run, tmp_path):
    """An explicit Raw Denoised still means Raw_Denoised, and still fails when nothing wrote it."""
    from bfs2.cli import BFS2CLI

    project = _project_with(tmp_path, "Raw")
    with pytest.raises(FileNotFoundError, match="Could not resolve segmentation input source 'Raw Denoised'"):
        BFS2CLI()._run_batch_pipeline(
            input_path=str(tmp_path / "sample.nd2"),
            output_dir=str(project),
            stages=["segment"],
            params=_cli_params(seg_nuclei_input_source="Raw Denoised"),
            gpu=False,
            verbose=False,
        )


@pytest.mark.unit
def test_run_segmentation_batch_looks_for_the_resolved_source(tmp_path, monkeypatch):
    from bfs2.segmentation import orchestrator

    seen: list[str] = []

    def _find(**kwargs):
        seen.append(kwargs["input_source"])
        return []

    monkeypatch.setattr(orchestrator, "find_all_input_files", _find)
    params = {**REGISTRY, "zatt_enabled": "True", "denoise_enabled": "True"}
    assert orchestrator.run_segmentation_batch(str(tmp_path / "raw"), str(tmp_path / "project"), params) == 0
    assert seen == ["Raw + Attenuation + Denoised"]


def _segment_page():
    import streamlit as st

    from bfs2.ui.streamlit_app.pages import segment

    segment.render_input_model_settings(st.session_state["params"])


def _source_boxes(params: dict, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    at = AppTest.from_function(_segment_page, default_timeout=120)
    at.session_state["params"] = params
    at.run()
    assert not at.exception, at.exception
    return {box.label: box for box in at.selectbox if "Input Source" in box.label}


@pytest.mark.unit
def test_segment_page_offers_auto_and_names_what_it_resolves_to(tmp_path, monkeypatch):
    boxes = _source_boxes(
        {
            "seg_run_nuclei": "True",
            "seg_run_cyto": "True",
            "seg_nuclei_input_source": "auto",
            "denoise_enabled": "True",
        },
        tmp_path,
        monkeypatch,
    )
    nuclei, cell = boxes["Nuclei Input Source"], boxes["Cell Input Source"]
    assert nuclei.value == "auto" and cell.value == "auto"
    assert nuclei.options[0] == "Auto: Raw Denoised"
    assert cell.options[0] == "Auto: Raw (no preprocessing)"


@pytest.mark.unit
def test_segment_page_keeps_an_explicit_source(tmp_path, monkeypatch):
    boxes = _source_boxes(
        {"seg_run_nuclei": "True", "seg_run_cyto": "False", "seg_nuclei_input_source": "Raw Denoised"},
        tmp_path,
        monkeypatch,
    )
    assert boxes["Segmentation Input Source"].value == "Raw Denoised"
