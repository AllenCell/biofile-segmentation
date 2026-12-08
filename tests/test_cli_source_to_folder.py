"""Tests for Fix A — `_source_to_folder` resolver completeness in bfs2/cli.py.

The orchestrator can emit preprocessed/Raw_AttenuationCorrected/ when z-att runs
on raw input (no FixedOffset / no BlackRef correction). Before the fix, the CLI
segment resolver had no entry for that label and produced a cryptic
``Could not resolve segmentation input source ... Expected a preprocessed folder
matching ''`` error. These tests guard the two new entries and the
literal-folder-name fallback.

Strategy: use ``seg_skip_if_exists=true`` + pre-created output dir so the
resolver path runs to completion but the deep param-validation that follows
segmentation is short-circuited. We capture the resolved input via stdout
("Segmentation input (<label>): <path>") to verify the dict lookup hit.
"""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import pytest


def _load_default_params() -> dict[str, str]:
    csv_path = Path(__file__).resolve().parents[1] / "bfs2/config/processing_parameters.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        return {row["Parameter"]: row["Value"] for row in csv.DictReader(handle)}


def _segment_params(**overrides: str) -> dict[str, str]:
    """Build a minimally-valid set of CLI segment params (skip-if-exists path)."""
    params = _load_default_params()
    params.update(
        {
            "seg_nuclei_input_source": "Raw + Attenuation Corrected",
            "seg_skip_if_exists": "true",
            "seg_use_cropped": "false",
            "crop_enabled": "false",
            "seg_structure_enable": "false",
            "anisotropy_ratio": "3.125",
            "nuclei_channel_index": "0",
            "scene": "0",
            "seg_nuclei_flow_threshold": "0.0",
            "seg_nuclei_cellprob_threshold": "0.0",
            "seg_nuclei_min_size": "100",
            "seg_nuclei_stitch_threshold": "0.0",
            "seg_anisotropy_override": "true",
            "seg_anisotropy_override_value": "3.125",
            "seg_gpu_slots_per_device": "1",
            "seg_gpu_auto_tune": "false",
            "seg_run_nuclei": "true",
            "seg_run_cyto": "false",
            "seg_method": "3d_flows",
        }
    )
    params.update(overrides)
    return params


def _build_canonical_scene(scene_root: Path) -> Path:
    scene_dir = scene_root / "sample_S0"
    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / "sample_S0_C0_T0001.tif").touch()
    return scene_dir


def _build_existing_seg_output(project_root: Path, base: str) -> None:
    """Pre-create a segmentation output dir so seg_skip_if_exists fires."""
    out = project_root / "segmented" / f"{base}_3d_flows" / "sample_S0"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample_S0_C0_T0001_cp_masks.tif").touch()  # the mask of the scene's one input file


@pytest.mark.unit
@patch("bfs2.cli.run_segmentation")
def test_source_to_folder_resolves_raw_attenuation_corrected(mock_run_seg, tmp_path, capsys):
    """`Raw + Attenuation Corrected` label must resolve to Raw_AttenuationCorrected/."""
    from bfs2.cli import BFS2CLI

    project_root = tmp_path / "project"
    raw_attn = project_root / "preprocessed" / "Raw_AttenuationCorrected"
    _build_canonical_scene(raw_attn)
    _build_existing_seg_output(project_root, "Raw_AttenuationCorrected")

    cli = BFS2CLI()
    cli._run_batch_pipeline(
        input_path=str(tmp_path / "sample.nd2"),
        output_dir=str(project_root),
        stages=["segment"],
        params=_segment_params(),
        gpu=False,
        verbose=False,
    )
    out = capsys.readouterr().out
    assert "Segmentation input (Raw + Attenuation Corrected)" in out
    assert "Raw_AttenuationCorrected" in out


@pytest.mark.unit
@patch("bfs2.cli.run_segmentation")
def test_source_to_folder_resolves_raw_attenuation_denoised(mock_run_seg, tmp_path, capsys):
    """`Raw + Attenuation + Denoised` label must resolve to the denoised variant."""
    from bfs2.cli import BFS2CLI

    project_root = tmp_path / "project"
    denoised = project_root / "preprocessed" / "Raw_AttenuationCorrected_Denoised"
    _build_canonical_scene(denoised)
    _build_existing_seg_output(project_root, "Raw_AttenuationCorrected_Denoised")

    cli = BFS2CLI()
    cli._run_batch_pipeline(
        input_path=str(tmp_path / "sample.nd2"),
        output_dir=str(project_root),
        stages=["segment"],
        params=_segment_params(seg_nuclei_input_source="Raw + Attenuation + Denoised"),
        gpu=False,
        verbose=False,
    )
    out = capsys.readouterr().out
    assert "Segmentation input (Raw + Attenuation + Denoised)" in out
    assert "Raw_AttenuationCorrected_Denoised" in out


@pytest.mark.unit
@patch("bfs2.cli.run_segmentation")
def test_source_to_folder_literal_folder_name_fallback(mock_run_seg, tmp_path, capsys):
    """A literal subdirectory name (e.g. `AttenuationCorrected`) resolves via fallback.

    Issue #8 reported a user CSV with ``seg_nuclei_input_source=AttenuationCorrected``
    that crashed with an empty-target-folder error. The fallback accepts literal
    folder names that match an actual subdirectory under preprocessed/.
    """
    from bfs2.cli import BFS2CLI

    project_root = tmp_path / "project"
    literal = project_root / "preprocessed" / "AttenuationCorrected"
    _build_canonical_scene(literal)
    _build_existing_seg_output(project_root, "AttenuationCorrected")

    cli = BFS2CLI()
    cli._run_batch_pipeline(
        input_path=str(tmp_path / "sample.nd2"),
        output_dir=str(project_root),
        stages=["segment"],
        params=_segment_params(seg_nuclei_input_source="AttenuationCorrected"),
        gpu=False,
        verbose=False,
    )
    out = capsys.readouterr().out
    assert "Segmentation input (AttenuationCorrected)" in out


@pytest.mark.unit
def test_source_to_folder_unknown_label_without_folder_still_fails(tmp_path):
    """Bogus labels with no matching folder must still raise FileNotFoundError."""
    from bfs2.cli import BFS2CLI

    project_root = tmp_path / "project"
    (project_root / "preprocessed").mkdir(parents=True)

    cli = BFS2CLI()
    with pytest.raises(FileNotFoundError, match="Could not resolve segmentation input source"):
        cli._run_batch_pipeline(
            input_path=str(tmp_path / "sample.nd2"),
            output_dir=str(project_root),
            stages=["segment"],
            params=_segment_params(seg_nuclei_input_source="ThisDoesNotExist"),
            gpu=False,
            verbose=False,
        )


@pytest.mark.unit
@patch("bfs2.cli.run_segmentation")
def test_crop_fallback_folder_drives_the_segmentation_output_name(mock_run_seg, tmp_path, capsys):
    """The output folder must name the crop variant that was actually read.

    The resolver accepts `fallback_name` — the OTHER crop variant — so with both
    CSV crop flags false it happily selects `<X>_Crop`. `use_cropped` stayed
    false, so it read `preprocessed/<X>_Crop` and wrote `segmented/<X>_3d_flows`.
    `_resolve_features_raw_dir` maps a segmentation folder back to
    `preprocessed/<variant>`, so that mismatch hands the features stage a
    different variant's images.

    On the pre-fix tree this fails earlier than the assertions: the wrong output
    name misses the pre-created directory, so skip-if-exists never fires and the
    run falls through to the deep param validation these tests short-circuit.
    """
    from bfs2.cli import BFS2CLI

    project_root = tmp_path / "project"
    # Only the CROP variant exists; both crop flags are false.
    cropped = project_root / "preprocessed" / "Raw_AttenuationCorrected_Crop"
    _build_canonical_scene(cropped)
    _build_existing_seg_output(project_root, "Raw_AttenuationCorrected_Crop")

    cli = BFS2CLI()
    cli._run_batch_pipeline(
        input_path=str(tmp_path / "sample.nd2"),
        output_dir=str(project_root),
        stages=["segment"],
        params=_segment_params(seg_use_cropped="false", crop_enabled="false"),
        gpu=False,
        verbose=False,
    )
    out = capsys.readouterr().out
    assert "preprocessed/Raw_AttenuationCorrected_Crop" in out.replace("\\", "/")
    assert "segmented/Raw_AttenuationCorrected_Crop_3d_flows" in out.replace("\\", "/"), (
        f"output dir does not name the crop variant that was read:\n{out}"
    )
