"""The multi-scene CSV batch path must merge the nuclei channels and report the index.

This is the path the Streamlit UI takes for a multi-scene file: it processes every
scene stage-by-stage and never calls ``_process_single_raw_file``, so it has to run
the dual-nuclei merge itself.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.preprocessing import orchestrator


def _write_scene(scene_dir: Path, channels: tuple[int, ...], n_timepoints: int = 1, fill: int = 100) -> None:
    """Write per-channel, per-timepoint TIFFs for one scene folder."""
    scene_dir.mkdir(parents=True, exist_ok=True)
    for tp in range(1, n_timepoints + 1):
        for ch in channels:
            tifffile.imwrite(
                str(scene_dir / f"{scene_dir.name}_C{ch}_T{tp:04d}.tif"),
                np.full((2, 4, 4), fill, dtype=np.uint16),
                compression="zlib",
                metadata={"axes": "ZYX"},
            )


@pytest.fixture
def csv_batch_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, dict[str, str]]:
    """Two scenes of one file, with the extraction stage stubbed out."""
    csv_path = tmp_path / "filelist.csv"
    pd.DataFrame(
        [
            {"path": str(tmp_path / "exp.nd2"), "scene_index": 0},
            {"path": str(tmp_path / "exp.nd2"), "scene_index": 1},
        ]
    ).to_csv(csv_path, index=False)

    output_dir = tmp_path / "preprocessed"
    # Pretend extraction already wrote both nuclei channels for both scenes.
    for scene in ("exp_S0", "exp_S1"):
        _write_scene(output_dir / "Raw" / scene, channels=(0, 1, 2))

    monkeypatch.setattr(orchestrator, "_process_single_stage", lambda **kwargs: {"success": True})

    params = {
        "nuclei_merge_enabled": "True",
        "nuclei_channel_index": "0",
        "nuclei_channel_index_secondary": "2",
        "channel_count": "3",
        "parallel_scenes": "1",
        "gpu_devices": "",
        "gpu_auto_tune": "False",
    }
    return csv_path, output_dir, params


def _run_batch(csv_path: Path, output_dir: Path, params: dict[str, str]) -> dict:
    """Run the CSV batch path with every correction stage disabled."""
    return orchestrator._process_csv_batch(
        csv_path=csv_path,
        output_dir=output_dir,
        params=params,
        black_reference=False,
        black_reference_mode="offset",
        black_reference_offset=0,
        black_reference_path=None,
        z_attenuation=False,
        z_attenuation_model="exp",
        denoise=False,
        denoise_model="denoise_cyto3",
    )


@pytest.mark.unit
def test_csv_batch_merges_both_nuclei_channels(csv_batch_setup) -> None:
    """Every scene gets a merged channel TIFF, and the index is reported upward."""
    csv_path, output_dir, params = csv_batch_setup

    result = _run_batch(csv_path, output_dir, params)

    assert result["merged_nuclei_channel_index"] == 3
    assert result["nuclei_merge_method"] == "sum"
    assert "dual_nuclei_merge" in result["stages_run"]
    for scene in ("exp_S0", "exp_S1"):
        merged = list((output_dir / "Raw" / scene).glob("*_C3_T*.tif"))
        assert len(merged) == 1, f"{scene} missing merged channel"
        assert tifffile.imread(str(merged[0])).max() == 200


@pytest.mark.unit
def test_csv_batch_injects_both_nuclei_channels_into_stage_lists(csv_batch_setup) -> None:
    """A stage channel list that omits the secondary nuclei channel gets it added."""
    csv_path, output_dir, params = csv_batch_setup
    params["denoise_channels"] = "0"

    _run_batch(csv_path, output_dir, params)

    assert params["denoise_channels"] == "0,2"


@pytest.mark.unit
def test_csv_batch_reports_no_merge_when_disabled(csv_batch_setup) -> None:
    """Single-nuclei runs must not report a merged channel."""
    csv_path, output_dir, params = csv_batch_setup
    params["nuclei_merge_enabled"] = "False"

    result = _run_batch(csv_path, output_dir, params)

    assert "merged_nuclei_channel_index" not in result
    assert not list((output_dir / "Raw" / "exp_S0").glob("*_C3_T*.tif"))


@pytest.mark.unit
def test_ensure_dual_nuclei_injects_channels_to_process() -> None:
    """A channel selection omitting the secondary nuclei channel gets it added.

    channels_to_process gates raw extraction, so without this the merge has only
    one channel on disk to combine.
    """
    params = {
        "nuclei_merge_enabled": "True",
        "nuclei_channel_index": "0",
        "nuclei_channel_index_secondary": "2",
        "channels_to_process": "0",
    }
    orchestrator._ensure_dual_nuclei_stage_channels(params)
    assert params["channels_to_process"] == "0,2"


@pytest.mark.unit
def test_ensure_dual_nuclei_leaves_none_sentinel_alone() -> None:
    """The explicit "none" sentinel (process no channels) is not overridden."""
    params = {
        "nuclei_merge_enabled": "True",
        "nuclei_channel_index": "0",
        "nuclei_channel_index_secondary": "2",
        "channels_to_process": "none",
    }
    orchestrator._ensure_dual_nuclei_stage_channels(params)
    assert params["channels_to_process"] == "none"


@pytest.mark.unit
def test_process_single_stage_extracts_both_nuclei_channels(tmp_path, monkeypatch) -> None:
    """A CSV row selecting only the primary nuclei channel still extracts the secondary.

    The per-row override is applied inside _process_single_stage, so the injection
    has to run after it — otherwise extraction drops C2 and the merge starves.
    """
    captured: dict[str, str] = {}

    def _fake_extract(*, raw_path, output_dir, params, scenes, apply_offset, br_image):
        captured.update(params)
        return None

    monkeypatch.setattr(
        "bfs2.preprocessing.raw_extraction.extract_scenes_to_tiff",
        _fake_extract,
    )

    row = pd.Series({"path": str(tmp_path / "exp.nd2"), "scene_index": 0, "channels": "0"})
    result = orchestrator._process_single_stage(
        row=row,
        path_col="path",
        output_dir=tmp_path / "preprocessed",
        params={
            "nuclei_merge_enabled": "True",
            "nuclei_channel_index": "0",
            "nuclei_channel_index_secondary": "2",
            "channel_count": "3",
            "raw_skip_if_exists": "False",
        },
        stage="extraction",
        black_reference=False,
        black_reference_mode="offset",
        black_reference_offset=0,
        black_reference_path=None,
        z_attenuation=False,
        z_attenuation_model="exp",
        denoise=False,
        denoise_model="denoise_cyto3",
    )

    assert result["success"] is True
    assert captured["channels_to_process"] == "0,2"
