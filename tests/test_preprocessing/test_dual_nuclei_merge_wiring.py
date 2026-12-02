"""Tests for dual nuclei merge wiring: index resolution and merge-on-final-output."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.config.params_io import (
    dual_nuclei_channels,
    resolve_merged_nuclei_channel_index,
)
from bfs2.preprocessing import orchestrator
from bfs2.preprocessing.orchestrator import _run_dual_nuclei_merge


def _dual_params(**overrides: str) -> dict[str, str]:
    """Params for a 3-channel dual nuclei run (primary C0, secondary C2)."""
    params = {
        "nuclei_merge_enabled": "True",
        "nuclei_channel_index": "0",
        "nuclei_channel_index_secondary": "2",
        "channel_count": "3",
    }
    params.update(overrides)
    return params


def _write_scene(scene_dir: Path, channels: tuple[int, ...], n_timepoints: int = 2, fill: int = 100) -> None:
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


@pytest.mark.unit
def test_dual_nuclei_channels_requires_two_distinct_channels() -> None:
    """Merge flag alone is not enough — both nuclei channels must be set and differ."""
    assert dual_nuclei_channels(_dual_params()) == (0, 2)
    assert dual_nuclei_channels(_dual_params(nuclei_merge_enabled="False")) is None
    assert dual_nuclei_channels(_dual_params(nuclei_channel_index_secondary="-1")) is None
    assert dual_nuclei_channels(_dual_params(nuclei_channel_index_secondary="0")) is None
    assert dual_nuclei_channels(_dual_params(nuclei_channel_index="")) is None
    # A spreadsheet writes 2 as 2.0; 2.5 names no channel, and is not truncated to C2.
    decimal = _dual_params(nuclei_channel_index="0.0", nuclei_channel_index_secondary="2.0")
    assert dual_nuclei_channels(decimal) == (0, 2)
    assert dual_nuclei_channels(_dual_params(nuclei_channel_index_secondary="2.5")) is None


@pytest.mark.unit
def test_resolve_merged_index_returns_none_when_not_dual() -> None:
    """Single-nuclei runs must keep routing to nuclei_channel_index."""
    assert resolve_merged_nuclei_channel_index(_dual_params(nuclei_merge_enabled="False")) is None


@pytest.mark.unit
def test_resolve_merged_index_derives_first_slot_above_real_channels() -> None:
    """Without a recorded index, derive the slot the merge writes (channel_count)."""
    assert resolve_merged_nuclei_channel_index(_dual_params()) == 3


@pytest.mark.unit
def test_resolve_merged_index_prefers_recorded_value() -> None:
    """A recorded index at or above the derived bound wins, so re-runs stay put.

    5 is where a previous label-free-enabled run would have put the merge; the
    merged TIFFs already exist there, so keep using it.
    """
    params = _dual_params(merged_nuclei_channel_index="5")
    assert resolve_merged_nuclei_channel_index(params) == 5


@pytest.mark.unit
def test_resolve_merged_index_rejects_recorded_value_inside_real_channels() -> None:
    """A recorded index that a grown channel layout turned into a real channel is rejected.

    Honoring it would make the merge treat that real channel's TIFFs as
    already-merged output and segment unrelated signal as nuclei.
    """
    params = _dual_params(merged_nuclei_channel_index="3", channel_count="4")
    assert resolve_merged_nuclei_channel_index(params) == 4


@pytest.mark.unit
def test_resolve_merged_index_rejects_recorded_label_free_reserved_slot() -> None:
    """A recorded index inside label-free's two reserved slots is rejected too."""
    params = _dual_params(merged_nuclei_channel_index="3", label_free_enabled="True")
    assert resolve_merged_nuclei_channel_index(params) == 5


@pytest.mark.unit
def test_resolve_merged_index_rederives_when_recorded_collides() -> None:
    """A recorded index equal to a real nuclei channel is stale — re-derive."""
    params = _dual_params(
        nuclei_channel_index_secondary="3",
        channel_count="4",
        merged_nuclei_channel_index="3",
    )
    assert resolve_merged_nuclei_channel_index(params) == 4


@pytest.mark.unit
def test_run_dual_nuclei_merge_writes_merged_channel(tmp_path: Path) -> None:
    """Merge writes the synthetic channel and reports its index and method."""
    final_output = tmp_path / "Raw_Denoised"
    _write_scene(final_output / "exp_S0", channels=(0, 1, 2), fill=100)
    stages_run: list[str] = []

    merged_idx, method = _run_dual_nuclei_merge(final_output, _dual_params(), stages_run)

    assert (merged_idx, method) == (3, "sum")
    assert stages_run == ["dual_nuclei_merge"]
    merged_files = sorted((final_output / "exp_S0").glob("*_C3_T*.tif"))
    assert len(merged_files) == 2
    assert tifffile.imread(str(merged_files[0])).max() == 200


@pytest.mark.unit
def test_run_dual_nuclei_merge_skipped_when_disabled(tmp_path: Path) -> None:
    """With the merge flag off, no synthetic channel is written."""
    final_output = tmp_path / "Raw_Denoised"
    _write_scene(final_output / "exp_S0", channels=(0, 1, 2))
    stages_run: list[str] = []

    merged_idx, method = _run_dual_nuclei_merge(final_output, _dual_params(nuclei_merge_enabled="False"), stages_run)

    assert (merged_idx, method) == (None, None)
    assert stages_run == []
    assert not list((final_output / "exp_S0").glob("*_C3_T*.tif"))


@pytest.mark.unit
def test_run_dual_nuclei_merge_reports_none_when_secondary_missing(tmp_path: Path) -> None:
    """A missing secondary channel on disk must not be reported as a merged run."""
    final_output = tmp_path / "Raw_Denoised"
    _write_scene(final_output / "exp_S0", channels=(0, 1))
    stages_run: list[str] = []

    merged_idx, method = _run_dual_nuclei_merge(final_output, _dual_params(), stages_run)

    assert (merged_idx, method) == (None, None)
    assert stages_run == []


@pytest.mark.unit
def test_resolve_merged_index_skips_label_free_virtual_slots() -> None:
    """With label-free on, the merged channel must not land on an lf_* virtual index.

    Label-free prediction claims ``channel_count`` (nuclei) and
    ``channel_count + 1`` (cell), so the merged channel takes the next slot.
    """
    params = _dual_params(label_free_enabled="True")
    assert resolve_merged_nuclei_channel_index(params) == 5


@pytest.mark.unit
def test_resolve_merged_index_ignores_label_free_when_disabled() -> None:
    """Without label-free the merged channel takes the first virtual slot."""
    assert resolve_merged_nuclei_channel_index(_dual_params(label_free_enabled="False")) == 3


@pytest.mark.unit
def test_run_dual_nuclei_merge_falls_back_to_sum_on_unknown_method(tmp_path: Path) -> None:
    """An unrecognized merge method degrades to 'sum' rather than failing the run."""
    final_output = tmp_path / "Raw_Denoised"
    _write_scene(final_output / "exp_S0", channels=(0, 2), n_timepoints=1, fill=100)
    stages_run: list[str] = []

    merged_idx, method = _run_dual_nuclei_merge(final_output, _dual_params(nuclei_merge_method="median"), stages_run)

    assert (merged_idx, method) == (3, "sum")
    merged = list((final_output / "exp_S0").glob("*_C3_T*.tif"))
    assert tifffile.imread(str(merged[0])).max() == 200


@pytest.mark.unit
def test_run_dual_nuclei_merge_handles_missing_output_dir(tmp_path: Path) -> None:
    """No scene dirs and no TIFFs means nothing to merge, not a crash."""
    stages_run: list[str] = []

    merged_idx, method = _run_dual_nuclei_merge(tmp_path / "absent", _dual_params(), stages_run)

    assert (merged_idx, method) == (None, None)
    assert stages_run == []


@pytest.mark.unit
def test_run_dual_nuclei_merge_handles_unparseable_channel_indices(tmp_path: Path) -> None:
    """Non-numeric channel indices skip the merge instead of raising."""
    final_output = tmp_path / "Raw_Denoised"
    _write_scene(final_output / "exp_S0", channels=(0, 2), n_timepoints=1)
    stages_run: list[str] = []

    merged_idx, method = _run_dual_nuclei_merge(final_output, _dual_params(nuclei_channel_index="abc"), stages_run)

    assert (merged_idx, method) == (None, None)
    assert stages_run == []


@pytest.mark.unit
def test_process_tiff_directory_merges_and_reports_index(tmp_path: Path) -> None:
    """The TIFF-directory path merges too, and reports the merged channel upward."""
    tiff_dir = tmp_path / "flat"
    _write_scene(tiff_dir, channels=(0, 1, 2), n_timepoints=1, fill=100)

    result = orchestrator._process_tiff_directory(
        tiff_dir=tiff_dir,
        output_dir=tmp_path / "out",
        params=_dual_params(),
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
    assert result["merged_nuclei_channel_index"] == 3
    assert result["nuclei_merge_method"] == "sum"
    assert "dual_nuclei_merge" in result["stages_run"]
    assert len(list(tiff_dir.glob("*_C3_T*.tif"))) == 1


@pytest.mark.unit
def test_csv_batch_sequential_path_reports_merged_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-file CSV runs carry the per-file merged index into the batch result."""
    csv_path = tmp_path / "filelist.csv"
    pd.DataFrame(
        [
            {"path": str(tmp_path / "a.nd2"), "scene_index": 0},
            {"path": str(tmp_path / "b.nd2"), "scene_index": 0},
        ]
    ).to_csv(csv_path, index=False)

    monkeypatch.setattr(
        orchestrator,
        "_process_csv_row",
        lambda **kwargs: {
            "success": True,
            "output_dir": tmp_path / "out",
            "stages_run": ["extraction", "dual_nuclei_merge"],
            "merged_nuclei_channel_index": 3,
            "nuclei_merge_method": "sum",
        },
    )

    result = orchestrator._process_csv_batch(
        csv_path=csv_path,
        output_dir=tmp_path / "out",
        params=_dual_params(),
        black_reference=False,
        black_reference_mode="offset",
        black_reference_offset=0,
        black_reference_path=None,
        z_attenuation=False,
        z_attenuation_model="exp",
        denoise=False,
        denoise_model="denoise_cyto3",
    )

    assert result["merged_nuclei_channel_index"] == 3
    assert result["nuclei_merge_method"] == "sum"
