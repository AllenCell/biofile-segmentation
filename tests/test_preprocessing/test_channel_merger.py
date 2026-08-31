"""Tests for bfs2/preprocessing/channel_merger.py — dual nuclei merging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing.channel_merger import (
    iter_scene_dirs,
    merge_nuclei_channels,
)


def _write_tif(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), data, compression="zlib", metadata={"axes": "ZYX"})


def _make_scene_with_two_channels(
    scene_dir: Path,
    primary_idx: int = 0,
    secondary_idx: int = 1,
    n_timepoints: int = 2,
    shape: tuple[int, int, int] = (3, 4, 4),
    primary_fill: int = 100,
    secondary_fill: int = 200,
) -> None:
    """Create a synthetic scene folder with per-channel per-timepoint TIFFs."""
    stem = scene_dir.name
    for tp in range(1, n_timepoints + 1):
        tp_str = f"{tp:04d}"
        a = np.full(shape, primary_fill, dtype=np.uint16)
        b = np.full(shape, secondary_fill, dtype=np.uint16)
        _write_tif(scene_dir / f"{stem}_C{primary_idx}_T{tp_str}.tif", a)
        _write_tif(scene_dir / f"{stem}_C{secondary_idx}_T{tp_str}.tif", b)


@pytest.mark.unit
def test_merge_nuclei_channels_sum_produces_clamped_uint16(tmp_path: Path) -> None:
    """Sum method should add both channels elementwise, clamped to uint16."""
    scene = tmp_path / "exp_S0"
    _make_scene_with_two_channels(scene, primary_fill=40000, secondary_fill=40000)

    written = merge_nuclei_channels(
        scene_dir=scene,
        primary_channel_idx=0,
        secondary_channel_idx=1,
        merged_channel_idx=2,
        method="sum",
    )

    assert len(written) == 2
    for path in written:
        data = tifffile.imread(str(path))
        assert data.dtype == np.uint16
        # 40000 + 40000 = 80000 should clamp to 65535, not overflow to 14464.
        assert (data == 65535).all()
        assert "_C2_T" in path.name


@pytest.mark.unit
def test_merge_nuclei_channels_max_returns_pointwise_max(tmp_path: Path) -> None:
    """Max method should return the pointwise maximum of both channels."""
    scene = tmp_path / "exp_S0"
    _make_scene_with_two_channels(scene, primary_fill=300, secondary_fill=100)

    written = merge_nuclei_channels(
        scene_dir=scene,
        primary_channel_idx=0,
        secondary_channel_idx=1,
        merged_channel_idx=2,
        method="max",
    )

    for path in written:
        data = tifffile.imread(str(path))
        assert (data == 300).all()


@pytest.mark.unit
def test_merge_nuclei_channels_mean_returns_average(tmp_path: Path) -> None:
    """Mean method should return the integer average (floor division) of both channels."""
    scene = tmp_path / "exp_S0"
    _make_scene_with_two_channels(scene, primary_fill=100, secondary_fill=200)

    written = merge_nuclei_channels(
        scene_dir=scene,
        primary_channel_idx=0,
        secondary_channel_idx=1,
        merged_channel_idx=2,
        method="mean",
    )

    for path in written:
        data = tifffile.imread(str(path))
        # Integer mean: (100 + 200) // 2 == 150
        assert (data == 150).all()


@pytest.mark.unit
def test_merge_nuclei_channels_mismatched_timepoints_raises(tmp_path: Path) -> None:
    """If the secondary channel is missing a timepoint, raise a clear error."""
    scene = tmp_path / "exp_S0"
    _make_scene_with_two_channels(scene, n_timepoints=2)
    # Delete one secondary TIFF so timepoints don't match
    orphan = next(scene.glob("*_C1_T0002.tif"))
    orphan.unlink()

    with pytest.raises(ValueError, match="missing 1 timepoint"):
        merge_nuclei_channels(
            scene_dir=scene,
            primary_channel_idx=0,
            secondary_channel_idx=1,
            merged_channel_idx=2,
            method="sum",
        )


@pytest.mark.unit
def test_merge_nuclei_channels_writes_expected_filenames(tmp_path: Path) -> None:
    """Merged TIFFs should be named with the merged channel index and correct timepoints."""
    scene = tmp_path / "exp_S0"
    _make_scene_with_two_channels(scene, n_timepoints=3)

    written = merge_nuclei_channels(
        scene_dir=scene,
        primary_channel_idx=0,
        secondary_channel_idx=1,
        merged_channel_idx=2,
        method="sum",
    )

    names = sorted(p.name for p in written)
    assert names == [
        "exp_S0_C2_T0001.tif",
        "exp_S0_C2_T0002.tif",
        "exp_S0_C2_T0003.tif",
    ]


@pytest.mark.unit
def test_merge_nuclei_channels_reuses_existing_when_not_overwrite(
    tmp_path: Path,
) -> None:
    """Second call should skip existing files unless overwrite=True."""
    scene = tmp_path / "exp_S0"
    _make_scene_with_two_channels(scene)

    merge_nuclei_channels(
        scene_dir=scene,
        primary_channel_idx=0,
        secondary_channel_idx=1,
        merged_channel_idx=2,
        method="sum",
    )
    merged_file = next(scene.glob("*_C2_T0001.tif"))
    original = tifffile.imread(str(merged_file))

    # Tamper with merged content so we can detect rewrite
    tampered = np.full((3, 4, 4), 12345, dtype=np.uint16)
    tifffile.imwrite(str(merged_file), tampered, compression="zlib")
    # Confirm the tamper landed by CONTENT, not mtime. Two rapid writes can share a single
    # Windows filesystem timestamp tick, so `st_mtime_ns` inequality is not a valid probe --
    # it failed deterministically on the Windows runner (`assert <n> != <same n>`) while
    # passing on Linux. Content is exact on every platform, and this assertion is only
    # scaffolding: the real check is that the tampered bytes SURVIVE the second call below.
    assert not np.array_equal(tifffile.imread(str(merged_file)), original)

    # Re-run without overwrite — tampered file should remain
    merge_nuclei_channels(
        scene_dir=scene,
        primary_channel_idx=0,
        secondary_channel_idx=1,
        merged_channel_idx=2,
        method="sum",
    )
    data = tifffile.imread(str(merged_file))
    assert (data == 12345).all()

    # Re-run with overwrite — tampered file should be replaced
    merge_nuclei_channels(
        scene_dir=scene,
        primary_channel_idx=0,
        secondary_channel_idx=1,
        merged_channel_idx=2,
        method="sum",
        overwrite=True,
    )
    data = tifffile.imread(str(merged_file))
    assert (data == 300).all()  # 100 + 200 from defaults


@pytest.mark.unit
def test_merge_nuclei_channels_rejects_overlapping_indices(tmp_path: Path) -> None:
    """Merged channel index colliding with primary or secondary should raise ValueError."""
    scene = tmp_path / "exp_S0"
    _make_scene_with_two_channels(scene)

    with pytest.raises(ValueError, match="must differ"):
        merge_nuclei_channels(
            scene_dir=scene,
            primary_channel_idx=0,
            secondary_channel_idx=1,
            merged_channel_idx=0,  # collides with primary
            method="sum",
        )


@pytest.mark.unit
def test_merge_nuclei_channels_missing_directory_raises(tmp_path: Path) -> None:
    """Non-existent scene directory should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        merge_nuclei_channels(
            scene_dir=tmp_path / "does_not_exist",
            primary_channel_idx=0,
            secondary_channel_idx=1,
            merged_channel_idx=2,
        )


@pytest.mark.unit
def test_iter_scene_dirs_returns_sorted_subdirs(tmp_path: Path) -> None:
    """Scene subdirectories should be returned in alphabetical order."""
    (tmp_path / "exp_S2").mkdir()
    (tmp_path / "exp_S0").mkdir()
    (tmp_path / "exp_S1").mkdir()

    result = iter_scene_dirs(tmp_path)
    assert [p.name for p in result] == ["exp_S0", "exp_S1", "exp_S2"]


@pytest.mark.unit
def test_iter_scene_dirs_returns_flat_dir_when_tifs_present(tmp_path: Path) -> None:
    """Root directory containing TIFFs directly (flat layout) should return [root]."""
    data = np.zeros((3, 4, 4), dtype=np.uint16)
    _write_tif(tmp_path / "foo_C0_T0001.tif", data)

    result = iter_scene_dirs(tmp_path)
    assert result == [tmp_path]
