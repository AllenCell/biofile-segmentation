"""
Tests for OME-Zarr lazy loading functionality.

Validates zarr discovery, metadata extraction, and per-channel loading
of OME-NGFF datasets used by the BFS2 visualization tools.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

# Skip all tests in this module if zarr is not available
zarr = pytest.importorskip("zarr", reason="zarr not installed")
da = pytest.importorskip("dask.array", reason="dask not installed")

from bfs2.visualization.zarr_loaders import (
    detect_source_type,
    discover_positions_zarr,
    discover_zarr_subdirs,
    find_tracking_json_for_zarr,
    load_position_data_zarr,
    load_zarr_channel,
    read_zarr_metadata,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_ome_zarr(
    path: Path,
    shape: tuple[int, int, int, int, int] = (2, 2, 4, 16, 16),
    voxel_size: tuple[float, float, float] = (0.5, 0.16, 0.16),
    channel_labels: list[str] | None = None,
    dtype: type = np.uint16,
) -> Path:
    """Create a minimal OME-Zarr v2 (NGFF 0.4) dataset on disk for testing."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    root = zarr.open_group(str(path), mode="w")

    # Create level 0 array (use create_array for zarr v3 compatibility)
    data = np.random.randint(0, 100, size=shape).astype(dtype)
    arr = root.create_array(
        name="0",
        shape=shape,
        dtype=dtype,
        chunks=(1, 1, shape[2], shape[3], shape[4]),
    )
    arr[:] = data

    # Build OME-NGFF metadata
    n_channels = shape[1]
    if channel_labels is None:
        channel_labels = [f"C{i}" for i in range(n_channels)]

    multiscales = [
        {
            "version": "0.4",
            "name": path.stem,
            "axes": [
                {"name": "t", "type": "time", "unit": "second"},
                {"name": "c", "type": "channel"},
                {"name": "z", "type": "space", "unit": "micrometer"},
                {"name": "y", "type": "space", "unit": "micrometer"},
                {"name": "x", "type": "space", "unit": "micrometer"},
            ],
            "datasets": [
                {
                    "path": "0",
                    "coordinateTransformations": [
                        {
                            "type": "scale",
                            "scale": [1.0, 1.0, voxel_size[0], voxel_size[1], voxel_size[2]],
                        }
                    ],
                }
            ],
        }
    ]

    omero = {
        "id": 1,
        "name": path.stem,
        "version": "0.4",
        "channels": [
            {
                "active": True,
                "blending": "additive",
                "color": "FFFFFF",
                "label": label,
                "window": {"start": 0, "end": 65535, "min": 0, "max": 65535},
            }
            for label in channel_labels
        ],
    }

    root.attrs["multiscales"] = multiscales
    root.attrs["omero"] = omero

    return path


@pytest.fixture
def sample_zarr(tmp_path: Path) -> Path:
    """Create a single OME-Zarr file for testing."""
    return _make_ome_zarr(tmp_path / "Position_S0.zarr")


@pytest.fixture
def zarr_dir_with_positions(tmp_path: Path) -> Path:
    """Create a directory with multiple zarr position files."""
    zarr_dir = tmp_path / "ZarrOut" / "Raw"
    zarr_dir.mkdir(parents=True)
    for pos_name in ["Position_S0", "Position_S1", "Position_S2"]:
        _make_ome_zarr(zarr_dir / f"{pos_name}.zarr")
    return zarr_dir


@pytest.fixture
def full_zarr_project(tmp_path: Path) -> Path:
    """Create a full ZarrOut/ project layout with Raw/ and tracked/ subdirectories."""
    project_root = tmp_path / "project"
    zarr_out = project_root / "ZarrOut"

    raw_dir = zarr_out / "Raw"
    raw_dir.mkdir(parents=True)
    tracked_dir = zarr_out / "tracked"
    tracked_dir.mkdir(parents=True)

    for pos in ["Position_S0", "Position_S1"]:
        _make_ome_zarr(
            raw_dir / f"{pos}.zarr",
            shape=(2, 2, 4, 16, 16),
            channel_labels=["DAPI", "GFP"],
        )
        _make_ome_zarr(
            tracked_dir / f"{pos}.zarr",
            shape=(2, 1, 4, 16, 16),
            channel_labels=["labels"],
            dtype=np.uint32,
        )

    return project_root


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDiscoverPositionsZarr:
    """Test position discovery from zarr directories."""

    def test_discover_positions_basic(self, zarr_dir_with_positions: Path):
        positions = discover_positions_zarr(str(zarr_dir_with_positions))
        assert positions == ["Position_S0", "Position_S1", "Position_S2"]

    def test_discover_positions_empty_dir(self, tmp_path: Path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        assert discover_positions_zarr(str(empty_dir)) == []

    def test_discover_positions_nonexistent_dir(self, tmp_path: Path):
        assert discover_positions_zarr(str(tmp_path / "missing")) == []

    def test_discover_ignores_non_zarr_dirs(self, tmp_path: Path):
        d = tmp_path / "mixed"
        d.mkdir()
        (d / "not_a_zarr").mkdir()
        _make_ome_zarr(d / "Real.zarr")
        positions = discover_positions_zarr(str(d))
        assert positions == ["Real"]


@pytest.mark.unit
class TestReadZarrMetadata:
    """Test OME-NGFF metadata extraction."""

    def test_read_metadata_basic(self, sample_zarr: Path):
        metadata = read_zarr_metadata(str(sample_zarr))
        assert metadata["voxel_size"] == (0.5, 0.16, 0.16)
        assert metadata["channels"] == ["C0", "C1"]
        assert metadata["shape"] == (2, 2, 4, 16, 16)
        assert metadata["n_levels"] == 1
        assert metadata["axes"] == ["t", "c", "z", "y", "x"]

    def test_read_metadata_custom_channels(self, tmp_path: Path):
        path = _make_ome_zarr(
            tmp_path / "custom.zarr",
            channel_labels=["DAPI", "GFP", "mCherry"],
            shape=(1, 3, 4, 16, 16),
        )
        metadata = read_zarr_metadata(str(path))
        assert metadata["channels"] == ["DAPI", "GFP", "mCherry"]
        assert metadata["shape"][1] == 3

    def test_read_metadata_voxel_size(self, tmp_path: Path):
        path = _make_ome_zarr(tmp_path / "vox.zarr", voxel_size=(1.0, 0.25, 0.25))
        metadata = read_zarr_metadata(str(path))
        assert metadata["voxel_size"] == (1.0, 0.25, 0.25)


@pytest.mark.unit
class TestLoadZarrChannel:
    """Test per-channel zarr loading."""

    def test_load_channel_returns_4d(self, sample_zarr: Path):
        arr = load_zarr_channel(str(sample_zarr), channel=0)
        assert arr.ndim == 4
        # Original shape (2, 2, 4, 16, 16) -> after channel index: (2, 4, 16, 16)
        assert arr.shape == (2, 4, 16, 16)

    def test_load_channel_lazy(self, sample_zarr: Path):
        arr = load_zarr_channel(str(sample_zarr), channel=1)
        # Should be a dask array, not numpy
        assert hasattr(arr, "compute")
        assert hasattr(arr, "chunks")

    def test_load_channel_data_correct(self, sample_zarr: Path):
        arr = load_zarr_channel(str(sample_zarr), channel=0)
        # Compute and verify it matches what we'd get directly
        root = zarr.open_group(str(sample_zarr), mode="r")
        expected = np.asarray(root["0"])[:, 0, :, :, :]
        np.testing.assert_array_equal(arr.compute(), expected)

    def test_load_channel_invalid_level(self, sample_zarr: Path):
        with pytest.raises(KeyError):
            load_zarr_channel(str(sample_zarr), channel=0, level=99)


@pytest.mark.unit
class TestLoadPositionDataZarr:
    """Test full position loading from zarr sources."""

    def test_load_position_returns_channels(self, full_zarr_project: Path):
        raw_dir = full_zarr_project / "ZarrOut" / "Raw"
        mask_dir = full_zarr_project / "ZarrOut" / "tracked"

        channel_data, voxel = load_position_data_zarr(
            position="Position_S0",
            raw_zarr_dir=str(raw_dir),
            mask_zarr_dir=str(mask_dir),
        )
        assert isinstance(channel_data, dict)
        assert len(channel_data) >= 1
        # Voxel size from metadata
        assert voxel == (0.5, 0.16, 0.16)

    def test_load_position_channel_format(self, full_zarr_project: Path):
        raw_dir = full_zarr_project / "ZarrOut" / "Raw"
        mask_dir = full_zarr_project / "ZarrOut" / "tracked"

        channel_data, _ = load_position_data_zarr(
            position="Position_S0",
            raw_zarr_dir=str(raw_dir),
            mask_zarr_dir=str(mask_dir),
        )
        # Each channel value is (img_dask, lbl_dask, tracks, is_tracked)
        for ch, (img, lbl, _tracks, is_tracked) in channel_data.items():
            assert isinstance(ch, int)
            # img/lbl should be 4D dask arrays or None
            if img is not None:
                assert img.ndim == 4
            if lbl is not None:
                assert lbl.ndim == 4
            assert isinstance(is_tracked, bool)
            # is_tracked True because mask dir is named "tracked"
            assert is_tracked is True

    def test_load_position_voxel_override(self, full_zarr_project: Path):
        raw_dir = full_zarr_project / "ZarrOut" / "Raw"
        mask_dir = full_zarr_project / "ZarrOut" / "tracked"

        override = (1.0, 0.5, 0.5)
        _, voxel = load_position_data_zarr(
            position="Position_S0",
            raw_zarr_dir=str(raw_dir),
            mask_zarr_dir=str(mask_dir),
            voxel_size=override,
        )
        assert voxel == override

    def test_load_missing_position_returns_empty(self, full_zarr_project: Path):
        raw_dir = full_zarr_project / "ZarrOut" / "Raw"
        mask_dir = full_zarr_project / "ZarrOut" / "tracked"

        channel_data, _ = load_position_data_zarr(
            position="DoesNotExist",
            raw_zarr_dir=str(raw_dir),
            mask_zarr_dir=str(mask_dir),
        )
        assert channel_data == {}


@pytest.mark.unit
class TestDetectSourceType:
    """Test source type auto-detection."""

    def test_detect_zarr(self, zarr_dir_with_positions: Path):
        assert detect_source_type(str(zarr_dir_with_positions)) == "zarr"

    def test_detect_tif_fallback(self, tmp_path: Path):
        d = tmp_path / "tif_dir"
        d.mkdir()
        (d / "pos1").mkdir()
        assert detect_source_type(str(d)) == "tif"

    def test_detect_nonexistent_dir(self, tmp_path: Path):
        assert detect_source_type(str(tmp_path / "missing")) == "tif"


@pytest.mark.unit
class TestDiscoverZarrSubdirs:
    """Test auto-discovery of Raw/ and tracked/ subdirs in ZarrOut."""

    def test_discover_full_layout(self, full_zarr_project: Path):
        zarr_out = full_zarr_project / "ZarrOut"
        result = discover_zarr_subdirs(str(zarr_out))
        assert result["raw_dir"].endswith("Raw")
        assert result["mask_dir"].endswith("tracked")

    def test_discover_empty_dir(self, tmp_path: Path):
        empty = tmp_path / "empty"
        empty.mkdir()
        result = discover_zarr_subdirs(str(empty))
        assert result["raw_dir"] == ""
        assert result["mask_dir"] == ""


@pytest.mark.unit
class TestFindTrackingJson:
    """Test tracking_data.json discovery."""

    def test_find_inside_zarr_dir(self, tmp_path: Path):
        zarr_dir = tmp_path / "tracked"
        zarr_dir.mkdir()
        _make_ome_zarr(zarr_dir / "Position_S0.zarr")
        # Place tracking_data.json inside the .zarr (treated as sibling for finder)
        json_path = zarr_dir / "Position_S0.zarr" / "tracking_data.json"
        json_path.write_text("{}")
        found = find_tracking_json_for_zarr(str(zarr_dir), "Position_S0")
        assert found is not None
        assert Path(found) == json_path

    def test_find_returns_none_when_missing(self, tmp_path: Path):
        zarr_dir = tmp_path / "tracked"
        zarr_dir.mkdir()
        _make_ome_zarr(zarr_dir / "Position_S0.zarr")
        assert find_tracking_json_for_zarr(str(zarr_dir), "Position_S0") is None
