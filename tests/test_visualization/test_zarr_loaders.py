"""
Tests for OME-Zarr lazy loading functionality.

Validates zarr discovery, metadata extraction, and per-channel loading
of OME-NGFF datasets used by the BFS2 visualization tools.
"""

from __future__ import annotations

import os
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
    find_position_zarr,
    find_tracking_json_for_zarr,
    load_position_data_zarr,
    load_zarr_channel,
    load_zarr_channel_multiscale,
    read_zarr_metadata,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _clear_lineage_cache() -> None:
    """Reset resolve_lineage_json's LRU cache between cases reusing a project root."""
    from bfs2.analytics.lineage import _resolve_lineage_json_cached

    _resolve_lineage_json_cached.cache_clear()


def _chunks_for(shape: tuple[int, ...]) -> tuple[int, ...]:
    """One chunk per non-spatial index, full extent over the trailing Z/Y/X."""
    return (1,) * (len(shape) - 3) + tuple(shape[-3:])


def _make_ome_zarr(
    path: Path,
    shape: tuple[int, ...] = (2, 2, 4, 16, 16),
    voxel_size: tuple[float, float, float] = (0.5, 0.16, 0.16),
    channel_labels: list[str] | None = None,
    dtype: type = np.uint16,
    write_omero: bool = True,
    ngff_version: str = "0.4",
    source_channels: list[int] | None = None,
) -> Path:
    """Create a minimal OME-Zarr dataset on disk for testing.

    ``write_omero=False`` reproduces what the BFS2 converter emits for mask
    stores: an ``image-label`` block and no ``omero`` channel metadata at all.
    ``ngff_version="0.5"`` nests every metadata block under the ``ome`` key,
    as the converter does for zarr v3 output.
    ``source_channels`` writes the ``bfs.source_channels`` provenance block that
    records the original channel indices before the converter densified them.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    root = zarr.open_group(str(path), mode="w")

    # Create level 0 array (use create_array for zarr v3 compatibility)
    data = np.random.randint(0, 100, size=shape).astype(dtype)
    arr = root.create_array(
        name="0",
        shape=shape,
        dtype=dtype,
        chunks=_chunks_for(shape),
    )
    arr[:] = data

    # Create downsampled pyramid levels (2x downsampling in Z, Y, X)
    leading = [1.0] * (len(shape) - 3)
    datasets_meta = [
        {
            "path": "0",
            "coordinateTransformations": [
                {
                    "type": "scale",
                    "scale": [*leading, voxel_size[0], voxel_size[1], voxel_size[2]],
                }
            ],
        }
    ]
    prev_shape = shape
    for lvl in range(1, 3):
        ds_shape = prev_shape[:-3] + (
            max(1, prev_shape[-3] // 2),
            max(1, prev_shape[-2] // 2),
            max(1, prev_shape[-1] // 2),
        )
        ds_data = np.random.randint(0, 100, size=ds_shape).astype(dtype)
        ds_arr = root.create_array(
            name=str(lvl),
            shape=ds_shape,
            dtype=dtype,
            chunks=_chunks_for(ds_shape),
        )
        ds_arr[:] = ds_data
        scale_factor = 2**lvl
        datasets_meta.append(
            {
                "path": str(lvl),
                "coordinateTransformations": [
                    {
                        "type": "scale",
                        "scale": [
                            1.0,
                            1.0,
                            voxel_size[0] * scale_factor,
                            voxel_size[1] * scale_factor,
                            voxel_size[2] * scale_factor,
                        ],
                    }
                ],
            }
        )
        prev_shape = ds_shape

    # Build OME-NGFF metadata
    n_channels = shape[1] if len(shape) >= 5 else 1
    if channel_labels is None:
        channel_labels = [f"C{i}" for i in range(n_channels)]

    # (Z, Y, X) plus a time axis at 4-D and a channel axis at 5-D
    axes = [
        {"name": "z", "type": "space", "unit": "micrometer"},
        {"name": "y", "type": "space", "unit": "micrometer"},
        {"name": "x", "type": "space", "unit": "micrometer"},
    ]
    if len(shape) >= 4:
        axes.insert(0, {"name": "t", "type": "time", "unit": "second"})
    if len(shape) >= 5:
        axes.insert(1, {"name": "c", "type": "channel"})

    multiscales = [
        {
            "version": "0.4",
            "name": path.stem,
            "axes": axes,
            "datasets": datasets_meta,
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

    bfs = {"version": "test", "source_channels": list(source_channels)} if source_channels else None

    if ngff_version == "0.5":
        # zarr v3 / NGFF 0.5: every block nests under the "ome" key
        ome_attrs: dict = {"version": "0.5", "multiscales": multiscales}
        if write_omero:
            ome_attrs["omero"] = omero
        else:
            ome_attrs["image-label"] = {"version": "0.4"}
        if bfs:
            ome_attrs["bfs"] = bfs
        root.attrs["ome"] = ome_attrs
    else:
        root.attrs["multiscales"] = multiscales
        if write_omero:
            root.attrs["omero"] = omero
        else:
            # Mask stores carry image-label instead of channel display info
            root.attrs["image-label"] = {"version": "0.4"}
        if bfs:
            root.attrs["bfs"] = bfs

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

    def test_discover_positions_container_layout(self, tmp_path: Path):
        """Test discovery when the stores sit one level below the given dir."""
        container = tmp_path / "ZarrOut" / "tracked"
        (container / "masks_tracked").mkdir(parents=True)
        _make_ome_zarr(container / "masks_tracked" / "Position_S0.zarr")
        _make_ome_zarr(container / "masks_tracked" / "Position_S1.zarr")
        assert discover_positions_zarr(str(container)) == ["Position_S0", "Position_S1"]


@pytest.mark.unit
class TestReadZarrMetadata:
    """Test OME-NGFF metadata extraction."""

    def test_read_metadata_basic(self, sample_zarr: Path):
        metadata = read_zarr_metadata(str(sample_zarr))
        assert metadata["voxel_size"] == (0.5, 0.16, 0.16)
        assert metadata["channels"] == ["C0", "C1"]
        assert metadata["shape"] == (2, 2, 4, 16, 16)
        assert metadata["n_levels"] == 3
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

    def test_read_metadata_truncated_omero_pads_from_shape(self, tmp_path: Path):
        """Test that a short omero channel list does not cap the channel count.

        The converter can emit a single omero label (a channel token parsed from
        the filename) for a multi-channel array; the array axis must win.
        """
        path = _make_ome_zarr(
            tmp_path / "truncated.zarr",
            shape=(2, 3, 4, 16, 16),
            channel_labels=["membrane"],
        )
        metadata = read_zarr_metadata(str(path))
        assert metadata["channels"] == ["membrane", "C1", "C2"]

    def test_read_metadata_omero_longer_than_axis_is_truncated(self, tmp_path: Path):
        """Test that extra omero labels beyond the channel axis are dropped."""
        path = _make_ome_zarr(
            tmp_path / "overlong.zarr",
            shape=(1, 1, 4, 16, 16),
            channel_labels=["a", "b"],
        )
        metadata = read_zarr_metadata(str(path))
        assert metadata["channels"] == ["a"]

    def test_read_metadata_mask_store_without_omero_uses_shape(self, tmp_path: Path):
        """Test that an image-label mask store enumerates channels from the array.

        Mask stores written by the converter carry image-label and no omero.
        """
        path = _make_ome_zarr(
            tmp_path / "mask.zarr",
            shape=(2, 1, 4, 16, 16),
            dtype=np.uint32,
            write_omero=False,
        )
        metadata = read_zarr_metadata(str(path))
        assert metadata["channels"] == ["C0"]
        assert metadata["shape"] == (2, 1, 4, 16, 16)

    def test_read_metadata_4d_store_reports_single_channel(self, tmp_path: Path):
        """Test that a store with no channel axis reports exactly one channel."""
        path = _make_ome_zarr(
            tmp_path / "four_d.zarr",
            shape=(2, 4, 16, 16),
            write_omero=False,
        )
        metadata = read_zarr_metadata(str(path))
        assert metadata["channels"] == ["C0"]
        assert metadata["axes"] == ["t", "z", "y", "x"]

    def test_read_metadata_exposes_source_channels(self, tmp_path: Path):
        """Test that bfs.source_channels is surfaced for raw/mask pairing."""
        path = _make_ome_zarr(
            tmp_path / "src_ch.zarr",
            shape=(2, 1, 4, 16, 16),
            write_omero=False,
            source_channels=[1],
        )
        assert read_zarr_metadata(str(path))["source_channels"] == [1]

    def test_read_metadata_source_channels_none_when_absent(self, tmp_path: Path):
        """Test that stores without the provenance block report None."""
        path = _make_ome_zarr(tmp_path / "no_src_ch.zarr", shape=(2, 1, 4, 16, 16))
        assert read_zarr_metadata(str(path))["source_channels"] is None

    def test_read_metadata_source_channels_ignored_when_length_mismatches(self, tmp_path: Path):
        """Test that a provenance block disagreeing with the array is discarded."""
        path = _make_ome_zarr(
            tmp_path / "bad_src_ch.zarr",
            shape=(2, 2, 4, 16, 16),
            source_channels=[1],
        )
        assert read_zarr_metadata(str(path))["source_channels"] is None

    def test_read_metadata_ngff_05_ome_wrapped(self, tmp_path: Path):
        """Test that NGFF 0.5 metadata nested under the "ome" key is read."""
        path = _make_ome_zarr(
            tmp_path / "ngff05.zarr",
            shape=(2, 2, 4, 16, 16),
            channel_labels=["DAPI", "GFP"],
            ngff_version="0.5",
        )
        metadata = read_zarr_metadata(str(path))
        assert metadata["channels"] == ["DAPI", "GFP"]
        assert metadata["voxel_size"] == (0.5, 0.16, 0.16)
        assert metadata["n_levels"] == 3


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
class TestLoadZarrChannelMultiscale:
    """Test multiscale pyramid loading from zarr."""

    def test_returns_all_pyramid_levels(self, sample_zarr: Path):
        levels = load_zarr_channel_multiscale(str(sample_zarr), channel=0)
        assert isinstance(levels, list)
        assert len(levels) == 3  # fixture creates 3 levels (0, 1, 2)

    def test_levels_are_4d_dask_arrays(self, sample_zarr: Path):
        levels = load_zarr_channel_multiscale(str(sample_zarr), channel=0)
        for arr in levels:
            assert arr.ndim == 4

    def test_levels_decrease_in_size(self, sample_zarr: Path):
        levels = load_zarr_channel_multiscale(str(sample_zarr), channel=0)
        for i in range(1, len(levels)):
            assert np.prod(levels[i].shape) <= np.prod(levels[i - 1].shape)

    def test_level0_matches_single_level_load(self, sample_zarr: Path):
        levels = load_zarr_channel_multiscale(str(sample_zarr), channel=0)
        single = load_zarr_channel(str(sample_zarr), channel=0, level=0)
        np.testing.assert_array_equal(levels[0].compute(), single.compute())

    def test_levels_resolved_from_ngff_05_metadata(self, tmp_path: Path):
        """Test that pyramid levels are found when multiscales is under "ome"."""
        path = _make_ome_zarr(
            tmp_path / "ngff05_levels.zarr",
            shape=(2, 2, 4, 16, 16),
            ngff_version="0.5",
        )
        levels = load_zarr_channel_multiscale(str(path), channel=1)
        assert len(levels) == 3
        for arr in levels:
            assert arr.ndim == 4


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
        # Each channel value is (img_data, lbl_data, tracks, is_tracked)
        # img_data/lbl_data are list[da.Array] (multiscale pyramid) or None
        for ch, (img, lbl, _tracks, is_tracked) in channel_data.items():
            assert isinstance(ch, int)
            if img is not None:
                assert isinstance(img, list)
                assert len(img) >= 1
                assert img[0].ndim == 4
            if lbl is not None:
                assert isinstance(lbl, list)
                assert len(lbl) >= 1
                assert lbl[0].ndim == 4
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

    def test_truncated_omero_raw_loads_every_channel(self, tmp_path: Path):
        """Test that all raw channels load when omero under-reports them.

        Also pins the deliberate behavior that a single-channel mask attaches to
        channel 0 only, instead of being broadcast across every raw channel.
        """
        raw_dir = tmp_path / "ZarrOut" / "Raw"
        mask_dir = tmp_path / "ZarrOut" / "tracked"
        raw_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        _make_ome_zarr(raw_dir / "Position_S0.zarr", shape=(2, 3, 4, 16, 16), channel_labels=["membrane"])
        _make_ome_zarr(
            mask_dir / "Position_S0.zarr",
            shape=(2, 1, 4, 16, 16),
            dtype=np.uint32,
            write_omero=False,
        )

        channel_data, _ = load_position_data_zarr(
            position="Position_S0",
            raw_zarr_dir=str(raw_dir),
            mask_zarr_dir=str(mask_dir),
        )
        assert set(channel_data) == {0, 1, 2}
        assert all(channel_data[ch][0] is not None for ch in (0, 1, 2))
        assert channel_data[0][1] is not None
        assert channel_data[1][1] is None
        assert channel_data[2][1] is None

    def test_mask_attaches_to_its_source_channel(self, tmp_path: Path):
        """Test that a mask segmented from C1 attaches to raw C1, not raw C0.

        The converter renumbers channels densely per folder, so a mask folder
        holding only _C1_ files becomes a 1-channel store at array index 0.
        Pairing positionally hung that mask off the wrong raw channel.
        """
        raw_dir = tmp_path / "ZarrOut" / "Raw"
        mask_dir = tmp_path / "ZarrOut" / "tracked"
        raw_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        _make_ome_zarr(
            raw_dir / "Position_S0.zarr",
            shape=(2, 3, 4, 16, 16),
            source_channels=[0, 1, 2],
        )
        _make_ome_zarr(
            mask_dir / "Position_S0.zarr",
            shape=(2, 1, 4, 16, 16),
            dtype=np.uint32,
            write_omero=False,
            source_channels=[1],
        )

        channel_data, _ = load_position_data_zarr(
            position="Position_S0",
            raw_zarr_dir=str(raw_dir),
            mask_zarr_dir=str(mask_dir),
        )
        assert set(channel_data) == {0, 1, 2}
        assert channel_data[1][1] is not None, "labels must attach to source channel 1"
        assert channel_data[0][1] is None
        assert channel_data[2][1] is None

    def test_positional_pairing_when_source_channels_absent(self, tmp_path: Path):
        """Test that stores without provenance keep the previous positional pairing."""
        raw_dir = tmp_path / "ZarrOut" / "Raw"
        mask_dir = tmp_path / "ZarrOut" / "tracked"
        raw_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        _make_ome_zarr(raw_dir / "Position_S0.zarr", shape=(2, 3, 4, 16, 16))
        _make_ome_zarr(
            mask_dir / "Position_S0.zarr",
            shape=(2, 1, 4, 16, 16),
            dtype=np.uint32,
            write_omero=False,
        )

        channel_data, _ = load_position_data_zarr(
            position="Position_S0",
            raw_zarr_dir=str(raw_dir),
            mask_zarr_dir=str(mask_dir),
        )
        assert channel_data[0][1] is not None
        assert channel_data[1][1] is None

    def test_omero_less_mask_loads_labels_layer(self, tmp_path: Path):
        """Test that an image-label mask store still produces a labels layer."""
        raw_dir = tmp_path / "ZarrOut" / "Raw"
        mask_dir = tmp_path / "ZarrOut" / "tracked"
        raw_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        _make_ome_zarr(
            mask_dir / "Position_S0.zarr",
            shape=(2, 1, 4, 16, 16),
            dtype=np.uint32,
            write_omero=False,
        )

        channel_data, _ = load_position_data_zarr(
            position="Position_S0",
            raw_zarr_dir=str(raw_dir),
            mask_zarr_dir=str(mask_dir),
        )
        assert channel_data[0][1] is not None
        assert channel_data[0][3] is True

    def test_unreadable_metadata_falls_back_to_channel_zero(self, tmp_path: Path, monkeypatch):
        """Test that a store whose metadata yields no channels still loads C0."""
        raw_dir = tmp_path / "ZarrOut" / "Raw"
        mask_dir = tmp_path / "ZarrOut" / "tracked"
        raw_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        _make_ome_zarr(raw_dir / "Position_S0.zarr", shape=(2, 1, 4, 16, 16))

        import bfs2.visualization.zarr_loaders as zl

        monkeypatch.setattr(
            zl,
            "read_zarr_metadata",
            lambda _p: {"voxel_size": (0.5, 0.16, 0.16), "channels": [], "shape": (), "n_levels": 1, "axes": []},
        )

        channel_data, _ = load_position_data_zarr(
            position="Position_S0",
            raw_zarr_dir=str(raw_dir),
            mask_zarr_dir=str(mask_dir),
        )
        assert channel_data[0][0] is not None

    def test_explicit_mask_channels_are_respected(self, tmp_path: Path):
        """Test that an explicit mask_channels selection overrides discovery."""
        raw_dir = tmp_path / "ZarrOut" / "Raw"
        mask_dir = tmp_path / "ZarrOut" / "tracked"
        raw_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        _make_ome_zarr(raw_dir / "Position_S0.zarr", shape=(2, 3, 4, 16, 16))
        _make_ome_zarr(
            mask_dir / "Position_S0.zarr",
            shape=(2, 2, 4, 16, 16),
            dtype=np.uint32,
            write_omero=False,
        )

        channel_data, _ = load_position_data_zarr(
            position="Position_S0",
            raw_zarr_dir=str(raw_dir),
            mask_zarr_dir=str(mask_dir),
            mask_channels=[1],
        )
        assert channel_data[0][1] is None
        assert channel_data[1][1] is not None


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

    def test_detect_zarr_in_container_layout(self, tmp_path: Path):
        """Test that a container dir one level above the stores detects as zarr.

        Postprocessing emits ZarrOut/tracked/<base>_tracked/<scene>.zarr; looking
        only at immediate children misclassified that whole tree as TIF.
        """
        container = tmp_path / "ZarrOut" / "tracked"
        (container / "masks_tracked").mkdir(parents=True)
        _make_ome_zarr(container / "masks_tracked" / "Position_S0.zarr")
        assert detect_source_type(str(container)) == "zarr"


@pytest.mark.unit
class TestFindPositionZarr:
    """Test per-position store lookup across flat and container layouts."""

    def test_find_position_flat_layout(self, zarr_dir_with_positions: Path):
        found = find_position_zarr(str(zarr_dir_with_positions), "Position_S1")
        assert found is not None
        assert found.name == "Position_S1.zarr"

    def test_find_position_container_layout(self, tmp_path: Path):
        container = tmp_path / "ZarrOut" / "tracked"
        (container / "masks_tracked").mkdir(parents=True)
        _make_ome_zarr(container / "masks_tracked" / "Position_S0.zarr")
        found = find_position_zarr(str(container), "Position_S0")
        assert found is not None
        assert found == container / "masks_tracked" / "Position_S0.zarr"

    def test_find_position_missing_returns_none(self, zarr_dir_with_positions: Path):
        assert find_position_zarr(str(zarr_dir_with_positions), "Position_S99") is None

    def test_find_position_matches_on_normalized_token(self, tmp_path: Path):
        """Test that differing stems still resolve via the S<n> token.

        An additional source produced by a different conversion run can name the
        store 'S0' where the primary names it 'Position_S0'; an exact-stem-only
        lookup silently contributed no layers.
        """
        d = tmp_path / "tracked"
        d.mkdir()
        _make_ome_zarr(d / "S0.zarr")
        found = find_position_zarr(str(d), "Position_S0")
        assert found is not None
        assert found.name == "S0.zarr"

    def test_find_position_prefers_exact_stem_over_token(self, tmp_path: Path):
        """Test that an exact match wins when both are present."""
        d = tmp_path / "tracked"
        d.mkdir()
        _make_ome_zarr(d / "S0.zarr")
        _make_ome_zarr(d / "Position_S0.zarr")
        found = find_position_zarr(str(d), "Position_S0")
        assert found is not None
        assert found.name == "Position_S0.zarr"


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
class TestDiscoverPositionsAuto:
    """Regression tests for classify-step OME-Zarr position discovery.

    The bug: launch_annotator.py used discover_positions (TIF-only), which
    returned [] for directories containing .zarr subdirs. Fix: switch to
    discover_positions_auto which uses detect_source_type to dispatch.
    """

    def test_auto_detects_zarr_directory(self, zarr_dir_with_positions: Path):
        """A directory containing .zarr subdirs should be detected as zarr
        and return the zarr position list."""
        from bfs2.visualization.napari_viewer import discover_positions_auto

        positions = discover_positions_auto(str(zarr_dir_with_positions), source_type="auto")
        assert positions == ["Position_S0", "Position_S1", "Position_S2"]

    def test_auto_detects_tif_directory(self, tmp_path: Path):
        """A directory with position subdirs (no .zarr) should fall back
        to TIF discovery (may return [] if no *_tracked.tif present)."""
        from bfs2.visualization.napari_viewer import discover_positions_auto

        tif_dir = tmp_path / "tif_masks"
        tif_dir.mkdir()
        (tif_dir / "pos1").mkdir()
        # Should not raise; TIF discovery returns [] when no matching files
        # exist, but the key assertion is that it doesn't mis-dispatch to
        # zarr and crash.
        result = discover_positions_auto(str(tif_dir), source_type="auto")
        assert isinstance(result, list)

    def test_explicit_zarr_source_type(self, zarr_dir_with_positions: Path):
        """Explicit source_type='zarr' bypasses detection and uses zarr
        discovery directly."""
        from bfs2.visualization.napari_viewer import discover_positions_auto

        positions = discover_positions_auto(str(zarr_dir_with_positions), source_type="zarr")
        assert positions == ["Position_S0", "Position_S1", "Position_S2"]


@pytest.mark.unit
class TestLoadAdditionalLayersDispatch:
    """Regression test for multi-source OME-Zarr selection in Visualize.

    The bug: load_additional_layers in widgets.py assumed TIF layout
    (add_mask_path / scene_id), silently dropping all zarr directories.
    Fix: per-dir detect_source_type dispatch to zarr or TIF helper.
    """

    def test_zarr_dispatch_via_detect_source_type(self, zarr_dir_with_positions: Path):
        """When an additional dir contains .zarr subdirs,
        detect_source_type returns 'zarr' so the zarr helper is used."""
        from bfs2.visualization.zarr_loaders import detect_source_type

        assert detect_source_type(str(zarr_dir_with_positions)) == "zarr"

    def test_zarr_helpers_exist_and_match_tif_helpers(self):
        """The module defines both TIF and zarr per-dir helpers so the
        dispatch in load_additional_layers has valid targets."""
        from bfs2.visualization import widgets

        assert callable(getattr(widgets, "_load_additional_tif_mask", None))
        assert callable(getattr(widgets, "_load_additional_tif_image", None))
        assert callable(getattr(widgets, "_load_additional_zarr_mask", None))
        assert callable(getattr(widgets, "_load_additional_zarr_image", None))

    def test_load_additional_layers_dispatches_to_zarr_helper(self, monkeypatch, zarr_dir_with_positions: Path):
        """load_additional_layers must route zarr dirs to the zarr helper."""
        from types import SimpleNamespace

        from bfs2.visualization import widgets

        zarr_mask_calls: list[str] = []
        tif_mask_calls: list[str] = []

        monkeypatch.setattr(
            widgets,
            "_load_additional_zarr_mask",
            lambda viewer, d, scene, scale: zarr_mask_calls.append(d),
        )
        monkeypatch.setattr(
            widgets,
            "_load_additional_tif_mask",
            lambda viewer, d, scene, scale, origin=None: tif_mask_calls.append(d),
        )

        state = SimpleNamespace(
            viewer=object(),
            voxel_size=(1.0, 1.0, 1.0),
            # Primary dirs are empty for a pure-zarr session; the TIF-only
            # timepoint origin lookup must tolerate that.
            raw_dir="",
            mask_dir="",
            additional_mask_dirs=[str(zarr_dir_with_positions)],
            additional_raw_dirs=[],
        )

        widgets.load_additional_layers(state, "Position_S0")

        assert zarr_mask_calls == [str(zarr_dir_with_positions)]
        assert tif_mask_calls == []

    def test_additional_zarr_mask_passes_cache_true(self, tmp_path: Path):
        """cache=True is required for napari 3D-mode support with Dask arrays."""
        from bfs2.visualization.widgets import _load_additional_zarr_mask

        mask_dir = tmp_path / "tracked"
        mask_dir.mkdir()
        _make_ome_zarr(
            mask_dir / "Position_S0.zarr",
            shape=(2, 1, 4, 16, 16),
            dtype=np.uint32,
            write_omero=False,
        )

        captured: list = []

        class _CaptureViewer:
            """Records the kwargs the loader passes to add_labels."""

            def add_labels(self, data, **kwargs):
                """Capture the layer kwargs instead of building a napari layer."""
                captured.append(kwargs)

        _load_additional_zarr_mask(_CaptureViewer(), str(mask_dir), "Position_S0", (0.5, 0.16, 0.16))

        assert len(captured) == 1
        assert captured[0]["cache"] is True
        assert captured[0]["multiscale"] is True

    def test_additional_zarr_image_passes_cache_true(self, tmp_path: Path):
        """cache=True is required for napari 3D-mode support with Dask arrays."""
        from bfs2.visualization.widgets import _load_additional_zarr_image

        raw_dir = tmp_path / "Raw"
        raw_dir.mkdir()
        _make_ome_zarr(raw_dir / "Position_S0.zarr", shape=(2, 2, 4, 16, 16))

        captured: list = []

        class _CaptureViewer:
            """Records the kwargs the loader passes to add_image."""

            def add_image(self, data, **kwargs):
                """Capture the layer kwargs instead of building a napari layer."""
                captured.append(kwargs)

        _load_additional_zarr_image(_CaptureViewer(), str(raw_dir), "Position_S0", (0.5, 0.16, 0.16))

        assert len(captured) == 2  # one layer per channel
        assert all(kw["cache"] is True for kw in captured)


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
        # No <project>/tracked/<base>_tracked/<scene>/ tree exists either.
        assert find_tracking_json_for_zarr(str(zarr_dir), "Position_S0") is None

    def test_find_in_postprocessed_container_layout(self, tmp_path: Path):
        """Test that the real ZarrOut layout resolves back to the tracked tree.

        Postprocessing writes <project>/ZarrOut/tracked/<base>_tracked/<scene>.zarr
        while tracking writes <project>/tracked/<base>_tracked/<scene>/tracking_data.json
        -- three levels up plus a <base>_tracked component.
        """
        _clear_lineage_cache()
        scene = "exp_H2B_S0"
        zarr_dir = tmp_path / "ZarrOut" / "tracked" / "masks_tracked"
        zarr_dir.mkdir(parents=True)
        _make_ome_zarr(zarr_dir / f"{scene}.zarr")

        scene_dir = tmp_path / "tracked" / "masks_tracked" / scene
        scene_dir.mkdir(parents=True)
        json_path = scene_dir / "tracking_data.json"
        json_path.write_text("{}")

        found = find_tracking_json_for_zarr(str(zarr_dir), scene)
        assert found is not None
        assert Path(found) == json_path

    def test_find_matches_scene_on_normalized_token(self, tmp_path: Path):
        """Test that a normalized 'S0' matches a long scene folder name.

        The dashboard and IPC pass the normalized token while the zarr selector
        holds the long stem, so matching must not be string equality.
        """
        _clear_lineage_cache()
        zarr_dir = tmp_path / "ZarrOut" / "tracked" / "masks_tracked"
        zarr_dir.mkdir(parents=True)

        scene_dir = tmp_path / "tracked" / "masks_tracked" / "20260220_H2B_lumenoid_long_S0"
        scene_dir.mkdir(parents=True)
        json_path = scene_dir / "tracking_data.json"
        json_path.write_text("{}")

        found = find_tracking_json_for_zarr(str(zarr_dir), "S0")
        assert found is not None
        assert Path(found) == json_path

    @staticmethod
    def _two_runs(root: Path, *, old_json: bool = True) -> tuple[Path, Path, Path]:
        """Scene ``x_S0`` tracked twice (``a_tracked`` older, ``b_tracked`` newer); ``a``'s masks are open."""
        old = root / "tracked" / "a_tracked" / "x_S0"
        new = root / "tracked" / "b_tracked" / "x_S0"
        for folder, mtime, with_json in ((old, 1_000_000, old_json), (new, 2_000_000, True)):
            folder.mkdir(parents=True)
            lut = folder / "object_id_to_track_id.csv"
            lut.write_text("scene_id,timepoint,object_id,track_id,parent_id\nx_S0,0,1,1,\n", encoding="utf-8")
            os.utime(lut, (mtime, mtime))
            if with_json:
                (folder / "tracking_data.json").write_text("{}", encoding="utf-8")
        zarr_dir = root / "ZarrOut" / "tracked" / "a_tracked"
        zarr_dir.mkdir(parents=True)
        _make_ome_zarr(zarr_dir / "x_S0.zarr")
        return zarr_dir, old, new

    def test_find_takes_the_lineage_of_the_run_whose_masks_are_open(self, tmp_path: Path):
        """Follow-up 7: the open mask zarr was converted from ``a_tracked``, so its lineage answers.

        The resolver returned the joined (newest) run's JSON, whose track ids are not the ones
        the open masks carry.
        """
        _clear_lineage_cache()
        zarr_dir, old, _ = self._two_runs(tmp_path)

        assert find_tracking_json_for_zarr(str(zarr_dir), "x_S0") == str(old / "tracking_data.json")
        # A normalized token matching one folder of the open masks' chain answers the same way.
        assert find_tracking_json_for_zarr(str(zarr_dir), "S0") == str(old / "tracking_data.json")

    def test_mask_zarr_run_dir_maps_the_mirror_back_to_its_run_folder(self, tmp_path: Path):
        """The open store's run folder: exact name, else one folder with the scene token, never a store."""
        from bfs2.visualization.zarr_loaders import _mask_zarr_run_dir

        zarr_dir, old, _ = self._two_runs(tmp_path)
        assert _mask_zarr_run_dir(zarr_dir, tmp_path, "x_S0") == old
        assert _mask_zarr_run_dir(zarr_dir, tmp_path, "S0") == old
        assert _mask_zarr_run_dir(zarr_dir, tmp_path, "S9") is None
        # Two folders of the chain carry S0: a bare token is ambiguous.
        (old.parent / "x_S0_BASELINE").mkdir()
        assert _mask_zarr_run_dir(zarr_dir, tmp_path, "S0") is None
        # Seen from inside the output folder, the zarr dir mirrors itself and holds stores, not runs.
        assert _mask_zarr_run_dir(zarr_dir, tmp_path / "ZarrOut", "S0") is None
        assert _mask_zarr_run_dir(zarr_dir, tmp_path / "ZarrOut", "x_S0.zarr") is None
        # Not under the project, or no tracked/ component: not a mirror.
        assert _mask_zarr_run_dir(zarr_dir, tmp_path / "elsewhere", "x_S0") is None
        plain = tmp_path / "ZarrOut" / "segmented"
        plain.mkdir()
        assert _mask_zarr_run_dir(plain, tmp_path, "x_S0") is None

    def test_find_never_takes_another_runs_lineage_for_the_open_masks(self, tmp_path: Path):
        """The run whose masks are open wrote no tracking_data.json: no lineage, not the newer run's."""
        _clear_lineage_cache()
        zarr_dir, _, _ = self._two_runs(tmp_path, old_json=False)

        assert find_tracking_json_for_zarr(str(zarr_dir), "x_S0") is None

    @pytest.mark.parametrize("removed", ["run", "chain"])
    def test_find_shows_no_lineage_when_the_open_masks_run_folder_is_gone(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], removed: str
    ):
        """The open store mirrors ``tracked/a_tracked/x_S0``, which was deleted: no lineage, not ``b_tracked``'s.

        ``_mask_zarr_run_dir`` answers ``None`` alike for "not a mirror" and "its run is gone", so the
        resolver handed back the other run's JSON, whose ids number tracks these masks may not carry.
        """
        import shutil

        _clear_lineage_cache()
        zarr_dir, old, _ = self._two_runs(tmp_path)
        shutil.rmtree(old if removed == "run" else old.parent)

        assert find_tracking_json_for_zarr(str(zarr_dir), "x_S0") is None
        assert f"tracking run {old}, which no longer exists" in capsys.readouterr().out

    def test_find_never_takes_a_sibling_run_of_the_scene_for_a_gone_mirror(self, tmp_path: Path):
        """The exact run folder is gone while ``x_S0_BASELINE`` carries the same token: that run is another run."""
        import shutil

        _clear_lineage_cache()
        zarr_dir, old, _ = self._two_runs(tmp_path)
        sibling = old.parent / "x_S0_BASELINE"
        sibling.mkdir()
        (sibling / "tracking_data.json").write_text("{}", encoding="utf-8")
        shutil.rmtree(old)

        assert find_tracking_json_for_zarr(str(zarr_dir), "x_S0") is None

    def test_mask_zarr_mirrored_run_is_named_only_from_the_project_root(self, tmp_path: Path):
        """The mirrored run is named whether or not it exists, and only where the store is a mirror."""
        from bfs2.visualization.zarr_loaders import _mask_zarr_mirrored_run

        zarr_dir, old, _ = self._two_runs(tmp_path)
        assert _mask_zarr_mirrored_run(zarr_dir, tmp_path, "x_S0") == old
        missing = tmp_path / "tracked" / "a_tracked" / "x_S9"
        _make_ome_zarr(zarr_dir / "x_S9.zarr")
        assert _mask_zarr_mirrored_run(zarr_dir, tmp_path, "x_S9") == missing
        # No such store open: nothing to tie a run to.
        assert _mask_zarr_mirrored_run(zarr_dir, tmp_path, "S0") is None
        # Seen from the output folder the stores sit in its own tracked/ tree: not a mirror.
        assert _mask_zarr_mirrored_run(zarr_dir, tmp_path / "ZarrOut", "x_S0") is None
        assert _mask_zarr_mirrored_run(zarr_dir, tmp_path / "elsewhere", "x_S0") is None
        plain = tmp_path / "ZarrOut" / "segmented"
        _make_ome_zarr(plain / "x_S0.zarr")
        assert _mask_zarr_mirrored_run(plain, tmp_path, "x_S0") is None
