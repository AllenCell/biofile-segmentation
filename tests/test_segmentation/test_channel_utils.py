"""Unit tests for bfs2.segmentation.channel_utils module.

Tests cover:
- standardize_to_zcyx for various input formats
- extract_roi_source_volume for ROI detection
- extract_visualization_volume for visualization
- select_segmentation_input_path for path selection logic
- create_composite_image for cytoplasm segmentation
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from bfs2.segmentation.channel_utils import (
    create_composite_image,
    extract_roi_source_volume,
    extract_visualization_volume,
    select_segmentation_input_path,
    standardize_to_zcyx,
)

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def volume_3d() -> np.ndarray:
    """Create 3D volume (Z, Y, X)."""
    return np.random.randint(0, 65535, (50, 512, 512), dtype=np.uint16)


@pytest.fixture
def volume_4d_zcyx() -> np.ndarray:
    """Create 4D volume (Z, C, Y, X) with 3 channels."""
    return np.random.randint(0, 65535, (50, 3, 512, 512), dtype=np.uint16)


@pytest.fixture
def volume_4d_czyx() -> np.ndarray:
    """Create 4D volume (C, Z, Y, X) with 3 channels."""
    return np.random.randint(0, 65535, (3, 50, 512, 512), dtype=np.uint16)


# ============================================================================
# standardize_to_zcyx Tests
# ============================================================================


class TestStandardizeToZCYX:
    """Tests for standardize_to_zcyx function."""

    @pytest.mark.unit
    def test_3d_input_passthrough(self, volume_3d):
        """Test that 3D input passes through unchanged."""
        is_mc, out, axis = standardize_to_zcyx(volume_3d, multichannel_input=False)

        assert is_mc is False
        assert out is volume_3d
        assert axis is None
        assert out.shape == (50, 512, 512)

    @pytest.mark.unit
    def test_3d_input_multichannel_false(self, volume_3d):
        """Test 3D input with multichannel_input=False."""
        is_mc, out, axis = standardize_to_zcyx(volume_3d, multichannel_input=False)

        assert is_mc is False
        assert out.shape == (50, 512, 512)
        assert axis is None

    @pytest.mark.unit
    def test_4d_zcyx_keep_multichannel(self, volume_4d_zcyx):
        """Test 4D Z,C,Y,X input keeping multichannel."""
        is_mc, out, axis = standardize_to_zcyx(volume_4d_zcyx, multichannel_input=True, explicit_channel_axis=1)

        assert is_mc is True
        assert out.shape == (50, 3, 512, 512)  # Z,C,Y,X unchanged
        assert axis == 1

    @pytest.mark.unit
    def test_4d_czyx_convert_to_zcyx(self, volume_4d_czyx):
        """Test 4D C,Z,Y,X input converted to Z,C,Y,X."""
        is_mc, out, axis = standardize_to_zcyx(volume_4d_czyx, multichannel_input=True, explicit_channel_axis=0)

        assert is_mc is True
        assert out.shape == (50, 3, 512, 512)  # Transposed to Z,C,Y,X
        assert axis == 1

    @pytest.mark.unit
    def test_4d_zcyx_reduce_by_select(self, volume_4d_zcyx):
        """Test 4D Z,C,Y,X reduced to 3D by channel selection."""
        is_mc, out, axis = standardize_to_zcyx(
            volume_4d_zcyx,
            multichannel_input=False,
            input_channel_handling="select",
            input_channel_index=1,
            explicit_channel_axis=1,
        )

        assert is_mc is False
        assert out.shape == (50, 512, 512)
        assert axis is None
        # Verify correct channel was selected
        np.testing.assert_array_equal(out, volume_4d_zcyx[:, 1, :, :])

    @pytest.mark.unit
    def test_4d_czyx_reduce_by_select(self, volume_4d_czyx):
        """Test 4D C,Z,Y,X reduced to 3D by channel selection."""
        is_mc, out, axis = standardize_to_zcyx(
            volume_4d_czyx,
            multichannel_input=False,
            input_channel_handling="select",
            input_channel_index=2,
            explicit_channel_axis=0,
        )

        assert is_mc is False
        assert out.shape == (50, 512, 512)
        assert axis is None
        # Verify correct channel was selected
        np.testing.assert_array_equal(out, volume_4d_czyx[2])

    @pytest.mark.unit
    def test_4d_zcyx_reduce_by_max(self, volume_4d_zcyx):
        """Test 4D Z,C,Y,X reduced to 3D by max projection."""
        is_mc, out, axis = standardize_to_zcyx(
            volume_4d_zcyx, multichannel_input=False, input_channel_handling="max", explicit_channel_axis=1
        )

        assert is_mc is False
        assert out.shape == (50, 512, 512)
        assert axis is None
        # Verify max projection
        np.testing.assert_array_equal(out, volume_4d_zcyx.max(axis=1))

    @pytest.mark.unit
    def test_4d_czyx_reduce_by_max(self, volume_4d_czyx):
        """Test 4D C,Z,Y,X reduced to 3D by max projection."""
        is_mc, out, axis = standardize_to_zcyx(
            volume_4d_czyx, multichannel_input=False, input_channel_handling="max", explicit_channel_axis=0
        )

        assert is_mc is False
        assert out.shape == (50, 512, 512)
        assert axis is None
        # Verify max projection
        np.testing.assert_array_equal(out, volume_4d_czyx.max(axis=0))

    @pytest.mark.unit
    def test_auto_detect_channel_axis_small(self):
        """Test auto-detection of channel axis for small first dim."""
        # Shape (3, 50, 512, 512) - first dim is 3, should be detected as C
        vol = np.zeros((3, 50, 512, 512), dtype=np.uint16)

        is_mc, out, axis = standardize_to_zcyx(
            vol,
            multichannel_input=True,
            explicit_channel_axis=None,  # Auto-detect
        )

        assert is_mc is True
        assert out.shape == (50, 3, 512, 512)  # Transposed to Z,C,Y,X
        assert axis == 1

    @pytest.mark.unit
    def test_auto_detect_channel_axis_large(self):
        """Test auto-detection of channel axis for large first dim."""
        # Shape (50, 3, 512, 512) - first dim is 50, should be Z
        vol = np.zeros((50, 3, 512, 512), dtype=np.uint16)

        is_mc, out, axis = standardize_to_zcyx(
            vol,
            multichannel_input=True,
            explicit_channel_axis=None,  # Auto-detect
        )

        assert is_mc is True
        assert out.shape == (50, 3, 512, 512)  # Already Z,C,Y,X
        assert axis == 1

    @pytest.mark.unit
    def test_invalid_ndim_raises(self):
        """Test that invalid ndim raises ValueError."""
        vol_2d = np.zeros((512, 512), dtype=np.uint16)

        with pytest.raises(ValueError, match="Unsupported image ndim=2"):
            standardize_to_zcyx(vol_2d, multichannel_input=False)

    @pytest.mark.unit
    def test_invalid_ndim_5d_raises(self):
        """Test that 5D input raises ValueError."""
        vol_5d = np.zeros((2, 50, 3, 512, 512), dtype=np.uint16)

        with pytest.raises(ValueError, match="Unsupported image ndim=5"):
            standardize_to_zcyx(vol_5d, multichannel_input=False)

    @pytest.mark.unit
    def test_channel_index_bounds_check(self, volume_4d_zcyx):
        """Test that out-of-bounds channel index uses 0."""
        is_mc, out, axis = standardize_to_zcyx(
            volume_4d_zcyx,
            multichannel_input=False,
            input_channel_handling="select",
            input_channel_index=99,  # Out of bounds
            explicit_channel_axis=1,
        )

        assert is_mc is False
        assert out.shape == (50, 512, 512)
        # Should fall back to channel 0
        np.testing.assert_array_equal(out, volume_4d_zcyx[:, 0, :, :])


# ============================================================================
# extract_roi_source_volume Tests
# ============================================================================


class TestExtractROISourceVolume:
    """Tests for extract_roi_source_volume function."""

    @pytest.mark.unit
    def test_3d_passthrough(self, volume_3d):
        """Test that 3D volume passes through unchanged."""
        out = extract_roi_source_volume(volume_3d)

        assert out is volume_3d
        assert out.shape == (50, 512, 512)

    @pytest.mark.unit
    def test_4d_select_channel(self, volume_4d_zcyx):
        """Test 4D volume channel selection."""
        out = extract_roi_source_volume(volume_4d_zcyx, roi_source="channel", roi_source_channel_index=1)

        assert out.shape == (50, 512, 512)
        np.testing.assert_array_equal(out, volume_4d_zcyx[:, 1, :, :])

    @pytest.mark.unit
    def test_4d_max_projection(self, volume_4d_zcyx):
        """Test 4D volume max projection excludes brightfield (channel 0)."""
        out = extract_roi_source_volume(volume_4d_zcyx, roi_source="max")

        assert out.shape == (50, 512, 512)
        # Max projection excludes brightfield channel (default channel 0)
        expected = volume_4d_zcyx[:, 1:, :, :].max(axis=1)
        np.testing.assert_array_equal(out, expected)

    @pytest.mark.unit
    def test_4d_invalid_channel_fallback_to_max(self, volume_4d_zcyx):
        """Test that invalid channel index falls back to max."""
        out = extract_roi_source_volume(
            volume_4d_zcyx,
            roi_source="channel",
            roi_source_channel_index=99,  # Out of bounds
        )

        assert out.shape == (50, 512, 512)
        np.testing.assert_array_equal(out, volume_4d_zcyx.max(axis=1))

    @pytest.mark.unit
    def test_5d_raises_error(self):
        """Test that 5D volume raises ValueError."""
        vol_5d = np.zeros((2, 50, 3, 512, 512), dtype=np.uint16)

        with pytest.raises(ValueError, match="Unsupported volume ndim=5"):
            extract_roi_source_volume(vol_5d)


# ============================================================================
# extract_visualization_volume Tests
# ============================================================================


class TestExtractVisualizationVolume:
    """Tests for extract_visualization_volume function."""

    @pytest.mark.unit
    def test_identical_to_roi_source(self, volume_4d_zcyx):
        """Test that it behaves identically to extract_roi_source_volume."""
        roi_out = extract_roi_source_volume(volume_4d_zcyx, roi_source="channel", roi_source_channel_index=1)
        viz_out = extract_visualization_volume(volume_4d_zcyx, roi_source="channel", roi_source_channel_index=1)

        np.testing.assert_array_equal(roi_out, viz_out)


# ============================================================================
# select_segmentation_input_path Tests
# ============================================================================


class TestSelectSegmentationInputPath:
    """Tests for select_segmentation_input_path function."""

    @pytest.mark.unit
    def test_custom_path_priority(self, tmp_path):
        """Test that custom_input_path takes priority."""
        custom_file = tmp_path / "custom_input.tiff"
        custom_file.touch()
        raw_file = tmp_path / "raw.nd2"
        raw_file.touch()

        result = select_segmentation_input_path(
            raw_path=raw_file, project_root=tmp_path, use_denoised=True, custom_input_path=str(custom_file)
        )

        assert result == custom_file

    @pytest.mark.unit
    def test_custom_path_not_exists_raises(self, tmp_path):
        """Test that nonexistent custom path raises error."""
        with pytest.raises(FileNotFoundError, match="Custom input path does not exist"):
            select_segmentation_input_path(
                raw_path=tmp_path / "raw.nd2", project_root=tmp_path, custom_input_path="/nonexistent/path.tiff"
            )

    @pytest.mark.unit
    def test_denoised_directory_channel_pattern(self, tmp_path):
        """Test Denoised directory with channel pattern matching."""
        denoised_dir = tmp_path / "Denoised"
        denoised_dir.mkdir()
        channel_file = denoised_dir / "volume_C0_denoised.tiff"
        channel_file.touch()

        result = select_segmentation_input_path(
            raw_path=tmp_path / "raw.nd2", project_root=tmp_path, use_denoised=True, channel_index=0
        )

        assert result == channel_file

    @pytest.mark.unit
    def test_denoised_directory_fallback_to_any_tiff(self, tmp_path):
        """Test Denoised directory fallback to any TIFF."""
        denoised_dir = tmp_path / "Denoised"
        denoised_dir.mkdir()
        tiff_file = denoised_dir / "some_file.tif"
        tiff_file.touch()

        result = select_segmentation_input_path(
            raw_path=tmp_path / "raw.nd2",
            project_root=tmp_path,
            use_denoised=True,
            channel_index=5,  # No file matches this channel
        )

        assert result == tiff_file

    @pytest.mark.unit
    def test_raw_directory_priority(self, tmp_path):
        """Test Raw directory selection when use_raw=True."""
        raw_dir = tmp_path / "Raw"
        raw_dir.mkdir()
        channel_file = raw_dir / "volume_C1_raw.tiff"
        channel_file.touch()

        result = select_segmentation_input_path(
            raw_path=tmp_path / "raw.nd2", project_root=tmp_path, use_denoised=False, use_raw=True, channel_index=1
        )

        assert result == channel_file

    @pytest.mark.unit
    def test_raw_directory_no_tiffs_raises(self, tmp_path):
        """Test Raw directory with no TIFFs raises error."""
        raw_dir = tmp_path / "Raw"
        raw_dir.mkdir()
        # Create non-TIFF file
        (raw_dir / "readme.txt").touch()

        with pytest.raises(FileNotFoundError, match="No TIFF files found"):
            select_segmentation_input_path(
                raw_path=tmp_path / "raw.nd2", project_root=tmp_path, use_denoised=False, use_raw=True, channel_index=0
            )

    @pytest.mark.unit
    def test_fallback_to_raw_path(self, tmp_path):
        """Test fallback to original raw_path."""
        raw_file = tmp_path / "raw.nd2"
        raw_file.touch()

        result = select_segmentation_input_path(
            raw_path=raw_file, project_root=tmp_path, use_denoised=False, use_raw=False
        )

        assert result == raw_file

    @pytest.mark.unit
    def test_raw_path_not_exists_raises(self, tmp_path):
        """Test that nonexistent raw_path raises error."""
        with pytest.raises(FileNotFoundError, match="Raw input path does not exist"):
            select_segmentation_input_path(
                raw_path=tmp_path / "nonexistent.nd2", project_root=tmp_path, use_denoised=False, use_raw=False
            )

    @pytest.mark.unit
    def test_empty_custom_path_ignored(self, tmp_path):
        """Test that empty custom_input_path is ignored."""
        raw_file = tmp_path / "raw.nd2"
        raw_file.touch()

        result = select_segmentation_input_path(
            raw_path=raw_file, project_root=tmp_path, custom_input_path="", use_denoised=False
        )

        assert result == raw_file

    @pytest.mark.unit
    def test_none_string_custom_path_ignored(self, tmp_path):
        """Test that 'none' string custom_input_path is ignored."""
        raw_file = tmp_path / "raw.nd2"
        raw_file.touch()

        result = select_segmentation_input_path(
            raw_path=raw_file, project_root=tmp_path, custom_input_path="none", use_denoised=False
        )

        assert result == raw_file


# ============================================================================
# create_composite_image Tests
# ============================================================================


class TestCreateCompositeImage:
    """Tests for create_composite_image function."""

    @pytest.mark.unit
    def test_creates_correct_shape(self):
        """Test that composite has correct shape."""
        nuclei = np.zeros((50, 512, 512), dtype=np.uint16)
        cyto = np.zeros((50, 512, 512), dtype=np.uint16)

        composite = create_composite_image(nuclei, cyto)

        assert composite.shape == (50, 2, 512, 512)

    @pytest.mark.unit
    def test_preserves_dtype(self):
        """Test that dtype is preserved."""
        nuclei = np.zeros((50, 512, 512), dtype=np.uint16)
        cyto = np.zeros((50, 512, 512), dtype=np.uint16)

        composite = create_composite_image(nuclei, cyto)

        assert composite.dtype == np.uint16

    @pytest.mark.unit
    def test_correct_channel_order(self):
        """Test that channels are in correct order."""
        nuclei = np.ones((10, 100, 100), dtype=np.uint16) * 100
        cyto = np.ones((10, 100, 100), dtype=np.uint16) * 200

        composite = create_composite_image(nuclei, cyto)

        # Channel 0 should be cyto (Cellpose 4+ expects cyto first)
        np.testing.assert_array_equal(composite[:, 0, :, :], cyto)
        # Channel 1 should be nuclei
        np.testing.assert_array_equal(composite[:, 1, :, :], nuclei)

    @pytest.mark.unit
    def test_mismatched_shapes_raises(self):
        """Test that mismatched shapes raise ValueError."""
        nuclei = np.zeros((50, 512, 512), dtype=np.uint16)
        cyto = np.zeros((50, 256, 256), dtype=np.uint16)  # Different Y,X

        with pytest.raises(ValueError, match="Channel shapes must match"):
            create_composite_image(nuclei, cyto)

    @pytest.mark.unit
    def test_non_3d_input_raises(self):
        """Test that non-3D input raises ValueError."""
        nuclei = np.zeros((50, 512), dtype=np.uint16)  # 2D
        cyto = np.zeros((50, 512, 512), dtype=np.uint16)

        with pytest.raises(ValueError, match="Expected 3D inputs"):
            create_composite_image(nuclei, cyto)

    @pytest.mark.unit
    def test_4d_input_raises(self):
        """Test that 4D input raises ValueError."""
        nuclei = np.zeros((50, 2, 512, 512), dtype=np.uint16)  # 4D
        cyto = np.zeros((50, 512, 512), dtype=np.uint16)

        with pytest.raises(ValueError, match="Expected 3D inputs"):
            create_composite_image(nuclei, cyto)

    @pytest.mark.unit
    def test_small_volume(self):
        """Test with minimal volume size."""
        nuclei = np.array([[[1, 2], [3, 4]]], dtype=np.uint16)
        cyto = np.array([[[5, 6], [7, 8]]], dtype=np.uint16)

        composite = create_composite_image(nuclei, cyto)

        assert composite.shape == (1, 2, 2, 2)
        # Channel 0 is cyto, channel 1 is nuclei (Cellpose 4+ order)
        assert composite[0, 0, 0, 0] == 5  # cyto
        assert composite[0, 1, 0, 0] == 1  # nuclei


# ============================================================================
# channel_token / resolve_compartment_channel_token
# ============================================================================


def _write_params_csv(project_root: Path, rows: dict[str, str]) -> None:
    """Write a minimal processing_parameters.csv under <project_root>/configs/."""
    configs = project_root / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    lines = ["Parameter,Value,Stage,Description"]
    for k, v in rows.items():
        lines.append(f"{k},{v},io,")
    (configs / "processing_parameters.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestChannelToken:
    """Tests for channel_token."""

    @pytest.mark.unit
    def test_formats_index_with_trailing_underscore(self):
        """Test that the token brackets the index with underscores."""
        from bfs2.segmentation.channel_utils import channel_token

        assert channel_token(0) == "_C0_"
        assert channel_token(1) == "_C1_"
        assert channel_token(10) == "_C10_"

    @pytest.mark.unit
    def test_token_disambiguates_one_from_ten(self):
        """Test that _C1_ does not substring-match _C10_."""
        from bfs2.segmentation.channel_utils import channel_token

        assert channel_token(1) not in "img_S0_C10_T0001_masks.tif"
        assert channel_token(1) in "img_S0_C1_T0001_masks.tif"


class TestResolveCompartmentChannelToken:
    """Tests for resolve_compartment_channel_token."""

    @pytest.mark.unit
    def test_nuclei_reads_nuclei_channel_index(self, tmp_path):
        """Test that the nuclei compartment resolves nuclei_channel_index."""
        from bfs2.segmentation.channel_utils import resolve_compartment_channel_token

        _write_params_csv(tmp_path, {"nuclei_channel_index": "1"})
        assert resolve_compartment_channel_token(tmp_path, "nuclei") == "_C1_"

    @pytest.mark.unit
    def test_nuclei_prefers_lf_then_falls_back(self, tmp_path):
        """Test that lf_nuclei_channel_index takes precedence over nuclei_channel_index."""
        from bfs2.segmentation.channel_utils import resolve_compartment_channel_token

        _write_params_csv(tmp_path, {"lf_nuclei_channel_index": "3", "nuclei_channel_index": "1"})
        assert resolve_compartment_channel_token(tmp_path, "nuclei") == "_C3_"

    @pytest.mark.unit
    def test_cell_reads_cyto_channel_index(self, tmp_path):
        """Test that the cell compartment resolves cyto_channel_index."""
        from bfs2.segmentation.channel_utils import resolve_compartment_channel_token

        _write_params_csv(tmp_path, {"cyto_channel_index": "0", "nuclei_channel_index": "1"})
        assert resolve_compartment_channel_token(tmp_path, "cell") == "_C0_"

    @pytest.mark.unit
    def test_missing_csv_returns_empty(self, tmp_path):
        """Test that a project without a params CSV yields no token."""
        from bfs2.segmentation.channel_utils import resolve_compartment_channel_token

        assert resolve_compartment_channel_token(tmp_path, "nuclei") == ""

    @pytest.mark.unit
    def test_blank_param_returns_empty(self, tmp_path):
        """Test that an unset (blank) channel index yields no token."""
        from bfs2.segmentation.channel_utils import resolve_compartment_channel_token

        _write_params_csv(tmp_path, {"nuclei_channel_index": ""})
        assert resolve_compartment_channel_token(tmp_path, "nuclei") == ""


# ============================================================================
# resolve_roi_detection_volume Tests
# ============================================================================


class TestResolveRoiDetectionVolume:
    """Tests for resolve_roi_detection_volume (ROI channel / max-projection resolver)."""

    @staticmethod
    def _fakes(disk: dict[int, np.ndarray] | None = None):
        """Build (load_channel_volume, discover_channel_indices) closures over a dict."""
        disk = disk or {}
        loads: list[int] = []

        def load_channel_volume(idx: int):
            loads.append(idx)
            return disk.get(idx)

        def discover_channel_indices():
            return sorted(disk.keys())

        return load_channel_volume, discover_channel_indices, loads

    @pytest.mark.unit
    def test_channel_in_memory_nuclei_no_disk_io(self):
        """Requested channel == nuclei index reuses nuclei_vol without disk reads."""
        from bfs2.segmentation.channel_utils import resolve_roi_detection_volume

        nuc = np.ones((4, 8, 8), dtype=np.uint16)
        load, discover, loads = self._fakes()
        roi_vol, suffix, z_extra = resolve_roi_detection_volume(
            roi_source="channel",
            roi_source_channel_index=0,
            brightfield_channel=0,
            nuclei_ch_idx=0,
            nuclei_vol=nuc,
            cyto_ch_idx=None,
            cyto_vol=None,
            load_channel_volume=load,
            discover_channel_indices=discover,
        )
        assert roi_vol is nuc
        assert suffix == "_C0"
        assert z_extra is None
        assert loads == []

    @pytest.mark.unit
    def test_channel_in_memory_cyto(self):
        """Requested channel == cyto index reuses cyto_vol; z_extra is nuclei."""
        from bfs2.segmentation.channel_utils import resolve_roi_detection_volume

        nuc = np.ones((4, 8, 8), dtype=np.uint16)
        cyto = np.full((4, 8, 8), 2, dtype=np.uint16)
        load, discover, loads = self._fakes()
        roi_vol, suffix, z_extra = resolve_roi_detection_volume(
            roi_source="channel",
            roi_source_channel_index=1,
            brightfield_channel=0,
            nuclei_ch_idx=0,
            nuclei_vol=nuc,
            cyto_ch_idx=1,
            cyto_vol=cyto,
            load_channel_volume=load,
            discover_channel_indices=discover,
        )
        assert roi_vol is cyto
        assert suffix == "_C1"
        assert z_extra == [nuc]
        assert loads == []

    @pytest.mark.unit
    def test_channel_requires_disk_load(self):
        """Requested channel not in memory is loaded from disk (BUG 1 fix)."""
        from bfs2.segmentation.channel_utils import resolve_roi_detection_volume

        nuc = np.ones((4, 8, 8), dtype=np.uint16)
        membrane = np.full((4, 8, 8), 5, dtype=np.uint16)
        load, discover, loads = self._fakes({1: membrane})
        roi_vol, suffix, z_extra = resolve_roi_detection_volume(
            roi_source="channel",
            roi_source_channel_index=1,
            brightfield_channel=0,
            nuclei_ch_idx=0,
            nuclei_vol=nuc,
            cyto_ch_idx=None,
            cyto_vol=None,
            load_channel_volume=load,
            discover_channel_indices=discover,
        )
        assert roi_vol is membrane
        assert suffix == "_C1"
        assert z_extra == [nuc]
        assert loads == [1]

    @pytest.mark.unit
    def test_channel_missing_falls_back_to_nuclei(self):
        """Requested channel with no file falls back to nuclei with _C{nuc} suffix."""
        from bfs2.segmentation.channel_utils import resolve_roi_detection_volume

        nuc = np.ones((4, 8, 8), dtype=np.uint16)
        load, discover, loads = self._fakes({})  # channel 1 not on disk
        roi_vol, suffix, z_extra = resolve_roi_detection_volume(
            roi_source="channel",
            roi_source_channel_index=1,
            brightfield_channel=0,
            nuclei_ch_idx=0,
            nuclei_vol=nuc,
            cyto_ch_idx=None,
            cyto_vol=None,
            load_channel_volume=load,
            discover_channel_indices=discover,
        )
        assert roi_vol is nuc
        assert suffix == "_C0"
        assert z_extra is None
        assert loads == [1]

    @pytest.mark.unit
    def test_channel_shape_mismatch_falls_back_to_nuclei(self):
        """A loaded channel whose shape != nuclei shape is rejected -> nuclei fallback."""
        from bfs2.segmentation.channel_utils import resolve_roi_detection_volume

        nuc = np.ones((4, 8, 8), dtype=np.uint16)
        wrong = np.ones((4, 8, 16), dtype=np.uint16)
        load, discover, _ = self._fakes({1: wrong})
        roi_vol, suffix, z_extra = resolve_roi_detection_volume(
            roi_source="channel",
            roi_source_channel_index=1,
            brightfield_channel=0,
            nuclei_ch_idx=0,
            nuclei_vol=nuc,
            cyto_ch_idx=None,
            cyto_vol=None,
            load_channel_volume=load,
            discover_channel_indices=discover,
        )
        assert roi_vol is nuc
        assert suffix == "_C0"

    @pytest.mark.unit
    def test_max_projection_excludes_brightfield(self):
        """Max projection maxes over FL channels and excludes the brightfield channel."""
        from bfs2.segmentation.channel_utils import resolve_roi_detection_volume

        # C0 = brightfield (bright, should be excluded), C1 nuclei, C2 membrane.
        bf = np.full((2, 4, 4), 100, dtype=np.uint16)
        nuc = np.full((2, 4, 4), 3, dtype=np.uint16)
        mem = np.full((2, 4, 4), 7, dtype=np.uint16)
        load, discover, loads = self._fakes({0: bf, 1: nuc, 2: mem})
        roi_vol, suffix, z_extra = resolve_roi_detection_volume(
            roi_source="max",
            roi_source_channel_index=1,
            brightfield_channel=0,
            nuclei_ch_idx=1,
            nuclei_vol=nuc,
            cyto_ch_idx=None,
            cyto_vol=None,
            load_channel_volume=load,
            discover_channel_indices=discover,
        )
        # max(nuc=3, mem=7) == 7 everywhere; brightfield (100) excluded.
        assert np.all(roi_vol == 7)
        assert suffix == "_Cmax"
        assert z_extra is None
        # nuclei was in memory (idx 1), so only the membrane channel is read from disk.
        assert loads == [2]

    @pytest.mark.unit
    def test_max_projection_single_fl_channel(self):
        """Max projection over a single FL channel equals that channel."""
        from bfs2.segmentation.channel_utils import resolve_roi_detection_volume

        bf = np.full((2, 4, 4), 100, dtype=np.uint16)
        nuc = np.full((2, 4, 4), 9, dtype=np.uint16)
        load, discover, _ = self._fakes({0: bf, 1: nuc})
        roi_vol, suffix, _z = resolve_roi_detection_volume(
            roi_source="max",
            roi_source_channel_index=1,
            brightfield_channel=0,
            nuclei_ch_idx=1,
            nuclei_vol=nuc,
            cyto_ch_idx=None,
            cyto_vol=None,
            load_channel_volume=load,
            discover_channel_indices=discover,
        )
        assert np.all(roi_vol == 9)
        assert suffix == "_Cmax"

    @pytest.mark.unit
    def test_max_projection_includes_in_memory_compartments(self):
        """In-memory nuclei/cyto join the projection even when not discoverable.

        A cyto override living outside the sibling folder won't appear in
        discover_channel_indices(); it must still contribute to the projection.
        """
        from bfs2.segmentation.channel_utils import resolve_roi_detection_volume

        nuc = np.full((2, 4, 4), 3, dtype=np.uint16)
        cyto = np.full((2, 4, 4), 7, dtype=np.uint16)
        load, discover, loads = self._fakes({})  # nothing discoverable on disk
        roi_vol, suffix, z_extra = resolve_roi_detection_volume(
            roi_source="max",
            roi_source_channel_index=1,
            brightfield_channel=0,
            nuclei_ch_idx=1,
            nuclei_vol=nuc,
            cyto_ch_idx=2,
            cyto_vol=cyto,
            load_channel_volume=load,
            discover_channel_indices=discover,
        )
        assert np.all(roi_vol == 7)  # max(nuc=3, cyto=7)
        assert suffix == "_Cmax"
        assert z_extra is None
        assert loads == []  # both compartments served from memory, no disk reads

    @pytest.mark.unit
    def test_max_projection_no_fl_channels_falls_back(self):
        """Max projection with only the brightfield channel present falls back to nuclei."""
        from bfs2.segmentation.channel_utils import resolve_roi_detection_volume

        nuc = np.full((2, 4, 4), 3, dtype=np.uint16)
        # Only channel 0 (brightfield) discoverable; it is excluded, leaving nothing.
        load, discover, _ = self._fakes({0: np.full((2, 4, 4), 100, dtype=np.uint16)})
        roi_vol, suffix, z_extra = resolve_roi_detection_volume(
            roi_source="max",
            roi_source_channel_index=0,
            brightfield_channel=0,
            nuclei_ch_idx=0,
            nuclei_vol=nuc,
            cyto_ch_idx=None,
            cyto_vol=None,
            load_channel_volume=load,
            discover_channel_indices=discover,
        )
        assert roi_vol is nuc
        assert suffix == "_C0"
        assert z_extra is None
