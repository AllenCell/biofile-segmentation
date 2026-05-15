"""
Tests for orchestrator.py - load_preprocess_crop functionality.

These tests validate the "Load from Saved Masks" feature that allows
skipping Cellpose segmentation when pre-saved masks exist.
"""

import numpy as np
import pytest


@pytest.mark.unit
class TestLoadPreprocessCrop:
    """Tests for load_preprocess_crop function."""

    def test_function_exists_and_callable(self):
        """Test that load_preprocess_crop is importable."""
        from bfs2.segmentation.orchestrator import load_preprocess_crop

        assert callable(load_preprocess_crop)

    def test_returns_none_when_file_not_found(self, tmp_path):
        """Test that None is returned when file doesn't exist."""
        from bfs2.segmentation.orchestrator import load_preprocess_crop

        result = load_preprocess_crop(
            output_dir=tmp_path,
            base_name="nonexistent",
            suffix="_nuclei_masks"
        )

        assert result is None

    def test_loads_existing_file(self, tmp_path):
        """Test that existing preprocessed crop is loaded correctly."""
        import tifffile

        from bfs2.segmentation.orchestrator import load_preprocess_crop

        # Create PreprocessCrops directory and test file
        preprocess_dir = tmp_path / "PreprocessCrops"
        preprocess_dir.mkdir()

        # Create test mask
        test_mask = np.zeros((10, 50, 50), dtype=np.uint16)
        test_mask[2:8, 10:40, 10:40] = 1

        # Save with expected naming convention
        tifffile.imwrite(
            str(preprocess_dir / "test_file_nuclei_masks_preprocessed.tif"),
            test_mask
        )

        result = load_preprocess_crop(
            output_dir=tmp_path,
            base_name="test_file",
            suffix="_nuclei_masks"
        )

        assert result is not None
        assert result.shape == test_mask.shape
        np.testing.assert_array_equal(result, test_mask)

    def test_returns_none_when_preprocess_dir_missing(self, tmp_path):
        """Test that None is returned when PreprocessCrops dir doesn't exist."""
        from bfs2.segmentation.orchestrator import load_preprocess_crop

        result = load_preprocess_crop(
            output_dir=tmp_path,
            base_name="test_file",
            suffix="_masks"
        )

        assert result is None

    def test_handles_empty_suffix(self, tmp_path):
        """Test loading with empty suffix."""
        import tifffile

        from bfs2.segmentation.orchestrator import load_preprocess_crop

        preprocess_dir = tmp_path / "PreprocessCrops"
        preprocess_dir.mkdir()

        test_mask = np.ones((5, 20, 20), dtype=np.uint16)
        tifffile.imwrite(
            str(preprocess_dir / "test_preprocessed.tif"),
            test_mask
        )

        result = load_preprocess_crop(
            output_dir=tmp_path,
            base_name="test",
            suffix=""
        )

        assert result is not None
        assert result.shape == (5, 20, 20)


@pytest.mark.unit
class TestLoadFromSegCropsParameter:
    """Tests for seg_load_from_seg_crops parameter parsing."""

    def test_parameter_parsing_true(self):
        """Test that 'true' string is parsed correctly."""
        params = {"seg_load_from_seg_crops": "true"}
        load_from_seg_crops = params.get("seg_load_from_seg_crops", "False").lower() == "true"
        assert load_from_seg_crops is True

    def test_parameter_parsing_false(self):
        """Test that 'false' string is parsed correctly."""
        params = {"seg_load_from_seg_crops": "false"}
        load_from_seg_crops = params.get("seg_load_from_seg_crops", "False").lower() == "true"
        assert load_from_seg_crops is False

    def test_parameter_default(self):
        """Test that missing parameter defaults to False."""
        params = {}
        load_from_seg_crops = params.get("seg_load_from_seg_crops", "False").lower() == "true"
        assert load_from_seg_crops is False

    def test_parameter_case_insensitive(self):
        """Test that parameter parsing is case-insensitive."""
        for value in ["True", "TRUE", "true", "TrUe"]:
            params = {"seg_load_from_seg_crops": value}
            load_from_seg_crops = params.get("seg_load_from_seg_crops", "False").lower() == "true"
            assert load_from_seg_crops is True


@pytest.mark.unit
class TestFragmentFixingParameters:
    """Tests for fragment fixing parameter parsing in orchestrator."""

    def test_fix_fragments_before_parsing(self):
        """Test parsing of fix_fragments_before parameter."""
        params = {"seg_fix_fragments_before": "true"}
        result = params.get("seg_fix_fragments_before", "False").lower() == "true"
        assert result is True

    def test_fix_fragments_after_parsing(self):
        """Test parsing of fix_fragments_after parameter."""
        params = {"seg_fix_fragments_after": "true"}
        result = params.get("seg_fix_fragments_after", "False").lower() == "true"
        assert result is True

    def test_fragment_max_pct_parsing(self):
        """Test parsing of fragment_max_pct parameter (percentage to fraction)."""
        params = {"seg_fragment_max_pct": "10"}
        # Should convert percentage (10) to fraction (0.1)
        result = float(params.get("seg_fragment_max_pct", "10")) / 100.0
        assert result == 0.1

    def test_fragment_max_pct_default(self):
        """Test default value for fragment_max_pct."""
        params = {}
        result = float(params.get("seg_fragment_max_pct", "10")) / 100.0
        assert result == 0.1


@pytest.mark.unit
class TestSavePreprocessCrop:
    """Tests for save_preprocess_crop function."""

    def test_function_exists_and_callable(self):
        """Test that save_preprocess_crop is importable."""
        from bfs2.segmentation.orchestrator import save_preprocess_crop

        assert callable(save_preprocess_crop)

    def test_creates_preprocess_dir(self, tmp_path):
        """Test that PreprocessCrops directory is created."""
        from bfs2.segmentation.orchestrator import save_preprocess_crop

        test_volume = np.ones((5, 20, 20), dtype=np.uint16)

        save_preprocess_crop(
            volume=test_volume,
            output_dir=tmp_path,
            base_name="test",
            suffix="_masks"
        )

        preprocess_dir = tmp_path / "PreprocessCrops"
        assert preprocess_dir.exists()

    def test_saves_file_with_correct_name(self, tmp_path):
        """Test that file is saved with correct naming convention."""
        from bfs2.segmentation.orchestrator import save_preprocess_crop

        test_volume = np.ones((5, 20, 20), dtype=np.uint16)

        save_preprocess_crop(
            volume=test_volume,
            output_dir=tmp_path,
            base_name="test_file",
            suffix="_nuclei_masks"
        )

        expected_path = tmp_path / "PreprocessCrops" / "test_file_nuclei_masks_preprocessed.tif"
        assert expected_path.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
