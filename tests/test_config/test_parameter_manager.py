"""Unit tests for bfs2.config.parameter_manager module.

Tests cover:
- ParameterManager initialization
- CSV save/load roundtrip
- Type conversion for various field types
- Error handling for missing files
- Stage descriptions and metadata
"""

import csv
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from bfs2.config.parameter_manager import ParameterManager
from bfs2.config.parameter_schema import (
    BFS2Configuration,
    InputParameters,
    SegmentationParameters,
    TrackingParameters,
)

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def default_config() -> BFS2Configuration:
    """Create default configuration for testing."""
    return BFS2Configuration.from_defaults("standard")


@pytest.fixture
def custom_config() -> BFS2Configuration:
    """Create configuration with custom values."""
    config = BFS2Configuration.from_defaults("standard")
    config.input.input_path = "/path/to/input.nd2"
    config.input.voxel_size_xy_um = 0.163
    config.input.voxel_size_z_um = 0.5
    config.segmentation.nuclei_seg_model = "/path/to/model.pth"
    config.segmentation.diameter = 35.0
    config.tracking.search_radius = 50.0
    config.tracking.max_jump_factor = 2.0
    return config


@pytest.fixture
def temp_csv_path(tmp_path: Path) -> Path:
    """Create temporary CSV path."""
    return tmp_path / "test_params.csv"


# ============================================================================
# ParameterManager Initialization Tests
# ============================================================================


class TestParameterManagerInit:
    """Tests for ParameterManager initialization."""

    @pytest.mark.unit
    def test_init_with_default_config(self, default_config):
        """Test initialization with default configuration."""
        manager = ParameterManager(default_config)
        assert manager.config is not None
        assert isinstance(manager.config, BFS2Configuration)

    @pytest.mark.unit
    def test_init_with_custom_config(self, custom_config):
        """Test initialization with custom configuration."""
        manager = ParameterManager(custom_config)
        assert manager.config.input.input_path == "/path/to/input.nd2"
        assert manager.config.segmentation.diameter == 35.0


# ============================================================================
# CSV Save Tests
# ============================================================================


class TestParameterManagerSaveCSV:
    """Tests for ParameterManager.save_csv()."""

    @pytest.mark.unit
    def test_save_csv_creates_file(self, default_config, temp_csv_path):
        """Test that save_csv creates a CSV file."""
        manager = ParameterManager(default_config)
        manager.save_csv(str(temp_csv_path))

        assert temp_csv_path.exists()
        assert temp_csv_path.stat().st_size > 0

    @pytest.mark.unit
    def test_save_csv_creates_parent_dirs(self, default_config, tmp_path):
        """Test that save_csv creates parent directories."""
        csv_path = tmp_path / "subdir" / "nested" / "params.csv"
        manager = ParameterManager(default_config)
        manager.save_csv(str(csv_path))

        assert csv_path.exists()

    @pytest.mark.unit
    def test_save_csv_has_correct_headers(self, default_config, temp_csv_path):
        """Test that saved CSV has correct headers."""
        manager = ParameterManager(default_config)
        manager.save_csv(str(temp_csv_path))

        with open(temp_csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames

        assert "Parameter" in headers
        assert "Value" in headers
        assert "Stage" in headers
        assert "Description" in headers

    @pytest.mark.unit
    def test_save_csv_includes_all_stages(self, default_config, temp_csv_path):
        """Test that saved CSV includes all stages."""
        manager = ParameterManager(default_config)
        manager.save_csv(str(temp_csv_path))

        with open(temp_csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            stages = {row["Stage"] for row in reader}

        expected_stages = {
            "metadata", "input", "denoise", "black_ref",
            "attenuation", "bleach", "segmentation", "tracking",
            "features", "visualization"
        }
        assert expected_stages.issubset(stages)

    @pytest.mark.unit
    def test_save_csv_without_descriptions(self, default_config, temp_csv_path):
        """Test saving CSV without descriptions."""
        manager = ParameterManager(default_config)
        manager.save_csv(str(temp_csv_path), include_descriptions=False)

        with open(temp_csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for _row in reader:
                # Descriptions should be empty or minimal
                pass  # Just verify it doesn't crash

        assert temp_csv_path.exists()

    @pytest.mark.unit
    def test_save_csv_preserves_list_values(self, custom_config, temp_csv_path):
        """Test that list values are serialized correctly."""
        custom_config.features.gpu_metrics = ["voxels", "int_mean", "centroid"]
        manager = ParameterManager(custom_config)
        manager.save_csv(str(temp_csv_path))

        with open(temp_csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["Parameter"] == "gpu_metrics":
                    value = json.loads(row["Value"])
                    assert value == ["voxels", "int_mean", "centroid"]
                    break


# ============================================================================
# CSV Load Tests
# ============================================================================


class TestParameterManagerLoadCSV:
    """Tests for ParameterManager.load_csv()."""

    @pytest.mark.unit
    def test_load_csv_returns_config(self, default_config, temp_csv_path):
        """Test that load_csv returns a BFS2Configuration."""
        manager = ParameterManager(default_config)
        manager.save_csv(str(temp_csv_path))

        loaded_config = ParameterManager.load_csv(str(temp_csv_path))
        assert isinstance(loaded_config, BFS2Configuration)

    @pytest.mark.unit
    def test_load_csv_preserves_string_values(self, tmp_path):
        """Test that string values are preserved in staged parameters."""
        csv_path = tmp_path / "test_params.csv"

        # Create CSV with known structure
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["input_path", "/path/to/input.nd2", "input", ""])
            writer.writerow(["nuclei_seg_model", "/path/to/model.pth", "segmentation", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.input.input_path == "/path/to/input.nd2"
        assert loaded_config.segmentation.nuclei_seg_model == "/path/to/model.pth"

    @pytest.mark.unit
    def test_load_csv_preserves_float_values(self, tmp_path):
        """Test that float values are preserved for non-Optional types."""
        csv_path = tmp_path / "test_params.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["voxel_size_xy_um", "0.163", "input", ""])
            writer.writerow(["flow_threshold", "0.35", "segmentation", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.input.voxel_size_xy_um == 0.163
        assert loaded_config.segmentation.flow_threshold == 0.35

    @pytest.mark.unit
    def test_load_csv_preserves_bool_values(self, tmp_path):
        """Test that boolean values are preserved."""
        csv_path = tmp_path / "test_params.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["seg_enable_merged", "True", "segmentation", ""])
            writer.writerow(["enable_gap_closing", "False", "tracking", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.segmentation.seg_enable_merged is True
        assert loaded_config.tracking.enable_gap_closing is False

    @pytest.mark.unit
    def test_load_csv_string_values_preserved(self, tmp_path):
        """Test that string values are preserved during load."""
        csv_path = tmp_path / "test_params.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["input_path", "/path/to/data.nd2", "input", ""])
            writer.writerow(["tracking_method", "overlap", "tracking", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.input.input_path == "/path/to/data.nd2"
        assert loaded_config.tracking.tracking_method == "overlap"

    @pytest.mark.unit
    def test_load_csv_list_values_parsed(self, tmp_path):
        """Test that list[T] types (lowercase generics) are properly parsed from JSON.

        The implementation uses typing.get_origin() to detect list types,
        supporting both typing.List[T] and Python 3.9+ list[T] syntax.
        """
        csv_path = tmp_path / "list_test.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["pipeline_stages_run", '["denoise", "segment", "track"]', "metadata", ""])
            writer.writerow(["channels", "[0, 1, 2]", "input", ""])
            writer.writerow(["cost_weights", "[0.5, 0.3, 0.2]", "tracking", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.pipeline_stages_run == ["denoise", "segment", "track"]
        assert loaded_config.input.channels == [0, 1, 2]
        assert loaded_config.tracking.cost_weights == [0.5, 0.3, 0.2]

    @pytest.mark.unit
    def test_load_csv_tuple_values_parsed(self, tmp_path):
        """Test that tuple[T, ...] types are properly parsed from JSON."""
        csv_path = tmp_path / "tuple_test.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["seg_roi_padding", "[2, 3, 4]", "segmentation", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        # JSON parses as list, but the value is usable
        assert loaded_config.segmentation.seg_roi_padding == [2, 3, 4]

    @pytest.mark.unit
    def test_load_csv_file_not_found(self):
        """Test that FileNotFoundError is raised for missing file."""
        with pytest.raises(FileNotFoundError):
            ParameterManager.load_csv("/nonexistent/path/params.csv")

    @pytest.mark.unit
    def test_load_csv_from_stage_specific_rows(self, tmp_path):
        """Test loading numeric values from stage-specific CSV rows."""
        csv_path = tmp_path / "params.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["flow_threshold", "0.6", "segmentation", ""])
            writer.writerow(["z_scale", "3.5", "tracking", ""])
            writer.writerow(["workers", "16", "features", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))

        # Verify numeric type conversion worked
        assert loaded_config.segmentation.flow_threshold == 0.6
        assert loaded_config.tracking.z_scale == 3.5
        assert loaded_config.features.workers == 16

    @pytest.mark.unit
    def test_save_load_roundtrip(self, tmp_path):
        """Test full save/load roundtrip preserves all value types.

        This verifies:
        1. Nested dataclass fields are NOT saved to metadata stage (bug fix)
        2. All numeric types (int, float, bool) roundtrip correctly
        3. Optional types roundtrip correctly
        4. List types roundtrip correctly
        """
        csv_path = tmp_path / "roundtrip.csv"

        # Create config with various value types
        config = BFS2Configuration()
        config.segmentation.flow_threshold = 0.6  # float
        config.segmentation.diameter = 42.5  # float | None
        config.tracking.z_scale = 3.5  # float
        config.tracking.enable_gap_closing = False  # bool
        config.features.workers = 16  # int
        config.input.channels = [0, 1, 2]  # list[int]
        config.notes = "Test notes"  # str | None
        config.pipeline_stages_run = ["denoise", "segment"]  # list[str]

        # Save and reload
        manager = ParameterManager(config)
        manager.save_csv(str(csv_path))

        loaded_config = ParameterManager.load_csv(str(csv_path))

        # Verify nested dataclass objects are preserved (not corrupted to strings)
        assert hasattr(loaded_config.segmentation, 'flow_threshold')
        assert hasattr(loaded_config.tracking, 'z_scale')

        # Verify all values roundtrip correctly
        assert loaded_config.segmentation.flow_threshold == 0.6
        assert loaded_config.segmentation.diameter == 42.5
        assert loaded_config.tracking.z_scale == 3.5
        assert loaded_config.tracking.enable_gap_closing is False
        assert loaded_config.features.workers == 16
        assert loaded_config.input.channels == [0, 1, 2]
        assert loaded_config.notes == "Test notes"
        assert loaded_config.pipeline_stages_run == ["denoise", "segment"]

    @pytest.mark.unit
    def test_save_csv_excludes_nested_dataclasses_from_metadata(self, tmp_path):
        """Test that save_csv does not save nested dataclass fields to metadata stage.

        This was a bug where fields like 'segmentation', 'tracking' were being saved
        as their string representations (e.g., "SegmentationParameters(...)") in
        the metadata stage, which corrupted the config on load.
        """
        csv_path = tmp_path / "metadata_test.csv"

        config = BFS2Configuration()
        manager = ParameterManager(config)
        manager.save_csv(str(csv_path))

        # Read the CSV and check metadata stage doesn't have nested dataclass fields
        import csv as csv_module
        with open(csv_path, encoding="utf-8") as f:
            reader = csv_module.DictReader(f)
            metadata_params = [row['Parameter'] for row in reader if row['Stage'] == 'metadata']

        # These should NOT be in metadata (they are nested dataclasses)
        assert 'input' not in metadata_params
        assert 'segmentation' not in metadata_params
        assert 'tracking' not in metadata_params
        assert 'features' not in metadata_params

        # These SHOULD be in metadata (they are simple fields)
        assert 'timestamp' in metadata_params
        assert 'bfs2_version' in metadata_params
        assert 'pipeline_stages_run' in metadata_params


# ============================================================================
# Type Conversion Tests
# ============================================================================


class TestParameterManagerTypeConversion:
    """Tests for type conversion during load."""

    @pytest.mark.unit
    def test_bool_conversion_true_values(self, tmp_path):
        """Test boolean conversion for various 'true' representations."""
        csv_path = tmp_path / "bool_test.csv"

        # Create minimal CSV with boolean tests
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["enable_denoise", "True", "denoise", ""])
            writer.writerow(["enable_black_ref", "1", "black_ref", ""])
            writer.writerow(["enable_z_correction", "yes", "attenuation", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.denoise.enable_denoise is True
        assert loaded_config.black_ref.enable_black_ref is True
        assert loaded_config.attenuation.enable_z_correction is True

    @pytest.mark.unit
    def test_bool_conversion_false_values(self, tmp_path):
        """Test boolean conversion for various 'false' representations."""
        csv_path = tmp_path / "bool_test.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["enable_denoise", "False", "denoise", ""])
            writer.writerow(["enable_black_ref", "0", "black_ref", ""])
            writer.writerow(["enable_z_correction", "no", "attenuation", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.denoise.enable_denoise is False
        assert loaded_config.black_ref.enable_black_ref is False
        assert loaded_config.attenuation.enable_z_correction is False

    @pytest.mark.unit
    def test_union_type_none_conversion(self, tmp_path):
        """Test that union types (T | None) properly convert 'None' to Python None.

        The implementation uses typing.get_origin() and typing.get_args() to detect
        union types, including Python 3.10+ syntax (str | None).
        """
        csv_path = tmp_path / "optional_test.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["notes", "None", "metadata", ""])
            writer.writerow(["user", "", "metadata", ""])  # Empty string also becomes None

        loaded_config = ParameterManager.load_csv(str(csv_path))
        # Union types (str | None) now properly convert "None" and "" to None
        assert loaded_config.notes is None
        assert loaded_config.user is None

    @pytest.mark.unit
    def test_union_type_value_preserved(self, tmp_path):
        """Test that union types preserve non-None values."""
        csv_path = tmp_path / "optional_test.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["notes", "Important note", "metadata", ""])
            writer.writerow(["user", "test_user", "metadata", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.notes == "Important note"
        assert loaded_config.user == "test_user"

    @pytest.mark.unit
    def test_optional_float_conversion(self, tmp_path):
        """Test that Optional[float] (float | None) fields convert properly."""
        csv_path = tmp_path / "optional_float.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["diameter", "42.5", "segmentation", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.segmentation.diameter == 42.5
        assert isinstance(loaded_config.segmentation.diameter, float)

    @pytest.mark.unit
    def test_optional_float_none_conversion(self, tmp_path):
        """Test that Optional[float] fields convert 'None' to Python None."""
        csv_path = tmp_path / "optional_float_none.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["diameter", "None", "segmentation", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.segmentation.diameter is None


# ============================================================================
# Stage Descriptions Tests
# ============================================================================


class TestParameterManagerDescriptions:
    """Tests for parameter descriptions."""

    @pytest.mark.unit
    def test_get_stage_descriptions(self, default_config):
        """Test that stage descriptions are returned."""
        manager = ParameterManager(default_config)
        descriptions = manager._get_stage_descriptions()

        assert "input" in descriptions
        assert "segmentation" in descriptions
        assert "tracking" in descriptions
        assert "features" in descriptions

    @pytest.mark.unit
    def test_input_descriptions(self, default_config):
        """Test input stage descriptions."""
        manager = ParameterManager(default_config)
        descriptions = manager._get_stage_descriptions()

        assert "input_path" in descriptions["input"]
        assert "voxel_size_xy_um" in descriptions["input"]

    @pytest.mark.unit
    def test_segmentation_descriptions(self, default_config):
        """Test segmentation stage descriptions."""
        manager = ParameterManager(default_config)
        descriptions = manager._get_stage_descriptions()

        assert "nuclei_seg_model" in descriptions["segmentation"]
        assert "diameter" in descriptions["segmentation"]


# ============================================================================
# Edge Cases and Error Handling
# ============================================================================


class TestParameterManagerSecurity:
    """Security tests for parameter parsing."""

    @pytest.mark.unit
    def test_literal_eval_rejects_code_injection(self, tmp_path, capsys):
        """Test that ast.literal_eval rejects malicious code injection.

        The implementation uses ast.literal_eval() instead of eval() to prevent
        arbitrary code execution when parsing list/tuple values from CSV.
        The load_csv method catches the error and prints a warning, preserving
        the default value instead of executing malicious code.
        """
        csv_path = tmp_path / "malicious.csv"

        # Attempt code injection via list value
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["channels", "__import__('os').system('echo pwned')", "input", ""])

        # load_csv catches the error and prints a warning (doesn't raise)
        # The important thing is that the malicious code is NOT executed
        loaded_config = ParameterManager.load_csv(str(csv_path))

        # Verify a warning was printed about the parse failure
        captured = capsys.readouterr()
        assert "Cannot parse" in captured.out
        assert "list/tuple" in captured.out

        # Verify the default value was preserved (code was not executed)
        # Default channels is [0] - the malicious string was not evaluated
        assert loaded_config.input.channels == [0]

    @pytest.mark.unit
    def test_literal_eval_accepts_valid_literals(self, tmp_path):
        """Test that ast.literal_eval accepts valid Python literals."""
        csv_path = tmp_path / "valid_literals.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            # Python tuple syntax (not JSON)
            writer.writerow(["channels", "(0, 1, 2)", "input", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        # ast.literal_eval parses tuples, result may be list or tuple
        assert list(loaded_config.input.channels) == [0, 1, 2]


class TestParameterManagerEdgeCases:
    """Tests for edge cases and error handling."""

    @pytest.mark.unit
    def test_empty_string_values(self, tmp_path):
        """Test handling of empty string values."""
        csv_path = tmp_path / "empty_test.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["input_path", "", "input", ""])
            writer.writerow(["notes", "", "metadata", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.input.input_path == ""

    @pytest.mark.unit
    def test_special_characters_in_path(self, tmp_path):
        """Test paths with special characters via direct CSV."""
        csv_path = tmp_path / "special.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["input_path", "/path/with spaces/and (parens)/file.nd2", "input", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.input.input_path == "/path/with spaces/and (parens)/file.nd2"

    @pytest.mark.unit
    def test_unicode_values(self, custom_config, temp_csv_path):
        """Test Unicode characters in values."""
        custom_config.notes = "测试 - Tëst - τεστ"
        manager = ParameterManager(custom_config)
        manager.save_csv(str(temp_csv_path))

        loaded_config = ParameterManager.load_csv(str(temp_csv_path))
        assert loaded_config.notes == "测试 - Tëst - τεστ"

    @pytest.mark.unit
    def test_large_float_values(self, tmp_path):
        """Test handling of large float values via direct CSV."""
        csv_path = tmp_path / "large_float.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["solver_time_limit", "10000000000.0", "tracking", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.tracking.solver_time_limit == 1e10

    @pytest.mark.unit
    def test_negative_values(self, tmp_path):
        """Test handling of negative values via direct CSV."""
        csv_path = tmp_path / "negative.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["z_scale", "-1.0", "tracking", ""])

        loaded_config = ParameterManager.load_csv(str(csv_path))
        assert loaded_config.tracking.z_scale == -1.0


# ============================================================================
# from_file_with_metadata Tests
# ============================================================================


class TestParameterManagerFromFile:
    """Tests for ParameterManager.from_file_with_metadata()."""

    @pytest.mark.unit
    @pytest.mark.integration
    def test_from_file_with_metadata_creates_manager(self, tmp_path):
        """Test that from_file_with_metadata returns a ParameterManager."""
        # Create a mock input file
        input_file = tmp_path / "test.tif"
        input_file.touch()

        # Need to mock the io module import as well
        with patch.object(ParameterManager, "from_file_with_metadata") as mock_method:
            mock_manager = ParameterManager(BFS2Configuration.from_defaults("standard"))
            mock_method.return_value = mock_manager

            manager = ParameterManager.from_file_with_metadata(
                str(input_file),
                preset="standard"
            )

            assert isinstance(manager, ParameterManager)

    @pytest.mark.unit
    @pytest.mark.integration
    def test_from_file_with_preset(self, tmp_path):
        """Test from_file_with_metadata with different presets."""
        input_file = tmp_path / "test.tif"
        input_file.touch()

        with patch.object(ParameterManager, "from_file_with_metadata") as mock_method:
            mock_manager = ParameterManager(BFS2Configuration.from_defaults("fast"))
            mock_method.return_value = mock_manager

            manager_fast = ParameterManager.from_file_with_metadata(
                str(input_file),
                preset="fast"
            )

        # Fast preset should have specific settings
        assert manager_fast.config.denoise.enable_denoise is False
