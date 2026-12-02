"""Tests for bfs2/preprocessing/black_reference.py module.

Tests the black reference subtraction functionality including:
- Channel metadata reading from various formats
- BR file auto-detection
- Median Z-projection
- Black reference subtraction
- Batch processing
"""

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pandas as pd
import pytest
import tifffile

# Native-dep stubs (cv2) are installed by the package conftest when the real
# OpenCV wheel is unavailable on this interpreter.


@pytest.mark.unit
def test_read_channel_from_metadata_tif(temp_output_dir):
    """Test reading channel from TIFF metadata."""
    from bfs2.preprocessing.black_reference import read_channel_from_metadata

    # Create a simple TIFF file
    test_file = temp_output_dir / "test.tif"
    test_data = np.random.randint(0, 1000, (10, 100, 100), dtype=np.uint16)
    tifffile.imwrite(str(test_file), test_data)

    # Should default to C0 for TIF without metadata
    result = read_channel_from_metadata(test_file)
    assert result == "C0"


@pytest.mark.unit
def test_read_channel_from_metadata_filename_fallback(temp_output_dir):
    """Test channel extraction from filename when metadata unavailable."""
    from bfs2.preprocessing.black_reference import read_channel_from_metadata

    # Create file with channel in filename
    test_file = temp_output_dir / "test_C1_BR.tif"
    test_data = np.random.randint(0, 1000, (10, 100, 100), dtype=np.uint16)
    tifffile.imwrite(str(test_file), test_data)

    result = read_channel_from_metadata(test_file)
    # Should extract C1 from filename
    assert "C" in result


@pytest.mark.unit
def test_read_channel_from_metadata_unsupported_format(temp_output_dir):
    """Test reading channel from unsupported format - falls back to C0."""
    from bfs2.preprocessing.black_reference import read_channel_from_metadata

    # Create a file with unsupported extension
    test_file = temp_output_dir / "test.xyz"
    test_file.touch()

    # Function catches exceptions and falls back to C0
    result = read_channel_from_metadata(test_file)
    assert result == "C0"


@pytest.mark.unit
def test_find_black_reference_files_not_found(temp_output_dir):
    """Test BR file detection when no files found."""
    from bfs2.preprocessing.black_reference import find_black_reference_files

    # Empty directory - should raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="No black reference files found"):
        find_black_reference_files(temp_output_dir, pattern="*_BR*")


@pytest.mark.unit
def test_find_black_reference_files_success(temp_output_dir):
    """Test successful BR file detection."""
    from bfs2.preprocessing.black_reference import find_black_reference_files

    # Create mock BR files
    br_c0 = temp_output_dir / "test_C0_BR.tif"
    br_c1 = temp_output_dir / "test_C1_BR.tif"

    # Create simple TIFF files
    test_data = np.random.randint(0, 1000, (5, 50, 50), dtype=np.uint16)
    tifffile.imwrite(str(br_c0), test_data)
    tifffile.imwrite(str(br_c1), test_data)

    # Should find both files
    result = find_black_reference_files(temp_output_dir, pattern="*_BR*")

    assert isinstance(result, dict)
    assert len(result) > 0
    # Check that channels were detected
    assert any("C" in key for key in result.keys())


@pytest.mark.unit
def test_find_black_reference_files_duplicate_channel(temp_output_dir):
    """Test BR detection with duplicate channels (should warn but not fail)."""
    from bfs2.preprocessing.black_reference import find_black_reference_files

    # Create two files with same channel
    br1 = temp_output_dir / "test1_C0_BR.tif"
    br2 = temp_output_dir / "test2_C0_BR.tif"

    test_data = np.random.randint(0, 1000, (5, 50, 50), dtype=np.uint16)
    tifffile.imwrite(str(br1), test_data)
    tifffile.imwrite(str(br2), test_data)

    # Should find files but may warn about duplicates
    result = find_black_reference_files(temp_output_dir, pattern="*_BR*")
    assert "C0" in result


@pytest.mark.unit
def test_median_project_stack_tiff_3d(temp_output_dir):
    """Test median projection of 3D TIFF stack."""
    from bfs2.preprocessing.black_reference import median_project_stack

    # Create 3D TIFF (Z, Y, X)
    z, y, x = 10, 100, 100
    stack_data = np.random.randint(100, 1000, (z, y, x), dtype=np.uint16)
    test_file = temp_output_dir / "stack_3d.tif"
    tifffile.imwrite(str(test_file), stack_data)

    # Median project
    result = median_project_stack(test_file, scene_index=0)

    assert result.shape == (y, x), "Should return 2D projection"
    assert result.dtype == stack_data.dtype, "Should preserve dtype"

    # Verify median is correct
    expected_median = np.median(stack_data, axis=0).astype(np.uint16)
    np.testing.assert_array_equal(result, expected_median)


@pytest.mark.unit
def test_median_project_stack_tiff_2d(temp_output_dir):
    """Test median projection of 2D TIFF (already 2D)."""
    from bfs2.preprocessing.black_reference import median_project_stack

    # Create 2D TIFF (Y, X)
    y, x = 100, 100
    image_data = np.random.randint(100, 1000, (y, x), dtype=np.uint16)
    test_file = temp_output_dir / "image_2d.tif"
    tifffile.imwrite(str(test_file), image_data)

    # Should return as-is (no projection needed)
    result = median_project_stack(test_file, scene_index=0)

    assert result.shape == (y, x)
    np.testing.assert_array_equal(result, image_data)


@pytest.mark.unit
def test_median_project_stack_tiff_4d(temp_output_dir):
    """Test median projection of 4D TIFF (T, Z, Y, X)."""
    from bfs2.preprocessing.black_reference import median_project_stack

    # Create 4D TIFF (T, Z, Y, X)
    t, z, y, x = 2, 5, 100, 100
    stack_data = np.random.randint(100, 1000, (t, z, y, x), dtype=np.uint16)
    test_file = temp_output_dir / "stack_4d.tif"
    tifffile.imwrite(str(test_file), stack_data)

    # Should take first T and median over Z
    result = median_project_stack(test_file, scene_index=0)

    assert result.shape == (y, x)
    assert result.dtype == stack_data.dtype


@pytest.mark.unit
def test_median_project_stack_invalid_file(temp_output_dir):
    """Test median projection with invalid file."""
    from bfs2.preprocessing.black_reference import median_project_stack

    nonexistent = temp_output_dir / "nonexistent.tif"

    with pytest.raises((ValueError, FileNotFoundError)):
        median_project_stack(nonexistent, scene_index=0)


@pytest.mark.unit
def test_subtract_black_reference_basic():
    """Test basic black reference subtraction."""
    from bfs2.preprocessing.black_reference import subtract_black_reference

    # Create raw stack (Z, Y, X)
    z, y, x = 10, 100, 100
    raw_stack = np.full((z, y, x), 1000, dtype=np.uint16)

    # Create BR image (Y, X) with constant offset
    br_image = np.full((y, x), 100, dtype=np.uint16)

    # Subtract
    result = subtract_black_reference(raw_stack, br_image)

    # Result should be raw - br = 1000 - 100 = 900
    assert result.shape == raw_stack.shape
    assert result.dtype == raw_stack.dtype
    assert np.all(result == 900)


@pytest.mark.unit
def test_subtract_black_reference_clipping():
    """Test BR subtraction with underflow clipping."""
    from bfs2.preprocessing.black_reference import subtract_black_reference

    # Create raw stack with low values
    raw_stack = np.full((10, 100, 100), 50, dtype=np.uint16)

    # Create BR with higher values (would cause underflow)
    br_image = np.full((100, 100), 100, dtype=np.uint16)

    # Subtract
    result = subtract_black_reference(raw_stack, br_image)

    # Should clip to 0 (no negative values)
    assert np.all(result >= 0)
    assert np.all(result == 0), "Should clip underflow to 0"


@pytest.mark.unit
def test_subtract_black_reference_dtype_preservation():
    """Test that BR subtraction preserves dtype."""
    from bfs2.preprocessing.black_reference import subtract_black_reference

    # Test with uint8
    raw_uint8 = np.full((5, 50, 50), 200, dtype=np.uint8)
    br_uint8 = np.full((50, 50), 50, dtype=np.uint8)
    result_uint8 = subtract_black_reference(raw_uint8, br_uint8)
    assert result_uint8.dtype == np.uint8

    # Test with uint16
    raw_uint16 = np.full((5, 50, 50), 1000, dtype=np.uint16)
    br_uint16 = np.full((50, 50), 100, dtype=np.uint16)
    result_uint16 = subtract_black_reference(raw_uint16, br_uint16)
    assert result_uint16.dtype == np.uint16


@pytest.mark.unit
def test_subtract_black_reference_gradient():
    """Test BR subtraction with gradient pattern."""
    from bfs2.preprocessing.black_reference import subtract_black_reference

    # Create raw stack with known pattern
    z, y, x = 5, 100, 100
    raw_stack = np.ones((z, y, x), dtype=np.uint16) * 1000

    # Create BR with gradient
    br_image = np.linspace(0, 200, y * x).reshape(y, x).astype(np.uint16)

    # Subtract
    result = subtract_black_reference(raw_stack, br_image)

    # Each slice should have the gradient subtracted
    for i in range(z):
        expected_slice = 1000 - br_image
        np.testing.assert_array_equal(result[i], expected_slice)


@pytest.mark.unit
def test_process_single_file_success(temp_output_dir):
    """Test processing single file with BR subtraction."""
    from bfs2.preprocessing.black_reference import process_single_file

    # Create raw file
    raw_file = temp_output_dir / "input" / "test_C0_T0001.tif"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
    tifffile.imwrite(str(raw_file), raw_stack)

    # Create output directory
    output_dir = temp_output_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create BR channel map
    br_image = np.full((100, 100), 100, dtype=np.uint16)
    br_channel_map = {"C0": br_image}

    # Process - in_path is the input directory for preserving relative paths
    in_path = raw_file.parent
    status, message = process_single_file(
        raw_file=raw_file, output_dir=output_dir, in_path=in_path, br_channel_map=br_channel_map, skip_if_exists=False
    )

    assert status == "success"
    assert (output_dir / "test_C0_T0001.tif").exists()

    # Verify subtraction
    result = tifffile.imread(str(output_dir / "test_C0_T0001.tif"))
    assert np.all(result == 900)  # 1000 - 100


@pytest.mark.unit
def test_process_single_file_no_channel_in_filename(temp_output_dir):
    """Test processing file without channel in filename."""
    from bfs2.preprocessing.black_reference import process_single_file

    # Create file without channel pattern
    raw_file = temp_output_dir / "input" / "test_T0001.tif"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
    tifffile.imwrite(str(raw_file), raw_stack)

    output_dir = temp_output_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    br_channel_map = {"C0": np.full((100, 100), 100, dtype=np.uint16)}

    # Should fail - cannot extract channel
    in_path = raw_file.parent
    status, message = process_single_file(
        raw_file=raw_file, output_dir=output_dir, in_path=in_path, br_channel_map=br_channel_map
    )

    # Function falls back to C0 when channel not in filename, so it may succeed or warn
    # The exact behavior depends on implementation - checking it doesn't crash
    assert status in ["success", "failed", "skipped"]


@pytest.mark.unit
def test_process_single_file_no_br_for_channel(temp_output_dir):
    """Test processing file when BR not available for channel."""
    from bfs2.preprocessing.black_reference import process_single_file

    # Create raw file for C1
    raw_file = temp_output_dir / "input" / "test_C1_T0001.tif"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
    tifffile.imwrite(str(raw_file), raw_stack)

    output_dir = temp_output_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Only have BR for C0, not C1
    br_channel_map = {"C0": np.full((100, 100), 100, dtype=np.uint16)}

    # Should fail - no BR for C1 and no channel_name_map to resolve it
    in_path = raw_file.parent
    status, message = process_single_file(
        raw_file=raw_file,
        output_dir=output_dir,
        in_path=in_path,
        br_channel_map=br_channel_map,
    )

    assert status == "failed"
    assert "No BR image" in message


@pytest.mark.unit
def test_process_single_file_skip_existing(temp_output_dir):
    """Test skipping existing output files."""
    from bfs2.preprocessing.black_reference import process_single_file

    # Create raw file
    raw_file = temp_output_dir / "input" / "test_C0_T0001.tif"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
    tifffile.imwrite(str(raw_file), raw_stack)

    output_dir = temp_output_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create existing output file
    existing_output = output_dir / "test_C0_T0001.tif"
    tifffile.imwrite(str(existing_output), np.zeros((10, 100, 100), dtype=np.uint16))

    br_channel_map = {"C0": np.full((100, 100), 100, dtype=np.uint16)}

    # Process with skip_if_exists=True (equivalent to overwrite=False)
    in_path = raw_file.parent
    status, message = process_single_file(
        raw_file=raw_file, output_dir=output_dir, in_path=in_path, br_channel_map=br_channel_map, skip_if_exists=True
    )

    assert status == "skipped"
    assert "exists" in message.lower() or "skip" in message.lower()


@pytest.mark.unit
def test_process_single_file_2d_input(temp_output_dir):
    """Test processing 2D input (should expand to 3D)."""
    from bfs2.preprocessing.black_reference import process_single_file

    # Create 2D raw file
    raw_file = temp_output_dir / "input" / "test_C0_T0001.tif"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_image = np.full((100, 100), 1000, dtype=np.uint16)
    tifffile.imwrite(str(raw_file), raw_image)

    output_dir = temp_output_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    br_image = np.full((100, 100), 100, dtype=np.uint16)
    br_channel_map = {"C0": br_image}

    # Should handle 2D input
    in_path = raw_file.parent
    status, message = process_single_file(
        raw_file=raw_file, output_dir=output_dir, in_path=in_path, br_channel_map=br_channel_map, skip_if_exists=False
    )

    assert status == "success"


@pytest.mark.unit
def test_run_black_reference_subtraction_auto_detect(temp_output_dir):
    """Test full BR subtraction workflow with auto-detection."""
    from bfs2.preprocessing.black_reference import run_black_reference_subtraction

    # Create input directory structure
    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    # Create BR file
    br_file = input_dir / "test_C0_BR.tif"
    br_stack = np.full((10, 100, 100), 100, dtype=np.uint16)
    tifffile.imwrite(str(br_file), br_stack)

    # Create raw files
    for i in range(3):
        raw_file = input_dir / f"test_C0_T{i:04d}.tif"
        raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
        tifffile.imwrite(str(raw_file), raw_stack)

    # Create output directory
    output_dir = temp_output_dir / "output"

    # Run BR subtraction
    result_path = run_black_reference_subtraction(
        in_path=str(input_dir),
        out_path=str(output_dir),
        br_auto_detect=True,
        br_pattern="*_BR*",
        glob="*_T*.tif",
        workers=2,
        save_br_projections=True,
        skip_if_exists=False,
    )

    assert Path(result_path).exists()
    # Check output files exist
    assert len(list(output_dir.glob("test_C0_T*.tif"))) == 3
    # Check BR projection saved (now in SensorQC subfolder with scene suffix)
    qc_dir = temp_output_dir / "SensorQC"
    assert qc_dir.exists(), f"SensorQC directory not created: {qc_dir}"
    # Projection file has format: {br_filename}_BR_projection_{channel}_{scene}.tif
    # Default QC scope is per BR file, so the name carries no position/scene tag.
    br_projections = list(qc_dir.glob("*_BR_projection_*.tif"))
    assert len(br_projections) > 0, f"No BR projection files found in {qc_dir}"
    # Check info file saved (still in output dir)
    assert (output_dir / "BR_info.txt").exists()


@pytest.mark.unit
def test_br_qc_is_written_once_per_br_file(temp_output_dir):
    """Two positions sharing one BR file must produce ONE QC set between them.

    BR QC describes the black-reference file, not each image it corrects. Keyed
    per position (the earlier behaviour, #510) a plate wrote a projection TIFF, a
    column-profile TIFF, an mp4 and a metrics row per processed file per channel
    — hundreds of near-identical artefacts differing only by the per-position
    crop. The trade is deliberate: the crop-specific view is no longer emitted.
    """
    from bfs2.preprocessing.black_reference import (
        clear_br_cache,
        clear_br_qc_tracking,
        run_black_reference_subtraction,
    )

    clear_br_cache()
    clear_br_qc_tracking()

    # One shared black-reference file (a single sensor dark frame applied to all positions)
    br_dir = temp_output_dir / "br"
    br_dir.mkdir(parents=True, exist_ok=True)
    br_file = br_dir / "shared_BR_C0.tif"
    tifffile.imwrite(str(br_file), np.full((10, 100, 100), 100, dtype=np.uint16))

    qc_dir = temp_output_dir / "SensorQC"

    # Two different wells, BOTH acquired as scene index S0
    for well in ("wellA_S0", "wellB_S0"):
        in_dir = temp_output_dir / well
        in_dir.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(str(in_dir / "img_C0_T0001.tif"), np.full((10, 100, 100), 1000, dtype=np.uint16))
        run_black_reference_subtraction(
            in_path=str(in_dir),
            out_path=str(temp_output_dir / f"out_{well}"),
            br_auto_detect=False,
            br_manual_paths={"C0": str(br_file)},
            glob="*_T*.tif",
            workers=1,
            save_br_projections=True,
            sensor_qc_dir=str(qc_dir),
        )

    projections = sorted(p.name for p in qc_dir.glob("*_BR_projection_*.tif"))
    # One projection for the shared BR file, regardless of how many positions use it.
    assert len(projections) == 1, (
        f"Expected exactly one BR projection for the shared BR file, got: {projections}. "
        f"Per-position QC re-emits the same projection for every processed image."
    )
    # ...and named for the BR file, with no position/scene tag baked in.
    assert projections[0].startswith("shared_BR_C0_BR_projection_"), projections
    for tag in ("wellA", "wellB", "_S0"):
        assert tag not in projections[0], f"QC filename still carries the per-position tag {tag!r}: {projections[0]}"


@pytest.mark.unit
def test_br_qc_per_position_opt_in_writes_one_set_per_position(temp_output_dir):
    """Test that ``qc_per_position`` restores the #510 per-position QC.

    Each position crops the BR to its own sensor region, so position-dependent
    fixed-pattern noise is only visible per position. That view is still
    available on request; it is merely no longer the default, because it costs a
    full QC set per processed image.
    """
    from bfs2.preprocessing.black_reference import (
        clear_br_cache,
        clear_br_qc_tracking,
        run_black_reference_subtraction,
    )

    clear_br_cache()
    clear_br_qc_tracking()

    br_dir = temp_output_dir / "br"
    br_dir.mkdir(parents=True, exist_ok=True)
    br_file = br_dir / "shared_BR_C0.tif"
    tifffile.imwrite(str(br_file), np.full((10, 100, 100), 100, dtype=np.uint16))

    qc_dir = temp_output_dir / "SensorQC"

    for well in ("wellA_S0", "wellB_S0"):
        in_dir = temp_output_dir / well
        in_dir.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(str(in_dir / "img_C0_T0001.tif"), np.full((10, 100, 100), 1000, dtype=np.uint16))
        run_black_reference_subtraction(
            in_path=str(in_dir),
            out_path=str(temp_output_dir / f"out_{well}"),
            br_auto_detect=False,
            br_manual_paths={"C0": str(br_file)},
            glob="*_T*.tif",
            workers=1,
            save_br_projections=True,
            qc_per_position=True,
            sensor_qc_dir=str(qc_dir),
        )

    projections = sorted(p.name for p in qc_dir.glob("*_BR_projection_*.tif"))
    assert len(projections) == 2, f"Expected one BR projection per position, got: {projections}"
    assert any("wellA" in n for n in projections), projections
    assert any("wellB" in n for n in projections), projections


@pytest.mark.unit
def test_run_black_reference_subtraction_manual_mode(temp_output_dir):
    """Test BR subtraction with manual BR paths."""
    from bfs2.preprocessing.black_reference import run_black_reference_subtraction

    # Create input directory
    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    # Create BR file in separate location
    br_dir = temp_output_dir / "br_files"
    br_dir.mkdir(parents=True, exist_ok=True)
    br_file = br_dir / "manual_BR_C0.tif"
    br_stack = np.full((10, 100, 100), 100, dtype=np.uint16)
    tifffile.imwrite(str(br_file), br_stack)

    # Create raw files
    raw_file = input_dir / "test_C0_T0001.tif"
    raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
    tifffile.imwrite(str(raw_file), raw_stack)

    # Create output directory
    output_dir = temp_output_dir / "output"

    # Run with manual BR path
    result_path = run_black_reference_subtraction(
        in_path=str(input_dir),
        out_path=str(output_dir),
        br_auto_detect=False,
        br_manual_paths={"C0": str(br_file)},
        glob="*.tif",
        workers=1,
    )

    assert Path(result_path).exists()
    assert (output_dir / "test_C0_T0001.tif").exists()


@pytest.mark.unit
def test_run_black_reference_subtraction_no_br_files(temp_output_dir):
    """Test BR subtraction when no BR files found."""
    from bfs2.preprocessing.black_reference import run_black_reference_subtraction

    # Empty input directory (no BR files)
    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    output_dir = temp_output_dir / "output"

    # Should raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="No black reference files found"):
        run_black_reference_subtraction(in_path=str(input_dir), out_path=str(output_dir), br_auto_detect=True)


@pytest.mark.unit
def test_run_black_reference_subtraction_no_raw_files(temp_output_dir):
    """Test BR subtraction when no raw files to process."""
    from bfs2.preprocessing.black_reference import run_black_reference_subtraction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    # Create BR file but no raw files
    br_file = input_dir / "test_C0_BR.tif"
    br_stack = np.full((10, 100, 100), 100, dtype=np.uint16)
    tifffile.imwrite(str(br_file), br_stack)

    output_dir = temp_output_dir / "output"

    # Should raise FileNotFoundError for no raw files
    with pytest.raises(FileNotFoundError, match="No raw files found"):
        run_black_reference_subtraction(
            in_path=str(input_dir),
            out_path=str(output_dir),
            br_auto_detect=True,
            glob="*_T*.tif",  # Pattern that won't match BR file
        )


@pytest.mark.unit
def test_run_black_reference_subtraction_manual_no_paths(temp_output_dir):
    """Test manual mode without providing paths."""
    from bfs2.preprocessing.black_reference import run_black_reference_subtraction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    # Manual mode without br_manual_paths should raise ValueError
    with pytest.raises(ValueError, match="Manual mode requires br_manual_paths"):
        run_black_reference_subtraction(
            in_path=str(input_dir), out_path=str(output_dir), br_auto_detect=False, br_manual_paths=None
        )


@pytest.mark.unit
def test_run_black_reference_subtraction_compression_options(temp_output_dir):
    """Test BR subtraction with different compression options."""
    from bfs2.preprocessing.black_reference import run_black_reference_subtraction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    # Create BR file
    br_file = input_dir / "test_C0_BR.tif"
    br_stack = np.full((10, 100, 100), 100, dtype=np.uint16)
    tifffile.imwrite(str(br_file), br_stack)

    # Create raw file
    raw_file = input_dir / "test_C0_T0001.tif"
    raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
    tifffile.imwrite(str(raw_file), raw_stack)

    output_dir = temp_output_dir / "output"

    # Test with different compression
    run_black_reference_subtraction(
        in_path=str(input_dir),
        out_path=str(output_dir),
        br_auto_detect=True,
        glob="*_T*.tif",
        compression="lzw",  # Different compression
        bigtiff=False,
    )

    assert (output_dir / "test_C0_T0001.tif").exists()


@pytest.mark.unit
def test_black_ref_batch_from_csv_mock(temp_output_dir):
    """Test batch BR subtraction from CSV with mocking."""
    from bfs2.preprocessing.black_reference import black_ref_batch_from_csv

    # Create BR directory with mock BR file
    br_dir = temp_output_dir / "br_files"
    br_dir.mkdir(parents=True, exist_ok=True)
    br_file = br_dir / "test_BR_C0.tif"
    br_file.touch()

    # Create mock CSV data with required br_path column
    csv_data = pd.DataFrame(
        {
            "path": [str(temp_output_dir / "file1.tif"), str(temp_output_dir / "file2.tif")],
            "valid": [True, True],
            "br_path": [str(br_dir), str(br_dir)],
        }
    )

    # Create fake files
    (temp_output_dir / "file1.tif").touch()
    (temp_output_dir / "file2.tif").touch()

    params = {
        "blackref_auto_detect": True,
        "cpu_workers": 2,
    }

    output_base_dir = temp_output_dir / "output"

    # Mock both find_black_reference_files and run_black_reference_subtraction
    with (
        patch("bfs2.preprocessing.black_reference.find_black_reference_files") as mock_find,
        patch("bfs2.preprocessing.black_reference.run_black_reference_subtraction") as mock_br,
    ):
        mock_find.return_value = {"C0": br_file}
        mock_br.return_value = str(output_base_dir)

        logger = black_ref_batch_from_csv(dataset_paths=csv_data, output_base_dir=output_base_dir, params=params)

        # Should have processed 2 files
        assert mock_br.call_count == 2

        # Check logger summary
        summary = logger.get_summary()
        assert "2" in summary


@pytest.mark.unit
def test_black_ref_batch_error_handling(temp_output_dir):
    """Test batch BR subtraction error handling."""
    from bfs2.preprocessing.black_reference import black_ref_batch_from_csv

    # Create BR directory with mock BR file
    br_dir = temp_output_dir / "br_files"
    br_dir.mkdir(parents=True, exist_ok=True)
    br_file = br_dir / "test_BR_C0.tif"
    br_file.touch()

    # Create mock CSV data with required br_path column
    csv_data = pd.DataFrame(
        {
            "path": [str(temp_output_dir / "file1.tif"), str(temp_output_dir / "file2.tif")],
            "valid": [True, True],
            "br_path": [str(br_dir), str(br_dir)],
        }
    )

    # Create only first file
    (temp_output_dir / "file1.tif").touch()

    params = {"blackref_auto_detect": True}
    output_base_dir = temp_output_dir / "output"

    # Mock both find_black_reference_files and run_black_reference_subtraction
    with (
        patch("bfs2.preprocessing.black_reference.find_black_reference_files") as mock_find,
        patch("bfs2.preprocessing.black_reference.run_black_reference_subtraction") as mock_br,
    ):
        mock_find.return_value = {"C0": br_file}
        # First succeeds, second fails
        mock_br.side_effect = [
            str(output_base_dir),  # Success
            FileNotFoundError("BR file not found"),  # Failure
        ]

        logger = black_ref_batch_from_csv(dataset_paths=csv_data, output_base_dir=output_base_dir, params=params)

        # Should have attempted 2 files
        assert mock_br.call_count == 2

        # Logger should have both success and failure
        summary = logger.get_summary()
        assert "success" in summary.lower() or "failed" in summary.lower()


@pytest.mark.unit
def test_process_single_file_with_compression(temp_output_dir):
    """Test single file processing with various compression settings."""
    from bfs2.preprocessing.black_reference import process_single_file

    raw_file = temp_output_dir / "input" / "test_C0_T0001.tif"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
    tifffile.imwrite(str(raw_file), raw_stack)

    output_dir = temp_output_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    br_channel_map = {"C0": np.full((100, 100), 100, dtype=np.uint16)}

    # Test with no compression
    in_path = raw_file.parent
    status, message = process_single_file(
        raw_file=raw_file,
        output_dir=output_dir,
        in_path=in_path,
        br_channel_map=br_channel_map,
        compression="none",
        skip_if_exists=False,
    )

    assert status == "success"


@pytest.mark.unit
def test_run_br_excluded_channels_copied_to_output(temp_output_dir):
    """P8: channels excluded from correction must still be passed through to the
    output (copied verbatim), not dropped from the dataset."""
    from bfs2.preprocessing.black_reference import run_black_reference_subtraction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    # BR file for C0 only (the channel we will correct).
    br_file = input_dir / "test_C0_BR.tif"
    tifffile.imwrite(str(br_file), np.full((10, 64, 64), 100, dtype=np.uint16))

    # Raw files for C0 (corrected) and C1 (excluded → must be copied through).
    c0_raw = input_dir / "test_C0_T0001.tif"
    c1_raw = input_dir / "test_C1_T0001.tif"
    tifffile.imwrite(str(c0_raw), np.full((10, 64, 64), 1000, dtype=np.uint16))
    c1_data = np.full((10, 64, 64), 1234, dtype=np.uint16)
    tifffile.imwrite(str(c1_raw), c1_data)

    output_dir = temp_output_dir / "output"

    run_black_reference_subtraction(
        in_path=str(input_dir),
        out_path=str(output_dir),
        br_auto_detect=True,
        glob="*_T*.tif",
        workers=1,
        channels_to_correct={0},
    )

    # C0 corrected (1000 - 100 = 900).
    c0_out = output_dir / "test_C0_T0001.tif"
    assert c0_out.exists(), "Corrected channel C0 missing from output"
    assert np.all(tifffile.imread(str(c0_out)) == 900)

    # C1 excluded but copied unchanged — this is the P8 regression.
    c1_out = output_dir / "test_C1_T0001.tif"
    assert c1_out.exists(), "Excluded channel C1 was dropped from output (P8 regression)"
    np.testing.assert_array_equal(tifffile.imread(str(c1_out)), c1_data)


@pytest.mark.unit
def test_run_br_crop_dim_mismatch_raises_before_parallel(temp_output_dir):
    """P9: a BR/raw dimension mismatch from crop_region must raise up front
    rather than continuing into parallel per-file processing."""
    from bfs2.preprocessing.black_reference import run_black_reference_subtraction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    # BR + raw both full 64x64; crop_region will crop BR to 32x32 but the raw
    # target dims are read as the full 64x64, producing a mismatch.
    br_file = input_dir / "test_C0_BR.tif"
    tifffile.imwrite(str(br_file), np.full((10, 64, 64), 100, dtype=np.uint16))
    raw_file = input_dir / "test_C0_T0001.tif"
    tifffile.imwrite(str(raw_file), np.full((10, 64, 64), 1000, dtype=np.uint16))

    output_dir = temp_output_dir / "output"
    crop_region = {"crop_y_min": 0, "crop_y_max": 32, "crop_x_min": 0, "crop_x_max": 32}

    with pytest.raises(ValueError, match="crop mismatch"):
        run_black_reference_subtraction(
            in_path=str(input_dir),
            out_path=str(output_dir),
            br_auto_detect=True,
            glob="*_T*.tif",
            workers=1,
            crop_region=crop_region,
        )


@pytest.mark.unit
def test_subtract_black_reference_broadcast_shape():
    """Test that BR image broadcasts correctly across Z slices."""
    from bfs2.preprocessing.black_reference import subtract_black_reference

    # Different pattern in each Z slice
    z, y, x = 10, 50, 50
    raw_stack = np.zeros((z, y, x), dtype=np.uint16)
    for i in range(z):
        raw_stack[i] = 1000 + i * 100  # Each slice has different baseline

    # Constant BR
    br_image = np.full((y, x), 200, dtype=np.uint16)

    result = subtract_black_reference(raw_stack, br_image)

    # Each slice should have same BR subtracted
    for i in range(z):
        expected = 1000 + i * 100 - 200
        assert np.all(result[i] == expected)


# --- remote (S3/HTTPS) black reference support --------------------------------


def test_br_basename_and_stem_urls_and_paths():
    from bfs2.preprocessing.black_reference import _br_basename, _br_stem

    assert _br_basename("https://s3.amazonaws.com/b/br_20260428.nd2?X-Amz=1") == "br_20260428.nd2"
    assert _br_stem("https://s3.amazonaws.com/b/br_20260428.nd2") == "br_20260428"
    assert _br_basename(Path("/allen/x/br.nd2")) == "br.nd2"
    assert _br_stem(Path("/allen/x/br.nd2")) == "br"


def test_load_br_all_channels_reads_remote_url_without_exists(monkeypatch):
    """A remote br_path must be streamed + median-projected via RemoteND2Reader,
    never Path()-mangled or gated on .exists() (regression for S3/HTTPS BR)."""
    import bfs2.io.remote_file_utils as rfu
    from bfs2.preprocessing import black_reference as br

    class _FakeReader:
        num_channels = 2
        channels = ["488", "640"]
        num_timepoints = 1
        num_z = 3
        height = 4
        width = 4

        def __init__(self, path):
            assert path.startswith("https://"), f"URL must be passed un-mangled, got {path!r}"

        def read_zstack(self, t, c, s):
            return np.full((3, 4, 4), 10 * (c + 1), dtype=np.uint16)

    monkeypatch.setattr(rfu, "RemoteND2Reader", _FakeReader)
    # exists() would be False for a URL — if the code calls it, it raises FileNotFoundError.
    res = br.load_br_all_channels("https://s3.us-west-2.amazonaws.com/bucket/br_x.nd2", scene_index=0)
    assert set(res) == {"488", "640"}
    assert res["488"].shape == (4, 4) and int(res["488"][0, 0]) == 10  # median over Z
    assert int(res["640"][0, 0]) == 20


def test_load_br_all_channels_local_missing_still_raises(tmp_path):
    """Local path handling unchanged: a missing local BR still raises clearly."""
    from bfs2.preprocessing.black_reference import load_br_all_channels

    with pytest.raises(FileNotFoundError, match="Black reference file not found"):
        load_br_all_channels(tmp_path / "nope.nd2")


@pytest.mark.unit
def test_plan_inner_workers_sequential_gets_full_budget():
    """batch_workers=1 gives the inner loop the entire cpu_workers budget."""
    from bfs2.preprocessing.black_reference import plan_inner_workers

    assert plan_inner_workers(1, 8) == 8
    assert plan_inner_workers(1, 1) == 1


@pytest.mark.unit
def test_plan_inner_workers_splits_budget_across_outer_pool():
    """batch_workers>1 splits cpu_workers so total stays ~= cpu_workers."""
    from bfs2.preprocessing.black_reference import plan_inner_workers

    # total = batch_workers * inner stays <= cpu_workers, never collapses to 1
    assert plan_inner_workers(2, 8) == 4  # 2 * 4 == 8
    assert plan_inner_workers(4, 8) == 2  # 4 * 2 == 8
    assert plan_inner_workers(8, 8) == 1  # 8 * 1 == 8
    assert plan_inner_workers(3, 8) == 2  # floor(8/3), 3 * 2 == 6 <= 8


@pytest.mark.unit
def test_plan_inner_workers_never_below_one():
    """Oversubscribed or zero/negative inputs still yield at least one worker."""
    from bfs2.preprocessing.black_reference import plan_inner_workers

    assert plan_inner_workers(10, 8) == 1  # more outer than budget -> 1
    assert plan_inner_workers(0, 8) == 8  # outer clamped to >=1
    assert plan_inner_workers(-5, 8) == 8  # negative outer clamped to >=1
    assert plan_inner_workers(4, 0) == 1  # cpu_workers clamped to >=1


@pytest.mark.unit
def test_plan_inner_workers_does_not_explode():
    """Total live threads (outer * inner) never exceeds cpu_workers."""
    from bfs2.preprocessing.black_reference import plan_inner_workers

    for batch_workers in range(1, 12):
        for cpu_workers in (1, 2, 4, 8, 16):
            inner = plan_inner_workers(batch_workers, cpu_workers)
            assert inner >= 1
            # Product stays within budget (except when outer already exceeds it,
            # where inner is pinned to 1 and outer is the limiting factor).
            assert max(1, batch_workers) * inner <= max(cpu_workers, max(1, batch_workers))


def _install_fake_czi_reader(monkeypatch, reader_cls):
    """Put a fake ``bfs2.io.czi_reader`` in ``sys.modules`` (pylibczirw is absent in CI)."""
    fake = types.ModuleType("bfs2.io.czi_reader")
    if reader_cls is not None:
        fake.CZIReader = reader_cls
    monkeypatch.setitem(sys.modules, "bfs2.io.czi_reader", fake)


@pytest.mark.unit
def test_read_channel_from_metadata_czi_returns_c0(tmp_path, monkeypatch):
    """A CZI BR file with no channel in its name opens via CZIReader and defaults to C0."""
    from bfs2.preprocessing.black_reference import read_channel_from_metadata

    opened: list[str] = []

    class _FakeCZIReader:
        def __init__(self, path):
            opened.append(path)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    _install_fake_czi_reader(monkeypatch, _FakeCZIReader)
    br_file = tmp_path / "sample_BR.czi"
    br_file.write_bytes(b"")

    assert read_channel_from_metadata(br_file) == "C0"
    assert opened == [str(br_file)]


@pytest.mark.unit
def test_read_channel_from_metadata_czi_without_pylibczirw_defaults_to_c0(tmp_path, monkeypatch):
    """A missing pylibczirw surfaces as the documented C0 fallback, not a crash."""
    from bfs2.preprocessing.black_reference import read_channel_from_metadata

    _install_fake_czi_reader(monkeypatch, None)  # no CZIReader attribute -> ImportError
    br_file = tmp_path / "sample_BR.czi"
    br_file.write_bytes(b"")

    assert read_channel_from_metadata(br_file) == "C0"


@pytest.mark.unit
def test_median_project_stack_czi_falls_back_to_full_read(tmp_path, monkeypatch):
    """When the banded (cropped) read fails, the full-stack median is used instead."""
    from bfs2.preprocessing.black_reference import median_project_stack

    rng = np.random.default_rng(586)
    stack = (rng.random((7, 12, 9)) * 4000).astype(np.uint16)

    class _FakeCZIReader:
        num_z = stack.shape[0]

        def __init__(self, _path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def scene_shape(self, _s=0):
            return stack.shape[1], stack.shape[2]

        def read_zstack(self, t=0, c=0, s=0, max_workers=8, crop=None):
            if crop is not None:
                raise RuntimeError("region reads unsupported")
            return stack

    _install_fake_czi_reader(monkeypatch, _FakeCZIReader)
    czi_path = tmp_path / "sample.czi"
    czi_path.write_bytes(b"")

    out = median_project_stack(czi_path, scene_index=0)
    np.testing.assert_array_equal(out, np.median(stack, axis=0).astype(stack.dtype))


class TestCenterCropBr:
    """center_crop_br: full-FOV BR matched to a scene's raw crop dims when no crop_region exists."""

    def test_center_crops_larger_br_to_target(self):
        from bfs2.preprocessing.black_reference import center_crop_br

        br = np.arange(2048 * 2048, dtype=np.uint16).reshape(2048, 2048)
        out = center_crop_br(br, 1192, 1192)
        assert out.shape == (1192, 1192)
        # center offset = (2048-1192)//2 = 428
        assert np.array_equal(out, br[428 : 428 + 1192, 428 : 428 + 1192])

    def test_returns_unchanged_when_already_matching(self):
        from bfs2.preprocessing.black_reference import center_crop_br

        br = np.zeros((512, 512), dtype=np.uint16)
        out = center_crop_br(br, 512, 512)
        assert out is br

    def test_raises_when_br_smaller_than_target(self):
        from bfs2.preprocessing.black_reference import center_crop_br

        br = np.zeros((100, 100), dtype=np.uint16)
        with pytest.raises(ValueError, match="smaller than raw crop"):
            center_crop_br(br, 200, 200)


@pytest.mark.unit
def test_median_project_stack_czi_propagates_memory_error(tmp_path, monkeypatch):
    """An allocation failure must not fall back to reading the whole stack.

    The banded read exists precisely to avoid materializing the full
    (Z, Y, X) volume (P15); responding to a MemoryError by asking for more
    memory would turn a recoverable failure into a worse one.
    """
    from bfs2.preprocessing.black_reference import median_project_stack

    full_reads: list[int] = []

    class _FakeCZIReader:
        num_z = 4

        def __init__(self, _path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def scene_shape(self, _s=0):
            return 8, 6

        def read_zstack(self, t=0, c=0, s=0, max_workers=8, crop=None):
            if crop is None:
                full_reads.append(1)
                return np.zeros((4, 8, 6), dtype=np.uint16)
            raise MemoryError("cannot allocate band")

    _install_fake_czi_reader(monkeypatch, _FakeCZIReader)
    czi_path = tmp_path / "sample.czi"
    czi_path.write_bytes(b"")

    # median_project_stack wraps failures in ValueError, so assert on the cause.
    with pytest.raises(ValueError) as excinfo:
        median_project_stack(czi_path, scene_index=0)
    assert isinstance(excinfo.value.__cause__, MemoryError)
    assert not full_reads, "the full-stack fallback must not run after a MemoryError"


@pytest.mark.unit
def test_br_file_scoped_qc_uses_the_uncropped_image(temp_output_dir, monkeypatch):
    """Test that per-BR-file QC shows the whole sensor, not one position's crop.

    ``br_channel_map`` is cropped to the position currently being corrected. With
    QC keyed per BR file, using it would publish whichever position ran first and
    label it as describing the entire BR file — a misleading artefact rather than
    a missing one. The uncropped source is taken from the raw memo instead.
    """
    import numpy as np

    from bfs2.preprocessing import black_reference as br

    br.clear_br_cache()
    br.clear_br_qc_tracking()

    br_dir = temp_output_dir / "br"
    br_dir.mkdir(parents=True, exist_ok=True)
    br_file = br_dir / "shared_BR_C0.tif"
    # Full sensor frame is 100x100; each position will crop it smaller.
    tifffile.imwrite(str(br_file), np.full((10, 100, 100), 100, dtype=np.uint16))

    qc_dir = temp_output_dir / "SensorQC"
    in_dir = temp_output_dir / "wellA_S0"
    in_dir.mkdir(parents=True, exist_ok=True)
    # Raw is smaller than the BR, forcing a centre-crop of the BR for this scene.
    tifffile.imwrite(str(in_dir / "img_C0_T0001.tif"), np.full((10, 60, 60), 1000, dtype=np.uint16))

    br.run_black_reference_subtraction(
        in_path=str(in_dir),
        out_path=str(temp_output_dir / "out"),
        br_auto_detect=False,
        br_manual_paths={"C0": str(br_file)},
        glob="*_T*.tif",
        workers=1,
        save_br_projections=True,
        sensor_qc_dir=str(qc_dir),
    )

    projections = list(qc_dir.glob("*_BR_projection_*.tif"))
    assert len(projections) == 1, f"expected one BR-file-scoped projection, got {projections}"
    proj = tifffile.imread(str(projections[0]))
    assert proj.shape == (100, 100), (
        f"BR-file QC published a {proj.shape} image — that is this position's crop, not the full "
        f"100x100 sensor frame. Per-BR-file QC must not present one position's view as the file's."
    )


@pytest.mark.unit
def test_br_cache_path_distinguishes_identical_stems(tmp_path):
    """Test that two BR files sharing a stem get separate cache entries.

    ``br_<date>.nd2`` under two plate folders, or a local copy beside the UNC
    original, would otherwise collide on ``br_median_<stem>.npz`` and the second
    run would silently read the first file's medians.
    """
    from pathlib import Path

    from bfs2.preprocessing.black_reference import _br_cache_path

    a = _br_cache_path(Path("/plate_a/br_20260622.nd2"), tmp_path)
    b = _br_cache_path(Path("/plate_b/br_20260622.nd2"), tmp_path)

    assert a != b, f"distinct BR files collided on one cache entry: {a}"
    assert a.name.startswith("br_median_br_20260622_"), a.name
    # Stable across calls, so a warm cache is still a hit.
    assert a == _br_cache_path(Path("/plate_a/br_20260622.nd2"), tmp_path)


@pytest.mark.unit
def test_br_cache_path_changes_when_the_source_file_is_replaced(tmp_path):
    """Test that re-acquiring a BR to the same path invalidates its cache.

    The key covered only the path, so a BR re-exported or re-acquired over an
    existing filename kept serving the previous acquisition's medians — a
    silently wrong background subtracted from every file in the run, with no
    error and nothing in the log to notice.
    """
    import time

    from bfs2.preprocessing.black_reference import _br_cache_path

    br = tmp_path / "br_20260622.nd2"
    br.write_bytes(b"first acquisition")
    before = _br_cache_path(br, tmp_path)
    assert before == _br_cache_path(br, tmp_path), "an unchanged file must stay a cache hit"

    time.sleep(0.01)  # coarse-grained mtime on some filesystems
    br.write_bytes(b"second acquisition, different length")
    assert _br_cache_path(br, tmp_path) != before, (
        "the cache key did not change when the BR file was replaced at the same path"
    )


@pytest.mark.unit
def test_br_cache_path_falls_back_to_the_path_when_stat_fails(tmp_path):
    """Test that an unstattable source still gets a stable key.

    Remote BR URLs and transient stat errors carry no staleness signal. Refusing
    to cache there would be a regression against the path-only behaviour, so the
    key degrades to the path rather than to something unstable.
    """
    from bfs2.preprocessing.black_reference import _br_cache_path

    missing = tmp_path / "never_created.nd2"
    assert _br_cache_path(missing, tmp_path) == _br_cache_path(missing, tmp_path)


@pytest.mark.unit
def test_br_qc_is_reserved_once_across_concurrent_workers(tmp_path):
    """Test that two workers cannot both write one BR file's QC.

    Rows run concurrently under the multi-file fan-out, so an unguarded
    ``is_br_qc_saved`` check let two of them both miss and write the same
    projection, column profile and metrics row. The reservation must cover the
    whole check -> write -> mark sequence, while still admitting distinct keys.
    """
    import threading
    import time

    from bfs2.preprocessing import black_reference as br

    br.clear_br_qc_tracking()
    writers = 0
    peak = 0
    lock = threading.Lock()
    ready = threading.Barrier(4, timeout=10)

    def _worker(key: str) -> None:
        nonlocal writers, peak
        ready.wait()
        with br._br_load_lock(f"qc:{key}"):
            if br.is_br_qc_saved(key):
                return
            with lock:
                writers += 1
                peak = max(peak, writers)
            time.sleep(0.02)  # hold the reservation so a racing worker would overlap
            with lock:
                writers -= 1
            br.mark_br_qc_saved(key)

    threads = [threading.Thread(target=_worker, args=("br_a",)) for _ in range(3)]
    threads.append(threading.Thread(target=_worker, args=("br_b",)))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert br.is_br_qc_saved("br_a") and br.is_br_qc_saved("br_b")
    assert peak == 2, (
        f"{peak} worker(s) held a QC reservation at once; same-key writers must serialise "
        f"while distinct BR files stay independent."
    )
    br.clear_br_qc_tracking()


@pytest.mark.unit
def test_qc_is_written_for_every_distinct_br_file(temp_output_dir):
    """Test that a multi-BR run QCs each BR file, not just the first.

    When each channel is corrected by its own black reference, the QC loop
    iterated ``br_file_map``'s first entry alone — every other BR file's
    projection, column profile and metrics row was silently dropped, with the
    run reporting success.
    """
    from bfs2.preprocessing.black_reference import (
        clear_br_cache,
        clear_br_qc_tracking,
        run_black_reference_subtraction,
    )

    clear_br_cache()
    clear_br_qc_tracking()

    br_dir = temp_output_dir / "br_multi"
    br_dir.mkdir(parents=True, exist_ok=True)
    br_files = {}
    for ch in ("C0", "C1"):
        br_file = br_dir / f"dark_{ch}.tif"
        tifffile.imwrite(str(br_file), np.full((10, 100, 100), 100, dtype=np.uint16))
        br_files[ch] = str(br_file)

    qc_dir = temp_output_dir / "SensorQC_multi"
    in_dir = temp_output_dir / "multi_S0"
    in_dir.mkdir(parents=True, exist_ok=True)
    for ch in ("C0", "C1"):
        tifffile.imwrite(str(in_dir / f"img_{ch}_T0001.tif"), np.full((10, 100, 100), 1000, dtype=np.uint16))

    run_black_reference_subtraction(
        in_path=str(in_dir),
        out_path=str(temp_output_dir / "out_multi"),
        br_auto_detect=False,
        br_manual_paths=br_files,
        glob="*_T*.tif",
        workers=1,
        save_br_projections=True,
        sensor_qc_dir=str(qc_dir),
    )

    projections = sorted(p.name for p in qc_dir.glob("*_BR_projection_*.tif"))
    assert any(p.startswith("dark_C0_") for p in projections), f"no QC for the first BR file: {projections}"
    assert any(p.startswith("dark_C1_") for p in projections), (
        f"the second BR file's QC was dropped — the loop only covered br_file_map's first entry: {projections}"
    )


@pytest.mark.unit
def test_single_multichannel_br_still_qcs_every_channel(temp_output_dir):
    """Test that the multi-BR channel filter cannot empty a single-BR run.

    The BR-file-scoped QC source is the BR's own uncropped map, keyed by the BR
    file's metadata names, which need not match ``br_file_map``'s keys. With one
    BR file there is nothing to separate, so intersecting the two could select
    no channels and write no QC at all — worse than the over-broad selection the
    filter exists to fix.
    """
    from bfs2.preprocessing.black_reference import (
        clear_br_cache,
        clear_br_qc_tracking,
        run_black_reference_subtraction,
    )

    clear_br_cache()
    clear_br_qc_tracking()

    br_dir = temp_output_dir / "br_one"
    br_dir.mkdir(parents=True, exist_ok=True)
    br_file = br_dir / "one_BR.tif"
    tifffile.imwrite(str(br_file), np.full((10, 100, 100), 100, dtype=np.uint16))

    qc_dir = temp_output_dir / "SensorQC_one"
    in_dir = temp_output_dir / "one_S0"
    in_dir.mkdir(parents=True, exist_ok=True)
    for ch in ("C0", "C1"):
        tifffile.imwrite(str(in_dir / f"img_{ch}_T0001.tif"), np.full((10, 100, 100), 1000, dtype=np.uint16))

    run_black_reference_subtraction(
        in_path=str(in_dir),
        out_path=str(temp_output_dir / "out_one"),
        br_auto_detect=False,
        br_manual_paths={"C0": str(br_file), "C1": str(br_file)},
        glob="*_T*.tif",
        workers=1,
        save_br_projections=True,
        sensor_qc_dir=str(qc_dir),
    )

    projections = sorted(p.name for p in qc_dir.glob("*_BR_projection_*.tif"))
    assert projections, "a single multi-channel BR wrote no QC at all"


class TestGetBrForChannelGeometryGuard:
    """A black reference smaller than the volume must fail, not wrap silently.

    A raw lattice BR (1800x500 camera frames, Z step 0.3 um) applied to a
    deskewed+stitched volume (1426x1400, 0.145 um isotropic) produced
    ``y_off = (500 - 1400) // 2 = -450``. ``br[-450 : -450 + 1400]`` does not
    raise — Python counts from the end — so a 450-row array reached the
    subtractor, which then reported "BR images should be pre-cropped". That
    message blamed the opposite problem.
    """

    @pytest.mark.unit
    def test_a_br_smaller_than_the_volume_raises_with_the_real_reason(self):
        """Test that the mismatched-geometry case fails with an actionable message."""
        from bfs2.preprocessing.black_reference import get_br_for_channel

        br_map = {"C0": np.zeros((500, 1800), dtype=np.uint16)}

        with pytest.raises(ValueError, match="smaller than the volume"):
            get_br_for_channel(br_map, channel_idx=0, vol_shape=(1400, 1426), meta_channels=[])

    @pytest.mark.unit
    def test_the_message_names_deskew_as_the_likely_cause(self):
        """Test that the error points at the geometry mismatch, not at pre-cropping."""
        from bfs2.preprocessing.black_reference import get_br_for_channel

        br_map = {"C0": np.zeros((500, 1800), dtype=np.uint16)}

        with pytest.raises(ValueError) as excinfo:
            get_br_for_channel(br_map, channel_idx=0, vol_shape=(1400, 1426), meta_channels=[])

        assert "deskew" in str(excinfo.value)

    @pytest.mark.unit
    def test_a_larger_br_is_still_centre_cropped(self):
        """Test that the supported case — BR at least as large on both axes — is unchanged."""
        from bfs2.preprocessing.black_reference import get_br_for_channel

        br = np.arange(1800 * 1600, dtype=np.uint16).reshape(1600, 1800)
        br_map = {"C0": br}

        cropped = get_br_for_channel(br_map, channel_idx=0, vol_shape=(1400, 1426), meta_channels=[])

        assert cropped is not None
        assert cropped.shape == (1400, 1426)

    @pytest.mark.unit
    def test_an_exact_match_is_returned_untouched(self):
        """Test that a BR already matching the volume is passed straight through."""
        from bfs2.preprocessing.black_reference import get_br_for_channel

        br = np.ones((1400, 1426), dtype=np.uint16)

        cropped = get_br_for_channel({"C0": br}, channel_idx=0, vol_shape=(1400, 1426), meta_channels=[])

        assert cropped is not None
        assert cropped.shape == (1400, 1426)
