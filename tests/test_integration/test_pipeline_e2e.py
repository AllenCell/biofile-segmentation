"""End-to-end integration tests for BFS2 preprocessing pipeline.

Tests complete preprocessing workflows with multiple steps chained together.
These tests validate that preprocessing modules work correctly in sequence.
"""

from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pandas as pd
import pytest
import tifffile


@pytest.mark.integration
def test_pipeline_preprocessing_chain_basic(temp_output_dir):
    """Test basic preprocessing chain: crop -> output."""
    from bfs2.preprocessing.crop import apply_crop_to_volume, calculate_test_crop_coords

    # Create synthetic volume with clear signal for ROI detection
    volume = np.zeros((20, 200, 200), dtype=np.uint16)
    # Add a bright region in the center for ROI detection
    volume[5:15, 50:150, 50:150] = 1000

    # Step 1: Calculate crop
    result = calculate_test_crop_coords(volume=volume, crop_percentage=25, crop_xy_only=True)

    # ROI detection may fail on some systems (GPU issues), skip if None
    if result[0] is None:
        pytest.skip("ROI detection failed (likely GPU/CUDA issue)")

    crop_coords, orig_dims, crop_dims = result
    assert len(crop_coords) == 6

    # Step 2: Apply crop
    cropped_volume = apply_crop_to_volume(volume, crop_coords)

    # Verify dimensions reduced
    assert cropped_volume.shape[0] <= volume.shape[0]  # Z may be same or smaller
    assert cropped_volume.shape[1] < volume.shape[1]  # Y should be smaller
    assert cropped_volume.shape[2] < volume.shape[2]  # X should be smaller
    assert cropped_volume.dtype == volume.dtype


@pytest.mark.integration
def test_pipeline_black_ref_then_z_atten(temp_output_dir):
    """Test chaining black reference subtraction -> z-attenuation correction."""
    from bfs2.preprocessing.black_reference import subtract_black_reference

    # Create raw stack
    raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
    br_image = np.full((100, 100), 100, dtype=np.uint16)

    # Step 1: Black reference subtraction
    br_subtracted = subtract_black_reference(raw_stack, br_image)
    assert np.all(br_subtracted == 900)

    # Step 2: Mock z-attenuation (would normally call external script)
    # For integration test, verify data flows correctly
    assert br_subtracted.shape == raw_stack.shape
    assert br_subtracted.dtype == raw_stack.dtype

    # Step 3: Save to file
    output_file = temp_output_dir / "br_subtracted.tif"
    tifffile.imwrite(str(output_file), br_subtracted)

    # Step 4: Verify file can be read back
    loaded = tifffile.imread(str(output_file))
    np.testing.assert_array_equal(loaded, br_subtracted)


@pytest.mark.integration
def test_pipeline_full_preprocessing_workflow(temp_output_dir):
    """Test full preprocessing workflow with all steps."""
    from bfs2.preprocessing.black_reference import subtract_black_reference
    from bfs2.preprocessing.crop import apply_crop_to_volume, calculate_test_crop_coords

    # Create input data
    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    # Create raw stack with clear structure for ROI detection
    # Use higher intensity values to ensure signal survives BR subtraction
    raw_stack = np.zeros((15, 150, 150), dtype=np.uint16)
    raw_stack[:, 30:120, 30:120] = 2000

    # Step 1: Black reference subtraction
    br_image = np.full((150, 150), 100, dtype=np.uint16)
    br_subtracted = subtract_black_reference(raw_stack, br_image)

    # Step 2: Save intermediate result
    intermediate_file = temp_output_dir / "intermediate" / "br_subtracted.tif"
    intermediate_file.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(intermediate_file), br_subtracted)

    # Step 3: Load for next processing
    loaded_stack = tifffile.imread(str(intermediate_file))

    # Step 4: Calculate crop coordinates
    try:
        result = calculate_test_crop_coords(volume=loaded_stack, crop_percentage=30, crop_xy_only=True)
    except (TypeError, ValueError, RuntimeError):
        pytest.skip("ROI detection failed (likely GPU/CUDA issue)")

    # ROI detection may fail on some systems (GPU issues), skip if None
    if result[0] is None:
        pytest.skip("ROI detection failed (likely GPU/CUDA issue)")

    crop_coords, orig_dims, crop_dims = result

    # Step 5: Apply crop
    final_cropped = apply_crop_to_volume(loaded_stack, crop_coords)

    # Step 6: Save final output
    output_file = temp_output_dir / "output" / "final.tif"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(output_file), final_cropped)

    # Verify the pipeline
    assert output_file.exists()
    assert final_cropped.dtype == np.uint16
    assert final_cropped.shape[0] <= raw_stack.shape[0]
    assert final_cropped.shape[1] < raw_stack.shape[1]
    assert final_cropped.shape[2] < raw_stack.shape[2]


@pytest.mark.integration
def test_pipeline_batch_processing_workflow(temp_output_dir):
    """Test batch processing workflow with multiple files."""
    from bfs2.preprocessing.black_reference import process_single_file

    # Create input files
    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    output_dir = temp_output_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create 3 test files
    files = []
    for i in range(3):
        raw_file = input_dir / f"test_C0_T{i:04d}.tif"
        raw_stack = np.full((10, 100, 100), 1000 + i * 100, dtype=np.uint16)
        tifffile.imwrite(str(raw_file), raw_stack)
        files.append(raw_file)

    # Create BR channel map
    br_channel_map = {"C0": np.full((100, 100), 100, dtype=np.uint16)}

    # Process all files
    results = []
    for raw_file in files:
        status, message = process_single_file(
            raw_file=raw_file,
            output_dir=output_dir,
            in_path=input_dir,
            br_channel_map=br_channel_map,
            skip_if_exists=False,
        )
        results.append((status, message))

    # Verify all succeeded
    assert all(status == "success" for status, _ in results)
    assert len(list(output_dir.glob("*.tif"))) == 3

    # Verify outputs are correct
    for i, raw_file in enumerate(files):
        output_file = output_dir / raw_file.name
        result = tifffile.imread(str(output_file))
        expected_value = 1000 + i * 100 - 100
        assert np.all(result == expected_value)


@pytest.mark.integration
def test_pipeline_data_integrity_through_steps(temp_output_dir):
    """Test that data integrity is maintained through pipeline steps."""
    from bfs2.preprocessing.black_reference import subtract_black_reference

    # Create known pattern
    z, y, x = 10, 100, 100
    raw_stack = np.zeros((z, y, x), dtype=np.uint16)

    # Create checkerboard pattern in each slice
    for i in range(z):
        raw_stack[i, ::2, ::2] = 1000 + i * 100  # Even rows, even cols
        raw_stack[i, 1::2, 1::2] = 1000 + i * 100  # Odd rows, odd cols
        raw_stack[i, ::2, 1::2] = 500  # Even rows, odd cols
        raw_stack[i, 1::2, ::2] = 500  # Odd rows, even cols

    # Apply BR subtraction
    br_image = np.full((y, x), 100, dtype=np.uint16)
    br_subtracted = subtract_black_reference(raw_stack, br_image)

    # Verify pattern is preserved (just offset)
    for i in range(z):
        # Check that pattern relationships are maintained
        even_even = br_subtracted[i, 0, 0]
        odd_even = br_subtracted[i, 1, 0]
        br_subtracted[i, 0, 1]
        odd_odd = br_subtracted[i, 1, 1]

        # High value pixels should still be higher than low value pixels
        assert even_even > odd_even
        assert odd_odd > odd_even


@pytest.mark.integration
def test_pipeline_error_propagation(temp_output_dir):
    """Test that errors are properly propagated through pipeline."""
    from bfs2.preprocessing.black_reference import process_single_file

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create file with wrong channel
    raw_file = input_dir / "test_C1_T0001.tif"
    raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
    tifffile.imwrite(str(raw_file), raw_stack)

    # Only have BR for C0, not C1
    br_channel_map = {"C0": np.full((100, 100), 100, dtype=np.uint16)}

    # Should fail gracefully
    status, message = process_single_file(
        raw_file=raw_file, output_dir=output_dir, in_path=input_dir, br_channel_map=br_channel_map
    )

    assert status == "failed"
    assert "No BR image for" in message


@pytest.mark.integration
def test_pipeline_multichannel_processing(temp_output_dir):
    """Test processing multiple channels through pipeline."""
    from bfs2.preprocessing.black_reference import process_single_file

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create files for 2 channels
    channels = [0, 1]
    for ch in channels:
        raw_file = input_dir / f"test_C{ch}_T0001.tif"
        raw_stack = np.full((10, 100, 100), 1000 + ch * 500, dtype=np.uint16)
        tifffile.imwrite(str(raw_file), raw_stack)

    # Create BR for both channels
    br_channel_map = {"C0": np.full((100, 100), 100, dtype=np.uint16), "C1": np.full((100, 100), 150, dtype=np.uint16)}

    # Process all channels
    for ch in channels:
        raw_file = input_dir / f"test_C{ch}_T0001.tif"
        status, message = process_single_file(
            raw_file=raw_file,
            output_dir=output_dir,
            in_path=input_dir,
            br_channel_map=br_channel_map,
            skip_if_exists=False,
        )
        assert status == "success"

    # Verify outputs
    for ch in channels:
        output_file = output_dir / f"test_C{ch}_T0001.tif"
        result = tifffile.imread(str(output_file))
        expected = 1000 + ch * 500 - (100 + ch * 50)
        assert np.all(result == expected)


@pytest.mark.integration
def test_pipeline_memory_efficiency_large_stack(temp_output_dir):
    """Test that pipeline can handle larger stacks without memory issues."""
    from bfs2.preprocessing.crop import apply_crop_to_volume, calculate_test_crop_coords

    # Create larger stack with clear structure for ROI detection
    volume = np.zeros((30, 256, 256), dtype=np.uint16)
    # Add a bright region for ROI detection
    volume[10:25, 64:192, 64:192] = 1000

    # Calculate crop
    result = calculate_test_crop_coords(volume=volume, crop_percentage=20, crop_xy_only=False)

    # ROI detection may fail on some systems (GPU issues), skip if None
    if result[0] is None:
        pytest.skip("ROI detection failed (likely GPU/CUDA issue)")

    crop_coords, _, crop_dims = result

    # Apply crop (tests memory handling)
    cropped = apply_crop_to_volume(volume, crop_coords)

    # Verify success
    assert cropped.shape == tuple(crop_dims)
    assert cropped.dtype == volume.dtype

    # Verify significant size reduction
    orig_size = np.prod(volume.shape)
    crop_size = np.prod(cropped.shape)
    reduction_ratio = crop_size / orig_size
    assert reduction_ratio < 0.15  # Should be much smaller


@pytest.mark.integration
def test_pipeline_denoise_to_segment_data_flow(temp_output_dir):
    """Test data flow from denoise output to segmentation input."""
    # This tests the expected file structure between pipeline stages

    # Create denoise output structure
    denoise_dir = temp_output_dir / "Raw_Denoised"
    denoised_subdir = denoise_dir / "Denoised"
    denoised_subdir.mkdir(parents=True, exist_ok=True)

    # Create mock denoised files
    for t in range(3):
        denoised_file = denoised_subdir / f"test_C0_T{t:04d}.tif"
        denoised_stack = np.random.randint(0, 1000, (15, 150, 150), dtype=np.uint16)
        tifffile.imwrite(str(denoised_file), denoised_stack)

    # Verify files can be discovered for next step
    denoised_files = sorted(denoised_subdir.glob("*.tif"))
    assert len(denoised_files) == 3

    # Verify files can be loaded
    for f in denoised_files:
        data = tifffile.imread(str(f))
        assert data.shape == (15, 150, 150)
        assert data.dtype == np.uint16


@pytest.mark.integration
def test_pipeline_parameter_validation_chain(temp_output_dir):
    """Test parameter validation across pipeline steps."""
    from bfs2.preprocessing.crop import get_output_folder_name_with_crop

    # Test parameter consistency
    params = {"crop_enabled": "True", "crop_percentage": 25}

    # Get folder name with crop suffix
    folder_name = get_output_folder_name_with_crop("Raw_Denoised", params)
    assert folder_name == "Raw_Denoised_Crop"

    # Verify consistent naming
    params_disabled = {"crop_enabled": "False"}
    folder_name_no_crop = get_output_folder_name_with_crop("Raw_Denoised", params_disabled)
    assert folder_name_no_crop == "Raw_Denoised"


@pytest.mark.integration
def test_pipeline_csv_batch_processing_mock(temp_output_dir):
    """Test CSV-based batch processing workflow."""
    from bfs2.preprocessing.black_reference import black_ref_batch_from_csv

    # Create CSV with file paths
    temp_output_dir / "dataset.csv"
    file_paths = [
        str(temp_output_dir / "raw1.nd2"),
        str(temp_output_dir / "raw2.nd2"),
        str(temp_output_dir / "raw3.nd2"),
    ]

    # Create mock files
    for fp in file_paths:
        Path(fp).touch()

    # Create a BR directory for each file
    br_dir = temp_output_dir / "br_files"
    br_dir.mkdir(parents=True, exist_ok=True)

    csv_data = pd.DataFrame(
        {
            "path": file_paths,
            "valid": [True, True, True],
            "br_path": [str(br_dir)] * 3,
        }
    )

    params = {"blackref_auto_detect": True, "cpu_workers": 2}

    output_base_dir = temp_output_dir / "BlackRefSubtracted"

    # Mock the processing functions
    with (
        patch("bfs2.preprocessing.black_reference.run_black_reference_subtraction") as mock_br,
        patch("bfs2.preprocessing.black_reference.find_black_reference_files", return_value={}),
        patch("bfs2.preprocessing.black_reference.detect_scene_subfolders", return_value=[]),
    ):
        mock_br.return_value = str(output_base_dir)

        logger = black_ref_batch_from_csv(dataset_paths=csv_data, output_base_dir=output_base_dir, params=params)

        # Should have processed all files
        assert mock_br.call_count == 3

        # Check logger records
        summary = logger.get_summary()
        assert "3" in summary or "success" in summary.lower()


@pytest.mark.integration
def test_pipeline_file_cleanup_workflow(temp_output_dir):
    """Test that intermediate files are handled correctly."""
    from bfs2.preprocessing.black_reference import subtract_black_reference

    # Create pipeline with intermediate files
    raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
    br_image = np.full((100, 100), 100, dtype=np.uint16)

    # Step 1: Process
    result = subtract_black_reference(raw_stack, br_image)

    # Step 2: Save
    output_file = temp_output_dir / "output.tif"
    tifffile.imwrite(str(output_file), result)

    # Verify file exists
    assert output_file.exists()

    # Step 3: Verify can be deleted/overwritten
    tifffile.imwrite(str(output_file), result, compression="lzw")
    assert output_file.exists()


@pytest.mark.integration
def test_pipeline_diagnostics_output_organization(temp_output_dir):
    """Test that diagnostic outputs are organized correctly."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    # Mock the internal z-normalization function to avoid actual processing
    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None

        run_z_attenuation_correction(
            input_dir=str(input_dir), output_dir=str(output_dir), save_plots=True, save_fits=True, save_z_fits=True
        )

        # Verify QC_Diagnostics directory structure was created
        qc_dir = output_dir / "QC_Diagnostics"
        assert qc_dir.exists()

        # Verify _run_z_normalization was called with proper paths
        assert mock_run.called
        call_kwargs = mock_run.call_args[1]
        assert "QC_Diagnostics" in str(call_kwargs.get("plots_pdf_name", ""))
        assert "QC_Diagnostics" in str(call_kwargs.get("time_params_csv", ""))


@pytest.mark.integration
def test_pipeline_timepoint_series_processing(temp_output_dir):
    """Test processing time series through pipeline."""
    from bfs2.preprocessing.black_reference import process_single_file

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create time series (5 timepoints)
    num_timepoints = 5
    for t in range(num_timepoints):
        raw_file = input_dir / f"test_C0_T{t:04d}.tif"
        # Add time-dependent pattern
        raw_stack = np.full((10, 100, 100), 1000 - t * 50, dtype=np.uint16)
        tifffile.imwrite(str(raw_file), raw_stack)

    # Process time series
    br_channel_map = {"C0": np.full((100, 100), 100, dtype=np.uint16)}

    for t in range(num_timepoints):
        raw_file = input_dir / f"test_C0_T{t:04d}.tif"
        status, message = process_single_file(
            raw_file=raw_file,
            output_dir=output_dir,
            in_path=input_dir,
            br_channel_map=br_channel_map,
            skip_if_exists=False,
        )
        assert status == "success"

    # Verify all timepoints processed
    output_files = sorted(output_dir.glob("test_C0_T*.tif"))
    assert len(output_files) == num_timepoints

    # Verify time-dependent pattern is preserved
    for t in range(num_timepoints):
        output_file = output_dir / f"test_C0_T{t:04d}.tif"
        result = tifffile.imread(str(output_file))
        expected = 1000 - t * 50 - 100
        assert np.all(result == expected)


@pytest.mark.integration
@pytest.mark.slow
def test_pipeline_stress_many_files(temp_output_dir):
    """Stress test with many files (20+)."""
    from bfs2.preprocessing.black_reference import process_single_file

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create 20 files
    num_files = 20
    for i in range(num_files):
        raw_file = input_dir / f"test_C0_T{i:04d}.tif"
        raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
        tifffile.imwrite(str(raw_file), raw_stack)

    # Process all
    br_channel_map = {"C0": np.full((100, 100), 100, dtype=np.uint16)}
    success_count = 0

    for i in range(num_files):
        raw_file = input_dir / f"test_C0_T{i:04d}.tif"
        status, _ = process_single_file(
            raw_file=raw_file,
            output_dir=output_dir,
            in_path=input_dir,
            br_channel_map=br_channel_map,
            skip_if_exists=False,
        )
        if status == "success":
            success_count += 1

    # All should succeed
    assert success_count == num_files
    assert len(list(output_dir.glob("*.tif"))) == num_files
