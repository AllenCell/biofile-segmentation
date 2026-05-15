"""Tests for bfs2/postprocessing/omezarr_converter.py module.

Tests the OME-Zarr conversion functionality including:
- Helper function parsing (index lists, OME sizes)
- TIFF to Dask array loading
- Axes reordering and subsetting
- Zarr creation and writing
- Folder conversion with progress callbacks
"""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import tempfile
import shutil


# =============================================================================
# Helper Function Tests
# =============================================================================

@pytest.mark.unit
def test_parse_index_list_single():
    """Test parsing single index."""
    from bfs2.postprocessing.omezarr_converter import parse_index_list

    result = parse_index_list("0")
    assert result == [0]

    result = parse_index_list("5")
    assert result == [5]


@pytest.mark.unit
def test_parse_index_list_comma_separated():
    """Test parsing comma-separated indices."""
    from bfs2.postprocessing.omezarr_converter import parse_index_list

    result = parse_index_list("0,2,5")
    assert result == [0, 2, 5]

    result = parse_index_list("1, 3, 7")
    assert result == [1, 3, 7]


@pytest.mark.unit
def test_parse_index_list_range():
    """Test parsing index range."""
    from bfs2.postprocessing.omezarr_converter import parse_index_list

    result = parse_index_list("0-3")
    assert result == [0, 1, 2, 3]

    result = parse_index_list("5-8")
    assert result == [5, 6, 7, 8]


@pytest.mark.unit
def test_parse_index_list_mixed():
    """Test parsing mixed indices and ranges."""
    from bfs2.postprocessing.omezarr_converter import parse_index_list

    result = parse_index_list("0,2-4,7")
    assert result == [0, 2, 3, 4, 7]


@pytest.mark.unit
def test_parse_index_list_all():
    """Test parsing 'all' returns None."""
    from bfs2.postprocessing.omezarr_converter import parse_index_list

    assert parse_index_list("all") is None
    assert parse_index_list("ALL") is None
    assert parse_index_list("") is None
    assert parse_index_list(None) is None


@pytest.mark.unit
def test_parse_ome_sizes():
    """Test parsing OME-XML metadata."""
    from bfs2.postprocessing.omezarr_converter import parse_ome_sizes

    ome_xml = '''<OME>
        <Image>
            <Pixels SizeX="1024" SizeY="1024" SizeZ="50" SizeC="2" SizeT="10"
                    DimensionOrder="XYZCT"/>
        </Image>
    </OME>'''

    sx, sy, sz, sc, st, order = parse_ome_sizes(ome_xml)
    assert sx == 1024
    assert sy == 1024
    assert sz == 50
    assert sc == 2
    assert st == 10
    assert order == "XYZCT"


@pytest.mark.unit
def test_parse_ome_sizes_partial():
    """Test parsing partial OME-XML."""
    from bfs2.postprocessing.omezarr_converter import parse_ome_sizes

    ome_xml = '<Pixels SizeX="512" SizeY="512" SizeZ="20"/>'
    sx, sy, sz, sc, st, order = parse_ome_sizes(ome_xml)

    assert sx == 512
    assert sy == 512
    assert sz == 20
    assert sc is None
    assert st is None
    assert order is None


@pytest.mark.unit
def test_parse_ome_sizes_empty():
    """Test parsing empty OME-XML."""
    from bfs2.postprocessing.omezarr_converter import parse_ome_sizes

    sx, sy, sz, sc, st, order = parse_ome_sizes("")
    assert all(v is None for v in [sx, sy, sz, sc, st, order])


# =============================================================================
# Dask Array Tests
# =============================================================================

@pytest.mark.unit
def test_ensure_axes_order_3d_to_5d():
    """Test expanding 3D array to 5D."""
    from bfs2.postprocessing.omezarr_converter import ensure_axes_order
    import dask.array as da

    arr = da.zeros((10, 100, 100))  # z, y, x
    dims = ("z", "y", "x")

    result = ensure_axes_order(arr, dims)

    assert result.ndim == 5
    assert result.shape == (1, 1, 10, 100, 100)  # t, c, z, y, x


@pytest.mark.unit
def test_ensure_axes_order_4d_to_5d():
    """Test expanding 4D array to 5D."""
    from bfs2.postprocessing.omezarr_converter import ensure_axes_order
    import dask.array as da

    arr = da.zeros((2, 10, 100, 100))  # c, z, y, x
    dims = ("c", "z", "y", "x")

    result = ensure_axes_order(arr, dims)

    assert result.ndim == 5
    assert result.shape == (1, 2, 10, 100, 100)


@pytest.mark.unit
def test_ensure_axes_order_already_5d():
    """Test 5D array remains unchanged."""
    from bfs2.postprocessing.omezarr_converter import ensure_axes_order
    import dask.array as da

    arr = da.zeros((5, 2, 10, 100, 100))  # t, c, z, y, x
    dims = ("t", "c", "z", "y", "x")

    result = ensure_axes_order(arr, dims)

    assert result.ndim == 5
    assert result.shape == (5, 2, 10, 100, 100)


@pytest.mark.unit
def test_subset_axes_channels():
    """Test channel subsetting."""
    from bfs2.postprocessing.omezarr_converter import subset_axes
    import dask.array as da

    arr = da.zeros((5, 3, 10, 100, 100))  # t, c, z, y, x
    dims = ("t", "c", "z", "y", "x")

    result = subset_axes(arr, dims, channels=[0, 2], times=None)

    assert result.shape == (5, 2, 10, 100, 100)


@pytest.mark.unit
def test_subset_axes_times():
    """Test time subsetting."""
    from bfs2.postprocessing.omezarr_converter import subset_axes
    import dask.array as da

    arr = da.zeros((10, 2, 10, 100, 100))  # t, c, z, y, x
    dims = ("t", "c", "z", "y", "x")

    result = subset_axes(arr, dims, channels=None, times=[0, 5, 9])

    assert result.shape == (3, 2, 10, 100, 100)


@pytest.mark.unit
def test_subset_axes_both():
    """Test channel and time subsetting together."""
    from bfs2.postprocessing.omezarr_converter import subset_axes
    import dask.array as da

    arr = da.zeros((10, 3, 10, 100, 100))
    dims = ("t", "c", "z", "y", "x")

    result = subset_axes(arr, dims, channels=[1], times=[0, 1, 2])

    assert result.shape == (3, 1, 10, 100, 100)


# =============================================================================
# Zarr Creation Tests
# =============================================================================

@pytest.mark.unit
def test_open_zarr_group_new(temp_output_dir):
    """Test creating new zarr group."""
    from bfs2.postprocessing.omezarr_converter import open_zarr_group

    zarr_path = temp_output_dir / "test.zarr"
    grp = open_zarr_group(str(zarr_path), overwrite=False, zarr_format=2)

    assert grp is not None
    assert zarr_path.exists()


@pytest.mark.unit
def test_open_zarr_group_overwrite(temp_output_dir):
    """Test overwriting existing zarr group."""
    from bfs2.postprocessing.omezarr_converter import open_zarr_group

    zarr_path = temp_output_dir / "test.zarr"

    # Create first
    grp1 = open_zarr_group(str(zarr_path), overwrite=False, zarr_format=2)

    # Create array in first group
    import zarr
    if hasattr(grp1, 'create_dataset'):
        grp1.create_dataset("test", shape=(10,), dtype='i4')
    else:
        grp1.create_array("test", shape=(10,), dtype='i4')

    # Overwrite
    grp2 = open_zarr_group(str(zarr_path), overwrite=True, zarr_format=2)

    # Should be empty after overwrite
    assert "test" not in grp2


@pytest.mark.unit
def test_create_zarr_array(temp_output_dir):
    """Test creating compressed zarr array."""
    from bfs2.postprocessing.omezarr_converter import open_zarr_group, create_zarr_array
    import numpy as np

    zarr_path = temp_output_dir / "test.zarr"
    grp = open_zarr_group(str(zarr_path), overwrite=False, zarr_format=2)

    arr = create_zarr_array(
        grp, "0",
        shape=(1, 1, 10, 100, 100),
        chunks=(1, 1, 10, 100, 100),
        dtype=np.uint16,
        clevel=1,
    )

    assert arr.shape == (1, 1, 10, 100, 100)
    assert arr.dtype == np.uint16


# =============================================================================
# TIFF Loading Tests
# =============================================================================

@pytest.mark.unit
def test_tiff_to_dask_3d(temp_output_dir, synthetic_3d_volume):
    """Test loading 3D TIFF to dask array."""
    import tifffile

    # Write test TIFF
    tiff_path = temp_output_dir / "test_3d.tif"
    tifffile.imwrite(str(tiff_path), synthetic_3d_volume)

    from bfs2.postprocessing.omezarr_converter import tiff_to_dask

    darr, dims = tiff_to_dask(str(tiff_path))

    assert darr.ndim == 3
    assert dims == ("z", "y", "x")
    assert darr.shape == synthetic_3d_volume.shape


@pytest.mark.unit
def test_tiff_to_dask_2d(temp_output_dir):
    """Test loading 2D TIFF expands to 3D."""
    import tifffile
    import numpy as np

    # Write 2D test TIFF
    data_2d = np.random.randint(0, 1000, (100, 100), dtype=np.uint16)
    tiff_path = temp_output_dir / "test_2d.tif"
    tifffile.imwrite(str(tiff_path), data_2d)

    from bfs2.postprocessing.omezarr_converter import tiff_to_dask

    darr, dims = tiff_to_dask(str(tiff_path))

    assert darr.ndim == 3
    assert dims == ("z", "y", "x")
    assert darr.shape == (1, 100, 100)


# =============================================================================
# Full Conversion Tests
# =============================================================================

@pytest.mark.unit
def test_convert_single_file_basic(temp_output_dir, synthetic_3d_volume):
    """Test basic single file conversion."""
    import tifffile

    # Create input TIFF
    tiff_path = temp_output_dir / "input.tif"
    tifffile.imwrite(str(tiff_path), synthetic_3d_volume)

    from bfs2.postprocessing.omezarr_converter import convert_single_file

    output_path = convert_single_file(
        in_path=str(tiff_path),
        out_dir=str(temp_output_dir),
        chunks=(1, 1, 20, 100, 100),
        clevel=1,
        threads=2,
        overwrite=True,
    )

    assert output_path.exists()
    assert output_path.suffix == ".zarr"

    # Verify zarr structure
    import zarr
    z = zarr.open(str(output_path), mode='r')
    assert "0" in z
    assert z["0"].shape[0] >= 1  # Has time dimension


@pytest.mark.unit
def test_convert_single_file_with_channel_token(temp_output_dir, synthetic_3d_volume):
    """Test conversion with channel label."""
    import tifffile

    tiff_path = temp_output_dir / "input.tif"
    tifffile.imwrite(str(tiff_path), synthetic_3d_volume)

    from bfs2.postprocessing.omezarr_converter import convert_single_file

    output_path = convert_single_file(
        in_path=str(tiff_path),
        out_dir=str(temp_output_dir),
        channel_token="DAPI",
        overwrite=True,
    )

    assert "DAPI" in output_path.name


@pytest.mark.unit
def test_convert_folder_empty(temp_output_dir):
    """Test convert_folder with no matching files."""
    from bfs2.postprocessing.omezarr_converter import convert_folder

    input_dir = temp_output_dir / "empty_input"
    input_dir.mkdir()
    output_dir = temp_output_dir / "output"

    result = convert_folder(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        patterns="*.tif",
    )

    assert result["status"] == "no_files"
    assert result["total"] == 0


@pytest.mark.unit
def test_convert_folder_with_files(temp_output_dir, synthetic_3d_volume):
    """Test convert_folder with TIFF files."""
    import tifffile

    input_dir = temp_output_dir / "input"
    input_dir.mkdir()
    output_dir = temp_output_dir / "output"

    # Create test TIFFs
    for i in range(3):
        tiff_path = input_dir / f"test_{i:03d}.tif"
        tifffile.imwrite(str(tiff_path), synthetic_3d_volume)

    from bfs2.postprocessing.omezarr_converter import convert_folder

    result = convert_folder(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        patterns="*.tif",
        workers=1,
        overwrite=True,
        combine_time=False,  # Disable time combining for simple test
    )

    assert result["status"] == "completed"
    assert result["total"] == 3
    assert result["success"] == 3
    assert result["failed"] == 0


@pytest.mark.unit
def test_convert_folder_with_callbacks(temp_output_dir, synthetic_3d_volume):
    """Test convert_folder with progress callbacks."""
    import tifffile

    input_dir = temp_output_dir / "input"
    input_dir.mkdir()
    output_dir = temp_output_dir / "output"

    # Create test TIFF
    tiff_path = input_dir / "test.tif"
    tifffile.imwrite(str(tiff_path), synthetic_3d_volume)

    progress_calls = []
    output_calls = []

    def progress_cb(current, total, message):
        progress_calls.append((current, total, message))

    def output_cb(message):
        output_calls.append(message)

    from bfs2.postprocessing.omezarr_converter import convert_folder

    result = convert_folder(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        progress_callback=progress_cb,
        output_callback=output_cb,
        workers=1,
    )

    assert len(progress_calls) > 0
    assert len(output_calls) > 0
    assert "Found" in output_calls[0]


@pytest.mark.unit
def test_convert_folder_parallel(temp_output_dir, synthetic_3d_volume):
    """Test folder conversion with workers parameter.

    Note: Uses workers=1 in CI to avoid multiprocessing + coverage hangs on Linux.
    The parallel code path (ProcessPoolExecutor) is tested in integration tests.
    """
    import os
    import tifffile

    input_dir = temp_output_dir / "input"
    input_dir.mkdir()
    output_dir = temp_output_dir / "output"

    # Create test TIFFs
    for i in range(4):
        tiff_path = input_dir / f"test_{i:03d}.tif"
        tifffile.imwrite(str(tiff_path), synthetic_3d_volume)

    from bfs2.postprocessing.omezarr_converter import convert_folder

    # Use workers=1 in CI (coverage + multiprocessing fork causes hangs on Linux)
    # True parallel execution is tested locally and in integration tests
    workers = 1 if os.environ.get("CI") else 2

    result = convert_folder(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        workers=workers,
        overwrite=True,
    )

    assert result["status"] == "completed"
    assert result["success"] == 4


# =============================================================================
# File Collection Tests
# =============================================================================

@pytest.mark.unit
def test_collect_files_patterns(temp_output_dir):
    """Test file collection with multiple patterns."""
    from bfs2.postprocessing.omezarr_converter import _collect_files

    input_dir = temp_output_dir / "input"
    input_dir.mkdir()

    # Create test files
    (input_dir / "test1.tif").touch()
    (input_dir / "test2.tiff").touch()
    (input_dir / "test3.txt").touch()

    files = _collect_files(input_dir, "*.tif,*.tiff", recurse=False)

    assert len(files) == 2
    assert any("test1.tif" in f for f in files)
    assert any("test2.tiff" in f for f in files)


@pytest.mark.unit
def test_collect_files_recursive(temp_output_dir):
    """Test recursive file collection."""
    from bfs2.postprocessing.omezarr_converter import _collect_files

    input_dir = temp_output_dir / "input"
    input_dir.mkdir()
    subdir = input_dir / "subdir"
    subdir.mkdir()

    (input_dir / "test1.tif").touch()
    (subdir / "test2.tif").touch()

    # Non-recursive
    files_flat = _collect_files(input_dir, "*.tif", recurse=False)
    assert len(files_flat) == 1

    # Recursive
    files_recurse = _collect_files(input_dir, "*.tif", recurse=True)
    assert len(files_recurse) == 2


# =============================================================================
# Timepoint Grouping Tests
# =============================================================================

@pytest.mark.unit
def test_group_files_by_timepoint():
    """Test grouping files by timepoint pattern."""
    from bfs2.postprocessing.omezarr_converter import _group_files_by_timepoint

    files = [
        "/data/sample_C0_T001.tif",
        "/data/sample_C0_T002.tif",
        "/data/sample_C0_T003.tif",
        "/data/other_C0_T001.tif",
    ]

    groups = _group_files_by_timepoint(files, r"_T(\d+)")

    assert len(groups) == 2  # Two different base names
    assert "sample_C0_" in groups or "sample_C0" in groups


@pytest.mark.unit
def test_extract_channel_token():
    """Test channel token extraction from filename."""
    from bfs2.postprocessing.omezarr_converter import _extract_channel_token
    import re

    regex = re.compile(r"_C(\d+)_")

    token = _extract_channel_token("/path/test_C0_T001.tif", regex)
    assert token == "0"

    token = _extract_channel_token("/path/test_C2_T001.tif", regex)
    assert token == "2"

    token = _extract_channel_token("/path/no_channel.tif", regex)
    assert token is None


# =============================================================================
# Error Handling Tests
# =============================================================================

@pytest.mark.unit
def test_convert_single_file_missing_file(temp_output_dir):
    """Test conversion with missing input file."""
    from bfs2.postprocessing.omezarr_converter import convert_single_file

    with pytest.raises(Exception):  # FileNotFoundError or similar
        convert_single_file(
            in_path="/nonexistent/file.tif",
            out_dir=str(temp_output_dir),
        )


@pytest.mark.unit
def test_convert_folder_invalid_pattern(temp_output_dir):
    """Test convert_folder with pattern that matches nothing."""
    from bfs2.postprocessing.omezarr_converter import convert_folder

    input_dir = temp_output_dir / "input"
    input_dir.mkdir()
    (input_dir / "test.txt").touch()  # Wrong extension

    result = convert_folder(
        input_dir=str(input_dir),
        output_dir=str(temp_output_dir / "output"),
        patterns="*.tif",
    )

    assert result["status"] == "no_files"
