"""Tests for bfs2/postprocessing/omezarr_converter.py module.

Tests the OME-Zarr conversion functionality including:
- Helper function parsing (index lists, OME sizes)
- TIFF to Dask array loading
- Axes reordering and subsetting
- Zarr creation and writing
- Folder conversion with progress callbacks
"""

import shutil
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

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

    ome_xml = """<OME>
        <Image>
            <Pixels SizeX="1024" SizeY="1024" SizeZ="50" SizeC="2" SizeT="10"
                    DimensionOrder="XYZCT"/>
        </Image>
    </OME>"""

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
    import dask.array as da

    from bfs2.postprocessing.omezarr_converter import ensure_axes_order

    arr = da.zeros((10, 100, 100))  # z, y, x
    dims = ("z", "y", "x")

    result = ensure_axes_order(arr, dims)

    assert result.ndim == 5
    assert result.shape == (1, 1, 10, 100, 100)  # t, c, z, y, x


@pytest.mark.unit
def test_ensure_axes_order_4d_to_5d():
    """Test expanding 4D array to 5D."""
    import dask.array as da

    from bfs2.postprocessing.omezarr_converter import ensure_axes_order

    arr = da.zeros((2, 10, 100, 100))  # c, z, y, x
    dims = ("c", "z", "y", "x")

    result = ensure_axes_order(arr, dims)

    assert result.ndim == 5
    assert result.shape == (1, 2, 10, 100, 100)


@pytest.mark.unit
def test_ensure_axes_order_already_5d():
    """Test 5D array remains unchanged."""
    import dask.array as da

    from bfs2.postprocessing.omezarr_converter import ensure_axes_order

    arr = da.zeros((5, 2, 10, 100, 100))  # t, c, z, y, x
    dims = ("t", "c", "z", "y", "x")

    result = ensure_axes_order(arr, dims)

    assert result.ndim == 5
    assert result.shape == (5, 2, 10, 100, 100)


@pytest.mark.unit
def test_subset_axes_channels():
    """Test channel subsetting."""
    import dask.array as da

    from bfs2.postprocessing.omezarr_converter import subset_axes

    arr = da.zeros((5, 3, 10, 100, 100))  # t, c, z, y, x
    dims = ("t", "c", "z", "y", "x")

    result = subset_axes(arr, dims, channels=[0, 2], times=None)

    assert result.shape == (5, 2, 10, 100, 100)


@pytest.mark.unit
def test_subset_axes_times():
    """Test time subsetting."""
    import dask.array as da

    from bfs2.postprocessing.omezarr_converter import subset_axes

    arr = da.zeros((10, 2, 10, 100, 100))  # t, c, z, y, x
    dims = ("t", "c", "z", "y", "x")

    result = subset_axes(arr, dims, channels=None, times=[0, 5, 9])

    assert result.shape == (3, 2, 10, 100, 100)


@pytest.mark.unit
def test_subset_axes_both():
    """Test channel and time subsetting together."""
    import dask.array as da

    from bfs2.postprocessing.omezarr_converter import subset_axes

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

    if hasattr(grp1, "create_dataset"):
        grp1.create_dataset("test", shape=(10,), dtype="i4")
    else:
        grp1.create_array("test", shape=(10,), dtype="i4")

    # Overwrite
    grp2 = open_zarr_group(str(zarr_path), overwrite=True, zarr_format=2)

    # Should be empty after overwrite
    assert "test" not in grp2


@pytest.mark.unit
def test_create_zarr_array(temp_output_dir):
    """Test creating compressed zarr array."""
    import numpy as np

    from bfs2.postprocessing.omezarr_converter import create_zarr_array, open_zarr_group

    zarr_path = temp_output_dir / "test.zarr"
    grp = open_zarr_group(str(zarr_path), overwrite=False, zarr_format=2)

    arr = create_zarr_array(
        grp,
        "0",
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
    import numpy as np
    import tifffile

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
        xy_chunk=100,
        z_chunk=20,
        clevel=1,
        threads=2,
        overwrite=True,
    )

    assert output_path.exists()
    assert output_path.suffix == ".zarr"

    # Verify zarr structure
    import zarr

    z = zarr.open(str(output_path), mode="r")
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
        preserve_structure=False,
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
        preserve_structure=False,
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

    convert_folder(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        progress_callback=progress_cb,
        output_callback=output_cb,
        workers=1,
        preserve_structure=False,
    )

    assert len(progress_calls) > 0
    assert len(output_calls) > 0
    assert "Found" in output_calls[0]


@pytest.mark.unit
def test_convert_folder_parallel(temp_output_dir, synthetic_3d_volume):
    """Test folder conversion with workers parameter.

    Note: Uses workers=1 to avoid multiprocessing + coverage hangs on Linux/WSL.
    The parallel code path (ProcessPoolExecutor) is tested in integration tests.
    """
    import tifffile

    input_dir = temp_output_dir / "input"
    input_dir.mkdir()
    output_dir = temp_output_dir / "output"

    # Create test TIFFs
    for i in range(4):
        tiff_path = input_dir / f"test_{i:03d}.tif"
        tifffile.imwrite(str(tiff_path), synthetic_3d_volume)

    from bfs2.postprocessing.omezarr_converter import convert_folder

    result = convert_folder(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        workers=1,
        overwrite=True,
        preserve_structure=False,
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
    import re

    from bfs2.postprocessing.omezarr_converter import _extract_channel_token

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

    with pytest.raises((FileNotFoundError, OSError, ValueError)):
        convert_single_file(
            in_path="/nonexistent/file.tif",
            out_dir=str(temp_output_dir),
        )


def _write_tiffs(organized, volume):
    """Write ``volume`` at every source path: the streaming level-0 writer opens real files."""
    import tifffile

    for path in organized.values():
        tifffile.imwrite(path, volume, photometric="minisblack")


@pytest.mark.unit
class TestDirectStoreCompressedCpuPath:
    """Tests for _direct_store_compressed CPU path (HAVE_NVCOMP=False).

    Covers lines 492-606 of the streaming compression pipeline.
    """

    def _make_zarr_array_mock(self, tmp_path):
        """Return a zarr array mock with store.path set to tmp_path."""
        from unittest.mock import MagicMock

        zarr_array = MagicMock()
        # _resolve_store_path reads zarr_array.store.path then zarr_array.path
        zarr_array.store.path = str(tmp_path)
        zarr_array.path = ""
        # metadata.compressor raises AttributeError so clevel stays 1
        zarr_array.metadata.compressor = MagicMock(spec=[])
        # _is_zarr_v3 compares metadata.zarr_format >= 3 — must be an int
        zarr_array.metadata.zarr_format = 2
        zarr_array.chunks = (1, 1, 4, 8, 8)
        # The level-0 writer streams through zarr in whole chunk rows.
        zarr_array.shape = (2, 2, 4, 8, 8)
        zarr_array.shards = None
        zarr_array.dtype = np.dtype(np.uint16)
        return zarr_array

    def test_cpu_path_runs_without_error(self, tmp_path):
        """Test that CPU path completes without error when HAVE_NVCOMP=False."""
        from unittest.mock import patch

        import numpy as np

        from bfs2.postprocessing.omezarr_converter import _direct_store_compressed

        volume = np.zeros((4, 8, 8), dtype=np.uint16)
        fake_file = str(tmp_path / "fake.tif")

        zarr_array = self._make_zarr_array_mock(tmp_path)

        organized = {(0, 0): fake_file}
        shape_5d = (1, 1, 4, 8, 8)

        _write_tiffs(organized, volume)
        with (
            patch("bfs2.postprocessing.omezarr_converter.HAVE_NVCOMP", False),
            patch("tifffile.imread", return_value=volume),
        ):
            _direct_store_compressed(
                organized=organized,
                zarr_array=zarr_array,
                shape_5d=shape_5d,
                dtype=np.uint16,
                threads=1,
            )

    def test_cpu_path_multiple_files(self, tmp_path):
        """Test that CPU path handles multiple (t, c) entries."""
        from unittest.mock import patch

        import numpy as np

        from bfs2.postprocessing.omezarr_converter import _direct_store_compressed

        volume = np.ones((4, 8, 8), dtype=np.uint16)
        zarr_array = self._make_zarr_array_mock(tmp_path)

        organized = {
            (0, 0): str(tmp_path / "t0c0.tif"),
            (0, 1): str(tmp_path / "t1c0.tif"),
            (1, 0): str(tmp_path / "t0c1.tif"),
        }
        shape_5d = (2, 2, 4, 8, 8)

        _write_tiffs(organized, volume)
        with (
            patch("bfs2.postprocessing.omezarr_converter.HAVE_NVCOMP", False),
            patch("tifffile.imread", return_value=volume),
        ):
            _direct_store_compressed(
                organized=organized,
                zarr_array=zarr_array,
                shape_5d=shape_5d,
                dtype=np.uint16,
                threads=2,
            )

    def test_cpu_path_dtype_conversion(self, tmp_path):
        """Test that volumes are converted to target dtype on CPU path."""
        from unittest.mock import patch

        import numpy as np

        from bfs2.postprocessing.omezarr_converter import _direct_store_compressed

        # Return float32 volume, target dtype is uint16 — triggers dtype conversion
        volume_float = np.random.rand(4, 8, 8).astype(np.float32)
        zarr_array = self._make_zarr_array_mock(tmp_path)

        organized = {(0, 0): str(tmp_path / "fake.tif")}
        shape_5d = (1, 1, 4, 8, 8)

        _write_tiffs(organized, volume_float)
        with (
            patch("bfs2.postprocessing.omezarr_converter.HAVE_NVCOMP", False),
            patch("tifffile.imread", return_value=volume_float),
        ):
            _direct_store_compressed(
                organized=organized,
                zarr_array=zarr_array,
                shape_5d=shape_5d,
                dtype=np.uint16,
                threads=1,
            )

    def test_cpu_path_fallback_to_zarr_write(self, tmp_path):
        """Test that CPU path falls back to zarr_array write when store_path is None."""
        from unittest.mock import MagicMock, patch

        import numpy as np

        from bfs2.postprocessing.omezarr_converter import _direct_store_compressed

        volume = np.zeros((4, 8, 8), dtype=np.uint16)

        # Mock zarr array with no store path to force zarr fallback
        zarr_array = MagicMock()
        zarr_array.store.path = None  # _resolve_store_path returns None when path is None
        zarr_array.metadata.zarr_format = 2
        zarr_array.chunks = (1, 1, 4, 8, 8)
        # The level-0 writer streams through zarr in whole chunk rows.
        zarr_array.shape = (2, 2, 4, 8, 8)
        zarr_array.shards = None
        zarr_array.dtype = np.dtype(np.uint16)

        organized = {(0, 0): str(tmp_path / "fake.tif")}
        shape_5d = (1, 1, 4, 8, 8)

        _write_tiffs(organized, volume)
        with (
            patch("bfs2.postprocessing.omezarr_converter.HAVE_NVCOMP", False),
            patch("tifffile.imread", return_value=volume),
        ):
            _direct_store_compressed(
                organized=organized,
                zarr_array=zarr_array,
                shape_5d=shape_5d,
                dtype=np.uint16,
                threads=1,
            )
        # zarr_array fallback write should have been called
        zarr_array.__setitem__.assert_called()

    def test_cpu_path_write_failure_triggers_zarr_fallback(self, tmp_path):
        """Test that write failure falls back to zarr assignment."""
        from unittest.mock import MagicMock, patch

        import numpy as np

        from bfs2.postprocessing.omezarr_converter import _direct_store_compressed

        volume = np.zeros((4, 8, 8), dtype=np.uint16)

        # store.path returns valid path so direct write is attempted,
        # but we make the chunk_file.write_bytes fail
        zarr_array = self._make_zarr_array_mock(tmp_path)

        organized = {(0, 0): str(tmp_path / "fake.tif")}
        shape_5d = (1, 1, 4, 8, 8)

        def _mock_imread(path):
            return volume

        _write_tiffs(organized, volume)
        with (
            patch("bfs2.postprocessing.omezarr_converter.HAVE_NVCOMP", False),
            patch("tifffile.imread", side_effect=_mock_imread),
            patch("pathlib.Path.write_bytes", side_effect=OSError("disk full")),
        ):
            _direct_store_compressed(
                organized=organized,
                zarr_array=zarr_array,
                shape_5d=shape_5d,
                dtype=np.uint16,
                threads=1,
            )
        # After write failure, zarr fallback should be called
        zarr_array.__setitem__.assert_called()


@pytest.mark.unit
class TestDirectStoreCompressedGpuPath:
    """Tests for _direct_store_compressed GPU/streaming path (HAVE_NVCOMP=True).

    Covers lines 608-745 of the streaming compression pipeline.
    """

    def _make_zarr_array_mock(self, tmp_path):
        from unittest.mock import MagicMock

        zarr_array = MagicMock()
        zarr_array.store.path = str(tmp_path)
        zarr_array.path = ""
        zarr_array.metadata.compressor = MagicMock(spec=[])
        zarr_array.metadata.zarr_format = 2
        zarr_array.chunks = (1, 1, 4, 8, 8)
        # The level-0 writer streams through zarr in whole chunk rows.
        zarr_array.shape = (2, 2, 4, 8, 8)
        zarr_array.shards = None
        zarr_array.dtype = np.dtype(np.uint16)
        return zarr_array

    def test_gpu_path_cpu_fallback_when_encode_fails(self, tmp_path):
        """Test GPU path runs with mocked nvcomp encode (covers lines 608-745)."""
        from unittest.mock import patch

        import numpy as np

        from bfs2.postprocessing.omezarr_converter import _direct_store_compressed

        volume = np.zeros((4, 8, 8), dtype=np.uint16)

        zarr_array = self._make_zarr_array_mock(tmp_path)
        organized = {(0, 0): str(tmp_path / "fake.tif")}
        shape_5d = (1, 1, 4, 8, 8)

        # Make encode_batch_on_gpu raise so _flush_batch falls back to encode_on_gpu
        def _fake_encode_batch(bufs, device_id=0, level=1, **_kw):
            raise RuntimeError("nvcomp unavailable in test")

        def _fake_encode(buf, device_id=0, level=1, **_kw):
            import numcodecs

            return numcodecs.Zstd(level=1).encode(buf)

        _write_tiffs(organized, volume)
        with (
            patch("bfs2.postprocessing.omezarr_converter.HAVE_NVCOMP", True),
            patch("tifffile.imread", return_value=volume),
            patch("bfs2.postprocessing.omezarr_converter.encode_batch_on_gpu", side_effect=_fake_encode_batch),
            patch("bfs2.postprocessing.omezarr_converter.encode_on_gpu", side_effect=_fake_encode),
        ):
            _direct_store_compressed(
                organized=organized,
                zarr_array=zarr_array,
                shape_5d=shape_5d,
                dtype=np.uint16,
                threads=1,
                nvcomp_device_ids=[0],
                batch_size=2,
            )

    def test_gpu_path_successful_encode(self, tmp_path):
        """Test GPU path with successful batch encode (happy path lines 677-701)."""
        from unittest.mock import patch

        import numpy as np

        from bfs2.postprocessing.omezarr_converter import _direct_store_compressed

        volume = np.zeros((4, 8, 8), dtype=np.uint16)

        zarr_array = self._make_zarr_array_mock(tmp_path)
        organized = {
            (0, 0): str(tmp_path / "t0c0.tif"),
            (0, 1): str(tmp_path / "t1c0.tif"),
        }
        shape_5d = (2, 1, 4, 8, 8)

        def _fake_encode_batch(bufs, device_id=0, level=1, **_kw):
            import numcodecs

            return [numcodecs.Zstd(level=1).encode(b) for b in bufs]

        def _fake_encode(buf, device_id=0, level=1, **_kw):
            import numcodecs

            return numcodecs.Zstd(level=1).encode(buf)

        _write_tiffs(organized, volume)
        with (
            patch("bfs2.postprocessing.omezarr_converter.HAVE_NVCOMP", True),
            patch("tifffile.imread", return_value=volume),
            patch("bfs2.postprocessing.omezarr_converter.encode_batch_on_gpu", side_effect=_fake_encode_batch),
            patch("bfs2.postprocessing.omezarr_converter.encode_on_gpu", side_effect=_fake_encode),
        ):
            _direct_store_compressed(
                organized=organized,
                zarr_array=zarr_array,
                shape_5d=shape_5d,
                dtype=np.uint16,
                threads=2,
                nvcomp_device_ids=[0],
                batch_size=4,
            )

    def test_gpu_path_batch_size_auto(self, tmp_path):
        """Test that batch_size=0 triggers auto batch_size (line 507)."""
        from unittest.mock import patch

        import numpy as np

        from bfs2.postprocessing.omezarr_converter import _direct_store_compressed

        volume = np.zeros((4, 8, 8), dtype=np.uint16)
        zarr_array = self._make_zarr_array_mock(tmp_path)
        organized = {(0, 0): str(tmp_path / "fake.tif")}
        shape_5d = (1, 1, 4, 8, 8)

        def _fake_encode_batch(bufs, device_id=0, level=1, **_kw):
            import numcodecs

            return [numcodecs.Zstd(level=1).encode(b) for b in bufs]

        _write_tiffs(organized, volume)
        with (
            patch("bfs2.postprocessing.omezarr_converter.HAVE_NVCOMP", True),
            patch("tifffile.imread", return_value=volume),
            patch("bfs2.postprocessing.omezarr_converter.encode_batch_on_gpu", side_effect=_fake_encode_batch),
            patch("bfs2.postprocessing.omezarr_converter.encode_on_gpu", side_effect=_fake_encode_batch),
        ):
            _direct_store_compressed(
                organized=organized,
                zarr_array=zarr_array,
                shape_5d=shape_5d,
                dtype=np.uint16,
                threads=1,
                nvcomp_device_ids=[0],
                batch_size=0,  # auto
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
        preserve_structure=False,
    )

    assert result["status"] == "no_files"


# =============================================================================
# Pyramid / Downsample / Shard Tests
# =============================================================================


@pytest.mark.unit
def test_compute_pyramid_levels_auto():
    """Auto pyramid computes correct number of levels and halves spatial dims."""
    from bfs2.postprocessing.omezarr_converter import compute_pyramid_levels

    shape = (10, 2, 64, 2048, 2048)
    levels = compute_pyramid_levels(shape)

    assert levels[0] == shape
    # 2048 -> 1024 -> 512 -> 256 (stop, next would be 128 < 256)
    assert len(levels) == 4
    for i in range(1, len(levels)):
        prev = levels[i - 1]
        curr = levels[i]
        assert curr[0] == prev[0]  # T unchanged
        assert curr[1] == prev[1]  # C unchanged
        assert curr[2] == max(1, prev[2] // 2)
        assert curr[3] == max(1, prev[3] // 2)
        assert curr[4] == max(1, prev[4] // 2)


@pytest.mark.unit
def test_compute_pyramid_levels_specific():
    """Specific level count limits pyramid depth."""
    from bfs2.postprocessing.omezarr_converter import compute_pyramid_levels

    shape = (10, 2, 64, 4096, 4096)
    levels = compute_pyramid_levels(shape, max_levels=3)

    assert len(levels) == 4  # level 0 + 3 additional
    assert levels[3] == (10, 2, 8, 512, 512)


@pytest.mark.unit
def test_compute_pyramid_levels_small_volume():
    """Small volumes produce no additional levels when Y/X already small."""
    from bfs2.postprocessing.omezarr_converter import compute_pyramid_levels

    shape = (1, 1, 4, 128, 128)
    levels = compute_pyramid_levels(shape)

    assert len(levels) == 1  # Only level 0 (128 < 256 min_yx)


@pytest.mark.unit
def test_downsample_volume_nearest_preserves_labels():
    """Nearest-neighbor downsampling preserves integer label IDs."""
    from bfs2.postprocessing.omezarr_converter import downsample_volume

    vol = np.zeros((8, 16, 16), dtype=np.uint16)
    vol[0:4, 0:8, 0:8] = 1
    vol[4:8, 8:16, 8:16] = 2

    result = downsample_volume(vol, factor=2, method="nearest")

    assert result.shape == (4, 8, 8)
    assert result.dtype == np.uint16
    assert 1 in result
    assert 2 in result
    assert set(np.unique(result)) == {0, 1, 2}


@pytest.mark.unit
def test_downsample_volume_mean():
    """Mean downsampling averages blocks correctly."""
    from bfs2.postprocessing.omezarr_converter import downsample_volume

    vol = np.ones((8, 16, 16), dtype=np.float32) * 100.0
    result = downsample_volume(vol, factor=2, method="mean")

    assert result.shape == (4, 8, 8)
    np.testing.assert_allclose(result, 100.0)


@pytest.mark.unit
def test_downsample_volume_mean_4d():
    """Mean downsampling works on 4D (C, Z, Y, X) arrays."""
    from bfs2.postprocessing.omezarr_converter import downsample_volume

    vol = np.ones((2, 8, 16, 16), dtype=np.float32) * 50.0
    result = downsample_volume(vol, factor=2, method="mean")

    assert result.shape == (2, 4, 8, 8)
    np.testing.assert_allclose(result, 50.0)


@pytest.mark.unit
def test_downsample_volume_factor_1_noop():
    """Factor 1 returns the original volume unchanged."""
    from bfs2.postprocessing.omezarr_converter import downsample_volume

    vol = np.random.rand(4, 8, 8).astype(np.float32)
    result = downsample_volume(vol, factor=1, method="nearest")

    np.testing.assert_array_equal(result, vol)


@pytest.mark.unit
def test_compute_shard_shape_full_z():
    """Default shard covers one (t, c) volume's full Z stack."""
    from bfs2.postprocessing.omezarr_converter import compute_shard_shape

    level_shape = (10, 2, 64, 512, 512)
    chunk_shape = (1, 1, 16, 256, 256)

    shard = compute_shard_shape(level_shape, chunk_shape)

    assert shard[0] == 1  # 1 timepoint
    # One channel too: a shard spanning both is one file that two writers
    # read-modify-write at once, which corrupted level 0 about half the time.
    assert shard[1] == 1
    assert shard[2] == 64  # full Z
    assert shard[3] == 512  # full Y
    assert shard[4] == 512  # full X


@pytest.mark.unit
def test_compute_shard_shape_z_blocks():
    """Shard Z blocks limits Z extent."""
    from bfs2.postprocessing.omezarr_converter import compute_shard_shape

    level_shape = (10, 2, 64, 512, 512)
    chunk_shape = (1, 1, 16, 256, 256)

    shard = compute_shard_shape(level_shape, chunk_shape, shard_z_blocks=2)

    assert shard[2] == 32  # 2 * 16 = 32


@pytest.mark.unit
def test_convert_position_with_pyramid(tmp_path):
    """End-to-end: convert with explicit pyramid levels, verify levels and metadata."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    # Use small data but force 2 explicit pyramid levels (bypasses min_yx check)
    z, y, x = 16, 64, 64
    vol = np.random.randint(0, 1000, (z, y, x), dtype=np.uint16)
    tifffile.imwrite(str(tmp_path / "img_T000_C0_cp_masks.tif"), vol)

    organized = {(0, 0): str(tmp_path / "img_T000_C0_cp_masks.tif")}
    out_path = tmp_path / "pyramid.zarr"

    _convert_position_to_zarr(
        organized=organized,
        out_path=out_path,
        chunk_mode="fixed",
        xy_chunk=64,
        z_chunk=16,
        clevel=1,
        compression_backend="blosc",
        threads=2,
        pyramid_levels=2,
        is_mask=True,
        voxel_size_um=(2.0, 0.5, 0.5),
    )

    root = zarr.open_group(str(out_path), mode="r")
    assert "0" in root
    assert "1" in root
    assert "2" in root

    # Verify shapes halve correctly
    assert root["0"].shape == (1, 1, 16, 64, 64)
    assert root["1"].shape == (1, 1, 8, 32, 32)
    assert root["2"].shape == (1, 1, 4, 16, 16)

    # Verify multiscales metadata
    try:
        attrs = dict(root.attrs)
    except Exception:
        attrs = {}
    multiscales = attrs.get("multiscales", attrs.get("ome", {}).get("multiscales", []))
    assert len(multiscales) >= 1
    datasets = multiscales[0]["datasets"]
    assert len(datasets) == 3
    assert datasets[0]["path"] == "0"
    assert datasets[1]["path"] == "1"
    assert datasets[2]["path"] == "2"

    # Level 1 scale should be 2x level 0 in Z/Y/X
    s0 = datasets[0]["coordinateTransformations"][0]["scale"]
    s1 = datasets[1]["coordinateTransformations"][0]["scale"]
    assert s1[2] == s0[2] * 2  # Z doubled
    assert s1[3] == s0[3] * 2  # Y doubled
    assert s1[4] == s0[4] * 2  # X doubled


@pytest.mark.unit
def test_convert_position_uint32_mask_downcast(tmp_path):
    """uint32 masks downcast to uint16 and labels round-trip exactly."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    z, y, x = 4, 32, 32
    rng = np.random.default_rng(0)
    vol = rng.integers(0, 660, size=(z, y, x), dtype=np.uint32)
    tifffile.imwrite(str(tmp_path / "mask.tif"), vol)

    organized = {(0, 0): str(tmp_path / "mask.tif")}
    out_path = tmp_path / "mask.zarr"

    _convert_position_to_zarr(
        organized=organized,
        out_path=out_path,
        chunk_mode="fixed",
        xy_chunk=32,
        z_chunk=4,
        clevel=0,  # uncompressed: avoid CI-only blosc/uint32 decompression quirks
        compression_backend="blosc",
        threads=1,
        is_mask=True,
    )

    root = zarr.open_group(str(out_path), mode="r")
    assert root["0"].dtype == np.uint16
    stored = np.asarray(root["0"][0, 0])  # (z, y, x) after stripping (t, c)
    assert stored.shape == vol.shape
    np.testing.assert_array_equal(stored, vol.astype(np.uint16))


@pytest.mark.unit
def test_convert_position_uint32_preserved_when_labels_exceed_uint16(tmp_path):
    """Genuinely large label counts (>65535) keep uint32 and round-trip exactly."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    z, y, x = 2, 8, 8
    vol = np.zeros((z, y, x), dtype=np.uint32)
    vol[0, 0, 0] = 70_000  # exceeds uint16 max
    vol[1, 4, 4] = 65_535  # boundary value
    tifffile.imwrite(str(tmp_path / "mask.tif"), vol)

    _convert_position_to_zarr(
        organized={(0, 0): str(tmp_path / "mask.tif")},
        out_path=tmp_path / "mask.zarr",
        chunk_mode="fixed",
        xy_chunk=8,
        z_chunk=2,
        clevel=0,  # uncompressed: avoid blosc/uint32 decompression issue on CI
        compression_backend="blosc",
        threads=1,
        is_mask=True,
    )

    root = zarr.open_group(str(tmp_path / "mask.zarr"), mode="r")
    assert root["0"].dtype == np.uint32
    stored = np.asarray(root["0"][0, 0])
    np.testing.assert_array_equal(stored, vol)


@pytest.mark.unit
def test_convert_position_mask_dtype_uses_global_max_not_first_file(tmp_path):
    """Per-position dtype must reflect ALL files, not just the first one.

    Regression for the case where file 0 fits in uint16 but a later
    timepoint contains a label > 65535. Naively trusting the first file's
    range would silently truncate the larger labels on write.
    """
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    # First timepoint: small labels (would naively allow uint16 downcast).
    vol_t0 = np.zeros((2, 8, 8), dtype=np.uint32)
    vol_t0[0, 0, 0] = 100
    # Second timepoint: label exceeds uint16 — must keep uint32 globally.
    vol_t1 = np.zeros((2, 8, 8), dtype=np.uint32)
    vol_t1[0, 0, 0] = 70_000

    p_t0 = tmp_path / "t0.tif"
    p_t1 = tmp_path / "t1.tif"
    tifffile.imwrite(str(p_t0), vol_t0)
    tifffile.imwrite(str(p_t1), vol_t1)

    _convert_position_to_zarr(
        organized={(0, 0): str(p_t0), (0, 1): str(p_t1)},
        out_path=tmp_path / "out.zarr",
        chunk_mode="fixed",
        xy_chunk=8,
        z_chunk=2,
        clevel=0,
        compression_backend="blosc",
        threads=1,
        is_mask=True,
    )

    root = zarr.open_group(str(tmp_path / "out.zarr"), mode="r")
    assert root["0"].dtype == np.uint32, "Global max exceeds uint16 — must not downcast"
    arr = np.asarray(root["0"])  # (t, c, z, y, x)
    assert int(arr[0, 0, 0, 0, 0]) == 100
    assert int(arr[1, 0, 0, 0, 0]) == 70_000


@pytest.mark.unit
def test_convert_position_mask_dtype_promotes_across_mixed_file_dtypes(tmp_path):
    """A series that turns uint32 partway through publishes uint32, not uint16.

    That is exactly the shape a tracked-mask series has: the tracker writes
    uint16 while its ids fit 16 bits and uint32 from the timepoint it passes
    65535. Taking the array dtype from the FIRST file declared uint16 for the
    whole store, so 65536 wrapped to 0 and 70000 to 4464 at publication.
    """
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    vol_t0 = np.zeros((2, 8, 8), dtype=np.uint16)
    vol_t0[0, 0, 0] = 100
    vol_t1 = np.zeros((2, 8, 8), dtype=np.uint32)
    vol_t1[0, 0, 0] = 65_536
    vol_t1[1, 4, 4] = 70_000

    tifffile.imwrite(str(tmp_path / "t0.tif"), vol_t0)
    tifffile.imwrite(str(tmp_path / "t1.tif"), vol_t1)

    _convert_position_to_zarr(
        organized={(0, 0): str(tmp_path / "t0.tif"), (0, 1): str(tmp_path / "t1.tif")},
        out_path=tmp_path / "mixed.zarr",
        chunk_mode="fixed",
        xy_chunk=8,
        z_chunk=2,
        clevel=0,
        compression_backend="blosc",
        threads=1,
        is_mask=True,
    )

    root = zarr.open_group(str(tmp_path / "mixed.zarr"), mode="r")
    assert root["0"].dtype == np.uint32, "a later uint32 timepoint must widen the store"
    arr = np.asarray(root["0"])  # (t, c, z, y, x)
    assert int(arr[0, 0, 0, 0, 0]) == 100
    assert int(arr[1, 0, 0, 0, 0]) == 65_536
    assert int(arr[1, 0, 1, 4, 4]) == 70_000


@pytest.mark.unit
def test_convert_position_mixed_dtypes_still_downcast_when_labels_fit(tmp_path):
    """A uint16+uint32 series whose global range fits 16-bit still stores uint16.

    The promotion widens the *declared* dtype; the global-range scan is what
    decides the stored one, so a Cellpose-style uint32 mask with small ids must
    not bloat the store just because a sibling file is a different width.
    """
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    vol_t0 = np.zeros((2, 8, 8), dtype=np.uint16)
    vol_t0[0, 0, 0] = 100
    vol_t1 = np.zeros((2, 8, 8), dtype=np.uint32)
    vol_t1[0, 0, 0] = 600

    tifffile.imwrite(str(tmp_path / "t0.tif"), vol_t0)
    tifffile.imwrite(str(tmp_path / "t1.tif"), vol_t1)

    _convert_position_to_zarr(
        organized={(0, 0): str(tmp_path / "t0.tif"), (0, 1): str(tmp_path / "t1.tif")},
        out_path=tmp_path / "narrow.zarr",
        chunk_mode="fixed",
        xy_chunk=8,
        z_chunk=2,
        clevel=0,
        compression_backend="blosc",
        threads=1,
        is_mask=True,
    )

    root = zarr.open_group(str(tmp_path / "narrow.zarr"), mode="r")
    assert root["0"].dtype == np.uint16
    arr = np.asarray(root["0"])
    assert int(arr[0, 0, 0, 0, 0]) == 100
    assert int(arr[1, 0, 0, 0, 0]) == 600


@pytest.mark.unit
def test_generate_pyramid_levels_empty_when_single_level():
    """_generate_pyramid_levels returns empty list when only level 0 exists."""
    import zarr

    from bfs2.postprocessing.omezarr_converter import _generate_pyramid_levels

    root = zarr.group()
    result = _generate_pyramid_levels(
        root=root,
        organized={},
        level_shapes=[(1, 1, 8, 32, 32)],  # Only level 0
        dtype=np.dtype("uint16"),
        chunk_mode="fixed",
        xy_chunk=32,
        z_chunk=8,
        clevel=1,
        compression_backend="blosc",
        is_mask=True,
    )
    assert result == []


@pytest.mark.unit
def test_convert_position_no_pyramid_when_disabled(tmp_path):
    """When pyramid_levels=0, no extra levels are created."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    z, y, x = 8, 32, 32
    vol = np.random.randint(0, 500, (z, y, x), dtype=np.uint16)
    tifffile.imwrite(str(tmp_path / "img_T000_C0_cp_masks.tif"), vol)

    organized = {(0, 0): str(tmp_path / "img_T000_C0_cp_masks.tif")}
    out_path = tmp_path / "nopyramid.zarr"

    _convert_position_to_zarr(
        organized=organized,
        out_path=out_path,
        chunk_mode="fixed",
        xy_chunk=32,
        z_chunk=8,
        clevel=1,
        compression_backend="blosc",
        threads=2,
        pyramid_levels=0,  # disabled
    )

    root = zarr.open_group(str(out_path), mode="r")
    assert "0" in root
    assert "1" not in root  # No pyramid levels


# =============================================================================
# OME-Zarr v0.5 metadata builder tests
# =============================================================================


@pytest.mark.unit
def test_build_pyramid_metadata_intensity():
    """Intensity pyramids use local-mean downsampling."""
    from bfs2.postprocessing.omezarr_converter import build_pyramid_metadata

    pyramid_type, metadata = build_pyramid_metadata(is_mask=False)
    assert pyramid_type == "mean"
    assert metadata["method"] == "bfs2.postprocessing.omezarr_converter.downsample_volume"
    assert metadata["kwargs"] == {"method": "mean", "factor_per_level": 2}
    assert "version" in metadata


@pytest.mark.unit
def test_build_pyramid_metadata_mask():
    """Mask pyramids use nearest-neighbor downsampling."""
    from bfs2.postprocessing.omezarr_converter import build_pyramid_metadata

    pyramid_type, metadata = build_pyramid_metadata(is_mask=True)
    assert pyramid_type == "nearest"
    assert metadata["kwargs"] == {"method": "nearest", "factor_per_level": 2}


@pytest.mark.unit
def test_build_omero_channel_required_fields():
    """Built channel dicts include all required OME-Zarr fields and a hex color."""
    from bfs2.postprocessing.omezarr_converter import build_omero_channel

    ch = build_omero_channel(label="488_GFP", dtype=np.dtype("uint16"), index=0)
    assert ch["label"] == "488_GFP"
    # Color is 6-char hex (required by spec)
    assert isinstance(ch["color"], str) and len(ch["color"]) == 6
    # Window has all four required keys
    assert set(ch["window"].keys()) >= {"min", "max", "start", "end"}
    assert ch["window"]["min"] == 0
    assert ch["window"]["max"] == 65535
    # SHOULD fields present
    for field in ("active", "blending", "coefficient", "family", "inverted"):
        assert field in ch


@pytest.mark.unit
def test_build_omero_channel_merges_extra():
    """Extra channel metadata (excitation/emission/fluor) merges into the dict."""
    from bfs2.postprocessing.omezarr_converter import build_omero_channel

    extra = {
        "fluor": "EGFP",
        "excitation_wavelength": 488.0,
        "emission_wavelength": 525.0,
        "exposure_time_ms": 30.0,
        "detector_gain": 700.0,
        "laser_power": 0.25,
        "pinhole_size_um": 1.0,
    }
    ch = build_omero_channel(label="C0", dtype=np.dtype("uint16"), index=0, extra=extra)
    assert ch["fluor"] == "EGFP"
    assert ch["excitation_wavelength"] == 488.0
    assert ch["emission_wavelength"] == 525.0
    assert ch["exposure_time_ms"] == 30.0
    assert ch["detector_gain"] == 700.0
    assert ch["laser_power"] == 0.25
    assert ch["pinhole_size_um"] == 1.0


@pytest.mark.unit
def test_build_omero_channel_extra_does_not_override_label():
    """Extra metadata cannot override the user-chosen label or color."""
    from bfs2.postprocessing.omezarr_converter import build_omero_channel

    ch = build_omero_channel(
        label="my_layer",
        dtype=np.dtype("uint16"),
        index=0,
        extra={"label": "NOT_USED", "color": "000000"},
    )
    assert ch["label"] == "my_layer"
    # Color comes from wavelength mapping, not from extra
    assert ch["color"] != "000000"


@pytest.mark.unit
def test_build_omero_channel_dtype_window_uint8():
    """uint8 channels get a 0-255 window."""
    from bfs2.postprocessing.omezarr_converter import build_omero_channel

    ch = build_omero_channel(label="C0", dtype=np.dtype("uint8"))
    assert ch["window"]["max"] == 255
    assert ch["window"]["min"] == 0


@pytest.mark.unit
def test_build_bfs_provenance_minimal():
    """Minimal provenance always has version + processing_date."""
    from bfs2.postprocessing.omezarr_converter import build_bfs_provenance

    bfs = build_bfs_provenance()
    assert "version" in bfs
    assert "processing_date" in bfs


@pytest.mark.unit
def test_build_bfs_provenance_full():
    """Full provenance block propagates all supplied fields."""
    from bfs2.postprocessing.omezarr_converter import build_bfs_provenance

    bfs = build_bfs_provenance(
        pipeline_steps=["BROffsetCorrection", "Denoising", "Cropping"],
        source_file="/data/experiment_001.czi",
        acquisition_date="2025-11-18T10:20:30Z",
        instrument="Nikon1",
        objective="Plan-Apo 40x/1.3 Oil",
    )
    assert bfs["pipeline_steps"] == ["BROffsetCorrection", "Denoising", "Cropping"]
    assert bfs["source_file"] == "/data/experiment_001.czi"
    assert bfs["acquisition_date"] == "2025-11-18T10:20:30Z"
    assert bfs["instrument"] == "Nikon1"
    assert bfs["objective"] == "Plan-Apo 40x/1.3 Oil"


@pytest.mark.unit
def test_build_bfs_provenance_drops_none():
    """None values are omitted so the JSON stays compact."""
    from bfs2.postprocessing.omezarr_converter import build_bfs_provenance

    bfs = build_bfs_provenance(source_file=None, acquisition_date=None)
    assert "source_file" not in bfs
    assert "acquisition_date" not in bfs


# =============================================================================
# End-to-end OME-Zarr v0.5 metadata + validator tests
# =============================================================================


@pytest.mark.unit
def test_convert_position_writes_full_ngff_metadata(tmp_path):
    """End-to-end: produced zarr has ome.multiscales.type/metadata + rich channel data + bfs block."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    z, y, x = 16, 64, 64
    vol = np.random.randint(0, 1000, (z, y, x), dtype=np.uint16)
    tifffile.imwrite(str(tmp_path / "img_T000_C0_cp_masks.tif"), vol)

    channel_metadata = [
        {
            "label": "EGFP",
            "fluor": "EGFP",
            "excitation_wavelength": 488.0,
            "emission_wavelength": 525.0,
            "exposure_time_ms": 30.0,
        }
    ]
    acquisition_metadata = {
        "objective": "Plan-Apo 40x/1.3 Oil",
        "instrument": "Nikon1",
        "acquisition_date": "2025-11-18T10:20:30Z",
    }

    _convert_position_to_zarr(
        organized={(0, 0): str(tmp_path / "img_T000_C0_cp_masks.tif")},
        out_path=tmp_path / "enriched.zarr",
        chunk_mode="fixed",
        xy_chunk=64,
        z_chunk=16,
        clevel=1,
        compression_backend="blosc",
        threads=2,
        pyramid_levels=1,
        is_mask=False,
        voxel_size_um=(2.0, 0.5, 0.5),
        channel_labels=["488"],
        source_image_path="/data/experiment_001.czi",
        pipeline_steps=["BROffsetCorrection", "Denoising"],
        channel_metadata=channel_metadata,
        acquisition_metadata=acquisition_metadata,
        zarr_format=3,
    )

    root = zarr.open_group(str(tmp_path / "enriched.zarr"), mode="r")
    attrs = dict(root.attrs)

    # Zarr v3 wraps under "ome"
    ome = attrs.get("ome", {})
    assert ome.get("version") == "0.5"

    # Multiscales SHOULD fields populated
    ms0 = ome["multiscales"][0]
    assert ms0["name"] == "enriched"
    assert ms0["type"] == "mean"  # intensity pyramid
    assert ms0["metadata"]["kwargs"]["method"] == "mean"
    assert "version" in ms0["metadata"]

    # Axes and datasets preserved
    assert [ax["name"] for ax in ms0["axes"]] == ["t", "c", "z", "y", "x"]
    assert len(ms0["datasets"]) >= 2  # level 0 and level 1

    # OMERO channel has rich provenance
    channels = ome["omero"]["channels"]
    assert len(channels) == 1
    ch0 = channels[0]
    assert len(ch0["color"]) == 6
    assert ch0["fluor"] == "EGFP"
    assert ch0["excitation_wavelength"] == 488.0
    assert ch0["emission_wavelength"] == 525.0
    assert ch0["exposure_time_ms"] == 30.0
    assert set(ch0["window"].keys()) >= {"min", "max", "start", "end"}

    # BFS provenance block
    bfs = ome["bfs"]
    assert bfs["pipeline_steps"] == ["BROffsetCorrection", "Denoising"]
    assert bfs["source_file"] == "/data/experiment_001.czi"
    assert bfs["objective"] == "Plan-Apo 40x/1.3 Oil"
    assert bfs["instrument"] == "Nikon1"
    assert "version" in bfs
    assert "processing_date" in bfs


@pytest.mark.unit
def test_validate_ome_zarr_metadata_on_enriched_output(tmp_path):
    """validate_ome_zarr_metadata reports no warnings on a fully-compliant output."""
    import tifffile

    from bfs2.postprocessing.omezarr_converter import (
        _convert_position_to_zarr,
        validate_ome_zarr_metadata,
    )

    z, y, x = 16, 64, 64
    vol = np.random.randint(0, 1000, (z, y, x), dtype=np.uint16)
    tifffile.imwrite(str(tmp_path / "img_T000_C0_cp_masks.tif"), vol)

    _convert_position_to_zarr(
        organized={(0, 0): str(tmp_path / "img_T000_C0_cp_masks.tif")},
        out_path=tmp_path / "compliant.zarr",
        chunk_mode="fixed",
        xy_chunk=64,
        z_chunk=16,
        clevel=1,
        compression_backend="blosc",
        threads=2,
        pyramid_levels=1,
        is_mask=False,
        voxel_size_um=(2.0, 0.5, 0.5),
        channel_labels=["488"],
        source_image_path="/data/test.czi",
        pipeline_steps=["Preprocessing"],
        zarr_format=3,
    )

    warnings = validate_ome_zarr_metadata(str(tmp_path / "compliant.zarr"))
    assert warnings == [], f"Expected zero warnings, got: {warnings}"


@pytest.mark.unit
def test_validate_ome_zarr_metadata_flags_missing_path(tmp_path):
    """validate_ome_zarr_metadata reports an error for a non-existent path."""
    from bfs2.postprocessing.omezarr_converter import validate_ome_zarr_metadata

    warnings = validate_ome_zarr_metadata(str(tmp_path / "nonexistent.zarr"))
    assert warnings
    assert "Could not open zarr group" in warnings[0]


@pytest.mark.unit
def test_convert_position_dimension_names_match_axes(tmp_path):
    """Level arrays' zarr.json dimension_names match multiscales axes."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    z, y, x = 8, 32, 32
    vol = np.zeros((z, y, x), dtype=np.uint16)
    tifffile.imwrite(str(tmp_path / "img_T000_C0.tif"), vol)

    _convert_position_to_zarr(
        organized={(0, 0): str(tmp_path / "img_T000_C0.tif")},
        out_path=tmp_path / "dims.zarr",
        chunk_mode="fixed",
        xy_chunk=32,
        z_chunk=8,
        clevel=1,
        compression_backend="blosc",
        threads=1,
        voxel_size_um=(1.0, 1.0, 1.0),
        channel_labels=["488"],
        zarr_format=3,
    )

    root = zarr.open_group(str(tmp_path / "dims.zarr"), mode="r")
    dim_names = getattr(root["0"].metadata, "dimension_names", None)
    assert dim_names is not None
    assert list(dim_names) == ["t", "c", "z", "y", "x"]


@pytest.mark.unit
def test_build_image_label_metadata_default():
    """build_image_label_metadata returns a versioned block with no source by default."""
    from bfs2.postprocessing.omezarr_converter import build_image_label_metadata

    meta = build_image_label_metadata()

    assert meta == {"version": "0.4"}
    assert "source" not in meta


@pytest.mark.unit
def test_build_image_label_metadata_with_source():
    """build_image_label_metadata includes a source.image back-reference when given."""
    from bfs2.postprocessing.omezarr_converter import build_image_label_metadata

    meta = build_image_label_metadata(version="0.5", source_image="../../")

    assert meta["version"] == "0.5"
    assert meta["source"] == {"image": "../../"}


@pytest.mark.unit
def test_write_ome_metadata_image_label_v2(temp_output_dir):
    """write_ome_metadata writes image-label (and omits omero) for label images (NGFF 0.4)."""
    from bfs2.postprocessing.omezarr_converter import (
        build_image_label_metadata,
        open_zarr_group,
        write_ome_metadata,
    )

    root = open_zarr_group(str(temp_output_dir / "label_v2.zarr"), overwrite=True, zarr_format=2)
    multiscales = [{"version": "0.4", "datasets": [{"path": "0"}]}]

    write_ome_metadata(root, multiscales, omero=None, image_label=build_image_label_metadata())

    attrs = dict(root.attrs)
    assert attrs["image-label"] == {"version": "0.4"}
    assert "omero" not in attrs


@pytest.mark.unit
def test_write_ome_metadata_image_label_v3(temp_output_dir):
    """write_ome_metadata nests image-label under the ome key for NGFF 0.5."""
    from bfs2.postprocessing.omezarr_converter import (
        build_image_label_metadata,
        open_zarr_group,
        write_ome_metadata,
    )

    root = open_zarr_group(str(temp_output_dir / "label_v3.zarr"), overwrite=True, zarr_format=3)
    multiscales = [{"version": "0.4", "datasets": [{"path": "0"}]}]

    write_ome_metadata(root, multiscales, omero=None, image_label=build_image_label_metadata())

    ome = dict(root.attrs)["ome"]
    # NGFF 0.5 strips per-block versions in favor of the top-level ome.version,
    # so image-label is present (the label marker) but carries no version.
    assert "image-label" in ome
    assert "version" not in ome["image-label"]
    assert ome["version"] == "0.5"
    assert "omero" not in ome


@pytest.mark.unit
def test_convert_position_mask_writes_image_label(tmp_path):
    """Mask conversion marks the zarr as an NGFF label image and omits omero."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    z, y, x = 8, 32, 32
    vol = np.random.randint(0, 50, (z, y, x), dtype=np.uint16)
    tifffile.imwrite(str(tmp_path / "img_T000_C0_cp_masks.tif"), vol)

    _convert_position_to_zarr(
        organized={(0, 0): str(tmp_path / "img_T000_C0_cp_masks.tif")},
        out_path=tmp_path / "mask.zarr",
        chunk_mode="fixed",
        xy_chunk=32,
        z_chunk=8,
        clevel=1,
        compression_backend="blosc",
        threads=1,
        pyramid_levels=2,
        is_mask=True,
        voxel_size_um=(2.0, 0.5, 0.5),
        channel_labels=["masks"],
        zarr_format=2,
    )

    attrs = dict(zarr.open_group(str(tmp_path / "mask.zarr"), mode="r").attrs)
    assert attrs["image-label"]["version"] == "0.4"
    assert "omero" not in attrs
    # Mask pyramids still use nearest-neighbor downsampling.
    assert attrs["multiscales"][0]["type"] == "nearest"


@pytest.mark.unit
def test_convert_position_image_keeps_omero_no_image_label(tmp_path):
    """Intensity-image conversion keeps omero and is not marked as a label image."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    z, y, x = 8, 32, 32
    vol = np.random.randint(0, 1000, (z, y, x), dtype=np.uint16)
    tifffile.imwrite(str(tmp_path / "img_T000_C0.tif"), vol)

    _convert_position_to_zarr(
        organized={(0, 0): str(tmp_path / "img_T000_C0.tif")},
        out_path=tmp_path / "image.zarr",
        chunk_mode="fixed",
        xy_chunk=32,
        z_chunk=8,
        clevel=1,
        compression_backend="blosc",
        threads=1,
        is_mask=False,
        voxel_size_um=(2.0, 0.5, 0.5),
        channel_labels=["488"],
        layer_name_prefix="S0_pre",
        zarr_format=2,
    )

    attrs = dict(zarr.open_group(str(tmp_path / "image.zarr"), mode="r").attrs)
    assert "image-label" not in attrs
    assert attrs["omero"]["channels"]
    # layer_name_prefix is applied to the omero channel label
    assert attrs["omero"]["channels"][0]["label"] == "S0_pre_488"


@pytest.mark.unit
def test_validate_ome_zarr_metadata_label_image_no_omero_warning(tmp_path):
    """A label image (image-label, no omero) validates without an omero warning."""
    import tifffile

    from bfs2.postprocessing.omezarr_converter import (
        _convert_position_to_zarr,
        validate_ome_zarr_metadata,
    )

    z, y, x = 8, 32, 32
    vol = np.random.randint(0, 50, (z, y, x), dtype=np.uint16)
    tifffile.imwrite(str(tmp_path / "img_T000_C0_cp_masks.tif"), vol)

    _convert_position_to_zarr(
        organized={(0, 0): str(tmp_path / "img_T000_C0_cp_masks.tif")},
        out_path=tmp_path / "mask.zarr",
        chunk_mode="fixed",
        xy_chunk=32,
        z_chunk=8,
        clevel=1,
        compression_backend="blosc",
        threads=1,
        pyramid_levels=1,
        is_mask=True,
        voxel_size_um=(2.0, 0.5, 0.5),
        channel_labels=["masks"],
        zarr_format=3,
    )

    warnings = validate_ome_zarr_metadata(str(tmp_path / "mask.zarr"))
    assert not any("omero" in w for w in warnings), f"Unexpected omero warning: {warnings}"


def _write_minimal_multiscales(root):
    """Write a minimal spec-valid multiscales block onto a zarr group's attrs."""
    root.attrs["multiscales"] = [
        {
            "version": "0.4",
            "name": "x",
            "type": "nearest",
            "metadata": {"method": "m"},
            "axes": [
                {"name": "t", "type": "time"},
                {"name": "c", "type": "channel"},
                {"name": "z", "type": "space"},
                {"name": "y", "type": "space"},
                {"name": "x", "type": "space"},
            ],
            "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1, 1, 1]}]}],
        }
    ]


@pytest.mark.unit
def test_validate_ome_zarr_metadata_flags_malformed_image_label(tmp_path):
    """A present-but-non-dict image-label is flagged, not misreported as missing omero."""
    from bfs2.postprocessing.omezarr_converter import open_zarr_group, validate_ome_zarr_metadata

    root = open_zarr_group(str(tmp_path / "bad_label.zarr"), overwrite=True, zarr_format=2)
    _write_minimal_multiscales(root)
    root.attrs["image-label"] = "not-a-dict"

    warnings = validate_ome_zarr_metadata(str(tmp_path / "bad_label.zarr"))
    assert any("image-label must be" in w for w in warnings), warnings
    assert not any("omero block is missing" in w for w in warnings), warnings


@pytest.mark.unit
def test_validate_ome_zarr_metadata_flags_bad_image_label_source(tmp_path):
    """An image-label whose source is not a dict-with-string-image is flagged."""
    from bfs2.postprocessing.omezarr_converter import open_zarr_group, validate_ome_zarr_metadata

    root = open_zarr_group(str(tmp_path / "bad_src.zarr"), overwrite=True, zarr_format=2)
    _write_minimal_multiscales(root)
    root.attrs["image-label"] = {"version": "0.4", "source": "oops"}

    warnings = validate_ome_zarr_metadata(str(tmp_path / "bad_src.zarr"))
    assert any("image-label.source must be" in w for w in warnings), warnings


@pytest.mark.unit
def test_validate_ome_zarr_metadata_label_image_missing_version(tmp_path):
    """A v2 label image whose image-label omits version gets a SHOULD warning."""
    from bfs2.postprocessing.omezarr_converter import open_zarr_group, validate_ome_zarr_metadata

    root = open_zarr_group(str(tmp_path / "no_ver.zarr"), overwrite=True, zarr_format=2)
    _write_minimal_multiscales(root)
    root.attrs["image-label"] = {}  # NGFF 0.4 should carry a version

    warnings = validate_ome_zarr_metadata(str(tmp_path / "no_ver.zarr"))
    assert any("image-label.version is missing" in w for w in warnings), warnings


@pytest.mark.unit
def test_validate_ome_zarr_metadata_label_image_with_omero_info(tmp_path):
    """A label image that also carries omero is flagged with an INFO note."""
    from bfs2.postprocessing.omezarr_converter import open_zarr_group, validate_ome_zarr_metadata

    root = open_zarr_group(str(tmp_path / "label_omero.zarr"), overwrite=True, zarr_format=2)
    _write_minimal_multiscales(root)
    root.attrs["image-label"] = {"version": "0.4"}
    root.attrs["omero"] = {
        "channels": [{"label": "x", "color": "FFFFFF", "window": {"min": 0, "max": 1, "start": 0, "end": 1}}],
        "rdefs": {"defaultT": 0, "defaultZ": 0, "model": "color"},
    }

    warnings = validate_ome_zarr_metadata(str(tmp_path / "label_omero.zarr"))
    assert any("also has an omero block" in w for w in warnings), warnings


def _non_info_warnings(warnings):
    """Drop INFO-level notes (e.g. missing bfs block) to assert spec compliance."""
    return [w for w in warnings if not w.startswith("INFO:")]


@pytest.mark.unit
def test_build_single_level_ome_metadata_mask():
    """build_single_level_ome_metadata returns image-label (no omero) for masks."""
    from bfs2.postprocessing.omezarr_converter import build_single_level_ome_metadata

    ms, omero, image_label = build_single_level_ome_metadata(
        image_name="m",
        n_channels=1,
        z_size=8,
        dtype=np.dtype("uint16"),
        is_mask=True,
        voxel_size_um=(2.0, 0.5, 0.5),
    )
    assert omero is None
    assert image_label == {"version": "0.4"}
    assert ms[0]["type"] == "nearest"
    # Required NGFF scale transform is present.
    assert ms[0]["datasets"][0]["coordinateTransformations"][0]["scale"] == [1.0, 1.0, 2.0, 0.5, 0.5]


@pytest.mark.unit
def test_build_single_level_ome_metadata_image():
    """build_single_level_ome_metadata returns omero (no image-label) for images."""
    from bfs2.postprocessing.omezarr_converter import build_single_level_ome_metadata

    ms, omero, image_label = build_single_level_ome_metadata(
        image_name="img",
        n_channels=2,
        z_size=8,
        dtype=np.dtype("uint16"),
        is_mask=False,
    )
    assert image_label is None
    assert ms[0]["type"] == "mean"
    assert len(omero["channels"]) == 2
    assert omero["channels"][0]["label"] == "C0"
    assert omero["channels"][0]["window"]["max"] == 65535.0


@pytest.mark.unit
def test_build_single_level_ome_metadata_pads_short_channel_labels():
    """A label list shorter than n_channels must not shrink omero.channels.

    convert_single_file passes a single filename-derived token for what can be a
    multi-channel array; a short omero list makes readers that size the channel
    axis off omero see only the first channel.
    """
    from bfs2.postprocessing.omezarr_converter import build_single_level_ome_metadata

    _ms, omero, _image_label = build_single_level_ome_metadata(
        image_name="img",
        n_channels=3,
        z_size=8,
        dtype=np.dtype("uint16"),
        is_mask=False,
        channel_labels=["membrane"],
    )
    assert [ch["label"] for ch in omero["channels"]] == ["membrane", "C1", "C2"]


@pytest.mark.unit
def test_build_single_level_ome_metadata_truncates_extra_channel_labels():
    """Labels beyond the channel axis are dropped rather than inventing channels."""
    from bfs2.postprocessing.omezarr_converter import build_single_level_ome_metadata

    _ms, omero, _image_label = build_single_level_ome_metadata(
        image_name="img",
        n_channels=1,
        z_size=8,
        dtype=np.dtype("uint16"),
        is_mask=False,
        channel_labels=["a", "b"],
    )
    assert [ch["label"] for ch in omero["channels"]] == ["a"]


@pytest.mark.unit
def test_convert_position_records_source_channels(tmp_path):
    """A mask segmented from C1 records source_channels=[1] despite densifying to index 0.

    _organize_position_files renumbers channels densely per folder, so the
    original index is otherwise unrecoverable — masks carry no omero to hold it.
    """
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    vol = np.zeros((4, 32, 32), dtype=np.uint16)
    tifffile.imwrite(str(tmp_path / "mask.tif"), vol)

    _convert_position_to_zarr(
        organized={(0, 0): str(tmp_path / "mask.tif")},
        out_path=tmp_path / "mask.zarr",
        chunk_mode="fixed",
        xy_chunk=32,
        z_chunk=4,
        clevel=0,
        compression_backend="blosc",
        threads=1,
        is_mask=True,
        source_channels=[1],
    )

    root = zarr.open_group(str(tmp_path / "mask.zarr"), mode="r")
    attrs = dict(root.attrs)
    bfs = (attrs.get("ome") or {}).get("bfs") or attrs.get("bfs") or {}
    assert bfs.get("source_channels") == [1]
    assert root["0"].shape[1] == 1, "array is still densified to a single channel"


@pytest.mark.unit
def test_convert_position_rejects_mismatched_source_channels(tmp_path):
    """A wrong-length mapping must fail before any output store is created.

    source_channels is positional onto the output C axis, so persisting a
    mismatched list would pair a mask with the wrong raw channel.
    """
    import tifffile

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    tifffile.imwrite(str(tmp_path / "img.tif"), np.zeros((4, 32, 32), dtype=np.uint16))
    out_path = tmp_path / "img.zarr"

    with pytest.raises(ValueError, match=r"source_channels has 2 entries"):
        _convert_position_to_zarr(
            organized={(0, 0): str(tmp_path / "img.tif")},
            out_path=out_path,
            chunk_mode="fixed",
            xy_chunk=32,
            z_chunk=4,
            clevel=0,
            compression_backend="blosc",
            threads=1,
            source_channels=[0, 1],
        )

    assert not out_path.exists(), "must fail before creating the output store"


@pytest.mark.unit
def test_convert_position_omits_source_channels_when_not_supplied(tmp_path):
    """No provenance key is written when the caller does not supply indices."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    tifffile.imwrite(str(tmp_path / "img.tif"), np.zeros((4, 32, 32), dtype=np.uint16))

    _convert_position_to_zarr(
        organized={(0, 0): str(tmp_path / "img.tif")},
        out_path=tmp_path / "img.zarr",
        chunk_mode="fixed",
        xy_chunk=32,
        z_chunk=4,
        clevel=0,
        compression_backend="blosc",
        threads=1,
    )

    root = zarr.open_group(str(tmp_path / "img.zarr"), mode="r")
    attrs = dict(root.attrs)
    bfs = (attrs.get("ome") or {}).get("bfs") or attrs.get("bfs") or {}
    assert "source_channels" not in bfs


@pytest.mark.unit
def test_organize_position_files_raises_on_slot_collision():
    """Two files in one (channel, timepoint) slot must fail, not drop data.

    A channel regex that does not match the filenames collapses every channel
    onto index 0. Continuing would write a single-channel zarr from
    multi-channel input while the caller still reported SUCCESS.
    """
    from bfs2.postprocessing.omezarr_converter import _organize_position_files

    files = ["img_ch0_T000.tif", "img_ch1_T000.tif"]
    with pytest.raises(ValueError, match=r"Dropped 1 of 2 files"):
        _organize_position_files(files, r"_C(\d+)_", r"_T(\d+)")


@pytest.mark.unit
def test_organize_position_files_collision_error_names_both_patterns():
    """The error must name the patterns to fix, per the error-message convention."""
    from bfs2.postprocessing.omezarr_converter import _organize_position_files

    files = ["img_ch0_T000.tif", "img_ch1_T000.tif"]
    with pytest.raises(ValueError) as excinfo:
        _organize_position_files(files, r"_C(\d+)_", r"_T(\d+)")

    message = str(excinfo.value)
    assert "channel_regex" in message
    assert "time_regex" in message


@pytest.mark.unit
def test_organize_position_files_succeeds_when_slots_unique():
    """A matching channel regex maps every file to its own slot."""
    from bfs2.postprocessing.omezarr_converter import _organize_position_files

    files = ["img_C0_T000.tif", "img_C1_T000.tif"]
    organized, channels, _timepoints = _organize_position_files(files, r"_C(\d+)_", r"_T(\d+)")

    assert len(organized) == 2
    assert channels == [0, 1]


@pytest.mark.unit
def test_convert_single_file_mask_writes_image_label(tmp_path):
    """convert_single_file marks masks as NGFF label images with no omero."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import convert_single_file, validate_ome_zarr_metadata

    vol = np.random.randint(0, 40, (8, 32, 32), dtype=np.uint16)
    tifffile.imwrite(str(tmp_path / "cells_masks.tif"), vol)

    out = convert_single_file(
        in_path=str(tmp_path / "cells_masks.tif"),
        out_dir=str(tmp_path),
        overwrite=True,
        is_mask=True,
        voxel_size_um=(2.0, 0.5, 0.5),
    )

    attrs = dict(zarr.open_group(str(out), mode="r").attrs)
    assert attrs["image-label"]["version"] == "0.4"
    assert "omero" not in attrs
    assert attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"][2] == 2.0
    assert not _non_info_warnings(validate_ome_zarr_metadata(str(out)))


@pytest.mark.unit
def test_convert_single_file_image_compliant_omero(tmp_path):
    """convert_single_file writes spec-compliant omero + scale transform for images."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import convert_single_file, validate_ome_zarr_metadata

    vol = np.random.randint(0, 1000, (8, 32, 32), dtype=np.uint16)
    tifffile.imwrite(str(tmp_path / "raw.tif"), vol)

    out = convert_single_file(
        in_path=str(tmp_path / "raw.tif"),
        out_dir=str(tmp_path),
        overwrite=True,
    )

    attrs = dict(zarr.open_group(str(out), mode="r").attrs)
    assert "image-label" not in attrs
    assert attrs["omero"]["channels"][0]["color"]
    assert "coordinateTransformations" in attrs["multiscales"][0]["datasets"][0]
    assert not _non_info_warnings(validate_ome_zarr_metadata(str(out)))


@pytest.mark.unit
def test_convert_folder_single_file_mask_image_label(tmp_path):
    """convert_folder's per-file path (no positions, no time-combine) labels masks."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import convert_folder

    in_dir = tmp_path / "tracked"
    in_dir.mkdir()
    for i in range(2):
        tifffile.imwrite(str(in_dir / f"mask_{i:03d}.tif"), np.random.randint(0, 30, (6, 24, 24), dtype=np.uint16))

    convert_folder(
        input_dir=str(in_dir),
        output_dir=str(tmp_path / "out"),
        patterns="*.tif",
        workers=1,
        overwrite=True,
        combine_time=False,
        preserve_structure=False,
        is_mask=True,
        voxel_xy_um=0.5,
        voxel_z_um=2.0,
    )

    zarrs = sorted((tmp_path / "out").glob("*.zarr"))
    assert zarrs
    for z in zarrs:
        attrs = dict(zarr.open_group(str(z), mode="r").attrs)
        assert "image-label" in attrs
        assert "omero" not in attrs


@pytest.mark.unit
def test_convert_folder_time_combine_mask_image_label(tmp_path):
    """convert_folder's time-combine path labels masks (image-label, no omero)."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import convert_folder

    in_dir = tmp_path / "tracked"
    in_dir.mkdir()
    for t in range(3):
        tifffile.imwrite(str(in_dir / f"mask_T{t:03d}.tif"), np.random.randint(0, 30, (6, 24, 24), dtype=np.uint16))

    convert_folder(
        input_dir=str(in_dir),
        output_dir=str(tmp_path / "out"),
        patterns="*.tif",
        workers=1,
        overwrite=True,
        combine_time=True,
        preserve_structure=False,
        is_mask=True,
        voxel_xy_um=0.5,
        voxel_z_um=2.0,
    )

    zarrs = sorted((tmp_path / "out").glob("*.zarr"))
    assert zarrs
    for z in zarrs:
        attrs = dict(zarr.open_group(str(z), mode="r").attrs)
        assert "image-label" in attrs
        assert "omero" not in attrs


@pytest.mark.unit
def test_organize_position_files_time_list_selects_by_filename_index():
    """`time_list` keeps only the named raw timepoints, then re-indexes from 0."""
    from bfs2.postprocessing.omezarr_converter import _organize_position_files

    files = [f"img_C0_T{t:03d}.tif" for t in range(5)]
    organized, channels, timepoints = _organize_position_files(files, r"_C(\d+)_", r"_T(\d+)", time_list=[1, 3])

    assert channels == [0] and timepoints == [1, 3]
    assert organized == {(0, 0): "img_C0_T001.tif", (0, 1): "img_C0_T003.tif"}


@pytest.mark.unit
def test_organize_position_files_time_list_without_a_match_raises():
    """A selection that matches nothing must fail, not convert everything."""
    from bfs2.postprocessing.omezarr_converter import _organize_position_files

    with pytest.raises(ValueError, match=r"timepoints \[9\]"):
        _organize_position_files(["img_C0_T000.tif"], r"_C(\d+)_", r"_T(\d+)", time_list=[9])


@pytest.mark.unit
def test_convert_folder_times_selects_timepoints_of_a_tiff_position_folder(tmp_path):
    """`times` reached the single-file paths but was dropped for TIFF position folders.

    convert_folder(times="1,3") on a 5-timepoint position folder converted all
    five timepoints and reported success, so a "subset" run silently did the
    whole dataset.
    """
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import convert_folder

    pos = tmp_path / "in" / "S0"
    pos.mkdir(parents=True)
    volumes = {t: np.full((4, 16, 16), t + 1, dtype=np.uint16) for t in range(5)}
    for t, vol in volumes.items():
        tifffile.imwrite(str(pos / f"img_C0_T{t:04d}.tif"), vol)

    convert_folder(
        input_dir=str(tmp_path / "in"),
        output_dir=str(tmp_path / "out"),
        patterns="*.tif",
        times="1,3",
        workers=1,
        overwrite=True,
        voxel_xy_um=0.5,
        voxel_z_um=2.0,
    )

    zarrs = sorted((tmp_path / "out").rglob("*.zarr"))
    assert len(zarrs) == 1
    arr = zarr.open_array(str(zarrs[0] / "0"), mode="r")
    assert arr.shape[0] == 2
    np.testing.assert_array_equal(arr[0, 0], volumes[1])
    np.testing.assert_array_equal(arr[1, 0], volumes[3])


@pytest.mark.unit
def test_build_single_level_ome_metadata_mask_float_dtype_raises():
    """A non-integer mask dtype is rejected (label images must be integer)."""
    from bfs2.postprocessing.omezarr_converter import build_single_level_ome_metadata

    with pytest.raises(ValueError, match="integer dtype"):
        build_single_level_ome_metadata(
            image_name="m",
            n_channels=1,
            z_size=8,
            dtype=np.dtype("float32"),
            is_mask=True,
        )


@pytest.mark.unit
def test_convert_position_mask_float_dtype_raises(tmp_path):
    """_convert_position_to_zarr rejects a float dtype for masks."""
    import tifffile

    from bfs2.postprocessing.omezarr_converter import _convert_position_to_zarr

    tifffile.imwrite(str(tmp_path / "m_T000_C0.tif"), np.random.randint(0, 40, (8, 32, 32), dtype=np.uint16))

    with pytest.raises(ValueError, match="integer dtype"):
        _convert_position_to_zarr(
            organized={(0, 0): str(tmp_path / "m_T000_C0.tif")},
            out_path=tmp_path / "m.zarr",
            chunk_mode="fixed",
            xy_chunk=32,
            z_chunk=8,
            clevel=1,
            compression_backend="blosc",
            threads=1,
            is_mask=True,
            dtype="float32",
            voxel_size_um=(2.0, 0.5, 0.5),
            channel_labels=["masks"],
            zarr_format=2,
        )


@pytest.mark.unit
def test_convert_folder_time_combine_honors_zarr_format_v3(tmp_path):
    """combine_time outputs honor the requested zarr_format (v3), not a hardcoded v2."""
    import tifffile

    from bfs2.postprocessing.omezarr_converter import convert_folder

    in_dir = tmp_path / "raw"
    in_dir.mkdir()
    for t in range(2):
        tifffile.imwrite(str(in_dir / f"img_T{t:03d}.tif"), np.random.randint(0, 1000, (6, 24, 24), dtype=np.uint16))

    convert_folder(
        input_dir=str(in_dir),
        output_dir=str(tmp_path / "out"),
        patterns="*.tif",
        workers=1,
        overwrite=True,
        combine_time=True,
        preserve_structure=False,
        zarr_format=3,
    )

    zarrs = sorted((tmp_path / "out").glob("*.zarr"))
    assert zarrs
    # Every emitted zarr — including the combined time series — must be Zarr v3
    # (v3 groups carry a root zarr.json; v2 would carry .zgroup).
    for z in zarrs:
        assert (z / "zarr.json").exists(), f"{z.name} is not Zarr v3 (no root zarr.json)"


@pytest.mark.unit
def test_convert_folder_time_combine_respects_overwrite_false(tmp_path):
    """overwrite=False must not destroy an existing combined time series.

    _concatenate_timepoint_zarrs dropped the flag: it rmtree'd the combined path and
    rebuilt it regardless, so a re-run wiped output the caller asked to keep.
    """
    import tifffile

    from bfs2.postprocessing.omezarr_converter import convert_folder

    in_dir = tmp_path / "tracked"
    in_dir.mkdir()
    for t in range(3):
        tifffile.imwrite(str(in_dir / f"mask_T{t:03d}.tif"), np.random.randint(0, 30, (6, 24, 24), dtype=np.uint16))

    out_dir = tmp_path / "out"
    common = {
        "input_dir": str(in_dir),
        "output_dir": str(out_dir),
        "patterns": "*.tif",
        "workers": 1,
        "combine_time": True,
        "preserve_structure": False,
        "is_mask": True,
        "voxel_xy_um": 0.5,
        "voxel_z_um": 2.0,
    }
    convert_folder(overwrite=True, **common)

    combined = sorted(out_dir.glob("*.zarr"))
    assert combined, "expected a combined series from the first pass"
    sentinel = combined[0] / "SENTINEL"
    sentinel.write_text("keep me")

    # Second pass with overwrite=False must leave the existing series untouched.
    convert_folder(overwrite=False, **common)

    assert sentinel.exists(), "overwrite=False rebuilt the combined series"
    assert sentinel.read_text() == "keep me"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        ("blosc", "cpu_zstd"),
        ("nvcomp", "nvcomp"),
        # create_zarr_array normalizes the raw CSV value, so this gate must too --
        # otherwise these build an nvcomp-style array and run the CPU pipeline.
        ("NVCOMP", "nvcomp"),
        (" nvcomp ", "nvcomp"),
        ("Blosc", "cpu_zstd"),
        ("", "cpu_zstd"),
    ],
)
def test_compression_backend_selects_the_encoder(tmp_path, caplog, backend, expected):
    """post_compression_backend must actually select the backend.

    `_direct_store_compressed` decided on HAVE_NVCOMP alone, so on a host with
    nvcomp installed a project set to "blosc" -- the default, and the setting the
    UI tells you to keep unless you control the reader environment -- still wrote
    nvcomp output. The user's choice never reached the function.

    Asserted on the pipeline's own reported backend rather than on the encoder
    mock: with a mocked zarr array the write routes through zarr, so neither
    encoder is called for either backend and an encoder assertion proves nothing.
    """
    import logging
    from unittest.mock import MagicMock, patch

    import numpy as np

    from bfs2.postprocessing.omezarr_converter import _direct_store_compressed

    zarr_array = MagicMock()
    zarr_array.store.path = str(tmp_path)
    zarr_array.path = ""
    zarr_array.metadata.compressor = MagicMock(spec=[])
    zarr_array.metadata.zarr_format = 2
    zarr_array.chunks = (1, 1, 4, 8, 8)
    zarr_array.shape = (1, 1, 4, 8, 8)
    zarr_array.shards = None
    zarr_array.dtype = np.dtype(np.uint16)
    volume = np.zeros((4, 8, 8), dtype=np.uint16)
    _write_tiffs({(0, 0): str(tmp_path / "t0c0.tif")}, volume)

    with (
        patch("bfs2.postprocessing.omezarr_converter.HAVE_NVCOMP", True),
        patch("tifffile.imread", return_value=volume),
        caplog.at_level(logging.INFO, logger="bfs2.postprocessing.omezarr_converter"),
    ):
        _direct_store_compressed(
            organized={(0, 0): str(tmp_path / "t0c0.tif")},
            zarr_array=zarr_array,
            shape_5d=(1, 1, 4, 8, 8),
            dtype=np.uint16,
            threads=1,
            nvcomp_device_ids=[0],
            batch_size=2,
            compression_backend=backend,
        )

    reported = [m for m in caplog.messages if "direct_store_compressed:" in m]
    assert reported, "the pipeline did not report which backend it chose"
    assert f"backend={expected}" in reported[0], f"backend={backend!r} chose: {reported[0]}"


@pytest.mark.unit
def test_convert_folder_keeps_the_xy_scale_of_a_2d_image_with_no_z_step(tmp_path):
    """A 2-D image reports no Z step; its OME-Zarr still carries the real XY scale."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import convert_folder

    in_dir = tmp_path / "tracked"
    in_dir.mkdir()
    for t in range(2):
        tifffile.imwrite(str(in_dir / f"mask_T{t:03d}.tif"), np.random.randint(0, 30, (1, 24, 24), dtype=np.uint16))

    convert_folder(
        input_dir=str(in_dir),
        output_dir=str(tmp_path / "out"),
        patterns="*.tif",
        workers=1,
        overwrite=True,
        combine_time=True,
        preserve_structure=False,
        is_mask=True,
        voxel_xy_um=0.65,
        voxel_z_um=None,
    )

    (store,) = sorted((tmp_path / "out").glob("*.zarr"))
    attrs = dict(zarr.open_group(str(store), mode="r").attrs)
    multiscales = attrs.get("multiscales") or attrs["ome"]["multiscales"]
    scale = multiscales[0]["datasets"][0]["coordinateTransformations"][0]["scale"]
    assert scale[-3:] == [1.0, 0.65, 0.65]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("shape", "axes", "expected"),
    [
        ((3, 2, 16, 16), "TCYX", (3, 2, 1, 16, 16)),
        ((2, 2, 4, 16, 16), "TCZYX", (2, 2, 4, 16, 16)),
        ((3, 16, 16), "TYX", (3, 1, 1, 16, 16)),  # three axes, like a stack, but T is time
    ],
)
def test_convert_folder_converts_a_raw_acquisition_tiff_with_its_own_axes(tmp_path, shape, axes, expected):
    """A project's raw/ holds one whole acquisition, not per-timepoint stacks.

    The folder was taken for a position and its shape unpacked as (z, y, x), so every
    multi-dimensional raw TIFF failed with "too many values to unpack (expected 3)",
    the 2-D TCYX time-lapse and a 3-D TCZYX OME-TIFF alike.
    """
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import convert_folder

    raw = tmp_path / "raw"
    raw.mkdir()
    data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    tifffile.imwrite(raw / "acq.ome.tif", data, ome=True, metadata={"axes": axes})

    summary = convert_folder(input_dir=str(raw), output_dir=str(tmp_path / "out"), workers=1, voxel_xy_um=0.5)

    assert summary["status"] != "failed", summary
    (store,) = sorted((tmp_path / "out").rglob("*.zarr"))
    written = np.asarray(zarr.open_group(str(store), mode="r")["0"])
    assert written.shape == expected
    np.testing.assert_array_equal(written.reshape(data.shape), data)



@pytest.mark.unit
def test_convert_folder_routes_acquisitions_in_child_folders_and_never_time_combines_them(tmp_path):
    """Acquisitions one level down were taken for positions, and two multi-timepoint
    files named with _T tokens were stacked as timepoints into a 6-D array."""
    import tifffile
    import zarr

    from bfs2.postprocessing.omezarr_converter import convert_folder

    child = tmp_path / "raw" / "plate1"
    child.mkdir(parents=True)
    for t in (1, 2):
        data = np.full((3, 2, 16, 16), t, dtype=np.uint16)
        tifffile.imwrite(child / f"acq_T{t:04d}.ome.tif", data, ome=True, metadata={"axes": "TCYX"})

    summary = convert_folder(input_dir=str(tmp_path / "raw"), output_dir=str(tmp_path / "out"), workers=1)

    assert summary["status"] != "failed", summary
    stores = sorted((tmp_path / "out").rglob("*.zarr"))
    assert len(stores) == 2
    for store in stores:
        assert zarr.open_group(str(store), mode="r")["0"].shape == (3, 2, 1, 16, 16)


@pytest.mark.unit
def test_tiff_to_dask_reads_the_full_resolution_of_a_pyramidal_acquisition(tmp_path):
    import tifffile

    from bfs2.postprocessing.omezarr_converter import tiff_to_dask

    path = tmp_path / "pyramid.ome.tif"
    data = np.arange(2 * 2 * 32 * 32, dtype=np.uint16).reshape(2, 2, 32, 32)
    with tifffile.TiffWriter(path) as tw:
        tw.write(data, subifds=1, metadata={"axes": "TCYX"}, tile=(16, 16))
        tw.write(data[..., ::2, ::2], subfiletype=1, tile=(16, 16))
    darr, dims = tiff_to_dask(str(path))
    assert dims == ("t", "c", "y", "x")
    np.testing.assert_array_equal(darr.compute(), data)
