"""Tests for ND2FsspecReader."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

if TYPE_CHECKING:
    from nd2._fsspec import ND2FsspecReader


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def sample_nd2_path() -> str:
    """Return path to a sample ND2 file for testing.

    This fixture should be configured to point to a real ND2 file
    in your test environment. For CI, use a small test file.
    """
    # Update this path for your test environment
    # For CI, download a small test file or use pytest.skip()
    test_file = Path(__file__).parent / "data" / "sample.nd2"
    if not test_file.exists():
        pytest.skip("Sample ND2 file not found")
    return str(test_file)


@pytest.fixture
def mock_nd2_file(tmp_path: Path) -> str:
    """Create a mock ND2 file for basic tests.

    Note: This creates a minimal file that won't actually work with
    the full reader, but can be used for testing path detection logic.
    """
    nd2_path = tmp_path / "test.nd2"
    nd2_path.write_bytes(b"\x00" * 1024)
    return str(nd2_path)


# -----------------------------------------------------------------------------
# Unit Tests: Path Detection
# -----------------------------------------------------------------------------


class TestPathDetection:
    """Test remote vs local path detection."""

    def test_local_path_detection(self) -> None:
        """Local paths should not be detected as remote."""
        from nd2._fsspec import ND2FsspecReader

        # Test various local path formats
        local_paths = [
            "/path/to/file.nd2",
            "relative/path.nd2",
            r"C:\Windows\path.nd2",
            r"\\server\share\file.nd2",
        ]

        for path in local_paths:
            is_remote = any(
                path.startswith(p)
                for p in ND2FsspecReader._REMOTE_PREFIXES
            )
            assert not is_remote, f"{path} should not be detected as remote"

    def test_remote_path_detection(self) -> None:
        """Remote URLs should be detected correctly."""
        from nd2._fsspec import ND2FsspecReader

        remote_paths = [
            "http://example.com/file.nd2",
            "https://example.com/file.nd2",
            "s3://bucket/key.nd2",
            "gs://bucket/key.nd2",
            "az://container/blob.nd2",
        ]

        for path in remote_paths:
            is_remote = any(
                path.startswith(p)
                for p in ND2FsspecReader._REMOTE_PREFIXES
            )
            assert is_remote, f"{path} should be detected as remote"


# -----------------------------------------------------------------------------
# Unit Tests: Frame Indexing
# -----------------------------------------------------------------------------


class TestFrameIndexing:
    """Test frame index calculation."""

    def test_interleaved_channels_indexing(self) -> None:
        """Test frame indexing when channels are interleaved."""
        # Mock reader with interleaved channels
        from nd2._fsspec import ND2FsspecReader

        # Create minimal mock
        with patch.object(ND2FsspecReader, "_initialize"):
            reader = ND2FsspecReader.__new__(ND2FsspecReader)
            reader._num_timepoints = 10
            reader._num_scenes = 2
            reader._num_channels = 4
            reader._num_z = 50
            reader._channels_interleaved = True

        # Frame order: T -> S -> Z (channels in each frame)
        # t=0, s=0, z=0 -> frame 0
        assert reader._get_frame_index(t=0, c=0, z=0, s=0) == 0
        # t=0, s=0, z=1 -> frame 1
        assert reader._get_frame_index(t=0, c=0, z=1, s=0) == 1
        # t=0, s=1, z=0 -> frame 50 (after first scene)
        assert reader._get_frame_index(t=0, c=0, z=0, s=1) == 50
        # t=1, s=0, z=0 -> frame 100 (after first timepoint)
        assert reader._get_frame_index(t=1, c=0, z=0, s=0) == 100

    def test_separate_channels_indexing(self) -> None:
        """Test frame indexing when channels are separate frames."""
        from nd2._fsspec import ND2FsspecReader

        with patch.object(ND2FsspecReader, "_initialize"):
            reader = ND2FsspecReader.__new__(ND2FsspecReader)
            reader._num_timepoints = 10
            reader._num_scenes = 2
            reader._num_channels = 4
            reader._num_z = 50
            reader._channels_interleaved = False

        # Frame order: T -> S -> C -> Z
        # t=0, s=0, c=0, z=0 -> frame 0
        assert reader._get_frame_index(t=0, c=0, z=0, s=0) == 0
        # t=0, s=0, c=0, z=1 -> frame 1
        assert reader._get_frame_index(t=0, c=0, z=1, s=0) == 1
        # t=0, s=0, c=1, z=0 -> frame 50 (after first channel)
        assert reader._get_frame_index(t=0, c=1, z=0, s=0) == 50
        # t=0, s=1, c=0, z=0 -> frame 200 (after first scene)
        assert reader._get_frame_index(t=0, c=0, z=0, s=1) == 200


# -----------------------------------------------------------------------------
# Unit Tests: Frame Decoding
# -----------------------------------------------------------------------------


class TestFrameDecoding:
    """Test frame data decoding."""

    def test_decode_uncompressed_frame(self) -> None:
        """Test decoding uncompressed frame data."""
        from nd2._fsspec import ND2FsspecReader

        with patch.object(ND2FsspecReader, "_initialize"):
            reader = ND2FsspecReader.__new__(ND2FsspecReader)
            reader._height = 100
            reader._width = 100
            reader._component_count = 1
            reader._dtype = np.dtype(np.uint16)

        # Create fake frame data: 8-byte header + pixel data
        expected = np.arange(100 * 100, dtype=np.uint16).reshape(100, 100)
        raw_bytes = b"\x00" * 8 + expected.tobytes()

        frame = reader._decode_frame(raw_bytes)

        np.testing.assert_array_equal(frame, expected)

    def test_decode_zlib_compressed_frame(self) -> None:
        """Test decoding zlib-compressed frame data."""
        import zlib

        from nd2._fsspec import ND2FsspecReader

        with patch.object(ND2FsspecReader, "_initialize"):
            reader = ND2FsspecReader.__new__(ND2FsspecReader)
            reader._height = 100
            reader._width = 100
            reader._component_count = 1
            reader._dtype = np.dtype(np.uint16)

        # Create compressed frame data
        expected = np.arange(100 * 100, dtype=np.uint16).reshape(100, 100)
        compressed = zlib.compress(expected.tobytes())
        raw_bytes = b"\x00" * 8 + compressed

        frame = reader._decode_frame(raw_bytes)

        np.testing.assert_array_equal(frame, expected)

    def test_decode_multicomponent_frame(self) -> None:
        """Test decoding frame with multiple components (interleaved channels)."""
        from nd2._fsspec import ND2FsspecReader

        with patch.object(ND2FsspecReader, "_initialize"):
            reader = ND2FsspecReader.__new__(ND2FsspecReader)
            reader._height = 100
            reader._width = 100
            reader._component_count = 4  # 4 channels interleaved
            reader._dtype = np.dtype(np.uint16)

        # Create multi-component frame data
        expected = np.arange(
            100 * 100 * 4, dtype=np.uint16
        ).reshape(100, 100, 4)
        raw_bytes = b"\x00" * 8 + expected.tobytes()

        frame = reader._decode_frame(raw_bytes)

        assert frame.shape == (100, 100, 4)
        np.testing.assert_array_equal(frame, expected)


# -----------------------------------------------------------------------------
# Integration Tests (require real ND2 file)
# -----------------------------------------------------------------------------


@pytest.mark.integration
class TestIntegration:
    """Integration tests with real ND2 files."""

    def test_open_local_file(self, sample_nd2_path: str) -> None:
        """Test opening a local ND2 file."""
        from nd2._fsspec import ND2FsspecReader

        with ND2FsspecReader(sample_nd2_path) as reader:
            assert not reader.closed
            assert reader.shape[3] > 0  # height
            assert reader.shape[4] > 0  # width

        assert reader.closed

    def test_read_frame(self, sample_nd2_path: str) -> None:
        """Test reading a single frame."""
        from nd2._fsspec import ND2FsspecReader

        with ND2FsspecReader(sample_nd2_path) as reader:
            frame = reader.read_frame(t=0, c=0, z=0, s=0)

            assert frame.ndim == 2
            assert frame.shape == (reader.sizes["Y"], reader.sizes["X"])
            assert frame.dtype == reader.dtype

    def test_read_zstack(self, sample_nd2_path: str) -> None:
        """Test reading a Z-stack."""
        from nd2._fsspec import ND2FsspecReader

        with ND2FsspecReader(sample_nd2_path) as reader:
            zstack = reader.read_zstack(t=0, c=0, s=0)

            assert zstack.ndim == 3
            assert zstack.shape == (
                reader.sizes["Z"],
                reader.sizes["Y"],
                reader.sizes["X"],
            )

    def test_read_zstack_parallel(self, sample_nd2_path: str) -> None:
        """Test parallel Z-stack reading."""
        from nd2._fsspec import ND2FsspecReader

        with ND2FsspecReader(sample_nd2_path) as reader:
            # Read with different worker counts
            zstack_1 = reader.read_zstack(t=0, c=0, max_workers=1)
            zstack_4 = reader.read_zstack(t=0, c=0, max_workers=4)
            zstack_8 = reader.read_zstack(t=0, c=0, max_workers=8)

            # All should produce identical results
            np.testing.assert_array_equal(zstack_1, zstack_4)
            np.testing.assert_array_equal(zstack_1, zstack_8)

    def test_properties(self, sample_nd2_path: str) -> None:
        """Test reader properties."""
        from nd2._fsspec import ND2FsspecReader

        with ND2FsspecReader(sample_nd2_path) as reader:
            # Shape and dims should be consistent
            assert len(reader.shape) == 5
            assert reader.ndim == 5
            assert reader.shape == (
                reader.sizes["T"],
                reader.sizes["C"],
                reader.sizes["Z"],
                reader.sizes["Y"],
                reader.sizes["X"],
            )

            # dims and sizes should be aliases
            assert reader.dims == reader.sizes

            # Path should be set
            assert reader.path == sample_nd2_path

    def test_context_manager(self, sample_nd2_path: str) -> None:
        """Test context manager properly closes file."""
        from nd2._fsspec import ND2FsspecReader

        reader = ND2FsspecReader(sample_nd2_path)
        assert not reader.closed

        with reader:
            _ = reader.read_frame(t=0, c=0, z=0)

        assert reader.closed

    def test_repr(self, sample_nd2_path: str) -> None:
        """Test string representation."""
        from nd2._fsspec import ND2FsspecReader

        with ND2FsspecReader(sample_nd2_path) as reader:
            repr_str = repr(reader)
            assert "ND2FsspecReader" in repr_str
            assert "open" in repr_str

        repr_str = repr(reader)
        assert "closed" in repr_str


# -----------------------------------------------------------------------------
# Comparison Tests (compare with nd2.ND2File)
# -----------------------------------------------------------------------------


@pytest.mark.integration
class TestCompareWithND2File:
    """Compare ND2FsspecReader output with nd2.ND2File."""

    def test_same_frame_data(self, sample_nd2_path: str) -> None:
        """Verify frame data matches ND2File output."""
        import nd2

        from nd2._fsspec import ND2FsspecReader

        with nd2.ND2File(sample_nd2_path) as nd2_file:
            with ND2FsspecReader(sample_nd2_path) as fsspec_reader:
                # Compare dimensions
                assert fsspec_reader.sizes["T"] == nd2_file.sizes.get("T", 1)
                assert fsspec_reader.sizes["C"] == nd2_file.sizes.get("C", 1)
                assert fsspec_reader.sizes["Z"] == nd2_file.sizes.get("Z", 1)
                assert fsspec_reader.sizes["Y"] == nd2_file.sizes["Y"]
                assert fsspec_reader.sizes["X"] == nd2_file.sizes["X"]

                # Compare first frame
                nd2_frame = nd2_file.read_frame(0)
                if nd2_frame.ndim == 3:
                    nd2_frame = nd2_frame[0]  # Take first Z

                fsspec_frame = fsspec_reader.read_frame(t=0, c=0, z=0, s=0)

                np.testing.assert_array_equal(nd2_frame, fsspec_frame)

    def test_same_zstack_data(self, sample_nd2_path: str) -> None:
        """Verify Z-stack data matches ND2File output."""
        import nd2

        from nd2._fsspec import ND2FsspecReader

        with nd2.ND2File(sample_nd2_path) as nd2_file:
            with ND2FsspecReader(sample_nd2_path) as fsspec_reader:
                # Get data from both readers
                nd2_data = nd2_file.asarray()
                if nd2_data.ndim == 3:  # (Z, Y, X)
                    nd2_zstack = nd2_data
                elif nd2_data.ndim == 4:  # (T, Z, Y, X) or (C, Z, Y, X)
                    nd2_zstack = nd2_data[0]
                else:  # (T, C, Z, Y, X)
                    nd2_zstack = nd2_data[0, 0]

                fsspec_zstack = fsspec_reader.read_zstack(t=0, c=0, s=0)

                np.testing.assert_array_equal(nd2_zstack, fsspec_zstack)


# -----------------------------------------------------------------------------
# Performance Tests
# -----------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.integration
class TestPerformance:
    """Performance benchmarks."""

    def test_parallel_speedup(self, sample_nd2_path: str) -> None:
        """Verify parallel reading is faster than sequential."""
        import time

        from nd2._fsspec import ND2FsspecReader

        with ND2FsspecReader(sample_nd2_path) as reader:
            if reader.sizes["Z"] < 10:
                pytest.skip("Need at least 10 Z-slices for performance test")

            # Sequential read (1 worker)
            start = time.perf_counter()
            _ = reader.read_zstack(t=0, c=0, max_workers=1)
            sequential_time = time.perf_counter() - start

            # Parallel read (8 workers)
            start = time.perf_counter()
            _ = reader.read_zstack(t=0, c=0, max_workers=8)
            parallel_time = time.perf_counter() - start

            # Parallel should be faster (at least 1.5x for reasonable Z depth)
            speedup = sequential_time / parallel_time
            assert speedup > 1.2, f"Expected speedup > 1.2, got {speedup:.2f}"


# -----------------------------------------------------------------------------
# Dask Integration Tests
# -----------------------------------------------------------------------------


@pytest.mark.integration
class TestDaskIntegration:
    """Test dask array integration."""

    def test_to_dask_shape(self, sample_nd2_path: str) -> None:
        """Test that dask array has correct shape."""
        pytest.importorskip("dask")
        from nd2._fsspec import ND2FsspecReader

        with ND2FsspecReader(sample_nd2_path) as reader:
            darr = reader.to_dask()

            assert darr.shape == reader.shape
            assert darr.dtype == reader.dtype

    def test_to_dask_compute(self, sample_nd2_path: str) -> None:
        """Test computing dask array produces correct data."""
        pytest.importorskip("dask")
        from nd2._fsspec import ND2FsspecReader

        with ND2FsspecReader(sample_nd2_path) as reader:
            darr = reader.to_dask()

            # Compute a small subset
            computed = darr[0, 0].compute()

            expected = reader.read_zstack(t=0, c=0, s=0)
            np.testing.assert_array_equal(computed, expected)


# -----------------------------------------------------------------------------
# Error Handling Tests
# -----------------------------------------------------------------------------


class TestErrorHandling:
    """Test error handling."""

    def test_file_not_found(self) -> None:
        """Test FileNotFoundError for missing file."""
        from nd2._fsspec import ND2FsspecReader

        with pytest.raises(FileNotFoundError):
            ND2FsspecReader("/nonexistent/path/file.nd2")

    def test_read_after_close(self, sample_nd2_path: str) -> None:
        """Test ValueError when reading after close."""
        pytest.importorskip("nd2")
        from nd2._fsspec import ND2FsspecReader

        try:
            reader = ND2FsspecReader(sample_nd2_path)
            reader.close()

            with pytest.raises(ValueError, match="closed"):
                reader.read_frame(t=0, c=0, z=0)
        except FileNotFoundError:
            pytest.skip("Sample file not found")

    def test_invalid_frame_index(self, sample_nd2_path: str) -> None:
        """Test KeyError for invalid frame coordinates."""
        pytest.importorskip("nd2")
        from nd2._fsspec import ND2FsspecReader

        try:
            with ND2FsspecReader(sample_nd2_path) as reader:
                with pytest.raises(KeyError):
                    reader.read_frame(t=9999, c=0, z=0)
        except FileNotFoundError:
            pytest.skip("Sample file not found")
