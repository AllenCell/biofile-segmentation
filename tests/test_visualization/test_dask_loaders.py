"""
Tests for Dask lazy loading functionality.

Validates TIFF metadata extraction, timepoint parsing, and file alignment logic.
"""

import logging
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import tifffile

# Skip all tests in this module if dask is not available
dask = pytest.importorskip("dask", reason="dask not installed")

from bfs2.visualization.dask_loaders import (
    extract_timepoint,
    get_tiff_metadata,
    validate_file_alignment,
)


@pytest.mark.unit
class TestTimepointExtraction:
    """Test timepoint extraction from filenames."""

    def test_extract_timepoint_standard(self):
        """Test extraction from standard filename format."""
        assert extract_timepoint("data_T042.tif") == 42
        assert extract_timepoint("pos1_C2_T001.tif") == 1
        assert extract_timepoint("plate_T123_tracked.tif") == 123

    def test_extract_timepoint_case_insensitive(self):
        """Test case-insensitive matching."""
        assert extract_timepoint("data_t042.tif") == 42
        assert extract_timepoint("DATA_T042.TIF") == 42

    def test_extract_timepoint_no_pattern(self):
        """Test fallback when no timepoint pattern found."""
        assert extract_timepoint("no_timepoint.tif") == 0
        assert extract_timepoint("random_file.txt") == 0

    def test_extract_timepoint_full_path(self):
        """Test extraction from full file paths."""
        path = "/data/experiment/pos1_T025.tif"
        assert extract_timepoint(path) == 25


@pytest.mark.unit
class TestTiffMetadata:
    """Test TIFF metadata extraction."""

    def test_get_metadata_3d_stack(self):
        """Test metadata from 3D TIFF stack."""
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            # Create 3D test stack
            data = np.random.randint(0, 1000, (10, 100, 120), dtype=np.uint16)
            tifffile.imwrite(tmp.name, data)
            tmp_path = tmp.name

        try:
            shape, dtype = get_tiff_metadata(tmp_path)
            assert shape == (10, 100, 120)
            assert dtype == np.uint16
        finally:
            os.unlink(tmp_path)

    def test_get_metadata_2d_image(self):
        """Test metadata from 2D TIFF image."""
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            # Create 2D test image
            data = np.random.randint(0, 1000, (100, 120), dtype=np.uint16)
            tifffile.imwrite(tmp.name, data)
            tmp_path = tmp.name

        try:
            shape, dtype = get_tiff_metadata(tmp_path)
            assert shape == (100, 120)
            assert dtype == np.uint16
        finally:
            os.unlink(tmp_path)

    def test_get_metadata_raises_on_missing_file(self):
        """N26: an unreadable file must raise, not invent (101, 1400, 1640)."""
        with pytest.raises(OSError, match="Could not read TIFF header"):
            get_tiff_metadata("/nonexistent/file.tif")

    def test_get_metadata_raises_on_corrupt_tiff(self, tmp_path):
        """N26: a truncated/garbage TIFF must raise rather than return a guess."""
        bad = tmp_path / "corrupt_T001.tif"
        bad.write_bytes(b"not a tiff at all")
        with pytest.raises(OSError, match="Could not read TIFF header"):
            get_tiff_metadata(str(bad))


@pytest.mark.unit
class TestFileAlignment:
    """Test alignment of raw and mask files."""

    def test_validate_alignment_perfect(self):
        """Test alignment with perfect timepoint match."""
        raw_files = [
            "pos1_T001.tif",
            "pos1_T002.tif",
            "pos1_T003.tif",
        ]
        mask_files = [
            "pos1_T001_tracked.tif",
            "pos1_T002_tracked.tif",
            "pos1_T003_tracked.tif",
        ]

        aligned_raw, aligned_masks = validate_file_alignment(raw_files, mask_files)

        assert len(aligned_raw) == 3
        assert len(aligned_masks) == 3
        assert aligned_raw == raw_files
        assert aligned_masks == mask_files

    def test_validate_alignment_partial(self):
        """Test alignment with partial timepoint overlap."""
        raw_files = [
            "pos1_T001.tif",
            "pos1_T002.tif",
            "pos1_T003.tif",
            "pos1_T004.tif",
        ]
        mask_files = [
            "pos1_T001_tracked.tif",
            "pos1_T003_tracked.tif",  # T002 missing
        ]

        aligned_raw, aligned_masks = validate_file_alignment(raw_files, mask_files)

        # Should only include T001 and T003
        assert len(aligned_raw) == 2
        assert len(aligned_masks) == 2
        assert "T001" in aligned_raw[0]
        assert "T003" in aligned_raw[1]

    def test_validate_alignment_no_overlap(self):
        """Test alignment with no common timepoints."""
        raw_files = ["pos1_T001.tif", "pos1_T002.tif"]
        mask_files = ["pos1_T010_tracked.tif", "pos1_T020_tracked.tif"]

        with pytest.raises(ValueError, match="No common timepoints"):
            validate_file_alignment(raw_files, mask_files)

    def test_validate_alignment_empty_lists(self):
        """Test alignment with empty file lists."""
        raw_files = ["pos1_T001.tif"]
        mask_files = []

        # Empty list causes min/max to fail on empty sequence
        with pytest.raises(ValueError):
            validate_file_alignment(raw_files, mask_files)


@pytest.mark.unit
class TestLazyStackCreation:
    """Test Dask lazy stack creation.

    Note: Full integration tests require actual TIFF files and are memory-intensive.
    These tests focus on the logic and error handling.
    """

    def test_create_lazy_stack_empty_list(self):
        """Test that empty file list returns None."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        result = create_lazy_stack([])
        assert result is None

    def test_create_lazy_stack_metadata_extraction(self):
        """Test that metadata is extracted before creating stack."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        # Create temporary test file
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            data = np.random.randint(0, 1000, (5, 50, 60), dtype=np.uint16)
            tifffile.imwrite(tmp.name, data)
            tmp_path = tmp.name

        try:
            # Test that it can at least start creating the stack
            # (actual computation would require compute() call)
            result = create_lazy_stack([tmp_path])
            assert result is not None
            assert hasattr(result, "shape")
            assert hasattr(result, "dtype")
            # Should be (T=1, Z=5, Y=50, X=60)
            assert result.shape[0] == 1  # One timepoint
            assert result.shape[1] == 5  # Z dimension
        finally:
            os.unlink(tmp_path)


@pytest.mark.unit
class TestUnusualShapeWarning:
    """Test that the unusual-shape warning is throttled to once per shape (F78)."""

    def setup_method(self):
        """Reset the module-level warned-shapes set before each test."""
        import bfs2.visualization.dask_loaders as dl

        dl._warned_unusual_shapes.clear()

    def test_warn_unusual_shape_once_first_call_warns(self, capsys):
        """Test that the first call for a shape emits the warning."""
        from bfs2.visualization.dask_loaders import _warn_unusual_shape_once

        emitted = _warn_unusual_shape_once((500, 100, 100))

        assert emitted is True
        captured = capsys.readouterr()
        assert "unusual shape" in captured.out
        assert "(500, 100, 100)" in captured.out

    def test_warn_unusual_shape_once_repeat_suppressed(self, capsys):
        """Test that two reads of the same shape warn only once."""
        from bfs2.visualization.dask_loaders import _warn_unusual_shape_once

        first = _warn_unusual_shape_once((500, 100, 100))
        capsys.readouterr()  # drop first warning output
        second = _warn_unusual_shape_once((500, 100, 100))

        assert first is True
        assert second is False
        captured = capsys.readouterr()
        assert captured.out == ""  # no second warning

    def test_warn_unusual_shape_once_distinct_shapes_each_warn(self, capsys):
        """Test that distinct shapes each get their own single warning."""
        from bfs2.visualization.dask_loaders import _warn_unusual_shape_once

        first = _warn_unusual_shape_once((500, 100, 100))
        second = _warn_unusual_shape_once((600, 100, 100))

        assert first is True
        assert second is True
        captured = capsys.readouterr()
        assert captured.out.count("unusual shape") == 2


def _write_volume(path: Path, shape: tuple, fill: int, dtype=np.uint16) -> str:
    """Write a constant-valued TIFF volume and return its path as a string."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.full(shape, fill, dtype=dtype))
    return str(path)


@pytest.mark.unit
class TestLazyStackShapeValidation:
    """N25: every timepoint's header is read, so a ragged series is rejected.

    ``da.from_delayed(shape=...)`` is a *declaration*: Dask never checks it
    against what the delayed function returns. Declaring ``files[0]``'s shape
    for every chunk meant a series with one odd timepoint silently returned the
    wrong data per-timepoint and plausible-looking aggregates, and only failed
    on a full ``compute()``.
    """

    def test_uniform_series_still_stacks_and_computes(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = [_write_volume(tmp_path / f"vol_T{i:03d}.tif", (3, 4, 4), i) for i in (1, 2, 3)]
        stack = create_lazy_stack(files)
        assert stack is not None
        assert stack.shape == (3, 3, 4, 4)
        computed = stack.compute()
        assert computed.shape == (3, 3, 4, 4)
        assert [int(computed[i].max()) for i in range(3)] == [1, 2, 3]

    def test_ragged_z_depth_is_rejected(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = [_write_volume(tmp_path / f"vol_T{i:03d}.tif", (z, 4, 4), i) for i, z in enumerate((3, 5, 3), start=1)]
        assert create_lazy_stack(files) is None

    def test_ragged_yx_is_rejected(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = [
            _write_volume(tmp_path / "vol_T001.tif", (2, 4, 4), 1),
            _write_volume(tmp_path / "vol_T002.tif", (2, 4, 8), 2),
        ]
        assert create_lazy_stack(files) is None

    def test_2d_and_singleton_z_are_compatible(self, tmp_path):
        """(Y, X) normalises to (1, Y, X), so mixing it with a Z=1 volume is fine."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = [
            _write_volume(tmp_path / "vol_T001.tif", (4, 4), 1),
            _write_volume(tmp_path / "vol_T002.tif", (1, 4, 4), 2),
        ]
        stack = create_lazy_stack(files)
        assert stack is not None
        assert stack.shape == (2, 1, 4, 4)
        assert [int(v.max()) for v in stack.compute()] == [1, 2]

    def test_dtype_is_promoted_across_files_not_taken_from_the_first(self, tmp_path):
        """A uint8 first file used to declare uint8 for a uint16 timepoint,
        silently truncating its values on materialisation."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = [
            _write_volume(tmp_path / "vol_T001.tif", (2, 4, 4), 5, dtype=np.uint8),
            _write_volume(tmp_path / "vol_T002.tif", (2, 4, 4), 4000, dtype=np.uint16),
        ]
        stack = create_lazy_stack(files)
        assert stack is not None
        assert stack.dtype == np.uint16
        assert int(stack.compute()[1].max()) == 4000

    def test_unreadable_file_returns_none_instead_of_a_fabricated_stack(self, tmp_path):
        """N26 through the caller: no shape is invented for a broken file."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        good = _write_volume(tmp_path / "vol_T001.tif", (2, 4, 4), 1)
        bad = tmp_path / "vol_T002.tif"
        bad.write_bytes(b"truncated")
        assert create_lazy_stack([good, str(bad)]) is None

    def test_create_lazy_array_returns_none_for_unreadable_file(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_array

        bad = tmp_path / "broken.tif"
        bad.write_bytes(b"truncated")
        assert create_lazy_array(str(bad)) is None

    def test_header_shape_that_is_neither_2d_nor_3d_is_rejected(self, tmp_path, monkeypatch):
        """A page whose header shape has 4+ axes (e.g. a volumetric RGB page)
        cannot be stacked into (T, Z, Y, X); it must be rejected, not declared."""
        from bfs2.visualization import dask_loaders as dl

        files = [_write_volume(tmp_path / f"vol_T{i:03d}.tif", (2, 4, 4), i) for i in (1, 2)]
        monkeypatch.setattr(dl, "get_tiff_metadata", lambda p: ((2, 4, 4, 3), np.uint8))
        assert dl.create_lazy_stack(files) is None


@pytest.mark.unit
class TestTimepointAlignedStack:
    """N27: derived series (plugin overlays, additional masks) are indexed by
    their ``_T<n>`` token, so a timepoint the writer skipped leaves a hole
    rather than shifting every later timepoint one place earlier."""

    def _series(self, tmp_path, timepoints):
        return [_write_volume(tmp_path / f"ov_T{t:03d}.tif", (2, 4, 4), t) for t in timepoints]

    def test_missing_timepoint_becomes_a_zero_volume(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (1, 2, 4, 5))  # writer skipped T003
        stack = create_lazy_stack(files, align_timepoints=True)
        assert stack is not None
        assert stack.shape[0] == 5
        values = [int(np.asarray(stack[i]).max()) for i in range(5)]
        assert values == [1, 2, 0, 4, 5]

    def test_positional_stacking_is_still_the_default(self, tmp_path):
        """The primary napari path aligns raw/mask itself; leave it unchanged."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (1, 2, 4, 5))
        stack = create_lazy_stack(files)
        assert stack is not None
        assert stack.shape[0] == 4
        assert int(np.asarray(stack[2]).max()) == 4  # T004 sitting at index 2

    def test_complete_series_is_unchanged_by_alignment(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (1, 2, 3))
        stack = create_lazy_stack(files, align_timepoints=True)
        assert stack is not None
        assert stack.shape[0] == 3
        assert [int(np.asarray(stack[i]).max()) for i in range(3)] == [1, 2, 3]

    def test_series_anchors_on_its_own_first_timepoint(self, tmp_path):
        """A series starting at T005 is not padded with five leading blanks."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (5, 6, 8))
        stack = create_lazy_stack(files, align_timepoints=True)
        assert stack is not None
        assert stack.shape[0] == 4
        assert [int(np.asarray(stack[i]).max()) for i in range(4)] == [5, 6, 0, 8]

    def test_multiple_gaps_all_filled(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (1, 3, 6))
        stack = create_lazy_stack(files, align_timepoints=True)
        assert stack is not None
        assert [int(np.asarray(stack[i]).max()) for i in range(6)] == [1, 0, 3, 0, 0, 6]

    def test_unsorted_input_is_ordered_by_timepoint(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (1, 2, 3))
        stack = create_lazy_stack([files[2], files[0], files[1]], align_timepoints=True)
        assert stack is not None
        assert [int(np.asarray(stack[i]).max()) for i in range(3)] == [1, 2, 3]

    def test_files_without_a_timepoint_token_stack_positionally(self, tmp_path):
        """No ``_T<n>`` token (or duplicates) -> cannot align; keep file order."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = [
            _write_volume(tmp_path / "cc_labels.tif", (2, 4, 4), 7),
            _write_volume(tmp_path / "classification.tif", (2, 4, 4), 9),
        ]
        stack = create_lazy_stack(files, align_timepoints=True)
        assert stack is not None
        assert stack.shape[0] == 2
        assert [int(np.asarray(stack[i]).max()) for i in range(2)] == [7, 9]

    def test_duplicate_timepoints_stack_positionally(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = [
            _write_volume(tmp_path / "a_T001.tif", (2, 4, 4), 1),
            _write_volume(tmp_path / "b_T001.tif", (2, 4, 4), 2),
        ]
        stack = create_lazy_stack(files, align_timepoints=True)
        assert stack is not None
        assert stack.shape[0] == 2

    def test_absurd_timepoint_span_falls_back_to_positional(self, tmp_path, caplog):
        """A date-stamped name parses as timepoint 20260804; expanding to that
        many slots would hang the stack, so fall back to positional order.

        The fallback warning must name the span as a possible cause -- the user
        otherwise sees the span warning followed by a second warning claiming
        the files have no token or a duplicate one, neither of which is true.
        """
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = [
            _write_volume(tmp_path / "ov_T001.tif", (2, 4, 4), 1),
            _write_volume(tmp_path / "ov_T20260804.tif", (2, 4, 4), 2),
        ]
        with caplog.at_level(logging.WARNING, logger="bfs2.visualization.dask_loaders"):
            stack = create_lazy_stack(files, align_timepoints=True)
        assert stack is not None
        assert stack.shape[0] == 2
        fallback = [m for m in caplog.messages if m.startswith("Cannot align")]
        assert len(fallback) == 1
        assert "span far more timepoints than there are files" in fallback[0]

    def test_sparse_but_plausible_series_is_still_aligned(self, tmp_path):
        """Every 3rd timepoint written: sparse, but within the sanity bound."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (1, 4, 7))
        stack = create_lazy_stack(files, align_timepoints=True)
        assert stack is not None
        assert stack.shape[0] == 7
        assert [int(np.asarray(stack[i]).max()) for i in range(7)] == [1, 0, 0, 4, 0, 0, 7]

    def test_gap_fill_is_lazy_not_materialised(self, tmp_path):
        """The zero slots must not turn the stack into a concrete array."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (1, 3))
        stack = create_lazy_stack(files, align_timepoints=True)
        assert stack is not None
        assert isinstance(stack, dask.array.Array)
        assert stack.chunksize == (1, 2, 4, 4)

    def test_one_untokenized_file_forces_positional_stacking(self, tmp_path):
        """``extract_timepoint`` returns 0 both for ``_T000`` and for "no token",
        so a stray ``projection.tif`` beside a ``_T001..`` series would claim
        slot 0 and push every real timepoint one index later. Alignment must be
        refused outright when any file lacks a token."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (1, 2, 3))
        stray = _write_volume(tmp_path / "projection.tif", (2, 4, 4), 99)
        stack = create_lazy_stack(sorted([*files, stray]), align_timepoints=True)
        assert stack is not None
        assert stack.shape[0] == 4
        # Positional order (file-sorted), NOT [99, 1, 2, 3] with T001 at index 1.
        assert [int(np.asarray(stack[i]).max()) for i in range(4)] == [1, 2, 3, 99]

    def test_genuine_t000_is_still_aligned(self, tmp_path):
        """The token check must not reject a real ``_T000`` (which also parses
        as 0) -- only a file with no token at all."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = [
            _write_volume(tmp_path / "ov_T000.tif", (2, 4, 4), 7),
            _write_volume(tmp_path / "ov_T002.tif", (2, 4, 4), 9),
        ]
        stack = create_lazy_stack(files, align_timepoints=True)
        assert stack is not None
        assert stack.shape[0] == 3  # positional stacking would give 2
        assert [int(np.asarray(stack[i]).max()) for i in range(3)] == [7, 0, 9]


@pytest.mark.unit
class TestOriginTimepointAlignment:
    """N27: a derived series whose *leading* timepoints failed must be padded up
    to the primary series' origin, not anchored on its own first surviving file.

    Anchoring on itself puts the derived T002 at stack index 0 while the primary
    image stack shows T001 there -- the whole overlay reads one timepoint early.
    """

    def _series(self, tmp_path, timepoints):
        return [_write_volume(tmp_path / f"ov_T{t:03d}.tif", (2, 4, 4), t) for t in timepoints]

    def test_leading_gap_is_zero_filled_up_to_the_primary_origin(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (2, 3, 4))  # writer failed on T001
        stack = create_lazy_stack(files, align_timepoints=True, origin_timepoint=1)
        assert stack is not None
        assert stack.shape[0] == 4
        assert [int(np.asarray(stack[i]).max()) for i in range(4)] == [0, 2, 3, 4]

    def test_leading_and_interior_gaps_are_both_filled(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (3, 5))
        stack = create_lazy_stack(files, align_timepoints=True, origin_timepoint=1)
        assert stack is not None
        assert [int(np.asarray(stack[i]).max()) for i in range(5)] == [0, 0, 3, 0, 5]

    def test_multiple_leading_timepoints_are_padded(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (4, 5))
        stack = create_lazy_stack(files, align_timepoints=True, origin_timepoint=1)
        assert stack is not None
        assert [int(np.asarray(stack[i]).max()) for i in range(5)] == [0, 0, 0, 4, 5]

    def test_origin_equal_to_the_series_start_changes_nothing(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (2, 3, 4))
        stack = create_lazy_stack(files, align_timepoints=True, origin_timepoint=2)
        assert stack is not None
        assert stack.shape[0] == 3
        assert [int(np.asarray(stack[i]).max()) for i in range(3)] == [2, 3, 4]

    def test_origin_after_the_series_start_is_ignored_and_warned(self, tmp_path, caplog):
        """A derived series that starts *before* the primary origin cannot be
        given negative indices; keep its own anchor and say so."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (2, 3))
        with caplog.at_level(logging.WARNING, logger="bfs2.visualization.dask_loaders"):
            stack = create_lazy_stack(files, align_timepoints=True, origin_timepoint=5)
        assert stack is not None
        assert stack.shape[0] == 2
        assert [int(np.asarray(stack[i]).max()) for i in range(2)] == [2, 3]
        assert "before the primary series origin" in caplog.text

    def test_origin_is_ignored_when_alignment_is_off(self, tmp_path):
        """``origin_timepoint`` is meaningless for the positional primary path."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (2, 3))
        stack = create_lazy_stack(files, align_timepoints=False, origin_timepoint=1)
        assert stack is not None
        assert stack.shape[0] == 2
        assert [int(np.asarray(stack[i]).max()) for i in range(2)] == [2, 3]

    def test_absurd_distance_from_the_origin_falls_back_to_positional(self, tmp_path):
        """The span sanity bound must be applied against the *widened* origin."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (900, 902))
        # Anchored on itself this is a 3-slot series; widened to T001 it would
        # be 902 slots, which is not a sparse series but a bad origin.
        assert create_lazy_stack(files, align_timepoints=True).shape[0] == 3
        stack = create_lazy_stack(files, align_timepoints=True, origin_timepoint=1)
        assert stack is not None
        assert stack.shape[0] == 2
        assert [int(np.asarray(stack[i]).max()) for i in range(2)] == [900, 902]

    def test_no_origin_keeps_the_series_anchored_on_itself(self, tmp_path):
        from bfs2.visualization.dask_loaders import create_lazy_stack

        files = self._series(tmp_path, (2, 3, 4))
        stack = create_lazy_stack(files, align_timepoints=True)
        assert stack is not None
        assert stack.shape[0] == 3
        assert [int(np.asarray(stack[i]).max()) for i in range(3)] == [2, 3, 4]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
