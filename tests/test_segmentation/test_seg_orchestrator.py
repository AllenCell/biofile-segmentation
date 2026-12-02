"""
Tests for segmentation orchestrator module.

These tests validate mask harmonization functions.
"""

from pathlib import Path

import numpy as np
import pytest

from bfs2.segmentation.orchestrator import (
    ModelDependencyError,
    _assert_builtin_model_available,
    _assert_loaded_model_matches,
    _model_or_builtin,
    _resolve_model_path,
    _resolve_optional_positive_float,
    harmonize_nuclei_cell_masks_fast,
)


@pytest.mark.unit
class TestModelOrBuiltinFallback:
    """Issue #238: empty seg model falls back to built-in cpsam, not a raise."""

    def test_model_or_builtin_empty_resolves_to_cpsam(self):
        """Empty model string falls back to the built-in 'cpsam'."""
        assert _model_or_builtin("", "nuc") == "cpsam"
        assert _model_or_builtin("", "cyto") == "cpsam"

    def test_model_or_builtin_keeps_explicit_value(self):
        """A user-supplied model path/name is returned unchanged."""
        assert _model_or_builtin("/models/custom_nuclei.pt", "nuc") == ("/models/custom_nuclei.pt")
        assert _model_or_builtin("nuclei", "cyto") == "nuclei"

    def test_cpsam_fallback_is_treated_as_builtin_by_resolver(self):
        """The fallback value resolves as a built-in (not a custom path)."""
        resolved, is_custom = _resolve_model_path(_model_or_builtin("", "nuc"))
        assert resolved == "cpsam"
        assert is_custom is False


@pytest.mark.unit
def test_load_volume_forces_tifffile_reader(tmp_path):
    """steps.load_volume passes the tifffile reader for .tif to skip bioio probing."""
    pytest.importorskip("bioio")

    from unittest.mock import patch

    from bfs2.segmentation import steps

    path = tmp_path / "sample_S0_C0_T0001.tif"
    path.write_bytes(b"stub")  # not read: BioImage is stubbed below

    captured: dict = {}

    class _FakeBioImage:
        def __init__(self, _path, reader=None):
            captured["reader"] = reader

        class _Dims:
            C = 1

        dims = _Dims()
        channel_names = ["c0"]
        physical_pixel_sizes = None

        def get_image_data(self, _order):
            return np.zeros((2, 4, 4), dtype=np.uint16)

    with patch("bioio.BioImage", _FakeBioImage):
        result = steps.load_volume(path, channel_index=0)

    import bioio_tifffile

    assert captured["reader"] is bioio_tifffile.Reader
    assert result.data.shape == (2, 4, 4)


@pytest.mark.unit
class TestPhysicalMetadataResolution:
    """Tests for resolving physical-size metadata aliases."""

    def test_prefers_primary_voxel_key(self):
        value, source = _resolve_optional_positive_float(
            {"voxel_xy_um": "0.5416666667", "pixel_size_xy": "0.9"},
            "voxel_xy_um",
            "pixel_size_xy",
            "voxel_size_xy_um",
        )

        assert value == pytest.approx(0.5416666667)
        assert source == "voxel_xy_um"

    def test_falls_back_to_legacy_aliases(self):
        value, source = _resolve_optional_positive_float(
            {"voxel_size_xy_um": "0.163"},
            "voxel_xy_um",
            "pixel_size_xy",
            "voxel_size_xy_um",
        )

        assert value == pytest.approx(0.163)
        assert source == "voxel_size_xy_um"


@pytest.mark.unit
class TestNucleiByCell:
    """Tests for nuclei_by_cell and nuclei_by_cell_expand relabel modes."""

    def test_nuclei_by_cell_expand_assigns_to_primary_cell(self):
        """Test that nuclei are assigned to primary cell (max overlap), not all overlapping cells.

        This tests the fix for the bug where nuclei spanning multiple cells were
        assigned to every overlapping cell, with the last processed cell "winning".

        Scenario:
        - Nucleus 1: 900 voxels in Cell 1, 100 voxels in Cell 2
        - Expected: Nucleus assigned to Cell 1 (primary), Cell 1 expands to cover all 1000 voxels
        - Bug behavior: Cell 2 would steal the entire nucleus
        """
        # Create a simple 3D volume (10x10x10)
        nuclei_masks = np.zeros((10, 10, 10), dtype=np.int32)
        cyto_masks = np.zeros((10, 10, 10), dtype=np.int32)

        # Cell 1: occupies z=0-8, y=0-9, x=0-9 (900 voxels)
        cyto_masks[0:9, :, :] = 1

        # Cell 2: occupies z=9, y=0-9, x=0-9 (100 voxels)
        cyto_masks[9, :, :] = 2

        # Nucleus 1: spans both cells - 900 voxels in Cell 1, 100 voxels in Cell 2
        nuclei_masks[:, :, :] = 1  # All 1000 voxels

        # Run harmonization with nuclei_by_cell_expand mode
        result_nuclei, result_cyto = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="nuclei_by_cell_expand",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=False,  # Keep original IDs for easier verification
            use_gpu=False,
        )

        # Verify: ALL nucleus voxels should be assigned to Cell 1 (the primary cell)
        # The nucleus should NOT be assigned to Cell 2
        nucleus_label = result_nuclei[0, 0, 0]  # Get the label in Cell 1's region
        assert nucleus_label == 1, f"Nucleus should be labeled as Cell 1, got {nucleus_label}"

        # Verify ALL nucleus voxels have the same label (Cell 1)
        assert np.all(result_nuclei[nuclei_masks == 1] == 1), "All nucleus voxels should be assigned to Cell 1"

        # Verify Cell 1 expanded to cover nucleus voxels that were in Cell 2's territory
        # The voxels at z=9 should now belong to Cell 1
        assert np.all(result_cyto[9, :, :] == 1), "Cell 1 should expand to cover nucleus voxels in Cell 2's territory"

    def test_nuclei_by_cell_expand_tiebreaker_uses_lower_cell_id(self):
        """Test that equal overlaps use lower cell ID as tiebreaker."""
        nuclei_masks = np.zeros((10, 10, 10), dtype=np.int32)
        cyto_masks = np.zeros((10, 10, 10), dtype=np.int32)

        # Cell 1: left half (500 voxels)
        cyto_masks[:, :, 0:5] = 1

        # Cell 2: right half (500 voxels)
        cyto_masks[:, :, 5:10] = 2

        # Nucleus 1: spans both cells equally (500 voxels each)
        nuclei_masks[:, :, :] = 1

        result_nuclei, result_cyto = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="nuclei_by_cell_expand",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )

        # With equal overlap, lower cell ID (1) should win
        assert np.all(result_nuclei[nuclei_masks == 1] == 1), (
            "With equal overlap, nucleus should be assigned to lower cell ID (1)"
        )

    def test_nuclei_by_cell_expand_multiple_nuclei_different_primary_cells(self):
        """Test that multiple nuclei are correctly assigned to their respective primary cells."""
        nuclei_masks = np.zeros((10, 20, 10), dtype=np.int32)
        cyto_masks = np.zeros((10, 20, 10), dtype=np.int32)

        # Cell 1: y=0-9
        cyto_masks[:, 0:10, :] = 1

        # Cell 2: y=10-19
        cyto_masks[:, 10:20, :] = 2

        # Nucleus 1: mostly in Cell 1 (80%), some in Cell 2 (20%)
        nuclei_masks[:, 0:8, :] = 1  # 800 voxels in Cell 1
        nuclei_masks[:, 8:10, :] = 1  # 200 voxels, but these are still in Cell 1

        # Nucleus 2: mostly in Cell 2 (70%), some in Cell 1 (30%)
        nuclei_masks[:, 13:20, :] = 2  # 700 voxels in Cell 2
        nuclei_masks[:, 10:13, :] = 2  # 300 voxels in Cell 2

        result_nuclei, result_cyto = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="nuclei_by_cell_expand",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )

        # Nucleus 1 should be assigned to Cell 1
        assert result_nuclei[0, 0, 0] == 1, "Nucleus 1 should be assigned to Cell 1"

        # Nucleus 2 should be assigned to Cell 2
        assert result_nuclei[0, 15, 0] == 2, "Nucleus 2 should be assigned to Cell 2"

    def test_nuclei_by_cell_merges_fragments_in_same_primary_cell(self):
        """Test that multiple nucleus fragments in the same primary cell get merged."""
        nuclei_masks = np.zeros((10, 10, 10), dtype=np.int32)
        cyto_masks = np.zeros((10, 10, 10), dtype=np.int32)

        # Single cell covering entire volume
        cyto_masks[:, :, :] = 1

        # Two separate nucleus fragments, both in Cell 1
        nuclei_masks[0:3, :, :] = 1  # Fragment 1
        nuclei_masks[7:10, :, :] = 2  # Fragment 2

        result_nuclei, result_cyto = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="nuclei_by_cell_expand",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )

        # Both fragments should be merged and assigned to Cell 1
        fragment1_label = result_nuclei[1, 0, 0]
        fragment2_label = result_nuclei[8, 0, 0]

        assert fragment1_label == 1, "Fragment 1 should be assigned to Cell 1"
        assert fragment2_label == 1, "Fragment 2 should be assigned to Cell 1"

    def test_cell_by_nuclei_assigns_shared_cyto_to_best_nucleus(self):
        """S2: when two nuclei pick the same best cytoplasm, that cyto must be
        assigned to the nucleus it overlaps MOST (highest IoU), not whichever
        nucleus happens to be processed last.

        Scenario (single cytoplasm C1):
        - C1 covers x in [0:8] (size 320).
        - Nucleus 1 (id=1): x in [0:6] -> fully inside C1, overlap 240, IoU 0.75.
        - Nucleus 2 (id=2): x in [6:10] -> overlap with C1 only x[6:8] = 80, IoU 0.2.
        Both nuclei's single best cyto is C1. Correct reverse mapping assigns
        C1 -> Nucleus 1. The old last-writer-wins logic processed nuclei in
        ascending id order and wrote C1 -> Nucleus 2 (wrong).
        """
        nuclei_masks = np.zeros((4, 10, 10), dtype=np.int32)
        cyto_masks = np.zeros((4, 10, 10), dtype=np.int32)

        # Cytoplasm C1: x in [0:8]
        cyto_masks[:, :, 0:8] = 1

        # Nucleus 1: x in [0:6] (240 voxels, all inside C1)
        nuclei_masks[:, :, 0:6] = 1
        # Nucleus 2: x in [6:10] (160 voxels; 80 inside C1, 80 in background)
        nuclei_masks[:, :, 6:10] = 2

        result_nuclei, result_cyto = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="cell_by_nuclei",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )

        # C1's voxels should all be relabeled to Nucleus 1 (max-IoU nucleus).
        c1_region = cyto_masks == 1
        assert np.all(result_cyto[c1_region] == 1), (
            "Shared cytoplasm must be assigned to the nucleus with the highest "
            f"IoU (Nucleus 1), got labels {np.unique(result_cyto[c1_region])}"
        )
        # Nucleus 2 must NOT capture the shared cytoplasm.
        assert not np.any(result_cyto[c1_region] == 2), (
            "Nucleus 2 must not win the shared cytoplasm (last-writer-wins bug)"
        )

    def test_nuclei_by_cell_max_overlap_wins_not_last_writer(self):
        """Regression: a nucleus straddling two cells is assigned to its MAX-overlap
        cell, not whichever cell is iterated last.

        Scenario (the real-data failure shape): nucleus 1 has 900 voxels in Cell 1
        and a 1-voxel sliver in Cell 2. The old last-writer-wins LUT could assign the
        nucleus to Cell 2 and then clip ``cyto == candidate``, deleting the 900-voxel
        body and leaving a single voxel. The fix assigns it to Cell 1 (max overlap).
        """
        nuclei_masks = np.zeros((10, 10, 10), dtype=np.int32)
        cyto_masks = np.zeros((10, 10, 10), dtype=np.int32)

        cyto_masks[0:9, :, :] = 1  # Cell 1: 900 voxels
        cyto_masks[9, :, :] = 2  # Cell 2: 100 voxels

        nuclei_masks[0:9, :, :] = 1  # 900 voxels in Cell 1
        nuclei_masks[9, 0, 0] = 1  # 1-voxel sliver in Cell 2

        result_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="nuclei_by_cell",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )

        # The whole nucleus is relabeled to its max-overlap cell (1), never Cell 2.
        assert np.all(result_nuclei[nuclei_masks == 1] == 1), "Nucleus must be assigned to its max-overlap cell (1)"
        assert not np.any(result_nuclei == 2), "Sliver overlap must not steal the nucleus (last-writer-wins bug)"

    def test_nuclei_by_cell_boundary_none_loses_no_voxels(self):
        """With boundary_mode='none' the nucleus keeps every voxel (no shaving).

        The nucleus extends past its cell into background; 'none' means no boundary
        adjustment, so all voxels survive (relabeled to the cell ID).
        """
        nuclei_masks = np.zeros((10, 10, 10), dtype=np.int32)
        cyto_masks = np.zeros((10, 10, 10), dtype=np.int32)

        cyto_masks[0:5, :, :] = 1  # Cell 1 covers z=0-4 only
        nuclei_masks[0:8, :, :] = 1  # Nucleus extends to z=0-7 (z=5-7 outside any cell)

        n_voxels_in = int((nuclei_masks > 0).sum())

        result_nuclei, result_cyto = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="nuclei_by_cell",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )

        assert int((result_nuclei > 0).sum()) == n_voxels_in, "boundary_mode='none' must not drop any nucleus voxels"
        assert np.all(result_nuclei[nuclei_masks == 1] == 1), "All nucleus voxels relabeled to Cell 1"
        # nuclei_by_cell must not touch the cytoplasm masks.
        assert np.array_equal(result_cyto, cyto_masks), "nuclei_by_cell must leave cyto masks unchanged"

    def test_nuclei_by_cell_shave_trims_voxels_outside_cell(self):
        """With boundary_mode='shave' nucleus voxels outside the assigned cell ARE
        removed — clipping is opt-in via boundary_mode, not baked into the relabel."""
        nuclei_masks = np.zeros((10, 10, 10), dtype=np.int32)
        cyto_masks = np.zeros((10, 10, 10), dtype=np.int32)

        cyto_masks[0:5, :, :] = 1  # Cell 1 covers z=0-4
        nuclei_masks[0:8, :, :] = 1  # Nucleus z=0-7; z=5-7 are outside Cell 1

        result_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="nuclei_by_cell",
            boundary_mode="shave",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )

        assert np.all(result_nuclei[0:5, :, :] == 1), "Voxels inside the cell are kept and relabeled to Cell 1"
        assert not np.any(result_nuclei[5:8, :, :]), (
            "Voxels outside the cell are shaved away under boundary_mode='shave'"
        )

    def test_nuclei_by_cell_merges_fragments_in_same_cell(self):
        """Two nucleus fragments sharing one cell are merged into that cell's ID."""
        nuclei_masks = np.zeros((10, 10, 10), dtype=np.int32)
        cyto_masks = np.zeros((10, 10, 10), dtype=np.int32)

        cyto_masks[:, :, :] = 1  # Single cell over the whole volume
        nuclei_masks[0:3, :, :] = 1  # Fragment 1
        nuclei_masks[7:10, :, :] = 2  # Fragment 2

        result_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="nuclei_by_cell",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )

        assert result_nuclei[1, 0, 0] == 1, "Fragment 1 merged into Cell 1"
        assert result_nuclei[8, 0, 0] == 1, "Fragment 2 merged into Cell 1"
        assert set(np.unique(result_nuclei)) == {0, 1}, "Both fragments collapse to a single cell label"

    def test_nuclei_by_cell_drops_nucleus_with_no_overlapping_cell(self):
        """A nucleus that overlaps no cell has no cell to merge into and maps to 0.

        This documents failure-mode (a): such nuclei are dropped (long-standing
        behavior of this mode), while nuclei that DO overlap a cell are preserved.
        """
        nuclei_masks = np.zeros((10, 10, 10), dtype=np.int32)
        cyto_masks = np.zeros((10, 10, 10), dtype=np.int32)

        cyto_masks[0:5, :, :] = 1  # Cell 1 covers z=0-4
        nuclei_masks[0:5, :, :] = 1  # Nucleus 1 inside Cell 1
        nuclei_masks[8:10, :, :] = 2  # Nucleus 2 entirely in background (no cell)

        result_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="nuclei_by_cell",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )

        assert np.all(result_nuclei[0:5, :, :] == 1), "Nucleus overlapping a cell is preserved"
        assert not np.any(result_nuclei[8:10, :, :]), "Nucleus with no overlapping cell is dropped"

    def test_nuclei_by_cell_ensure_sequential_compacts_labels(self):
        """ensure_sequential=True remaps BOTH masks to a contiguous 1..N range via
        one shared LUT, keeping matched nuclei/cyto IDs aligned."""
        nuclei_masks = np.zeros((4, 4, 9), dtype=np.int32)
        cyto_masks = np.zeros((4, 4, 9), dtype=np.int32)
        # Two cells with non-contiguous IDs (5 and 9), one nucleus in each; x=8 is
        # background so 0 stays present in the output.
        cyto_masks[:, :, 0:4] = 5
        cyto_masks[:, :, 4:8] = 9
        nuclei_masks[:, :, 0:4] = 1
        nuclei_masks[:, :, 4:8] = 2

        result_nuclei, result_cyto = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="nuclei_by_cell",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=True,
            use_gpu=False,
        )

        assert set(np.unique(result_cyto).tolist()) == {0, 1, 2}, "cyto compacted to sequential 1..N"
        assert set(np.unique(result_nuclei).tolist()) == {0, 1, 2}, "nuclei compacted to sequential 1..N"
        # The shared relabel keeps nuclei and their cell aligned.
        fg = result_nuclei > 0
        assert np.all(result_nuclei[fg] == result_cyto[fg]), "nuclei stay aligned with their cell after compaction"

    def test_nuclei_by_cell_wide_cell_id_not_truncated(self):
        """A cell ID larger than the nuclei dtype's range must not wrap in the LUT.

        nuclei_masks is uint8 (max 255) but the cell ID is 300; the LUT must be
        sized to both masks or 300 would wrap to 44 (300 % 256).
        """
        nuclei_masks = np.ones((2, 2, 4), dtype=np.uint8)
        cyto_masks = np.full((2, 2, 4), 300, dtype=np.int32)

        result_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="nuclei_by_cell",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )
        assert int(result_nuclei.max()) == 300, "cell ID 300 must survive, not wrap to 44"

    def test_nuclei_by_cell_expand_wide_cell_id_not_truncated(self):
        """Same dtype-overflow guard for the expand mode's LUT."""
        nuclei_masks = np.ones((2, 2, 4), dtype=np.uint8)
        cyto_masks = np.full((2, 2, 4), 300, dtype=np.int32)

        result_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="nuclei_by_cell_expand",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )
        assert int(result_nuclei.max()) == 300, "cell ID 300 must survive under expand, not wrap to 44"

    @pytest.mark.parametrize("dtype,max_id", [(np.uint8, 255), (np.uint16, 65535)])
    def test_cell_by_nuclei_keep_unmatched_id_above_input_dtype_max(self, dtype, max_id):
        """keep_unmatched allocates IDs ABOVE the largest nucleus ID, which the input
        dtypes need not represent (nucleus 255 + one unmatched cell = 256 in uint8).
        The LUT must be widened for the allocated ID instead of raising OverflowError.
        """
        nuclei_masks = np.array([[[max_id, 0]]], dtype=dtype)
        cyto_masks = np.array([[[1, 2]]], dtype=dtype)

        result_nuclei, result_cyto = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="cell_by_nuclei",
            boundary_mode="none",
            keep_unmatched=True,
            ensure_sequential=False,
            use_gpu=False,
        )
        # Cell 1 matches the nucleus; cell 2 is unmatched and gets max_id + 1.
        assert sorted(np.unique(result_cyto[result_cyto > 0]).tolist()) == [max_id, max_id + 1]
        assert int(result_nuclei.max()) == max_id

        seq_nuclei, seq_cyto = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="cell_by_nuclei",
            boundary_mode="none",
            keep_unmatched=True,
            ensure_sequential=True,
            use_gpu=False,
        )
        assert len(np.unique(seq_cyto[seq_cyto > 0])) == 2, "both cells must survive the sequential relabel"
        assert int(seq_nuclei.max()) == 1

    @pytest.mark.parametrize(
        "dtype,nuc_id,keep_unmatched",
        [(np.int16, 1000, False), (np.int16, 1000, True), (np.int32, 70000, True)],
    )
    def test_cell_by_nuclei_keeps_signed_dtype_when_no_id_overflows(self, dtype, nuc_id, keep_unmatched):
        """np.min_scalar_type is always UNSIGNED, so folding it into result_type
        unconditionally widens a signed mask that overflows nothing (int16 -> int32,
        int32 -> int64, doubling the array). Widen only when the ID does not fit.
        """
        nuclei_masks = np.array([[[nuc_id, 0]]], dtype=dtype)
        cyto_masks = np.array([[[1, 2]]], dtype=dtype)

        _result_nuclei, result_cyto = harmonize_nuclei_cell_masks_fast(
            nuclei_masks.copy(),
            cyto_masks.copy(),
            relabel_mode="cell_by_nuclei",
            boundary_mode="none",
            keep_unmatched=keep_unmatched,
            ensure_sequential=False,
            use_gpu=False,
        )
        assert result_cyto.dtype == dtype, f"{nuc_id} fits in {np.dtype(dtype).name}; nothing should have been widened"
        expected = [nuc_id, nuc_id + 1] if keep_unmatched else [nuc_id]
        assert sorted(np.unique(result_cyto[result_cyto > 0]).tolist()) == expected


def _volume_with_nucleus_spilling_into_neighbor_cell():
    """Build (nuclei, cyto, blob_slice): nucleus 1 fills Cell 1 and spills a blob
    into the interior of neighbor Cell 2, which is otherwise owned by nucleus 2.

    Geometry (8x8x8):
      - Cell 1: z[0:4]   Cell 2: z[4:8]  (two slabs, no background)
      - Nucleus 1: all of z[0:4] (256 voxels in Cell 1) PLUS a blob at
        z[5:7], y[2:6], x[2:6] (32 voxels) interior to Cell 2 — every 6-neighbour
        of every blob voxel has cyto == 2.
      - Nucleus 2: the rest of z[4:8] (224 voxels), so Cell 2's dominant nucleus
        is 2 (and in cell_by_nuclei Cell 2 is matched to nucleus 2, not 1).

    Nucleus 1's primary (max-overlap) cell is Cell 1 (256 > 32), and the blob is
    "outside" Cell 1 (it sits in Cell 2) — the case boundary_mode must handle.
    """
    nuc = np.zeros((8, 8, 8), dtype=np.int32)
    cyto = np.zeros((8, 8, 8), dtype=np.int32)
    cyto[0:4, :, :] = 1
    cyto[4:8, :, :] = 2
    nuc[0:4, :, :] = 1
    nuc[4:8, :, :] = 2
    blob = (slice(5, 7), slice(2, 6), slice(2, 6))
    nuc[blob] = 1
    return nuc, cyto, blob


@pytest.mark.unit
class TestHarmonizeBoundaryModes:
    """boundary_mode (shave/reassign) across all three relabel modes.

    Complements TestNucleiByCell (which covers boundary_mode='none' and the
    nuclei_by_cell shave path) so the full relabel x boundary matrix is locked in.
    """

    def test_cell_by_nuclei_shave_removes_spill(self):
        """cell_by_nuclei + shave: nucleus voxels outside their cell are removed."""
        nuc, cyto, blob = _volume_with_nucleus_spilling_into_neighbor_cell()
        result_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuc.copy(),
            cyto.copy(),
            relabel_mode="cell_by_nuclei",
            boundary_mode="shave",
            keep_unmatched=True,
            ensure_sequential=False,
            use_gpu=False,
        )
        assert not np.any(result_nuclei[blob]), "spill into neighbor cell is shaved away"
        assert np.all(result_nuclei[0:4, :, :] == 1), "in-cell nucleus body is kept"

    def test_cell_by_nuclei_reassign_donates_spill_to_neighbor(self):
        """cell_by_nuclei + reassign: spill voxels go to the neighbor cell, not removed."""
        nuc, cyto, blob = _volume_with_nucleus_spilling_into_neighbor_cell()
        none_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuc.copy(),
            cyto.copy(),
            relabel_mode="cell_by_nuclei",
            boundary_mode="none",
            keep_unmatched=True,
            ensure_sequential=False,
            use_gpu=False,
        )
        result_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuc.copy(),
            cyto.copy(),
            relabel_mode="cell_by_nuclei",
            boundary_mode="reassign",
            keep_unmatched=True,
            ensure_sequential=False,
            use_gpu=False,
        )
        assert np.all(result_nuclei[blob] == 2), "spill voxels donated to neighbor Cell 2"
        assert int((result_nuclei > 0).sum()) == int((none_nuclei > 0).sum()), "reassign preserves voxel count"

    def test_nuclei_by_cell_reassign_donates_spill_to_neighbor(self):
        """nuclei_by_cell + reassign: body -> primary cell, spill -> neighbor cell."""
        nuc, cyto, blob = _volume_with_nucleus_spilling_into_neighbor_cell()
        result_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuc.copy(),
            cyto.copy(),
            relabel_mode="nuclei_by_cell",
            boundary_mode="reassign",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )
        assert np.all(result_nuclei[0:4, :, :] == 1), "body assigned to primary Cell 1"
        assert np.all(result_nuclei[blob] == 2), "spill donated to neighbor Cell 2"
        assert int((result_nuclei > 0).sum()) == 512, "reassign loses no voxels (whole volume retained)"

    def test_nuclei_by_cell_expand_shave_is_noop(self):
        """nuclei_by_cell_expand + shave: a no-op — expand already contains the nucleus."""
        nuc, cyto, blob = _volume_with_nucleus_spilling_into_neighbor_cell()
        none_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuc.copy(),
            cyto.copy(),
            relabel_mode="nuclei_by_cell_expand",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )
        shave_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuc.copy(),
            cyto.copy(),
            relabel_mode="nuclei_by_cell_expand",
            boundary_mode="shave",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )
        assert np.array_equal(shave_nuclei, none_nuclei), "shave is a no-op after expand (no outside voxels)"
        assert np.all(shave_nuclei[blob] == 1), "spill voxels retained, labeled as primary Cell 1"

    def test_nuclei_by_cell_expand_reassign_is_noop(self):
        """nuclei_by_cell_expand + reassign: a no-op — expand already contains the nucleus."""
        nuc, cyto, _blob = _volume_with_nucleus_spilling_into_neighbor_cell()
        none_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuc.copy(),
            cyto.copy(),
            relabel_mode="nuclei_by_cell_expand",
            boundary_mode="none",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )
        reassign_nuclei, _ = harmonize_nuclei_cell_masks_fast(
            nuc.copy(),
            cyto.copy(),
            relabel_mode="nuclei_by_cell_expand",
            boundary_mode="reassign",
            keep_unmatched=False,
            ensure_sequential=False,
            use_gpu=False,
        )
        assert np.array_equal(reassign_nuclei, none_nuclei), "reassign is a no-op after expand"


# ---------------------------------------------------------------------------
# Tests for preload_segmentation_models — warmup_torch_device integration
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_cellpose_modules():
    """Inject a fake cellpose.models into sys.modules for the duration of the test."""
    import sys
    from unittest.mock import MagicMock

    fake_model_instance = MagicMock()
    fake_models = MagicMock()
    fake_models.CellposeModel.return_value = fake_model_instance
    fake_cellpose = MagicMock()
    fake_cellpose.models = fake_models

    originals = {k: sys.modules.get(k) for k in ("cellpose", "cellpose.models")}
    sys.modules["cellpose"] = fake_cellpose
    sys.modules["cellpose.models"] = fake_models
    try:
        yield fake_models
    finally:
        for k, v in originals.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _run_preload(params, devices, mock_warmup):
    from contextlib import contextmanager
    from unittest.mock import patch

    @contextmanager
    def fake_bind(dev):
        yield

    with (
        patch("bfs2.segmentation.orchestrator.warmup_torch_device", mock_warmup),
        patch("bfs2.segmentation.orchestrator.bind_gpu_device", fake_bind),
        patch("bfs2.segmentation.orchestrator.make_torch_device", return_value=None),
        patch("bfs2.segmentation.orchestrator._maybe_compile_model", side_effect=lambda m, *a, **kw: m),
    ):
        from bfs2.segmentation.orchestrator import preload_segmentation_models

        return preload_segmentation_models(params, devices=devices, use_gpu=False)


@pytest.mark.unit
class TestPreloadSegmentationModelsWarmup:
    """Verify that warmup_torch_device is called for each device during preload."""

    def _make_params(self, run_nuclei=True, run_cyto=False, use_bfloat16=False):
        return {
            "seg_run_nuclei": str(run_nuclei),
            "seg_run_cyto": str(run_cyto),
            "seg_model_nuc": "nuclei",
            "seg_model_cyto": "cpsam",
            "seg_use_bfloat16": str(use_bfloat16),
        }

    def test_preload_segmentation_models_nuclei_pool_calls_warmup(self, fake_cellpose_modules):
        """warmup_torch_device is called once per device when loading nuclei pool."""
        from unittest.mock import MagicMock

        mock_warmup = MagicMock()
        params = self._make_params(run_nuclei=True, run_cyto=False)
        _run_preload(params, devices=[], mock_warmup=mock_warmup)
        mock_warmup.assert_called_once_with(None, use_bfloat16=False)

    def test_preload_segmentation_models_cyto_pool_calls_warmup(self, fake_cellpose_modules):
        """warmup_torch_device is called once per device when loading cyto pool."""
        from unittest.mock import MagicMock

        mock_warmup = MagicMock()
        params = self._make_params(run_nuclei=False, run_cyto=True)
        _run_preload(params, devices=[], mock_warmup=mock_warmup)
        mock_warmup.assert_called_once_with(None, use_bfloat16=False)

    def test_preload_segmentation_models_both_pools_calls_warmup_twice(self, fake_cellpose_modules):
        """warmup_torch_device is called once per device for each pool."""
        from unittest.mock import MagicMock

        mock_warmup = MagicMock()
        params = self._make_params(run_nuclei=True, run_cyto=True)
        _run_preload(params, devices=[], mock_warmup=mock_warmup)
        assert mock_warmup.call_count == 2

    def test_preload_segmentation_models_bfloat16_enabled_forwards_flag_to_warmup(self, fake_cellpose_modules):
        """use_bfloat16=True is forwarded to warmup_torch_device."""
        from unittest.mock import MagicMock

        mock_warmup = MagicMock()
        params = self._make_params(run_nuclei=True, run_cyto=False, use_bfloat16=True)
        _run_preload(params, devices=[], mock_warmup=mock_warmup)
        mock_warmup.assert_called_once_with(None, use_bfloat16=True)


@pytest.mark.unit
class TestModelDependencyGuard:
    """`_assert_builtin_model_available` fails hard instead of letting Cellpose
    silently substitute cpsam_v2 for a cpdino model when dinov3 is missing."""

    @staticmethod
    def _find_spec_missing_dinov3():
        """Patch importlib.util.find_spec so only 'dinov3' resolves as absent."""
        import importlib.util
        from unittest.mock import patch

        real = importlib.util.find_spec

        def _fake(name, *a, **kw):
            if name == "dinov3":
                return None
            return real(name, *a, **kw)

        return patch("importlib.util.find_spec", side_effect=_fake)

    def test_cpdino_builtin_missing_dinov3_raises(self):
        with self._find_spec_missing_dinov3():
            with pytest.raises(ModelDependencyError) as exc:
                _assert_builtin_model_available("nuclei", "cpdino", is_custom=False)
        msg = str(exc.value)
        assert "cpdino" in msg
        assert "dinov3" in msg

    def test_cpdino_vitb_builtin_missing_dinov3_raises(self):
        with self._find_spec_missing_dinov3():
            with pytest.raises(ModelDependencyError):
                _assert_builtin_model_available("nuclei", "cpdino-vitb", is_custom=False)

    def test_cpsam_builtin_is_noop(self):
        # A non-dino built-in must never raise, even if dinov3 is absent.
        with self._find_spec_missing_dinov3():
            _assert_builtin_model_available("nuclei", "cpsam", is_custom=False)
            _assert_builtin_model_available("cell", "cpsam_v2", is_custom=False)

    def test_custom_cpdino_path_is_noop(self):
        # Custom weights paths are left to Cellpose's own file-not-found handling.
        with self._find_spec_missing_dinov3():
            _assert_builtin_model_available("nuclei", "/models/my_cpdino.pt", is_custom=True)

    def test_cpdino_with_dinov3_present_is_noop(self):
        from unittest.mock import MagicMock, patch

        with patch("importlib.util.find_spec", return_value=MagicMock()):
            _assert_builtin_model_available("nuclei", "cpdino", is_custom=False)

    def test_preload_cpdino_missing_dinov3_raises_without_constructing_model(self, fake_cellpose_modules):
        """The hard-fail happens before any CellposeModel is constructed, so no
        substitute model is downloaded or instantiated."""
        from unittest.mock import MagicMock

        params = {
            "seg_run_nuclei": "True",
            "seg_run_cyto": "False",
            "seg_model_nuc": "cpdino",
            "seg_model_cyto": "cpsam",
            "seg_use_bfloat16": "False",
        }
        with self._find_spec_missing_dinov3():
            with pytest.raises(ModelDependencyError):
                _run_preload(params, devices=[], mock_warmup=MagicMock())
        fake_cellpose_modules.CellposeModel.assert_not_called()

    @staticmethod
    def _base_params(nuc_model, cyto_model, run_nuclei, run_cyto):
        return {
            "seg_run_nuclei": str(run_nuclei),
            "seg_run_cyto": str(run_cyto),
            "seg_model_nuc": nuc_model,
            "seg_model_cyto": cyto_model,
            "seg_use_gpu": "False",
            "seg_use_bfloat16": "False",
            "seg_anisotropy_override": "True",
            "seg_anisotropy_override_value": "1.0",
        }

    def _run_segmentation_guarded(self, params, tmp_path, fake_cellpose_modules):
        """Drive run_segmentation far enough to reach the built-in model guard
        (input loading + GPU device helpers stubbed) with dinov3 absent."""
        from unittest.mock import patch

        import bfs2.segmentation.orchestrator as orch
        from bfs2.utils.xp import get_array_module

        override = tmp_path / "img_S0_C0_T0001.tif"
        override.write_bytes(b"stub")  # existence check only; _load_volume_3d is stubbed
        xp = get_array_module()  # CPU fallback (numpy) unless a GPU backend is requested
        vol = xp.zeros((2, 4, 4), dtype=xp.uint16)

        with (
            self._find_spec_missing_dinov3(),
            patch.object(orch, "_load_volume_3d", return_value=vol),
            patch.object(orch, "read_volume_shape", return_value=None),
            patch.object(orch, "set_gpu_device"),
            patch.object(orch, "make_torch_device", return_value=None),
        ):
            return orch.run_segmentation(
                raw_path=str(override),
                project_root=str(tmp_path),
                params=params,
                nuclei_input_override=str(override),
                cyto_input_override=str(override),
            )

    def test_run_segmentation_nuclei_cpdino_missing_dinov3_raises(self, tmp_path, fake_cellpose_modules):
        params = self._base_params("cpdino", "cpsam", run_nuclei=True, run_cyto=False)
        with pytest.raises(ModelDependencyError):
            self._run_segmentation_guarded(params, tmp_path, fake_cellpose_modules)
        fake_cellpose_modules.CellposeModel.assert_not_called()

    def test_run_segmentation_cyto_cpdino_missing_dinov3_raises(self, tmp_path, fake_cellpose_modules):
        params = self._base_params("cpsam", "cpdino", run_nuclei=False, run_cyto=True)
        with pytest.raises(ModelDependencyError):
            self._run_segmentation_guarded(params, tmp_path, fake_cellpose_modules)
        fake_cellpose_modules.CellposeModel.assert_not_called()

    def _run_batch_guarded(self, params, tmp_path, fake_cellpose_modules):
        """Drive run_segmentation_batch to the model-pool guard: file discovery
        stubbed to one file and a disabled preloaded scheduler so no real GPU
        setup runs, with dinov3 absent."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        import bfs2.segmentation.orchestrator as orch

        fake_files = [Path("img_S0_C0_T0001.tif")]
        scheduler = MagicMock()
        scheduler.enabled = False
        scheduler.devices = [None]

        with (
            self._find_spec_missing_dinov3(),
            patch.object(orch, "find_all_input_files", return_value=fake_files),
        ):
            return orch.run_segmentation_batch(
                raw_path=str(tmp_path),
                project_root=str(tmp_path),
                params=params,
                preloaded_scheduler=scheduler,
            )

    def test_run_segmentation_batch_nuclei_cpdino_missing_dinov3_raises(self, tmp_path, fake_cellpose_modules):
        params = self._base_params("cpdino", "cpsam", run_nuclei=True, run_cyto=False)
        with pytest.raises(ModelDependencyError):
            self._run_batch_guarded(params, tmp_path, fake_cellpose_modules)
        fake_cellpose_modules.CellposeModel.assert_not_called()

    def test_run_segmentation_batch_cyto_cpdino_missing_dinov3_raises(self, tmp_path, fake_cellpose_modules):
        params = self._base_params("cpsam", "cpdino", run_nuclei=False, run_cyto=True)
        with pytest.raises(ModelDependencyError):
            self._run_batch_guarded(params, tmp_path, fake_cellpose_modules)
        fake_cellpose_modules.CellposeModel.assert_not_called()


@pytest.mark.unit
class TestBuiltinModelIsPassedAsPretrainedModel:
    """Built-in model names must reach Cellpose as ``pretrained_model=``.

    ``CellposeModel`` ignores ``model_type=`` since v4.0.1 (logs "model_type
    argument is not used in v4.0.1+") and falls back to its ``pretrained_model``
    default, so passing the selected name as ``model_type`` silently ran
    cpsam_v2 for every built-in selection.
    """

    @staticmethod
    def _params(nuc_model):
        """Build a nuclei-only preload param dict for ``nuc_model``."""
        return {
            "seg_run_nuclei": "True",
            "seg_run_cyto": "False",
            "seg_model_nuc": nuc_model,
            "seg_model_cyto": "cpsam",
            "seg_use_bfloat16": "False",
        }

    def test_preload_builtin_cpdino_passes_pretrained_model(self, fake_cellpose_modules):
        """Test that a built-in name is passed as pretrained_model, never model_type."""
        from unittest.mock import MagicMock, patch

        with patch("importlib.util.find_spec", return_value=MagicMock()):
            _run_preload(self._params("cpdino"), devices=[], mock_warmup=MagicMock())

        kwargs = fake_cellpose_modules.CellposeModel.call_args.kwargs
        assert kwargs["pretrained_model"] == "cpdino"
        assert "model_type" not in kwargs

    def test_preload_custom_path_passes_pretrained_model(self, fake_cellpose_modules, tmp_path):
        """Test that a custom weights path keeps using pretrained_model."""
        from unittest.mock import MagicMock

        weights = tmp_path / "my_model.pt"
        weights.write_bytes(b"stub")
        _run_preload(self._params(str(weights)), devices=[], mock_warmup=MagicMock())

        kwargs = fake_cellpose_modules.CellposeModel.call_args.kwargs
        assert kwargs["pretrained_model"] == str(weights.resolve())
        assert "model_type" not in kwargs


@pytest.mark.unit
class TestAssertLoadedModelMatches:
    """``_assert_loaded_model_matches`` catches Cellpose's silent substitution."""

    class _FakeModel:
        """Stands in for a constructed CellposeModel, which records the loaded path."""

        def __init__(self, pretrained_model):
            self.pretrained_model = pretrained_model

    def test_builtin_resolved_to_cache_path_matches(self):
        """Test that a built-in name matches the MODEL_DIR path Cellpose resolves it to."""
        _assert_loaded_model_matches("nuclei", "cpdino", self._FakeModel("/home/u/.cellpose/models/cpdino"))

    def test_substituted_default_raises(self):
        """Test that a substituted default raises naming both models and the CSV param."""
        with pytest.raises(ModelDependencyError) as exc:
            _assert_loaded_model_matches("nuclei", "cpdino", self._FakeModel("/home/u/.cellpose/models/cpsam_v2"))
        msg = str(exc.value)
        assert "cpdino" in msg
        assert "cpsam_v2" in msg
        assert "seg_model_nuc" in msg

    def test_substituted_default_for_cell_names_cyto_param(self):
        """Test that the cell role points at seg_model_cyto, not seg_model_nuc."""
        with pytest.raises(ModelDependencyError) as exc:
            _assert_loaded_model_matches("cell", "cpdino", self._FakeModel("/home/u/.cellpose/models/cpsam_v2"))
        assert "seg_model_cyto" in str(exc.value)

    def test_custom_path_kept_verbatim_matches(self, tmp_path):
        """Test that a custom path Cellpose keeps verbatim passes validation."""
        weights = tmp_path / "my_model.pt"
        _assert_loaded_model_matches("nuclei", str(weights), self._FakeModel(str(weights)))

    def test_non_string_pretrained_model_is_skipped(self):
        """Test that validation is skipped when pretrained_model is a test double."""
        from unittest.mock import MagicMock

        _assert_loaded_model_matches("nuclei", "cpdino", MagicMock())

    def test_empty_request_is_skipped(self):
        """Test that an empty request is skipped rather than compared against cwd."""
        _assert_loaded_model_matches("nuclei", "", self._FakeModel("/home/u/.cellpose/models/cpsam_v2"))


@pytest.mark.unit
class TestResolveModelPath:
    """Tests for ``_resolve_model_path`` — back-compat path normalization."""

    def test_builtin_id_returns_unchanged_and_false(self):
        from bfs2.segmentation.orchestrator import _resolve_model_path

        resolved, is_custom = _resolve_model_path("cpsam")
        assert resolved == "cpsam"
        assert is_custom is False

    def test_builtin_nuclei_id_returns_unchanged(self):
        from bfs2.segmentation.orchestrator import _resolve_model_path

        resolved, is_custom = _resolve_model_path("nuclei")
        assert resolved == "nuclei"
        assert is_custom is False

    def test_empty_string_returns_unchanged_and_false(self):
        """Empty string must not be classified as custom — ``Path("")`` otherwise resolves to cwd."""
        from bfs2.segmentation.orchestrator import _resolve_model_path

        resolved, is_custom = _resolve_model_path("")
        assert resolved == ""
        assert is_custom is False

    def test_absolute_nonexistent_path_stays_custom(self, tmp_path):
        """Stale absolute paths must keep ``is_custom=True`` so logs surface the missing file."""
        from bfs2.segmentation.orchestrator import _resolve_model_path

        # ``tmp_path`` is absolute on both Linux and Windows — using a literal
        # POSIX-style "/does/not/exist" would be treated as a *relative* path
        # on Windows (no drive letter) and hit the preserved-as-is branch.
        missing = tmp_path / "never_created" / "model.pt"
        assert not missing.exists()

        resolved, is_custom = _resolve_model_path(str(missing))
        assert resolved == str(missing.resolve())
        assert is_custom is True

    def test_relative_path_with_separator_stays_custom(self):
        """Relative paths containing separators are custom entries, not built-in ids."""
        from bfs2.segmentation.orchestrator import _resolve_model_path

        resolved, is_custom = _resolve_model_path("sub/model.pt")
        assert resolved == "sub/model.pt"
        assert is_custom is True

    def test_bare_builtin_id_with_extension_stays_custom(self):
        """A bare name with a weights extension is treated as a (missing) custom path."""
        from bfs2.segmentation.orchestrator import _resolve_model_path

        resolved, is_custom = _resolve_model_path("model_v1.pt")
        assert resolved == "model_v1.pt"
        assert is_custom is True

    def test_ambiguous_directory_raises_value_error(self, tmp_path):
        """A folder with multiple unlabelled files must raise with an actionable message."""
        from bfs2.segmentation.orchestrator import _resolve_model_path

        folder = tmp_path / "ambiguous"
        folder.mkdir()
        (folder / "weights_a.pt").write_bytes(b"a")
        (folder / "weights_b.pt").write_bytes(b"b")

        with pytest.raises(ValueError, match="ambiguous"):
            _resolve_model_path(str(folder))

    def test_empty_directory_returns_folder_path(self, tmp_path):
        """Degenerate empty folder falls back to the folder path rather than raising."""
        from bfs2.segmentation.orchestrator import _resolve_model_path

        folder = tmp_path / "empty"
        folder.mkdir()

        resolved, is_custom = _resolve_model_path(str(folder))
        assert resolved == str(folder.resolve())
        assert is_custom is True


@pytest.mark.unit
class TestTrtCacheFor:
    """Tests for ``_trt_cache_for`` — per-model TRT engine cache derivation."""

    def test_builtin_uses_project_root(self, tmp_path):
        from bfs2.segmentation.orchestrator import _trt_cache_for

        cache = _trt_cache_for("cpsam", is_custom=False, project_root=tmp_path)
        assert cache == tmp_path / ".trt_cache"

    def test_custom_caches_next_to_weights_file(self, tmp_path):
        from bfs2.segmentation.orchestrator import _trt_cache_for

        weights = tmp_path / "models" / "my_nuc" / "my_nuc.pt"
        cache = _trt_cache_for(str(weights), is_custom=True, project_root="/irrelevant")
        assert cache == weights.parent / ".trt_cache"

    def test_nuclei_and_cell_custom_models_get_separate_caches(self, tmp_path):
        """Different custom models must not share a cache directory."""
        from bfs2.segmentation.orchestrator import _trt_cache_for

        nuc_weights = tmp_path / "nuc" / "n.pt"
        cell_weights = tmp_path / "cell" / "c.pt"
        nuc_cache = _trt_cache_for(str(nuc_weights), is_custom=True, project_root=tmp_path)
        cell_cache = _trt_cache_for(str(cell_weights), is_custom=True, project_root=tmp_path)
        assert nuc_cache != cell_cache
        assert nuc_cache == nuc_weights.parent / ".trt_cache"
        assert cell_cache == cell_weights.parent / ".trt_cache"

    def test_mixed_builtin_nuclei_and_custom_cell_do_not_collide(self, tmp_path):
        """Built-in nuclei cache stays under project_root while custom cell caches next to weights."""
        from bfs2.segmentation.orchestrator import _trt_cache_for

        cell_weights = tmp_path / "cell" / "c.pt"
        nuc_cache = _trt_cache_for("nuclei", is_custom=False, project_root=tmp_path)
        cell_cache = _trt_cache_for(str(cell_weights), is_custom=True, project_root=tmp_path)
        assert nuc_cache == tmp_path / ".trt_cache"
        assert cell_cache == cell_weights.parent / ".trt_cache"
        assert nuc_cache != cell_cache

    def test_file_path_returns_resolved_absolute_path(self, tmp_path):
        from bfs2.segmentation.orchestrator import _resolve_model_path

        weights = tmp_path / "my_model.pt"
        weights.write_bytes(b"w")

        resolved, is_custom = _resolve_model_path(str(weights))
        assert resolved == str(weights.resolve())
        assert is_custom is True

    def test_directory_resolves_to_weights_file_matching_folder_name(self, tmp_path):
        from bfs2.segmentation.orchestrator import _resolve_model_path

        folder = tmp_path / "my_model"
        folder.mkdir()
        (folder / "README.txt").write_bytes(b"notes")
        weights = folder / "my_model"
        weights.write_bytes(b"w")

        resolved, is_custom = _resolve_model_path(str(folder))
        assert resolved == str(weights.resolve())
        assert is_custom is True

    def test_directory_with_single_file_resolves_to_that_file(self, tmp_path):
        from bfs2.segmentation.orchestrator import _resolve_model_path

        folder = tmp_path / "solo"
        folder.mkdir()
        weights = folder / "weights.pth"
        weights.write_bytes(b"w")

        resolved, is_custom = _resolve_model_path(str(folder))
        assert resolved == str(weights.resolve())
        assert is_custom is True


@pytest.mark.unit
class TestFormatModelSource:
    """Tests for ``_format_model_source`` — log string builder."""

    def test_builtin_cell_shows_role_and_model_id(self):
        from bfs2.segmentation.orchestrator import _format_model_source

        assert _format_model_source("cell", "cpsam") == "built-in cell model: cpsam"

    def test_builtin_nuclei_shows_role_and_model_id(self):
        from bfs2.segmentation.orchestrator import _format_model_source

        assert _format_model_source("nuclei", "nuclei") == "built-in nuclei model: nuclei"

    def test_custom_file_path_shows_custom_prefix_and_resolved_path(self, tmp_path):
        from bfs2.segmentation.orchestrator import _format_model_source

        weights = tmp_path / "custom_nuc.pt"
        weights.write_bytes(b"w")

        text = _format_model_source("nuclei", str(weights))
        assert text == f"custom nuclei model: {weights.resolve()}"

    def test_custom_directory_resolves_to_weights_filename(self, tmp_path):
        from bfs2.segmentation.orchestrator import _format_model_source

        folder = tmp_path / "my_cell_model"
        folder.mkdir()
        weights = folder / "my_cell_model"
        weights.write_bytes(b"w")

        text = _format_model_source("cell", str(folder))
        assert text == f"custom cell model: {weights.resolve()}"


# ---------------------------------------------------------------------------
# Tests for preload_segmentation_models — default model name fallback
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPreloadSegmentationModelsDefaults:
    """Verify preload_segmentation_models defaults nuclei_model to cpsam."""

    def test_preload_segmentation_models_nuclei_defaults_to_cpsam_when_param_absent(self, fake_cellpose_modules):
        """nuclei_model falls back to 'cpsam' when seg_model_nuc is absent from params."""
        from contextlib import contextmanager
        from unittest.mock import MagicMock, patch

        @contextmanager
        def fake_bind(dev):
            yield

        mock_warmup = MagicMock()
        params = {
            "seg_run_nuclei": "True",
            "seg_run_cyto": "False",
            # deliberately omit seg_model_nuc to exercise the "or cpsam" branch
        }

        with (
            patch("bfs2.segmentation.orchestrator.warmup_torch_device", mock_warmup),
            patch("bfs2.segmentation.orchestrator.bind_gpu_device", fake_bind),
            patch("bfs2.segmentation.orchestrator.make_torch_device", return_value=None),
            patch("bfs2.segmentation.orchestrator._maybe_compile_model", side_effect=lambda m, *a, **kw: m),
        ):
            from bfs2.segmentation.orchestrator import preload_segmentation_models

            preload_segmentation_models(params, devices=[], use_gpu=False)

        # CellposeModel must be called with pretrained_model="cpsam" (the default fallback);
        # model_type= is ignored by Cellpose 4 and would load cpsam_v2 instead.
        call_kwargs = fake_cellpose_modules.CellposeModel.call_args_list[0][1]
        assert call_kwargs.get("pretrained_model") == "cpsam"

    def test_preload_segmentation_models_empty_seg_model_nuc_defaults_to_cpsam(self, fake_cellpose_modules):
        """Empty seg_model_nuc string also falls back to 'cpsam'."""
        from contextlib import contextmanager
        from unittest.mock import MagicMock, patch

        @contextmanager
        def fake_bind(dev):
            yield

        mock_warmup = MagicMock()
        params = {
            "seg_run_nuclei": "True",
            "seg_run_cyto": "False",
            "seg_model_nuc": "",  # empty string triggers the "or cpsam" fallback
        }

        with (
            patch("bfs2.segmentation.orchestrator.warmup_torch_device", mock_warmup),
            patch("bfs2.segmentation.orchestrator.bind_gpu_device", fake_bind),
            patch("bfs2.segmentation.orchestrator.make_torch_device", return_value=None),
            patch("bfs2.segmentation.orchestrator._maybe_compile_model", side_effect=lambda m, *a, **kw: m),
        ):
            from bfs2.segmentation.orchestrator import preload_segmentation_models

            preload_segmentation_models(params, devices=[], use_gpu=False)

        call_kwargs = fake_cellpose_modules.CellposeModel.call_args_list[0][1]
        assert call_kwargs.get("pretrained_model") == "cpsam"


# ---------------------------------------------------------------------------
# Tests for SegmentationRequest — updated flow_threshold defaults
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSegmentationRequestDefaults:
    """Verify SegmentationRequest defaults align with Cellpose 4 recommended values."""

    def test_nuclei_flow_threshold_defaults_to_zero(self, tmp_path):
        """nuclei_flow_threshold should default to 0.0, matching the orchestrator param default."""
        from pathlib import Path

        from bfs2.types.requests import SegmentationRequest

        req = SegmentationRequest(input_path=Path("x"), channel="DAPI", output_dir=tmp_path)
        assert req.nuclei_flow_threshold == 0.0

    def test_cell_flow_threshold_defaults_to_zero(self, tmp_path):
        """cell_flow_threshold should default to 0.0, matching the orchestrator param default."""
        from pathlib import Path

        from bfs2.types.requests import SegmentationRequest

        req = SegmentationRequest(input_path=Path("x"), channel="DAPI", output_dir=tmp_path)
        assert req.cell_flow_threshold == 0.0

    def test_legacy_flow_threshold_defaults_to_zero(self, tmp_path):
        """Legacy flow_threshold should default to 0.0 so bfs segment and bfs pipeline agree."""
        from pathlib import Path

        from bfs2.types.requests import SegmentationRequest

        req = SegmentationRequest(input_path=Path("x"), channel="DAPI", output_dir=tmp_path)
        assert req.flow_threshold == 0.0


class TestRunSegmentationPipelineChannelIndex:
    """Channel-index parsing in run_segmentation_pipeline (Issue #239)."""

    @staticmethod
    def _run_and_capture(channel: str, tmp_path):
        """Invoke the pipeline with run_segmentation mocked; return nuclei_channel kwarg."""
        from unittest.mock import patch

        from bfs2.segmentation.orchestrator import run_segmentation_pipeline

        captured = {}

        def fake_run_segmentation(*args, **kwargs):
            captured["nuclei_channel"] = kwargs["nuclei_channel"]
            return (np.zeros((2, 2), dtype=np.int32), None, "stem", None)

        with (
            patch(
                "bfs2.segmentation.orchestrator.run_segmentation",
                side_effect=fake_run_segmentation,
            ),
            patch("bfs2.segmentation.orchestrator.save_segmentation_results"),
        ):
            run_segmentation_pipeline(
                input_path=tmp_path / "in.tif",
                output_dir=tmp_path / "out",
                channel=channel,
                use_gpu=False,
            )
        return captured["nuclei_channel"]

    @pytest.mark.unit
    def test_run_segmentation_pipeline_bare_integer_channel_parses_index(self, tmp_path):
        """channel='2' forwards nuclei_channel=2 to run_segmentation."""
        assert self._run_and_capture("2", tmp_path) == 2

    @pytest.mark.unit
    def test_run_segmentation_pipeline_c_prefixed_channel_parses_index(self, tmp_path):
        """channel='C2' forwards nuclei_channel=2 to run_segmentation."""
        assert self._run_and_capture("C2", tmp_path) == 2

    @pytest.mark.unit
    def test_run_segmentation_pipeline_empty_channel_defaults_to_zero(self, tmp_path):
        """channel='' falls back to nuclei_channel=0."""
        assert self._run_and_capture("", tmp_path) == 0

    @pytest.mark.unit
    def test_run_segmentation_pipeline_unparseable_channel_defaults_to_zero(self, tmp_path):
        """A non-numeric channel name falls back to nuclei_channel=0."""
        assert self._run_and_capture("DAPI", tmp_path) == 0


@pytest.mark.unit
def test_find_all_input_files_falls_back_to_raw_path(tmp_path):
    """With no Denoised/Raw project folders, discovery lands on the original raw_path
    (the custom-path priority was removed with the unreachable seg_custom_input_path)."""
    import tifffile

    from bfs2.segmentation.orchestrator import find_all_input_files

    raw_dir = tmp_path / "acq"
    raw_dir.mkdir()
    for t in (2, 1):
        tifffile.imwrite(raw_dir / f"exp_C0_T{t:04d}.tif", np.zeros((4, 4), np.uint16))
    files = find_all_input_files(
        raw_path=str(raw_dir),
        project_root=str(tmp_path / "proj"),
        use_denoised=False,
        use_raw=False,
        channel_index=0,
    )
    assert [f.name for f in files] == ["exp_C0_T0001.tif", "exp_C0_T0002.tif"]
