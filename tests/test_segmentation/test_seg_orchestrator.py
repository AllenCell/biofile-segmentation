"""
Tests for segmentation orchestrator module.

These tests validate mask harmonization functions.
"""

import numpy as np
import pytest

from bfs2.segmentation.orchestrator import (
    _resolve_optional_positive_float,
    harmonize_nuclei_cell_masks_fast,
)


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
        assert np.all(
            result_nuclei[nuclei_masks == 1] == 1
        ), "All nucleus voxels should be assigned to Cell 1"

        # Verify Cell 1 expanded to cover nucleus voxels that were in Cell 2's territory
        # The voxels at z=9 should now belong to Cell 1
        assert np.all(
            result_cyto[9, :, :] == 1
        ), "Cell 1 should expand to cover nucleus voxels in Cell 2's territory"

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
        assert np.all(
            result_nuclei[nuclei_masks == 1] == 1
        ), "With equal overlap, nucleus should be assigned to lower cell ID (1)"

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
