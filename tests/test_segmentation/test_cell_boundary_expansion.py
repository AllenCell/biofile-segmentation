"""Cell expansion must preserve nuclear identities and expose neighbor transfers."""

import numpy as np
import pytest

from bfs2.segmentation.orchestrator import harmonize_nuclei_cell_masks_fast

pytestmark = pytest.mark.unit


def test_expand_cells_keeps_complete_nuclei_and_unmatched_fragments():
    nuclei = np.zeros((3, 8, 12), dtype=np.uint16)
    cells = np.zeros_like(nuclei)
    cells[:, 1:6, 1:5] = 10
    cells[:, 1:6, 5:10] = 20
    cells[:, 7, 11] = 30
    nuclei[1, 2:4, 2:6] = 100  # protrudes into the neighboring cell
    nuclei[1, 2:4, 7:9] = 200
    nuclei[1, 0, 11] = 300  # no matched cell: do not create a nuclear-shaped cell
    original_cells = cells.copy()
    n, c = harmonize_nuclei_cell_masks_fast(
        nuclei,
        cells,
        relabel_mode="cell_by_nuclei",
        boundary_mode="expand_cells",
        keep_unmatched=True,
        ensure_sequential=False,
        use_gpu=False,
    )
    np.testing.assert_array_equal(n, nuclei)
    np.testing.assert_array_equal(c[nuclei == 100], 100)
    np.testing.assert_array_equal(c[nuclei == 200], 200)
    assert c[1, 0, 11] == 0
    assert np.all(c[original_cells == 30] > 300)
    assert np.all(c[1, 4:6, 5:10] == 200)
    np.testing.assert_array_equal(cells, original_cells)


def test_expand_cells_adds_only_nuclear_overhang_and_preserves_shared_ids():
    nuclei = np.zeros((4, 6, 8), dtype=np.uint32)
    cells = np.zeros(nuclei.shape, dtype=np.uint16)
    nuclei[1:3, 1:4, 1:4] = 70000
    cells[1:3, 2:5, 2:5] = 2
    n, c = harmonize_nuclei_cell_masks_fast(
        nuclei,
        cells,
        boundary_mode="expand_cells",
        ensure_sequential=True,
        use_gpu=False,
    )
    np.testing.assert_array_equal(c > 0, (nuclei > 0) | (cells > 0))
    np.testing.assert_array_equal(n > 0, nuclei > 0)
    assert np.all(c[n > 0] == n[n > 0])


def test_expansion_audit_separates_growth_from_neighbor_conflicts():
    from bfs2.segmentation.orchestrator import expand_cells_to_nuclei

    nuclei = np.zeros((2, 3, 6), dtype=np.uint32)
    cells = np.zeros(nuclei.shape, dtype=np.uint16)
    cells[:, :, 0:2] = 1
    cells[:, :, 3:5] = 2
    nuclei[0, 1, 1:4] = 1
    nuclei[1, 1, 5] = 90000
    expanded, audit = expand_cells_to_nuclei(nuclei, cells)
    assert audit == {
        "added_background_voxels": 1,
        "reassigned_neighbor_voxels": 1,
        "unmatched_nuclear_voxels": 1,
        "adjusted_cells": 1,
    }
    assert expanded[1, 1, 5] == 0
    assert expanded.dtype == np.uint32


def test_expand_cells_to_nuclei_rejects_masks_on_different_grids():
    from bfs2.segmentation.orchestrator import expand_cells_to_nuclei

    with pytest.raises(ValueError, match="registered grid"):
        expand_cells_to_nuclei(np.zeros((2, 3, 4), np.uint16), np.zeros((2, 3, 5), np.uint16))


@pytest.mark.parametrize("relabel_mode", ["cell_by_nuclei", "none"])
@pytest.mark.parametrize("boundary_mode", ["expand_cell", "dilate", "Shave"])
def test_harmonize_rejects_an_unknown_boundary_mode(relabel_mode, boundary_mode):
    """An unknown mode used to be skipped, so it ran as "none" while the log named it."""
    masks = np.ones((2, 3, 3), dtype=np.uint16)
    with pytest.raises(ValueError, match="boundary_mode="):
        harmonize_nuclei_cell_masks_fast(
            masks, masks.copy(), relabel_mode=relabel_mode, boundary_mode=boundary_mode, use_gpu=False
        )
