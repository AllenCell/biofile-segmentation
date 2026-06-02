"""Unit tests for ``bfs2.segmentation.fragment_merge``."""

from __future__ import annotations

import csv

import numpy as np
import pytest
import tifffile

from bfs2.segmentation.fragment_merge import (
    MergeAudit,
    _sphericity_scalar,
    merge_oversegmented_nuclei,
)


def _sphere(shape: tuple[int, int, int], center: tuple[float, float, float], radius: float) -> np.ndarray:
    z = np.arange(shape[0])[:, None, None]
    y = np.arange(shape[1])[None, :, None]
    x = np.arange(shape[2])[None, None, :]
    cz, cy, cx = center
    return (z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= radius**2


@pytest.fixture
def split_sphere_95_5() -> np.ndarray:
    """One sphere split into a 95% main body and a 5% sliver along Y."""
    shape = (24, 60, 60)
    sphere = _sphere(shape, center=(12, 30, 30), radius=10)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[sphere] = 1
    # Carve a thin sliver off the +Y face of the sphere as label 2.
    sliver = sphere & (np.arange(shape[1])[None, :, None] >= 38)
    mask[sliver] = 2
    return mask


@pytest.fixture
def mitotic_split_50_50() -> np.ndarray:
    """One large sphere split exactly in half across the Y midplane.

    Uses a radius-20 sphere so the discrete voxelation of the spherical
    surface doesn't dominate the sphericity gain measurement that
    distinguishes a real merge from noise.
    """
    shape = (48, 80, 80)
    sphere = _sphere(shape, center=(24, 40, 40), radius=20)
    mask = np.zeros(shape, dtype=np.uint16)
    y_idx = np.arange(shape[1])[None, :, None]
    mask[sphere & (y_idx < 40)] = 1
    mask[sphere & (y_idx >= 40)] = 2
    return mask


@pytest.fixture
def two_adjacent_distinct_nuclei() -> np.ndarray:
    """Two whole spheres touching at one small face (peanut shape if merged)."""
    shape = (48, 80, 100)
    # Center-to-center 38 with radius 20 each => overlap so the labels share
    # a non-trivial 3D boundary (otherwise the pair never reaches the merge
    # candidate loop and the test trivially passes).
    s1 = _sphere(shape, center=(24, 40, 31), radius=20)
    s2 = _sphere(shape, center=(24, 40, 69), radius=20)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[s1] = 1
    mask[s2 & ~s1] = 2
    return mask


@pytest.fixture
def isolated_nucleus() -> np.ndarray:
    """One sphere, no neighbors anywhere."""
    shape = (24, 60, 60)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[_sphere(shape, center=(12, 30, 30), radius=10)] = 1
    return mask


@pytest.mark.unit
def test_merges_small_sliver_into_parent(split_sphere_95_5):
    merged, audit = merge_oversegmented_nuclei(split_sphere_95_5, use_gpu=False)
    surviving = np.unique(merged)
    surviving = surviving[surviving > 0]
    assert surviving.size == 1, f"expected 1 surviving label, got {surviving.tolist()}"
    assert audit.rule_a_merges == 1
    assert audit.labels_in == 2
    assert audit.labels_out == 1


@pytest.mark.unit
def test_merges_mitotic_50_50_split(mitotic_split_50_50):
    merged, audit = merge_oversegmented_nuclei(mitotic_split_50_50, use_gpu=False)
    surviving = np.unique(merged)
    surviving = surviving[surviving > 0]
    assert surviving.size == 1, f"expected 1 surviving label, got {surviving.tolist()}"
    assert audit.rule_b_merges == 1


@pytest.mark.unit
def test_rejects_two_adjacent_distinct_nuclei(two_adjacent_distinct_nuclei):
    merged, audit = merge_oversegmented_nuclei(two_adjacent_distinct_nuclei, use_gpu=False)
    surviving = np.unique(merged)
    surviving = surviving[surviving > 0]
    assert surviving.size == 2, "two distinct nuclei must NOT be merged"
    assert audit.rule_a_merges == 0
    assert audit.rule_b_merges == 0


@pytest.mark.unit
def test_isolated_nucleus_unchanged(isolated_nucleus):
    merged, audit = merge_oversegmented_nuclei(isolated_nucleus, use_gpu=False)
    np.testing.assert_array_equal(merged, isolated_nucleus)
    assert audit.rule_a_merges == 0
    assert audit.rule_b_merges == 0
    assert audit.labels_in == 1
    assert audit.labels_out == 1


@pytest.mark.unit
def test_empty_mask_returns_empty():
    empty = np.zeros((4, 4, 4), dtype=np.uint16)
    merged, audit = merge_oversegmented_nuclei(empty, use_gpu=False)
    np.testing.assert_array_equal(merged, empty)
    assert audit.labels_in == 0
    assert audit.labels_out == 0


@pytest.mark.unit
def test_lut_remap_is_vectorized(monkeypatch, split_sphere_95_5):
    """Surrogate for "single-pass remap": the indexed remap is called
    exactly once, not per-label. We patch ``numpy.bincount`` (used to
    compute volumes and the per-shift surface bincount) and assert the
    function still completes via a vectorized code path."""
    call_log = {"count": 0}
    real_bincount = np.bincount

    def counting_bincount(*args, **kwargs):
        call_log["count"] += 1
        return real_bincount(*args, **kwargs)

    monkeypatch.setattr(np, "bincount", counting_bincount)
    merged, audit = merge_oversegmented_nuclei(split_sphere_95_5, use_gpu=False)
    assert audit.labels_in == 2 and audit.labels_out == 1
    # 1 volume bincount + 6 shift surface bincounts (at most) — well under
    # the per-label loop count a non-vectorized implementation would need.
    assert call_log["count"] <= 10, f"bincount invoked {call_log['count']} times — looks per-label"


@pytest.mark.unit
def test_sphericity_scalar_sphere_is_close_to_one():
    """A 3D voxelized sphere has finite stair-step surface, so its
    isoperimetric sphericity is below 1 but should be substantially
    higher than a thin slab of equal volume."""
    sphere = _sphere((24, 24, 24), center=(12, 12, 12), radius=8).astype(np.uint16)
    slab = np.zeros((24, 24, 24), dtype=np.uint16)
    n = int(sphere.sum())
    flat = slab.ravel()
    flat[:n] = 1
    slab = flat.reshape(slab.shape)

    def surface_of(arr):
        boundary = 0
        for axis in range(3):
            shifted = np.roll(arr, 1, axis=axis)
            if axis == 0:
                shifted[0] = 0
            elif axis == 1:
                shifted[:, 0] = 0
            else:
                shifted[:, :, 0] = 0
            boundary += int(((arr > 0) & (arr != shifted)).sum())
            shifted = np.roll(arr, -1, axis=axis)
            if axis == 0:
                shifted[-1] = 0
            elif axis == 1:
                shifted[:, -1] = 0
            else:
                shifted[:, :, -1] = 0
            boundary += int(((arr > 0) & (arr != shifted)).sum())
        return boundary

    psi_sphere = _sphericity_scalar(int(sphere.sum()), surface_of(sphere))
    psi_slab = _sphericity_scalar(int(slab.sum()), surface_of(slab))
    assert psi_sphere > psi_slab
    assert psi_sphere > 0.65


@pytest.mark.unit
def test_cli_writes_merged_tiff_and_audit(tmp_path, split_sphere_95_5):
    """Exercise the BFS2CLI.merge_fragments method directly.

    Avoids the cli_entry router (which transitively imports heavy deps
    like requests/pandas) so the test runs in any environment that has
    the fragment-merge module + tifffile.
    """
    from bfs2.cli import BFS2CLI

    in_path = tmp_path / "tp_001.tif"
    out_path = tmp_path / "tp_001_merged.tif"
    tifffile.imwrite(str(in_path), split_sphere_95_5.astype(np.uint32))

    exit_code = BFS2CLI().merge_fragments(
        input_path=str(in_path),
        audit_csv=True,
        gpu=False,
    )
    assert exit_code == 0
    assert out_path.exists(), "merged TIFF was not written"

    merged = tifffile.imread(str(out_path))
    surviving = np.unique(merged)
    surviving = surviving[surviving > 0]
    assert surviving.size == 1

    audit_path = tmp_path / "tp_001_merged_audit.csv"
    assert audit_path.exists(), "audit CSV was not written"
    with audit_path.open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 1
    assert {"a", "b", "shared_faces", "rule"}.issubset(rows[0].keys())


@pytest.mark.unit
def test_cli_handles_directory_input(tmp_path, split_sphere_95_5, isolated_nucleus):
    from bfs2.cli import BFS2CLI

    in_dir = tmp_path / "masks"
    in_dir.mkdir()
    tifffile.imwrite(str(in_dir / "tp_000.tif"), split_sphere_95_5.astype(np.uint32))
    tifffile.imwrite(str(in_dir / "tp_001.tif"), isolated_nucleus.astype(np.uint32))

    out_dir = tmp_path / "merged"
    exit_code = BFS2CLI().merge_fragments(
        input_path=str(in_dir),
        output=str(out_dir),
        gpu=False,
    )
    assert exit_code == 0
    assert (out_dir / "tp_000_merged.tif").exists()
    assert (out_dir / "tp_001_merged.tif").exists()


@pytest.mark.unit
def test_merge_audit_as_dict_roundtrip():
    audit = MergeAudit(rule_a_merges=2, rule_b_merges=1, labels_in=10, labels_out=7, median_volume=1234.0)
    audit.pairs.append({"a": 1, "b": 2, "rule": "A"})
    d = audit.as_dict()
    assert d["rule_a_merges"] == 2
    assert d["pairs"][0]["rule"] == "A"
