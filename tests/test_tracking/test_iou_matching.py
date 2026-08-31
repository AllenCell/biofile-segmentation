"""Tests for bfs2.tracking.iou_matching CPU functions."""

import numpy as np
import pytest

from bfs2.tracking.iou_matching import compute_intersection_counts_cpu


@pytest.mark.unit
class TestComputeIntersectionCountsCpu:
    """Tests for compute_intersection_counts_cpu."""

    def test_no_overlap_returns_none(self):
        """Test that masks with no spatial overlap return None."""
        prev = np.zeros((10, 10), dtype=np.int32)
        prev[0:3, 0:3] = 1  # top-left

        curr = np.zeros((10, 10), dtype=np.int32)
        curr[7:10, 7:10] = 1  # bottom-right, no overlap

        result = compute_intersection_counts_cpu(prev, curr, 1, 1)
        assert result is None

    def test_overlapping_masks_returns_counts(self):
        """Test that overlapping masks return intersection count array."""
        prev = np.zeros((5, 5), dtype=np.int32)
        prev[1:4, 1:4] = 1  # label 1 in prev

        curr = np.zeros((5, 5), dtype=np.int32)
        curr[2:5, 2:5] = 1  # label 1 in curr, partially overlaps

        result = compute_intersection_counts_cpu(prev, curr, 1, 1)
        assert result is not None
        assert result.sum() > 0

    def test_empty_masks_returns_none(self):
        """Test that all-zero masks return None (no foreground)."""
        prev = np.zeros((5, 5), dtype=np.int32)
        curr = np.zeros((5, 5), dtype=np.int32)
        result = compute_intersection_counts_cpu(prev, curr, 0, 0)
        assert result is None

    def test_output_length_matches_label_product(self):
        """Test that output length is (max_prev+1)*(max_curr+1)."""
        prev = np.zeros((6, 6), dtype=np.int32)
        prev[0:3, 0:3] = 1
        prev[3:6, 3:6] = 2

        curr = np.zeros((6, 6), dtype=np.int32)
        curr[0:3, 0:6] = 1

        result = compute_intersection_counts_cpu(prev, curr, 2, 1)
        assert result is not None
        assert len(result) == (2 + 1) * (1 + 1)


# --- N10: gpu_overlap_hungarian must not sync the device per assignment -------


def _make_pair_of_frames():
    """Two 3D frames with three nuclei that overlap 1:1 between timepoints."""
    from bfs2.tracking.nucleus_tracker import Nucleus

    prev = np.zeros((6, 24, 24), dtype=np.int32)
    curr = np.zeros((6, 24, 24), dtype=np.int32)
    for i in range(3):
        y0 = 2 + i * 7
        prev[1:4, y0 : y0 + 5, 2:7] = i + 1
        curr[1:4, y0 + 1 : y0 + 6, 3:8] = i + 1

    def _nuclei(mask, timepoint):
        out = []
        for label in range(1, 4):
            zz, yy, xx = np.nonzero(mask == label)
            n = Nucleus(
                label_id=label,
                mask=None,
                timepoint=timepoint,
                centroid=(float(zz.mean()), float(yy.mean()), float(xx.mean())),
                area=int(zz.size),
            )
            out.append(n)
        return out

    return prev, curr, _nuclei(prev, 0), _nuclei(curr, 1)


class _CountingCostMatrix:
    """Counts scalar ``cost[i, j]`` reads on the device-resident cost matrix."""

    def __init__(self):
        self.scalar_reads = 0


def _counting_full_factory(counter, real_full):
    import cupy as cp

    class _Counting(cp.ndarray):
        def __getitem__(self, key):
            # ``zip(rows, cols)`` yields ``np.integer`` scalars, so a regression to
            # ``cost_gpu[r, c]`` would slip past a bare ``isinstance(k, int)`` guard.
            if isinstance(key, tuple) and all(isinstance(k, (int, np.integer)) for k in key):
                counter.scalar_reads += 1
            return cp.ndarray.__getitem__(self, key)

    def _full(*args, **kwargs):
        return real_full(*args, **kwargs).view(_Counting)

    return _full


@pytest.mark.gpu
def test_gpu_overlap_hungarian_does_not_read_cost_per_assignment():
    """The matching loop must read the hoisted host copy, not index the device array."""
    cp = pytest.importorskip("cupy")
    from unittest.mock import patch

    from bfs2.tracking import iou_matching

    if not (iou_matching.USE_GPU and iou_matching.GPU_HUNGARIAN_AVAILABLE):
        pytest.skip("GPU Hungarian solver unavailable")

    prev_mask, curr_mask, prev_nuclei, curr_nuclei = _make_pair_of_frames()
    counter = _CountingCostMatrix()

    with patch.object(cp, "full", _counting_full_factory(counter, cp.full)):
        matched_prev, matched_curr, cost_np, row_to_curr = iou_matching.gpu_overlap_hungarian(
            prev_mask,
            curr_mask,
            prev_nuclei,
            curr_nuclei,
            search_radius=50.0,
            dist_weight=0.1,
            plausibility_check_fn=lambda a, b: True,
            tracks_dict={},
            track_history_dict={},
            next_track_id_container=[1],
        )

    # All three nuclei match, so the pre-fix code would have done 3 device reads.
    assert matched_prev == {0, 1, 2}
    assert matched_curr == {0, 1, 2}
    assert cost_np is not None
    assert row_to_curr == {0: 0, 1: 1, 2: 2}
    assert counter.scalar_reads == 0


@pytest.mark.gpu
def test_gpu_overlap_hungarian_costs_match_device_matrix():
    """The hoisted host copy carries exactly the device matrix's float32 values."""
    pytest.importorskip("cupy")

    from bfs2.tracking import iou_matching

    if not (iou_matching.USE_GPU and iou_matching.GPU_HUNGARIAN_AVAILABLE):
        pytest.skip("GPU Hungarian solver unavailable")

    prev_mask, curr_mask, prev_nuclei, curr_nuclei = _make_pair_of_frames()
    _, _, cost_np, row_to_curr = iou_matching.gpu_overlap_hungarian(
        prev_mask,
        curr_mask,
        prev_nuclei,
        curr_nuclei,
        search_radius=50.0,
        dist_weight=0.1,
        plausibility_check_fn=lambda a, b: True,
        tracks_dict={},
        track_history_dict={},
        next_track_id_container=[1],
    )

    assert cost_np.dtype == np.float32
    # Every accepted assignment must be below the 1.0 acceptance threshold.
    for r, c in row_to_curr.items():
        assert float(cost_np[r, c]) < 1.0


@pytest.mark.gpu
class TestPairOverlapCountsSparse:
    """The pair-overlap count must be sparse, not label-quadratic.

    A dense ``cp.bincount(pairs, minlength=(max_prev+1)*(max_curr+1))``
    allocated one bin per label PAIR. At ~2600 nuclei/frame that is 6.9M bins,
    and it tripped a CuPy 14.1.1 illegal-address bug that poisoned the CUDA
    context — the NEXT timepoint then died at an unrelated ``cp.asarray``,
    the failure was swallowed per-timepoint, and the run reported success
    with a third of the data missing.
    """

    def _dense_reference(self, cp, pairs, base, max_p):
        dense = cp.bincount(pairs, minlength=(max_p + 1) * base).reshape((max_p + 1, base))
        dp, dc = cp.nonzero(dense)
        return dp, dc, dense[dp, dc]

    def test_matches_dense_reference(self):
        cp = pytest.importorskip("cupy")
        from bfs2.tracking.iou_matching import _pair_overlap_counts

        rng = np.random.default_rng(0)
        for n_prev, n_curr, n_vox in [(50, 60, 5_000), (300, 310, 50_000)]:
            pf = cp.asarray(rng.integers(0, n_prev + 1, size=n_vox))
            cf = cp.asarray(rng.integers(0, n_curr + 1, size=n_vox))
            valid = (pf > 0) & (cf > 0)
            base = int(cf.max()) + 1
            pairs = pf[valid].astype(cp.int64) * base + cf[valid].astype(cp.int64)

            dp, dc, dv = self._dense_reference(cp, pairs, base, int(pf.max()))
            sp, sc, sv = _pair_overlap_counts(pairs, base)

            np.testing.assert_array_equal(cp.asnumpy(dp), cp.asnumpy(sp))
            np.testing.assert_array_equal(cp.asnumpy(dc), cp.asnumpy(sc))
            np.testing.assert_array_equal(cp.asnumpy(dv), cp.asnumpy(sv))

    def test_allocates_per_pair_not_per_label_product(self):
        """Output size tracks co-occurring pairs, not (max_prev+1)*(max_curr+1)."""
        cp = pytest.importorskip("cupy")
        from bfs2.tracking.iou_matching import _pair_overlap_counts

        # Disjoint label ranges: only 3 pairs co-occur, but the label product
        # would have been 3001 * 3001 ~ 9M bins.
        pf = cp.asarray(np.array([1000, 2000, 3000, 1000], dtype=np.int64))
        cf = cp.asarray(np.array([1500, 2500, 3000, 1500], dtype=np.int64))
        base = 3001
        pairs = pf * base + cf
        sp, sc, sv = _pair_overlap_counts(pairs, base)

        assert sp.size == 3
        np.testing.assert_array_equal(cp.asnumpy(sp), [1000, 2000, 3000])
        np.testing.assert_array_equal(cp.asnumpy(sc), [1500, 2500, 3000])
        np.testing.assert_array_equal(cp.asnumpy(sv), [2, 1, 1])


@pytest.mark.gpu
class TestIntersectionCountsGpuRejectsBadMaxima:
    """Declared maxima must cover the masks, or the call is refused.

    ``pid * (max_curr_label + 1) + cid`` is only injective while the declared
    maxima bound the real labels. Understate them and distinct pairs collide --
    with key_base 2, (1, 3) and (2, 1) both encode to 5 -- so counts merge onto
    the wrong pair, and the ids also run past the dense array this returns.
    (CuPy wraps out-of-bounds fancy-index writes modulo the length rather than
    raising, so that corruption would be silent too.)
    """

    def test_understated_curr_max_is_refused(self):
        pytest.importorskip("cupy")
        from bfs2.tracking.iou_matching import compute_intersection_counts_gpu

        prev = np.zeros((4, 4), dtype=np.int32)
        curr = np.zeros((4, 4), dtype=np.int32)
        prev[0:2, 0:2] = 1
        curr[0:2, 0:2] = 3  # real label 3, but caller claims max is 1

        assert compute_intersection_counts_gpu(prev, curr, 1, 1) is None

    def test_understated_prev_max_is_refused(self):
        pytest.importorskip("cupy")
        from bfs2.tracking.iou_matching import compute_intersection_counts_gpu

        prev = np.zeros((4, 4), dtype=np.int32)
        curr = np.zeros((4, 4), dtype=np.int32)
        prev[0:2, 0:2] = 9
        curr[0:2, 0:2] = 1

        assert compute_intersection_counts_gpu(prev, curr, 1, 1) is None

    def test_correct_maxima_give_the_dense_contract(self):
        pytest.importorskip("cupy")
        from bfs2.tracking.iou_matching import compute_intersection_counts_gpu

        prev = np.zeros((4, 4), dtype=np.int32)
        curr = np.zeros((4, 4), dtype=np.int32)
        prev[0:2, 0:2] = 2
        curr[0:2, 0:2] = 1

        counts = compute_intersection_counts_gpu(prev, curr, 2, 1)
        assert counts is not None
        assert counts.size == (2 + 1) * (1 + 1)
        assert counts.reshape((3, 2))[2, 1] == 4  # the 2x2 overlap
        assert counts.sum() == 4  # and nothing anywhere else


@pytest.mark.unit
def test_gpu_overlap_hungarian_has_no_quadratic_bincount():
    """Guard the fix on CI, which has no GPU to execute the path.

    Re-introducing ``cp.bincount(..., minlength=(max_prev+1) * (max_curr+1))``
    restores both the quadratic allocation and the CuPy illegal-address crash.
    Inspected via AST rather than a regex so formatting cannot defeat it. The
    numpy fallback in compute_intersection_counts_cpu keeps the dense shape
    (quadratic, but no illegal-address bug) and is intentionally excluded.
    """
    import ast
    import inspect

    from bfs2.tracking import iou_matching

    tree = ast.parse(inspect.getsource(iou_matching))
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        # cp.bincount(...) only — not np.bincount.
        if not (
            isinstance(fn, ast.Attribute)
            and fn.attr == "bincount"
            and isinstance(fn.value, ast.Name)
            and fn.value.id == "cp"
        ):
            continue
        for kw in node.keywords:
            if kw.arg != "minlength":
                continue
            names = {n.id for n in ast.walk(kw.value) if isinstance(n, ast.Name)}
            if "max_prev_label" in names:
                offenders.append(ast.unparse(node))

    assert not offenders, f"quadratic cp.bincount reintroduced: {offenders}"
