"""Segmented-reduction helpers in the GPU colocalization module.

These run on plain NumPy: the helpers pick their array module with
``get_array_module()``, so a NumPy input keeps the whole computation on the CPU
and the maths is exercised without a GPU.
"""

import numpy as np
import pytest

pytest.importorskip("cp_measure")

from bfs2.features.cp_measure_gpu import measurecolocalization as mc  # noqa: E402


def _manders_reference(pixels_1, pixels_2, masks, thr):
    """The per-label loop the segmented implementation replaced."""
    m1_list, m2_list = [], []
    labels = np.unique(masks)
    for label in labels[labels > 0]:
        mask = masks == label
        fi = pixels_1[mask]
        si = pixels_2[mask]
        tff = (thr / 100) * fi.max()
        tss = (thr / 100) * si.max()
        combined = (fi >= tff) & (si >= tss)
        if combined.any():
            tot_fi = fi[fi >= tff].sum()
            tot_si = si[si >= tss].sum()
            m1 = float(fi[combined].sum() / tot_fi) if tot_fi > 0 else 0.0
            m2 = float(si[combined].sum() / tot_si) if tot_si > 0 else 0.0
        else:
            m1, m2 = 0.0, 0.0
        m1_list.append(m1)
        m2_list.append(m2)
    return {f"{mc.F_MANDERS_FORMAT}_1": m1_list, f"{mc.F_MANDERS_FORMAT}_2": m2_list}


@pytest.mark.unit
def test_segment_max_with_numpy_input_stays_on_numpy():
    """Test that the helpers dispatch through get_array_module for NumPy input."""
    masks = np.array([[0, 1], [1, 2]], dtype=np.int32)
    values = np.array([[0.0, 5.0], [3.0, 7.0]], dtype=np.float64)
    unique_labels = np.array([1, 2], dtype=np.int32)

    idx, vals, n_labels = mc._label_index(masks, unique_labels, values)
    out = mc._segment_max(idx, vals, n_labels)

    assert isinstance(idx, np.ndarray)
    assert isinstance(out, np.ndarray)
    assert n_labels == 2
    assert out.tolist() == [5.0, 7.0]


@pytest.mark.unit
def test_segment_rank_with_numpy_input_stays_on_numpy():
    """Test that _segment_rank ranks within each label on NumPy input."""
    idx = np.array([0, 0, 0, 1, 1], dtype=np.int32)
    values = np.array([3.0, 1.0, 2.0, 9.0, 4.0], dtype=np.float64)
    counts = np.bincount(idx, minlength=2)
    starts = np.cumsum(counts) - counts

    rank = mc._segment_rank(idx, values, counts, starts)

    assert isinstance(rank, np.ndarray)
    assert rank.tolist() == [2, 0, 1, 1, 0]


@pytest.mark.unit
def test_segment_max_nan_stays_inside_its_own_label():
    """Test that a NaN voxel does not corrupt the maximum of other labels."""
    idx = np.array([0, 0, 1, 1], dtype=np.int32)
    values = np.array([np.nan, 2.0, 3.0, 4.0], dtype=np.float64)

    out = mc._segment_max(idx, values, 2)

    assert np.isnan(out[0]), "the label holding the NaN keeps the NaN"
    assert out[1] == 4.0, "a label with only finite voxels keeps its real maximum"


@pytest.mark.unit
def test_segment_max_empty_values_returns_zero_fill():
    """Test that _segment_max with no labelled voxels falls back to a zero fill."""
    out = mc._segment_max(np.array([], dtype=np.int32), np.array([], dtype=np.float64), 3)
    assert out.tolist() == [0.0, 0.0, 0.0]


@pytest.mark.unit
def test_manders_gpu_path_matches_the_per_label_loop(monkeypatch):
    """Test that the segmented Manders path reproduces the original loop."""
    monkeypatch.setattr(mc, "GPU_AVAILABLE", True)
    monkeypatch.setattr(mc, "to_gpu", lambda arr, stream=None: arr)

    rng = np.random.default_rng(0)
    masks = np.zeros((6, 6), dtype=np.int32)
    masks[0:3, 0:3] = 1
    masks[3:6, 3:6] = 2
    pixels_1 = rng.random((6, 6))
    pixels_2 = rng.random((6, 6))

    result = mc.get_correlation_manders_fold_gpu(pixels_1, pixels_2, masks, thr=15, use_gpu=True)
    expected = _manders_reference(pixels_1, pixels_2, masks, thr=15)

    assert result[f"{mc.F_MANDERS_FORMAT}_1"] == pytest.approx(expected[f"{mc.F_MANDERS_FORMAT}_1"])
    assert result[f"{mc.F_MANDERS_FORMAT}_2"] == pytest.approx(expected[f"{mc.F_MANDERS_FORMAT}_2"])


@pytest.mark.unit
def test_manders_gpu_path_with_an_all_background_mask_returns_empty_lists(monkeypatch):
    """Test that a mask with no foreground labels yields empty coefficient lists."""
    monkeypatch.setattr(mc, "GPU_AVAILABLE", True)
    monkeypatch.setattr(mc, "to_gpu", lambda arr, stream=None: arr)

    result = mc.get_correlation_manders_fold_gpu(
        np.zeros((2, 2)),
        np.zeros((2, 2)),
        np.zeros((2, 2), dtype=np.int32),
        use_gpu=True,
    )

    assert result == {f"{mc.F_MANDERS_FORMAT}_1": [], f"{mc.F_MANDERS_FORMAT}_2": []}


@pytest.mark.unit
def test_manders_gpu_path_with_nan_keeps_clean_labels_correct(monkeypatch):
    """Test that a NaN in one object does not zero out the other objects' Manders."""
    monkeypatch.setattr(mc, "GPU_AVAILABLE", True)
    monkeypatch.setattr(mc, "to_gpu", lambda arr, stream=None: arr)

    rng = np.random.default_rng(1)
    masks = np.zeros((6, 6), dtype=np.int32)
    masks[0:3, 0:3] = 1
    masks[3:6, 3:6] = 2
    pixels_1 = rng.random((6, 6)) + 1.0
    pixels_2 = rng.random((6, 6)) + 1.0
    pixels_1[0, 0] = np.nan  # a single bad voxel, inside label 1 only

    result = mc.get_correlation_manders_fold_gpu(pixels_1, pixels_2, masks, thr=15, use_gpu=True)
    expected = _manders_reference(pixels_1, pixels_2, masks, thr=15)

    # Label 2 has no NaN, so its coefficients must be the real, non-zero values.
    assert result[f"{mc.F_MANDERS_FORMAT}_1"][1] == pytest.approx(expected[f"{mc.F_MANDERS_FORMAT}_1"][1])
    assert result[f"{mc.F_MANDERS_FORMAT}_2"][1] == pytest.approx(expected[f"{mc.F_MANDERS_FORMAT}_2"][1])
    assert result[f"{mc.F_MANDERS_FORMAT}_1"][1] > 0.0
    assert result[f"{mc.F_MANDERS_FORMAT}_2"][1] > 0.0
