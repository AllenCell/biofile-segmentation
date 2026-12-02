"""Unit tests for phenotype (mitotic) oversampling of label-free training tiles."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from bfs2.training.class_filter import ClassRule
from bfs2.training.labelfree_oversample import (
    build_oversampled_order,
    class_weight_volume,
    is_oversample_tile,
    object_centroids,
    resolve_predictions_csv,
    tile_class_counts,
)


@pytest.mark.unit
def test_object_centroids_simple_blocks_returns_geometric_centers():
    """Test that object_centroids returns the geometric center of each label block."""
    mask = np.zeros((4, 4, 4), dtype=np.int32)
    # Label 1: a 2x2x2 block at the origin corner -> centroid (0.5, 0.5, 0.5).
    mask[0:2, 0:2, 0:2] = 1
    # Label 2: a single voxel at (3, 3, 3) -> centroid (3, 3, 3).
    mask[3, 3, 3] = 2

    centroids = object_centroids(mask)

    assert set(centroids) == {1, 2}
    assert centroids[1] == pytest.approx((0.5, 0.5, 0.5))
    assert centroids[2] == pytest.approx((3.0, 3.0, 3.0))


@pytest.mark.unit
def test_object_centroids_empty_mask_returns_empty_dict():
    """Test that object_centroids returns an empty dict for an all-zero mask."""
    assert object_centroids(np.zeros((3, 3, 3), dtype=np.int32)) == {}


@pytest.mark.unit
def test_boundary_weight_volume_emphasizes_rims():
    """boundary_weight_volume is ~1 in flat interior/background and >1 on instance boundaries."""
    from bfs2.training.labelfree_oversample import boundary_weight_volume

    mask = np.zeros((1, 12, 12), dtype=np.int32)
    mask[0, 3:9, 3:9] = 1  # one 6x6 object
    w = boundary_weight_volume(mask, alpha=3.0, sigma=1.0)
    assert w.shape == mask.shape
    assert w.min() >= 1.0  # weight is 1 + alpha*blur(boundary>=0), never below 1
    assert w.min() == pytest.approx(1.0, abs=0.05)  # far background ~ 1.0 (small Gaussian tail)
    assert w.max() > 1.5  # boundary voxels are up-weighted
    # a voxel on the object edge is heavier than a voxel deep in background
    assert w[0, 3, 3] > w[0, 0, 0]
    # all-zero mask -> uniform weight 1.0 (no boundaries)
    flat = boundary_weight_volume(np.zeros((1, 5, 5), dtype=np.int32))
    assert np.allclose(flat, 1.0)


@pytest.mark.unit
def test_object_centroids_matches_bruteforce_reference():
    """The memory-light per-plane impl must equal a direct per-label coordinate mean.

    Guards the np.indices -> per-plane-bincount rewrite: random multi-label volume, sparse
    labels, and a non-contiguous (transposed) input all match the brute-force centroid.
    """
    rng = np.random.default_rng(0)
    mask = rng.integers(0, 6, size=(5, 7, 9), dtype=np.int32)  # labels 0..5, label 0 = background

    def brute(m):
        out = {}
        for label in range(1, int(m.max()) + 1):
            zz, yy, xx = np.where(m == label)
            if zz.size:
                out[label] = (float(zz.mean()), float(yy.mean()), float(xx.mean()))
        return out

    got = object_centroids(mask)
    ref = brute(mask)
    assert set(got) == set(ref)
    for label in ref:
        assert got[label] == pytest.approx(ref[label])

    # Non-contiguous input (transpose) must still give correct centroids for its own shape.
    tm = np.ascontiguousarray(mask).transpose(1, 0, 2)
    got_t = object_centroids(np.asfortranarray(tm))
    ref_t = brute(tm)
    assert set(got_t) == set(ref_t)
    for label in ref_t:
        assert got_t[label] == pytest.approx(ref_t[label])


@pytest.mark.unit
def test_tile_class_counts_counts_only_centroids_inside_tile():
    """Test that tile_class_counts counts objects whose centroid is inside the tile."""
    centroids = {
        1: (1.0, 1.0, 1.0),  # inside  [0,4)
        2: (1.0, 1.0, 5.0),  # outside (x=5 >= 4)
        3: (3.9, 3.9, 3.9),  # inside  (just under the upper edge)
    }
    label_class_map = {1: "mitotic", 2: "mitotic", 3: "interphase"}

    counts = tile_class_counts(centroids, label_class_map, start=(0, 0, 0), roi=(4, 4, 4))

    assert counts == Counter({"mitotic": 1, "interphase": 1})


@pytest.mark.unit
def test_tile_class_counts_half_open_upper_edge_excluded():
    """Test that an object exactly on the upper tile boundary is excluded (half-open)."""
    centroids = {1: (0.0, 0.0, 4.0)}  # x == start+roi -> excluded
    counts = tile_class_counts(centroids, {1: "mitotic"}, start=(0, 0, 0), roi=(4, 4, 4))
    assert counts == Counter()


@pytest.mark.unit
def test_is_oversample_tile_non_interphase_object_triggers():
    """Test that a single non-interphase object marks the tile for oversampling."""
    counts = Counter({"interphase": 5, "mitotic": 1})
    assert is_oversample_tile(counts, interphase_class="interphase", rules=[]) is True


@pytest.mark.unit
def test_is_oversample_tile_interphase_excluded_case_insensitive():
    """Test that interphase-only tiles are not oversampled (case-insensitive match)."""
    counts = Counter({"Interphase": 10})
    assert is_oversample_tile(counts, interphase_class="INTERPHASE", rules=[]) is False


@pytest.mark.unit
def test_is_oversample_tile_rule_triggers_even_without_other_classes():
    """Test that a satisfied class rule marks the tile even with only interphase counts."""
    counts = Counter({"interphase": 3})
    rule = (ClassRule(class_name="interphase", op=">=", threshold=2), 0.3)
    assert is_oversample_tile(counts, interphase_class="interphase", rules=[rule]) is True


@pytest.mark.unit
def test_build_oversampled_order_no_oversample_tiles_returns_shuffled_permutation():
    """Test that the order is a plain shuffled permutation when no tiles are oversampled."""
    flags = [False, False, False, False, False]
    rng = np.random.default_rng(0)
    order = build_oversampled_order(flags, target_fraction=0.5, rng=rng)
    assert sorted(order) == list(range(5))


@pytest.mark.unit
def test_build_oversampled_order_zero_target_returns_permutation():
    """Test that target_fraction <= 0 yields a plain permutation (no duplication)."""
    flags = [True, False, True, False]
    rng = np.random.default_rng(0)
    order = build_oversampled_order(flags, target_fraction=0.0, rng=rng)
    assert sorted(order) == list(range(4))


@pytest.mark.unit
def test_build_oversampled_order_hits_target_fraction_within_tolerance():
    """Test that the achieved oversample fraction matches the target over many draws."""
    # 2 oversample tiles, 18 common tiles.
    flags = [i < 2 for i in range(20)]
    over = set(range(2))
    target = 0.3
    rng = np.random.default_rng(42)

    epoch_len = len(flags)
    fractions = []
    for _ in range(400):
        order = build_oversampled_order(flags, target_fraction=target, rng=rng)
        draw = order[:epoch_len]
        frac = sum(1 for i in draw if i in over) / epoch_len
        fractions.append(frac)

    assert np.mean(fractions) == pytest.approx(target, abs=0.05)


@pytest.mark.unit
def test_resolve_predictions_csv_prefers_explicit(tmp_path):
    """Test that an existing explicit predictions CSV is returned unchanged."""
    explicit = tmp_path / "preds.csv"
    explicit.write_text("scene_id,object_id\n", encoding="utf-8")
    assert resolve_predictions_csv(tmp_path, explicit) == explicit


@pytest.mark.unit
def test_resolve_predictions_csv_falls_back_to_newest(tmp_path):
    """Test that the newest classifier_predictions/*/predictions.csv is chosen."""
    root = tmp_path / "classifier_predictions"
    old = root / "v1"
    new = root / "v2"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    (old / "predictions.csv").write_text("a\n", encoding="utf-8")
    new_csv = new / "predictions.csv"
    new_csv.write_text("b\n", encoding="utf-8")

    import os

    os.utime(old / "predictions.csv", (1, 1))
    os.utime(new_csv, (2, 2))

    assert resolve_predictions_csv(tmp_path, None) == new_csv


@pytest.mark.unit
def test_resolve_predictions_csv_missing_returns_none(tmp_path):
    """Test that a missing predictions directory resolves to None."""
    assert resolve_predictions_csv(tmp_path, None) is None


@pytest.mark.unit
def test_class_weight_volume_identity_when_no_active_weight():
    """All-1.0 or empty weights return exact ones, so the default-off path changes nothing."""
    mask = np.array([[[0, 1], [2, 2]]], dtype=np.int32)
    classes = {1: "metaphase", 2: "interphase"}
    assert np.array_equal(class_weight_volume(mask, classes, {}), np.ones(mask.shape, np.float32))
    assert np.array_equal(class_weight_volume(mask, classes, {"metaphase": 1.0}), np.ones(mask.shape, np.float32))


@pytest.mark.unit
def test_class_weight_volume_weights_listed_classes_case_insensitively():
    """Voxels of listed classes take their multiplier; background and unlisted labels stay 1."""
    mask = np.array([[[0, 1], [2, 3]]], dtype=np.int32)
    classes = {1: "Metaphase", 2: "interphase", 3: "anaphase"}
    w = class_weight_volume(mask, classes, {"metaphase": 3.0, "ANAPHASE": 5.0})
    assert w.dtype == np.float32
    assert w.tolist() == [[[1.0, 3.0], [1.0, 5.0]]]
