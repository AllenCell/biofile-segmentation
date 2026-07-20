"""Unit tests for 3D->2D training slice generation."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.training.slicing import iter_plane_slices, write_training_slices


def _labeled_volume(shape=(5, 16, 16)):
    img = np.random.randint(0, 255, shape, dtype=np.uint16)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[1:4, 2:8, 2:8] = 1
    mask[1:4, 10:14, 10:14] = 2
    return img, mask


@pytest.mark.unit
def test_iter_plane_slices_counts_per_plane():
    """Test that each plane yields the expected number of slices."""
    img, mask = _labeled_volume((5, 16, 16))
    yx = list(iter_plane_slices(img, mask, planes=("YX",)))
    yz = list(iter_plane_slices(img, mask, planes=("YZ",)))
    xz = list(iter_plane_slices(img, mask, planes=("XZ",)))

    assert len(yx) == 5  # one per Z
    assert len(yz) == 16  # one per X
    assert len(xz) == 16  # one per Y


@pytest.mark.unit
def test_iter_plane_slices_anisotropy_resizes_z():
    """Test that anisotropy upsamples the Z axis on YZ/XZ planes."""
    img, mask = _labeled_volume((5, 16, 16))
    yz = list(iter_plane_slices(img, mask, planes=("YZ",), anisotropy=2.0))
    # Z (5) scaled by 2.0 -> 10 rows; in-plane length stays 16
    assert yz[0][0].shape == (10, 16)
    assert yz[0][1].shape == (10, 16)


@pytest.mark.unit
def test_iter_plane_slices_multichannel_keeps_channel_axis():
    """Test that 4D (Z,C,Y,X) images yield (H,W,C) slices."""
    img = np.random.randint(0, 255, (5, 2, 16, 16), dtype=np.uint16)
    mask = np.zeros((5, 16, 16), dtype=np.uint16)
    mask[1:4, 2:8, 2:8] = 1
    yx = list(iter_plane_slices(img, mask, planes=("YX",)))
    assert yx[0][0].shape == (16, 16, 2)
    assert yx[0][1].shape == (16, 16)


@pytest.mark.unit
def test_iter_plane_slices_unknown_plane_raises():
    """Test that an unknown plane name raises."""
    img, mask = _labeled_volume()
    with pytest.raises(ValueError, match="Unknown plane"):
        list(iter_plane_slices(img, mask, planes=("ZZ",)))


@pytest.mark.unit
def test_write_training_slices_writes_image_and_mask_pairs(tmp_path):
    """Test that staged slices are written as image + mask TIFF pairs."""
    img, mask = _labeled_volume((5, 16, 16))
    n = write_training_slices(
        iter([("vol0", img, mask, None)]),
        tmp_path,
        planes=("YX",),
        min_objects_per_slice=2,
    )
    images = sorted(tmp_path.glob("vol0_*.tif"))
    masks = sorted(tmp_path.glob("vol0_*_masks.tif"))
    assert n > 0
    # Each kept slice produces one image and one mask file.
    assert len(masks) == n
    assert len(images) == 2 * n  # image + mask both match *.tif glob


@pytest.mark.unit
def test_write_training_slices_drops_empty_slices(tmp_path):
    """Test that slices below min_objects are dropped."""
    img = np.random.randint(0, 255, (5, 16, 16), dtype=np.uint16)
    mask = np.zeros((5, 16, 16), dtype=np.uint16)  # no objects
    n = write_training_slices(iter([("empty", img, mask, None)]), tmp_path, planes=("YX",), min_objects_per_slice=1)
    assert n == 0


@pytest.mark.unit
def test_write_training_slices_subsamples_per_volume(tmp_path):
    """Test that nimg_per_volume caps the number of slices kept."""
    img, mask = _labeled_volume((5, 16, 16))
    n = write_training_slices(
        iter([("v", img, mask, None)]),
        tmp_path,
        planes=("YX", "YZ", "XZ"),
        nimg_per_volume=3,
        min_objects_per_slice=1,
    )
    assert n == 3


def _graded_volume(per_z_counts):
    """Build a (Z,Y,X) volume where slice z has ``per_z_counts[z]`` labels."""
    z = len(per_z_counts)
    img = np.random.randint(0, 255, (z, 64, 64), dtype=np.uint16)
    mask = np.zeros((z, 64, 64), dtype=np.uint16)
    for zi, count in enumerate(per_z_counts):
        for j in range(count):
            r, c = divmod(j, 8)
            mask[zi, r * 8 : r * 8 + 4, c * 8 : c * 8 + 4] = j + 1
    return img, mask


@pytest.mark.unit
def test_write_training_slices_min_objects_filter_drops_sparse_slices(tmp_path):
    """Test that slices below min_objects_per_slice are dropped."""
    img, mask = _graded_volume([1, 5, 10])  # YX -> 3 slices with 1, 5, 10 objects
    n = write_training_slices(
        iter([("v", img, mask, None)]), tmp_path, planes=("YX",), min_objects_per_slice=5, max_objects_per_slice=0
    )
    assert n == 2  # drops the 1-object slice; keeps 5 and 10


@pytest.mark.unit
def test_write_training_slices_max_objects_filter_drops_dense_slices(tmp_path):
    """Test that slices above max_objects_per_slice are dropped."""
    img, mask = _graded_volume([1, 5, 10])
    n = write_training_slices(
        iter([("v", img, mask, None)]), tmp_path, planes=("YX",), min_objects_per_slice=1, max_objects_per_slice=6
    )
    assert n == 2  # keeps 1 and 5; drops 10


@pytest.mark.unit
def test_write_training_slices_object_range_keeps_only_in_range(tmp_path):
    """Test that a [min, max] object range keeps only in-range slices."""
    img, mask = _graded_volume([1, 5, 10])
    n = write_training_slices(
        iter([("v", img, mask, None)]), tmp_path, planes=("YX",), min_objects_per_slice=4, max_objects_per_slice=6
    )
    assert n == 1  # only the 5-object slice survives


@pytest.mark.unit
def test_write_training_slices_range_then_subsample(tmp_path):
    """Test that nimg_per_volume caps the count after the object-range filter."""
    img, mask = _graded_volume([5, 5, 5, 5, 5])  # all five slices in range
    n = write_training_slices(
        iter([("v", img, mask, None)]),
        tmp_path,
        planes=("YX",),
        min_objects_per_slice=4,
        max_objects_per_slice=6,
        nimg_per_volume=2,
    )
    assert n == 2  # five in-range slices capped to two


@pytest.mark.unit
def test_write_training_slices_skip_class_drops_matching_slices(tmp_path):
    """Test that slices satisfying a skip rule are dropped via the class map."""
    from bfs2.training.class_filter import parse_class_rule

    # YX -> 3 slices with 1, 5, 10 objects; all labels mapped to "apoptosis".
    img, mask = _graded_volume([1, 5, 10])
    label_class_map = dict.fromkeys(range(1, 11), "apoptosis")
    n = write_training_slices(
        iter([("v", img, mask, label_class_map)]),
        tmp_path,
        planes=("YX",),
        min_objects_per_slice=1,
        skip_rules=[parse_class_rule("apoptosis>3")],
    )
    assert n == 1  # only the 1-object slice survives (5 and 10 exceed apoptosis>3)


@pytest.mark.unit
def test_write_training_slices_boost_class_prioritizes_in_sample(tmp_path):
    """Test that boost-matching slices are sampled first under nimg_per_volume."""
    from bfs2.training.class_filter import parse_class_rule

    # Slices have 1, 5, 10 objects. Only labels on the 10-object slice are "metaphase".
    img, mask = _graded_volume([1, 5, 10])
    label_class_map = dict.fromkeys(range(1, 11), "interphase")
    # The 10-object slice (z=2) uses labels 1..10; mark a few as metaphase so its
    # count >= 2 while the sparse slices (1, 5 objects) cannot reach 2 metaphase.
    label_class_map[9] = "metaphase"
    label_class_map[10] = "metaphase"

    written = []
    for _ in range(8):
        out = tmp_path / f"run_{_}"
        write_training_slices(
            iter([("v", img, mask, label_class_map)]),
            out,
            planes=("YX",),
            min_objects_per_slice=1,
            nimg_per_volume=1,
            boost_rules=[parse_class_rule("metaphase>=2")],
            seed=_,
        )
        # The single kept slice should be the 10-object (metaphase-rich) one.
        kept_mask = sorted(out.glob("v_*_masks.tif"))[0]
        written.append(int(tifffile.imread(str(kept_mask)).max()))
    assert all(n == 10 for n in written)  # priority slice always chosen


@pytest.mark.unit
def test_write_training_slices_relabels_sequentially(tmp_path):
    """Test that written masks are relabelled to connected components."""
    img, mask = _labeled_volume((5, 16, 16))
    write_training_slices(iter([("v", img, mask, None)]), tmp_path, planes=("YX",), min_objects_per_slice=2)
    a_mask = sorted(tmp_path.glob("v_*_masks.tif"))[0]
    labels = np.unique(tifffile.imread(str(a_mask)))
    # background + 2 sequential labels
    assert set(labels.tolist()) == {0, 1, 2}
