"""Fiducial beads must be rejected before they become tracks.

Numbers come from T0260 of the annotated lattice series (235 objects): the
phagocytosed bead measured p99 = 53899 and 218 um3 against a population median
p99 of 9645 and median volume 839 um3.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.segmentation.hot_speck import find_hot_specks, remove_hot_specks

VOX3 = 0.14499219272808386**3


def _scene(bead_p99=53899, bead_voxels=None, n_nuclei=6):
    """Nuclei at p99 9645 / 839 um3, plus one small object at p99 53899.

    Intensities are uniform per object so each object's p99 IS the value named --
    a small bright tail would sit below the 99th percentile and not register,
    which is what made the first version of this fixture lie.
    """
    nuc_voxels = int(839 / VOX3)
    bead_voxels = bead_voxels if bead_voxels is not None else int(218 / VOX3)
    total = n_nuclei * nuc_voxels + bead_voxels + 10
    masks = np.zeros(total, dtype=np.uint16)
    image = np.zeros(total, dtype=np.uint16)
    x = 0
    for lid in range(1, n_nuclei + 1):
        masks[x : x + nuc_voxels] = lid
        image[x : x + nuc_voxels] = 9645
        x += nuc_voxels
    bead_id = n_nuclei + 1
    masks[x : x + bead_voxels] = bead_id
    image[x : x + bead_voxels] = bead_p99
    return masks, image, bead_id


@pytest.mark.unit
def test_the_real_bead_is_detected():
    masks, image, bead_id = _scene()
    assert find_hot_specks(masks, image, VOX3) == [bead_id]


@pytest.mark.unit
def test_nuclei_are_never_rejected():
    masks, image, bead_id = _scene()
    specks = find_hot_specks(masks, image, VOX3)
    assert all(s == bead_id for s in specks)


@pytest.mark.unit
def test_a_bright_object_of_nuclear_size_is_kept():
    """Brightness alone must not reject a genuinely bright mitotic nucleus."""
    masks, image, bead_id = _scene(bead_voxels=int(900 / VOX3))
    assert find_hot_specks(masks, image, VOX3) == []


@pytest.mark.unit
def test_a_small_dim_object_is_kept():
    """Smallness alone is debris or a fragment -- other rules own that."""
    masks, image, bead_id = _scene(bead_p99=9000)  # dimmer than the nuclei
    assert find_hot_specks(masks, image, VOX3) == []


@pytest.mark.unit
def test_the_threshold_is_relative_to_the_frame_not_absolute():
    """A dimmer acquisition must still flag its own outlier.

    An absolute 50000 cut would silently stop working when gain or exposure
    changes; every value here is a tenth of the measured scene.
    """
    masks, image, bead_id = _scene()
    assert find_hot_specks(masks, (image // 10).astype(np.uint16), VOX3) == [bead_id]


@pytest.mark.unit
def test_disabled_at_zero():
    masks, image, _ = _scene()
    assert find_hot_specks(masks, image, VOX3, brightness_factor=0) == []


@pytest.mark.unit
def test_mismatched_shapes_are_refused_not_guessed():
    masks, image, _ = _scene()
    assert find_hot_specks(masks, image[:-5], VOX3) == []


@pytest.mark.unit
def test_too_few_objects_to_have_a_population():
    masks = np.array([0, 1, 1, 0, 2, 2], dtype=np.uint16)
    image = np.array([0, 9, 9, 0, 60000, 60000], dtype=np.uint16)
    assert find_hot_specks(masks, image, VOX3) == []


@pytest.mark.unit
def test_removal_erases_only_the_speck():
    masks, image, bead_id = _scene()
    before = {int(lab): int((masks == lab).sum()) for lab in np.unique(masks) if lab}

    out, removed = remove_hot_specks(masks, image, VOX3)

    assert removed == [bead_id]
    assert int((out == bead_id).sum()) == 0
    for lid, n in before.items():
        if lid != bead_id:
            assert int((out == lid).sum()) == n, f"label {lid} was disturbed"
    assert int((masks == bead_id).sum()) > 0, "the caller's array must not be mutated"


@pytest.mark.unit
def test_vectorized_result_matches_the_per_label_reference():
    """The vectorized path must reproduce np.percentile per label exactly.

    The original implementation scanned the whole volume once per label (55.5 s
    per real lattice frame); the replacement sorts foreground voxels once. This
    compares both on random data with ragged label sizes and random intensities.
    """
    rng = np.random.default_rng(7)
    masks = rng.integers(0, 40, size=(20, 30, 30)).astype(np.uint16)
    image = rng.integers(0, 60000, size=masks.shape).astype(np.uint16)
    bright_ids = [5, 11, 23]
    for b in bright_ids:
        image[masks == b] = rng.integers(55000, 65000, size=int((masks == b).sum())).astype(np.uint16)

    def reference(m, img, vox3, factor=3.0, max_um3=600.0, pct=99.0):
        ids = [int(i) for i in np.unique(m) if i]
        p = {i: float(np.percentile(img[m == i], pct)) for i in ids}
        v = {i: int((m == i).sum()) * vox3 for i in ids}
        thr = factor * float(np.median(list(p.values())))
        return sorted(i for i in ids if p[i] >= thr and v[i] < max_um3)

    for vox3, factor in ((VOX3, 3.0), (1.0, 1.5), (0.5, 1.1)):
        assert find_hot_specks(masks, image, vox3, brightness_factor=factor, max_volume_um3=1e9) == reference(
            masks, image, vox3, factor=factor, max_um3=1e9
        ), (vox3, factor)
