import numpy as np
import pytest

from bfs2.training.labelfree_oversample import centered_tile_starts


@pytest.mark.unit
def test_centered_tile_starts_puts_the_object_at_the_roi_midpoint():
    """The whole point: the object lands mid-crop, not wherever the grid happened to fall."""
    rng = np.random.default_rng(0)
    st = centered_tile_starts([(50.0, 200.0, 200.0)], (100, 400, 400), (64, 160, 160), 0, rng)[0]
    assert (50 - st[0], 200 - st[1], 200 - st[2]) == (32, 80, 80)


@pytest.mark.unit
def test_centered_tile_starts_clamps_objects_near_every_edge():
    rng = np.random.default_rng(0)
    sp, roi = (100, 400, 400), (64, 160, 160)
    for c in [(0.0, 0.0, 0.0), (99.0, 399.0, 399.0), (2.0, 5.0, 395.0)]:
        st = centered_tile_starts([c], sp, roi, 0, rng)[0]
        assert all(0 <= st[i] <= sp[i] - roi[i] for i in range(3)), (c, st)


@pytest.mark.unit
def test_centered_tile_starts_jitter_varies_repeat_visits():
    """Without jitter, every visit to one object yields a byte-identical crop -- memorisation."""
    rng = np.random.default_rng(1)
    sp, roi = (100, 400, 400), (64, 160, 160)
    got = {centered_tile_starts([(50.0, 200.0, 200.0)], sp, roi, 8, rng)[0] for _ in range(30)}
    assert len(got) > 5


@pytest.mark.unit
def test_centered_tile_starts_handles_roi_larger_than_volume():
    rng = np.random.default_rng(0)
    st = centered_tile_starts([(5.0, 5.0, 5.0)], (10, 10, 10), (64, 160, 160), 4, rng)[0]
    assert st == (0, 0, 0)


@pytest.mark.unit
def test_centered_tile_starts_is_empty_for_no_centroids():
    assert centered_tile_starts([], (100, 400, 400), (64, 160, 160), 8, np.random.default_rng(0)) == []


@pytest.mark.unit
def test_centered_tile_starts_clamping_decenters_shallow_objects():
    """The bug the padding fix exists for: clamping pins a near-face object to the crop edge."""
    rng = np.random.default_rng(0)
    # An object 10 planes from the coverslip, ROI 64 deep: centring wants start -22.
    clamped = centered_tile_starts([(10.0, 200.0, 200.0)], (200, 400, 400), (64, 160, 160), 0, rng)
    assert clamped[0][0] == 0
    # It therefore sits 10 planes into a 64-plane crop instead of at 32 -- off-centre by 22.
    assert 10 - clamped[0][0] != 32


@pytest.mark.unit
def test_centered_tile_starts_allow_pad_centers_shallow_objects():
    rng = np.random.default_rng(0)
    padded = centered_tile_starts(
        [(10.0, 200.0, 200.0)], (200, 400, 400), (64, 160, 160), 0, rng, allow_pad=True
    )
    assert padded[0][0] == -22          # overhangs the coverslip face
    assert 10 - padded[0][0] == 32      # object lands at the ROI centre


@pytest.mark.unit
def test_centered_tile_starts_allow_pad_also_overhangs_the_far_face():
    rng = np.random.default_rng(0)
    far = centered_tile_starts(
        [(195.0, 200.0, 200.0)], (200, 400, 400), (64, 160, 160), 0, rng, allow_pad=True
    )
    assert far[0][0] == 163             # 163 + 64 = 227 > 200, so it overhangs
    assert 195 - far[0][0] == 32


@pytest.mark.unit
def test_centered_tile_starts_allow_pad_leaves_interior_objects_untouched():
    """Objects that can already be centred must not move, or the fix changes every crop."""
    rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
    c = [(100.0, 200.0, 200.0)]
    assert centered_tile_starts(c, (200, 400, 400), (64, 160, 160), 4, rng_a) == centered_tile_starts(
        c, (200, 400, 400), (64, 160, 160), 4, rng_b, allow_pad=True
    )
