"""A link must conserve volume, not just geometry.

`check_plausible_link` gated on displacement and z-step only, so a piece of
apoptotic debris sitting beside a telophase nucleus could be linked into it.
Annotated on the lattice H2B series as tracks whose volume jumps from 26-48 um3
to 459-1569 um3 in a single frame (ratios 3.5 to 33.7), against a p99.9 of 2.85
over 38,107 genuine links.
"""

from __future__ import annotations

import pytest

from bfs2.tracking.nucleus_tracker import Nucleus
from bfs2.tracking.plausibility_gates import check_plausible_link

DIAM, RADIUS, JUMP, ZSTEP, ZSCALE = 80.0, 66.0, 1.8, 10.0, 1.0


def _n(area, centroid=(50.0, 50.0, 50.0)):
    return Nucleus(label_id=1, mask=None, timepoint=0, centroid=centroid, area=area)


def _check(a, b, **kw):
    return check_plausible_link(a, b, DIAM, RADIUS, JUMP, ZSTEP, ZSCALE, **kw)


@pytest.mark.unit
def test_debris_is_not_linked_into_a_nucleus():
    """26 um3 -> 894 um3 in one frame (annotated track 350, ratio 33.7)."""
    assert _check(_n(8_530), _n(293_300)) is False


@pytest.mark.unit
@pytest.mark.parametrize("ratio", [7.85, 10.42, 10.49, 10.74, 33.74])
def test_the_large_annotated_debris_jumps_are_rejected(ratio):
    """Five of the seven annotated apoptotic-debris tracks."""
    assert _check(_n(100_000), _n(int(100_000 * ratio))) is False


@pytest.mark.unit
def test_a_debris_jump_below_the_gate_is_knowingly_allowed():
    """The sixth debris track jumps by 3.54x and is NOT caught -- by design.

    The gate cannot go below ~3 without reaching the 2.0-2.2 band where a real
    division's continuation half lives, and breaking division detection to catch
    one more debris link is the wrong trade. This documents the cost rather than
    hiding it: volume alone does not separate this case, and an intensity or
    phenotype signal is what would.
    """
    assert _check(_n(100_000), _n(354_000)) is True


@pytest.mark.unit
def test_a_divisions_continuation_half_still_links():
    """CRITICAL: the parent loses ~53% of its volume at a division (ratio ~2.1).

    Division detection runs AFTER assignment and needs that continuation to
    exist, so a gate tight enough to reject it would silently break the fix it
    is shipped beside.
    """
    assert _check(_n(216_995), _n(124_900)) is True  # the real T0104 division


@pytest.mark.unit
@pytest.mark.parametrize("ratio", [1.02, 1.08, 1.44, 1.76, 2.85])
def test_ordinary_links_are_untouched(ratio):
    """Median, p90, p99, p99.5 and p99.9 of 38,107 real consecutive-frame links."""
    assert _check(_n(100_000), _n(int(100_000 * ratio))) is True


@pytest.mark.unit
def test_the_gate_is_disabled_at_zero_and_none():
    """Both sentinels restore the previous geometry-only behaviour."""
    assert _check(_n(1_000), _n(500_000), max_volume_ratio=0) is True
    assert _check(_n(1_000), _n(500_000), max_volume_ratio=None) is True


@pytest.mark.unit
def test_a_missing_area_does_not_reject_the_link():
    """Area is optional on a Nucleus; absent volume must not fail the gate."""
    assert _check(_n(0), _n(100_000)) is True


@pytest.mark.unit
def test_distance_still_rejects_independently_of_volume():
    """The new gate must not have replaced the displacement check."""
    assert _check(_n(100_000), _n(100_000, centroid=(50.0, 50.0, 900.0))) is False


@pytest.mark.unit
@pytest.mark.parametrize("ratio", [5.3, 36.9, 230.5])
def test_a_condensing_nucleus_still_links(ratio):
    """A nucleus that shrinks in place is the same nucleus.

    Ratios of real Fluo-N3DH-SIM+ 02 links (GT 48, 48, 52) whose centroid moved
    under 1.2 um. The symmetric gate turned each into a new track.
    """
    assert _check(_n(int(100_000 * ratio)), _n(100_000)) is True
