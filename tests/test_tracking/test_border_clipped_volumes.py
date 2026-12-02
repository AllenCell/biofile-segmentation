"""A volume measured on a nucleus cut by the edge of the imaged volume is a lower bound.

Volume tests that such a nucleus can fail only by looking too SMALL are no evidence,
and the end of the recording truncates a track the same way the image edge truncates
a nucleus. Taken from CTC Fluo-N3DH-SIM+, where detections are the ground truth:

* every one of the seven ratio > 4 GT links on sequence 02 (x4.0 to x497, all
  sub-micron moves) starts from a sliver on the x or y face -- a nucleus sliding
  into the field of view -- and the growth gate broke six of them;
* the one missed division on sequence 01 has a 5 um3 sliver of a daughter at the y
  face beside its 73 um3 sister;
* the one division in the last frame of sequence 02 lost both daughters to the
  short-daughter filter, whose daughters could not have been longer than one frame.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking import mitosis_detection
from bfs2.tracking.nucleus_tracker import Nucleus, _border_labels, extract_nuclei_from_mask
from bfs2.tracking.plausibility_gates import check_plausible_link
from bfs2.tracking.track_postprocessing import clean_mitotic_lineages

DIAM, RADIUS, JUMP, ZSTEP, ZSCALE = 80.0, 66.0, 1.8, 10.0, 1.0


def _n(area, centroid=(50.0, 50.0, 50.0), touches_border=False, tp=0, track_id=None):
    n = Nucleus(label_id=1, mask=None, timepoint=tp, centroid=centroid, area=area)
    n.touches_border = touches_border
    n.volume_um3 = area * 0.003048
    n.track_id = track_id
    return n


@pytest.mark.unit
def test_extraction_flags_nuclei_cut_by_the_volume_edge():
    mask = np.zeros((10, 40, 40), dtype=np.uint16)
    mask[3:6, 10:15, 10:15] = 1  # interior
    mask[3:6, 0:4, 20:25] = 2  # on the y face
    mask[3:6, 20:25, 36:40] = 3  # on the x face
    mask[0:3, 20:25, 10:15] = 4  # on the z face

    flags = {n.label_id: n.touches_border for n in extract_nuclei_from_mask(mask, timepoint=0)}

    assert flags == {1: False, 2: True, 3: True, 4: True}


@pytest.mark.unit
def test_border_labels_on_the_host_array():
    """The CPU path's helper, whichever path extraction took on this machine."""
    mask = np.zeros((10, 40, 40), dtype=np.uint16)
    mask[3:6, 10:15, 10:15] = 1
    mask[9, 20:25, 20:25] = 2

    assert _border_labels(mask, np) == {2}


@pytest.mark.unit
def test_a_single_plane_axis_is_not_a_truncation():
    """Every object of a 2-D frame touches its only z plane; that clips nothing."""
    mask = np.zeros((40, 40), dtype=np.uint16)
    mask[10:15, 10:15] = 1

    (nucleus,) = extract_nuclei_from_mask(mask, timepoint=0)

    assert nucleus.touches_border is False


@pytest.mark.unit
def test_a_nucleus_sliding_into_the_field_of_view_may_grow_past_the_gate():
    """SIM+ 02 gt 170: 0.01 -> 6.21 um3 while entering at the y face (x497)."""
    sliver = _n(40, touches_border=True)
    grown = _n(19_870, centroid=(50.0, 51.0, 50.0), touches_border=True)

    assert check_plausible_link(sliver, grown, DIAM, RADIUS, JUMP, ZSTEP, ZSCALE) is True


@pytest.mark.unit
def test_interior_debris_is_still_not_linked_into_a_nucleus():
    """The lattice debris case (26 -> 894 um3) is untouched away from the edge."""
    assert check_plausible_link(_n(8_530), _n(293_300), DIAM, RADIUS, JUMP, ZSTEP, ZSCALE) is False


@pytest.mark.unit
def test_a_clipped_current_nucleus_does_not_exempt_an_interior_predecessor():
    """Only the PREVIOUS volume being a lower bound makes the ratio meaningless."""
    debris = _n(8_530)
    nucleus_at_edge = _n(293_300, touches_border=True)

    assert check_plausible_link(debris, nucleus_at_edge, DIAM, RADIUS, JUMP, ZSTEP, ZSCALE) is False


def _division(newborn_clipped: bool):
    """SIM+ 01 gt 43 -> 84 + 83 at T130, in voxels at 0.2 x 0.125 x 0.125 um."""
    parent = _n(43_008, centroid=(30.0, 630.0, 300.0), tp=129, track_id=31)  # 134 um3
    cont = _n(23_456, centroid=(30.0, 626.0, 300.0), tp=130, track_id=31)  # 73 um3
    newborn = _n(1_600, centroid=(30.0, 641.0, 306.0), touches_border=newborn_clipped, tp=130, track_id=54)  # 5 um3
    tracks = {31: [parent, cont], 54: [newborn]}
    container = [900]
    n = mitosis_detection.detect_division_by_splitting(
        [parent], [cont, newborn], tracks, {}, container, search_radius=70.0, z_scale=1.6
    )
    return n, parent, cont, newborn


@pytest.mark.unit
def test_a_daughter_clipped_by_the_edge_is_still_a_daughter():
    n, parent, cont, newborn = _division(newborn_clipped=True)

    assert n == 1
    assert cont.parent_id == 31 and newborn.parent_id == 31
    assert sorted(parent.children_ids) == sorted([cont.track_id, newborn.track_id])


@pytest.mark.unit
def test_the_same_small_newborn_away_from_the_edge_is_not_a_daughter():
    """Unclipped, 5 um3 beside 73 um3 fails conservation and the sister ratio."""
    n, parent, cont, _ = _division(newborn_clipped=False)

    assert n == 0
    assert cont.track_id == 31
    assert not parent.children_ids


def _lineage(daughter_timepoints):
    parent = _n(2000, tp=10, track_id=100)
    parent.children_ids = [101, 102]
    tracks = {100: [parent]}
    for tid, tps in zip((101, 102), daughter_timepoints, strict=True):
        tracks[tid] = [_n(1000, tp=t, track_id=tid) for t in tps]
        tracks[tid][0].parent_id = 100
    tracks[200] = [_n(1000, tp=t, track_id=200) for t in range(0, 12)]  # series ends at t=11
    return tracks


@pytest.mark.unit
def test_daughters_born_in_the_last_frame_are_kept():
    tracks = _lineage([[11], [11]])

    stats = clean_mitotic_lineages(tracks, min_daughter_track_length=2)

    assert stats["removed_short"] == 0
    assert tracks[101][0].parent_id == 100 and tracks[102][0].parent_id == 100
    assert sorted(tracks[100][0].children_ids) == [101, 102]


@pytest.mark.unit
def test_a_short_daughter_that_ends_before_the_last_frame_is_still_detached():
    tracks = _lineage([[11], [11]])
    tracks[200] = [_n(1000, tp=t, track_id=200) for t in range(0, 14)]  # series runs to t=13

    stats = clean_mitotic_lineages(tracks, min_daughter_track_length=2)

    assert stats["removed_short"] == 2
    assert tracks[101][0].parent_id is None


@pytest.mark.unit
def test_extraction_records_each_nucleus_slice_range():
    mask = np.zeros((10, 40, 40), dtype=np.uint16)
    mask[3:6, 10:15, 10:15] = 1
    mask[0:9, 20:25, 20:25] = 2

    ranges = {n.label_id: n.z_range for n in extract_nuclei_from_mask(mask, timepoint=0)}

    assert ranges == {1: (3, 5), 2: (0, 8)}


@pytest.mark.unit
def test_label_z_ranges_on_the_host_array():
    from bfs2.tracking.nucleus_tracker import _label_z_ranges

    mask = np.zeros((6, 8, 8), dtype=np.uint16)
    mask[1:4, 0:2, 0:2] = 1
    mask[5, 4:6, 4:6] = 3
    z, _, _ = np.nonzero(mask)
    zmin, zmax = _label_z_ranges(mask[mask > 0], z, 3, np)
    assert (zmin[1], zmax[1], zmin[3], zmax[3]) == (1, 3, 5, 5)
