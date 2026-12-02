"""The fragment merger ships in bfs2.segmentation.fragment_merge but was reachable
only through `bfs merge-fragments` -- no CSV parameter, no widget, and no call from
the segment stage. These pin the wiring that makes it usable from a normal run.
"""

import numpy as np
import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.segmentation.orchestrator import apply_fragment_merge

VOXEL = 0.14499219272808386


def _two_blobs():
    masks = np.zeros((6, 12, 12), dtype=np.uint16)
    masks[1:4, 1:5, 1:5] = 1
    masks[1:4, 7:11, 7:11] = 2
    return masks


@pytest.mark.unit
def test_merge_is_a_no_op_until_the_toggle_is_set():
    """An existing project's masks must be bit-identical until the user opts in."""
    masks = _two_blobs()
    assert np.array_equal(apply_fragment_merge(masks, {}, "nuclei"), masks)
    assert np.array_equal(apply_fragment_merge(masks, {"seg_merge_fragments": "false"}), masks)


@pytest.mark.unit
def test_none_masks_pass_through():
    assert apply_fragment_merge(None, {"seg_merge_fragments": "true"}) is None


@pytest.mark.unit
def test_toggle_on_invokes_the_shipped_merger(monkeypatch):
    seen = {}

    def fake(masks, **kwargs):
        seen.update(kwargs)

        class _A:
            @staticmethod
            def as_dict():
                return {
                    "labels_in": 2,
                    "labels_out": 1,
                    "rule_a_merges": 1,
                    "rule_b_merges": 0,
                    "rule_c_merges": 0,
                    "rule_d_merges": 0,
                    "labels_filtered": 0,
                }

        return masks, _A()

    import bfs2.segmentation.fragment_merge as fm

    monkeypatch.setattr(fm, "merge_oversegmented_nuclei", fake)
    apply_fragment_merge(_two_blobs(), {"seg_merge_fragments": "true"}, "nuclei")
    assert seen["min_volume_abs"] == 0, "no floor requested -> no volume filter"


@pytest.mark.unit
def test_min_volume_um3_is_converted_to_voxels(monkeypatch):
    """The CSV carries um^3 so one value works across sampling; the merger takes voxels."""
    seen = {}

    def fake(masks, **kwargs):
        seen.update(kwargs)

        class _A:
            @staticmethod
            def as_dict():
                return {
                    "labels_in": 2,
                    "labels_out": 2,
                    "rule_a_merges": 0,
                    "rule_b_merges": 0,
                    "rule_c_merges": 0,
                    "rule_d_merges": 0,
                    "labels_filtered": 1,
                }

        return masks, _A()

    import bfs2.segmentation.fragment_merge as fm

    monkeypatch.setattr(fm, "merge_oversegmented_nuclei", fake)
    apply_fragment_merge(
        _two_blobs(),
        {
            "seg_merge_fragments": "true",
            "seg_merge_min_volume_um3": "150",
            "voxel_xy_um": str(VOXEL),
            "voxel_z_um": str(VOXEL),
        },
    )
    assert seen["min_volume_abs"] == round(150.0 / VOXEL**3)


@pytest.mark.unit
def test_a_requested_floor_without_voxel_sampling_raises():
    """Silently skipping the filter would publish debris as nuclei, undetectably."""
    with pytest.raises(ValueError):
        apply_fragment_merge(_two_blobs(), {"seg_merge_fragments": "true", "seg_merge_min_volume_um3": "150"})


@pytest.mark.unit
def test_blank_floor_is_treated_as_no_floor():
    """A registered-but-blank CSV cell reads as "", which must not raise."""
    masks = _two_blobs()
    out = apply_fragment_merge(masks, {"seg_merge_fragments": "true", "seg_merge_min_volume_um3": ""}, "nuclei")
    assert out is not None


@pytest.mark.unit
@pytest.mark.parametrize("key", ["seg_merge_fragments", "seg_merge_min_volume_um3"])
def test_params_are_registered(key):
    """An unregistered widget-mirrored param is deleted on every GUI save."""
    assert any(row["Parameter"] == key for row in DEFAULT_PARAMS), f"{key} missing from DEFAULT_PARAMS"


@pytest.mark.unit
@pytest.mark.parametrize("key", ["seg_merge_fragments", "seg_merge_min_volume_um3"])
def test_params_are_collected_from_the_segment_page(key):
    from bfs2.ui.streamlit_app import widget_collectors

    src = widget_collectors.__file__
    with open(src, encoding="utf-8") as fh:
        assert f'"{key}"' in fh.read(), f"{key} not collected -> the widget would not persist"


def _touching_halves():
    """Two elongated halves sharing a broad face: contact fraction ~0.18.

    Deliberately between Rule D's 0.10 gate and the other rules' 0.20, which is
    the regime real anaphase/telophase pieces occupy (measured 0.11-0.19).
    """
    masks = np.zeros((10, 20, 20), dtype=np.uint16)
    masks[2:8, 2:10, 2:18] = 1
    masks[2:8, 10:18, 2:18] = 2
    return masks


@pytest.mark.unit
def test_rule_d_is_off_by_default():
    from bfs2.segmentation.fragment_merge import merge_oversegmented_nuclei

    masks = _touching_halves()
    out, audit = merge_oversegmented_nuclei(masks, use_gpu=False)
    assert audit.as_dict()["rule_d_merges"] == 0
    assert len(np.unique(out)) - 1 == 2, "a zero ceiling must leave existing behaviour unchanged"


@pytest.mark.unit
def test_rule_d_merges_halves_that_together_are_too_small_to_be_two_nuclei():
    from bfs2.segmentation.fragment_merge import merge_oversegmented_nuclei

    out, audit = merge_oversegmented_nuclei(_touching_halves(), union_volume_max=10**9, use_gpu=False)
    assert audit.as_dict()["rule_d_merges"] == 1
    assert len(np.unique(out)) - 1 == 1


@pytest.mark.unit
def test_rule_d_respects_the_volume_ceiling():
    """Above the ceiling the pair must survive -- that is what protects real nuclei."""
    from bfs2.segmentation.fragment_merge import merge_oversegmented_nuclei

    out, audit = merge_oversegmented_nuclei(_touching_halves(), union_volume_max=10, use_gpu=False)
    assert audit.as_dict()["rule_d_merges"] == 0
    assert len(np.unique(out)) - 1 == 2


@pytest.mark.unit
def test_rule_d_ceiling_applies_to_the_merged_component_not_each_pair():
    """A-B then B-C each fit under the ceiling; the A-B-C result must not exceed it."""
    from bfs2.segmentation.fragment_merge import merge_oversegmented_nuclei

    masks = np.zeros((10, 24, 20), dtype=np.uint16)
    masks[2:8, 2:8, 2:18] = 1
    masks[2:8, 8:14, 2:18] = 2
    masks[2:8, 14:20, 2:18] = 3  # 576 voxels each: a pair is 1152, all three 1728
    out, audit = merge_oversegmented_nuclei(masks, union_volume_max=1200, use_gpu=False)
    assert audit.as_dict()["rule_d_merges"] == 1
    assert len(np.unique(out)) - 1 == 2
    assert np.bincount(out.ravel())[1:].max() <= 1200


@pytest.mark.unit
def test_rule_d_has_a_looser_contact_gate_than_the_other_rules():
    """0.20 (the shared gate) would reject the 0.11-0.19 band real pieces occupy."""
    from bfs2.segmentation.fragment_merge import merge_oversegmented_nuclei

    masks = _touching_halves()
    _, strict = merge_oversegmented_nuclei(
        masks, union_volume_max=10**9, union_contact_fraction_min=0.20, use_gpu=False
    )
    _, loose = merge_oversegmented_nuclei(masks, union_volume_max=10**9, union_contact_fraction_min=0.10, use_gpu=False)
    assert strict.as_dict()["rule_d_merges"] == 0
    assert loose.as_dict()["rule_d_merges"] == 1


@pytest.mark.unit
def test_union_ceiling_um3_is_converted_to_voxels(monkeypatch):
    seen = {}

    def fake(masks, **kwargs):
        seen.update(kwargs)

        class _A:
            @staticmethod
            def as_dict():
                return {
                    "labels_in": 2,
                    "labels_out": 1,
                    "rule_a_merges": 0,
                    "rule_b_merges": 0,
                    "rule_c_merges": 0,
                    "rule_d_merges": 0,
                    "labels_filtered": 0,
                }

        return masks, _A()

    import bfs2.segmentation.fragment_merge as fm

    monkeypatch.setattr(fm, "merge_oversegmented_nuclei", fake)
    apply_fragment_merge(
        _two_blobs(),
        {
            "seg_merge_fragments": "true",
            "seg_merge_union_max_um3": "1000",
            "voxel_xy_um": str(VOXEL),
            "voxel_z_um": str(VOXEL),
        },
    )
    assert seen["union_volume_max"] == round(1000.0 / VOXEL**3)


@pytest.mark.unit
def test_debris_floor_spares_a_piece_that_is_attached_to_a_nucleus():
    """The floor exists to delete free-floating debris and beads. A small label
    FUSED to a nucleus is a piece of that nucleus: deleting it removes real
    nuclear volume. Measured on lattice H2B, mitotic nuclei shattered into 3-4
    pieces were reassembled by the merge rules and then lost 20-42% of their
    volume here -- a 318 um3 nucleus recorded as 183 um3."""
    from bfs2.segmentation.fragment_merge import _apply_post_merge_volume_filter

    masks = np.zeros((6, 12, 12), dtype=np.uint16)
    masks[2:5, 2:6, 2:6] = 1  # nucleus
    masks[2:5, 6:7, 2:6] = 2  # small, attached to the nucleus
    masks[2:5, 9:11, 9:11] = 3  # small, free-floating

    out, removed = _apply_post_merge_volume_filter(masks, min_volume_abs=100, min_volume_rel=0.0)
    kept = {int(x) for x in np.unique(out) if x}
    assert kept == {1, 2}, "the attached piece must survive the debris floor"
    assert [r["a"] for r in removed] == [3], "only the free-floating object is debris"


@pytest.mark.unit
def test_debris_floor_still_removes_isolated_debris_when_protection_is_off():
    from bfs2.segmentation.fragment_merge import _apply_post_merge_volume_filter

    masks = np.zeros((8, 16, 16), dtype=np.uint16)
    masks[1:7, 2:10, 2:10] = 1  # 384 voxels, comfortably above the 100 floor
    masks[1:7, 10:11, 2:10] = 2  # 48 voxels, attached
    out, _ = _apply_post_merge_volume_filter(masks, min_volume_abs=100, min_volume_rel=0.0, protect_touching=False)
    assert {int(x) for x in np.unique(out) if x} == {1}, "protection off -> attached piece is dropped"


def _shattered_cluster():
    """Five full-sized nuclei (which set the median, so the pieces count as small)
    plus three pieces joined only by narrow bridges -- interfaces too weak for the
    pairwise gate, exactly like the real 4-piece mitotic nuclei measured at
    0.032 / 0.072 / 0.176 of the smaller surface."""
    masks = np.zeros((14, 60, 60), dtype=np.uint16)
    for i, (y, x) in enumerate([(2, 2), (2, 20), (2, 38), (20, 2), (20, 20)], start=10):
        masks[3:11, y : y + 10, x : x + 10] = i
    masks[3:7, 40:46, 4:12] = 1
    masks[3:7, 46:52, 11:12] = 2
    masks[3:7, 52:58, 11:12] = 3
    return masks


@pytest.mark.unit
def test_rule_e_reassembles_a_nucleus_shattered_into_weakly_touching_pieces():
    """Pairwise rules judge one interface at a time, so a weakly-connected cluster
    is only partly reassembled and the nucleus stays split. The stoichiometry is a
    property of the WHOLE cluster: pieces that together are too small to be several
    nuclei are one nucleus."""
    from bfs2.segmentation.fragment_merge import merge_oversegmented_nuclei

    out, audit = merge_oversegmented_nuclei(_shattered_cluster(), union_volume_max=10**9, use_gpu=False)
    assert len({int(x) for x in np.unique(out) if x}) == 6, "3 pieces -> 1, beside the 5 nuclei"
    assert audit.as_dict()["rule_e_merges"] == 2


@pytest.mark.unit
def test_rule_e_is_off_when_no_union_ceiling_is_set():
    from bfs2.segmentation.fragment_merge import merge_oversegmented_nuclei

    out, audit = merge_oversegmented_nuclei(_shattered_cluster(), union_volume_max=0, use_gpu=False)
    assert len({int(x) for x in np.unique(out) if x}) == 8, "pieces stay split with no ceiling"
    assert audit.as_dict()["rule_e_merges"] == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("key", "kwarg"),
    [("seg_hot_speck_brightness_factor", "brightness_factor"), ("seg_hot_speck_max_um3", "max_volume_um3")],
)
def test_hot_speck_filter_keeps_an_explicit_zero(tmp_path, monkeypatch, key, kwarg):
    """An explicit 0 is a setting, not a blank: `or <default>` replaced it with 3.0 / 600."""
    import tifffile

    import bfs2.segmentation.hot_speck as hot_speck
    from bfs2.segmentation.orchestrator import _reject_hot_specks

    path = tmp_path / "nuclei.tif"
    tifffile.imwrite(str(path), np.zeros((6, 12, 12), dtype=np.uint16))
    calls = []
    monkeypatch.setattr(hot_speck, "remove_hot_specks", lambda masks, image, *a, **k: calls.append(k) or (masks, []))

    params = {"seg_reject_hot_specks": "true", key: "0", "voxel_xy_um": str(VOXEL), "voxel_z_um": str(VOXEL)}
    _reject_hot_specks(_two_blobs(), params, "nuclei", path)

    if kwarg == "brightness_factor":
        assert calls == [], "a zero factor is documented to disable the test"
    else:
        assert [c[kwarg] for c in calls] == [0.0]


@pytest.mark.unit
def test_hot_speck_filter_skips_a_multichannel_intensity_image(tmp_path, monkeypatch, caplog):
    """A 4-D intensity file must not have an acquisition channel index clamped onto its C axis."""
    import tifffile

    import bfs2.segmentation.hot_speck as hot_speck
    from bfs2.segmentation.orchestrator import _reject_hot_specks

    path = tmp_path / "two_channels.tif"
    tifffile.imwrite(str(path), np.zeros((2, 6, 12, 12), dtype=np.uint16))
    calls = []
    monkeypatch.setattr(
        hot_speck, "remove_hot_specks", lambda masks, image, *a, **k: calls.append(image) or (masks, [])
    )

    masks = _two_blobs()
    params = {
        "seg_reject_hot_specks": "true",
        "nuclei_channel_index": "5",
        "voxel_xy_um": str(VOXEL),
        "voxel_z_um": str(VOXEL),
    }
    with caplog.at_level("WARNING"):
        out = _reject_hot_specks(masks, params, "nuclei", path)

    assert calls == []
    assert np.array_equal(out, masks)
    assert "bead filter is being skipped" in caplog.text
