"""The mitotic resplit: plan from pass-1 tracks, re-divide on the image, wire into ONE re-track."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage as ndi

from bfs2.tracking.mitotic_resplit import (
    MitoticEvent,
    MitoticResplitter,
    drop_targets_touched_by_mitoses,
    frame_label_p95,
    plan_mitotic_resplits,
    resplit_mitosis,
)

SCALE = (2.0, 0.26, 0.26)
VOXEL_UM3 = 2.0 * 0.26 * 0.26

# --- planner -------------------------------------------------------------------------


def _track(tid, frames, *, volume, centroid, p95=100.0, parent=None):
    """Detections of one track; ``volume``/``p95`` map a frame to its value (default when absent).

    Labels are ``100 * tid + t``: never the track id, so a plan keyed on track ids matches nothing.
    """
    dets = [
        {
            "timepoint": t,
            "label_id": 100 * tid + t,
            "volume_um3": float(volume.get(t, volume["default"])),
            "centroid": list(centroid),
            "parent_id": parent if i == 0 else None,
        }
        for i, t in enumerate(frames)
    ]
    p = {t: float(p95.get(t, p95["default"])) if isinstance(p95, dict) else float(p95) for t in frames}
    return dets, p


def _scenario(*, swell_frames=(12, 13), deficit_frames=(12, 13), bright=True, partner_child_at=None, orphan_at=None):
    """B (track 1) hands its chromatin to its neighbour A (track 2) over ``deficit_frames``."""
    frames = list(range(21))
    b, b_p95 = _track(
        1,
        frames,
        volume={"default": 500.0, **dict.fromkeys(deficit_frames, 200.0)},
        centroid=(10.0, 100.0, 100.0),
        p95={"default": 100.0, **(dict.fromkeys(deficit_frames, 200.0) if bright else {})},
    )
    a, a_p95 = _track(
        2, frames, volume={"default": 600.0, **dict.fromkeys(swell_frames, 900.0)}, centroid=(10.0, 100.0, 130.0)
    )
    tracks = {"1": b, "2": a}
    p95 = {1: b_p95, 2: a_p95}
    if partner_child_at is not None:
        child, child_p95 = _track(
            3, range(partner_child_at, 21), volume={"default": 300.0}, centroid=(10.0, 100.0, 160.0), parent=2
        )
        tracks["3"] = child
        p95[3] = child_p95
    if orphan_at is not None:
        orphan, orphan_p95 = _track(4, range(orphan_at, 21), volume={"default": 150.0}, centroid=(10.0, 110.0, 100.0))
        tracks["4"] = orphan
        p95[4] = orphan_p95
    label_p95: dict[int, dict[int, float]] = {}
    for tid, by_t in p95.items():
        for t, v in by_t.items():
            label_p95.setdefault(t, {})[100 * tid + t] = v
    return tracks, label_p95


@pytest.mark.unit
def test_plan_mitotic_resplits_conserved_swell_and_deficit_is_an_event_keyed_on_labels():
    tracks, p95 = _scenario(deficit_frames=(12,), swell_frames=(12,))

    plan = plan_mitotic_resplits(tracks, p95, scale_um=SCALE)

    assert list(plan) == [12]
    (ev,) = plan[12]
    assert (ev.start, ev.t0) == (12, 11)
    # Labels at t and at t0, never track ids (1 and 2).
    assert ev.mitotic_label == 112
    assert ev.partner_labels == (212,)
    assert ev.t0_partner_labels == (211,)
    assert ev.t0_group_labels == (111,)
    assert ev.labels() == {112, 212}
    assert (ev.mitotic_track, ev.partner_tracks) == (1, (2,))


@pytest.mark.unit
def test_plan_mitotic_resplits_sustains_the_event_while_the_partner_stays_swollen():
    tracks, p95 = _scenario(orphan_at=13)

    plan = plan_mitotic_resplits(tracks, p95, scale_um=SCALE)

    assert sorted(plan) == [12, 13], "the event lasts while A holds the chromatin, and ends when A recovers"
    sustained = plan[13][0]
    assert (sustained.start, sustained.t0) == (12, 11), "a sustained frame keeps the event's t0 footprints"
    assert sustained.reason.startswith("sustained")
    # An orphan born next to B since the event began is counted as its daughter.
    assert sustained.daughter_labels == (413,)
    assert sustained.t0_partner_labels == (211,)


@pytest.mark.unit
def test_plan_mitotic_resplits_ignores_a_partner_about_to_divide():
    """A neighbour swollen by its OWN anaphase (a child born within 2 frames) is not a partner."""
    tracks, p95 = _scenario(deficit_frames=(12,), swell_frames=(12,), partner_child_at=13)

    assert plan_mitotic_resplits(tracks, p95, scale_um=SCALE) == {}


@pytest.mark.unit
def test_plan_mitotic_resplits_ignores_a_dim_deficit():
    """A track that shrinks without its chromatin brightening is not entering mitosis."""
    tracks, p95 = _scenario(deficit_frames=(12,), swell_frames=(12,), bright=False)

    assert plan_mitotic_resplits(tracks, p95, scale_um=SCALE) == {}


@pytest.mark.unit
def test_plan_mitotic_resplits_reads_brightness_by_label_not_by_track_id():
    """The p95 table is keyed on labels; keyed on track ids it would leave every track dim."""
    tracks, p95 = _scenario(deficit_frames=(12,), swell_frames=(12,))
    by_track = {t: {lab // 100: v for lab, v in row.items()} for t, row in p95.items()}

    assert plan_mitotic_resplits(tracks, by_track, scale_um=SCALE) == {}


def _p95_by_label(p95_by_track):
    out: dict[int, dict[int, float]] = {}
    for tid, by_t in p95_by_track.items():
        for t, v in by_t.items():
            out.setdefault(t, {})[100 * tid + t] = v
    return out


@pytest.mark.unit
def test_plan_mitotic_resplits_counts_a_nearby_orphan_at_the_event_start():
    """An anaphase mass pass 1 left unlinked is mitotic volume from the first frame.

    Without it the hand-over reads as volume lost: (100 + 720) / 1100 = 0.75- fails the
    conservation band, (100 + 250 + 720) / 1100 = 0.97 passes.
    """
    frames = list(range(21))
    b, b_p95 = _track(
        1,
        frames,
        volume={"default": 500.0, 12: 100.0},
        centroid=(10.0, 100.0, 100.0),
        p95={"default": 100.0, 12: 200.0},
    )
    a, a_p95 = _track(2, frames, volume={"default": 600.0, 12: 720.0}, centroid=(10.0, 100.0, 130.0))
    orphan, o_p95 = _track(4, range(12, 21), volume={"default": 250.0}, centroid=(10.0, 110.0, 100.0))
    far, far_p95 = _track(5, range(12, 21), volume={"default": 250.0}, centroid=(10.0, 300.0, 300.0))
    tracks = {"1": b, "2": a, "4": orphan, "5": far}
    p95 = _p95_by_label({1: b_p95, 2: a_p95, 4: o_p95, 5: far_p95})

    plan = plan_mitotic_resplits(tracks, p95, scale_um=SCALE)

    assert list(plan) == [12]
    (ev,) = plan[12]
    assert ev.daughter_labels == (412,), "the nearby orphan is a daughter from the start; the far one is not"
    assert ev.reason == "deficit 0.70, conserve 0.97"


@pytest.mark.unit
def test_plan_mitotic_resplits_reads_brightness_over_the_group():
    """Pass 1 ended the mitotic track; its short daughter carries the bright chromatin."""
    b, b_p95 = _track(1, range(12), volume={"default": 500.0}, centroid=(10.0, 100.0, 100.0))
    a, a_p95 = _track(2, range(21), volume={"default": 600.0, 12: 900.0}, centroid=(10.0, 100.0, 130.0))

    def plan_with(daughter_frames, daughter_p95):
        kid, kid_p95 = _track(
            3, daughter_frames, volume={"default": 200.0}, centroid=(10.0, 105.0, 100.0), p95=daughter_p95, parent=1
        )
        tracks = {"1": b, "2": a, "3": kid}
        return plan_mitotic_resplits(tracks, _p95_by_label({1: b_p95, 2: a_p95, 3: kid_p95}), scale_um=SCALE)

    # A short daughter is judged against the mitotic track's median (100): 300 is bright.
    plan = plan_with(range(12, 15), {"default": 300.0})
    assert list(plan) == [12]
    (ev,) = plan[12]
    assert (ev.mitotic_label, ev.daughter_labels, ev.t0_group_labels) == (None, (312,), (111,))
    # A long-lived daughter is judged against its own median: 200 throughout is not bright.
    assert plan_with(range(12, 30), {"default": 200.0}) == {}


@pytest.mark.unit
def test_plan_mitotic_resplits_takes_the_t0_footprint_from_members_present_there():
    """The mitotic track is absent at t0; the orphan that held its chromatin there is the footprint."""
    b, b_p95 = _track(
        1,
        [*range(11), *range(12, 21)],
        volume={"default": 500.0, 12: 200.0},
        centroid=(10.0, 100.0, 100.0),
        p95={"default": 100.0, 12: 200.0},
    )
    a, a_p95 = _track(2, range(21), volume={"default": 600.0, 12: 900.0}, centroid=(10.0, 100.0, 130.0))
    orphan, o_p95 = _track(4, [11], volume={"default": 400.0}, centroid=(10.0, 102.0, 100.0))
    tracks = {"1": b, "2": a, "4": orphan}

    plan = plan_mitotic_resplits(tracks, _p95_by_label({1: b_p95, 2: a_p95, 4: o_p95}), scale_um=SCALE)

    (ev,) = plan[12]
    assert ev.t0 == 11
    assert ev.daughter_labels == (), "the orphan is gone by the event frame"
    assert ev.t0_group_labels == (411,), "the footprint comes from the group member present at t0"


@pytest.mark.unit
def test_drop_targets_touched_by_mitoses_removes_only_rewritten_labels():
    ev = MitoticEvent(
        timepoint=5,
        start=5,
        t0=4,
        mitotic_label=7,
        daughter_labels=(9,),
        partner_labels=(3,),
        t0_partner_labels=(3,),
        t0_group_labels=(7,),
    )
    split = {5: {3: [1, 2], 8: [4, 6]}, 6: {3: []}}
    kept, dropped = drop_targets_touched_by_mitoses(split, {5: [ev]})

    assert dropped == 1
    assert kept == {5: {8: [4, 6]}, 6: {3: []}}, "only (t, label) pairs a mitotic event rewrites go"
    kept_sets, dropped_sets = drop_targets_touched_by_mitoses({5: {7, 11}}, {5: [ev]})
    assert (kept_sets, dropped_sets) == ({5: {11}}, 1)


# --- applier -------------------------------------------------------------------------

SHAPE = (5, 80, 80)
BG = 100.0


def _disk(cy, cx, r, planes=(1, 2, 3)):
    out = np.zeros(SHAPE, bool)
    yy, xx = np.ogrid[: SHAPE[1], : SHAPE[2]]
    plane = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    for z in planes:
        out[z] = plane
    return out


def _event(**kw):
    base = {
        "timepoint": 10,
        "start": 10,
        "t0": 9,
        "mitotic_label": 8,
        "daughter_labels": (),
        "partner_labels": (5,),
        "t0_partner_labels": (5,),
        "t0_group_labels": (7,),
    }
    base.update(kw)
    return MitoticEvent(**base)


def _handed_over_scene():
    """A (label 5) swallowed B's condensed chromatin; B (label 8) is left outlining the haze."""
    a = _disk(40, 22, 12)
    chromatin = _disk(40, 52, 6)
    bridge = np.zeros(SHAPE, bool)
    bridge[1:4, 38:43, 34:47] = True
    mask_t0 = np.zeros(SHAPE, np.uint16)
    mask_t0[a] = 5
    mask_t0[_disk(40, 52, 9)] = 7  # B at t0: its nucleus, where its chromatin still lies
    mask = np.zeros(SHAPE, np.uint16)
    mask[_disk(40, 52, 14)] = 8
    mask[a | chromatin | bridge] = 5
    image = np.full(SHAPE, BG, np.float32)
    image[_disk(40, 52, 14)] = BG + 200.0  # haze of the rounded cell
    image[bridge] = BG + 200.0
    image[a] = BG + 1000.0
    image[chromatin] = BG + 2000.0
    return mask, mask_t0, image, a, chromatin


@pytest.mark.unit
def test_resplit_mitosis_returns_the_chromatin_to_the_mitotic_label_and_drops_the_haze():
    mask, mask_t0, image, a, chromatin = _handed_over_scene()

    out, report, new_ids = resplit_mitosis(
        mask, mask_t0, image, _event(), background=BG, next_id=int(mask.max()) + 1, voxel_um3=VOXEL_UM3
    )

    assert not report.startswith("refused"), report
    assert new_ids == []
    assert (out[chromatin] == 8).mean() > 0.9, "the chromatin goes back to the mitotic nucleus"
    assert (out[a] == 5).mean() > 0.9, "the neighbour keeps its own nucleus"
    assert not (out[chromatin] == 5).any(), "the neighbour no longer holds the chromatin"
    # Smoothing carries the chromatin's signal a pixel or two into the haze; beyond that it is gone.
    haze = (mask == 8) & ~ndi.binary_dilation(chromatin, iterations=3)
    assert haze.sum() > 300
    assert not out[haze].any(), "the haze a phantom covered is dropped"
    assert mask[chromatin].max() == 5, "the input frame is not modified"


@pytest.mark.unit
def test_resplit_mitosis_drops_a_daughter_that_is_only_haze():
    mask, mask_t0, image, _a, _chromatin = _handed_over_scene()
    phantom = _disk(60, 62, 4) & ~(mask > 0)
    mask[phantom] = 9
    image[phantom] = BG + 150.0

    out, report, _ = resplit_mitosis(
        mask,
        mask_t0,
        image,
        _event(daughter_labels=(9,)),
        background=BG,
        next_id=int(mask.max()) + 1,
        voxel_um3=VOXEL_UM3,
    )

    assert not report.startswith("refused"), report
    assert not (out == 9).any(), "a phantom outlining only haze is removed"


@pytest.mark.unit
def test_resplit_mitosis_makes_a_second_chromatin_mass_a_new_object_widening_the_dtype():
    """Anaphase: two separate masses. The larger stays the track's, the other is a new daughter."""
    a = _disk(40, 20, 10)
    mass1 = _disk(30, 55, 7)
    mass2 = _disk(52, 55, 6)
    mask_t0 = np.zeros(SHAPE, np.uint8)
    mask_t0[a] = 255
    mask_t0[_disk(41, 55, 14)] = 7
    mask = np.zeros(SHAPE, np.uint8)
    mask[mass1] = 8
    bridge = np.zeros(SHAPE, bool)
    bridge[1:4, 50:55, 28:50] = True
    mask[a | mass2 | bridge] = 255
    image = np.full(SHAPE, BG, np.float32)
    image[bridge] = BG + 200.0
    image[a] = BG + 1000.0
    image[mass1 | mass2] = BG + 2000.0
    ev = _event(partner_labels=(255,), t0_partner_labels=(255,))

    out, report, new_ids = resplit_mitosis(mask, mask_t0, image, ev, background=BG, next_id=256, voxel_um3=VOXEL_UM3)

    assert not report.startswith("refused"), report
    assert new_ids == [256]
    assert out.dtype.itemsize > 1, "a new id past the dtype's range widens the mask instead of wrapping"
    assert (out[mass1] == 8).mean() > 0.9
    assert (out[mass2] == 256).mean() > 0.9
    assert (out[a] == 255).mean() > 0.9
    for x in (8, 255, 256):
        assert ndi.label(out == x)[1] == 1, f"label {x} must be one connected piece"


@pytest.mark.unit
def test_resplit_mitosis_refuses_when_the_partner_has_no_footprint():
    mask, mask_t0, image, _a, _chromatin = _handed_over_scene()

    out, report, new_ids = resplit_mitosis(
        mask, mask_t0, image, _event(t0_partner_labels=(None,)), background=BG, next_id=9, voxel_um3=VOXEL_UM3
    )

    assert report == "refused: no partner footprint at T9"
    assert out is mask and new_ids == []


@pytest.mark.unit
def test_frame_label_p95_is_signal_above_the_background():
    mask = np.zeros((2, 4, 4), np.uint16)
    mask[0, :2, :2] = 3
    image = np.full(mask.shape, 10.0, np.float32)
    image[0, :2, :2] = [[20.0, 30.0], [40.0, 50.0]]

    assert frame_label_p95(mask, image) == {3: pytest.approx(np.percentile([20, 30, 40, 50], 95) - 10.0)}


@pytest.mark.unit
def test_mitotic_resplitter_uses_the_t0_frame_as_it_came_in_and_logs_refusals(tmp_path, caplog):
    import tifffile

    mask, mask_t0, image, _a, chromatin = _handed_over_scene()
    image_path = tmp_path / "T0010.tif"
    tifffile.imwrite(image_path, image)
    early = _event(timepoint=4, start=4, t0=3)  # its t0 frame never reaches the applier
    applier = MitoticResplitter(
        {10: [_event()], 4: [early]}, images={10: image_path, 4: image_path}, voxel_volume_um3=VOXEL_UM3
    )

    with caplog.at_level("INFO", logger="bfs2.tracking.mitotic_resplit"):
        assert applier.apply(mask, 4) is mask
        assert applier.apply(mask_t0, 9) is mask_t0, "a frame with no event passes through unchanged"
        out = applier.apply(mask, 10)

    assert (out[chromatin] == 8).mean() > 0.9
    assert applier.summary() == {
        "planned_timepoints": 2,
        "events_planned": 2,
        "applied": 1,
        "refused": 1,
        "new_objects": 0,
    }
    assert any("refused" in r.getMessage() and "T3" in r.getMessage() for r in caplog.records), "a refusal must say why"
    assert applier._t0_masks == {}, "a t0 frame is released after its last event"


def _write_two_frames(tmp_path):
    import tifffile

    mask, mask_t0, image, _a, chromatin = _handed_over_scene()
    file_list, images = [], {}
    for t, frame in ((9, mask_t0), (10, mask)):
        path = tmp_path / f"plate_S0_C0_T{t:04d}_cp_masks.tif"
        tifffile.imwrite(path, frame, photometric="minisblack")
        image_path = tmp_path / f"plate_S0_C0_T{t:04d}.tif"
        tifffile.imwrite(image_path, image.astype(np.uint16), photometric="minisblack")
        file_list.append((str(path), t))
        images[str(path)] = image_path
    params = {
        "intensity_images": images,
        "save_tracked_masks": False,
        "write_outputs": False,
        "z_scale": 1.0,
        "voxel_xy_um": 0.26,
        "voxel_z_um": 2.0,
        "use_gpu": False,
    }
    return file_list, images, params, (mask_t0, mask, image)


@pytest.mark.unit
def test_pass_one_records_the_same_label_p95_the_planner_would_measure(tmp_path):
    """Pass 1's in-memory p95 must equal frame_label_p95 of the files, or the brightness gate
    would judge recorded frames and measured frames on different scales."""
    from bfs2.tracking.orchestrator import process_position_group

    file_list, images, params, (mask_t0, mask, image) = _write_two_frames(tmp_path)

    result = process_position_group(("S0", "C0"), file_list, tmp_path / "out", {**params, "_record_label_p95": True})

    assert set(result["label_p95"]) == {9, 10}
    for t, frame in ((9, mask_t0), (10, mask)):
        expected = frame_label_p95(frame, image.astype(np.uint16))
        assert result["label_p95"][t] == pytest.approx(expected)
        assert result["label_p95_sources"][t] == str(images[file_list[t - 9][0]])
    assert process_position_group(("S0", "C0"), file_list, tmp_path / "out2", params)["label_p95"] == {}


@pytest.mark.unit
def test_the_second_pass_applies_the_mitotic_plan_at_the_mask_load_hook(tmp_path, caplog):
    from bfs2.tracking.orchestrator import process_position_group

    file_list, _images, params, _frames = _write_two_frames(tmp_path)
    params = {
        **params,
        "_mitotic_images": {10: str(tmp_path / "plate_S0_C0_T0010.tif")},
        "_voxel_volume_um3": VOXEL_UM3,
    }

    with caplog.at_level("INFO"):
        process_position_group(("S0", "C0"), file_list, tmp_path / "out", params, mitotic_targets={10: [_event()]})

    assert "'applied': 1" in caplog.text, caplog.text[-2000:]


# --- wiring --------------------------------------------------------------------------


class _Req:
    bead_filter = False
    fragment_correction = False
    fragment_rejoin = False
    merge_split = True
    mitotic_resplit = True


@pytest.mark.unit
def test_split_and_mitotic_targets_reach_the_single_retrack_together():
    """Both gates on: ONE re-track carries both plans, and a split on a re-divided label is dropped."""
    from bfs2.api import _apply_corrective_passes

    ev = _event(timepoint=5, start=5, t0=4, mitotic_label=7, partner_labels=(3,), t0_partner_labels=(3,))
    calls = []
    _apply_corrective_passes(
        {"stats": {}},
        "tracks_dir",
        {},
        _Req(),
        run_group=lambda **t: calls.append(dict(t)) or {"stats": {}},
        planners={
            "bead_targets": lambda *a: {},
            "mitotic_targets": lambda *a: {5: [ev]},
            "fragment_targets": lambda *a: {},
            "rejoin_targets": lambda *a: {},
            "split_targets": lambda *a: {5: {3: [1, 2], 8: [4, 6]}, 9: {12: [10, 11]}},
        },
    )

    assert len(calls) == 1
    assert calls[0] == {"mitotic_targets": {5: [ev]}, "split_targets": {5: {8: [4, 6]}, 9: {12: [10, 11]}}}


@pytest.mark.unit
def test_the_mitotic_gate_is_off_for_a_default_request(tmp_path):
    """Registry defaults leave every corrective pass, the mitotic resplit included, off."""
    from bfs2.adapters.params_adapter import params_to_tracking_request
    from bfs2.api import CORRECTIVE_PASSES, corrective_passes_enabled
    from bfs2.config._default_params import DEFAULT_PARAMS
    from bfs2.types import TrackingRequest

    assert ("mitotic_targets", "mitotic_resplit") in CORRECTIVE_PASSES
    default = TrackingRequest(masks_dir=tmp_path, output_dir=tmp_path)
    assert default.mitotic_resplit is False
    assert corrective_passes_enabled(default) is False
    registry = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}
    request = params_to_tracking_request(registry, masks_dir=tmp_path, output_dir=tmp_path)
    assert request.mitotic_resplit is False
    assert corrective_passes_enabled(request) is False


@pytest.mark.unit
def test_the_planner_reads_pass_one_p95_and_measures_the_frames_it_lacks(tmp_path, caplog):
    """Recorded p95 is used only where it came from the image this gate reads; the rest is measured."""
    import json

    import tifffile

    from bfs2.api import _mitotic_targets_for_group
    from bfs2.types import TrackingRequest

    tracks, label_p95 = _scenario(deficit_frames=(12,), swell_frames=(12,))
    masks_dir = tmp_path / "segmented" / "plate_S0"
    image_dir = tmp_path / "images"
    masks_dir.mkdir(parents=True)
    image_dir.mkdir()
    for t in range(21):
        tifffile.imwrite(masks_dir / f"plate_S0_C0_T{t:04d}_cp_masks.tif", np.zeros((2, 4, 4), np.uint16))
        tifffile.imwrite(image_dir / f"plate_S0_C0_T{t:04d}.tif", np.zeros((2, 4, 4), np.uint16))
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "tracking_data.json").write_text(json.dumps({"tracks": tracks}))
    sources = {t: str(image_dir / f"plate_S0_C0_T{t:04d}.tif") for t in label_p95}
    sources[3] = "/elsewhere/another_image.tif"  # recorded on a different image: measured instead
    group_result = {
        "position": "plate_S0",
        "channel": "C0",
        "position_output_dir": str(tmp_path / "out"),
        "label_p95": label_p95,
        "label_p95_sources": sources,
    }
    request = TrackingRequest(
        masks_dir=tmp_path / "segmented",
        output_dir=tmp_path / "out",
        mitotic_resplit=True,
        mitotic_resplit_image_folder=str(image_dir),
    )
    group_params = {"voxel_xy_um": 0.26, "voxel_z_um": 2.0}

    with caplog.at_level("INFO"):
        plan = _mitotic_targets_for_group(tmp_path / "out", group_result, group_params, request)

    assert list(plan) == [12]
    assert "recorded by pass 1 on 20 frame(s); measuring 1 more" in caplog.text
    assert group_params["_mitotic_images"] == {12: str(image_dir / "plate_S0_C0_T0012.tif")}
    assert group_params["_voxel_volume_um3"] == pytest.approx(VOXEL_UM3)


@pytest.mark.unit
def test_mitotic_resplit_problem_refuses_out_of_core_and_a_bad_folder(tmp_path):
    from bfs2.api import mitotic_resplit_problem
    from bfs2.types import TrackingRequest

    request = TrackingRequest(masks_dir=tmp_path, output_dir=tmp_path, mitotic_resplit=True, ooc=True)
    assert "track_ooc" in mitotic_resplit_problem(request)
    request = TrackingRequest(
        masks_dir=tmp_path, output_dir=tmp_path, mitotic_resplit=True, mitotic_resplit_image_folder="/no/such/dir"
    )
    assert "track_mitotic_resplit_image_folder" in mitotic_resplit_problem(request)
    (tmp_path / "images").mkdir()
    request = TrackingRequest(
        masks_dir=tmp_path, output_dir=tmp_path, mitotic_resplit_image_folder=str(tmp_path / "images")
    )
    assert "holds no intensity volumes" in mitotic_resplit_problem(request)
