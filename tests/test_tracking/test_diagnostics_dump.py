"""Unit tests for bfs2.tracking.diagnostics_dump (plan §5.3).

Covers the optional per-link diagnostics collector + parquet dump:

- ``recover_iou_from_cost`` inverts the overlap cost formula (+ clamps / guards),
- ``DiagnosticsCollector.record_frame`` emits one keyed row per committed link,
  with recovered IoU, anisotropy-corrected distance, cost terms, runner-up
  candidates, and a ``decision_path`` tag,
- ``write`` round-trips through parquet into the shape
  ``load_link_diagnostics_dump`` (and ``build_instance_diagnostics``) consume,
- the collector is **inert** (never built, no parquet) when the
  ``dump_diagnostics`` flag is off — i.e. no tracking behavior change.

GPU-only lines in the production path are marked ``# pragma: no cover``; these
tests run entirely on CPU/numpy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from bfs2.tracking.diagnostics_dump import DiagnosticsCollector, recover_iou_from_cost


@dataclass
class _MockNucleus:
    """Minimal Nucleus stand-in carrying the attributes the collector reads."""

    label_id: int = 1
    centroid: tuple[float, float, float] = (5.0, 50.0, 50.0)
    area: int = 1000
    track_id: int | None = None
    timepoint: int = 0
    parent_id: int | None = None
    parent_object_number: int | None = None
    parent_image_number: int | None = None
    children_ids: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
# recover_iou_from_cost                                                       #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_recover_iou_from_cost_inverts_formula():
    """IoU is recovered exactly from cost = d/R + dist_weight*(1-IoU)."""
    search_radius = 20.0
    dist_weight = 0.5
    distance = 10.0
    iou = 0.75
    cost = distance / search_radius + dist_weight * (1.0 - iou)

    recovered = recover_iou_from_cost(cost, distance, search_radius, dist_weight)
    assert recovered == pytest.approx(0.75, abs=1e-9)


@pytest.mark.unit
def test_recover_iou_from_cost_clamps_to_unit_interval():
    """Recovered IoU is clamped to [0, 1] for out-of-range cost inputs."""
    # A cost far above the distance term drives IoU below 0 -> clamps to 0.
    low = recover_iou_from_cost(total_cost=5.0, distance=0.0, search_radius=20.0, dist_weight=0.03)
    assert low == 0.0
    # A cost below the distance term drives IoU above 1 -> clamps to 1.
    high = recover_iou_from_cost(total_cost=0.0, distance=0.0, search_radius=20.0, dist_weight=0.03)
    assert high == 1.0


@pytest.mark.unit
def test_recover_iou_from_cost_zero_weight_returns_zero():
    """With no IoU weight the term carries no signal -> conservative 0.0."""
    assert recover_iou_from_cost(total_cost=0.5, distance=10.0, search_radius=20.0, dist_weight=0.0) == 0.0


@pytest.mark.unit
def test_recover_iou_from_cost_subtracts_size_and_motion_terms():
    """IoU is recovered from the full cost only after size/motion terms are removed."""
    search_radius = 20.0
    dist_weight = 0.5
    distance = 10.0
    iou = 0.75
    size_term = 0.12
    motion_term = 0.08
    cost = distance / search_radius + dist_weight * (1.0 - iou) + size_term + motion_term

    # Ignoring the size/motion contributions would under-report IoU.
    naive = recover_iou_from_cost(cost, distance, search_radius, dist_weight)
    assert naive < iou
    # Subtracting them recovers the true IoU.
    recovered = recover_iou_from_cost(cost, distance, search_radius, dist_weight, size_term, motion_term)
    assert recovered == pytest.approx(iou, abs=1e-9)


# --------------------------------------------------------------------------- #
# DiagnosticsCollector.record_frame                                           #
# --------------------------------------------------------------------------- #
def _two_track_frame():
    """Two prev nuclei + two committed current nuclei (curr i links prev i)."""
    prev = [
        _MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=1000, track_id=1),
        _MockNucleus(label_id=2, centroid=(5.0, 150.0, 150.0), area=1200, track_id=2),
    ]
    curr = [
        _MockNucleus(
            label_id=11,
            centroid=(5.0, 52.0, 52.0),
            area=1010,
            track_id=1,
            timepoint=1,
            parent_object_number=1,
            parent_image_number=0,
        ),
        _MockNucleus(
            label_id=12,
            centroid=(5.0, 152.0, 152.0),
            area=1190,
            track_id=2,
            timepoint=1,
            parent_object_number=2,
            parent_image_number=0,
        ),
    ]
    return prev, curr


@pytest.mark.unit
def test_record_frame_emits_one_row_per_committed_link():
    """One row per matched current nucleus, keyed by its assigned track id."""
    prev, curr = _two_track_frame()
    cost = np.array([[0.2, 1.9], [1.9, 0.25]], dtype=np.float32)
    collector = DiagnosticsCollector(search_radius=20.0, dist_weight=0.03)

    collector.record_frame(1, prev, curr, cost, {0: [0], 1: [1]})

    assert len(collector.rows) == 2
    by_track = {r["track_id"]: r for r in collector.rows}
    assert set(by_track) == {1, 2}
    row1 = by_track[1]
    assert row1["timepoint"] == 1
    assert row1["curr_object_id"] == 11
    assert row1["chosen_prev_object_id"] == 1
    assert row1["total_cost"] == pytest.approx(0.2, abs=1e-5)
    assert row1["decision_path"] == "matched"
    # gate_pass: chosen cost (0.2) is below the default threshold (1.0).
    assert row1["gate_pass"] is True


@pytest.mark.unit
def test_record_frame_accepts_one_to_one_int_mapping():
    """The GPU/CPU assignment paths pass dict[int, int] (one curr per prev), not a
    list; record_frame must accept that shape too (regression: it used to iterate
    `for x in <int>` and raise TypeError when the diagnostics dump was enabled)."""
    prev, curr = _two_track_frame()
    cost = np.array([[0.2, 1.9], [1.9, 0.25]], dtype=np.float32)
    collector = DiagnosticsCollector(search_radius=20.0, dist_weight=0.03)

    collector.record_frame(1, prev, curr, cost, {0: 0, 1: 1})  # int values, not lists

    assert len(collector.rows) == 2
    assert {r["track_id"] for r in collector.rows} == {1, 2}


@pytest.mark.unit
def test_record_frame_recovers_iou_and_distance():
    """The row's iou is recovered from the cost-matrix entry; distance is z-scaled."""
    prev = [_MockNucleus(label_id=1, centroid=(0.0, 0.0, 0.0), area=1000, track_id=1)]
    curr = [
        _MockNucleus(
            label_id=11,
            centroid=(1.0, 0.0, 0.0),  # 1 voxel apart in z
            area=1000,
            track_id=1,
            timepoint=1,
            parent_object_number=1,
            parent_image_number=0,
        )
    ]
    z_scale = 3.0
    search_radius = 20.0
    dist_weight = 0.5
    iou_true = 0.6
    distance = 1.0 * z_scale  # only z differs, scaled by z_scale
    cost = distance / search_radius + dist_weight * (1.0 - iou_true)
    cost_mat = np.array([[cost]], dtype=np.float32)

    collector = DiagnosticsCollector(search_radius=search_radius, dist_weight=dist_weight, z_scale=z_scale)
    collector.record_frame(1, prev, curr, cost_mat, {0: [0]})

    row = collector.rows[0]
    assert row["distance"] == pytest.approx(distance, abs=1e-5)
    assert row["iou"] == pytest.approx(iou_true, abs=1e-4)
    assert row["distance_term"] == pytest.approx(distance / search_radius, abs=1e-5)
    assert row["iou_term"] == pytest.approx(dist_weight * (1.0 - iou_true), abs=1e-4)


@pytest.mark.unit
def test_record_frame_records_runner_up_candidates():
    """Cheaper-than-dummy non-chosen rows are recorded as runner-up candidates."""
    prev = [
        _MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=1000, track_id=1),
        _MockNucleus(label_id=2, centroid=(5.0, 60.0, 60.0), area=1000, track_id=2),
    ]
    curr = [
        _MockNucleus(
            label_id=11,
            centroid=(5.0, 52.0, 52.0),
            area=1000,
            track_id=1,
            timepoint=1,
            parent_object_number=1,
            parent_image_number=0,
        )
    ]
    # Column for curr 0: chosen row 0 (0.2), runner-up row 1 (0.35), both < dummy.
    cost = np.array([[0.2], [0.35]], dtype=np.float32)
    collector = DiagnosticsCollector(search_radius=20.0, dist_weight=0.03, dummy_cost=2.0)

    collector.record_frame(1, prev, curr, cost, {0: [0]})

    row = collector.rows[0]
    assert row["n_candidates"] == 1
    assert row["candidate_object_ids"] == [2]
    assert row["candidate_costs"][0] == pytest.approx(0.35, abs=1e-5)


@pytest.mark.unit
def test_record_frame_skips_dummy_cost_candidates():
    """Dummy-cost (no-overlap) alternatives are excluded from the candidate list."""
    prev = [
        _MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=1000, track_id=1),
        _MockNucleus(label_id=2, centroid=(5.0, 500.0, 500.0), area=1000, track_id=2),
    ]
    curr = [
        _MockNucleus(
            label_id=11,
            centroid=(5.0, 52.0, 52.0),
            area=1000,
            track_id=1,
            timepoint=1,
            parent_object_number=1,
            parent_image_number=0,
        )
    ]
    cost = np.array([[0.2], [2.0]], dtype=np.float32)  # row 1 is dummy_cost
    collector = DiagnosticsCollector(search_radius=20.0, dist_weight=0.03, dummy_cost=2.0)

    collector.record_frame(1, prev, curr, cost, {0: [0]})
    assert collector.rows[0]["n_candidates"] == 0
    assert collector.rows[0]["candidate_object_ids"] == []


@pytest.mark.unit
def test_record_frame_tags_mitosis_decision_path():
    """A daughter carrying parent_id is tagged decision_path='mitosis'."""
    prev = [_MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=2000, track_id=5)]
    daughter = _MockNucleus(
        label_id=11,
        centroid=(5.0, 52.0, 52.0),
        area=900,
        track_id=6,
        timepoint=1,
        parent_id=5,
        parent_object_number=1,
        parent_image_number=0,
    )
    collector = DiagnosticsCollector(search_radius=20.0, dist_weight=0.03)
    collector.record_frame(1, prev, [daughter], np.array([[0.3]], dtype=np.float32), {0: [0]})
    assert collector.rows[0]["decision_path"] == "mitosis"


@pytest.mark.unit
def test_record_frame_records_both_mitosis_daughters():
    """A parent linking to two daughters records BOTH links (no overwrite)."""
    prev = [_MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=2000, track_id=5)]
    curr = [
        _MockNucleus(label_id=11, centroid=(5.0, 48.0, 48.0), area=900, track_id=5, timepoint=1),
        _MockNucleus(label_id=12, centroid=(5.0, 52.0, 52.0), area=1000, track_id=6, timepoint=1, parent_id=5),
    ]
    cost = np.array([[0.2, 0.25]], dtype=np.float32)
    collector = DiagnosticsCollector(search_radius=20.0, dist_weight=0.03)

    # Prev row 0 links to BOTH curr columns 0 and 1.
    collector.record_frame(1, prev, curr, cost, {0: [0, 1]})

    assert len(collector.rows) == 2
    assert {r["curr_object_id"] for r in collector.rows} == {11, 12}


@pytest.mark.unit
def test_record_frame_applies_size_weight_in_recovered_iou():
    """With size_weight on, the size term is subtracted before recovering IoU."""
    search_radius = 20.0
    dist_weight = 0.5
    size_weight = 0.4
    iou_true = 0.6
    prev = [_MockNucleus(label_id=1, centroid=(0.0, 0.0, 0.0), area=1000, track_id=1)]
    curr = [
        _MockNucleus(
            label_id=11,
            centroid=(0.0, 0.0, 0.0),  # zero distance
            area=600,  # |Δarea|/max = 400/1000 = 0.4
            track_id=1,
            timepoint=1,
            parent_object_number=1,
            parent_image_number=0,
        )
    ]
    size_term = size_weight * (abs(1000 - 600) / 1000)
    cost = dist_weight * (1.0 - iou_true) + size_term
    cost_mat = np.array([[cost]], dtype=np.float32)

    collector = DiagnosticsCollector(search_radius=search_radius, dist_weight=dist_weight, size_weight=size_weight)
    collector.record_frame(1, prev, curr, cost_mat, {0: [0]})

    row = collector.rows[0]
    assert row["iou"] == pytest.approx(iou_true, abs=1e-4)
    assert row["size_term"] == pytest.approx(size_term, abs=1e-5)


@pytest.mark.unit
def test_record_frame_none_cost_matrix_records_linkage_only():
    """With no cost matrix (GPU early return), numeric fields are None but linkage stands."""
    prev, curr = _two_track_frame()
    collector = DiagnosticsCollector(search_radius=20.0, dist_weight=0.03)

    collector.record_frame(1, prev, curr, None, {0: [0], 1: [1]})

    assert len(collector.rows) == 2
    row = collector.rows[0]
    assert row["total_cost"] is None
    assert row["iou"] is None
    assert row["gate_pass"] is False
    # Distance is still computable from centroids even without the cost matrix.
    assert row["distance"] is not None


@pytest.mark.unit
def test_record_frame_skips_uncommitted_links():
    """A current nucleus with track_id=None (not committed) produces no row."""
    prev = [_MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=1000, track_id=1)]
    curr = [_MockNucleus(label_id=11, centroid=(5.0, 52.0, 52.0), area=1000, track_id=None, timepoint=1)]
    collector = DiagnosticsCollector(search_radius=20.0, dist_weight=0.03)

    collector.record_frame(1, prev, curr, np.array([[0.2]], dtype=np.float32), {0: [0]})
    assert collector.rows == []


@pytest.mark.unit
def test_record_frame_ignores_out_of_range_indices():
    """Assignment indices outside the nuclei lists are skipped, not raised."""
    prev, curr = _two_track_frame()
    collector = DiagnosticsCollector(search_radius=20.0, dist_weight=0.03)

    collector.record_frame(1, prev, curr, None, {0: [0], 99: [99]})
    assert len(collector.rows) == 1


# --------------------------------------------------------------------------- #
# to_dataframe / write (parquet round-trip)                                   #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_to_dataframe_empty_has_expected_columns():
    """An empty collector yields an empty frame with the dump schema columns."""
    pytest.importorskip("pandas")
    collector = DiagnosticsCollector(search_radius=20.0, dist_weight=0.03)
    frame = collector.to_dataframe()
    assert frame.empty
    for col in ("track_id", "timepoint", "iou", "total_cost", "decision_path"):
        assert col in frame.columns


@pytest.mark.unit
def test_write_roundtrips_through_load_link_diagnostics_dump(tmp_path):
    """write() produces a parquet that load_link_diagnostics_dump keys (track_id, t)."""
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from bfs2.analytics.track_diagnostics_io import load_link_diagnostics_dump

    prev, curr = _two_track_frame()
    cost = np.array([[0.2, 1.9], [1.9, 0.25]], dtype=np.float32)
    collector = DiagnosticsCollector(search_radius=20.0, dist_weight=0.5)
    collector.record_frame(1, prev, curr, cost, {0: [0], 1: [1]})

    scene_dir = tmp_path / "tracked" / "sample_S0"
    written = collector.write(scene_dir)
    assert written is not None
    assert written.name == "track_link_diagnostics.parquet"

    dump = load_link_diagnostics_dump(tmp_path, "S0")
    assert dump is not None
    assert set(dump.keys()) == {(1, 1), (2, 1)}
    assert 0.0 <= dump[(1, 1)]["iou"] <= 1.0


@pytest.mark.unit
def test_write_empty_collector_returns_none(tmp_path):
    """write() is a no-op (no file, None return) when nothing was collected."""
    collector = DiagnosticsCollector(search_radius=20.0, dist_weight=0.03)
    assert collector.write(tmp_path) is None
    assert not (tmp_path / "track_link_diagnostics.parquet").exists()


@pytest.mark.unit
def test_write_serializes_candidate_lists_to_json(tmp_path):
    """List-valued candidate columns survive the parquet round-trip as JSON strings."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")

    prev = [
        _MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=1000, track_id=1),
        _MockNucleus(label_id=2, centroid=(5.0, 60.0, 60.0), area=1000, track_id=2),
    ]
    curr = [
        _MockNucleus(
            label_id=11,
            centroid=(5.0, 52.0, 52.0),
            area=1000,
            track_id=1,
            timepoint=1,
            parent_object_number=1,
            parent_image_number=0,
        )
    ]
    cost = np.array([[0.2], [0.35]], dtype=np.float32)
    collector = DiagnosticsCollector(search_radius=20.0, dist_weight=0.03)
    collector.record_frame(1, prev, curr, cost, {0: [0]})

    path = collector.write(tmp_path)
    frame = pd.read_parquet(path)
    import json

    assert json.loads(frame.loc[0, "candidate_object_ids"]) == [2]


# --------------------------------------------------------------------------- #
# Tracker integration: inert when flag off, active when on                    #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_tracker_no_collector_when_flag_off():
    """NucleusTracker builds no collector and dumps nothing with the default flag."""
    from bfs2.tracking.nucleus_tracker import NucleusTracker

    tracker = NucleusTracker(search_radius=20.0, z_scale=1.0)
    assert tracker.dump_diagnostics is False
    assert tracker._get_diagnostics_collector() is None
    assert tracker.write_diagnostics_dump("unused") is None


@pytest.mark.unit
def test_tracker_builds_collector_when_flag_on():
    """With dump_diagnostics=True the tracker lazily builds a weighted collector."""
    from bfs2.tracking.nucleus_tracker import NucleusTracker

    tracker = NucleusTracker(search_radius=33.0, z_scale=2.5, dist_weight_in_cost=0.07, dump_diagnostics=True)
    collector = tracker._get_diagnostics_collector()
    assert isinstance(collector, DiagnosticsCollector)
    # The collector inherits the run's cost-function weights.
    assert collector.search_radius == pytest.approx(33.0)
    assert collector.dist_weight == pytest.approx(0.07)
    assert collector.z_scale == pytest.approx(2.5)


@pytest.mark.unit
def test_tracker_write_diagnostics_dump_after_record(tmp_path):
    """End-to-end: _record_diagnostics collects committed links, write emits parquet."""
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from bfs2.tracking.nucleus_tracker import NucleusTracker

    tracker = NucleusTracker(search_radius=20.0, z_scale=1.0, dist_weight_in_cost=0.5, dump_diagnostics=True)
    prev, curr = _two_track_frame()
    cost = np.array([[0.2, 1.9], [1.9, 0.25]], dtype=np.float32)

    tracker._record_diagnostics(1, prev, curr, cost)
    out = tracker.write_diagnostics_dump(tmp_path)

    assert out is not None and out.exists()
    collector = tracker._get_diagnostics_collector()
    assert len(collector.rows) == 2
