"""Unit tests for the pure lineage/tracking QC analyzers + export."""

from __future__ import annotations

import json

import pytest

from bfs2.analytics.lineage_qc import (
    FAILURE_MODE_LEGEND,
    _classifier_token,
    _safe_stem,
    _write_instance_diagnostics_csv,
    build_lineage_qc_report,
    collapse_continuation_chains,
    find_conservation_violations,
    find_continuation_links,
    write_lineage_qc_report,
)
from bfs2.analytics.track_diagnostics import (
    InstanceDiagnostics,
    LinkCostTerms,
    TrackingConfigSnapshot,
)


def _make_cfg() -> TrackingConfigSnapshot:
    return TrackingConfigSnapshot(
        search_radius=25.0,
        search_radius_source="auto",
        dist_weight=0.03,
        size_weight=0.1,
    )


def _make_diags() -> list[InstanceDiagnostics]:
    """Two instances: one clean, one flagged ``weak_link_high_cost``."""
    clean = InstanceDiagnostics(
        track_id=1,
        timepoint=0,
        object_id=10,
        predicted_class="interphase",
        class_probability=0.9,
        centroid_x=1.0,
        centroid_y=2.0,
        centroid_z=3.0,
        displacement=None,
        velocity=None,
        prev_track_id=None,
        iou_with_prev=0.8,
        iou_source="proxy",
        candidate_track_ids=[],
        candidate_object_ids=[],
        n_candidates=0,
        best_alt_cost=None,
        search_radius_used=25.0,
        cost=LinkCostTerms(0.1, 0.0, 0.0, 0.0, 0.1, "distance"),
        failure_mode="none",
        failure_reason="",
    )
    flagged = InstanceDiagnostics(
        track_id=1,
        timepoint=1,
        object_id=11,
        predicted_class="mitotic",
        class_probability=0.6,
        centroid_x=5.0,
        centroid_y=6.0,
        centroid_z=7.0,
        displacement=20.0,
        velocity=4.0,
        prev_track_id=1,
        iou_with_prev=0.2,
        iou_source="mask",
        candidate_track_ids=[2, 3],
        candidate_object_ids=[22, 33],
        n_candidates=2,
        best_alt_cost=0.95,
        search_radius_used=25.0,
        cost=LinkCostTerms(0.8, 0.09, 0.0, 0.0, 0.89, "distance"),
        failure_mode="weak_link_high_cost",
        failure_reason="link barely survived; dominant term = distance → tune its weight",
    )
    return [clean, flagged]


_REPRO = {
    "git": {"commit": "abcdef1234567890", "branch": "feat/data-viewer-polish", "dirty": True},
    "config_hash": "0011223344556677",
    "bfs2_version": "2.20.0",
}
_CLF = {
    "predictions_name": "resnet_v3",
    "predictions_path": "/proj/predictions/resnet_v3.csv",
    "extra_predictions": ["baseline"],
}

# Lineage convention: {child_track_id: [parent_track_id, ...]}.
_LINEAR = {2: [1], 3: [2]}  # parent 1 -> 2 -> 3 (single-child relabels)
_DIVISION = {11: [10], 12: [10]}  # genuine division: parent 10 -> daughters 11, 12


@pytest.mark.unit
def test_find_continuation_links_flags_single_child_parents():
    links = find_continuation_links(
        _LINEAR,
        time_spans={1: (0, 4), 2: (5, 9), 3: (10, 14)},
        first_volumes={2: 50.0, 3: 48.0},
        last_volumes={1: 52.0, 2: 51.0},
    )
    by_parent = {link.parent_track_id: link for link in links}
    assert set(by_parent) == {1, 2}  # both single-child parents
    assert by_parent[1].child_track_id == 2
    assert by_parent[1].parent_t_end == 4
    assert by_parent[1].child_t_start == 5
    assert by_parent[1].gap_frames == 1
    assert by_parent[1].volume_ratio == pytest.approx(50.0 / 52.0)


@pytest.mark.unit
def test_find_continuation_links_ignores_real_divisions():
    assert find_continuation_links(_DIVISION) == []
    assert find_continuation_links({}) == []


@pytest.mark.unit
def test_collapse_continuation_chains_joins_runs():
    links = find_continuation_links({2: [1], 3: [2], 4: [3]})
    chains = collapse_continuation_chains(links)
    assert len(chains) == 1
    assert chains[0].track_ids == [1, 2, 3, 4]
    assert chains[0].n_links == 3


@pytest.mark.unit
def test_collapse_continuation_chains_stops_at_division():
    # 3 divides into 4 and 5, so the chain is 1->2->3 and stops there.
    links = find_continuation_links({2: [1], 3: [2], 4: [3], 5: [3]})
    chains = collapse_continuation_chains(links)
    assert len(chains) == 1
    assert chains[0].track_ids == [1, 2, 3]


@pytest.mark.unit
def test_collapse_continuation_chains_cycle_terminates():
    # A 1<->2 cycle must not hang and yields no chain head.
    links = find_continuation_links({2: [1], 1: [2]})
    assert collapse_continuation_chains(links) == []


@pytest.mark.unit
def test_find_conservation_violations_flags_out_of_band():
    viols = find_conservation_violations(
        {10: 1.0, 20: 1.4, 30: 0.5},
        graph={11: [10], 12: [10], 21: [20], 22: [20], 31: [30], 32: [30]},
        first_volumes={11: 30.0, 12: 30.0},
        last_volumes={20: 40.0},
        time_spans={20: (0, 7)},
    )
    by_parent = {v.parent_track_id: v for v in viols}
    assert set(by_parent) == {20, 30}  # 1.0 is within [0.85, 1.15]; 20 high, 30 low
    assert by_parent[20].direction == "high"
    assert by_parent[30].direction == "low"
    assert by_parent[20].daughter_track_ids == [21, 22]
    assert by_parent[20].parent_predivision_volume == 40.0
    assert by_parent[20].division_timepoint == 7


@pytest.mark.unit
def test_find_conservation_violations_custom_bounds():
    viols = find_conservation_violations({10: 1.1}, low=0.95, high=1.05)
    assert len(viols) == 1 and viols[0].direction == "high"


@pytest.mark.unit
def test_build_lineage_qc_report_is_serializable_with_counts():
    links = find_continuation_links(_LINEAR)
    chains = collapse_continuation_chains(links)
    viols = find_conservation_violations({10: 1.4}, graph=_DIVISION)
    report = build_lineage_qc_report("S0", links, chains, viols, generated_at="2026-01-01T00:00:00")
    assert json.dumps(report)  # serializable
    assert report["summary"] == {
        "continuation_links": 2,
        "continuation_chains": 1,
        "conservation_violations": 1,
        "instance_diagnostics": 0,
    }
    assert report["conservation_bounds"] == {"low": 0.85, "high": 1.15}
    assert report["frame_interval_min"] == 5.0


@pytest.mark.unit
def test_write_lineage_qc_report_writes_summary_files(tmp_path):
    links = find_continuation_links(_LINEAR, time_spans={1: (0, 4), 2: (5, 9), 3: (10, 14)})
    chains = collapse_continuation_chains(links)
    viols = find_conservation_violations({10: 1.4}, graph=_DIVISION)
    report = build_lineage_qc_report("S0", links, chains, viols, generated_at="2026-01-01T00:00:00")
    paths = write_lineage_qc_report(report, tmp_path)
    # json + md + summary csv + wide _instances.csv (always written, even when empty)
    assert len(paths) == 4
    suffixes = {p.suffix for p in paths}
    assert suffixes == {".json", ".md", ".csv"}
    assert any(p.name.endswith("_instances.csv") for p in paths)
    json_path = next(p for p in paths if p.suffix == ".json")
    assert json.loads(json_path.read_text(encoding="utf-8"))["scene"] == "S0"
    md = next(p for p in paths if p.suffix == ".md").read_text(encoding="utf-8")
    assert "Paste this into Claude" in md
    assert "0.85" in md and "1.15" in md
    csv_text = next(p for p in paths if p.suffix == ".csv" and not p.name.endswith("_instances.csv")).read_text(
        encoding="utf-8"
    )
    assert "kind" in csv_text.splitlines()[0]
    assert "continuation_chain" in csv_text
    assert "conservation_violation" in csv_text


# --------------------------------------------------------------------------- #
# §5.4 / §5.10 — instance diagnostics + provenance embedding                  #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_build_lineage_qc_report_embeds_tracking_config():
    report = build_lineage_qc_report("S0", [], [], [], generated_at="2026-01-01T00:00:00", config_snapshot=_make_cfg())
    assert json.dumps(report)  # still serializable
    assert report["tracking_config"]["search_radius"] == 25.0
    assert report["tracking_config"]["search_radius_source"] == "auto"
    assert report["tracking_config"]["size_weight"] == 0.1
    assert report["provenance"]["tracking_config"] == report["tracking_config"]


@pytest.mark.unit
def test_build_lineage_qc_report_embeds_instance_diagnostics_and_failure_summary():
    diags = _make_diags()
    report = build_lineage_qc_report("S0", [], [], [], generated_at="2026-01-01T00:00:00", instance_diagnostics=diags)
    assert report["summary"]["instance_diagnostics"] == 2
    assert len(report["instance_diagnostics"]) == 2
    assert report["instance_diagnostics"][1]["failure_mode"] == "weak_link_high_cost"
    # nested cost dataclass is flattened via asdict
    assert report["instance_diagnostics"][1]["cost"]["total_cost"] == 0.89
    assert report["failure_mode_summary"] == {"none": 1, "weak_link_high_cost": 1}
    assert json.dumps(report)


@pytest.mark.unit
def test_build_lineage_qc_report_embeds_provenance_block():
    report = build_lineage_qc_report(
        "S0",
        [],
        [],
        [],
        generated_at="2026-01-01T00:00:00",
        classifier=_CLF,
        reproducibility=_REPRO,
    )
    prov = report["provenance"]
    assert prov["scene"] == "S0"
    assert prov["classifier"]["predictions_name"] == "resnet_v3"
    assert prov["reproducibility"]["git"]["commit"] == "abcdef1234567890"
    assert prov["reproducibility"]["config_hash"] == "0011223344556677"
    assert prov["reproducibility"]["bfs2_version"] == "2.20.0"
    assert prov["generated_at"] == "2026-01-01T00:00:00"


@pytest.mark.unit
def test_build_lineage_qc_report_no_optionals_is_backward_compatible():
    report = build_lineage_qc_report("S0", [], [], [], generated_at="2026-01-01T00:00:00")
    assert report["tracking_config"] is None
    assert report["instance_diagnostics"] == []
    assert report["failure_mode_summary"] == {}
    assert report["provenance"]["classifier"] is None
    assert report["provenance"]["reproducibility"] is None
    assert json.dumps(report)


@pytest.mark.unit
def test_classifier_token_uses_predictions_name():
    report = build_lineage_qc_report("S0", [], [], [], classifier=_CLF)
    assert _classifier_token(report) == "resnet-v3"  # sanitized underscore


@pytest.mark.unit
def test_classifier_token_falls_back_to_noclf():
    assert _classifier_token(build_lineage_qc_report("S0", [], [], [])) == "noclf"
    no_name = build_lineage_qc_report("S0", [], [], [], classifier={"predictions_name": None})
    assert _classifier_token(no_name) == "noclf"


@pytest.mark.unit
def test_safe_stem_includes_scene_and_classifier():
    stem = _safe_stem("S 0", "resnet/v3", "2026-01-01T00:00:00")
    assert stem.startswith("lineage_qc_S-0_resnet-v3_")
    assert _safe_stem("", "", "").startswith("lineage_qc_all_noclf_")


@pytest.mark.unit
def test_markdown_report_has_provenance_config_table_and_legend(tmp_path):
    diags = _make_diags()
    report = build_lineage_qc_report(
        "S0",
        [],
        [],
        [],
        generated_at="2026-01-01T00:00:00",
        config_snapshot=_make_cfg(),
        instance_diagnostics=diags,
        classifier=_CLF,
        reproducibility=_REPRO,
    )
    paths = write_lineage_qc_report(report, tmp_path)
    md = next(p for p in paths if p.suffix == ".md").read_text(encoding="utf-8")
    # provenance line: short git + config_hash + dirty marker
    assert "git abcdef12-dirty" in md
    assert "config_hash 00112233" in md
    assert "Classifier: `resnet_v3`" in md
    # cost-config table
    assert "## Tracking cost-function configuration" in md
    assert "search_radius (auto)" in md
    # per-instance flagged table + the failure mode shows up
    assert "## Per-instance diagnostics (flagged)" in md
    assert "weak_link_high_cost" in md
    # failure-mode legend lists the documented knob hint
    assert "## Failure-mode legend" in md
    for mode in FAILURE_MODE_LEGEND:
        assert f"`{mode}`" in md


@pytest.mark.unit
def test_markdown_report_handles_no_flagged_instances(tmp_path):
    report = build_lineage_qc_report("S0", [], [], [], generated_at="2026-01-01T00:00:00")
    paths = write_lineage_qc_report(report, tmp_path)
    md = next(p for p in paths if p.suffix == ".md").read_text(encoding="utf-8")
    assert "_No instances tripped a failure-mode heuristic._" in md
    assert "Provenance: —" in md  # no reproducibility supplied


@pytest.mark.unit
def test_write_instance_diagnostics_csv_is_wide_and_stamped(tmp_path):
    report = build_lineage_qc_report("S0", [], [], [], instance_diagnostics=_make_diags(), classifier=_CLF)
    path = _write_instance_diagnostics_csv(report, tmp_path / "inst.csv")
    text = path.read_text(encoding="utf-8")
    header = text.splitlines()[0]
    # self-describing: scene + classifier_run stamped on every row
    assert "scene" in header and "classifier_run" in header
    # flattened cost terms + failure metadata present
    assert "total_cost" in header and "dominant_term" in header and "failure_reason" in header
    lines = text.splitlines()
    assert len(lines) == 3  # header + 2 instances
    assert all("S0,resnet-v3" in ln for ln in lines[1:])
    # list columns space-joined
    assert "2 3" in text  # candidate_track_ids of the flagged instance


@pytest.mark.unit
def test_write_lineage_qc_report_writes_instances_csv_and_svg(tmp_path):
    report = build_lineage_qc_report(
        "S0", [], [], [], generated_at="2026-01-01T00:00:00", instance_diagnostics=_make_diags()
    )
    paths = write_lineage_qc_report(report, tmp_path, svg="<svg>tree</svg>")
    suffixes = sorted(p.name for p in paths)
    assert any(p.name.endswith("_instances.csv") for p in paths)
    assert any(p.suffix == ".svg" for p in paths)
    svg_text = next(p for p in paths if p.suffix == ".svg").read_text(encoding="utf-8")
    assert svg_text == "<svg>tree</svg>"
    # every artifact shares the classifier (noclf) + scene stem
    assert all("lineage_qc_S0_noclf_" in name for name in suffixes)


@pytest.mark.unit
def test_write_lineage_qc_report_omits_svg_when_none(tmp_path):
    report = build_lineage_qc_report("S0", [], [], [], generated_at="2026-01-01T00:00:00")
    paths = write_lineage_qc_report(report, tmp_path)
    assert not any(p.suffix == ".svg" for p in paths)
    assert len(paths) == 4  # json + md + csv + _instances.csv
