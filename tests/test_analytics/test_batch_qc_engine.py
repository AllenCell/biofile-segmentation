"""Unit tests for bfs2.analytics.batch_qc.engine (run_batch_qc and batch_metadata)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
from batch_qc_synth import FEATURES, make_batches

pytest.importorskip("sklearn")

from bfs2.analytics.batch_qc.engine import batch_metadata, run_batch_qc  # noqa: E402
from bfs2.analytics.batch_qc.types import BatchQCReport, SeverityRubric  # noqa: E402

pytestmark = pytest.mark.unit


def _without_timing(value: Any) -> Any:
    """``value`` with every wall-clock number removed, so two runs can be compared."""
    if isinstance(value, dict):
        return {k: _without_timing(v) for k, v in value.items() if k not in ("seconds", "embed_seconds", "timings")}
    if isinstance(value, list):
        return [_without_timing(v) for v in value]
    return value


@pytest.fixture(scope="module")
def shifted() -> pd.DataFrame:
    return make_batches(shift=1.0, bridge=True, cells_per_unit=150)


def test_run_batch_qc_grades_attributes_and_explains(shifted):
    report = run_batch_qc(shifted, batch_column="batch")
    groups = {g.group: g for g in report.groups}
    assert report.batches == ("B0", "B1", "B2")
    assert report.batch_n == {"B0": 600, "B1": 600, "B2": 600}
    assert groups["intensity:C0"].attribution == "technical-confirmed"
    assert groups["intensity:C0"].grade == "severe"
    assert groups["morphology"].grade == "none"
    assert report.overall_grade == "severe" and report.overall_group in ("intensity:C0", "intensity:C1")
    assert {f.feature for f in report.features} == set(FEATURES)
    assert report.units and report.mixing and report.completeness and report.segmentation is not None
    assert [b.value for b in report.design.bridges] == ["B04", "C04"]
    assert report.corrections == ()
    assert {r.id for r in report.recommendations} >= {"correct:intensity:C0", "correct:intensity:C1"}
    assert set(report.timings) == {
        "select",
        "univariate",
        "units",
        "design",
        "mixing",
        "severity",
        "evaluation",
        "recommend",
        "total",
    }
    assert report.params["volume_column"] == "gpu_volume_um3_C0_nuclei"
    assert report.params["max_cells_per_batch"] == 3000 and report.params["seed"] == 0
    # predicted_class is drawn at random, so batch is not confounded with it: it is the biology to keep.
    assert report.params["evaluation_biology_column"] == "predicted_class"


def test_run_batch_qc_report_round_trips_through_json(shifted):
    report = run_batch_qc(shifted, batch_column="batch")
    assert BatchQCReport.from_dict(json.loads(json.dumps(report.to_dict()))) == report


def test_run_batch_qc_is_deterministic_for_a_seed(shifted):
    first = run_batch_qc(shifted, batch_column="batch", seed=3)
    second = run_batch_qc(shifted, batch_column="batch", seed=3)
    assert _without_timing(first.to_dict()) == _without_timing(second.to_dict())


def test_run_batch_qc_does_not_change_its_input(shifted):
    before = shifted.copy()
    run_batch_qc(shifted, batch_column="batch")
    pd.testing.assert_frame_equal(shifted, before)


def test_run_batch_qc_rubric_changes_grades_not_numbers(shifted):
    lenient = SeverityRubric(eps2=(0.5, 0.7, 0.9), classifier_skill=(0.7, 0.8, 0.9))
    default = run_batch_qc(shifted, batch_column="batch", evaluate=False)
    edited = run_batch_qc(shifted, batch_column="batch", evaluate=False, rubric=lenient)
    assert [g.eps2_median for g in edited.groups] == [g.eps2_median for g in default.groups]
    assert edited.groups[0].grade == "none" and default.groups[0].grade == "severe"
    assert edited.rubric == lenient


def test_run_batch_qc_without_evaluation_marks_corrections_unverified(shifted):
    report = run_batch_qc(shifted, batch_column="batch", evaluate=False)
    correction = next(r for r in report.recommendations if r.id == "correct:intensity:C0")
    assert "Not verified" in correction.plain_text
    assert correction.evidence["evaluations"] == []
    assert report.params["evaluate"] is False


def test_run_batch_qc_reports_progress_for_every_step(shifted):
    calls: list[tuple[str, int, int, str]] = []
    run_batch_qc(shifted, batch_column="batch", evaluate=False, progress_callback=lambda *a: calls.append(a))
    assert [c[1] for c in calls] == list(range(9))
    assert {c[0] for c in calls} == {"batch_qc"} and {c[2] for c in calls} == {8}
    assert calls[-1][3].startswith("Done: overall severe")


def test_run_batch_qc_never_scores_the_batch_unit_or_biology_columns():
    frame = make_batches(shift=1.0, cells_per_unit=100)
    frame["plate"] = frame["batch"].map({"B0": 1, "B1": 2, "B2": 3})
    report = run_batch_qc(frame, batch_column="plate", evaluate=False)
    assert report.batches == ("1", "2", "3")
    assert "plate" not in {f.feature for f in report.features}
    assert report.params["batch_column"] == "plate"


def test_run_batch_qc_restricts_to_feature_columns_and_reports_dropped_ones(shifted):
    columns = [*FEATURES[:3], "object_id", "no_such_column"]
    report = run_batch_qc(shifted, batch_column="batch", feature_columns=columns, evaluate=False)
    assert {f.feature for f in report.features} == set(FEATURES[:3])
    assert report.dropped_features["object_id"] == "identifier, position or metadata column"
    assert report.dropped_features["no_such_column"] == "not in the table"
    assert report.params["feature_columns"] == columns


def test_run_batch_qc_needs_two_batches_and_a_measurement():
    frame = make_batches(n_batches=2, cells_per_unit=50)
    with pytest.raises(ValueError, match="at least two batches"):
        run_batch_qc(frame[frame["batch"] == "B0"], batch_column="batch")
    with pytest.raises(KeyError, match="Batch column 'plate'"):
        run_batch_qc(frame, batch_column="plate")
    with pytest.raises(ValueError, match="No numeric measurement column"):
        run_batch_qc(frame, batch_column="batch", feature_columns=["object_id", "centroid_z"])


def test_run_batch_qc_warns_about_rows_without_a_batch_and_a_missing_unit_column():
    frame = make_batches(shift=1.0, cells_per_unit=100)
    frame.loc[:9, "batch"] = None
    report = run_batch_qc(frame.drop(columns="scene_key"), batch_column="batch", evaluate=False)
    assert "10 rows have no 'batch' value and were left out." in report.warnings
    assert any("Unit column 'scene_key' is not in the table" in w for w in report.warnings)
    assert report.units == () and report.segmentation is None
    assert report.batch_n["B0"] == 390


def test_run_batch_qc_leaves_rows_without_a_batch_out_of_feature_selection():
    # 2000 labelled cells with every value, plus 1000 unlabelled cells with none: counted in the
    # finite-value coverage, they put every feature at 67% (< 80%) and the report refused to run.
    frame = make_batches(n_batches=2, units_per_batch=4, cells_per_unit=250, shift=1.0, seed=4)
    unlabelled = frame.iloc[:1000].copy()
    unlabelled["batch"] = None
    unlabelled[list(FEATURES)] = np.nan
    report = run_batch_qc(pd.concat([frame, unlabelled], ignore_index=True), batch_column="batch", evaluate=False)
    assert "1000 rows have no 'batch' value and were left out." in report.warnings
    assert {f.feature for f in report.features} == set(FEATURES)
    assert not any(c in report.dropped_features for c in FEATURES)
    assert report.batch_n == {"B0": 1000, "B1": 1000}


def test_run_batch_qc_skips_unit_statistics_when_one_batch_has_no_unit_labels():
    # scene_key is present but empty for every B1 row: unit_stats would see one batch and raise,
    # aborting the whole report before the design and mixing analysis.
    frame = make_batches(n_batches=2, units_per_batch=3, cells_per_unit=60, shift=1.0, bridge=True, seed=3)
    frame.loc[frame["batch"] == "B1", "scene_key"] = None
    report = run_batch_qc(frame, batch_column="batch", evaluate=False)
    assert report.units == ()
    assert "Unit column 'scene_key' has values in 1 of 2 batches: unit-level omega2 needs two, so it was skipped." in (
        report.warnings
    )
    assert report.features and report.mixing and report.design is not None and report.design.bridges
    assert report.segmentation is not None


def test_run_batch_qc_with_too_small_a_batch_scores_nothing_and_says_why():
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=100)
    frame = frame.drop(frame.index[(frame["batch"] == "B1")][20:])
    report = run_batch_qc(frame, batch_column="batch")
    assert report.features == () and report.overall_grade == "n/a"
    assert any("No feature had enough finite values" in w for w in report.warnings)
    assert any(r.id == "design:small_batches" for r in report.recommendations)
    assert report.dropped_features[FEATURES[0]].startswith("too few finite values: B1=20")


def _one_small_scene(cells: int = 12) -> pd.DataFrame:
    """One project's cells, batched per scene: S0-S2 with 120 cells each, S3 with ``cells``."""
    frame = make_batches(n_batches=1, units_per_batch=4, cells_per_unit=120, unit_sd=0.5)
    small = frame[frame["scene_key"] == "S3"].head(cells)
    return pd.concat([frame[frame["scene_key"] != "S3"], small], ignore_index=True)


def test_run_batch_qc_leaves_a_small_scene_out_and_scores_the_others():
    report = run_batch_qc(_one_small_scene(), batch_column="scene_key", unit_column=None)
    assert report.batches == ("S0", "S1", "S2")
    assert report.batch_n == {"S0": 120, "S1": 120, "S2": 120}
    assert {f.feature for f in report.features} == set(FEATURES)
    assert report.overall_grade != "n/a"
    assert report.params["batches_left_out"] == {"S3": 12}
    left_out = next(w for w in report.warnings if w.startswith("Left out of scoring"))
    assert "scene_key S3 (12 cells)" in left_out and "The other 3 were scored" in left_out
    assert not any("No feature had enough finite values" in w for w in report.warnings)
    assert all(not e.get("error") for r in report.recommendations for e in r.evidence.get("evaluations", []))


def test_run_batch_qc_keeps_every_batch_when_none_is_small(shifted):
    report = run_batch_qc(shifted, batch_column="batch", evaluate=False)
    assert report.params["batches_left_out"] == {}
    assert not any(w.startswith("Left out of scoring") for w in report.warnings)


def test_run_batch_qc_with_nothing_scored_does_not_call_a_present_unit_column_missing():
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=100)
    frame = frame.drop(frame.index[(frame["batch"] == "B1")][20:])
    report = run_batch_qc(frame, batch_column="batch", evaluate=False)
    assert report.features == ()
    # scene_key is in the table, and segmentation drift was measured on it.
    assert not any("is not in the table" in w for w in report.warnings)
    assert report.segmentation is not None and report.segmentation.unit_column == "scene_key"


def test_run_batch_qc_records_batch_metadata_and_differing_channel_settings(shifted):
    frame = shifted.assign(
        Metadata_Ch0_LaserPower=shifted["batch"].map({"B0": 3.15, "B1": 6.3, "B2": 25.0}),
        Metadata_Ch1_LaserPower=40.7,
    )
    report = run_batch_qc(frame, batch_column="batch", evaluate=False)
    assert report.params["sensitive_channels"] == {"C0": ["LaserPower"]}
    assert report.params["batch_metadata"]["Metadata_Ch0_LaserPower"] == {"B0": "3.15", "B1": "6.3", "B2": "25"}
    groups = {g.group: g for g in report.groups}
    assert groups["intensity:C0"].acquisition_sensitive and not groups["intensity:C1"].acquisition_sensitive


def test_batch_metadata_keeps_close_numeric_settings_distinct():
    frame = pd.DataFrame(
        {
            "batch": ["a", "a", "b", "b"],
            "Metadata_AcquisitionDate": [20251118.0, 20251118.0, 20251119.0, 20251119.0],
            "Metadata_Gain": [1.0000001, 1.0000001, 1.0000002, 1.0000002],
            "Metadata_Mixed": [20251118.0, 20251119.0, 3.0, 3.0],  # two values inside batch a
        }
    )
    assert batch_metadata(frame, "batch") == {
        "Metadata_AcquisitionDate": {"a": "20251118", "b": "20251119"},
        "Metadata_Gain": {"a": "1.0000001", "b": "1.0000002"},
    }


def test_batch_metadata_keeps_one_value_per_batch_columns_only():
    frame = pd.DataFrame(
        {
            "batch": ["a", "a", "b", "b", "c"],
            "Metadata_Chain": ["x", "x", "y", "y", "y"],
            "Metadata_Laser": [3.15, 3.15, 25.0, 25.0, np.nan],
            "Metadata_Well": ["B10", "C10", "B10", "B10", "D10"],
            "Metadata_Empty": [None] * 5,
            "Metadata__source_Chain": ["stem"] * 5,
            "intensity_C0": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    assert batch_metadata(frame, "batch") == {
        "Metadata_Chain": {"a": "x", "b": "y", "c": "y"},
        "Metadata_Laser": {"a": "3.15", "b": "25", "c": None},
    }
    assert batch_metadata(frame, "batch", columns=["Metadata_Chain", "nope"]) == {
        "Metadata_Chain": {"a": "x", "b": "y", "c": "y"}
    }
