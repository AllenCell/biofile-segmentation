"""Tests for bfs2.analytics.explore.qc: standard quality checks reported as findings."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("duckdb")
pd = pytest.importorskip("pandas")

from bfs2.analytics.explore import qc as Q  # noqa: E402
from bfs2.analytics.explore.structured_query import (  # noqa: E402
    Measure,
    StructuredQuery,
    conditions_from_dicts,
    run_query,
)
from bfs2.analytics.explore.views import open_view  # noqa: E402

pytestmark = pytest.mark.unit


def _plate(root: Path, *, counts: list[int], area: bool = False, cell_gap: bool = True) -> Path:
    """One timepoint, a scene per entry of ``counts``; scene 0 has a debris object and an empty column.

    ``cell_gap`` leaves object 2 of every scene without its cell intensity; without it the empty
    column is the only missing measurement.
    """
    size = "gpu_area_um2_C0_nuclei" if area else "gpu_volume_um3_C0_nuclei"
    rows = []
    for s, n in enumerate(counts):
        for o in range(1, n + 1):
            rows.append(
                {
                    "scene_id": f"plate_S{s}",
                    "timepoint": 0,
                    "object_id": o,
                    size: 1.0 if (s == 0 and o == 1) else float(500 + (o % 7) * 10),
                    "gpu_int_mean_C0_nuclei": float(o),
                    "gpu_int_mean_C0_cell": None if (cell_gap and o == 2) else float(o),
                    "cp_Volume_C0_nuclei": 7.0,  # constant
                    "cp_Area_C0_cell": None,  # empty
                }
            )
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).astype({"cp_Area_C0_cell": "float64"}).to_parquet(root / "features" / "features.parquet")
    run = root / "classifier_predictions" / "rf_1"
    run.mkdir(parents=True)
    preds = [
        {"scene_id": r["scene_id"], "timepoint": 0, "object_id": r["object_id"]}
        | {"predicted_class": "x", "confidence": 0.3 if r["object_id"] == 3 else 0.95}
        for r in rows
        if r["object_id"] != 4
    ]
    pd.DataFrame(preds).to_csv(run / "predictions.csv", index=False)
    return root


def _movie(root: Path) -> Path:
    """One scene, 4 timepoints: track 1 spans all, track 2 one frame, tracks 3+4 are daughters of 1."""
    rows, lut = [], []
    layout = {1: [0, 1, 2, 3], 2: [1], 3: [2, 3], 4: [2, 3]}
    parents = {3: 1, 4: 1}
    oid = 0
    for track, tps in layout.items():
        for t in tps:
            oid += 1
            rows.append({"scene_id": "m_S0", "timepoint": t, "object_id": oid, "gpu_volume_um3_C0_nuclei": 100.0})
            lut.append(
                {
                    "scene_id": "m_S0",
                    "timepoint": t,
                    "object_id": oid,
                    "track_id": track,
                    "parent_id": parents.get(track),
                }
            )
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "features" / "features.parquet")
    folder = root / "tracked" / "run" / "m_S0"
    folder.mkdir(parents=True)
    pd.DataFrame(lut).to_csv(folder / "object_id_to_track_id.csv", index=False)
    return root


def _by_check(findings: Q.QCFindings) -> dict[str, Q.QCFinding]:
    return {f.check: f for f in findings.findings}


def test_robust_z_uses_mad_then_mean_absolute_deviation():
    z, med, scale, method = Q.robust_z([1.0, 2.0, 3.0, 4.0, 100.0])
    assert med == 3.0 and scale == pytest.approx(1.4826)
    assert z[-1] == pytest.approx(97 / 1.4826)
    assert "MAD" in method
    z2, _, scale2, method2 = Q.robust_z([5.0, 5.0, 5.0, 5.0, 10.0])
    assert scale2 == pytest.approx(1.2533 * 1.0) and "mean absolute deviation" in method2
    assert z2[-1] == pytest.approx(5 / 1.2533)
    assert Q.robust_z([2.0, 2.0])[0] == [0.0, 0.0]
    assert Q.robust_z([]) == ([], 0.0, 0.0, "no values")


def test_qc_flags_an_injected_high_count_scene_with_its_z(tmp_path):
    view = open_view(_plate(tmp_path / "p", counts=[20, 21, 19, 20, 22, 18, 100]))
    try:
        result = Q.qc_checks(view)
        scene = _by_check(result)["scene_object_count"]
        assert result.findings[0] is scene
        assert scene.severity == "outlier"
        assert scene.numbers["outliers"][0]["scene"] == "S6"
        assert scene.numbers["outliers"][0]["z"] == pytest.approx((100 - 20) / 1.4826, rel=1e-3)
        assert scene.where == ({"column": "scene_key", "op": "not_in", "value": ["S6"]},)
    finally:
        view.close()


def test_qc_borderline_scene_is_a_warning():
    finding = Q._scene_outliers("c", "count", {f"S{i}": v for i, v in enumerate([10, 11, 9, 10, 12, 8, 15])}, "n", "m")
    assert finding.severity == "warning"
    assert finding.numbers["borderline"][0]["scene"] == "S6"


def test_qc_completeness_empty_constant_and_classifier(tmp_path):
    view = open_view(_plate(tmp_path / "p", counts=[10, 10, 10]))
    try:
        result = Q.qc_checks(view)
        found = _by_check(result)
        comp = found["completeness"]
        assert comp.numbers["objects_incomplete"] == 3  # object 2 of each scene; the empty column is left out
        assert comp.numbers["by_compartment"]["cell"]["objects_missing"] == 3
        assert comp.numbers["columns_empty"] == 1
        assert comp.where == ({"column": "gpu_int_mean_C0_cell", "op": "not_null"},)
        bad = found["empty_or_constant_features"]
        assert bad.numbers["empty_examples"] == ["cp_Area_C0_cell"]
        assert bad.numbers["constant_examples"] == ["cp_Volume_C0_nuclei"]
        cls = found["classifier_coverage"]
        assert cls.numbers["runs"][0]["unlabelled"] == 3
        assert cls.numbers["runs"][0]["low_confidence"] == 3
        assert found["scene_object_count"].severity == "info"  # fewer than 5 scenes
        assert result.size_column == "gpu_volume_um3_C0_nuclei"
        assert [f.severity for f in result.findings] == sorted(
            (f.severity for f in result.findings), key=lambda s: {"outlier": 0, "warning": 1, "info": 2}[s]
        )
        assert result.to_dict()["project"] == "p"
    finally:
        view.close()


def test_qc_completeness_leaves_an_empty_column_out_of_the_per_object_count(tmp_path):
    """Test that one all-empty column does not make every object incomplete.

    Regression: the empty cp_Area column joined the per-object predicate, so the summary read
    "30 of 30 objects (100.00%) miss at least one" while only object 2 of each scene missed a value.
    """
    view = open_view(_plate(tmp_path / "p", counts=[10, 10, 10]))
    try:
        comp = _by_check(Q.qc_checks(view))["completeness"]
        assert comp.numbers["objects_incomplete"] == 3
        assert comp.numbers["fraction"] == pytest.approx(0.1)
        assert comp.summary.startswith("3 of 30 objects (10.00%) miss at least one of 4 measurements")
        assert comp.numbers["measurement_columns"] == 5 and comp.numbers["columns_empty"] == 1
    finally:
        view.close()


def test_qc_completeness_where_never_selects_zero_objects(tmp_path):
    """Test that a project whose only missing column is all-empty gets no where that drops every object.

    Regression: ``most`` fell back to the empty column, so the suggested ``{column: most, op: not_null}``
    selected zero objects and a caller applying it dropped the whole project.
    """
    view = open_view(_plate(tmp_path / "p", counts=[10, 10, 10], cell_gap=False))
    try:
        comp = _by_check(Q.qc_checks(view))["completeness"]
        kept = run_query(
            view, StructuredQuery(measures=(Measure("*", "count"),), where=conditions_from_dicts(comp.where))
        )
        assert kept.rows[0][0] == 30
        assert comp.severity == "info"
        assert comp.numbers["columns_empty"] == 1
        assert (
            comp.summary == "Every object has every one of the 4 non-empty measurements (1 empty column(s) left out)."
        )
    finally:
        view.close()


def test_qc_debris_where_round_trips_into_a_query(tmp_path):
    view = open_view(_plate(tmp_path / "p", counts=[10, 10, 10]))
    try:
        debris = _by_check(Q.qc_checks(view))["debris_and_oversize"]
        assert debris.numbers["n_small"] == 1
        kept = run_query(
            view, StructuredQuery(measures=(Measure("*", "count"),), where=conditions_from_dicts(debris.where))
        )
        assert kept.rows[0][0] == 29
    finally:
        view.close()


def test_qc_debris_where_keeps_the_exact_thresholds_the_counts_used(tmp_path):
    """Test that the suggested where keeps every object the counts call in range.

    Regression: the where carried thresholds rounded to 4 significant digits, so an object at
    123.48 (above the exact 0.1 x 1234.567 = 123.4567, not counted as debris) failed ``>= 123.5``
    and a caller applying the where dropped one more object than the finding reported.
    """
    root = tmp_path / "p"
    sizes = [1234.567] * 9 + [123.48]
    rows = [
        {"scene_id": "plate_S0", "timepoint": 0, "object_id": o, "gpu_volume_um3_C0_nuclei": v}
        for o, v in enumerate(sizes, start=1)
    ]
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "features" / "features.parquet")
    view = open_view(root)
    try:
        debris = _by_check(Q.qc_checks(view))["debris_and_oversize"]
        assert debris.numbers["n_small"] == 0 and debris.numbers["n_large"] == 0
        assert debris.numbers["below"] == pytest.approx(123.5)  # displayed rounded
        kept = run_query(
            view, StructuredQuery(measures=(Measure("*", "count"),), where=conditions_from_dicts(debris.where))
        )
        assert kept.rows[0][0] == len(sizes)
    finally:
        view.close()


def test_size_column_prefers_gpu_volume_then_area(tmp_path):
    view = open_view(_plate(tmp_path / "a", counts=[3], area=True))
    try:
        assert Q.size_column(view) == "gpu_area_um2_C0_nuclei"
    finally:
        view.close()


def test_qc_tracks_lengths_full_movie_and_divisions(tmp_path):
    view = open_view(_movie(tmp_path / "m"))
    try:
        tracks = _by_check(Q.qc_checks(view))["tracks"]
        assert tracks.numbers["tracks"] == 4
        assert tracks.numbers["short_tracks"] == 3  # 1, 2 and 2 frames < 3
        assert tracks.numbers["full_movie_tracks"] == 1
        assert tracks.numbers["divisions"] == 1
        assert tracks.numbers["mean_frames"] == pytest.approx(9 / 4)
        assert tracks.severity == "warning"
    finally:
        view.close()


def test_qc_on_untracked_project_has_no_track_check(tmp_path):
    view = open_view(_plate(tmp_path / "p", counts=[5, 5]))
    try:
        assert "tracks" not in Q.qc_checks(view).checks_run
    finally:
        view.close()
