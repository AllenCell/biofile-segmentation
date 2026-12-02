"""Tests for bfs2.analytics.explore.describe: the compact project description."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("duckdb")
pd = pytest.importorskip("pandas")

from bfs2.analytics.explore import describe as D  # noqa: E402
from bfs2.analytics.explore.views import open_view  # noqa: E402

pytestmark = pytest.mark.unit

STEM = "3500008161_20251118_Nikon1_25.23_40.6"
CHAIN = "_BROffsetCorrected_Crop"


def _project(root: Path, *, scenes: int = 4, per_scene: int = 10, well: bool = False, timepoints: int = 1) -> Path:
    """Features with a 3-column block missing on objects 1-2, plus two columns missing 3 rows each on DIFFERENT rows."""
    rows = []
    for s in range(scenes):
        for t in range(timepoints):
            for o in range(1, per_scene + s + 1):
                row = {
                    "scene_id": f"{STEM}_S{s}",
                    "timepoint": t,
                    "object_id": o,
                    f"gpu_volume_um3_C0_nuclei{CHAIN}": float(100 + o),
                    f"gpu_int_mean_C0_nuclei{CHAIN}": float(o),
                    f"gpu_int_std_C0_nuclei{CHAIN}": float(o) / 2,
                    "cp_Contrast_3_00_64_C0_nuclei": float(o) / 3,
                    "cp_NeighborLabelIDs_C0_nuclei": "1;2",
                    "gpu_int_mean_C0_cell": float(o),
                    "gpu_int_std_C0_cell": float(o),
                }
                if s == 0 and o <= 2:  # the co-null block: 3 nuclei columns on the same 2 rows
                    for c in (
                        f"gpu_volume_um3_C0_nuclei{CHAIN}",
                        f"gpu_int_mean_C0_nuclei{CHAIN}",
                        f"gpu_int_std_C0_nuclei{CHAIN}",
                    ):
                        row[c] = None
                if s == 1 and o <= 3:  # equal count (3), different rows
                    row["gpu_int_mean_C0_cell"] = None
                if s == 2 and o <= 3:
                    row["gpu_int_std_C0_cell"] = None
                if well:
                    row["Metadata_Well"] = f"B0{s + 1}"
                rows.append(row)
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "features" / "features.parquet")
    run = root / "classifier_predictions" / "rf_20260101"
    run.mkdir(parents=True)
    preds = [
        {"scene_id": r["scene_id"], "timepoint": r["timepoint"], "object_id": r["object_id"]}
        | {"predicted_class": "big" if r["object_id"] > 5 else "small", "confidence": 0.8}
        for r in rows
        if r["object_id"] != 1  # object 1 of every scene stays unlabelled
    ]
    pd.DataFrame(preds).to_csv(run / "predictions.csv", index=False)
    return root


@pytest.fixture
def view(tmp_path):
    v = open_view(_project(tmp_path / "plate"))
    yield v
    v.close()


def test_describe_counts_scenes_classes_and_tokens(view):
    brief = D.describe(view).projects[0]
    assert brief.objects == 10 + 11 + 12 + 13
    assert brief.scenes is not None and brief.scenes.count == 4
    assert (brief.scenes.min, brief.scenes.max, brief.scenes.median) == (10, 13, 11.5)
    assert brief.scenes.smallest[0] == ("S0", 10)
    assert brief.data_type == "single_timepoint_multiscene"
    assert brief.dims == "3D"
    assert brief.timepoints == 1 and brief.tracks == 0
    classes = dict(brief.classifiers[0].classes)
    assert classes["<none>"] == 4 and brief.classifiers[0].classes_total == 2
    assert brief.classifiers[0].training_features == "unknown"
    assert brief.scene_name_tokens["barcode"] == "3500008161"
    assert brief.scene_name_tokens["instrument"] == "Nikon1"
    assert brief.column_suffix == CHAIN


def test_describe_merges_co_null_columns_but_not_equal_counts_on_different_rows(view):
    brief = D.describe(view).projects[0]
    by_size = {(len(p.columns), p.rows_missing) for p in brief.missing_patterns}
    assert (3, 2) in by_size  # the nuclei block
    cell_patterns = [p for p in brief.missing_patterns if p.rows_missing == 3]
    assert len(cell_patterns) == 2 and all(len(p.columns) == 1 for p in cell_patterns)
    assert all(p.same_rows for p in brief.missing_patterns)
    d = brief.to_dict()
    block = next(p for p in d["missing_patterns"] if p["columns"] == 3)
    assert block["examples"][0] == "gpu_volume_um3_C0_nuclei"  # suffix stripped
    assert block["families"] == {"morphology": 1, "intensity": 2}


def test_describe_families_non_numeric_and_compact_dict(view):
    d = D.describe(view).to_dict()
    proj = d["projects"][0]
    assert proj["families"]["texture"]["count"] == 1
    assert proj["families"]["intensity"]["compartments"] == ["cell", "nuclei"]
    assert proj["non_numeric"] == ["cp_NeighborLabelIDs_C0_nuclei"]
    assert "columns_not_shared" not in d
    assert len(json.dumps(d)) < 6000
    assert any("same 2 rows" in n for n in proj["notes"])


def test_describe_reports_wells_when_annotated(tmp_path):
    v = open_view(_project(tmp_path / "p", well=True))
    try:
        assert D.well_column(v) == "Metadata_Well"
        brief = D.describe_view(v)
        assert brief.wells is not None and brief.wells.count == 4
        assert brief.data_type == "plate"
    finally:
        v.close()


def test_describe_multi_project_reports_columns_not_shared(tmp_path):
    a = open_view(_project(tmp_path / "a"))
    b = open_view(_project(tmp_path / "b", well=True))
    try:
        brief = D.describe([a, b])
        assert len(brief.projects) == 2
        assert brief.columns_not_shared == {
            "count": 1,
            "examples": ["Metadata_Well"],
            "missing_by_project": {"a": 1, "b": 0},
        }
    finally:
        a.close()
        b.close()


def test_describe_rejects_empty_list():
    with pytest.raises(ValueError, match="at least one"):
        D.describe([])


def test_missing_counts_and_measurement_columns(view):
    counts = D.missing_counts(view, ["gpu_int_mean_C0_cell", "object_id"])
    assert counts == {"gpu_int_mean_C0_cell": 3, "object_id": 0}
    measures = D.measurement_columns(view)
    assert "cp_Contrast_3_00_64_C0_nuclei" in measures
    assert "object_id" not in measures and "confidence" not in measures


def test_missing_patterns_marks_unverified_remainder(view, monkeypatch):
    monkeypatch.setattr(D, "_MAX_PATTERN_ANCHORS", 1)
    counts = {"gpu_int_mean_C0_cell": 3, "gpu_int_std_C0_cell": 3}
    pats = D.missing_patterns(view, counts, 46)
    assert [p.same_rows for p in pats] == [True, False]


def test_group_counts_and_dims():
    assert D._dims(["gpu_area_um2_C0_nuclei"]) == "2D"
    assert D._dims(["gpu_centroid_z_um_C0_nuclei"]) == "3D"
    assert D._dims(["x"]) == "unknown"
    assert D._strip(f"a{CHAIN}", CHAIN) == "a"
    assert D._strip("a", CHAIN) == "a"


def test_scene_column(view):
    assert D.scene_column(view) == "scene_id"


def test_plate_column_matches_metadata_plate_in_any_case(view, monkeypatch):
    monkeypatch.setattr(view, "columns", {"scene_id": "VARCHAR", "Metadata_Well": "VARCHAR"})
    assert D.plate_column(view.columns) is None
    monkeypatch.setattr(view, "columns", {"scene_id": "VARCHAR", "metadata_plate": "VARCHAR"})
    assert D.plate_column(view.columns) == "metadata_plate"


def test_plate_column_reads_dataframe_columns_and_skips_non_text_names():
    frame = pd.DataFrame({0: [1], "METADATA_PLATE": ["P1"], "Metadata_Well": ["A01"]})
    assert D.plate_column(frame.columns) == "METADATA_PLATE"
    assert D.plate_column(pd.DataFrame({0: [1]}).columns) is None


def test_describe_counts_a_well_once_per_plate(tmp_path):
    """Test that the same well name on two plates counts as two wells.

    Regression: wells were counted by name alone, so B01 and B02 on plates P1 and P2 read as
    2 wells instead of 4, while compare_groups and per-replicate queries already kept them apart.
    """
    root = _project(tmp_path / "p", well=True)
    frame = pd.read_parquet(root / "features" / "features.parquet")
    scene = frame["scene_id"].str.extract(r"S(\d+)$")[0].astype(int)
    frame["Metadata_Plate"] = ["P1" if s < 2 else "P2" for s in scene]
    frame["Metadata_Well"] = ["B01" if s % 2 == 0 else "B02" for s in scene]
    frame.to_parquet(root / "features" / "features.parquet")
    v = open_view(root)
    try:
        wells = D.describe_view(v).wells
        assert wells is not None and wells.column == "Metadata_Well"
        assert wells.count == 4
        assert wells.smallest[0] == ("P1:B01", 10) and wells.largest[0] == ("P2:B02", 13)
    finally:
        v.close()


def test_describe_note_does_not_claim_same_rows_for_an_unverified_pattern(view, monkeypatch):
    """Test that an unverified remainder is not described as missing on the same rows.

    Regression: the note read "3 columns are missing on the same 2 rows" for a pattern whose
    columns only shared a missing COUNT (same_rows=False).
    """
    monkeypatch.setattr(D, "_MAX_PATTERN_ANCHORS", 0)
    brief = D.describe_view(view)
    assert not brief.missing_patterns[0].same_rows
    assert not any("on the same" in n for n in brief.notes)
    assert any(n.startswith("3 columns are each missing on 2 rows") and "not verified" in n for n in brief.notes)
