"""bfs2.api.run_qc_report / run_batch_correct: the batch-QC report and the corrected table, end to end.

Two tiny synthetic projects (one with a +40% channel-0 intensity offset) go through the real
multi-project store, metadata harvester, batch-QC engine and report writer. The projects are
only ever read: every test that runs the API checks that nothing new appears under them.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2 import api
from bfs2.types import BatchCorrectionRequest, QCReportRequest

pytestmark = pytest.mark.unit

CHAIN = "BROffsetCorrected_Crop"


def _project(root: Path, *, gain: float = 1.0, seed: int = 0, scenes: int = 3, per_scene: int = 120) -> Path:
    """A project with ``features/<CHAIN>_features.csv``: 4 channel-0 intensities, 2 morphology columns."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(scenes):
        for i in range(per_scene):
            row = {"scene_id": f"plate_{root.name}_S{s}", "timepoint": 1, "object_id": i + 1}
            for k, stat in enumerate(("mean", "std", "median", "max")):
                row[f"gpu_int_{stat}_C0_nuclei_{CHAIN}"] = rng.lognormal(6 + k * 0.1, 0.25) * gain
            row[f"gpu_volume_um3_C0_nuclei_{CHAIN}"] = rng.normal(800, 90)
            row["cp_Solidity_C0_nuclei"] = rng.uniform(0.8, 1.0)
            rows.append(row)
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(root / "features" / f"{CHAIN}_features.csv", index=False)
    return root


def _tree(root: Path) -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob("*")}


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    """Keep the per-user parquet and header caches inside the test's tmp_path."""
    cache = tmp_path / "user_cache"
    monkeypatch.setattr(api, "_batch_qc_cache_dir", lambda: cache)
    return cache


@pytest.fixture
def projects(tmp_path):
    return [_project(tmp_path / "proj_a", seed=1), _project(tmp_path / "proj_b", gain=1.4, seed=2)]


# ---------------------------------------------------------------------------- small helpers


def test_error_text_unquotes_a_key_error():
    assert api._error_text(KeyError("Batch column x is missing")) == "Batch column x is missing"
    assert api._error_text(ValueError("plain")) == "plain"


def test_rounded_formats_or_says_na():
    assert api._rounded(None) == "n/a"
    assert api._rounded(0.12345) == "0.123"


def test_batch_sources_reads_the_harvested_columns_for_auto():
    assert api._batch_sources(("auto",)) == ("Metadata_Instrument", "Metadata_AcquisitionDate")
    assert api._batch_sources(("Metadata_Plate", "dataset_id")) == ("Metadata_Plate", "dataset_id")


def test_combined_is_missing_where_any_part_is():
    frame = pd.DataFrame({"a": ["x", "y", None], "b": ["1", None, "3"]})
    combined = api._combined(frame, ["a", "b"])
    assert combined.iloc[0] == "x | 1"
    assert combined.iloc[1:].isna().all()


def test_report_label_from_title_root_or_count(tmp_path):
    one = QCReportRequest(project_roots=[tmp_path / "Plate 25%"], output_dir=tmp_path / "out")
    assert api._report_label(one) == "Plate_25"
    two = QCReportRequest(project_roots=[tmp_path / "a", tmp_path / "b"], output_dir=tmp_path / "out")
    assert api._report_label(two) == "2_projects"
    titled = QCReportRequest(project_roots=[tmp_path / "a"], output_dir=tmp_path / "out", title="Laser / set #1")
    assert api._report_label(titled) == "Laser_set_1"


def test_skipped_sections_name_what_this_build_cannot_draw(tmp_path):
    request = QCReportRequest(
        project_roots=[tmp_path / "a"],
        output_dir=tmp_path / "out",
        embedding_methods=("pca", "umap"),
        formats=("html", "pdf"),
    )
    skipped = api._skipped_sections(request)
    assert set(skipped) == {"embedding:umap", "pdf", "classifier"}
    assert "Print" in skipped["pdf"]
    off = QCReportRequest(project_roots=[tmp_path / "a"], output_dir=tmp_path / "out", run_classifier_gap=False)
    assert api._skipped_sections(off) == {"classifier": "Turned off (qc_run_classifier_gap)."}


def test_require_columns_ignores_blank_names_and_raises_for_missing():
    frame = pd.DataFrame({"a": [1]})
    api._require_columns(frame, ["a", ""], "Control column")
    with pytest.raises(KeyError, match="Control column"):
        api._require_columns(frame, ["b"], "Control column")


# ---------------------------------------------------------------------------- batch definition


def _frame(datasets, **columns) -> pd.DataFrame:
    return pd.DataFrame({"dataset_id": datasets, "scene_key": ["S0"] * len(datasets), **columns})


def test_assign_batch_auto_single_project_is_per_scene(tmp_path):
    frame, column, how = api._assign_batch(_frame(["a", "a"]), ("auto",), None, {"a": tmp_path / "a"})
    assert column == "scene_key"
    assert "single project" in how


def test_assign_batch_auto_uses_instrument_and_date_when_they_differ(tmp_path):
    frame = _frame(
        ["a", "b"], Metadata_Instrument=["Nikon1", "ZSD3"], Metadata_AcquisitionDate=["2025-11-18", "2025-11-18"]
    )
    out, column, _ = api._assign_batch(frame, ("auto",), None, {"a": tmp_path / "a", "b": tmp_path / "b"})
    assert column == "Metadata_Instrument+Metadata_AcquisitionDate"
    assert out[column].tolist() == ["Nikon1 | 2025-11-18", "ZSD3 | 2025-11-18"]


@pytest.mark.parametrize(
    ("instrument", "date"),
    [(["Nikon1", "Nikon1"], ["2025-11-18", "2025-11-18"]), (["Nikon1", None], ["2025-11-18", "2025-11-19"])],
    ids=["identical", "one-missing"],
)
def test_assign_batch_auto_falls_back_to_one_batch_per_project(tmp_path, instrument, date):
    frame = _frame(["a", "b"], Metadata_Instrument=instrument, Metadata_AcquisitionDate=date)
    _, column, how = api._assign_batch(frame, ("auto",), None, {"a": tmp_path / "a", "b": tmp_path / "b"})
    assert column == "dataset_id"
    assert "one batch per project" in how


def test_assign_batch_explicit_columns(tmp_path):
    roots = {"a": tmp_path / "a", "b": tmp_path / "b"}
    frame = _frame(["a", "b"], Metadata_Plate=["p1", "p2"], Metadata_Well=["A1", "A1"])
    assert api._assign_batch(frame, ("Metadata_Plate",), None, roots)[1] == "Metadata_Plate"
    out, column, _ = api._assign_batch(frame, ("Metadata_Plate", "Metadata_Well"), None, roots)
    assert column == "Metadata_Plate+Metadata_Well"
    assert out[column].tolist() == ["p1 | A1", "p2 | A1"]
    with pytest.raises(KeyError, match="Metadata_Plate"):
        api._assign_batch(frame, ("Metadata_Batch",), None, roots)


def test_assign_batch_from_a_batch_map(tmp_path):
    roots = {"proj_a": tmp_path / "proj_a", "proj_b": tmp_path / "proj_b", "proj_c": tmp_path / "proj_c"}
    batch_map = tmp_path / "map.csv"
    # A folder name, a full path and a project the run does not use (ignored).
    batch_map.write_text(
        f"Project,Batch\nproj_a,day1\n{tmp_path / 'proj_b'},day1\nproj_c,day2\nother,day9\n", encoding="utf-8"
    )
    out, column, how = api._assign_batch(_frame(["proj_a", "proj_b", "proj_c"]), ("auto",), batch_map, roots)
    assert column == "batch_map" and how == "map.csv"
    assert out["batch_map"].tolist() == ["day1", "day1", "day2"]


def test_read_batch_map_refuses_missing_projects_and_columns(tmp_path):
    roots = {"proj_a": tmp_path / "proj_a", "proj_b": tmp_path / "proj_b"}
    partial = tmp_path / "partial.csv"
    partial.write_text("project,batch\nproj_a,day1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="proj_b"):
        api._read_batch_map(partial, roots)
    wrong = tmp_path / "wrong.csv"
    wrong.write_text("plate,group\nproj_a,day1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="project,batch"):
        api._read_batch_map(wrong, roots)


def test_read_batch_map_names_the_projects_when_one_is_missing(tmp_path):
    roots = {"plate": tmp_path / "run1" / "plate", "plate_2": tmp_path / "run2" / "plate"}
    batch_map = tmp_path / "map.csv"
    batch_map.write_text("project,batch\nplate,A\nplate_two,B\n", encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        api._read_batch_map(batch_map, roots)
    message = str(caught.value)
    assert "assigns no batch to ['plate_2']" in message
    assert "Rows naming no project: ['plate_two']" in message
    assert f"The projects are: plate = {roots['plate']}; plate_2 = {roots['plate_2']}." in message


def test_read_batch_map_prefers_dataset_ids_over_a_shared_folder_name(tmp_path):
    # unique_dataset_ids gives two folders named "plate" the ids plate and plate_2.
    roots = {"plate": tmp_path / "run1" / "plate", "plate_2": tmp_path / "run2" / "plate"}
    batch_map = tmp_path / "map.csv"
    batch_map.write_text("project,batch\nplate_2,B\nplate,A\n", encoding="utf-8")
    assert api._read_batch_map(batch_map, roots) == {"plate": "A", "plate_2": "B"}


def test_read_batch_map_refuses_a_folder_name_that_names_two_projects(tmp_path):
    roots = {"run1": tmp_path / "run1" / "plate", "run2": tmp_path / "run2" / "plate"}
    batch_map = tmp_path / "map.csv"
    batch_map.write_text("project,batch\nplate,A\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"'plate' is the folder name of 2 projects.*dataset id \(run1 or run2\)"):
        api._read_batch_map(batch_map, roots)
    # A path still names one of them.
    batch_map.write_text(f"project,batch\n{roots['run1']},A\nrun2,B\n", encoding="utf-8")
    assert api._read_batch_map(batch_map, roots) == {"run1": "A", "run2": "B"}


def test_read_batch_map_refuses_two_batches_for_one_project(tmp_path):
    roots = {"plate": tmp_path / "run1" / "plate", "plate_2": tmp_path / "run2" / "plate"}
    batch_map = tmp_path / "map.csv"
    batch_map.write_text(f"project,batch\nplate,A\nplate_2,B\n{roots['plate']},B\n", encoding="utf-8")
    with pytest.raises(ValueError, match="project plate in batch 'A' and in batch 'B'"):
        api._read_batch_map(batch_map, roots)
    # The same batch twice is not a conflict.
    batch_map.write_text(f"project,batch\nplate,A\nplate_2,B\n{roots['plate']},A\n", encoding="utf-8")
    assert api._read_batch_map(batch_map, roots) == {"plate": "A", "plate_2": "B"}


def test_biology_auto_keeps_only_columns_labelled_in_every_batch():
    frame = pd.DataFrame(
        {
            "dataset_id": ["a", "a", "b", "b"],
            "predicted_class": ["interphase", "mitotic", None, None],  # one project's classifier only
            "Metadata_treatment": ["DMSO", "drug", "DMSO", "drug"],
        }
    )
    assert api._biology_columns(frame, ("auto",), "dataset_id") == ["Metadata_treatment"]
    assert api._biology_columns(frame, ("predicted_class",), "dataset_id") == ["predicted_class"]
    assert api._biology_columns(frame, (), "dataset_id") == []
    with pytest.raises(KeyError, match="Metadata_compound"):
        api._biology_columns(frame, ("Metadata_compound",), "dataset_id")


def test_with_metadata_joins_per_scene_and_keeps_the_tables_own_columns():
    frame = pd.DataFrame(
        {"dataset_id": ["a", "a", "b"], "scene_id": ["x_S0", "x_S1", "y_S0"], "Metadata_Plate": ["P", "P", "Q"]}
    )
    metadata = pd.DataFrame(
        {
            "dataset_id": ["a", "a", "b"],
            "scene_id": ["x_S0", "x_S1", "y_S0"],
            "Metadata_Well": ["A1", "B2", "C3"],
            "Metadata_Plate": ["harvested", "harvested", "harvested"],
            "Metadata__source_Metadata_Well": ["filelist", "filelist", "filelist"],
        }
    ).astype("string")
    own = {"a": {"scene_id", "Metadata_Plate"}, "b": {"scene_id", "Metadata_Plate"}}
    out = api._with_metadata(frame, metadata, "scene_id", own)
    assert out["Metadata_Well"].tolist() == ["A1", "B2", "C3"]
    assert out["Metadata_Plate"].tolist() == ["P", "P", "Q"]
    assert "Metadata__source_Metadata_Well" not in out
    assert api._with_metadata(frame, None, "scene_id", own) is frame
    assert api._with_metadata(frame, metadata, None, own) is frame


def test_with_metadata_fills_a_column_only_for_projects_whose_table_lacks_it():
    # The union holds Metadata_Well because project a's table has it; project b's rows are NULL there.
    frame = pd.DataFrame(
        {
            "dataset_id": ["a", "a", "b", "b"],
            "scene_id": ["x_S0", "x_S1", "y_S0", "y_S1"],
            "Metadata_Well": ["A1", None, None, None],
        }
    )
    metadata = pd.DataFrame(
        {
            "dataset_id": ["a", "a", "b", "b"],
            "scene_id": ["x_S0", "x_S1", "y_S0", "y_S1"],
            "Metadata_Well": ["h1", "h2", "C3", None],
        }
    ).astype("string")
    own = {"a": {"scene_id", "Metadata_Well"}, "b": {"scene_id"}}
    out = api._with_metadata(frame, metadata, "scene_id", own)
    # a keeps its own table's values, its real NULL too; b gets the harvested ones.
    assert out["Metadata_Well"].fillna("<NULL>").tolist() == ["A1", "<NULL>", "C3", "<NULL>"]
    assert list(out.columns) == list(frame.columns)
    assert frame["Metadata_Well"].notna().tolist() == [True, False, False, False]  # the input is not modified


def test_with_metadata_never_gives_a_defining_projects_rows_harvested_values():
    # The request did not load Metadata_Well; project a's own table defines it.
    frame = pd.DataFrame({"dataset_id": ["a", "a", "b"], "scene_id": ["x_S0", "x_S1", "y_S0"]})
    metadata = pd.DataFrame(
        {"dataset_id": ["a", "a", "b"], "scene_id": ["x_S0", "x_S1", "y_S0"], "Metadata_Well": ["h1", "h2", "C3"]}
    ).astype("string")
    own = {"a": {"scene_id", "Metadata_Well"}, "b": {"scene_id"}}
    out = api._with_metadata(frame, metadata, "scene_id", own)
    assert out["Metadata_Well"].fillna("<NULL>").tolist() == ["<NULL>", "<NULL>", "C3"]


def test_load_frame_reads_the_harvested_columns_a_table_defines(tmp_path, cache_dir):
    a = _project(tmp_path / "proj_a", seed=1, scenes=2, per_scene=2)
    csv = a / "features" / f"{CHAIN}_features.csv"
    pd.read_csv(csv).assign(**{"Metadata_Well": "A1", "Metadata_Compound Name": "DMSO"}).to_csv(csv, index=False)
    b = _project(tmp_path / "proj_b", seed=2, scenes=2, per_scene=2)
    store = api._open_project_store([a, b], CHAIN, "")
    try:
        scenes = store.scene_ids_by_dataset()
        rows = [(d, s) for d in ("proj_a", "proj_b") for s in scenes[d]]
        metadata = pd.DataFrame(
            {
                "dataset_id": [d for d, _ in rows],
                "scene_id": [s for _, s in rows],
                "Metadata_Well": ["h"] * len(rows),
                "Metadata_Compound Name": ["harvested"] * len(rows),
            }
        ).astype("string")
        # The request names neither column; both are harvested.
        loaded = api._load_frame(store, ["scene_id", "gpu_int_mean_C0_nuclei"], metadata)
        frame = api._with_metadata(loaded, metadata, "scene_id", api._own_columns(store))
    finally:
        store.close()
    by_project = frame.groupby("dataset_id")
    # proj_a's own table states A1: its rows keep it, and only proj_b's take the harvest.
    assert by_project["Metadata_Well"].unique().to_dict() == {"proj_a": ["A1"], "proj_b": ["h"]}
    # A name with a space is read like any other: proj_a keeps its own value, proj_b takes the harvest.
    # (Regression: the projection refused it, so proj_a's rows came back empty.)
    names = by_project["Metadata_Compound Name"].apply(lambda s: s.fillna("<NULL>").unique().tolist())
    assert names.to_dict() == {"proj_a": ["DMSO"], "proj_b": ["harvested"]}


def test_own_columns_lists_each_projects_table_columns_and_the_store_chain(tmp_path, cache_dir):
    a = _project(tmp_path / "proj_a", seed=1, per_scene=5)
    csv = a / "features" / f"{CHAIN}_features.csv"
    pd.read_csv(csv).assign(Metadata_Well="A1").to_csv(csv, index=False)
    b = _project(tmp_path / "proj_b", seed=2, per_scene=5)
    store = api._open_project_store([a, b], CHAIN, "")
    try:
        own = api._own_columns(store)
    finally:
        store.close()
    assert set(own) == {"proj_a", "proj_b"}
    assert "Metadata_Well" in own["proj_a"] and "Metadata_Well" not in own["proj_b"]
    assert {"scene_id", "gpu_int_mean_C0_nuclei", "Metadata_FeatureChain"} <= own["proj_b"]


# ---------------------------------------------------------------------------- read-only store


def test_readonly_parquet_reuses_a_fresh_viewer_copy_and_builds_elsewhere(tmp_path, cache_dir):
    root = _project(tmp_path / "proj", per_scene=5)
    csv = root / "features" / f"{CHAIN}_features.csv"
    built = api._readonly_parquet(csv)
    assert built.parent == cache_dir
    assert _tree(root) == {"features", str(Path("features") / csv.name)}

    from bfs2.analytics.feature_cache import cached_parquet

    viewer_copy = cached_parquet(csv)  # the Data Viewer's own copy, in <root>/.data_viewer/cache
    assert viewer_copy.parent == root / ".data_viewer" / "cache"
    assert api._readonly_parquet(csv) == viewer_copy


def test_project_store_writes_nothing_into_the_projects(projects, cache_dir):
    # A parquet copy older than the store cache's 2 s race margin: the plain MultiProjectDataStore
    # then creates <root>/.data_viewer/cache in every project (checked when this test was written).
    for project in projects:
        copy = api._readonly_parquet(project / "features" / f"{CHAIN}_features.csv")
        aged = time.time() - 60
        os.utime(copy, (aged, aged))
    before = {p: _tree(p) for p in projects}
    store = api._open_project_store(projects, CHAIN, "")
    try:
        assert sorted(store.dataset_row_counts().values()) == [360, 360]
        assert api._scene_column(store) == "scene_id"
        assert store._con.execute("SELECT current_setting('threads')").fetchone()[0] <= api._STORE_THREADS
    finally:
        store.close()
    assert {p: _tree(p) for p in projects} == before


def test_project_store_converts_a_bounded_number_of_tables_at_once(tmp_path, cache_dir, monkeypatch):
    """Each conversion holds a whole wide table: 12 projects must not mean 12 conversions in memory at once."""
    import threading

    roots = [_project(tmp_path / f"p{i:02d}", seed=i, scenes=1, per_scene=4) for i in range(12)]
    real = api._readonly_parquet
    lock = threading.Lock()
    active = [0]
    peak = [0]

    def tracked(csv: Path) -> Path:
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        try:
            time.sleep(0.1)
            return real(csv)
        finally:
            with lock:
                active[0] -= 1

    monkeypatch.setattr(api, "_readonly_parquet", tracked)
    store = api._open_project_store(roots, CHAIN, "")
    try:
        assert len(store.dataset_row_counts()) == 12
    finally:
        store.close()
    assert 1 <= peak[0] <= min(api._STORE_THREADS, os.cpu_count() or 1)


def test_feature_columns_selects_families_and_keeps_any_name(projects, cache_dir):
    for root in projects:
        csv = root / "features" / f"{CHAIN}_features.csv"
        frame = pd.read_csv(csv)
        frame.assign(**{"cp_Form Factor_C0_nuclei": frame["cp_Solidity_C0_nuclei"]}).to_csv(csv, index=False)
    store = api._open_project_store(projects, CHAIN, "")
    try:
        # Regression: a feature named with a space was dropped with a warning.
        assert set(api._feature_columns(store, ("cp",))) == {"cp_Solidity_C0_nuclei", "cp_Form Factor_C0_nuclei"}
        everything = api._feature_columns(store, ("all",))
        assert "gpu_int_mean_C0_nuclei" in everything  # the chain suffix is stripped by the store
        with pytest.raises(ValueError, match="emb"):
            api._feature_columns(store, ("emb",))
    finally:
        store.close()


# ---------------------------------------------------------------------------- run_qc_report


def test_run_qc_report_writes_the_report_and_reads_only(tmp_path, projects, cache_dir):
    before = {p: _tree(p) for p in projects}
    lines: list[str] = []
    progress: list[tuple] = []
    request = QCReportRequest(project_roots=projects, chain=CHAIN, output_dir=tmp_path / "out", max_cells_per_batch=200)
    result = api.run_qc_report(request, progress_callback=lambda *a: progress.append(a), output_callback=lines.append)

    assert result.success, result.error_message
    assert result.output_dir.parent == tmp_path / "out"
    assert result.output_dir.name.startswith("qc_report_2_projects_")
    assert result.html_path.is_file() and result.json_path.is_file()
    assert set(result.csv_paths) == {"per_feature", "groups", "completeness", "corrections"}
    assert result.manifest_path == result.output_dir / "provenance.json"
    assert result.n_batches == 2 and result.n_objects == 720
    assert result.n_features_scored == 6
    assert result.overall_grade in {"mild", "moderate", "severe"}
    assert result.overall_group == "intensity:C0"
    assert result.chance_accuracy == 0.5
    assert result.recommendations and "classifier" in result.skipped_sections
    assert result.duration_seconds > 0

    recorded = json.loads((result.output_dir / "request.json").read_text(encoding="utf-8"))
    assert recorded["chain"] == CHAIN and recorded["project_roots"] == [str(p) for p in projects]
    assert any("batch = dataset_id" in line for line in lines)
    assert progress[0][0] == "qc_report" and any(p[0] == "batch_qc" for p in progress)
    assert {p: _tree(p) for p in projects} == before


def test_run_qc_report_keeps_same_named_scenes_of_two_projects_in_one_batch_apart(tmp_path, cache_dir):
    # proj_a and proj_b share a batch and both have scenes S0-S2; units were grouped by
    # (batch, scene_key), so day1 counted 3 units (A's S0 merged with B's S0) instead of 6.
    roots = [_project(tmp_path / name, seed=i, scenes=3, per_scene=40) for i, name in enumerate(("a", "b", "c"))]
    for root in roots:
        csv = root / "features" / f"{CHAIN}_features.csv"
        table = pd.read_csv(csv)
        table["scene_id"] = table["scene_id"].str.rsplit("_", n=1).str[-1]  # plain S0, S1, S2 in every project
        table.to_csv(csv, index=False)
    batch_map = tmp_path / "batches.csv"
    batch_map.write_text("project,batch\na,day1\nb,day1\nc,day2\n", encoding="utf-8")
    request = QCReportRequest(
        project_roots=roots, chain=CHAIN, output_dir=tmp_path / "out", batch_map=batch_map, candidate_corrections=()
    )
    result = api.run_qc_report(request)

    assert result.success, result.error_message
    report = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert report["segmentation"]["batch_units"] == {"day1": 6, "day2": 3}
    assert {u["units_per_batch"]["day1"] for u in report["units"]} == {6}
    assert report["params"]["unit_column"] == "scene_key"  # the replayed command still names the request's column


def test_project_scoped_scenes_prefixes_scene_units_only_across_projects():
    frame = pd.DataFrame({"dataset_id": ["a", "b", "b"], "scene_key": ["S0", "S0", None], "batch": ["x"] * 3})
    scoped = api._project_scoped_scenes(frame, "scene_key")
    assert scoped["scene_key"].tolist()[:2] == ["a::S0", "b::S0"] and pd.isna(scoped["scene_key"].iloc[2])
    assert frame["scene_key"].tolist()[:2] == ["S0", "S0"]  # the caller's frame is untouched
    assert api._project_scoped_scenes(frame, "Metadata_Well") is frame
    assert api._project_scoped_scenes(frame, None) is frame
    one = frame.assign(dataset_id="a")
    assert api._project_scoped_scenes(one, "scene_key") is one
    unlabelled = frame.drop(columns="dataset_id")
    assert api._project_scoped_scenes(unlabelled, "scene_key") is unlabelled


def test_run_qc_report_failure_is_returned_not_raised(tmp_path, cache_dir):
    empty = tmp_path / "no_features"
    empty.mkdir()
    result = api.run_qc_report(QCReportRequest(project_roots=[empty], output_dir=tmp_path / "out"))
    assert not result.success
    assert "no features table" in result.error_message
    assert result.completed_at


def test_report_engine_tries_only_the_allowed_corrections(tmp_path, projects, cache_dir, monkeypatch):
    from bfs2.analytics.batch_qc import recommend
    from bfs2.analytics.batch_qc.recommend import CorrectionCandidate

    offered = (
        CorrectionCandidate("robust_z", "intensity:C0", ("gpu_int_mean_C0_nuclei",)),
        CorrectionCandidate("quantile", "intensity:C0", ("gpu_int_mean_C0_nuclei",)),
    )
    seen: dict = {}

    def evaluate(frame, report, candidates, **kwargs):
        seen["methods"] = [c.method for c in candidates]
        return ()

    monkeypatch.setattr(recommend, "correction_candidates", lambda report: offered)
    monkeypatch.setattr(recommend, "evaluate_corrections", evaluate)
    request = QCReportRequest(
        project_roots=projects, chain=CHAIN, output_dir=tmp_path / "out", candidate_corrections=("quantile",)
    )
    frame = pd.DataFrame(
        {
            "dataset_id": ["a"] * 150 + ["b"] * 150,
            "scene_key": ["S0", "S1", "S2"] * 100,
            "gpu_int_mean_C0_nuclei": np.r_[np.linspace(1, 2, 150), np.linspace(2, 3, 150)],
        }
    )
    report = api._run_report_engine(
        frame,
        request,
        features=["gpu_int_mean_C0_nuclei"],
        batch_column="dataset_id",
        biology=[],
        progress_callback=None,
    )
    assert seen["methods"] == ["quantile"]
    assert report.params["evaluate"] is True and report.params["candidate_corrections"] == ["quantile"]
    assert "evaluation" in report.timings

    seen.clear()
    none = QCReportRequest(project_roots=projects, output_dir=tmp_path / "out", candidate_corrections=())
    report = api._run_report_engine(
        frame, none, features=["gpu_int_mean_C0_nuclei"], batch_column="dataset_id", biology=[], progress_callback=None
    )
    assert not seen and report.params["evaluate"] is False


def test_report_engine_commands_replay_the_batch_map_and_how_the_projects_were_read(tmp_path, projects, monkeypatch):
    import shlex

    import fire

    from bfs2.analytics.batch_qc import recommend as recommend_module
    from bfs2.cli_entry import BFS2Console
    from bfs2.types.results import BatchCorrectionResult

    monkeypatch.setattr(recommend_module, "COMMAND_SHELL", "posix")  # split below with shlex, on every OS
    batch_map = tmp_path / "batches.csv"
    batch_map.write_text("project,batch\nproj_a,scope_x\nproj_b,scope_y\n", encoding="utf-8")
    request = QCReportRequest(
        project_roots=projects,
        output_dir=tmp_path / "out",
        batch_map=batch_map,
        feature_families=("gpu",),
        predictions_name="run_a",
        candidate_corrections=(),
    )
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "batch_map": ["scope_x"] * 300 + ["scope_y"] * 300,
            "scene_key": [f"S{i % 3}" for i in range(600)],
            "predicted_class": rng.choice(["interphase", "mitotic"], 600),
            "gpu_int_mean_C0_nuclei": np.r_[rng.normal(100, 10, 300), rng.normal(140, 10, 300)],
            "gpu_int_std_C0_nuclei": np.r_[rng.normal(20, 2, 300), rng.normal(28, 2, 300)],
        }
    )
    report = api._run_report_engine(
        frame,
        request,
        features=["gpu_int_mean_C0_nuclei", "gpu_int_std_C0_nuclei"],
        batch_column="batch_map",
        biology=["predicted_class"],
        progress_callback=None,
    )
    cli = next(r.cli for r in report.recommendations if r.action_kind == "correct")
    assert f"--batch_map {recommend_module.shell_quote(str(batch_map.resolve()))}" in cli
    assert "--batch_column" not in cli

    seen: dict = {}

    def capture(request, **_):
        seen["request"] = request
        return BatchCorrectionResult(success=False, error_message="captured", method=request.method)

    monkeypatch.setattr(api, "run_batch_correct", capture)
    fire.Fire(BFS2Console(), command=[*shlex.split(cli)[1:], "--output_dir", str(tmp_path / "corrected")])
    # The printed command builds a request that reads the same projects the same way (the map, not a column).
    replayed = seen["request"]
    assert replayed.batch_map == batch_map.resolve() and replayed.batch_columns == ("auto",)
    assert replayed.feature_families == ("gpu",) and replayed.predictions_name == "run_a"


# ---------------------------------------------------------------------------- run_batch_correct


def test_run_batch_correct_writes_a_new_table_with_provenance(tmp_path, projects, cache_dir):
    before = {p: _tree(p) for p in projects}
    request = BatchCorrectionRequest(
        project_roots=projects,
        method="robust_z",
        chain=CHAIN,
        batch_columns=("dataset_id",),
        group="intensity:C0",
        output_dir=tmp_path / "corrected",
    )
    result = api.run_batch_correct(request)

    assert result.success, result.error_message
    assert result.corrected_path.parent.parent == tmp_path / "corrected"
    assert result.corrected_path.parent.name.endswith("_robust_z")
    assert result.provenance_path.is_file() and result.manifest_path == result.provenance_path
    assert result.n_rows == 720 and result.n_features_corrected == 4
    assert result.metrics_after["eps2_median"] < result.metrics_before["eps2_median"]
    assert {"classifier_skill", "ilisi", "n_features_scored"} <= set(result.metrics_before)

    table = pd.read_parquet(result.corrected_path)
    assert list(table.columns[:4]) == ["dataset_id", "scene_id", "timepoint", "object_id"]
    raw = pd.read_csv(projects[0] / "features" / f"{CHAIN}_features.csv")
    first = table[table["dataset_id"] == "proj_a"].reset_index(drop=True)
    # Outside the group nothing changes; inside it the values are robust z-scores.
    np.testing.assert_allclose(first["gpu_volume_um3_C0_nuclei"], raw[f"gpu_volume_um3_C0_nuclei_{CHAIN}"])
    assert abs(first["gpu_int_mean_C0_nuclei"].median()) < 1e-9

    provenance = json.loads(result.provenance_path.read_text(encoding="utf-8"))
    assert [i["dataset_id"] for i in provenance["inputs"]] == ["proj_a", "proj_b"]
    assert provenance["batch_columns"] == ["dataset_id"]
    assert "feature group: intensity:C0" in provenance["notes"]
    assert {p: _tree(p) for p in projects} == before


def test_run_batch_correct_harvests_a_column_for_the_project_whose_table_lacks_it(tmp_path, projects, cache_dir):
    # proj_a's table states its project; proj_b's does not, so the union is NULL on its rows.
    csv = projects[0] / "features" / f"{CHAIN}_features.csv"
    pd.read_csv(csv).assign(Metadata_Project="plate A").to_csv(csv, index=False)
    request = BatchCorrectionRequest(
        project_roots=projects,
        chain=CHAIN,
        batch_columns=("Metadata_Project",),
        group="intensity:C0",
        output_dir=tmp_path / "corrected",
    )
    result = api.run_batch_correct(request)

    assert result.success, result.error_message
    table = pd.read_parquet(result.corrected_path)
    by_project = table.groupby("dataset_id")["Metadata_Project"].unique()
    assert by_project["proj_a"].tolist() == ["plate A"]  # the table's own value
    assert by_project["proj_b"].tolist() == ["proj_b"]  # harvested


def test_run_batch_correct_leaves_rows_without_a_batch_out_as_the_report_does(tmp_path, projects, cache_dir):
    # bfs qc_report leaves rows without a batch value out; the batch_correct command it recommends
    # passed them to correct(), which refuses any row without a batch, so the command always failed.
    for root, day in zip(projects, ("day1", "day2"), strict=True):
        csv = root / "features" / f"{CHAIN}_features.csv"
        table = pd.read_csv(csv)
        table["Metadata_Day"] = day
        table.loc[table.index[:25], "Metadata_Day"] = None
        table.to_csv(csv, index=False)
    request = BatchCorrectionRequest(
        project_roots=projects,
        chain=CHAIN,
        batch_columns=("Metadata_Day",),
        group="intensity:C0",
        output_dir=tmp_path / "corrected",
    )
    result = api.run_batch_correct(request)

    assert result.success, result.error_message
    assert result.n_rows == 720 - 50
    assert any("50 row(s) without a Metadata_Day value were left out" in w for w in result.warnings)
    table = pd.read_parquet(result.corrected_path)
    assert len(table) == 670 and table["Metadata_Day"].notna().all()
    provenance = json.loads(result.provenance_path.read_text(encoding="utf-8"))
    assert any("50 row(s) without a Metadata_Day value were left out" in n for n in provenance["notes"])


def test_run_batch_correct_refuses_when_no_row_has_a_batch(tmp_path, projects, cache_dir):
    for root in projects:
        csv = root / "features" / f"{CHAIN}_features.csv"
        pd.read_csv(csv).assign(Metadata_Day=None).to_csv(csv, index=False)
    request = BatchCorrectionRequest(
        project_roots=projects,
        chain=CHAIN,
        batch_columns=("Metadata_Day",),
        group="intensity:C0",
        output_dir=tmp_path / "corrected",
    )
    result = api.run_batch_correct(request)
    assert not result.success
    assert "No row has a Metadata_Day value" in result.error_message
    assert not (tmp_path / "corrected").exists()


def test_run_batch_correct_leaves_the_excluded_columns_uncorrected(tmp_path, projects, cache_dir):
    request = BatchCorrectionRequest(
        project_roots=projects,
        chain=CHAIN,
        batch_columns=("dataset_id",),
        group="intensity:C0",
        exclude_columns=("gpu_int_mean_C0_nuclei", "not_a_column"),
        output_dir=tmp_path / "corrected",
    )
    result = api.run_batch_correct(request)

    assert result.success, result.error_message
    assert result.n_features_corrected == 3
    assert any("not among the columns to correct: ['not_a_column']" in w for w in result.warnings)
    table = pd.read_parquet(result.corrected_path)
    raw = pd.read_csv(projects[0] / "features" / f"{CHAIN}_features.csv")
    first = table[table["dataset_id"] == "proj_a"].reset_index(drop=True)
    np.testing.assert_allclose(first["gpu_int_mean_C0_nuclei"], raw[f"gpu_int_mean_C0_nuclei_{CHAIN}"])
    provenance = json.loads(result.provenance_path.read_text(encoding="utf-8"))
    assert "left uncorrected: gpu_int_mean_C0_nuclei, not_a_column" in provenance["notes"]


def test_run_batch_correct_unknown_group_fails_with_the_groups(tmp_path, projects, cache_dir):
    request = BatchCorrectionRequest(
        project_roots=projects,
        chain=CHAIN,
        batch_columns=("dataset_id",),
        group="intensity:C7",
        output_dir=tmp_path / "corrected",
    )
    result = api.run_batch_correct(request)
    assert not result.success
    assert "intensity:C0" in result.error_message and "morphology" in result.error_message
    assert result.method == "robust_z"
    assert not (tmp_path / "corrected").exists()


def test_batch_effect_metrics_on_one_group():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "batch": ["a"] * 200 + ["b"] * 200,
            "gpu_int_mean_C0_nuclei": np.r_[rng.normal(0, 1, 200), rng.normal(2, 1, 200)],
            "gpu_int_std_C0_nuclei": rng.normal(0, 1, 400),
        }
    )
    metrics = api._batch_effect_metrics(frame, ["gpu_int_mean_C0_nuclei", "gpu_int_std_C0_nuclei"], "batch", "x")
    assert metrics["n_features_scored"] == 2
    assert metrics["eps2_median"] > 0
    assert {"classifier_skill", "ilisi", "pca_batch_r2"} <= set(metrics)
