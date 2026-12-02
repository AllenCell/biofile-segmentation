"""The profiling stage on synthetic plates: column selection, aggregation, correction order, outputs."""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bfs2.profiling import backend
from bfs2.profiling import pipeline as P
from bfs2.types.requests import ProfilingRequest

from .conftest import make_plate_table

pytestmark = pytest.mark.unit


def _request(tmp_path, **kw) -> ProfilingRequest:
    return ProfilingRequest(output_dir=tmp_path, **kw)


def _write(table: pd.DataFrame, tmp_path, name: str = "features.parquet"):
    path = tmp_path / "features" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if name.endswith(".csv"):
        table.to_csv(path, index=False)
    else:
        table.to_parquet(path, index=False)
    return path


# --- input -------------------------------------------------------------------


def test_select_feature_columns_by_family(plate_table):
    assert P.select_feature_columns(plate_table, ["emb"]) == [f"emb_m_{i}" for i in range(4)]
    assert P.select_feature_columns(plate_table, ["gpu", "emb"]) == [f"emb_m_{i}" for i in range(4)] + [
        f"gpu_f{i}" for i in range(3)
    ]
    everything = P.select_feature_columns(plate_table, ["all"])
    assert len(everything) == 7
    assert not any(c.startswith("Metadata_") or c in P.ID_COLUMNS for c in everything)


def test_select_feature_columns_rejects_unknown_and_empty_families(plate_table):
    with pytest.raises(ValueError, match="Unknown feature families"):
        P.select_feature_columns(plate_table, ["texture"])
    with pytest.raises(ValueError, match="No feature columns for families \\['cp'\\].*emb_"):
        P.select_feature_columns(plate_table, ["cp"])


def test_load_feature_table_reads_only_ids_metadata_and_selected_features(plate_table, tmp_path):
    path = _write(plate_table.assign(other_text="x"), tmp_path)
    table, features = P.load_feature_table(path, ["gpu"])
    assert features == ["gpu_f0", "gpu_f1", "gpu_f2"]
    assert "emb_m_0" not in table.columns and "other_text" not in table.columns
    assert "Metadata_Plate" in table.columns and "scene_id" in table.columns


def test_load_feature_table_reads_csv_with_text_plate_columns(plate_table, tmp_path):
    path = _write(plate_table, tmp_path, "features.csv")
    table, features = P.load_feature_table(path, ["emb"])
    assert len(features) == 4
    assert len(table) == len(plate_table)


def test_load_feature_table_explains_missing_inputs(plate_table, tmp_path):
    with pytest.raises(FileNotFoundError, match="Run the features stage"):
        P.load_feature_table(tmp_path / "nope.parquet", ["all"])
    path = _write(plate_table.drop(columns=["Metadata_Plate"]), tmp_path)
    with pytest.raises(KeyError, match="feat_plate_metadata_csv"):
        P.load_feature_table(path, ["all"])
    bad = tmp_path / "features.h5"
    bad.write_bytes(b"")
    with pytest.raises(ValueError, match=".parquet or .csv"):
        P.load_feature_table(bad, ["all"])


# --- aggregation ---------------------------------------------------------------


def test_well_profiles_are_the_median_of_site_medians(plate_table):
    feats = ["emb_m_0", "gpu_f0"]
    wells = P.aggregate_profiles(plate_table, feats, "well", "median")
    assert len(wells) == plate_table.groupby(["Metadata_Plate", "Metadata_Well"]).ngroups
    one = plate_table[(plate_table.Metadata_Plate == "P1") & (plate_table.Metadata_Well == "A02")]
    expected = one.groupby("scene_id")[feats].median().median()
    got = wells[(wells.Metadata_Plate == "P1") & (wells.Metadata_Well == "A02")].iloc[0]
    np.testing.assert_allclose(got[feats].to_numpy(dtype=float), expected.to_numpy())
    assert got["n_objects"] == 6 and got["n_sites"] == 2
    # Metadata_Site varies within a well, so it describes no well profile
    assert "Metadata_Site" not in wells.columns
    assert got["Metadata_broad_sample"] == "BRD-1"


def test_site_profiles_keep_the_site_and_count_objects(plate_table):
    sites = P.aggregate_profiles(plate_table, ["emb_m_0"], "site", "mean")
    assert len(sites) == plate_table["scene_id"].nunique()
    assert set(sites["n_objects"]) == {3}
    assert "Metadata_Site" in sites.columns


def test_rows_without_a_plate_or_well_are_dropped(plate_table):
    table = plate_table.copy()
    table.loc[:2, "Metadata_Well"] = pd.NA
    wells = P.aggregate_profiles(table, ["emb_m_0"], "well", "median")
    assert wells["n_objects"].sum() == len(table) - 3


def test_aggregation_without_scene_ids_groups_sites_by_metadata_site(plate_table):
    wells = P.aggregate_profiles(plate_table.drop(columns=["scene_id"]), ["emb_m_0"], "well", "median")
    assert set(wells["n_sites"]) == {2}
    single = P.aggregate_profiles(
        plate_table.drop(columns=["scene_id", "Metadata_Site"]), ["emb_m_0"], "well", "median"
    )
    assert set(single["n_sites"]) == {1}


def test_incomplete_features_are_split_off():
    profiles = pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, np.nan], "c": [np.inf, 1.0]})
    assert P.drop_incomplete_features(profiles, ["a", "b", "c"]) == (["a"], ["b", "c"])
    with pytest.raises(ValueError, match="Every one of the 2"):
        P.drop_incomplete_features(profiles, ["b", "c"])


# --- keys and controls -----------------------------------------------------------


def test_control_mask_and_missing_column():
    df = pd.DataFrame({"Metadata_control_type": pd.array(["negcon", None, "poscon"], dtype="string")})
    assert P.control_mask(df, "Metadata_control_type", "negcon").tolist() == [True, False, False]
    with pytest.raises(KeyError, match="prof_control_column"):
        P.control_mask(df, "Metadata_nope", "negcon")


def test_perturbation_key_coalesces_columns_and_labels_controls():
    df = pd.DataFrame(
        {
            "a": pd.array(["JCP1", "", None, None, None], dtype="string"),
            "b": pd.array(["BRD-x", "BRD-y", " ", None, "BRD-c"], dtype="string"),
            "c": ["n1", "n2", "n3", None, "DMSO"],
        }
    )
    controls = np.array([False, False, False, False, True])
    key = P.perturbation_key(df, ["a", "b", "c"], controls, "negcon")
    assert key.tolist() == ["JCP1", "BRD-y", "n3", None, "negcon"]
    with pytest.raises(KeyError, match="prof_perturbation_column"):
        P.perturbation_key(df, ["zz"], controls, "negcon")


# --- correction order --------------------------------------------------------------


@pytest.fixture
def recording_postprocess(monkeypatch):
    calls: list[str] = []

    def step(name):
        def fn(table, *args, **kwargs):
            calls.append(name)
            return table

        return fn

    fake = SimpleNamespace(
        PostprocessConfig=lambda: SimpleNamespace(sphering_method="ZCA", sphering_epsilon=1.0),
        spherize=step("sphering"),
        robust_mad=step("mad"),
        harmony=step("harmony"),
        select_features=lambda table, feats: (calls.append("feature_selection"), feats[:-1])[1],
    )
    monkeypatch.setattr(backend, "postprocess", fake)
    return calls


def _wells(table):
    feats = P.select_feature_columns(table, ["all"])
    return P.aggregate_profiles(table, feats, "well", "median"), feats


def test_embedding_profiles_take_the_ssl_order(recording_postprocess, plate_table, tmp_path):
    wells, _ = _wells(plate_table)
    emb = [c for c in wells.columns if c.startswith("emb_")]
    req = _request(tmp_path, corrections=("harmony", "mad", "sphering"))
    controls = P.control_mask(wells, req.control_column, req.control_label)
    _, feats, ran = P.correct_profiles(wells, emb, req, controls)
    assert recording_postprocess == ran == ["sphering", "mad", "harmony"]
    assert feats == emb


def test_handcrafted_profiles_take_the_cellprofiler_order(recording_postprocess, plate_table, tmp_path):
    wells, feats = _wells(plate_table)
    req = _request(tmp_path, corrections=("sphering", "mad", "harmony"))
    controls = P.control_mask(wells, req.control_column, req.control_label)
    out, kept, ran = P.correct_profiles(wells, feats, req, controls)
    assert ran == ["mad", "feature_selection", "sphering", "harmony"]
    # selection only ever drops hand-crafted columns
    assert kept == [c for c in feats if c != "gpu_f2"]
    assert "gpu_f2" not in out.columns


def test_no_steps_and_no_selection_leave_profiles_alone(recording_postprocess, plate_table, tmp_path):
    wells, feats = _wells(plate_table)
    req = _request(tmp_path, corrections=(), feature_selection=False)
    out, kept, ran = P.correct_profiles(wells, feats, req, np.zeros(len(wells), bool))
    assert ran == [] and kept == feats and out is wells


def test_sphering_without_controls_raises_with_the_param_to_change(recording_postprocess, plate_table, tmp_path):
    wells, feats = _wells(plate_table)
    req = _request(tmp_path, corrections=("sphering",), feature_selection=False)
    with pytest.raises(ValueError, match="'sphering' failed.*Remove it from prof_corrections"):
        P.correct_profiles(wells, feats, req, np.zeros(len(wells), bool))


def test_a_missing_dependency_names_the_extra(monkeypatch, plate_table, tmp_path):
    def no_harmony(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'harmonypy'", name="harmonypy")

    monkeypatch.setattr(
        backend,
        "postprocess",
        SimpleNamespace(PostprocessConfig=lambda: None, harmony=no_harmony),
    )
    wells, feats = _wells(plate_table)
    req = _request(tmp_path, corrections=("harmony",), feature_selection=False)
    with pytest.raises(ImportError, match=r"harmonypy \(harmonypy is GPL-3.0.*bfs2\[harmony\]"):
        P.correct_profiles(wells, feats, req, np.zeros(len(wells), bool))


# --- 2-D maps ----------------------------------------------------------------------


def test_tsne_coordinates_and_guards(plate_table):
    wells, feats = _wells(plate_table)
    xy = P.embed_2d(wells, feats, "tsne", 0)
    assert xy.shape == (len(wells), 2)
    with pytest.raises(ValueError, match="at least 4"):
        P.embed_2d(wells.head(3), feats, "tsne", 0)
    with pytest.raises(ValueError, match="Unknown embedding method"):
        P.embed_2d(wells, feats, "pca", 0)


def test_umap_without_umap_learn_names_the_extra(monkeypatch, plate_table):
    monkeypatch.setitem(sys.modules, "umap", None)
    wells, feats = _wells(plate_table)
    with pytest.raises(ImportError, match=r"bfs2\[profiling\]"):
        P.embed_2d(wells, feats, "umap", 0)


# --- the stage with a stand-in retrieval engine ------------------------------------------


def _fake_run_task(table, task, features, settings):
    profiles = table.drop(columns=features).dropna(subset=list(task.columns)).reset_index(drop=True)
    groups = profiles[task.group_col].unique()
    if task.name == "NSCB":
        raise ValueError("NSCB: no query profile has a positive pair")
    ap = profiles.assign(average_precision=0.5, n_pos_pairs=1, top1_is_positive=True)
    maps = pd.DataFrame({task.group_col: groups, "mean_average_precision": 0.6, "below_corrected_p": True})
    return backend.retrieval.RetrievalResult(task=task, profiles=profiles, ap=ap, map=maps)


def test_stage_writes_every_table_and_records_unscored_tasks(monkeypatch, plate_table, tmp_path):
    monkeypatch.setattr(P, "run_task", _fake_run_task)
    _write(plate_table, tmp_path)
    req = _request(tmp_path, corrections=(), feature_selection=False, embedding_methods=("tsne",))
    result = P.run_profiling_pipeline(req)

    out = tmp_path / "profiling"
    assert result.success and result.output_dir == out
    assert result.n_input_rows == len(plate_table)
    assert result.n_profiles == plate_table.groupby(["Metadata_Plate", "Metadata_Well"]).ngroups
    for name in (
        "profiles_aggregated.parquet",
        "profiles.parquet",
        "metrics_summary.csv",
        "map_PNSB.csv",
        "ap_PNSB.parquet",
        "PNSB_by_batch_count.csv",
        "map_PNSBW.csv",
        "embedding_tsne.csv",
        "profiling_manifest.json",
    ):
        assert (out / name).exists(), name
    metrics = pd.read_csv(out / "metrics_summary.csv").set_index("task")
    assert metrics.loc["PNSB", "status"] == "ok"
    assert metrics.loc["PNSB", "n_groups_map_ge_0.5"] == 6
    assert metrics.loc["NSCB", "status"].startswith("not scored")
    profiles = pd.read_parquet(out / "profiles.parquet")
    assert profiles.loc[profiles.Metadata_control_type == "negcon", P.PERTURBATION_COL].eq("negcon").all()
    manifest = json.loads((out / P.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["algorithms"] == backend.SOURCE
    assert manifest["features_by_family"] == {"cp": 0, "gpu": 3, "emb": 4}
    assert manifest["request"]["output_dir"] == str(tmp_path)
    assert manifest["n_control_profiles"] == 6


def test_stage_excludes_control_wells_from_retrieval(monkeypatch, plate_table, tmp_path):
    seen = {}

    def spy(table, task, features, settings):
        seen[task.name] = table
        return _fake_run_task(table, task, features, settings)

    monkeypatch.setattr(P, "run_task", spy)
    _write(plate_table, tmp_path)
    P.run_profiling_pipeline(
        _request(tmp_path, corrections=(), feature_selection=False, embedding_methods=(), tasks=("PNSB",))
    )
    assert not seen["PNSB"]["Metadata_control_type"].eq("negcon").any()


def test_feature_table_defaults_to_the_project_features_dir(tmp_path):
    req = _request(tmp_path)
    assert P.resolve_feature_table(req) == tmp_path / "features" / "features.parquet"
    (tmp_path / "features").mkdir()
    (tmp_path / "features" / "features.csv").write_text("x\n", encoding="utf-8")
    assert P.resolve_feature_table(req) == tmp_path / "features" / "features.csv"
    explicit = _request(tmp_path, feature_table=tmp_path / "t.parquet")
    assert P.resolve_feature_table(explicit) == tmp_path / "t.parquet"


def test_batch_count_strata_follow_table_1():
    task = backend.retrieval.pnsb_task(compound_col="k", batch_col="b")
    profiles = pd.DataFrame({"k": ["a", "a", "b", "b", "b", "c"] + ["d"] * 6, "b": range(12)})
    maps = pd.DataFrame(
        {"k": ["a", "b", "d"], "mean_average_precision": [0.2, 0.4, 0.8], "below_corrected_p": [False, True, True]}
    )
    result = backend.retrieval.RetrievalResult(task=task, profiles=profiles, ap=pd.DataFrame(), map=maps)
    strata = P.batch_count_strata(result).set_index("stratum")
    assert strata.loc["2", "n_groups"] == 1 and strata.loc["2", "retrieved_pct"] == 0
    assert strata.loc["3-5", "mAP_pct"] == pytest.approx(40.0)
    assert strata.loc[">=6", "retrieved_pct"] == 100


def test_api_reports_a_failed_run_without_raising(tmp_path):
    from bfs2.api import run_profiling

    result = run_profiling(_request(tmp_path))
    assert not result.success
    assert "Run the features stage" in result.error_message
    assert result.duration_seconds >= 0


def test_api_forwards_metrics_to_the_callbacks(monkeypatch, tmp_path):
    from bfs2.api import run_profiling
    from bfs2.types.results import ProfilingResult

    rows = [
        {"task": "PNSB", "status": "ok", "mAP": 0.5, "accuracy": 0.25, "n_groups": 3},
        {"task": "NSCB", "status": "not scored: no pairs"},
    ]
    monkeypatch.setattr(
        "bfs2.profiling.pipeline.run_profiling_pipeline",
        lambda request: ProfilingResult(success=True, n_profiles=7, metrics=rows),
    )
    messages, progress = [], []
    result = run_profiling(
        _request(tmp_path), progress_callback=lambda *a: progress.append(a), output_callback=messages.append
    )
    assert result.success and result.metrics == rows
    assert messages == ["PNSB: mAP 0.5000, accuracy 0.2500, 3 groups", "NSCB: not scored: no pairs"]
    assert progress[-1] == ("profiling", 1, 1, "7 profiles")


# --- with the real algorithms ------------------------------------------------------------


def test_stage_end_to_end_with_copairs(tmp_path):
    pytest.importorskip("copairs")
    pytest.importorskip("pycytominer")
    table = make_plate_table(n_batches=3, n_compounds=6, n_emb=6, n_gpu=0)
    _write(table, tmp_path)
    req = _request(tmp_path, feature_families=("emb",), null_size=500, embedding_methods=())
    result = P.run_profiling_pipeline(req)
    metrics = {row["task"]: row for row in result.metrics}
    assert result.corrections_run == ("mad",)
    # every compound has its own direction, so it retrieves itself across batches
    assert metrics["PNSB"]["status"] == "ok" and metrics["PNSB"]["mAP"] > 0.9
    # compound 0 is plated at two wells, so PNSBW scores it alone
    assert metrics["PNSBW"]["n_groups"] == 1
    assert metrics["NSCB"]["status"] == "ok"


def test_harmony_runs_on_the_plate_joins_string_batch_column(tmp_path):
    """harmonypy fails on a pandas "string" batch column (nullable one-hot); the stage hands it objects."""
    pytest.importorskip("harmonypy")
    table = make_plate_table(n_emb=4, n_gpu=0, sites=1, objects=1, n_compounds=24)
    assert table["Metadata_Batch"].dtype == "string"
    wells, feats = _wells(table)
    req = _request(tmp_path, corrections=("harmony",))
    out, _, ran = P.correct_profiles(wells, feats, req, np.zeros(len(wells), bool))
    assert ran == ["harmony"]
    assert out["Metadata_Batch"].dtype == "string"
    assert np.isfinite(out[feats].to_numpy()).all()
    with pytest.raises(KeyError, match="prof_batch_column"):
        P.correct_profiles(wells, feats, _request(tmp_path, corrections=("harmony",), batch_column="x"), None)


def test_all_is_the_three_families_and_position_columns_never_profile(plate_table):
    table = plate_table.assign(
        label=1,
        gpu_centroid_x_um_C0_nuclei=1.0,
        gpu_bbox_zmin_um_C0_nuclei=1.0,
        cp_Location_Center_X=1.0,
        cp_AreaShape_Center_Y=1.0,
        cp_AreaShape_BoundingBoxMinimum_X=1.0,
        cp_AreaShape_BoundingBoxArea=1.0,
    )
    everything = P.select_feature_columns(table, ["all"])
    assert "label" not in everything
    assert "cp_AreaShape_BoundingBoxArea" in everything  # a size, not a position
    assert not [c for c in everything if P.POSITION_COLUMN.search(c)]
    assert len(everything) == 8
    assert P.select_feature_columns(table, ["gpu"]) == ["gpu_f0", "gpu_f1", "gpu_f2"]


def test_a_misnamed_column_fails_the_run_instead_of_leaving_tasks_unscored(plate_table, tmp_path):
    pytest.importorskip("copairs")
    _write(plate_table, tmp_path)
    req = _request(
        tmp_path, corrections=(), feature_selection=False, embedding_methods=(), batch_column="Metadata_Batchh"
    )
    with pytest.raises(KeyError, match="Metadata_Batchh"):
        P.run_profiling_pipeline(req)


def test_the_features_stage_table_is_found_by_default(plate_table, tmp_path):
    path = _write(plate_table, tmp_path, "Raw_features.parquet")
    _write(plate_table.head(1), tmp_path, "cp_features_S0.parquet")
    assert P.resolve_feature_table(_request(tmp_path)) == path
    table, _ = P.load_feature_table(path, ["emb"])
    assert len(table) == len(plate_table)


def test_a_directory_shaped_parquet_table_is_read(plate_table, tmp_path):
    parts = tmp_path / "features" / "features.parquet"
    parts.mkdir(parents=True)
    plate_table.iloc[:10].to_parquet(parts / "part-0.parquet", index=False)
    plate_table.iloc[10:].to_parquet(parts / "part-1.parquet", index=False)
    assert P.resolve_feature_table(_request(tmp_path)) == parts
    table, features = P.load_feature_table(parts, ["gpu"])
    assert len(table) == len(plate_table) and features == ["gpu_f0", "gpu_f1", "gpu_f2"]


def test_a_failed_feature_selection_names_its_own_param(monkeypatch, plate_table, tmp_path):
    def refuse(table, feats):
        raise ValueError("too few rows")

    monkeypatch.setattr(backend, "postprocess", SimpleNamespace(PostprocessConfig=lambda: None, select_features=refuse))
    wells, feats = _wells(plate_table)
    req = _request(tmp_path, corrections=())
    with pytest.raises(ValueError, match="Set prof_feature_selection to False"):
        P.correct_profiles(wells, feats, req, np.zeros(len(wells), bool))


def test_a_task_whose_column_is_missing_is_not_scored_and_the_run_still_finishes(monkeypatch, plate_table, tmp_path):
    """A LoadData-derived table has no paper target: NSCB is recorded as not scored, metrics and manifest are written."""
    monkeypatch.setattr(P, "run_task", _fake_run_task)  # its dropna(subset=...) raises KeyError like the real one
    _write(plate_table.drop(columns=["Metadata_paper_target"]), tmp_path)
    result = P.run_profiling_pipeline(_request(tmp_path, corrections=(), feature_selection=False, embedding_methods=()))
    assert result.success
    out = tmp_path / "profiling"
    assert (out / "metrics_summary.csv").exists() and (out / "profiling_manifest.json").exists()
    metrics = pd.read_csv(out / "metrics_summary.csv").set_index("task")
    assert metrics.loc["PNSB", "status"] == "ok"
    assert (
        metrics.loc["NSCB", "status"].startswith("not scored")
        and "Metadata_paper_target" in metrics.loc["NSCB", "status"]
    )


def test_a_misnamed_batch_column_fails_the_run_with_the_stand_in_engine(monkeypatch, plate_table, tmp_path):
    """Every task groups on the batch column, so a typo must raise instead of leaving the whole run "not scored"."""
    monkeypatch.setattr(P, "run_task", _fake_run_task)
    _write(plate_table, tmp_path)
    req = _request(
        tmp_path, corrections=(), feature_selection=False, embedding_methods=(), batch_column="Metadata_Batchh"
    )
    out = tmp_path / "profiling"
    out.mkdir()
    for stale in ("profiles_aggregated.parquet", "profiles.parquet", "metrics_summary.csv"):
        (out / stale).write_bytes(b"previous run")
    with pytest.raises(KeyError, match="Metadata_Batchh"):
        P.run_profiling_pipeline(req)
    # A failed rerun writes nothing, so the previous run's outputs stay consistent with each other.
    assert all((out / stale).read_bytes() == b"previous run" for stale in os.listdir(out))
