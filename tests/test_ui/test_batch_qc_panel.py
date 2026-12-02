"""Tests for the Data Viewer's batch-QC drawer (bfs2.ui.dashboard.batch_qc_panel)."""

from __future__ import annotations

import importlib.util
import json
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from bfs2.analytics.batch_qc.types import (
    BatchQCReport,
    BridgeStat,
    BridgeUnit,
    ConfoundingStat,
    DesignInfo,
    GroupStat,
    MixingStat,
    Recommendation,
    SeverityRubric,
)
from bfs2.analytics.workspace import ViewerWorkspace, project_entries
from bfs2.ui.dashboard import batch_qc_panel as bq

pytestmark = pytest.mark.unit

_HAS_DASH = all(importlib.util.find_spec(m) is not None for m in ("dash", "dash_mantine_components"))
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash / dash-mantine-components not installed")

CHAIN = "BROffsetCorrected_Crop"


# ---------------------------------------------------------------------------- fixtures


def make_project(
    root: Path,
    *,
    tag: str,
    date: str = "20251118",
    gain: float = 1.0,
    wells: tuple[str, ...] = ("C10", "D10"),
    n: int = 60,
    seed: int = 0,
    chain: str = CHAIN,
    extra: tuple[str, ...] = (),
) -> Path:
    """A tiny project: one main features CSV on ``chain`` and a file list naming each scene's well."""
    rng = np.random.default_rng(seed)
    stem = f"3500008161_{date}_Nikon1_{tag}"
    rows = []
    for s in range(len(wells)):
        for k in range(n):
            rows.append(
                {
                    "scene_id": f"{stem}_S{s}",
                    "timepoint": 1,
                    "object_id": k + 1,
                    f"gpu_int_mean_C0_nuclei_{chain}": gain * rng.lognormal(3, 0.2),
                    f"gpu_int_std_C0_nuclei_{chain}": gain * rng.lognormal(1, 0.2),
                    f"gpu_int_mean_C1_nuclei_{chain}": rng.lognormal(3, 0.2),
                    f"gpu_volume_um3_C0_nuclei_{chain}": rng.normal(500, 50),
                    "cp_Solidity_C0_nuclei": rng.uniform(0.8, 1.0),
                    **{c: rng.normal() for c in extra},
                }
            )
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(root / "features" / f"{chain}_features.csv", index=False)
    (root / "paths_csv").mkdir()
    pd.DataFrame(
        {
            "path": [f"C:/data/{stem}.nd2"] * len(wells),
            "br_path": [""] * len(wells),
            "scene_index": list(range(len(wells))),
            "scenes": [f"Scene_{i} (X=1, Y=2) [{w}]" for i, w in enumerate(wells)],
        }
    ).to_csv(root / "paths_csv" / "file_list_20260101_000000.csv", index=False)
    return root


@pytest.fixture
def laser_like(tmp_path: Path) -> dict[str, Any]:
    """Two projects imaged on different days; C10 imaged in both, channel C0 at twice the gain in B."""
    a = make_project(tmp_path / "Proj_A", tag="A", wells=("C10", "D10"), extra=(f"gpu_int_mean_C0_cell_{CHAIN}",))
    b = make_project(tmp_path / "Proj_B", tag="B", date="20251119", gain=2.0, wells=("C10", "E10"), seed=1)
    return {"tmp": tmp_path, "roots": [a.as_posix(), b.as_posix()]}


def _files(root: Path, skip: Path) -> set[Path]:
    return {p for p in root.rglob("*") if not p.is_relative_to(skip)}


def _group(name: str, **kw: Any) -> GroupStat:
    kind, _, channel = name.partition(":")
    defaults: dict[str, Any] = {
        "group": name,
        "kind": kind,
        "channel": channel or None,
        "n_features": 2,
        "features": ("f1", "f2"),
        "eps2_median": 0.2,
    }
    return GroupStat(**{**defaults, **kw})


def _report(**kw: Any) -> BatchQCReport:
    bridges = (
        BridgeStat(
            group="intensity:C0",
            column="Metadata_Well",
            unit="C10",
            batch_a="A",
            batch_b="B",
            n_a=60,
            n_b=60,
            n_features=2,
            eps2_median=0.3,
        ),
    )
    defaults: dict[str, Any] = {
        "batch_column": "dataset_name",
        "batches": ("A", "B"),
        "rubric": SeverityRubric(),
        "overall_grade": "severe",
        "overall_group": "intensity:C0",
        "overall_reason": "intensity:C0 is severe",
        "batch_n": {"A": 120, "B": 120},
        "groups": (
            _group(
                "intensity:C0",
                grade="severe",
                attribution="technical-confirmed",
                bridge_residual=0.3,
                bridges=bridges,
                classifier_skill=0.7,
            ),
            _group("morphology", eps2_median=0.001, grade="none", attribution="none", classifier_skill=0.02),
        ),
        "mixing": (
            MixingStat(
                group="intensity:C0", metric="classifier_skill", value=0.7, n_cells=240, n_features=2, seconds=0
            ),
            MixingStat(group="intensity:C0", metric="ilisi", value=0.2, n_cells=240, n_features=2, seconds=0),
        ),
        "params": {"batch_metadata": {"Metadata_Ch0_Name": {"A": "488", "B": "488"}}},
    }
    return BatchQCReport(**{**defaults, **kw})


def _correct_rec(columns: list[str], method: str = "robust_z") -> Recommendation:
    return Recommendation(
        id="correct:intensity:C0",
        title="intensity:C0: apply robust_z (2 features)",
        plain_text="Channel C0 intensity features differ between batches because of imaging.",
        action_kind="correct",
        method=method,
        params={"group": "intensity:C0", "columns": columns, "batch_column": "dataset_name", "covariates": []},
        evidence={
            "evaluations": [
                {
                    "method": method,
                    "group": "intensity:C0",
                    "columns": columns,
                    "residual_metric": "bridge_residual",
                    "before": {"bridge_residual": 0.3, "classifier_skill": 0.7},
                    "after": {"bridge_residual": 0.002, "classifier_skill": 0.01},
                    "resolved": True,
                    "rank": 1,
                },
                {
                    "method": "quantile",
                    "group": "intensity:C0",
                    "columns": columns,
                    "before": {"bridge_residual": 0.3},
                    "after": {"bridge_residual": 0.05},
                    "harms": ["classifier skill rose"],
                    "rank": None,
                },
            ]
        },
    )


@dataclass(frozen=True)
class _Store:
    entries: tuple = ()
    sources: Any = None


@dataclass(frozen=True)
class _Sources:
    project_root: str


@dataclass(frozen=True)
class _Cfg:
    project_root: str


@dataclass(frozen=True)
class _Ctx:
    store: Any = None
    cfg: Any = None
    batch_qc_workspaces_root: Any = None
    batch_qc_cache_root: Any = None
    batch_qc_search_dirs: Any = None


# ---------------------------------------------------------------------------- adapter, projects, chains


def test_drawer_env_reads_cfg_root_and_optional_paths(tmp_path):
    ctx = _Ctx(
        store=_Store(sources=_Sources("")),
        cfg=_Cfg(str(tmp_path / "proj")),
        batch_qc_workspaces_root=tmp_path / "ws",
        batch_qc_cache_root=str(tmp_path / "cache"),
    )
    env = bq.drawer_env(ctx)
    assert env.current_roots == (tmp_path / "proj",)
    assert env.workspaces_root == tmp_path / "ws"
    assert env.cache_root == tmp_path / "cache"
    assert env.search_dirs == (tmp_path,)


def test_drawer_env_prefers_multi_project_entries_then_store_root(tmp_path):
    entries = tuple(project_entries([tmp_path / "a", tmp_path / "b"]))
    env = bq.drawer_env(_Ctx(store=_Store(entries=entries), cfg=_Cfg("ignored"), batch_qc_search_dirs=[tmp_path]))
    assert env.current_roots == (tmp_path / "a", tmp_path / "b")
    assert env.search_dirs == (tmp_path,)
    only_store = bq.drawer_env(_Ctx(store=_Store(sources=_Sources(str(tmp_path / "s")))))
    assert only_store.current_roots == (tmp_path / "s",)
    assert bq.drawer_env(object()).current_roots == ()


def test_has_features_table_accepts_main_tables_only(tmp_path):
    assert not bq.has_features_table(tmp_path / "missing")
    (tmp_path / "p" / "features").mkdir(parents=True)
    (tmp_path / "p" / "features" / "cp_features_nuclei.csv").write_text("a\n1\n", encoding="utf-8")
    assert not bq.has_features_table(tmp_path / "p")
    (tmp_path / "p" / "features" / f"{CHAIN}_features.csv").write_text("a\n1\n", encoding="utf-8")
    assert bq.has_features_table(tmp_path / "p")


def test_discover_projects_lists_project_folders_and_skips_others(tmp_path):
    make_project(tmp_path / "B_proj", tag="B")
    make_project(tmp_path / "A_proj", tag="A")
    (tmp_path / "not_a_project").mkdir()
    make_project(tmp_path / ".hidden", tag="H")
    found = bq.discover_projects([tmp_path, tmp_path / "does_not_exist"])
    assert [Path(p).name for p in found] == ["A_proj", "B_proj"]
    assert bq.discover_projects([tmp_path], limit=1) == []  # only ".hidden" is looked at


def test_project_options_marks_current_and_disambiguates_names():
    options = bq.project_options(["C:/x/proj", "C:/y/proj", "C:/x/other", "C:/x/proj"], current=["C:/x/other"])
    assert options == [
        {"value": "C:/x/proj", "label": "x/proj"},
        {"value": "C:/y/proj", "label": "y/proj"},
        {"value": "C:/x/other", "label": "other (current)"},
    ]


def test_common_chains_intersects_each_projects_chains(tmp_path):
    a = make_project(tmp_path / "a", tag="A")
    b = make_project(tmp_path / "b", tag="B")
    denoised = f"{CHAIN.removesuffix('_Crop')}_Denoised_Crop"
    (a / "features" / f"{denoised}_features.csv").write_text("x\n1\n", encoding="utf-8")
    shared, per_root = bq.common_chains([a, b])
    assert shared == [CHAIN]
    assert sorted(per_root[str(a)]) == sorted([CHAIN, denoised])
    assert bq.common_chains([]) == ([], {})


def test_preferred_chain_picks_non_denoised_then_shortest():
    chains = [
        "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
        "BROffsetCorrected_AttenuationCorrected_Crop",
        "BROffsetCorrected_Crop",
    ]
    assert bq.preferred_chain(chains) == "BROffsetCorrected_Crop"
    assert bq.preferred_chain(["A_Denoised_Crop"]) == "A_Denoised_Crop"
    assert bq.preferred_chain([]) is None


def test_workspace_dir_uses_root_or_user_home(tmp_path):
    assert bq.workspace_dir("laser", tmp_path) == tmp_path / "laser"
    assert bq.workspace_dir("laser").name == "laser"
    assert bq.workspace_dir("laser").parent.name == "workspaces"


# ---------------------------------------------------------------------------- settings


def test_parse_thresholds_reads_three_increasing_cutoffs():
    assert bq.parse_thresholds("0.02; 0.1 0.2", (0.0, 0.1, 0.2)) == (0.02, 0.1, 0.2)
    assert bq.parse_thresholds("  ", (0.01, 0.06, 0.14)) == (0.01, 0.06, 0.14)
    assert bq.parse_thresholds(None, (0.01, 0.06, 0.14)) == (0.01, 0.06, 0.14)
    for bad in ("0.1, 0.05, 0.2", "0.1, 0.2", "a, b, c", "-1, 0, 1"):
        with pytest.raises(ValueError, match="0.01, 0.06, 0.14"):
            bq.parse_thresholds(bad, (0.01, 0.06, 0.14))


def _form(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "roots": ["C:/a", "C:/b"],
        "chain": CHAIN,
        "batch_mode": "auto",
        "batch_columns": [],
        "biology": ["predicted_class", " "],
        "control_column": "",
        "control_label": None,
        "read_headers": None,
        "eps2": "0.02, 0.07, 0.15",
        "omega": "",
        "skill": None,
        "workspace_name": "",
    }
    return {**base, **kw}


def test_settings_from_form_builds_rubric_and_defaults():
    settings = bq.settings_from_form(**_form())
    assert settings.roots == ("C:/a", "C:/b")
    assert settings.rubric.eps2 == (0.02, 0.07, 0.15)
    assert settings.rubric.unit_omega2 == SeverityRubric().unit_omega2
    assert settings.biology_columns == ("predicted_class",)
    assert settings.workspace_name == bq.DEFAULT_WORKSPACE_NAME
    assert settings.control_column is None and settings.read_headers is False
    chosen = bq.settings_from_form(**_form(batch_mode="columns", batch_columns=["Metadata_Plate"], chain=""))
    assert chosen.batch_columns == ("Metadata_Plate",) and chosen.chain is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"roots": []}, "at least one project"),
        ({"batch_mode": "columns"}, "Metadata_"),
        ({"batch_mode": "project", "roots": ["C:/a"]}, "two or more projects"),
        ({"batch_mode": "nope"}, "Unknown batch definition"),
        ({"control_column": "Metadata_Well"}, "control column and the control label"),
        ({"workspace_name": "bad/name"}, "folder name"),
    ],
)
def test_settings_from_form_refuses_with_what_to_fix(changes, message):
    with pytest.raises(ValueError, match=message):
        bq.settings_from_form(**_form(**changes))


# ---------------------------------------------------------------------------- loading


def test_load_comparison_reads_shared_columns_and_wells_without_writing_into_projects(laser_like):
    tmp: Path = laser_like["tmp"]
    cache = tmp / "cache"
    before = _files(tmp, cache)
    entries = project_entries([Path(r) for r in laser_like["roots"]], chain=CHAIN)
    progress: list[str] = []
    loaded = bq.load_comparison(entries, chain=CHAIN, cache_root=cache, progress=lambda f, m: progress.append(m))
    assert _files(tmp, cache) == before  # nothing written into either project
    frame = loaded.frame
    assert len(frame) == 240
    assert sorted(frame["dataset_id"].unique()) == ["Proj_A", "Proj_B"]
    assert "gpu_int_mean_C0_nuclei" in loaded.feature_columns  # chain suffix stripped
    assert "cp_Solidity_C0_nuclei" in loaded.feature_columns
    assert loaded.partial_columns == ["gpu_int_mean_C0_cell"]
    assert sorted(frame["Metadata_Well"].dropna().unique()) == ["C10", "D10", "E10"]
    assert sorted(frame["Metadata_AcquisitionDate"].dropna().unique()) == ["2025-11-18", "2025-11-19"]
    assert set(frame["Metadata_FeatureChain"]) == {CHAIN}
    assert loaded.chains == {"Proj_A": CHAIN, "Proj_B": CHAIN}
    assert [Path(i.path).name for i in loaded.inputs] == [f"{CHAIN}_features.csv"] * 2
    assert any("not in every project" in w for w in loaded.warnings)
    assert progress[-1].startswith("Loaded 240 objects")


def test_load_comparison_samples_deterministically_and_refuses_mixed_chains(tmp_path):
    a = make_project(tmp_path / "a", tag="A", n=40)
    b = make_project(tmp_path / "b", tag="B", n=40, chain="BROffsetCorrected_AttenuationCorrected_Crop")
    entries = project_entries([a], chain=CHAIN)
    first = bq.load_comparison(entries, chain=CHAIN, cache_root=tmp_path / "c", max_rows_per_project=30)
    second = bq.load_comparison(entries, chain=CHAIN, cache_root=tmp_path / "c", max_rows_per_project=30)
    assert len(first.frame) == 30
    pd.testing.assert_frame_equal(first.frame, second.frame)
    assert any("seeded sample of 30" in w for w in first.warnings)
    with pytest.raises(ValueError, match="different preprocessing chains"):
        bq.load_comparison(project_entries([a, b]), cache_root=tmp_path / "c")
    with pytest.raises(ValueError, match="No project"):
        bq.load_comparison([])


# ---------------------------------------------------------------------------- batches


def _batch_frame(**columns: list[Any]) -> pd.DataFrame:
    n = len(next(iter(columns.values())))
    base = {"dataset_id": ["A"] * n, "dataset_name": ["a"] * n, "scene_key": [f"S{i % 2}" for i in range(n)]}
    return pd.DataFrame({**base, **columns})


def test_resolve_batch_auto_uses_instrument_and_date_when_they_differ():
    frame = _batch_frame(
        Metadata_Instrument=["Nikon1", "Nikon1", "ZSD3", "ZSD3"],
        Metadata_AcquisitionDate=["2025-11-18", "2025-11-18", "2025-11-19", "2025-11-19"],
    )
    out, batch = bq.resolve_batch(frame, "auto")
    assert batch.column == "Metadata_Instrument+Metadata_AcquisitionDate"
    assert out[batch.column].tolist()[:3] == ["Nikon1 | 2025-11-18", "Nikon1 | 2025-11-18", "ZSD3 | 2025-11-19"]
    assert batch.unit_column == "scene_key"


def test_resolve_batch_auto_compares_projects_when_a_project_lacks_instrument_or_date():
    # Decision D11 uses instrument + date only when every object has both (as bfs qc_report does);
    # comparing A's two dates left project B, which records neither, out of the comparison.
    frame = _batch_frame(
        Metadata_Instrument=["Nikon1", "Nikon1", "ZSD3", None],
        Metadata_AcquisitionDate=["2025-11-18", "2025-11-18", "2025-11-19", None],
    )
    frame["dataset_id"] = ["A", "A", "A", "B"]
    frame["dataset_name"] = ["a", "a", "a", "b"]
    _out, batch = bq.resolve_batch(frame, "auto")
    assert batch.column == "dataset_name"
    assert "1 object(s) without" in batch.reason


def test_resolve_batch_auto_falls_back_to_projects_then_scenes():
    two = _batch_frame(Metadata_Instrument=["N"] * 4, Metadata_AcquisitionDate=["d"] * 4)
    two["dataset_id"] = ["A", "A", "B", "B"]
    two["dataset_name"] = ["a", "a", "b", "b"]
    _out, batch = bq.resolve_batch(two, "auto")
    assert batch.column == "dataset_name"
    assert "every project has N | d" in batch.reason
    one = _batch_frame(other=[1, 2, 3, 4])
    _out, scene = bq.resolve_batch(one, "auto")
    assert scene.column == "scene_key" and scene.unit_column is None
    assert "not harvested" in scene.reason
    with pytest.raises(ValueError, match="nothing to compare"):
        bq.resolve_batch(_batch_frame(scene_key=["S0", "S0"]), "auto")


def test_resolve_batch_project_and_column_modes():
    frame = _batch_frame(Metadata_Plate=["p1", "p2", "p1", "p2"], Metadata_Operator=["x", "x", "y", "y"])
    with pytest.raises(ValueError, match="two or more projects"):
        bq.resolve_batch(frame, "project")
    _out, single = bq.resolve_batch(frame, "columns", ["Metadata_Plate"])
    assert single.column == "Metadata_Plate"
    out, both = bq.resolve_batch(frame, "columns", ["Metadata_Plate", "Metadata_Operator"])
    assert out[both.column].nunique() == 4 and both.label == "Metadata_Plate + Metadata_Operator"
    with pytest.raises(ValueError, match="not in the loaded table"):
        bq.resolve_batch(frame, "columns", ["Metadata_Missing"])
    with pytest.raises(ValueError, match="1 value"):
        bq.resolve_batch(frame, "columns", ["dataset_id"])
    with pytest.raises(ValueError, match="Unknown batch definition"):
        bq.resolve_batch(frame, "weird")
    frame["dataset_id"] = ["A", "A", "B", "B"]
    _out, per_project = bq.resolve_batch(frame, "project")
    assert per_project.column == "dataset_name"


def test_available_metadata_columns_adds_table_columns_without_provenance():
    frame = pd.DataFrame(columns=["Metadata_Well", "Metadata__source_Metadata_Well", "x"])
    columns = bq.available_metadata_columns(frame)
    assert columns[: len(bq.SUGGESTED_BATCH_COLUMNS)] == list(bq.SUGGESTED_BATCH_COLUMNS)
    assert "Metadata_Well" in columns and "Metadata__source_Metadata_Well" not in columns
    assert bq.available_metadata_columns(None) == list(bq.SUGGESTED_BATCH_COLUMNS)


# ---------------------------------------------------------------------------- run, export, correction


@pytest.fixture
def finished_run(laser_like) -> bq.QCRun:
    tmp: Path = laser_like["tmp"]
    env = bq.DrawerEnv(workspaces_root=tmp / "ws", cache_root=tmp / "cache")
    settings = bq.settings_from_form(**_form(roots=laser_like["roots"], workspace_name="pair"))
    return bq.run_comparison_qc(settings, env)


def test_run_comparison_qc_attributes_a_gain_shift_to_imaging(finished_run):
    run = finished_run
    report = run.report
    assert run.batch.label == "Instrument + acquisition date"
    assert len(report.batches) == 2
    groups = {g.group: g for g in report.groups}
    assert groups["intensity:C0"].attribution == "technical-confirmed"
    assert groups["intensity:C0"].grade in ("moderate", "severe")
    assert groups["morphology"].attribution in ("none", "between-unit")
    assert run.home.name == "pair"
    assert any("predicted_class" in w for w in run.warnings)  # no classifier in these projects
    assert run.seconds["total"] > 0


def test_run_comparison_qc_applies_saved_workspace_overrides(laser_like):
    tmp: Path = laser_like["tmp"]
    entries = project_entries([Path(r) for r in laser_like["roots"]], chain=CHAIN)
    workspace = ViewerWorkspace(name="ovr", projects=entries).with_override("Proj_B", "Metadata_Operator", "kim")
    workspace.save(tmp / "ws" / "ovr")
    env = bq.DrawerEnv(workspaces_root=tmp / "ws", cache_root=tmp / "cache")
    settings = bq.settings_from_form(
        **_form(
            roots=laser_like["roots"], workspace_name="ovr", batch_mode="columns", batch_columns=["Metadata_Operator"]
        )
    )
    with pytest.raises(ValueError, match="1 value"):  # only Proj_B has an operator: one batch
        bq.run_comparison_qc(settings, env)


def test_export_qc_report_writes_html_and_zip_and_refuses_features_dirs(finished_run, tmp_path):
    html, archive = bq.export_qc_report(finished_run, tmp_path / "out" / "report")
    assert html.name == "report.html" and html.is_file()
    assert archive == tmp_path / "out" / "report.zip" and archive.is_file()
    assert '<script src="http' not in html.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="features"):
        bq.export_qc_report(finished_run, tmp_path / "features" / "report")


def test_correction_targets_lists_correct_recommendations_only():
    design = Recommendation(id="design:confounded", title="t", plain_text="p", action_kind="design")
    rec = _correct_rec(["a"])
    report = _report(recommendations=(design, rec))
    assert bq.correction_targets(report) == [rec]


def test_write_correction_writes_parquet_and_provenance_under_the_workspace(finished_run):
    columns = ["gpu_int_mean_C0_nuclei", "gpu_int_std_C0_nuclei"]
    run = finished_run
    run.report = _report(batch_column="dataset_name", batches=tuple(run.frame["dataset_name"].unique()))
    run.report = replace(run.report, recommendations=(_correct_rec(columns),))
    path = bq.write_correction(run, "correct:intensity:C0", now=pd.Timestamp("2026-11-12 10:00:00").to_pydatetime())
    assert path.name == "features_corrected.parquet"
    assert path.parent.parent == run.home / "batch_corrected"
    table = pd.read_parquet(path)
    assert list(table.columns[:4]) == ["dataset_id", "scene_id", "timepoint", "object_id"]
    medians = table.groupby("dataset_name")["gpu_int_mean_C0_nuclei"].median()
    assert np.allclose(medians.to_numpy(), 0.0, atol=1e-9)  # robust z centres every batch
    provenance = json.loads((path.parent / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["metrics_after"]["bridge_residual"] == 0.002
    assert provenance["batch_columns"] == list(run.batch.source_columns)
    assert len(provenance["inputs"]) == 2
    with pytest.raises(ValueError, match="not a feature correction"):
        bq.write_correction(run, "design:confounded")


def test_finished_run_recommends_a_concrete_transform(finished_run):
    targets = bq.correction_targets(finished_run.report)
    assert targets and targets[0].method in ("quantile", "ratio_median", "robust_z", "combat")
    assert targets[0].params["columns"]


# ---------------------------------------------------------------------------- jobs


def test_job_registry_runs_inline_and_reports_done_and_errors():
    jobs = bq.JobRegistry()

    def work(progress):
        progress(1.7, "over")
        return 42

    job_id = jobs.start("run", work, background=False)
    snap = jobs.snapshot(job_id)
    assert snap["status"] == "done" and snap["progress"] == 1.0 and jobs.get(job_id).result == 42

    def fail(progress):
        raise ValueError("boom")

    bad = jobs.snapshot(jobs.start("export", fail, background=False))
    assert bad["status"] == "error" and bad["error"] == "ValueError: boom"
    assert jobs.snapshot("nope") is None and jobs.get(None) is None


def test_job_registry_runs_one_job_at_a_time_on_a_thread():
    jobs = bq.JobRegistry()
    release = threading.Event()

    def slow(progress):
        progress(-1, "waiting")
        release.wait(5)
        return "ok"

    job_id = jobs.start("run", slow)
    assert jobs.snapshot(job_id)["status"] == "running"
    with pytest.raises(RuntimeError, match="still running"):
        jobs.start("export", lambda progress: None)
    release.set()
    for _ in range(200):
        if jobs.snapshot(job_id)["status"] == "done":
            break
        time.sleep(0.01)
    assert jobs.get(job_id).result == "ok"


def test_job_registry_keeps_only_recent_finished_jobs():
    jobs = bq.JobRegistry(keep=2)
    ids = [jobs.start("export", lambda progress, i=i: i, background=False) for i in range(4)]
    assert [jobs.get(i) is not None for i in ids] == [False, False, True, True]


def test_job_registry_keeps_the_shown_run_however_many_jobs_follow_it():
    # Exports and corrections count against `keep`; they evicted the run they belong to,
    # and the page's next export or correction said "Run batch QC first".
    jobs = bq.JobRegistry(keep=2)
    run = jobs.start("run", lambda progress: "run", background=False)
    for _ in range(3):
        jobs.start("export", lambda progress: "zip", background=False)
    assert jobs.get(run) is not None and jobs.get(run).result == "run"


def test_job_registry_drops_a_run_once_a_newer_run_has_finished():
    # Each finished run holds its whole loaded table; a superseded one is unreachable from the page.
    jobs = bq.JobRegistry()
    first = jobs.start("run", lambda progress: "first", background=False)

    def fail(progress):
        raise ValueError("bad column")

    jobs.start("run", fail, background=False)
    assert jobs.get(first) is not None  # a failed rerun leaves the shown results usable
    second = jobs.start("run", lambda progress: "second", background=False)
    assert jobs.get(first) is None and jobs.get(second).result == "second"


def test_progress_view_covers_every_state():
    assert bq.progress_view(None) == (0, "", True)
    running = {"status": "running", "progress": 0.426, "message": "Loading", "elapsed": 3.2}
    assert bq.progress_view(running) == (43, "Loading (3 s)", False)
    assert bq.progress_view({**running, "status": "done"}) == (100, "Done in 3 s.", True)
    failed = bq.progress_view({**running, "status": "error", "error": "KeyError: x"})
    assert failed == (100, "Failed after 3 s: KeyError: x", True)


# ---------------------------------------------------------------------------- view models


def test_grade_rule_prints_the_band_beside_the_value():
    cuts = (0.01, 0.06, 0.14)
    assert bq.grade_rule(None, cuts, "eps2") == "eps2 n/a"
    assert bq.grade_rule(0.005, cuts, "eps2") == "eps2 0.005: none (< 0.01)"
    assert bq.grade_rule(0.01, cuts, "eps2") == "eps2 0.010: mild (0.01 to 0.06)"
    assert bq.grade_rule(0.1, cuts, "eps2") == "eps2 0.100: moderate (0.06 to 0.14)"
    assert bq.grade_rule(0.14, cuts, "eps2") == "eps2 0.140: severe (>= 0.14)"


def test_group_title_names_the_channel():
    names = {"C0": "488"}
    assert bq.group_title(_group("intensity:C0"), names) == "channel C0 intensity + texture (488)"
    assert bq.group_title(_group("intensity:C1"), names) == "channel C1 intensity + texture"
    assert bq.group_title(_group("density"), names) == "neighbour distance / density"


def test_attribution_text_explains_every_attribution():
    report = _report()
    technical = report.groups[0]
    assert bq.attribution_text(technical) == "Technical batch effect, confirmed by bridge well C10"
    texts = {a: bq.attribution_text(_group("morphology", attribution=a)) for a in bq._ATTRIBUTION_COLOR}
    assert texts["none"] == "No batch effect"
    assert texts["between-unit"].startswith("Between wells, not technical")
    assert "no bridge well" in texts["technical-likely"] and "goes with biology" in texts["unattributable"]


def test_group_rows_sort_worst_first_with_cutoffs():
    rows = bq.group_rows(_report(groups=tuple(reversed(_report().groups))))
    assert [r["group"] for r in rows] == ["intensity:C0", "morphology"]
    first = rows[0]
    assert first["title"] == "channel C0 intensity + texture (488)"
    assert first["eps2"] == "median eps2 0.200: severe (>= 0.14)"
    assert first["bridge"] == "bridge eps2 0.300: severe (>= 0.14)"
    assert first["skill"] == "classifier skill 0.700: severe (>= 0.6)"
    assert rows[1]["bridge"] == "no bridge" and rows[1]["grade_color"] == "green"


def test_mixing_rows_show_each_metric_per_group():
    rows = bq.mixing_rows(_report())
    assert rows[0]["Batch-classifier skill"] == "0.700: severe (>= 0.6)"
    assert rows[0]["iLISI (1 = mixed)"] == "0.20"
    assert rows[1]["PCA batch R2"] == "n/a"


def test_confounding_rows_give_a_verdict_per_column():
    stats = (
        ConfoundingStat(column="predicted_class", cramers_v=0.95, n_levels=3, confined_levels=("mitotic",)),
        ConfoundingStat(column="Metadata_Treatment", cramers_v=0.5, n_levels=2),
        ConfoundingStat(column="Metadata_Well", cramers_v=0.1, n_levels=4),
        ConfoundingStat(column="other", cramers_v=None, n_levels=1),
    )
    rows = bq.confounding_rows(_report(design=DesignInfo(batch_column="b", batches=("A", "B"), confounding=stats)))
    assert [r["color"] for r in rows] == ["red", "yellow", "green", "gray"]
    assert "mitotic" in rows[0]["verdict"] and rows[0]["value"] == "0.95"
    assert bq.confounding_rows(_report())[0]["column"] == "(none)"


def test_evaluation_rows_order_ranked_candidates_first():
    report = _report(recommendations=(_correct_rec(["a", "b"]),))
    rows = bq.evaluation_rows(report)["intensity:C0"]
    assert [r["method"] for r in rows] == ["robust_z", "quantile"]
    assert rows[0]["residual"] == "0.300 -> 0.002" and rows[0]["residual_name"] == "bridge eps2"
    assert rows[1]["harms"] == "classifier skill rose" and rows[1]["rank"] is None


def test_dark_figure_keeps_traces_and_clears_the_background():
    figure = bq._dark_figure({"data": [{"type": "bar", "y": [1]}], "layout": {"yaxis": {"title": "eps2"}}}, 250)
    assert figure["data"] == [{"type": "bar", "y": [1]}]
    assert figure["layout"]["paper_bgcolor"] == "rgba(0,0,0,0)" and figure["layout"]["height"] == 250
    assert figure["layout"]["yaxis"]["title"] == "eps2"
    named = bq._dark_figure(
        {"data": [{"x": ["intensity:C0", "density"], "y": [1, 2]}, {"z": [[1]]}]}, labels={"density": "d"}
    )
    assert named["data"][0]["x"] == ["intensity:C0", "d"] and named["data"][1] == {"z": [[1]]}


# ---------------------------------------------------------------------------- dash


def _walk(node: Any):
    yield node
    children = getattr(node, "children", None)
    if children is None:
        return
    for child in children if isinstance(children, (list, tuple)) else [children]:
        yield from _walk(child)


def _ids(nodes: list[Any]) -> list[Any]:
    found = []
    for node in nodes:
        for item in _walk(node):
            if getattr(item, "id", None) is not None:
                found.append(item.id)
            for prop in ("title",):
                value = getattr(item, prop, None)
                if value is not None and hasattr(value, "_prop_names"):
                    found.extend(i.id for i in _walk(value) if getattr(i, "id", None) is not None)
    return found


@needs_dash
def test_components_put_the_button_first_and_prefix_every_id(tmp_path):
    ctx = _Ctx(cfg=_Cfg(str(tmp_path / "proj")))
    parts = bq.components(ctx)
    assert parts[0].id == bq.IDS.open
    ids = _ids(parts)
    assert all(str(i).startswith("bq-") for i in ids if isinstance(i, str))
    for needed in (bq.IDS.drawer, bq.IDS.run, bq.IDS.interval, bq.IDS.job, bq.IDS.dl, bq.IDS.projects, bq.IDS.chain):
        assert needed in ids
    projects = next(i for i in _walk(parts[1]) if getattr(i, "id", None) == bq.IDS.projects)
    assert projects.value == [(tmp_path / "proj").resolve().as_posix()]


@needs_dash
def test_header_button_and_drawer_components_split_components(tmp_path):
    # The header holds the button; the app layout holds the rest, beside the context menu.
    ctx = _Ctx(cfg=_Cfg(str(tmp_path / "proj")))
    assert bq.header_button().id == bq.IDS.open
    rest = bq.drawer_components(ctx)
    assert [getattr(p, "id", None) for p in rest] == [
        bq.IDS.drawer,
        bq.IDS.chain_pref,
        bq.IDS.job,
        bq.IDS.result,
        bq.IDS.current,
        bq.IDS.interval,
        bq.IDS.dl,
    ]
    assert [getattr(p, "id", None) for p in bq.components(ctx)] == [bq.IDS.open, *(p.id for p in rest)]


def test_drawer_env_caches_outside_every_project_by_default(tmp_path):
    # Without a cache root the parquet copies of CSV tables went to <project>/.data_viewer/cache.
    entries = tuple(project_entries([tmp_path / "a", tmp_path / "b"]))
    env = bq.drawer_env(_Ctx(store=_Store(entries=entries)))
    assert env.cache_root is not None
    assert not any(env.cache_root.is_relative_to(e.root) for e in entries)
    from bfs2.analytics.multi_store import viewer_cache_root

    assert env.cache_root == bq.default_cache_root() == viewer_cache_root()


@needs_dash
def test_render_results_shows_the_verdict_and_an_apply_button(finished_run):
    finished_run.report = replace(finished_run.report, recommendations=(_correct_rec(["gpu_int_mean_C0_nuclei"]),))
    nodes = bq.render_results(finished_run)
    ids = _ids(nodes)
    assert "bq-overall" in ids and "bq-footer" in ids
    assert {"type": bq.IDS.apply, "index": "correct:intensity:C0"} in ids
    assert {"type": "bq-grade", "index": "intensity:C0"} in ids


@needs_dash
def test_render_results_names_the_plate_of_each_bridge_well(finished_run):
    # Two re-imaged plates both have an A01: the design text must tell the two bridges apart.
    bridges = tuple(BridgeUnit("Metadata_Well", "A01", ("A", "B"), (50, 60), plate=p) for p in ("P1", "P2"))
    finished_run.report = replace(finished_run.report, design=replace(finished_run.report.design, bridges=bridges))
    texts = [
        item.children
        for node in bq.render_results(finished_run)
        for item in _walk(node)
        if isinstance(getattr(item, "children", None), str)
    ]
    assert any("P1 A01: A (50 cells), B (60 cells); P2 A01: A (50 cells), B (60 cells)" in t for t in texts)


@needs_dash
@pytest.mark.parametrize(
    ("shell", "cli", "label"),
    [
        ("powershell", "bfs batch_correct 'F:/p$1' --method robust_z", "PowerShell:"),
        ("powershell", 'bfs batch_correct "F:/plate 1" --method robust_z', "PowerShell or cmd:"),
        ("posix", "bfs batch_correct 'F:/p$1' --method robust_z", None),
    ],
)
def test_render_results_names_the_shell_of_each_command(finished_run, monkeypatch, shell, cli, label):
    """A command quoted for PowerShell says so above it, so nobody pastes it into cmd.exe (the BFS2 Command
    Line shortcut), which keeps single quotes and runs & | < > ^."""
    from bfs2.analytics.batch_qc import recommend

    monkeypatch.setattr(recommend, "COMMAND_SHELL", shell)
    rec = replace(_correct_rec(["gpu_int_mean_C0_nuclei"]), cli=cli)
    finished_run.report = replace(finished_run.report, recommendations=(rec,))
    items = [item for node in bq.render_results(finished_run) for item in _walk(node)]
    texts = [i.children for i in items if isinstance(getattr(i, "children", None), str)]
    at = texts.index(cli)
    if label is None:
        assert not any("PowerShell" in t for t in texts)
    else:
        assert texts[at - 1] == label


def _app(tmp_path: Path, registry: bq.JobRegistry | None = None):
    import dash_mantine_components as dmc
    from dash import Dash

    ctx = _Ctx(
        cfg=_Cfg(str(tmp_path / "proj")),
        batch_qc_workspaces_root=tmp_path / "ws",
        batch_qc_cache_root=tmp_path / "cache",
        batch_qc_search_dirs=[tmp_path],
    )
    app = Dash(__name__)
    app.layout = dmc.MantineProvider(bq.components(ctx))
    bq.register(app, ctx, registry=registry)
    return app


def _callback(app, *parts: str):
    key = next(k for k in app.callback_map if all(p in k for p in parts))
    return app.callback_map[key]["callback"].__wrapped__


def _call(fn, prop_id: str, value: Any, *args: Any):
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": prop_id, "value": value}]))
    try:
        return fn(*args)
    finally:
        context_value.reset(token)


@needs_dash
def test_register_only_listens_to_its_own_ids(tmp_path):
    app = _app(tmp_path)
    seen = []
    for spec in app.callback_map.values():
        for dep in [*spec["inputs"], *spec["state"]]:
            seen.append(dep["id"])
    assert seen
    for dep_id in seen:
        text = dep_id if isinstance(dep_id, str) else json.dumps(dep_id)
        assert "bq-" in text, dep_id


@needs_dash
def test_no_drawer_callback_runs_at_page_load(tmp_path):
    # The drawer is closed at load; filling its chain list then set off React 19's
    # "Maximum update depth exceeded" on the four-project laser page (2-5 per load).
    app = _app(tmp_path)
    specs = app._callback_list
    assert len(specs) == len(app.callback_map)
    assert [s["output"] for s in specs if not s["prevent_initial_call"]] == []


@needs_dash
def test_start_callback_validates_and_starts_a_run(tmp_path):
    from dash import no_update

    jobs = bq.JobRegistry()
    app = _app(tmp_path, jobs)
    start = _callback(app, "bq-job.data")
    form = [None, CHAIN, "auto", [], [], "", "", False, "", "", "", "w", "", None]
    assert _call(start, "bq-run.n_clicks", 1, 1, None, [], *form) == (
        no_update,
        no_update,
        "Pick at least one project to compare.",
    )
    assert _call(start, "bq-run.n_clicks", None, None, None, [], *form) == (no_update, no_update, no_update)
    _job, _interval, message = _call(start, "bq-export.n_clicks", 1, None, 1, [], *form)
    assert message.startswith("Run batch QC first")
    form[0] = [str(tmp_path / "nowhere")]
    job, interval, message = _call(start, "bq-run.n_clicks", 1, 1, None, [], *form)
    assert job["kind"] == "run" and interval is False and message == ""
    for _ in range(500):
        if jobs.snapshot(job["id"])["status"] != "running":
            break
        time.sleep(0.01)
    assert jobs.snapshot(job["id"])["status"] == "error"  # the folder has no features table


@needs_dash
def test_poll_callback_renders_a_finished_run_and_export(tmp_path, finished_run):
    from dash import no_update

    jobs = bq.JobRegistry()
    app = _app(tmp_path, jobs)
    poll = _callback(app, "bq-progress.value")
    assert poll(1, None, None, "")[:4] == (0, "", True, False)
    run_id = jobs.start("run", lambda progress: finished_run, background=False)
    out = poll(1, {"id": run_id, "kind": "run"}, None, "")
    value, text, disabled, run_disabled, children, result, export_dir, export_disabled = out[:8]
    assert (value, disabled, run_disabled, export_disabled) == (100, True, False, False)
    assert text.startswith("Done in") and children and result["run_id"] == run_id
    assert "batch_qc_reports" in export_dir
    export_id = jobs.start(
        "export", lambda progress: (tmp_path / "r" / "report.html", tmp_path / "r.zip"), background=False
    )
    out = poll(2, {"id": export_id, "kind": "export"}, result, export_dir)
    assert out[5]["zip"].endswith("r.zip") and out[8] is False and out[9].startswith("Report written")
    failed = jobs.start("correct", lambda progress: (_ for _ in ()).throw(ValueError("no")), background=False)
    out = poll(3, {"id": failed, "kind": "correct"}, result, export_dir)
    assert out[4] is no_update and out[10] == "Correction failed: ValueError: no"


@needs_dash
def test_project_and_chain_callbacks_add_folders_and_pick_the_preferred_chain(tmp_path):
    proj = make_project(tmp_path / "proj", tag="P")
    other = make_project(tmp_path / "other", tag="O")
    app = _app(tmp_path)
    projects = _callback(app, "bq-projects.data")
    current = proj.resolve().as_posix()
    out = _call(projects, "bq-add.n_clicks", 1, None, 1, None, "  ", [current], [], [current])
    assert out[3] == "Paste a project folder path first."
    out = _call(projects, "bq-add.n_clicks", 1, None, 1, None, str(tmp_path / "nope"), [current], [], [current])
    assert "not a project folder" in out[3]
    out = _call(projects, "bq-add.n_clicks", 1, None, 1, None, f'"{other}"', [current], [], [current])
    assert out[1] == [current, other.resolve().as_posix()] and out[2] == "" and out[3] is None
    opened = _call(projects, "bq-drawer.opened", True, True, None, None, "", [current], [], [current])
    assert {o["value"] for o in opened[0]} >= {current, other.resolve().as_posix()}
    # The selection is written back unchanged (so the chain list fills on open).
    assert opened[1] == [current] and opened[8] == [current]
    chains = _callback(app, "bq-chain.data")
    data, value, error = _call(chains, "bq-projects.value", [current], [current], None, None, [])
    assert value == CHAIN and error is None and data[-1]["value"] == ""
    _data, kept, _error = _call(chains, "bq-projects.value", [current], [current], None, "", data)
    assert kept == ""  # the user's explicit choice of the default table is kept
    _data, pref, _error = _call(chains, "bq-chain-pref.data", {"chain": ""}, [current], {"chain": ""}, CHAIN, data)
    assert pref == ""


@dataclass
class _SwappableStore:
    """A store proxy whose projects change in place, like the launcher's "Update comparison"."""

    entries: tuple = ()


@needs_dash
def test_drawer_open_preselects_the_window_projects_after_a_live_store_swap(tmp_path):
    a, b, c = (make_project(tmp_path / n, tag=n.upper()) for n in ("a", "b", "c"))
    store = _SwappableStore(entries=tuple(project_entries([a, b])))
    ctx = _Ctx(store=store, batch_qc_workspaces_root=tmp_path / "ws", batch_qc_search_dirs=[tmp_path / "none"])
    import dash_mantine_components as dmc
    from dash import Dash

    app = Dash(__name__)
    app.layout = dmc.MantineProvider(bq.components(ctx))
    bq.register(app, ctx)
    projects = _callback(app, "bq-projects.data")
    first = [a.resolve().as_posix(), b.resolve().as_posix()]
    store.entries = tuple(project_entries([b, c]))  # the window now compares b and c
    swapped = [b.resolve().as_posix(), c.resolve().as_posix()]
    out = _call(projects, "bq-drawer.opened", True, True, None, None, "", first, [], first)
    assert out[1] == swapped and out[8] == swapped
    labels = {o["value"]: o["label"] for o in out[0]}
    assert labels[swapped[1]].endswith("(current)") and not labels[first[0]].endswith("(current)")
    # Unchanged since the last open: the user's own pick is kept (and written back).
    out = _call(projects, "bq-drawer.opened", True, True, None, None, "", [swapped[0]], out[0], swapped)
    assert out[1] == [swapped[0]] and out[8] == swapped


@needs_dash
def test_the_chain_list_is_read_when_the_drawer_opens_not_at_page_load(tmp_path):
    # A store mounted with data=None writes data back on mount; bq-chain-pref did, and
    # that ran _chains (every project's features-table chains) on each page load.
    ctx = _Ctx(cfg=_Cfg(str(tmp_path / "proj")))
    by_id = {getattr(p, "id", None): p for p in bq.drawer_components(ctx)}
    for empty in (bq.IDS.chain_pref, bq.IDS.job, bq.IDS.result):
        assert "data" not in by_id[empty].to_plotly_json()["props"]
    assert by_id[bq.IDS.current].data == [(tmp_path / "proj").resolve().as_posix()]
    app = _app(tmp_path)
    opened = _call(_callback(app, "bq-projects.data"), "bq-drawer.opened", True, True, None, None, "", [], [], [])
    # Writing the projects is what runs _chains, so the chain list fills on open.
    assert opened[1] == [(tmp_path / "proj").resolve().as_posix()]


@needs_dash
def test_workspace_callbacks_save_list_and_reopen(tmp_path):
    proj = make_project(tmp_path / "proj", tag="P")
    app = _app(tmp_path)
    save = _callback(app, "bq-ws-select.data")
    roots = [proj.resolve().as_posix()]
    names, status = _call(save, "bq-ws-save.n_clicks", 1, False, 1, "pair", roots, CHAIN, "columns", ["Metadata_Plate"])
    assert names == ["pair"] and status.startswith("Saved 1 project")
    _names, bad = _call(save, "bq-ws-save.n_clicks", 1, False, 1, "bad/name", roots, CHAIN, "auto", [])
    assert bad.startswith("Not saved")
    projects = _callback(app, "bq-projects.data")
    out = _call(projects, "bq-ws-select.value", "pair", None, None, "pair", "", [], [], [])
    assert out[1] == roots and out[4] == "pair" and out[5] == {"chain": CHAIN}
    assert out[6] == "columns" and out[7] == ["Metadata_Plate"]
    missing = _call(projects, "bq-ws-select.value", "gone", None, None, "gone", "", [], [], [])
    assert missing[3].startswith("Could not open gone")


@needs_dash
def test_download_callback_sends_the_exported_zip(tmp_path):
    from dash import no_update

    jobs = bq.JobRegistry()
    app = _app(tmp_path, jobs)
    download = _callback(app, "bq-dl.data")
    assert download(1, None) is no_update
    archive = tmp_path / "r.zip"
    archive.write_bytes(b"PK")
    export_id = jobs.start("export", lambda progress: (tmp_path / "r" / "report.html", archive), background=False)
    result = _callback(app, "bq-progress.value")(1, {"id": export_id, "kind": "export"}, {}, "")[5]
    sent = download(1, result)
    assert sent["filename"] == "r.zip"
    open_drawer = _callback(app, "bq-drawer.opened")
    assert open_drawer(1) is True
    toggle = _callback(app, "bq-batch-columns.disabled")
    assert toggle("columns") is False and toggle("auto") is True


# ---------------------------------------------------------------------------- review fixes


def _call_many(fn, triggered: list[tuple[str, Any]], *args: Any):
    """Call a callback the way Dash does when several of its inputs changed in one update."""
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    inputs = [{"prop_id": prop_id, "value": value} for prop_id, value in triggered]
    token = context_value.set(AttributeDict(triggered_inputs=inputs))
    try:
        return fn(*args)
    finally:
        context_value.reset(token)


@needs_dash
def test_opening_a_saved_workspace_selects_its_chain_even_as_the_projects_change(tmp_path):
    # Opening a workspace writes the projects AND its chain in one update, and the renderer lists
    # bq-projects.value first, so triggered_id named the projects and the saved chain was ignored.
    proj = make_project(tmp_path / "proj", tag="P")
    denoised = f"{CHAIN}_Denoised"
    table = proj / "features" / f"{CHAIN}_features.csv"
    (proj / "features" / f"{denoised}_features.csv").write_bytes(table.read_bytes())
    current = proj.resolve().as_posix()
    chains = _callback(_app(tmp_path), "bq-chain.data")
    data, value, _error = _call(chains, "bq-projects.value", [current], [current], None, None, [])
    assert value == CHAIN  # the non-denoised chain is the default
    _data, chosen, _error = _call_many(
        chains,
        [("bq-projects.value", [current]), ("bq-chain-pref.data", {"chain": denoised})],
        [current],
        {"chain": denoised},
        value,
        data,
    )
    assert chosen == denoised


def test_run_comparison_qc_keeps_same_named_scenes_of_two_projects_apart(tmp_path):
    # A and B were imaged on the same day on the same scope, so one batch holds both projects'
    # S0 and S1; the engine groups units by (batch, scene_key), which merged A's S0 with B's S0.
    a = make_project(tmp_path / "Proj_A", tag="A")
    b = make_project(tmp_path / "Proj_B", tag="B", seed=1)
    c = make_project(tmp_path / "Proj_C", tag="C", date="20251119", seed=2)
    env = bq.DrawerEnv(workspaces_root=tmp_path / "ws", cache_root=tmp_path / "cache")
    run = bq.run_comparison_qc(bq.settings_from_form(**_form(roots=[p.as_posix() for p in (a, b, c)])), env)
    assert run.batch.label == "Instrument + acquisition date"
    assert run.report.segmentation is not None
    assert run.report.segmentation.batch_units == {"Nikon1 | 2025-11-18": 4, "Nikon1 | 2025-11-19": 2}
    assert set(run.frame["scene_key"]) == {"S0", "S1"}  # the run's own table keeps the projects' keys


def test_write_correction_matches_control_rows_as_the_engine_does(finished_run):
    # The engine compares a control column as text (batch_labels == label); the drawer compared
    # the raw values, so a numeric column never equalled the label "1" and no control row was found.
    run = finished_run
    columns = ["gpu_int_mean_C0_nuclei", "gpu_int_std_C0_nuclei"]
    run.frame = run.frame.assign(is_control=(run.frame["object_id"] % 2).astype("int64"))
    rec = _correct_rec(columns, method="control_robust_z")
    rec = replace(rec, params={**rec.params, "control_column": "is_control", "control_label": "1"})
    run.report = replace(_report(batches=tuple(run.frame["dataset_name"].unique())), recommendations=(rec,))
    table = pd.read_parquet(bq.write_correction(run, rec.id))
    medians = table[table["is_control"] == 1].groupby("dataset_name")["gpu_int_mean_C0_nuclei"].median()
    assert np.allclose(medians.to_numpy(), 0.0, atol=1e-9)  # each batch centred on its controls


def test_write_correction_corrects_the_rows_the_qc_compared(finished_run):
    # Rows without a batch and batches under the minimum are left out of the QC; correct() refuses
    # both, so "Write corrected table" failed on every such comparison.
    run = finished_run
    columns = ["gpu_int_mean_C0_nuclei", "gpu_int_std_C0_nuclei"]
    frame = run.frame.copy()
    frame["dataset_name"] = frame["dataset_name"].astype(object)
    frame.loc[frame.index[:5], "dataset_name"] = None
    frame.loc[frame.index[5:15], "dataset_name"] = "tiny"
    run.frame = frame
    report = _report(params={"batches_left_out": {"tiny": 10}})
    run.report = replace(report, recommendations=(_correct_rec(columns),))
    path = bq.write_correction(run, "correct:intensity:C0")
    table = pd.read_parquet(path)
    assert len(table) == len(frame) - 15
    assert "tiny" not in set(table["dataset_name"])
    provenance = json.loads((path.parent / "provenance.json").read_text(encoding="utf-8"))
    assert any("15 row(s)" in note for note in provenance["notes"])


def test_run_comparison_qc_names_a_biology_column_that_is_the_batch_column(laser_like):
    # The warning said the column "has no values", which was false: it is the batch column itself.
    tmp: Path = laser_like["tmp"]
    env = bq.DrawerEnv(workspaces_root=tmp / "ws", cache_root=tmp / "cache")
    settings = bq.settings_from_form(
        **_form(
            roots=laser_like["roots"],
            batch_mode="columns",
            batch_columns=["Metadata_AcquisitionDate"],
            biology=["Metadata_AcquisitionDate"],
        )
    )
    warnings = bq.run_comparison_qc(settings, env).warnings
    about = [w for w in warnings if "'Metadata_AcquisitionDate'" in w]
    assert about and all("is the batch column" in w and "no values" not in w for w in about)


def test_run_comparison_qc_applies_overrides_only_to_the_folder_they_were_saved_for(tmp_path):
    # dataset_id is the folder name, so an override saved for x/Proj_A applied to y/Proj_A too.
    saved = make_project(tmp_path / "x" / "Proj_A", tag="A")
    other = make_project(tmp_path / "y" / "Proj_A", tag="A2", seed=3)
    b = make_project(tmp_path / "Proj_B", tag="B", date="20251119", seed=1)
    workspace = ViewerWorkspace(name="ovr", projects=project_entries([saved, b], chain=CHAIN))
    workspace.with_override("Proj_A", "Metadata_Operator", "kim").save(tmp_path / "ws" / "ovr")
    env = bq.DrawerEnv(workspaces_root=tmp_path / "ws", cache_root=tmp_path / "cache")
    settings = bq.settings_from_form(**_form(roots=[other.as_posix(), b.as_posix()], workspace_name="ovr"))
    run = bq.run_comparison_qc(settings, env)
    assert "Metadata_Operator" not in run.frame.columns
    again = bq.settings_from_form(**_form(roots=[saved.as_posix(), b.as_posix()], workspace_name="ovr"))
    frame = bq.run_comparison_qc(again, env).frame
    assert set(frame.loc[frame["dataset_id"] == "Proj_A", "Metadata_Operator"]) == {"kim"}


@needs_dash
def test_saving_a_workspace_keeps_overrides_only_for_the_same_folders(tmp_path):
    saved = make_project(tmp_path / "x" / "Proj_A", tag="A")
    other = make_project(tmp_path / "y" / "Proj_A", tag="A2")
    workspace = ViewerWorkspace(name="pair", projects=project_entries([saved], chain=CHAIN))
    workspace.with_override("Proj_A", "Metadata_Operator", "kim").save(tmp_path / "ws" / "pair")
    save = _callback(_app(tmp_path), "bq-ws-select.data")
    roots = [other.resolve().as_posix()]
    _names, status = _call(save, "bq-ws-save.n_clicks", 1, False, 1, "pair", roots, CHAIN, "auto", [])
    assert status.startswith("Saved 1 project")
    assert ViewerWorkspace.load("pair", root=tmp_path / "ws").batch_overrides == []


@needs_dash
def test_saving_over_an_unreadable_workspace_says_so(tmp_path):
    # A workspace.json without a name raised KeyError out of the callback (an HTTP 500).
    proj = make_project(tmp_path / "proj", tag="P")
    (tmp_path / "ws" / "pair").mkdir(parents=True)
    (tmp_path / "ws" / "pair" / "workspace.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    save = _callback(_app(tmp_path), "bq-ws-select.data")
    roots = [proj.resolve().as_posix()]
    _names, status = _call(save, "bq-ws-save.n_clicks", 1, False, 1, "pair", roots, CHAIN, "auto", [])
    assert status.startswith("Not saved")


@needs_dash
def test_download_sends_only_a_zip_the_drawer_wrote(tmp_path):
    # bq-result lives in the browser; a path put there was sent back as a file, whatever it was.
    from dash import no_update

    download = _callback(_app(tmp_path), "bq-dl.data")
    secret = tmp_path / "secret.txt"
    secret.write_text("not a report", encoding="utf-8")
    assert download(1, {"zip": secret.as_posix()}) is no_update


@needs_dash
def test_add_accepts_a_home_relative_project_path(tmp_path, monkeypatch):
    # The folder was checked as typed ("~/proj" is not a directory) while _posix expands "~".
    home = tmp_path / "home"
    proj = make_project(home / "proj", tag="P")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    projects = _callback(_app(tmp_path), "bq-projects.data")
    out = _call(projects, "bq-add.n_clicks", 1, None, 1, None, "~/proj", [], [], [])
    assert out[3] is None and out[1] == [proj.resolve().as_posix()]


# ---------------------------------------------------------------------------- batch columns and batch mode


def test_available_metadata_columns_takes_column_names_suggestions_first():
    names = ["object_id", "Metadata_Compound", "Metadata_Plate", "Metadata__source_Metadata_Plate"]
    assert bq.available_metadata_columns(names) == [*bq.SUGGESTED_BATCH_COLUMNS, "Metadata_Compound"]


@dataclass
class _ColumnStore:
    """A store proxy whose columns change in place, as on a reload or a plate-map save."""

    columns: list = field(default_factory=list)

    def all_columns(self) -> list:
        return list(self.columns)


def test_batch_column_options_read_the_store_now_or_offer_the_suggestions():
    store = _ColumnStore(["scene_key", "Metadata_Treatment"])
    ctx = _Ctx(store=store)
    assert bq.batch_column_options(ctx) == [*bq.SUGGESTED_BATCH_COLUMNS, "Metadata_Treatment"]
    store.columns.append("Metadata_Compound")
    assert bq.batch_column_options(ctx)[-1] == "Metadata_Compound"
    assert bq.batch_column_options(_Ctx(store=_Store())) == list(bq.SUGGESTED_BATCH_COLUMNS)
    assert bq.batch_column_options(_Ctx()) == list(bq.SUGGESTED_BATCH_COLUMNS)


@pytest.mark.parametrize(
    ("mode", "columns", "expected"),
    [
        ("project", [], "project"),
        ("auto", [], "auto"),
        ("columns", ["Metadata_Plate"], "columns"),
        (None, ["Metadata_Plate"], "columns"),  # a file saved before batch_mode was recorded
        (None, [], "auto"),
        ("weird", [], "auto"),  # a hand-edited value the drawer has no option for
    ],
)
def test_saved_batch_mode_prefers_the_saved_mode_then_the_columns(tmp_path, mode, columns, expected):
    workspace = ViewerWorkspace(
        name="w", projects=project_entries([tmp_path / "a"]), batch_columns=columns, batch_mode=mode
    )
    assert bq.saved_batch_mode(workspace) == expected


@needs_dash
def test_opening_the_drawer_offers_the_stores_metadata_columns(tmp_path):
    import dash_mantine_components as dmc
    from dash import Dash

    proj = make_project(tmp_path / "proj", tag="P")
    store = _ColumnStore(["scene_key", "Metadata_Treatment"])
    ctx = _Ctx(store=store, cfg=_Cfg(str(proj)), batch_qc_workspaces_root=tmp_path / "ws")
    app = Dash(__name__)
    app.layout = dmc.MantineProvider(bq.components(ctx))
    bq.register(app, ctx)
    projects = _callback(app, "bq-projects.data")
    out = _call(projects, "bq-drawer.opened", True, True, None, None, "", [], [], [])
    assert out[9] == [*bq.SUGGESTED_BATCH_COLUMNS, "Metadata_Treatment"]
    store.columns.append("Metadata_Compound")  # a plate-map save rebuilt the store
    out = _call(projects, "bq-drawer.opened", True, True, None, None, "", [], [], [])
    assert out[9][-1] == "Metadata_Compound"


@needs_dash
def test_a_comparison_saved_as_one_project_one_batch_reopens_that_way(tmp_path):
    # Only batch_columns was saved, so "One project = one batch" came back as "auto".
    a, b = make_project(tmp_path / "a", tag="A"), make_project(tmp_path / "b", tag="B", seed=1)
    app = _app(tmp_path)
    save = _callback(app, "bq-ws-select.data")
    roots = [a.resolve().as_posix(), b.resolve().as_posix()]
    _names, status = _call(save, "bq-ws-save.n_clicks", 1, False, 1, "pair", roots, CHAIN, "project", [])
    assert status.startswith("Saved 2 project")
    out = _call(_callback(app, "bq-projects.data"), "bq-ws-select.value", "pair", None, None, "pair", "", [], [], [])
    assert out[6] == "project" and out[7] == []
    assert ViewerWorkspace.load("pair", root=tmp_path / "ws").batch_mode == "project"


# ---------------------------------------------------------------------------- W5 review fixes


def _twin_workspace(tmp_path: Path) -> tuple[Path, Path]:
    """Two folders named Proj_A saved as x (Proj_A, operator kim) then y (Proj_A_2, operator lee)."""
    x = make_project(tmp_path / "x" / "Proj_A", tag="A")
    y = make_project(tmp_path / "y" / "Proj_A", tag="A2", date="20251119", seed=3)
    workspace = ViewerWorkspace(name="twins", projects=project_entries([x, y], chain=CHAIN))
    workspace = workspace.with_override("Proj_A", "Metadata_Operator", "kim")
    workspace.with_override("Proj_A_2", "Metadata_Operator", "lee").save(tmp_path / "ws" / "twins")
    return x, y


def test_overrides_for_follows_each_folder_to_its_new_dataset_id(tmp_path):
    # Picked in the other order, x is now Proj_A_2 and y Proj_A: matching on the id dropped both.
    x, y = _twin_workspace(tmp_path)
    workspace = ViewerWorkspace.load("twins", root=tmp_path / "ws")
    entries = project_entries([y, x], chain=CHAIN)
    assert {e.dataset_id: e.root for e in entries} == {"Proj_A": y, "Proj_A_2": x}
    kept = bq._overrides_for(workspace, entries)
    assert sorted((o.dataset_id, o.value) for o in kept) == [("Proj_A", "lee"), ("Proj_A_2", "kim")]
    # A folder no longer compared keeps nothing; the other folder keeps its own override.
    only_y = bq._overrides_for(workspace, project_entries([y], chain=CHAIN))
    assert [(o.dataset_id, o.value) for o in only_y] == [("Proj_A", "lee")]


@needs_dash
def test_saving_twin_folders_in_the_other_order_keeps_both_overrides(tmp_path):
    x, y = _twin_workspace(tmp_path)
    save = _callback(_app(tmp_path), "bq-ws-select.data")
    roots = [y.resolve().as_posix(), x.resolve().as_posix()]
    _names, status = _call(save, "bq-ws-save.n_clicks", 1, False, 1, "twins", roots, CHAIN, "auto", [])
    assert status.startswith("Saved 2 project")
    saved = ViewerWorkspace.load("twins", root=tmp_path / "ws")
    root_of = {p.dataset_id: p.root.resolve() for p in saved.projects}
    by_root = {root_of[o.dataset_id]: o.value for o in saved.batch_overrides}
    assert by_root == {x.resolve(): "kim", y.resolve(): "lee"}


@needs_dash
def test_the_drawer_reads_a_saved_workspace_not_a_same_named_file_in_the_working_directory(tmp_path, monkeypatch):
    # load() prefers an explicit file that exists, so the saved name "plate.json" opened
    # ./plate.json (another comparison); re-saving that name read the folder as the file.
    a, b = make_project(tmp_path / "a", tag="A"), make_project(tmp_path / "b", tag="B", seed=1)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    other = ViewerWorkspace(name="other", projects=project_entries([b], chain=CHAIN))
    (cwd / "plate.json").write_text(json.dumps(other.to_dict()), encoding="utf-8")
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(bq, "discover_projects", lambda dirs: [])
    app = _app(tmp_path)
    save = _callback(app, "bq-ws-select.data")
    mine = [a.resolve().as_posix()]
    for _ in range(2):  # the second save reads the saved file for its overrides
        _names, status = _call(save, "bq-ws-save.n_clicks", 1, False, 1, "plate.json", mine, CHAIN, "auto", [])
        assert status.startswith("Saved 1 project"), status
    projects = _callback(app, "bq-projects.data")
    out = _call(projects, "bq-ws-select.value", "plate.json", None, None, "plate.json", "", [], [], [])
    assert out[1] == mine and out[4] == "plate.json"
    opened = _call(projects, "bq-drawer.opened", True, True, None, None, "", [], [], [])
    offered = {o["value"] for o in opened[0]}
    assert mine[0] in offered and b.resolve().as_posix() not in offered


def test_run_comparison_qc_applies_twin_folder_overrides_picked_in_the_other_order(tmp_path):
    x, y = _twin_workspace(tmp_path)
    env = bq.DrawerEnv(workspaces_root=tmp_path / "ws", cache_root=tmp_path / "cache")
    settings = bq.settings_from_form(**_form(roots=[y.as_posix(), x.as_posix()], workspace_name="twins"))
    frame = bq.run_comparison_qc(settings, env).frame
    # x is Proj_A_2 in this comparison and still carries the operator saved for x.
    assert set(frame.loc[frame["dataset_id"] == "Proj_A_2", "Metadata_Operator"]) == {"kim"}
    assert set(frame.loc[frame["dataset_id"] == "Proj_A", "Metadata_Operator"]) == {"lee"}


def _wait(jobs: bq.JobRegistry, job_id: str) -> dict[str, Any]:
    for _ in range(3000):
        snapshot = jobs.snapshot(job_id)
        if snapshot is not None and snapshot["status"] != "running":
            return snapshot
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish")


@needs_dash
def test_a_failed_rerun_keeps_the_shown_reports_export_and_download(tmp_path, finished_run):
    # Run A succeeded and was exported, run B failed: the page still shows A and the
    # registry still holds it, but Export and Download were both switched off.
    from dash import no_update

    jobs = bq.JobRegistry()
    app = _app(tmp_path, jobs)
    poll = _callback(app, "bq-progress.value")
    run_a = jobs.start("run", lambda progress: finished_run, background=False)
    shown = poll(1, {"id": run_a, "kind": "run"}, None, "")[5]

    def fail(progress: bq.Progress) -> bq.QCRun:
        raise ValueError("no features table")

    # B fails before A was exported: Export stays usable, Download has nothing to send.
    run_b = jobs.start("run", fail, background=False)
    out = poll(2, {"id": run_b, "kind": "run"}, shown, "")
    assert out[1].startswith("Failed after") and out[4] is no_update and out[5] is no_update
    assert (out[7], out[8]) == (False, True)

    archive = tmp_path / "r.zip"
    archive.write_bytes(b"PK")
    export_id = jobs.start("export", lambda progress: (tmp_path / "r" / "report.html", archive), background=False)
    exported = poll(3, {"id": export_id, "kind": "export"}, shown, "")[5]
    run_c = jobs.start("run", fail, background=False)
    out = poll(4, {"id": run_c, "kind": "run"}, exported, "")
    assert (out[7], out[8]) == (False, False)
    assert _callback(app, "bq-dl.data")(1, exported)["filename"] == "r.zip"
    start = _callback(app, "bq-job.data")
    form = [None, CHAIN, "auto", [], [], "", "", False, "", "", "", "w", str(tmp_path / "again"), exported]
    job, _interval, message = _call(start, "bq-export.n_clicks", 1, None, 1, [], *form)
    assert message == "" and job == {"id": job["id"], "kind": "export", "run_id": run_a}
    assert _wait(jobs, job["id"])["status"] == "done"

    # No usable earlier run (none yet, or it left memory): both stay off.
    assert poll(5, {"id": run_c, "kind": "run"}, None, "")[7:9] == (True, True)
    gone = {"run_id": "gone", "home": "", "zip": archive.as_posix()}
    assert poll(6, {"id": run_c, "kind": "run"}, gone, "")[7:9] == (True, True)
