"""The assistant's batch-QC tools: run batch QC over several projects, explain its recommendations, export it."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mcp")
pytest.importorskip("duckdb")
pytest.importorskip("sklearn")

from bfs2.analytics.batch_qc.engine import run_batch_qc  # noqa: E402
from bfs2.analytics.batch_qc.types import Recommendation  # noqa: E402
from bfs2.config.params_io import ensure_default_params  # noqa: E402
from bfs2.ui.assistant import batch_tools as bt  # noqa: E402
from bfs2.ui.assistant.batch_tools import BatchProject, BatchTools  # noqa: E402
from bfs2.ui.assistant.session import AssistantSession  # noqa: E402
from bfs2.ui.assistant.tools import AssistantTools  # noqa: E402

pytestmark = pytest.mark.unit

CHAIN = "BROffsetCorrected_Crop"
STEM = "3500000001_20251118_Nikon1"
#: Wells per synthetic project; C10 is imaged in both projects (the bridge).
WELLS = {0: ["B10", "C10"], 1: ["C10", "D10"]}


# ---------------------------------------------------------------- synthetic projects
def _features(index: int, gain: float, cells: int = 160, seed: int = 0) -> pd.DataFrame:
    """One project's features: channel C0 intensity scaled by ``gain``, C1 and morphology untouched."""
    rng = np.random.default_rng(seed + index)
    frames = []
    for scene, well in enumerate(WELLS[index]):
        well_effect = {"B10": -0.1, "C10": 0.0, "D10": 0.1}[well]
        frames.append(
            pd.DataFrame(
                {
                    "scene_id": f"{STEM}_{index}_S{scene}",
                    "timepoint": 1,
                    "object_id": np.arange(1, cells + 1),
                    f"gpu_int_mean_C0_nuclei_{CHAIN}": gain * (100 + 10 * (well_effect + rng.standard_normal(cells))),
                    f"gpu_int_std_C0_nuclei_{CHAIN}": gain * (20 + 2 * (well_effect + rng.standard_normal(cells))),
                    f"gpu_int_mean_C1_nuclei_{CHAIN}": 100 + 10 * (well_effect + rng.standard_normal(cells)),
                    f"gpu_volume_um3_C0_nuclei_{CHAIN}": 800 + 80 * (well_effect + rng.standard_normal(cells)),
                    "cp_Solidity_C0_nuclei": 0.9 + 0.01 * rng.standard_normal(cells),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def make_project(root: Path, index: int, gain: float) -> Path:
    """A project folder BFS2 reads: a chain-named features table, a file list with wells, a params CSV."""
    (root / "features").mkdir(parents=True)
    _features(index, gain).to_csv(root / "features" / f"{CHAIN}_features.csv", index=False)
    (root / "paths_csv").mkdir()
    rows = [
        {
            "path": f"D:/raw/{STEM}_{index}.nd2",
            "br_path": "",
            "scene_index": scene,
            "valid": True,
            "selected": True,
            "scenes": f"Scene_{scene} (X={scene}, Y=0) [{well}]",
        }
        for scene, well in enumerate(WELLS[index])
    ]
    pd.DataFrame(rows).to_csv(root / "paths_csv" / "file_list_1.csv", index=False)
    ensure_default_params(root / "configs" / "processing_parameters.csv")
    return root


@pytest.fixture(scope="module")
def projects(tmp_path_factory) -> list[Path]:
    base = tmp_path_factory.mktemp("batch_projects")
    return [make_project(base / "proj_low", 0, 1.0), make_project(base / "proj_high", 1, 4.0)]


def _tools(root: Path, text: str = "Compare my projects") -> tuple[AssistantTools, AssistantSession]:
    session = AssistantSession(root, root / "configs" / "processing_parameters.csv")
    request = session.submit_request(text, model=None, effort=None)
    return AssistantTools(session, request_id=lambda: request["id"]), session


@pytest.fixture(scope="module")
def ran(projects, tmp_path_factory):
    """One real batch QC over the two projects, run from the first; (tools, result)."""
    tools, _ = _tools(projects[0])
    result = tools.bfs_batch_effect_report(
        projects=[
            BatchProject(path=str(projects[0]), label="low", facts={"Ch0_LaserPower": "3.15%"}),
            BatchProject(path=str(projects[1]), label="high", facts={"Ch0_LaserPower": "25%"}),
        ]
    )
    assert result["ok"], result
    return tools, result


# ---------------------------------------------------------------- engine report for the pure helpers
def _frame(gain: float = 3.0, seed: int = 1) -> pd.DataFrame:
    frames = []
    for index, factor in ((0, 1.0), (1, gain)):
        part = _features(index, factor, seed=seed)
        part.columns = [c.removesuffix(f"_{CHAIN}") for c in part.columns]
        part["dataset_id"] = f"P{index}"
        part["scene_key"] = part["scene_id"].str.extract(r"(S\d+)$")[0]
        part["Metadata_Well"] = part["scene_key"].map({f"S{i}": w for i, w in enumerate(WELLS[index])})
        part["Metadata_Ch0_LaserPower"] = str(factor)
        part["Metadata_Ch0_Name"] = "488"
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def engine_report():
    frame = _frame()
    report = run_batch_qc(frame, batch_column="dataset_id", biology_columns=())
    context = {
        "projects": [
            {"label": "P0", "root": "/x/P0", "objects": 320},
            {"label": "P1", "root": "/x/P1", "objects": 320},
        ],
        "batch_by": "project",
        "chain": {"name": CHAIN, "why": "test"},
        "design": bt.design_summary(frame, report, biology_checked=()),
        "processing": None,
        "columns_not_shared": {"count": 0, "examples": []},
        "seconds": 1.0,
        "inputs": [],
    }
    return frame, report, context


# ---------------------------------------------------------------- small helpers
def test_sig_rounds_floats_to_four_significant_digits_and_leaves_the_rest():
    assert bt.sig(0.123456) == 0.1235
    assert bt.sig(12345.67) == 12350.0
    assert bt.sig(float("nan")) is None and bt.sig(float("inf")) is None
    assert bt.sig(3) == 3 and bt.sig(True) is True and bt.sig("x") == "x" and bt.sig(None) is None


def test_fact_columns_prefixes_metadata_and_reads_a_percentage_as_a_number():
    assert bt.fact_columns({"Ch0_LaserPower": "3.15 %", "Metadata_Instrument": "Nikon1"}) == {
        "Metadata_Ch0_LaserPower": "3.15",
        "Metadata_Instrument": "Nikon1",
    }
    with pytest.raises(ValueError, match="column name"):
        bt.fact_columns({"laser 488": "3"})


def _chains(tmp_path: Path, name: str, chains: list[str]) -> Path:
    root = tmp_path / name
    (root / "features").mkdir(parents=True)
    for chain in chains:
        (root / "features" / f"{chain}_features.csv").write_text("scene_id\n", encoding="utf-8")
    return root


def test_choose_chain_prefers_the_least_processed_non_denoised_chain_every_project_has(tmp_path):
    full = ["BROffsetCorrected_Crop", "BROffsetCorrected_AttenuationCorrected_Crop", "BROffsetCorrected_Denoised_Crop"]
    a, b = _chains(tmp_path, "a", full), _chains(tmp_path, "b", full)
    chain, why = bt.choose_chain([a, b])
    assert chain == "BROffsetCorrected_Crop"
    assert "not denoised" in why and "BROffsetCorrected_AttenuationCorrected_Crop" in why
    c = _chains(tmp_path, "c", ["BROffsetCorrected_Denoised_Crop"])
    chain, why = bt.choose_chain([a, c])
    assert chain == "BROffsetCorrected_Denoised_Crop" and "denoised" in why


def test_choose_chain_refuses_what_it_cannot_compare(tmp_path):
    a = _chains(tmp_path, "a", ["BROffsetCorrected_Crop"])
    b = _chains(tmp_path, "b", ["Raw_Crop"])
    with pytest.raises(ValueError, match="No preprocessing chain"):
        bt.choose_chain([a, b])
    with pytest.raises(ValueError, match="has no features table in"):
        bt.choose_chain([a, b], "Raw_Crop")
    assert bt.choose_chain([a], "BROffsetCorrected_Crop") == ("BROffsetCorrected_Crop", "the chain asked for")
    unnamed = tmp_path / "unnamed"
    (unnamed / "features").mkdir(parents=True)
    assert bt.choose_chain([unnamed])[0] is None
    with pytest.raises(ValueError, match="some do not"):
        bt.choose_chain([a, unnamed])


def test_resolve_batch_column_accepts_project_a_column_or_a_fact_name():
    columns = ["dataset_id", "Metadata_Instrument", "Metadata__source_Instrument", "gpu_x"]
    assert bt.resolve_batch_column("project", columns) == "dataset_id"
    assert bt.resolve_batch_column("instrument", columns) == "Metadata_Instrument"
    assert bt.resolve_batch_column("Metadata_Instrument", columns) == "Metadata_Instrument"
    with pytest.raises(ValueError, match="Batch facts available: Instrument") as info:
        bt.resolve_batch_column("date", columns)
    assert "_source" not in str(info.value)


def test_pick_biology_keeps_columns_with_values_in_two_batches():
    frame = pd.DataFrame({"b": ["x", "x", "y", "y"], "predicted_class": ["a", "b", None, None], "t": ["k"] * 4})
    assert bt.pick_biology(frame, "b", None) == []
    frame.loc[2, "predicted_class"] = "a"
    assert bt.pick_biology(frame, "b", None) == ["predicted_class"]
    assert bt.pick_biology(frame, "b", []) == []
    assert bt.pick_biology(frame, "b", ["t"]) == ["t"]
    with pytest.raises(ValueError, match="not in the table"):
        bt.pick_biology(frame, "b", ["treatment"])


def test_add_control_wells_marks_the_wells_and_refuses_wells_that_are_not_there():
    frame = pd.DataFrame({"Metadata_Well": ["C10", "C1", None, "B10"]})
    assert bt.add_control_wells(frame, ["c10", "C01"]) == ("control_well", "control")
    assert frame["control_well"].tolist() == ["control", "control", "other", "other"]
    with pytest.raises(ValueError, match="Wells present"):
        bt.add_control_wells(frame, ["H12"])
    with pytest.raises(ValueError, match="record none"):
        bt.add_control_wells(pd.DataFrame({"x": [1]}), ["C10"])


def test_named_in_message_matches_the_whole_path_only():
    text = r"Please export it to D:\Reports\laser_qc, thanks"
    assert bt.named_in_message("D:/reports/laser_qc", text)
    assert bt.named_in_message(r"d:\Reports\laser_qc\\", text)
    assert not bt.named_in_message("D:/Reports/laser", text)
    assert not bt.named_in_message("laser_qc", text)  # a bare name is not a folder the user named
    assert not bt.named_in_message("D:/Reports/laser_qc", "")


def test_named_in_message_needs_the_path_to_start_and_end_where_the_users_does():
    # A relative folder resolves under the project, not under the /mnt/... the user named.
    assert not bt.named_in_message("shared/reports", "Write to /mnt/shared/reports")
    assert not bt.named_in_message("shared/reports", r"Write to \\server\shared\reports please")
    assert not bt.named_in_message("/reports/qc", "Write to ~/reports/qc")
    # The parent of the folder the user named is another folder.
    assert not bt.named_in_message("/data/reports", "Write to /data/reports/qc")
    assert bt.named_in_message("shared/reports", "Write to shared/reports")
    assert bt.named_in_message("/data/reports", 'Write to "/data/reports/" now')
    assert bt.named_in_message("/data/reports", "Use (/data/reports) or `/data/reports`")


def test_inside_features_folder_covers_the_projects_and_any_bfs_project(tmp_path):
    project = tmp_path / "p"
    (project / "configs").mkdir(parents=True)
    other = tmp_path / "other"
    (other / "configs").mkdir(parents=True)
    assert bt.inside_features_folder(project / "features" / "qc", [project])
    assert bt.inside_features_folder(project / "features", [project])
    assert bt.inside_features_folder(other / "features" / "x", [project])
    assert not bt.inside_features_folder(project / "qc_reports" / "features_of_interest", [project])
    assert not bt.inside_features_folder(tmp_path / "features", [project])  # not a project's folder


def test_export_target_uses_a_new_or_empty_folder_and_never_a_full_one(tmp_path):
    now = datetime(2026, 11, 12, 9, 30, 5)
    assert bt.export_target(None, tmp_path, now=now) == tmp_path / "qc_reports" / "batch_qc_20261112_093005"
    assert bt.export_target(str(tmp_path / "new"), tmp_path, now=now) == tmp_path / "new"
    (tmp_path / "empty").mkdir()
    assert bt.export_target(str(tmp_path / "empty"), tmp_path, now=now) == tmp_path / "empty"
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "a.txt").write_text("x", encoding="utf-8")
    assert bt.export_target(str(tmp_path / "full"), tmp_path, now=now) == tmp_path / "full" / "batch_qc_20261112_093005"
    assert bt.export_target("rel", tmp_path, now=now) == tmp_path / "rel"
    with pytest.raises(ValueError, match="is a file"):
        bt.export_target(str(tmp_path / "full" / "a.txt"), tmp_path, now=now)


def test_command_available_follows_the_console_wrappers():
    assert bt.command_available('bfs batch "<project>/configs/processing_parameters.csv"')
    assert not bt.command_available("bfs not_a_command --x 1")
    assert not bt.command_available("python -m bfs2")
    assert not bt.command_available(None)


def _diff() -> dict:
    def difference(key, category, values, *, material=True, unverified=(), only_unverified=False):
        return {
            "key": key,
            "category": category,
            "values": values,
            "material": material,
            "unverified": list(unverified),
            "only_unverified": only_unverified,
        }

    return {
        "projects": [{"label": "L3"}, {"label": "L6"}, {"label": "L25"}],
        "n_settings_compared": 600,
        "chain_mismatch": False,
        "findings": ["first finding", "second", "third", "fourth"],
        "differences": [
            difference(
                "const_ch1_out_min", "masks", ["0.055", "0.055", "0.0"], unverified=["L25"], only_unverified=True
            ),
            difference("seg_x", "masks", ["1", "2", "2"]),
            difference("blackref_channels", "intensities", ["0,1", "0,1", "all"]),
            difference("debug_mode", "cosmetic", ["true", "false", "false"], material=False),
        ],
    }


def test_differing_settings_lists_intensity_first_with_values_grouped_by_project():
    lines = bt.differing_settings(_diff())
    assert lines == [
        "blackref_channels [intensities]: 0,1 (L3, L6); all (L25)",
        "seg_x [masks]: 1 (L3); 2 (L6, L25)",
        "const_ch1_out_min [masks]: 0.055 (L3, L6); 0.0 (L25) [unverified in L25]",
    ]
    assert bt.differing_settings(_diff(), limit=1) == lines[:1]


def test_processing_summary_counts_material_differences_and_caps_findings():
    summary = bt.processing_summary(_diff())
    assert summary["differ_in_measurements"] == 3
    assert summary["by_category"] == {"intensities": 1, "acquisition": 0, "features": 0, "masks": 2}
    assert summary["findings"] == ["first finding", "second", "third"]
    assert summary["more_settings"] == 0 and len(summary["differing_settings"]) == 3


# ---------------------------------------------------------------- summaries of a real engine report
def test_group_summaries_name_the_channel_the_setting_and_the_attribution(engine_report):
    _, report, _ = engine_report
    groups = {g["group"]: g for g in bt.group_summaries(report)}
    c0 = groups["intensity:C0"]
    assert c0["grade"] in ("moderate", "severe") and c0["attribution"] == "technical-confirmed"
    assert c0["summary"].startswith("Channel C0 (488) intensity:")
    assert "caused by imaging" in c0["summary"] and "LaserPower 1.0 (P0), 3.0 (P1)" in c0["summary"]
    assert len(c0["top_features"]) == 2 and set(c0["top_features"][0]["median_by_batch"]) == {"P0", "P1"}
    assert groups["morphology"]["grade"] == "none"
    assert "no batch effect" in groups["morphology"]["summary"] and "top_features" not in groups["morphology"]
    assert list(groups)[0] == "intensity:C0", "worst group first"


def test_design_summary_names_the_shared_well_and_the_well_confounding(engine_report):
    _, _, context = engine_report
    design = context["design"]
    assert design["shared_units"] == ["well C10 (P0, P1)"]
    assert design["wells"]["total"] == 3 and design["wells"]["in_one_batch_only"] == 2
    assert design["wells"]["cramers_v_batch_vs_well"] > 0.5
    assert "batch goes with plate position" in design["correction_caveat"]
    assert "No controls were named" in design["correction_caveat"]
    assert "was not checked" in design["summary"] and design["summary"].startswith("1 shared unit(s)")


def test_design_summary_with_controls_and_without_a_shared_well():
    frame = _frame()
    frame.loc[frame["dataset_id"] == "P1", "Metadata_Well"] = "D10"
    frame["control_well"] = np.where(frame["Metadata_Well"] == "B10", "control", "other")
    report = run_batch_qc(
        frame, batch_column="dataset_id", biology_columns=(), control=("control_well", "control"), evaluate=False
    )
    design = bt.design_summary(frame, report, biology_checked=())
    assert design["shared_units"] == [] and design["summary"].startswith("No well or control was imaged")
    assert design["controls"] == {"column": "control_well", "label": "control", "batches_without": ["P1"]}
    assert "missing in P1" in design["correction_caveat"]


def test_design_summary_names_the_plate_of_each_shared_well():
    # Two re-imaged plates, both with a C10: two bridges, which must not both read "well C10".
    frame = pd.concat([_frame().assign(Metadata_Plate=plate) for plate in ("PA", "PB")], ignore_index=True)
    report = run_batch_qc(frame, batch_column="dataset_id", biology_columns=(), evaluate=False)
    design = bt.design_summary(frame, report, biology_checked=())
    assert design["shared_units"] == ["well PA C10 (P0, P1)", "well PB C10 (P0, P1)"]


def test_design_summary_counts_each_plates_wells_apart():
    # Batch = plate: each physical well is in one batch only, though the well labels repeat on both plates.
    rows = [
        {"batch": plate, "Metadata_Plate": plate, "Metadata_Well": well, "gpu_int_mean_C0_nuclei": 100.0 + i}
        for plate in ("P1", "P2")
        for well in ("A01", "A02", "A03")
        for i in range(150)
    ]
    frame = pd.DataFrame(rows)
    report = run_batch_qc(frame, batch_column="batch", biology_columns=(), evaluate=False)
    design = bt.design_summary(frame, report, biology_checked=())
    assert design["wells"] == {"total": 6, "in_one_batch_only": 6, "cramers_v_batch_vs_well": 1.0}
    assert "6 of 6 wells were imaged in one batch only" in design["correction_caveat"]
    assert "batch goes with plate position" in design["correction_caveat"]


def test_design_summary_leaves_out_a_well_whose_plate_is_missing():
    # Two unlabelled plates, each imaged in its own batch: their A01s are two wells, not one shared well.
    rows = [
        {"batch": plate, "Metadata_Plate": label, "Metadata_Well": well, "gpu_int_mean_C0_nuclei": 100.0 + i}
        for plate in ("P1", "P2")
        for label, well in ((plate, "A02"), (plate, "A03"), (None, "A01"))
        for i in range(150)
    ]
    frame = pd.DataFrame(rows)
    report = run_batch_qc(frame, batch_column="batch", biology_columns=(), evaluate=False)
    design = bt.design_summary(frame, report, biology_checked=())
    assert design["wells"] == {"total": 4, "in_one_batch_only": 4, "cramers_v_batch_vs_well": 1.0}
    assert "4 of 4 wells were imaged in one batch only" in design["correction_caveat"]


def test_batch_and_well_keys_a_well_by_its_plate():
    frame = pd.DataFrame(
        {"b": ["x", "y", None], "metadata_plate": ["P1", None, "P2"], "Metadata_Well": ["A01", "A01", None]}
    )
    keyed = bt._batch_and_well(frame, "b")
    assert list(keyed.columns) == ["b", "Metadata_Well"]
    # A well with no plate is no known physical well: two plates' unlabelled A01 must not become one.
    assert keyed["b"].iloc[:2].tolist() == ["x", "y"]
    assert keyed["Metadata_Well"].iloc[0] == "P1 A01" and pd.isna(keyed["Metadata_Well"].iloc[1])
    assert keyed.iloc[2].isna().all()
    plain = bt._batch_and_well(frame.drop(columns="metadata_plate"), "b")
    assert plain["Metadata_Well"].iloc[:2].tolist() == ["A01", "A01"] and pd.isna(plain["Metadata_Well"].iloc[2])


def test_summarize_is_compact_and_carries_the_cut_offs(engine_report):
    _, report, context = engine_report
    result = bt.summarize("bqc_20261112_093005_abcd", report, context)
    assert result["ok"] and result["report_id"] == "bqc_20261112_093005_abcd"
    assert result["projects"] == [
        {"label": "P0", "folder": "P0", "objects": 320},
        {"label": "P1", "folder": "P1", "objects": 320},
    ]
    assert result["headline"].startswith(f"Overall {report.overall_grade}")
    assert "0.01/0.06/0.14" in result["cut_offs"] and result["channels"] == {"C0": "488"}
    assert "correction_caveat" not in result["design"] and "processing" not in result
    assert [r["rank"] for r in result["recommendations"]] == list(range(1, len(result["recommendations"]) + 1))
    assert len(json.dumps(result)) < 6000


def test_explain_gives_the_transform_its_measured_effect_and_the_confounding_risk(engine_report):
    _, report, context = engine_report
    rec = next(r for r in report.recommendations if r.action_kind == "correct")
    item = bt.explain(rec, 1, report, context)
    assert item["transform"]["method"] == rec.method and item["transform"]["group"] == "intensity:C0"
    assert item["transform"]["computes"] == bt._METHODS[rec.method][0]
    effect = item["expected_effect"]
    assert effect["residual"]["metric"] == "bridge eps2"
    assert effect["residual"]["after"] < effect["residual"]["before"]
    assert item["risks"][0].startswith(rec.method) and "batch goes with plate position" in item["risks"][1]
    assert (item["apply"]["command"] is None) == (not bt.command_available(rec.cli))


@pytest.mark.parametrize(
    ("shell", "cli", "named"),
    [
        ("powershell", "bfs batch_correct 'P/a$1' --method robust_z --group g --batch_column b", "PowerShell"),
        ("powershell", "bfs batch_correct P/a --method robust_z --group g --batch_column b", "PowerShell or cmd"),
        ("posix", "bfs batch_correct 'P/a$1' --method robust_z --group g --batch_column b", None),
    ],
)
def test_apply_names_the_shell_a_command_is_quoted_for(monkeypatch, shell, cli, named):
    """The assistant hands the command on with the shell it is for, as every other place that prints one."""
    from bfs2.analytics.batch_qc import recommend as recommend_module

    monkeypatch.setattr(recommend_module, "COMMAND_SHELL", shell)
    for kind in ("correct", "reprocess"):
        rec = Recommendation(id="x", title="t", plain_text="p", action_kind=kind, method="robust_z", cli=cli)
        apply = bt._apply(rec, {})
        assert apply["command"] == cli and apply.get("command_shell") == named, kind


def test_measured_effect_is_none_for_a_recommendation_nothing_measured():
    rec = Recommendation(id="correct:x", title="t", plain_text="p", action_kind="correct", method="robust_z")
    assert bt.measured_effect(rec, (0.01, 0.06, 0.14)) is None


def test_explain_a_reprocess_recommendation_lists_the_differing_settings(engine_report):
    _, report, context = engine_report
    rec = Recommendation(id="processing:differs", title="t", plain_text="p", action_kind="reprocess")
    item = bt.explain(rec, 1, report, {**context, "processing": _diff()})
    assert item["apply"]["differing_settings"][0].startswith("blackref_channels")
    assert "transform" not in item
    design = bt.explain(
        Recommendation(id="design:x", title="t", plain_text="p", action_kind="design"), 2, report, context
    )
    assert "plate layout" in design["apply"]["how"]


# ---------------------------------------------------------------- storage
def test_save_and_load_round_trip_prune_and_refuse_bad_ids(engine_report, tmp_path, monkeypatch):
    _, report, context = engine_report
    monkeypatch.setattr(bt, "KEEP_REPORTS", 2)
    ids = [bt.save_report(report, context, tmp_path, now=datetime(2026, 11, 12, 9, 0, s)) for s in range(3)]
    assert bt.saved_report_ids(tmp_path) == ids[1:], "the oldest report is pruned"
    rid, loaded, ctx = bt.load_saved(tmp_path, None)
    assert rid == ids[2] and loaded.to_dict() == report.to_dict() and ctx["chain"]["name"] == CHAIN
    assert bt.load_saved(tmp_path, ids[1])[0] == ids[1]
    with pytest.raises(ValueError, match="not a report_id"):
        bt.load_saved(tmp_path, "../../etc")
    with pytest.raises(FileNotFoundError, match="Kept reports"):
        bt.load_saved(tmp_path, ids[0])
    with pytest.raises(FileNotFoundError, match="No batch QC report yet"):
        bt.load_saved(tmp_path / "none", None)


# ---------------------------------------------------------------- the tools
def test_batch_tools_names_its_tools_with_short_descriptions():
    assert BatchTools.TOOL_NAMES == ("bfs_batch_effect_report", "bfs_recommend_normalization", "bfs_export_qc_report")
    for name in BatchTools.TOOL_NAMES:
        doc = getattr(BatchTools, name).__doc__
        assert doc and len(doc) <= 900, f"{name}: {len(doc or '')} characters"


def test_batch_effect_report_over_two_projects_finds_the_laser_shift(ran, projects):
    tools, result = ran
    groups = {g["group"]: g for g in result["groups"]}
    assert groups["intensity:C0"]["attribution"] == "technical-confirmed"
    assert groups["intensity:C0"]["grade"] in ("moderate", "severe")
    assert "LaserPower 3.15 (low), 25 (high)" in groups["intensity:C0"]["summary"]
    assert groups["morphology"]["grade"] == "none"
    assert result["chain"]["name"] == CHAIN and result["batch_column"] == "dataset_id"
    assert [p["label"] for p in result["projects"]] == ["low", "high"]
    assert result["design"]["shared_units"] == ["well 3500000001 C10 (low, high)"]  # plate, then well
    assert result["processing"]["settings_compared"] > 0
    assert len(json.dumps(result)) < 8000
    saved = tools.session.state_dir / "reports" / result["report_id"]
    assert (saved / "report.json").is_file() and (saved / "context.json").is_file()
    for project in projects:
        assert [p.name for p in (project / "features").iterdir()] == [f"{CHAIN}_features.csv"], "features/ untouched"


def test_batch_effect_report_runs_through_the_mcp_server(projects):
    from bfs2.ui.assistant.server import create_server

    tools, _ = _tools(projects[1])
    server = create_server(tools)
    args = {"projects": [{"path": str(projects[0]), "facts": {"Instrument": "Nikon1"}}], "max_cells_per_batch": 300}
    called = asyncio.run(server.call_tool("bfs_batch_effect_report", args))
    block = called[0][0] if isinstance(called, tuple) else called.content[0]
    result = json.loads(block.text)
    assert result["ok"], result
    assert [p["folder"] for p in result["projects"]] == ["proj_high", "proj_low"], "this project first"


def test_batch_effect_report_by_a_batch_fact_spanning_projects(projects):
    tools, _ = _tools(projects[0])
    result = tools.bfs_batch_effect_report(
        projects=[BatchProject(path=str(projects[1]), facts={"Scope": "B"})], batch_by="scope"
    )
    assert not result["ok"] and "two batches" in result["error"], "this project has no Scope value"
    result = tools.bfs_batch_effect_report(
        projects=[
            BatchProject(path=str(projects[0]), facts={"Scope": "A"}),
            BatchProject(path=str(projects[1]), facts={"Scope": "B"}),
        ],
        batch_by="Scope",
        control_wells=["C10"],
    )
    assert result["ok"], result
    assert result["batch_column"] == "Metadata_Scope"
    assert result["design"]["controls"]["column"] == "control_well"
    assert result["design"]["shared_units"] == ["well 3500000001 C10 (A, B)", "control cells of control_well (A, B)"]
    by_column = tools.bfs_batch_effect_report(
        projects=[BatchProject(path=str(projects[1]))], control_column="Metadata_Well", control_label="C10"
    )
    assert by_column["ok"] and by_column["design"]["controls"] == {
        "column": "Metadata_Well",
        "label": "C10",
        "batches_without": [],
    }
    unknown = tools.bfs_batch_effect_report(
        projects=[BatchProject(path=str(projects[1]))], control_column="treatment", control_label="DMSO"
    )
    assert not unknown["ok"] and "Metadata_Well" in unknown["error"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "needs two or more projects"),
        ({"projects": [BatchProject(path="relative/p")]}, "not a full path"),
        ({"control_column": "Metadata_Well"}, "together"),
        ({"control_wells": ["C10"], "control_column": "a", "control_label": "b"}, "not both"),
        ({"batch_by": "project", "include_current": False}, "No project"),
    ],
)
def test_batch_effect_report_refuses_bad_requests_with_a_reason(projects, kwargs, message):
    tools, _ = _tools(projects[0])
    result = tools.bfs_batch_effect_report(**kwargs)
    assert not result["ok"] and message in result["error"]


def test_batch_effect_report_refuses_a_project_listed_twice_or_missing(projects, tmp_path):
    tools, _ = _tools(projects[0])
    twice = tools.bfs_batch_effect_report(projects=[BatchProject(path=str(projects[0]))])
    assert not twice["ok"] and "needs two or more" in twice["error"]
    dup = tools.bfs_batch_effect_report(
        projects=[BatchProject(path=str(projects[1])), BatchProject(path=str(projects[1]))]
    )
    assert not dup["ok"] and "listed twice" in dup["error"]
    gone = tools.bfs_batch_effect_report(projects=[BatchProject(path=str(tmp_path / "gone"))])
    assert not gone["ok"] and "do not exist" in gone["error"]


def test_recommend_normalization_explains_and_filters(ran):
    tools, result = ran
    explained = tools.bfs_recommend_normalization(result["report_id"], kind="correct")
    assert explained["ok"] and explained["recommendations"]
    item = explained["recommendations"][0]
    assert item["kind"] == "correct" and item["transform"]["group"] == "intensity:C0"
    assert item["expected_effect"]["residual"]["before"] is not None
    one = tools.bfs_recommend_normalization(top=1)
    newest = bt.saved_report_ids(tools.session.state_dir)[-1]
    assert one["report_id"] == newest, "default: the newest report"
    # Other tests in this module save reports into the same project, so the newest is not always ``ran``'s.
    _, newest_report, _ = bt.load_saved(tools.session.state_dir, newest)
    assert len(one["recommendations"]) == 1 and one["total"] == len(newest_report.recommendations)
    assert one["not_shown"]
    unknown = tools.bfs_recommend_normalization("bqc_20000101_000000_abcd")
    assert not unknown["ok"] and "Kept reports" in unknown["error"]


def test_export_needs_approval_unless_the_user_named_the_folder(ran, tmp_path):
    tools, result = ran
    target = tmp_path / "qc_out"
    pending = tools.bfs_export_qc_report(result["report_id"], folder=str(target))
    assert pending["status"] == "needs_approval" and pending["would_write"] == str(target)
    assert not target.exists(), "nothing written before the user agrees"
    written = tools.bfs_export_qc_report(result["report_id"], folder=str(target), confirm_write=True)
    assert written["ok"] and written["status"] == "written"
    assert Path(written["files"]["html"]).is_file() and Path(written["files"]["per_feature"]).is_file()
    assert all(Path(p).parent == target for p in written["files"].values())
    html = Path(written["files"]["html"]).read_text(encoding="utf-8")
    assert "PCA of the pooled robust z-scores" in html, "the cell sample is still in memory"
    again = tools.bfs_export_qc_report(result["report_id"], folder=str(target), formats=["md"], confirm_write=True)
    assert Path(again["folder"]).parent == target, "a full folder gets a new folder inside it"
    assert set(again["files"]) == {"recommendations"}


def test_export_writes_at_once_to_a_folder_named_in_the_users_message(projects, ran, tmp_path):
    _, result = ran
    target = tmp_path / "named" / "report"
    tools, _ = _tools(projects[0], f"Export the batch QC report to {target}")
    written = tools.bfs_export_qc_report(result["report_id"], folder=str(target))
    assert written["status"] == "written" and (target / "report.html").is_file()
    assert "note" in written, "a new tools instance has no cell sample for the PCA views"


def test_export_leaves_out_a_command_that_cannot_run_as_printed(projects, tmp_path):
    """Controls marked from wells named in the conversation: the exported report gives the reason, not the command."""
    tools, _ = _tools(projects[0])
    result = tools.bfs_batch_effect_report(
        projects=[
            BatchProject(path=str(projects[0]), facts={"Scope": "A"}),
            BatchProject(path=str(projects[1]), facts={"Scope": "B"}),
        ],
        batch_by="Scope",
        control_wells=["C10"],
    )
    assert result["ok"], result
    _, report, _ = bt.load_saved(tools.session.state_dir, result["report_id"])
    assert any("--control_column control_well" in (r.cli or "") for r in report.recommendations), "precondition"
    written = tools.bfs_export_qc_report(
        result["report_id"], folder=str(tmp_path / "out"), formats=["md", "json"], confirm_write=True
    )
    for path in written["files"].values():
        text = Path(path).read_text(encoding="utf-8")
        assert "--control_column control_well" not in text, path
    md = Path(written["files"]["recommendations"]).read_text(encoding="utf-8")
    assert "a control_well column the projects' tables do not have" in md


def test_export_refuses_a_features_folder_and_a_bad_format(ran, projects):
    tools, result = ran
    refused = tools.bfs_export_qc_report(
        result["report_id"], folder=str(projects[1] / "features" / "qc"), confirm_write=True
    )
    assert not refused["ok"] and "features folder" in refused["error"]
    assert not (projects[1] / "features" / "qc").exists()
    bad = tools.bfs_export_qc_report(result["report_id"], formats=["pdf"], confirm_write=True)
    assert not bad["ok"] and "formats" in bad["error"]


def test_load_batch_frame_reads_shared_columns_in_project_order_with_facts(projects):
    frame, info = bt.load_batch_frame(
        [(projects[1], "high", {"Ch0_LaserPower": "25"}), (projects[0], "low", {})],
        chain=CHAIN,
        batch_by="project",
        max_cells_per_batch=100,
    )
    assert list(dict.fromkeys(frame["dataset_id"])) == ["high", "low"]
    assert frame.groupby("dataset_id").size().to_dict() == {"high": 100, "low": 100}
    assert "gpu_int_mean_C0_nuclei" in frame.columns and "Metadata_Well" in frame.columns
    assert set(frame.loc[frame["dataset_id"] == "high", "Metadata_Ch0_LaserPower"]) == {"25"}
    assert frame.loc[frame["dataset_id"] == "low", "Metadata_Ch0_LaserPower"].isna().all()
    assert info["batch_column"] == "dataset_id" and info["projects"][0]["objects"] == 320
    assert info["columns_not_shared"]["count"] == 0


# ---------------------------------------------------------------- commands for a batch from stated facts
def test_project_batches_needs_one_value_per_project(tmp_path):
    frame = pd.DataFrame({"dataset_id": ["a", "a", "b", "b"], "Metadata_Scope": ["A", "A", "B", "B"]})
    roots = {"a": tmp_path / "pa", "b": tmp_path / "pb"}
    assert bt.project_batches(frame, "Metadata_Scope", roots) == {
        str((tmp_path / "pa").resolve()): "A",
        str((tmp_path / "pb").resolve()): "B",
    }
    two = frame.assign(Metadata_Scope=["A", "C", "B", "B"])
    assert bt.project_batches(two, "Metadata_Scope", roots) is None
    missing = frame.assign(Metadata_Scope=["A", "A", "B", None])
    assert bt.project_batches(missing, "Metadata_Scope", roots) is None


def test_a_written_batch_map_is_the_one_bfs_batch_correct_reads(tmp_path):
    from bfs2.api import _read_batch_map

    roots = {"low": (tmp_path / "proj low").resolve(), "high": (tmp_path / "proj_high").resolve()}
    path = bt.write_batch_map(tmp_path / "out" / bt.BATCH_MAP_CSV, {str(roots["low"]): "A", str(roots["high"]): "B 2"})
    assert path.read_bytes().startswith(b"project,batch\n")
    assert _read_batch_map(path, roots) == {"low": "A", "high": "B 2"}


def test_command_blocker_names_only_commands_that_select_a_built_column():
    blockers = {"control_well": "no controls", "Metadata_Scope": "no scope"}
    assert bt.command_blocker("bfs batch_correct x --control_column control_well", blockers) == "no controls"
    assert bt.command_blocker('bfs qc_report x --qc_biology_columns "a,Metadata_Scope"', blockers) == "no scope"
    assert bt.command_blocker("bfs batch_correct x --batch_column dataset_id", blockers) is None
    assert bt.command_blocker(None, blockers) is None
    assert bt.command_blocker("bfs batch_correct x --control_column control_well", {}) is None
    # A POSIX shell's single quotes (bfs2.analytics.batch_qc.recommend.shell_quote) around a list.
    assert bt.command_blocker("bfs batch_correct x --covariates 'predicted class,control_well'", blockers) == (
        "no controls"
    )


def test_command_inputs_maps_a_stated_batch_and_blocks_what_no_command_can_select(tmp_path):
    frame = pd.DataFrame({"dataset_id": ["a", "b"], "Metadata_Scope": ["A", "B"], "Metadata_Well": ["C10", "C10"]})
    refs = [(tmp_path / "pa", "a", {"Scope": "A"}), (tmp_path / "pb", "b", {"Scope": "B"})]
    rows, blockers = bt.command_inputs(frame, "Metadata_Scope", refs, None)
    assert rows == {str((tmp_path / "pa").resolve()): "A", str((tmp_path / "pb").resolve()): "B"}
    assert blockers == {}
    # A column the tables hold (harvested) needs no map; controls marked from wells block their commands.
    rows, blockers = bt.command_inputs(frame, "Metadata_Well", refs, ["C10"])
    assert rows is None and list(blockers) == ["control_well"] and "C10" in blockers["control_well"]
    # A stated fact that is not one value per project cannot be rebuilt.
    partial = [(tmp_path / "pa", "a", {"Scope": "A"}), (tmp_path / "pb", "b", {})]
    rows, blockers = bt.command_inputs(frame.assign(Metadata_Scope=["A", None]), "Metadata_Scope", partial, None)
    assert rows is None and "not one value per project" in blockers["Metadata_Scope"]


def test_save_report_keeps_the_batch_map_beside_the_report(engine_report, tmp_path):
    _, report, context = engine_report
    report_id = bt.new_report_id(datetime(2026, 11, 13, 9, 0, 0))
    assert report_id.startswith("bqc_20261113_090000_")
    rows = {str(tmp_path / "p0"): "A", str(tmp_path / "p1"): "B"}
    assert bt.save_report(report, {**context, "batch_map": rows}, tmp_path, report_id=report_id) == report_id
    path = bt.batch_map_path(tmp_path, report_id)
    assert path == tmp_path / "reports" / report_id / "batch_map.csv"
    assert path.read_text(encoding="utf-8").splitlines()[1:] == [f"{p},{b}" for p, b in rows.items()]
    plain = bt.save_report(report, context, tmp_path, now=datetime(2026, 11, 13, 9, 0, 1))
    assert not bt.batch_map_path(tmp_path, plain).exists()


def test_commands_for_a_batch_from_stated_facts_run_as_printed(projects, monkeypatch):
    import shlex
    from types import SimpleNamespace

    import fire

    from bfs2.analytics.batch_qc import recommend as recommend_module
    from bfs2.cli_entry import BFS2Console

    monkeypatch.setattr(recommend_module, "COMMAND_SHELL", "posix")  # split below with shlex, on every OS
    tools, _ = _tools(projects[0])
    facts = [
        BatchProject(path=str(projects[0]), facts={"Scope": "A"}),
        BatchProject(path=str(projects[1]), facts={"Scope": "B"}),
    ]
    result = tools.bfs_batch_effect_report(projects=facts, batch_by="Scope")
    assert result["ok"] and result["batch_column"] == "Metadata_Scope"
    items = tools.bfs_recommend_normalization(result["report_id"], kind="correct")["recommendations"]
    command = items[0]["apply"]["command"]
    assert "--batch_column Metadata_Scope" not in command, "no table holds the stated fact"
    batch_map = bt.batch_map_path(tools.session.state_dir, result["report_id"])
    assert f"--batch_map {recommend_module.shell_quote(str(batch_map))}" in command
    assert batch_map.is_file()

    seen = {}

    def fake(request, progress_callback=None, output_callback=None):
        seen["request"] = request
        return SimpleNamespace(success=False, error_message="captured")

    monkeypatch.setattr("bfs2.api.run_batch_correct", fake)
    fire.Fire(BFS2Console(), command=shlex.split(command)[1:])
    assert seen["request"].batch_map == batch_map.resolve() and seen["request"].batch_columns == ("auto",)

    # Controls marked from wells named in the conversation: no command can select them.
    with_wells = tools.bfs_batch_effect_report(projects=facts, batch_by="Scope", control_wells=["C10"])
    explained = tools.bfs_recommend_normalization(with_wells["report_id"])["recommendations"]
    control = [i for i in explained if i["kind"] == "correct" and i["transform"].get("controls")]
    assert control, [i["id"] for i in explained]
    assert control[0]["apply"]["command"] is None and "control_well" in control[0]["apply"]["how"]
