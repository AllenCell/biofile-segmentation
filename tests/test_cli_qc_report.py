"""``bfs qc_report`` and ``bfs batch_correct`` through the console Fire actually routes, and the REST job.

A test that calls ``BFS2CLI().qc_report(...)`` proves nothing about reachability (CLAUDE.md), so
every command test here goes through ``fire.Fire(BFS2Console(), ...)``.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import fire
import pytest

from bfs2.analytics.batch_qc import recommend as recommend_module
from bfs2.analytics.batch_qc.recommend import batch_correct_command, batch_qc_command, recommend
from bfs2.analytics.batch_qc.types import BatchQCReport, ConfoundingStat, DesignInfo, SeverityRubric
from bfs2.cli import _fire_text, _project_roots_arg
from bfs2.cli_entry import BFS2Console
from bfs2.types.results import BatchCorrectionResult, QCReportResult

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _posix_commands(monkeypatch):
    """The printed commands are split here with shlex, a POSIX shell's rules, whatever OS runs the test."""
    monkeypatch.setattr(recommend_module, "COMMAND_SHELL", "posix")


def _report(tmp_path: Path, **kwargs) -> QCReportResult:
    defaults = {
        "success": True,
        "output_dir": tmp_path / "out" / "qc_report_x",
        "html_path": tmp_path / "out" / "qc_report_x" / "report.html",
        "n_batches": 4,
        "n_objects": 46094,
        "n_features_scored": 306,
        "overall_grade": "severe",
        "overall_group": "intensity:C0",
        "batch_classifier_balanced_accuracy": 0.81,
        "chance_accuracy": 0.25,
        "recommendations": [
            {"action_kind": "correct", "title": "intensity:C0: apply quantile", "cli": "bfs batch_correct ..."}
        ],
        "warnings": ["w"],
    }
    return QCReportResult(**{**defaults, **kwargs})


@pytest.fixture
def captured_report(tmp_path):
    seen: dict = {}

    def fake(request, progress_callback=None, output_callback=None):
        seen["request"] = request
        return _report(tmp_path)

    with patch("bfs2.api.run_qc_report", fake):
        yield seen


@pytest.fixture
def captured_correction(tmp_path):
    seen: dict = {}

    def fake(request, progress_callback=None, output_callback=None):
        seen["request"] = request
        run = tmp_path / "corrected" / "20261112_120000_quantile"
        return BatchCorrectionResult(
            success=True,
            corrected_path=run / "features_corrected.parquet",
            provenance_path=run / "provenance.json",
            method=request.method,
            n_rows=46094,
            n_features_corrected=30,
            warnings=["2 column/batch pair(s) were estimated from few values."],
        )

    with patch("bfs2.api.run_batch_correct", fake):
        yield seen


# ---------------------------------------------------------------------------- routing


@pytest.mark.parametrize(
    ("command", "flag"), [("qc_report", "--project_roots"), ("batch_correct", "--group")], ids=["qc", "correct"]
)
def test_console_routes_the_command_and_its_help(command, flag, capsys):
    with pytest.raises(SystemExit) as exit_info:
        fire.Fire(BFS2Console(), command=[command, "--", "--help"])
    assert exit_info.value.code == 0
    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert command in out and flag in out
    # The bare form the task names: Fire shows the same help (exit 2 for every command), never "Could not consume".
    with pytest.raises(SystemExit):
        fire.Fire(BFS2Console(), command=[command, "--help"])
    captured = capsys.readouterr()
    assert "Could not consume arg" not in captured.out + captured.err
    assert flag in captured.out + captured.err


def test_project_roots_arg_splits_on_semicolons_and_accepts_fires_tuples():
    assert _project_roots_arg("F:/A b;  F:/C 25%_x ;") == [Path("F:/A b"), Path("F:/C 25%_x")]
    assert _project_roots_arg(("a", "b")) == [Path("a"), Path("b")]
    assert _project_roots_arg("") == []


# ---------------------------------------------------------------------------- bfs qc_report


def test_qc_report_reads_the_csv_applies_overrides_and_splits_roots(tmp_path, captured_report, capsys):
    root = tmp_path / "Project_3.13_single tp_25%_488_40.6%_640"
    other = tmp_path / "Project_3.13_single tp_3.15%_488_40.7%_640"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\nqc_seed,3,qc,\nqc_chain,Raw_Crop,qc,\n", encoding="utf-8"
    )
    rc = fire.Fire(
        BFS2Console(),
        command=[
            "qc_report",
            str(root),
            "--project_roots",
            f"{root};{other}",
            "--output_dir",
            str(tmp_path / "out"),
            "--qc_chain=BROffsetCorrected_Crop",
            "--qc_feature_families=gpu,cp",
        ],
    )
    assert rc == 0
    request = captured_report["request"]
    assert request.project_roots == [root.resolve(), other.resolve()]
    assert request.output_dir == (tmp_path / "out").resolve()
    assert request.chain == "BROffsetCorrected_Crop"  # the flag beats the CSV row
    assert request.seed == 3  # from the project's CSV
    assert request.feature_families == ("gpu", "cp")  # the CSV list as typed
    out = capsys.readouterr().out
    assert "4 batches, 46,094 objects, 306 features scored; overall severe (intensity:C0)" in out
    assert "balanced accuracy 0.81 (chance 0.25)" in out
    assert "Top recommendation: intensity:C0: apply quantile" in out and "bfs batch_correct ..." in out
    assert "Report:" in out


@pytest.mark.parametrize(
    ("shell", "cli", "label"),
    [
        ("powershell", "bfs batch_correct 'F:/p$1' --method robust_z", "PowerShell:"),
        ("powershell", "bfs batch_correct F:/p1 --method robust_z", "PowerShell or cmd:"),
        ("posix", "bfs batch_correct 'F:/p$1' --method robust_z", None),
    ],
)
def test_qc_report_names_the_shell_of_the_command_it_prints(tmp_path, capsys, monkeypatch, shell, cli, label):
    """The BFS2 Command Line shortcut opens cmd.exe, which does not read PowerShell's quoting: a command quoted
    for PowerShell says so on the line above it, so the command line itself still pastes as printed."""
    monkeypatch.setattr(recommend_module, "COMMAND_SHELL", shell)
    done = _report(tmp_path, recommendations=[{"action_kind": "correct", "title": "t", "cli": cli}])
    with patch("bfs2.api.run_qc_report", lambda request, progress_callback=None, output_callback=None: done):
        assert fire.Fire(BFS2Console(), command=["qc_report", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    at = lines.index(f"  {cli}")
    if label is None:
        assert lines[at - 1] == "Top recommendation: t"
    else:
        assert lines[at - 2 : at] == ["Top recommendation: t", f"  {label}"]


def test_qc_report_prints_the_sections_it_skipped(tmp_path, capsys):
    """A requested PDF the build cannot write is named with what to do instead, not dropped silently."""
    why = "No PDF renderer in this build: open report.html in a browser and Print -> Save as PDF."
    skipped = _report(tmp_path, skipped_sections={"pdf": why})
    with patch("bfs2.api.run_qc_report", lambda request, progress_callback=None, output_callback=None: skipped):
        assert fire.Fire(BFS2Console(), command=["qc_report", str(tmp_path), "--qc_formats=html,pdf"]) == 0
    out = capsys.readouterr().out
    assert f"Skipped pdf: {why}" in out
    assert out.index("Skipped pdf") < out.index("Report:")


def test_qc_report_defaults_to_the_project_alone(tmp_path, captured_report):
    assert fire.Fire(BFS2Console(), command=["qc_report", str(tmp_path)]) == 0
    request = captured_report["request"]
    assert request.project_roots == [tmp_path.resolve()]
    assert request.output_dir == tmp_path.resolve() / "qc_reports"


def test_qc_report_refuses_a_non_qc_override(tmp_path, captured_report, capsys):
    assert fire.Fire(BFS2Console(), command=["qc_report", str(tmp_path), "--prof_seed=3"]) == 1
    assert "only qc_* parameters" in capsys.readouterr().out
    assert "request" not in captured_report


def test_qc_report_bad_setting_and_failed_run_return_1(tmp_path, capsys):
    assert fire.Fire(BFS2Console(), command=["qc_report", str(tmp_path), "--qc_hash_inputs=slow"]) == 1
    assert "qc_hash_inputs" in capsys.readouterr().out
    failed = QCReportResult(success=False, error_message="Project 'x' has no features table.")
    with patch("bfs2.api.run_qc_report", lambda request, progress_callback=None, output_callback=None: failed):
        assert fire.Fire(BFS2Console(), command=["qc_report", str(tmp_path)]) == 1
    assert "QC report failed: Project 'x' has no features table." in capsys.readouterr().out


# ---------------------------------------------------------------------------- bfs batch_correct


def test_batch_correct_runs_the_recommended_command(tmp_path, captured_correction, capsys):
    a, b = tmp_path / "plate a", tmp_path / "plate b"
    rc = fire.Fire(
        BFS2Console(),
        command=[
            "batch_correct",
            f"{a};{b}",
            "--method",
            "quantile",
            "--group",
            "intensity:C0",
            "--batch_column",
            "Metadata_Instrument+Metadata_AcquisitionDate",
            "--chain",
            "BROffsetCorrected_Crop",
            "--output_dir",
            str(tmp_path / "corrected"),
        ],
    )
    assert rc == 0
    request = captured_correction["request"]
    assert request.project_roots == [a.resolve(), b.resolve()]
    assert request.method == "quantile" and request.chain == "BROffsetCorrected_Crop"
    assert request.batch_columns == ("Metadata_Instrument", "Metadata_AcquisitionDate")
    assert request.output_dir == (tmp_path / "corrected").resolve()
    assert request.group == "intensity:C0"
    out = capsys.readouterr().out
    assert "quantile: 30 column(s) corrected over 46,094 rows" in out
    assert "WARNING: 2 column/batch pair(s)" in out and "Corrected table:" in out and "Provenance:" in out


def test_a_recommended_batch_correct_command_runs_as_printed(tmp_path, captured_correction):
    a, b = tmp_path / "Project_3.13_single tp_3.15%_488", tmp_path / "plate b"
    command = batch_correct_command(
        "ratio_control",
        batch_column="Metadata_Instrument+Metadata_AcquisitionDate",
        group="intensity:C0",
        projects=[str(a), str(b)],
        chain="BROffsetCorrected_Crop",
        control=("Metadata_Treatment", "DMSO 0.1%"),
        exclude=["cp_Intensity_MinIntensity_C0_nuclei", "cp_Intensity_MinIntensityEdge_C0_nuclei"],
    )
    argv = shlex.split(command)
    assert argv[0] == "bfs"
    assert fire.Fire(BFS2Console(), command=[*argv[1:], "--output_dir", str(tmp_path / "corrected")]) == 0
    request = captured_correction["request"]
    assert request.project_roots == [a.resolve(), b.resolve()]
    assert (request.method, request.group, request.chain) == ("ratio_control", "intensity:C0", "BROffsetCorrected_Crop")
    assert request.batch_columns == ("Metadata_Instrument", "Metadata_AcquisitionDate")
    assert (request.control_column, request.control_label) == ("Metadata_Treatment", "DMSO 0.1%")
    assert request.exclude_columns == ("cp_Intensity_MinIntensity_C0_nuclei", "cp_Intensity_MinIntensityEdge_C0_nuclei")


def test_a_recommended_qc_report_command_runs_as_printed(tmp_path, captured_report):
    a, b = tmp_path / "Project_3.13_single tp_3.15%_488", tmp_path / "plate b"
    argv = shlex.split(batch_qc_command([str(a), str(b)], "BROffsetCorrected_Crop"))
    assert argv[0] == "bfs"
    assert fire.Fire(BFS2Console(), command=argv[1:]) == 0
    request = captured_report["request"]
    assert request.project_roots == [a.resolve(), b.resolve()]
    assert request.chain == "BROffsetCorrected_Crop"
    assert request.output_dir == a.resolve() / "qc_reports"


def _settings_report(batch_column: str, design: DesignInfo, rubric: SeverityRubric, **params) -> BatchQCReport:
    return BatchQCReport(batch_column=batch_column, batches=("x", "y"), rubric=rubric, design=design, params=params)


def test_a_qc_report_command_from_a_report_reproduces_its_settings(tmp_path, captured_report):
    a, b = tmp_path / "Project_3.13_single tp_3.15%_488", tmp_path / "plate b"
    batch_map = tmp_path / "maps dir" / "batches.csv"
    report = _settings_report(
        "batch_map",
        DesignInfo("batch_map", ("x", "y"), confounding=(ConfoundingStat("Metadata_Treatment", 0.1, 2),)),
        SeverityRubric(eps2=(0.02, 0.07, 0.15), classifier_skill=(0.15, 0.35, 0.65)),
        batch_map=str(batch_map),
        feature_families=["gpu", "cp"],
        predictions_name="run 2",
        control=["Metadata_Treatment", "DMSO 0.1%"],
        unit_column="Metadata_Plate",
        bridge_columns=["Metadata_SourceWell"],
        max_cells_per_batch=1500,
        seed=7,
        evaluate=True,
        candidate_corrections=["robust_z", "combat"],
    )
    command = batch_qc_command([str(a), str(b)], "BROffsetCorrected_Crop", report)
    # The viewer prints the same command in the report's "reprocess" recommendation.
    differs = next(
        r
        for r in recommend(report, {"Metadata_FeatureChain": {"x": "A", "y": "B"}}, projects=[str(a), str(b)])
        if r.id == "processing:differs"
    )
    assert differs.cli == batch_qc_command([str(a), str(b)], "<a chain every project has>", report)

    argv = shlex.split(command)
    assert fire.Fire(BFS2Console(), command=argv[1:]) == 0
    request = captured_report["request"]
    assert request.chain == "BROffsetCorrected_Crop"
    assert (request.batch_map, request.batch_columns) == (batch_map, ("auto",))
    assert request.feature_families == ("gpu", "cp")
    assert request.predictions_name == "run 2"
    assert request.biology_columns == ("Metadata_Treatment",)
    assert (request.control_column, request.control_label) == ("Metadata_Treatment", "DMSO 0.1%")
    assert (request.unit_column, request.bridge_column) == ("Metadata_Plate", "Metadata_SourceWell")
    assert (request.max_cells_per_batch, request.seed) == (1500, 7)
    assert request.eps2_thresholds == (0.02, 0.07, 0.15)
    assert request.unit_omega2_thresholds == (0.10, 0.25, 0.50)
    assert request.classifier_skill_thresholds == (0.15, 0.35, 0.65)
    assert request.candidate_corrections == ("robust_z", "combat")


def test_a_qc_report_command_reproduces_default_settings_over_the_projects_csv(tmp_path, captured_report):
    # The command reads every setting it leaves out from the first project's CSV, which holds other values.
    a, b = tmp_path / "p1", tmp_path / "p2"
    (a / "configs").mkdir(parents=True)
    (a / "configs" / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\n"
        "qc_seed,42,qc,\nqc_max_cells_per_batch,500,qc,\nqc_feature_families,gpu,qc,\n"
        'qc_eps2_thresholds,"0.02,0.07,0.15",qc,\nqc_unit_column,Metadata_Plate,qc,\n'
        "qc_bridge_column,Metadata_SourceWell,qc,\n",
        encoding="utf-8",
    )
    report = _settings_report(
        "Metadata_Instrument+Metadata_AcquisitionDate",
        DesignInfo("Metadata_Instrument+Metadata_AcquisitionDate", ("x", "y")),
        SeverityRubric(),
        feature_families=["all"],
        predictions_name="",
        control=None,
        unit_column="scene_key",
        bridge_columns=["Metadata_Well"],
        max_cells_per_batch=3000,
        seed=0,
        evaluate=False,  # recommended by symptom: nothing was tried
    )
    command = batch_qc_command([str(a), str(b)], "Raw_Crop", report)
    assert "--qc_batch_map" not in command
    assert fire.Fire(BFS2Console(), command=shlex.split(command)[1:]) == 0
    request = captured_report["request"]
    assert request.batch_columns == ("Metadata_Instrument", "Metadata_AcquisitionDate")
    assert request.batch_map is None
    assert request.biology_columns == ()
    assert request.candidate_corrections == ()
    assert (request.max_cells_per_batch, request.seed, request.feature_families) == (3000, 0, ("all",))
    assert request.eps2_thresholds == (0.01, 0.06, 0.14)
    assert (request.unit_column, request.bridge_column) == ("scene_key", "Metadata_Well")


@pytest.mark.parametrize(
    ("control", "expected"),
    [
        (
            ["Metadata_Treatment", "DMSO"],
            ("robust_z", "ratio_median", "quantile", "combat", "control_robust_z", "ratio_control", "sphering"),
        ),
        (None, ("robust_z", "ratio_median", "quantile", "combat")),
    ],
    ids=["controls", "no_controls"],
)
def test_a_qc_report_command_from_an_evaluated_report_repeats_every_correction_it_tried(
    tmp_path, captured_report, control, expected
):
    """The Data Viewer's run_batch_qc(evaluate=True) records no list; the CSV default would drop the control ones."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\nqc_candidate_corrections,quantile,qc,\n", encoding="utf-8"
    )
    report = _settings_report(
        "batch", DesignInfo("batch", ("x", "y")), SeverityRubric(), control=control, evaluate=True, seed=0
    )
    command = batch_qc_command([str(tmp_path)], "Raw_Crop", report)
    assert fire.Fire(BFS2Console(), command=shlex.split(command)[1:]) == 0
    assert captured_report["request"].candidate_corrections == expected


@pytest.mark.parametrize("label", ["1.50", "1_000", "1e3", "None", "(x)", "[x]", "1, 2", "0"])
def test_recommended_commands_deliver_labels_fire_would_parse_as_typed(
    tmp_path, captured_correction, captured_report, label
):
    """Fire evaluates ``1.50`` to 1.5 and ``1_000`` to 1000, which no text control column holds."""
    correct = batch_correct_command(
        "control_robust_z",
        batch_column="batch",
        group="intensity:C0",
        projects=[str(tmp_path)],
        control=("Metadata_Dose", label),
    )
    assert fire.Fire(BFS2Console(), command=shlex.split(correct)[1:]) == 0
    assert captured_correction["request"].control_label == label
    report = _settings_report(
        "batch", DesignInfo("batch", ("x", "y")), SeverityRubric(), control=["Metadata_Dose", label], evaluate=False
    )
    qc = batch_qc_command([str(tmp_path)], "Raw_Crop", report)
    assert fire.Fire(BFS2Console(), command=shlex.split(qc)[1:]) == 0
    assert captured_report["request"].control_label == label


def test_a_recommended_combat_command_delivers_covariates_fire_would_parse(tmp_path, captured_correction):
    command = batch_correct_command(
        "combat",
        batch_column="batch",
        group="intensity:C0",
        projects=[str(tmp_path)],
        covariates=["1.50", "predicted_class"],
        exclude=["1_000"],
    )
    assert fire.Fire(BFS2Console(), command=shlex.split(command)[1:]) == 0
    request = captured_correction["request"]
    assert request.covariates == ("1.50", "predicted_class")
    assert request.exclude_columns == ("1_000",)


def test_batch_correct_keeps_numeric_labels_as_text(tmp_path, captured_correction):
    """Fire hands ``--control_label 0`` back as the int 0, which no text control column ever equals."""
    rc = fire.Fire(
        BFS2Console(),
        command=[
            "batch_correct",
            str(tmp_path),
            "--method=control_robust_z",
            "--control_column=Metadata_Concentration",
            "--control_label=0",
            "--reference_batch=2024",
            "--group=7",
            "--chain=2026",
            "--predictions_name=12",
            "--workspace=2025",
        ],
    )
    assert rc == 0
    request = captured_correction["request"]
    assert (request.control_column, request.control_label) == ("Metadata_Concentration", "0")
    assert (request.reference_batch, request.group, request.chain) == ("2024", "7", "2026")
    assert (request.predictions_name, request.workspace) == ("12", "2025")


def test_fire_text_restores_what_fire_parsed():
    assert _fire_text(0) == "0" and _fire_text(1.5) == "1.5" and _fire_text(True) == "True"
    assert _fire_text(("a", 2)) == "a,2"  # Fire's tuple for "a,2"
    assert _fire_text(None) == "" and _fire_text("") == "" and _fire_text("DMSO 0.1%") == "DMSO 0.1%"


def test_batch_correct_takes_comma_lists_and_defaults(tmp_path, captured_correction):
    rc = fire.Fire(
        BFS2Console(),
        command=["batch_correct", str(tmp_path), "--method=combat", "--covariates=predicted_class,Metadata_x"],
    )
    assert rc == 0
    request = captured_correction["request"]
    assert request.covariates == ("predicted_class", "Metadata_x")
    assert request.batch_columns == ("auto",) and request.feature_families == ("all",)
    assert request.group == "" and request.exclude_columns == ()
    assert request.output_dir == Path.home() / ".bfs2" / "data_viewer" / "workspaces" / "default" / "batch_corrected"


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--method", "zscore"], "robust_z"),  # names the valid methods
        (["--method", "ratio_control"], "control_column"),
        (["--output_dir", "{root}/features/corrected"], "features"),
    ],
)
def test_batch_correct_refuses_bad_requests(tmp_path, captured_correction, capsys, argv, message):
    argv = [a.replace("{root}", str(tmp_path)) for a in argv]
    assert fire.Fire(BFS2Console(), command=["batch_correct", str(tmp_path), *argv]) == 1
    assert message in capsys.readouterr().out
    assert "request" not in captured_correction


def test_batch_correct_reports_a_failed_run(tmp_path, capsys):
    failed = BatchCorrectionResult(success=False, error_message="Feature group 'x' has no correctable column.")
    with patch("bfs2.api.run_batch_correct", lambda request, progress_callback=None, output_callback=None: failed):
        assert fire.Fire(BFS2Console(), command=["batch_correct", str(tmp_path)]) == 1
    assert "Batch correction failed: Feature group 'x'" in capsys.readouterr().out


def test_batch_correct_takes_hand_typed_text_as_typed():
    """Fire would read 1.50 as 1.5, 1_000 as 1000, None as None, (x) as x and a,b as a tuple."""
    seen: dict = {}

    def fake(request, progress_callback=None, output_callback=None):
        seen.update(request=request, verbose=progress_callback is not None)
        return BatchCorrectionResult(success=False, error_message="captured", method=request.method)

    argv = [
        "batch_correct",
        "plate_a,plate_b",  # one project folder, given relative to the working directory
        "--method=control_robust_z",
        "--control_column=Metadata_Dose",
        "--control_label=1.50",
        "--group=1_000",
        "--chain=None",
        "--reference_batch=(x)",
        "--predictions_name=[1, 2]",
        "--exclude_columns=1e3,0x10",
    ]
    with patch("bfs2.api.run_batch_correct", fake):
        assert fire.Fire(BFS2Console(), command=[*argv, "--verbose"]) == 1
        request = seen["request"]
        assert request.project_roots == [Path("plate_a,plate_b").resolve()]
        assert (request.control_label, request.group, request.chain) == ("1.50", "1_000", "None")
        assert (request.reference_batch, request.predictions_name) == ("(x)", "[1, 2]")
        assert request.exclude_columns == ("1e3", "0x10")
        assert seen["verbose"] is True  # a boolean flag keeps Fire's parser
        assert fire.Fire(BFS2Console(), command=[*argv, "--noverbose"]) == 1
        assert seen["verbose"] is False


def test_text_as_typed_leaves_every_value_text_except_the_boolean_flags():
    from bfs2.cli_parity import _text_as_typed

    @_text_as_typed("flag")
    def command(value="", flag=False, **extra):
        return {"value": value, "flag": flag, **extra}

    assert fire.Fire(command, command=["1.50", "--flag", "--x=None", "--y", "a,b"]) == {
        "value": "1.50",
        "flag": True,
        "x": "None",
        "y": "a,b",
    }
    assert fire.Fire(command, command=["0", "--noflag"])["flag"] is False


def test_qc_report_takes_hand_typed_text_as_typed(tmp_path, captured_report):
    project = tmp_path / "plate a,b"
    rc = fire.Fire(
        BFS2Console(),
        command=[
            "qc_report",
            str(project),
            "--project_roots",
            f"{project};{tmp_path / 'c'}",
            "--qc_control_column=Metadata_Dose",
            "--qc_control_label=1.50",
            "--qc_predictions_name=None",
            "--qc_eps2_thresholds=0.02,0.07,0.15",
        ],
    )
    assert rc == 0
    request = captured_report["request"]
    assert request.project_roots == [project.resolve(), (tmp_path / "c").resolve()]
    assert (request.control_label, request.predictions_name) == ("1.50", "None")
    assert request.eps2_thresholds == (0.02, 0.07, 0.15)


# Labels a shell or Fire would change: command substitution and variables (bash and PowerShell), PowerShell's
# escape character and typographic quotes, separators and splatting, and values Fire reads as Python literals;
# and the last two, which Windows PowerShell 5.1 passes a program changed (the printed command says so; it
# also drops an empty value, which the PowerShell test checks at the argv level only, because bfs refuses an
# empty control label in any shell).
_SHELL_LABELS = (
    "O'Brien$(whoami)",
    "a`whoami`b",
    "$HOME $env:PATH",
    "it’s ‘x’",
    "x;y & z | w",
    "@splat",
    "1.50",
    "None",
    "(x)",
    "DMSO 0.1%",
    'say "hi"',
    "a b\\",
)


def _printed_commands(project: Path, labels: tuple[str, ...] = _SHELL_LABELS) -> list[tuple[str, str]]:
    """``(label, command)``: the bfs batch_correct and bfs qc_report commands naming each label as the control."""
    out = []
    for label in labels:
        report = BatchQCReport(
            batch_column="batch",
            batches=("x", "y"),
            rubric=SeverityRubric(),
            design=DesignInfo("batch", ("x", "y")),
            params={"control": ["Metadata_Donor", label], "evaluate": False},
        )
        control = ("Metadata_Donor", label)
        out.append(
            (
                label,
                batch_correct_command(
                    "control_robust_z", batch_column="batch", group="g", projects=[str(project)], control=control
                ),
            )
        )
        out.append((label, batch_qc_command([str(project)], "Raw_Crop", report)))
    return out


def _assert_fire_reads_each_label(argvs, expected, project, captured_correction, captured_report):
    assert len(argvs) == len(expected)
    for argv, (label, _) in zip(argvs, expected, strict=True):
        assert fire.Fire(BFS2Console(), command=argv) == 0
        request = (captured_correction if argv[0] == "batch_correct" else captured_report)["request"]
        assert (request.control_label, request.project_roots) == (label, [project.resolve()])


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX sh")
def test_printed_commands_pass_every_label_literally_through_a_posix_shell(
    tmp_path, captured_correction, captured_report
):
    project = tmp_path / "plate O'Brien $HOME"
    commands = _printed_commands(project)
    script = tmp_path / "commands.sh"
    lines = [f"printf '%s\\037' {command.removeprefix('bfs ')}; printf '\\n'" for _, command in commands]
    script.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    sh = shutil.which("sh")
    assert sh is not None
    done = subprocess.run(
        [sh, script.as_posix()], stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True
    )
    argvs = [line.split("\x1f")[:-1] for line in done.stdout.decode("utf-8").splitlines()]
    _assert_fire_reads_each_label(argvs, commands, project, captured_correction, captured_report)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("powershell", "argument_passing"),
    [("pwsh", None), ("pwsh", "Legacy"), ("pwsh", "Standard"), ("powershell", None)],
)
def test_printed_commands_pass_every_label_literally_through_powershell(
    tmp_path, monkeypatch, captured_correction, captured_report, powershell, argument_passing
):
    executable = shutil.which(powershell)
    if executable is None:
        pytest.skip(f"needs {powershell}")
    project = tmp_path / "plate O'Brien $HOME"
    labels = (*_SHELL_LABELS, "")  # an empty value: legacy passing drops it
    # The same commands quoted for a POSIX shell, split here: the argv each one must reach the program as.
    expected = [shlex.split(command.removeprefix("bfs ")) for _, command in _printed_commands(project, labels)]
    assert any("" in argv for argv in expected)
    monkeypatch.setattr(recommend_module, "COMMAND_SHELL", "powershell")
    commands = _printed_commands(project, labels)
    helper = tmp_path / "argv.py"
    helper.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    script = tmp_path / "commands.ps1"
    # String literals: a bare path on the right of = would run the program instead of naming it.
    py, helper_path = (str(path).replace("'", "''") for path in (sys.executable, helper))
    lines = [
        # A mode the user may set in a profile; it is a plain variable before PowerShell 7.3.
        *([f"$PSNativeCommandArgumentPassing = '{argument_passing}'"] if argument_passing else []),
        "$PSVersionTable.PSVersion.ToString()",
        f"$py = '{py}'",
        f"$helper = '{helper_path}'",
        *(f"& $py -I -S $helper {command.removeprefix('bfs ')}" for _, command in commands),
    ]
    # Windows PowerShell 5.1 reads a script without a byte-order mark in the ANSI code page.
    script.write_text("\n".join(lines) + "\n", encoding="utf-8-sig", newline="\n")
    policy = ["-ExecutionPolicy", "Bypass"] if sys.platform == "win32" else []
    done = subprocess.run(
        [executable, "-NoProfile", "-NonInteractive", *policy, "-File", str(script)],
        stdin=subprocess.DEVNULL,  # never the test worker's own stdin (pytest-xdist talks over it)
        capture_output=True,
        timeout=120,
        check=True,
    )
    version, *printed = done.stdout.decode("utf-8").splitlines()
    argvs = [json.loads(line) for line in printed if line.strip()]
    noted = [command.endswith("  " + recommend_module._LEGACY_POWERSHELL_NOTE) for _, command in commands]
    assert any(noted) and not all(noted)
    changed = [argv != want for argv, want in zip(argvs, expected, strict=True)]
    if tuple(int(part) for part in version.split(".")[:2]) < (7, 3):
        # Windows PowerShell 5.1 (any PowerShell before 7.3) passes arguments the legacy way: exactly the noted change.
        assert changed == noted
    elif argument_passing == "Legacy":
        # 7.3+ in Legacy mode drops an empty value and strips double quotes, but passes a trailing backslash as
        # written; every value it changes is noted.
        assert changed == ['"' in label or "" in want for (label, _), want in zip(commands, expected, strict=True)]
        assert all(note for note, change in zip(noted, changed, strict=True) if change)
    else:
        # Every command reaches the program as written, the empty value included.
        assert not any(changed)
    # bfs refuses an empty control label, so Fire reads only the others.
    kept = [i for i, change in enumerate(changed) if not change and commands[i][0]]
    _assert_fire_reads_each_label(
        [argvs[i] for i in kept], [commands[i] for i in kept], project, captured_correction, captured_report
    )


# Labels whose PowerShell-quoted commands cmd.exe reads alike, and labels whose commands it does not.
_CMD_LABELS = (
    "DMSO",
    "DMSO 0.1 uM",
    "O'Brien (x;y,z)",
    "1.50",
    "x;y & z | w",
    "DMSO 0.1%",
    "O'Brien$(whoami)",
    "a b\\",
)


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "win32", reason="needs cmd.exe")
def test_commands_labelled_for_cmd_reach_the_program_as_written_through_cmd(tmp_path, monkeypatch):
    """The BFS2 Command Line shortcut opens cmd.exe: a command labelled 'PowerShell or cmd' must pass every value
    through it exactly as PowerShell 7.3+ does, and the commands labelled 'PowerShell' include ones it changes."""
    project = tmp_path / "plate 1"

    def commands() -> list[str]:
        return [
            batch_correct_command(
                "control_robust_z",
                batch_column="batch",
                group="g",
                projects=[str(project)],
                control=("Metadata_Donor", label),
            )
            for label in _CMD_LABELS
        ]

    expected = [shlex.split(command.removeprefix("bfs ")) for command in commands()]  # quoted for a POSIX shell
    monkeypatch.setattr(recommend_module, "COMMAND_SHELL", "powershell")
    printed = commands()
    shells = [recommend_module.command_shell_label(command) for command in printed]
    assert "PowerShell or cmd" in shells and "PowerShell" in shells
    helper = tmp_path / "argv.py"
    helper.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    changed = []
    for command, want in zip(printed, expected, strict=True):
        line = f'"{sys.executable}" -I -S "{helper}" {command.removeprefix("bfs ")}'
        # /s: cmd.exe strips exactly the outer quotes and runs the line as typed at its prompt.
        done = subprocess.run(
            f'cmd.exe /d /s /c "{line}"', stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=False
        )
        out = done.stdout.decode("utf-8", "replace").strip()
        changed.append(done.returncode != 0 or not out.startswith("[") or json.loads(out) != want)
    by_shell = list(zip(shells, changed, strict=True))
    assert not any(c for shell, c in by_shell if shell == "PowerShell or cmd"), by_shell
    assert any(c for shell, c in by_shell if shell == "PowerShell"), by_shell


# ---------------------------------------------------------------------------- REST


def test_rest_route_is_registered():
    pytest.importorskip("fastapi")
    from bfs2.service import app as service_app

    paths = {r.path for r in service_app.create_app().routes if hasattr(r, "path")}
    assert "/api/v1/qc-report" in paths


def test_rest_job_runs_and_reports(tmp_path):
    pytest.importorskip("fastapi")
    from bfs2.service import app as service_app
    from bfs2.types import QCReportRequest

    request = QCReportRequest(project_roots=[tmp_path], output_dir=tmp_path / "out")
    job = service_app._create_job("qc_report", tmp_path)
    with patch("bfs2.api.run_qc_report", lambda request, progress_callback=None: _report(tmp_path)):
        asyncio.run(service_app._run_qc_report_job(job.job_id, request))
    done = service_app._jobs[job.job_id]
    assert done.status == service_app.JobStatus.COMPLETED and done.progress == 1.0
    assert done.result["overall_grade"] == "severe" and done.result["n_batches"] == 4

    failed = QCReportResult(success=False, error_message="no features table")
    job = service_app._create_job("qc_report", tmp_path)
    with patch("bfs2.api.run_qc_report", lambda request, progress_callback=None: failed):
        asyncio.run(service_app._run_qc_report_job(job.job_id, request))
    assert service_app._jobs[job.job_id].status == service_app.JobStatus.FAILED
    assert service_app._jobs[job.job_id].error == "no features table"


def test_rest_job_cancelled_before_it_starts_stays_cancelled_and_runs_nothing(tmp_path):
    """DELETE on a PENDING job lands before its background task starts; the task must not revive it."""
    pytest.importorskip("fastapi")
    from bfs2.service import app as service_app
    from bfs2.types import QCReportRequest

    request = QCReportRequest(project_roots=[tmp_path], output_dir=tmp_path / "out")
    job = service_app._create_job("qc_report", tmp_path)
    # What DELETE /api/v1/jobs/{id} records for a PENDING job.
    service_app._cancelled_jobs.add(job.job_id)
    job.status = service_app.JobStatus.CANCELLED
    ran: list = []

    def run(request, progress_callback=None):
        ran.append(request)
        return _report(tmp_path)

    with patch("bfs2.api.run_qc_report", run):
        asyncio.run(service_app._run_qc_report_job(job.job_id, request))
    assert ran == []
    assert service_app._jobs[job.job_id].status == service_app.JobStatus.CANCELLED
    assert job.job_id not in service_app._cancelled_jobs


def test_rest_endpoint_builds_the_request_and_confines_paths(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from bfs2.service import app as service_app

    monkeypatch.setenv("BFS_SERVICE_ROOT", str(tmp_path))
    monkeypatch.setenv(service_app.API_KEY_ENV, "secret")
    started: dict = {}

    async def fake_job(job_id, qc_request):
        started["request"] = qc_request

    monkeypatch.setattr(service_app, "_run_qc_report_job", fake_job)
    client = TestClient(service_app.create_app())
    headers = {"X-API-Key": "secret"}
    body = {"project_roots": [str(tmp_path / "a"), str(tmp_path / "b")], "params": {"qc_seed": 5}}
    response = client.post("/api/v1/qc-report", json=body, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()["job_type"] == "qc_report"
    assert started["request"].seed == 5
    assert started["request"].output_dir == (tmp_path / "a").resolve() / "qc_reports"

    outside = client.post("/api/v1/qc-report", json={"project_roots": [str(tmp_path.parent)]}, headers=headers)
    assert outside.status_code == 403
    bad = client.post("/api/v1/qc-report", json={**body, "params": {"qc_hash_inputs": "slow"}}, headers=headers)
    assert bad.status_code == 400 and "qc_hash_inputs" in bad.text
    escaping_map = client.post(
        "/api/v1/qc-report", json={**body, "params": {"qc_batch_map": str(tmp_path.parent / "m.csv")}}, headers=headers
    )
    assert escaping_map.status_code == 403
