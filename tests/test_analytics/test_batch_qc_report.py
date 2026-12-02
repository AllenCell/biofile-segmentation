"""Unit tests for bfs2.analytics.batch_qc.report (the batch-QC report writer)."""

from __future__ import annotations

import html
import importlib.util
import json
import os
import re
import sys
import zipfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from batch_qc_synth import FEATURES, make_batches

pytest.importorskip("sklearn")
pytest.importorskip("plotly")

from bfs2.analytics.batch_qc import report as report_module  # noqa: E402
from bfs2.analytics.batch_qc.corrections import InputFile  # noqa: E402
from bfs2.analytics.batch_qc.engine import run_batch_qc  # noqa: E402
from bfs2.analytics.batch_qc.report import (  # noqa: E402
    CSV_NAMES,
    MAX_LEGEND_LEVELS,
    biology_column,
    completeness_table,
    corrections_table,
    default_report_dir,
    evaluation_figure,
    export_report,
    feature_box_figure,
    group_eps2_figure,
    groups_table,
    load_report,
    pairwise_shift_figure,
    pca_views,
    per_feature_table,
    recommendations_markdown,
    render_report_html,
    report_provenance,
    zip_report,
)
from bfs2.analytics.batch_qc.severity import grade  # noqa: E402
from bfs2.analytics.batch_qc.types import BatchQCReport, BridgeUnit, FeatureStat, Recommendation  # noqa: E402
from bfs2.io.manifest import hash_dict, hash_file  # noqa: E402

pytestmark = pytest.mark.unit

SECTION_IDS = (
    "summary",
    "inventory",
    "completeness",
    "features",
    "design",
    "mixing",
    "classifier",
    "recommendations",
    "corrections",
    "methods",
    "provenance",
)
TEXT_FILES = ("report.html", "report.json", "provenance.json", "recommendations.md", *CSV_NAMES.values())


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    data = make_batches(shift=1.0, bridge=True, cells_per_unit=100)
    data["Metadata_LaserPower"] = data["batch"].map({"B0": 3.15, "B1": 6.3, "B2": 12.6})
    return data


@pytest.fixture(scope="module")
def report(frame) -> BatchQCReport:
    return run_batch_qc(frame, batch_column="batch", projects=("F:/p1", "F:/p2"))


def _specs(document: str) -> int:
    return document.count('class="plot-spec"')


# ---------------------------------------------------------------------------- export


def test_export_writes_every_requested_file(tmp_path, report, frame):
    exported = export_report(report, tmp_path / "r", frame=frame)
    assert exported.directory == tmp_path / "r"
    assert set(exported.files) == {
        "html",
        "json",
        "provenance",
        "per_feature",
        "groups",
        "completeness",
        "corrections",
        "recommendations",
    }
    assert sorted(p.name for p in (tmp_path / "r").iterdir()) == sorted(TEXT_FILES)
    assert exported.html == tmp_path / "r" / "report.html"
    assert exported.skipped == {}


def test_export_writes_only_the_requested_formats(tmp_path, report):
    exported = export_report(report, tmp_path / "r", ("json",))
    assert set(exported.files) == {"json", "provenance"}
    assert sorted(p.name for p in (tmp_path / "r").iterdir()) == ["provenance.json", "report.json"]
    assert exported.html is None


def test_json_round_trips_to_an_equal_report(tmp_path, report):
    export_report(report, tmp_path / "r", ("json",))
    assert load_report(tmp_path / "r") == report
    assert load_report(tmp_path / "r" / "report.json") == report
    with pytest.raises(FileNotFoundError, match="report.json written by export_report"):
        load_report(tmp_path / "nowhere")


def test_html_shows_verdict_rubric_recommendations_and_every_section(tmp_path, report, frame):
    exported = export_report(report, tmp_path / "r", ("html",), frame=frame)
    document = exported.files["html"].read_text(encoding="utf-8")
    assert f"Overall: {report.overall_grade}." in document
    assert report.overall_grade == "severe"
    assert "none &lt; 0.01 &lt;= mild &lt; 0.06 &lt;= moderate &lt; 0.14 &lt;= severe" in document
    assert "none &lt; 0.1 &lt;= mild &lt; 0.3 &lt;= moderate &lt; 0.6 &lt;= severe" in document
    assert report.recommendations
    for rec in report.recommendations:
        assert html.escape(rec.title) in document
        if rec.cli:
            assert html.escape(rec.cli) in document
    assert re.findall(r'<li><a href="#([^"]+)">', document) == list(SECTION_IDS)
    assert document.count('id="plotlyjs"') == 1
    # bridge table rows name each bridge unit and both batches
    for bridge in report.design.bridges:
        assert f'<td data-sort="{bridge.value}" data-type="text">{bridge.value}</td>' in document
    assert "LaserPower" in document  # batch metadata column in the inventory
    assert "from bfs2.analytics.batch_qc.corrections import correct" in document  # the exact transform


def test_pca_views_need_the_frame(report):
    without = render_report_html(report)
    with_frame = render_report_html(report, frame=make_batches(shift=1.0, bridge=True, cells_per_unit=100))
    assert "Views need the cell table" in without
    assert "Views need the cell table" not in with_frame
    n_groups = min(len(report.groups), report_module.MAX_VIEW_GROUPS)
    assert _specs(with_frame) - _specs(without) == 2 * n_groups  # coloured by batch and by predicted_class
    assert "coloured by predicted_class" in with_frame


def test_classifier_transfer_section(report):
    transfer = {
        "leave_one_plate_out": {
            "pooled_accuracy": 0.71,
            "per_batch": {"B0": {"n_train": 10, "n_test": 5, "accuracy": 0.7, "balanced_accuracy": 0.65}},
            "skipped": {"B2": "held-out plate has a single class"},
        },
        "random_split": {"accuracy": 0.9},
        "accuracy_gap": 0.19,
        "balanced_accuracy_gap": 0.2,
    }
    document = render_report_html(report, classifier_transfer=transfer)
    assert "Leave-one-batch-out accuracy (pooled)" in document
    assert "gap above threshold" in document
    assert "B2 not scored: held-out plate has a single class" in document
    assert "Skipped: no leave-one-batch-out result" in render_report_html(report)


def test_export_refuses_a_non_empty_directory_and_leaves_it_alone(tmp_path, report):
    target = tmp_path / "r"
    target.mkdir()
    (target / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(FileExistsError, match="never overwritten"):
        export_report(report, target)
    assert [p.name for p in target.iterdir()] == ["keep.txt"]
    file_target = tmp_path / "file.txt"
    file_target.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        export_report(report, file_target)


def test_export_accepts_an_existing_empty_directory(tmp_path, report):
    (tmp_path / "empty").mkdir()
    exported = export_report(report, tmp_path / "empty", ("md",))
    assert exported.files["recommendations"].is_file()


@pytest.mark.parametrize(
    ("formats", "message"),
    [(("html", "pdf"), "Unknown report format\\(s\\) \\['pdf'\\]"), ((), "No report format requested")],
)
def test_export_rejects_bad_formats(tmp_path, report, formats, message):
    with pytest.raises(ValueError, match=message):
        export_report(report, tmp_path / "r", formats)
    assert not (tmp_path / "r").exists()


def test_export_rejects_an_unknown_hash_mode(tmp_path, report):
    with pytest.raises(ValueError, match="hash_inputs='sha1'"):
        export_report(report, tmp_path / "r", hash_inputs="sha1")
    assert not (tmp_path / "r").exists()


def test_text_files_are_utf8_with_lf_line_endings(tmp_path):
    # "→" has no cp1252 encoding, so a platform-default write on Windows would raise.
    data = make_batches(shift=1.0, bridge=True, cells_per_unit=60)
    data["batch"] = data["batch"].map({"B0": "Lösung→0", "B1": "Lösung→1", "B2": "Lösung→2"})
    qc = run_batch_qc(data, batch_column="batch", evaluate=False)
    exported = export_report(qc, tmp_path / "r", frame=data)
    for name in TEXT_FILES:
        raw = (tmp_path / "r" / name).read_bytes()
        assert b"\r\n" not in raw, name
        text = raw.decode("utf-8")
        if name in ("report.html", "report.json", CSV_NAMES["per_feature"], CSV_NAMES["completeness"]):
            assert "Lösung→1" in text, name
    assert load_report(exported.directory) == qc


def test_failed_export_removes_what_it_created(tmp_path, report, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("render failed")

    monkeypatch.setattr(report_module, "render_document", broken)
    with pytest.raises(RuntimeError, match="render failed"):
        export_report(report, tmp_path / "new")
    assert not (tmp_path / "new").exists()
    (tmp_path / "empty").mkdir()
    with pytest.raises(RuntimeError, match="render failed"):
        export_report(report, tmp_path / "empty")
    assert (tmp_path / "empty").is_dir() and not any((tmp_path / "empty").iterdir())


def test_default_formats_work_without_kaleido(tmp_path, report, monkeypatch):
    monkeypatch.setitem(sys.modules, "kaleido", None)
    exported = export_report(report, tmp_path / "r")
    assert "html" in exported.files and exported.skipped == {}


def test_png_is_skipped_with_a_reason_when_kaleido_is_missing(tmp_path, report, monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "kaleido" else real(name, *a))
    exported = export_report(report, tmp_path / "r", ("html", "png"))
    assert "kaleido is not installed" in exported.skipped["png"]
    assert exported.files["html"].is_file()


def test_png_is_skipped_when_the_renderer_fails(tmp_path, report, monkeypatch):
    import plotly.io as pio

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "kaleido" else real(name, *a))

    def no_chrome(*args, **kwargs):
        raise RuntimeError("Kaleido requires Google Chrome to be installed.")

    monkeypatch.setattr(pio, "write_image", no_chrome)
    exported = export_report(report, tmp_path / "r", ("html", "png"))
    assert exported.skipped == {"png": "RuntimeError: Kaleido requires Google Chrome to be installed."}
    assert exported.files["html"].is_file()


def test_png_writes_one_image_per_figure(tmp_path, report, frame, monkeypatch):
    import plotly.io as pio

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "kaleido" else real(name, *a))
    written: list[str] = []

    def fake_write_image(figure, path, format):  # noqa: A002 - plotly's keyword
        assert format == "png" and "data" in figure
        Path(path).write_bytes(b"\x89PNG")
        written.append(Path(path).name)

    monkeypatch.setattr(pio, "write_image", fake_write_image)
    exported = export_report(report, tmp_path / "r", ("html", "png"), frame=frame)
    pngs = {k: v for k, v in exported.files.items() if k.startswith("png:")}
    document = exported.files["html"].read_text(encoding="utf-8")
    assert len(pngs) == _specs(document) == len(written)
    assert sorted(p.name for p in (tmp_path / "r" / "figures").iterdir()) == sorted(written)
    assert written[0].startswith("01_summary_1")


# ---------------------------------------------------------------------------- provenance


def test_provenance_records_version_git_params_and_input_hashes(tmp_path, report):
    small = tmp_path / "small_features.csv"
    small.write_text("a,b\n1,2\n", encoding="utf-8")
    provenance = report_provenance(report, inputs=[small], generated_at="2026-11-12T00:00:00")
    assert provenance["generated_at"] == "2026-11-12T00:00:00"
    assert set(provenance["git"]) == {"commit", "branch", "dirty"}
    assert provenance["bfs2_version"]
    assert provenance["report_params_hash"] == hash_dict(report.params)
    assert provenance["rubric_hash"] == hash_dict(report.rubric.to_dict())
    (entry,) = provenance["inputs"]
    assert entry["path"] == small.as_posix() and entry["size"] == small.stat().st_size
    assert len(entry["sha256_fast"]) == 64 and "note" not in entry
    full = report_provenance(report, inputs=[small], hash_inputs="full")["inputs"][0]
    assert full["sha256"] == hash_file(small)
    assert "sha256" not in report_provenance(report, inputs=[small], hash_inputs="none")["inputs"][0]


def test_provenance_notes_inputs_changed_or_missing_since_read(tmp_path, report):
    table = tmp_path / "t.csv"
    table.write_text("x\n1\n", encoding="utf-8")
    recorded = InputFile.from_path(table, dataset_id="L1", chain="Crop")
    later = table.stat().st_mtime_ns + 5_000_000_000
    os.utime(table, ns=(later, later))
    gone = replace(recorded, path=(tmp_path / "gone.csv").as_posix())
    entries = report_provenance(report, inputs=[recorded, gone])["inputs"]
    assert entries[0]["note"].startswith("modified after it was read")
    assert entries[0]["dataset_id"] == "L1" and entries[0]["chain"] == "Crop"
    assert entries[1]["note"] == "missing when the report was written"


def test_fast_hash_covers_the_head_and_tail_of_large_files(tmp_path):
    chunk = report_module._FAST_HASH_CHUNK
    path = tmp_path / "big.bin"
    data = bytearray(os.urandom(3 * chunk))
    path.write_bytes(data)
    base = report_module._fast_hash(path, len(data))
    data[-1] ^= 0xFF
    path.write_bytes(data)
    tail = report_module._fast_hash(path, len(data))
    data[-1] ^= 0xFF
    data[chunk + 10] ^= 0xFF  # the middle is not read: this is the documented 'fast' trade-off
    path.write_bytes(data)
    middle = report_module._fast_hash(path, len(data))
    assert tail != base
    assert middle == base


# ---------------------------------------------------------------------------- tables


def test_per_feature_table_holds_every_feature_with_grades_and_batches(report):
    table = per_feature_table(report)
    assert set(table["feature"]) == set(FEATURES)
    for row in table.itertuples(index=False):
        assert row.grade == grade(row.eps2, report.rubric.eps2)
    for batch in report.batches:
        assert {f"n[{batch}]", f"median[{batch}]", f"robust_sd[{batch}]"} <= set(table.columns)
    assert table["unit_omega2"].notna().all()


def test_groups_completeness_and_corrections_tables(report):
    groups = groups_table(report)
    assert list(groups["group"]) == [g.group for g in report.groups]
    completeness = completeness_table(report)
    assert len(completeness) == len(report.completeness)
    assert {f"nan_rate[{b}]" for b in report.batches} <= set(completeness.columns)
    corrections = corrections_table(report)
    n_evaluations = sum(len(r.evidence.get("evaluations", [])) for r in report.recommendations)
    assert n_evaluations and len(corrections) == n_evaluations
    assert {"bridge_residual_before", "bridge_residual_after", "rank", "harms"} <= set(corrections.columns)


def test_csvs_keep_their_header_when_nothing_was_evaluated(tmp_path, frame):
    qc = run_batch_qc(frame, batch_column="batch", evaluate=False)
    export_report(qc, tmp_path / "r", ("csv",))
    header = (tmp_path / "r" / CSV_NAMES["corrections"]).read_text(encoding="utf-8").splitlines()
    assert len(header) == 1 and header[0].startswith("group,method,rank")
    assert "No correction was evaluated" in render_report_html(qc)


def test_recommendations_markdown(report):
    text = recommendations_markdown(report)
    assert text.startswith("# Batch QC: 3 batches by batch")
    assert f"Overall: **{report.overall_grade}**" in text
    for number, rec in enumerate(report.recommendations, 1):
        assert f"## {number}. {rec.title}" in text
        if rec.cli:
            assert f"```\n{rec.cli}\n```" in text


@pytest.mark.parametrize("shell", ["powershell", "posix"])
def test_report_commands_name_the_shell_they_are_quoted_for(report, monkeypatch, shell):
    """On Windows the commands are quoted for PowerShell, which cmd.exe (the BFS2 Command Line shortcut) reads
    differently: the HTML and markdown say which shell each one is for; a POSIX shell needs no such label."""
    from bfs2.analytics.batch_qc import recommend

    monkeypatch.setattr(recommend, "COMMAND_SHELL", shell)
    commands = [rec.cli for rec in report.recommendations if rec.cli]
    assert commands
    text, document = recommendations_markdown(report), render_report_html(report)
    for command in commands:
        label = recommend.command_shell_label(command)
        assert (label is None) == (shell == "posix")
        heading = f"{label}:\n" if label else ""
        assert f"{heading}```\n{command}\n```" in text
        caption = f"{label}:" if label else "Command"
        assert f'<div class="code-caption">{caption}</div><pre><code>{html.escape(command)}</code>' in document


# ---------------------------------------------------------------------------- figures


def test_pairwise_shift_is_larger_for_the_shifted_group(report):
    figure = pairwise_shift_figure(report)
    assert figure is not None
    heatmap = figure["data"][0]
    rows = dict(zip(heatmap["y"], heatmap["z"], strict=True))
    assert heatmap["x"] == ["B0 vs B1", "B0 vs B2", "B1 vs B2"]
    assert min(rows["intensity:C0"]) > max(rows["morphology"])


def test_feature_box_figure_is_drawn_from_median_and_robust_sd():
    stat = FeatureStat(
        feature="f",
        group="intensity:C0",
        n=10,
        eps2=0.2,
        rsmd=None,
        ks_max=None,
        log2_median_ratio=None,
        median_shift_mad=None,
        scale_ratio=None,
        multiplicative=False,
        batch_median={"A": 10.0, "B": float("nan")},
        batch_mad={"A": 2.0, "B": 1.0},
    )
    figure = feature_box_figure(stat, ["A", "B", "C"])
    (box,) = figure["data"]  # B is not finite, C is missing
    assert box["name"] == "A"
    assert box["median"] == [10.0]
    assert box["q1"][0] == pytest.approx(10 - 0.6745 * 2) and box["q3"][0] == pytest.approx(10 + 0.6745 * 2)
    assert box["upperfence"][0] == pytest.approx(10 + (0.6745 + 1.5 * 2 * 0.6745) * 2)


def test_group_eps2_figure_draws_both_residuals_and_the_rubric_cutoffs(report):
    figure = group_eps2_figure(report)
    across, bridge = figure["data"]
    assert across["x"] == bridge["x"] == [g.group for g in report.groups]
    assert across["y"] == [g.eps2_median for g in report.groups]
    assert bridge["y"] == [g.bridge_residual for g in report.groups]
    assert [s["y0"] for s in figure["layout"]["shapes"]] == list(report.rubric.eps2)


def test_python_call_spells_out_the_exact_transform():
    rec = Recommendation(
        id="correct:intensity:C0",
        title="t",
        plain_text="p",
        action_kind="correct",
        method="combat",
        params={
            "columns": ["a", "b"],
            "batch_column": "dataset_id",
            "covariates": ["predicted_class"],
            "control_column": "Metadata_Treatment",
            "control_label": "DMSO",
        },
    )
    code = report_module._python_call(rec)
    assert code is not None
    assert '    ["a", "b"],\n' in code and "    'combat',\n    'dataset_id',\n" in code
    assert 'covariates=["predicted_class"]' in code
    assert "control_mask=frame['Metadata_Treatment'] == 'DMSO'" in code
    compile(code, "<recommendation>", "exec")
    assert report_module._python_call(replace(rec, action_kind="reprocess")) is None
    assert report_module._python_call(replace(rec, params={})) is None


def test_the_corrections_table_shows_eligibility_apart_from_rank(report):
    # evaluate_corrections ranks a harmful candidate too: rank 1 here is the correction the report refused.
    harmed = {
        "method": "robust_z",
        "group": "intensity:C0",
        "columns": ["a"],
        "rank": 1,
        "improved": True,
        "harms": ["iLISI fell 0.51 -> 0.17 (batches less mixed)"],
        "residual_metric": "bridge_residual",
        "before": {"bridge_residual": 0.15},
        "after": {"bridge_residual": 0.004},
    }
    safe = {**harmed, "method": "quantile", "rank": 2, "harms": []}
    flat = {**safe, "method": "ratio_median", "rank": 3, "improved": False}
    evidence = {"evaluations": [harmed, safe, flat]}
    refused = Recommendation("no_safe_correction:intensity:C0", "t", "x", "reprocess", evidence=evidence)
    section = report_module._corrections_section(replace(report, recommendations=(refused,)))
    table = next(b for b in section.blocks if isinstance(b, report_module.ReportTable))
    assert table.columns[:3] == ("Rank", "Recommendable", "Method")
    assert [row[:3] for row in table.rows] == [
        (1, False, "robust_z"),
        (2, True, "quantile"),
        (3, False, "ratio_median"),
    ]
    assert "Rank 1 is recommended" not in table.caption and "Rank only orders the candidates" in table.caption


def test_evaluation_figure_leaves_out_failed_candidates():
    good = {
        "method": "robust_z",
        "rank": 1,
        "residual_metric": "eps2_median",
        "before": {"eps2_median": 0.2, "classifier_skill": 0.5, "ilisi": 0.3},
        "after": {"eps2_median": 0.01, "classifier_skill": 0.05, "ilisi": 0.9},
    }
    failed = {"method": "combat", "rank": None, "error": "TypeError: boom", "before": {}, "after": {}}
    figure = evaluation_figure("intensity:C0", [failed, good])
    assert figure is not None
    assert [t["name"] for t in figure["data"]] == ["before", "robust_z (rank 1)"]
    assert figure["data"][0]["y"] == [0.2, 0.5, 0.3]
    assert figure["data"][0]["x"][0] == "median eps2 (lower is better)"
    assert evaluation_figure("intensity:C0", [failed]) is None


def test_pca_views_order_limit_and_notes(report, frame):
    figures, notes = pca_views(report, frame, cells_per_batch=50, max_groups=1)
    assert len(figures) == 2 and all(f.half for f in figures)
    assert any("more group(s) not drawn" in n for n in notes)
    worst = max(report.groups, key=lambda g: report_module._grade_rank(g))
    assert report_module.group_label(worst.group) in figures[0].figure["layout"]["title"]["text"]
    batch_traces = figures[0].figure["data"]
    assert sum(len(t["x"]) for t in batch_traces) == 150
    assert {t["type"] for t in batch_traces} == {"scatter"}
    with pytest.raises(ValueError, match="cells_per_batch must be >= 1"):
        pca_views(report, frame, cells_per_batch=0)


def test_pca_views_without_a_biology_column_say_so(report, frame):
    figures, notes = pca_views(report, frame.drop(columns=["predicted_class"]), cells_per_batch=50)
    assert len(figures) == min(len(report.groups), report_module.MAX_VIEW_GROUPS)
    assert any("coloured by batch only" in n for n in notes)


def test_biology_column_prefers_the_evaluation_column(report, frame):
    assert biology_column(report, frame) == "predicted_class"
    other = replace(report, params={**report.params, "evaluation_biology_column": None, "biology_columns": ["x", "y"]})
    assert biology_column(other, pd.DataFrame({"y": [1]})) == "y"
    assert biology_column(other, pd.DataFrame({"z": [1]})) is None


def test_capped_levels_fold_the_rare_ones_into_other():
    values = np.array([f"c{i}" for i in range(MAX_LEGEND_LEVELS + 3)] * 2 + ["c0"] + [None], dtype=object)
    labels, levels = report_module._capped_levels(values)
    assert len(levels) == MAX_LEGEND_LEVELS and levels[-1] == "other"
    assert (labels == "other").sum() > 0
    assert "c0" in levels


# ---------------------------------------------------------------------------- zip and paths


def test_zip_report_holds_every_file_and_never_overwrites(tmp_path, report):
    exported = export_report(report, tmp_path / "batch_qc_x", ("json", "md"))
    archive = zip_report(exported.directory)
    assert archive == tmp_path / "batch_qc_x.zip"
    with zipfile.ZipFile(archive) as handle:
        names = sorted(handle.namelist())
        assert names == ["batch_qc_x/provenance.json", "batch_qc_x/recommendations.md", "batch_qc_x/report.json"]
        assert json.loads(handle.read("batch_qc_x/report.json")) == report.to_dict()
    with pytest.raises(FileExistsError, match="never overwritten"):
        zip_report(exported.directory)
    with pytest.raises(ValueError, match="inside the directory it zips"):
        zip_report(exported.directory, exported.directory / "self.zip")
    with pytest.raises(FileNotFoundError, match="not a directory"):
        zip_report(tmp_path / "missing")


def test_zip_report_never_removes_an_archive_another_caller_created(tmp_path, report, monkeypatch):
    exported = export_report(report, tmp_path / "batch_qc_x", ("md",))
    target = tmp_path / "batch_qc_x.zip"
    real = zipfile.ZipFile

    def raced(path, mode, *args, **kwargs):
        Path(path).write_bytes(b"another caller's archive")  # created between the exists check and "x"
        return real(path, mode, *args, **kwargs)

    monkeypatch.setattr(report_module.zipfile, "ZipFile", raced)
    with pytest.raises(FileExistsError):
        zip_report(exported.directory)
    assert target.read_bytes() == b"another caller's archive"


def test_concurrent_exports_to_one_directory_never_remove_each_others_report(tmp_path, report, monkeypatch):
    # Two exports in the same second share default_report_dir's name; both pass the "new or empty" check.
    target = tmp_path / "20261113_101500"
    real = report_module.report_provenance
    inner: list[object] = []

    def competing(*args, **kwargs):
        if not inner:  # the first export, half way: a second one starts on the same directory
            inner.append(None)
            try:
                inner[0] = export_report(report, target, ("md",))
            except FileExistsError as exc:
                inner[0] = exc
            raise RuntimeError("render failed")
        return real(*args, **kwargs)

    monkeypatch.setattr(report_module, "report_provenance", competing)
    with pytest.raises(RuntimeError, match="render failed"):
        export_report(report, target, ("md",))
    assert isinstance(inner[0], FileExistsError)  # refused, so the failing export removes only its own files
    assert not target.exists()
    monkeypatch.setattr(report_module, "report_provenance", real)
    exported = export_report(report, target, ("md",))
    assert sorted(p.name for p in exported.directory.iterdir()) == ["recommendations.md"]


def test_an_export_that_lost_the_race_for_its_directory_writes_nothing(tmp_path, report, monkeypatch):
    target = tmp_path / "r"
    target.mkdir()
    real = Path.iterdir
    checked: list[Path] = []

    def stale(self):  # the "new or empty" check ran just before the other export claimed the directory
        if self == target and not checked:
            checked.append(self)
            return iter(())
        return real(self)

    monkeypatch.setattr(Path, "iterdir", stale)
    theirs = target / report_module.RECOMMENDATIONS_MD
    theirs.write_text("theirs", encoding="utf-8")  # the other export has finished
    with pytest.raises(FileExistsError, match="never overwritten"):
        export_report(report, target, ("md",))
    assert [p.name for p in real(target)] == [theirs.name]
    assert theirs.read_text(encoding="utf-8") == "theirs"
    theirs.unlink()
    claim = target / report_module._CLAIM_NAME
    claim.write_bytes(b"")  # the other export is still writing
    checked.clear()
    with pytest.raises(FileExistsError, match="Another export is writing"):
        export_report(report, target, ("md",))
    assert [p.name for p in real(target)] == [claim.name]


def test_bridge_units_name_their_plate(report):
    design = replace(
        report.design,
        bridges=(
            BridgeUnit("Metadata_Well", "A01", ("B0", "B1"), (50, 50), plate="P1"),
            BridgeUnit("Metadata_Well", "A01", ("B0", "B1"), (60, 60), plate="P2"),
        ),
    )
    plated = replace(report, design=design)
    assert "P1 A01 (B0, B1), P2 A01 (B0, B1)" in render_report_html(plated)
    section = report_module._design_section(plated)
    table = next(b for b in section.blocks if isinstance(b, report_module.ReportTable) and b.caption == "Bridge units.")
    assert [row[1] for row in table.rows] == ["P1 A01", "P2 A01"]


def test_default_report_dir_is_timestamped(tmp_path):
    assert default_report_dir(tmp_path, now=datetime(2026, 11, 12, 14, 5, 9)) == (
        tmp_path / "batch_qc_reports" / "20261112_140509"
    )
