"""Tests for bfs2/tools/process_and_train.py — headless batch -> optional label-free training."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from bfs2.tools import batch_norm as bn
from bfs2.tools import process_and_train as pat

pytestmark = pytest.mark.unit


def _filelist_text(rows: int) -> str:
    return "path,selected,scenes\n" + "".join(f"/f{i}.nd2,True,{i}\n" for i in range(rows))


def _build_plate(root: Path, barcode: str, *, rows: int = 3) -> None:
    """Canonical BFS-GUI layout: configs/processing_parameters.csv + paths_csv/file_list.csv."""
    d = root / barcode
    (d / "configs").mkdir(parents=True)
    (d / "paths_csv").mkdir(parents=True)
    (d / "configs" / "processing_parameters.csv").write_text("Parameter,Value\nnuclei_channel_index,3\n")
    (d / "paths_csv" / "file_list.csv").write_text(_filelist_text(rows))


def _build_plate_variant(root: Path, barcode: str, *, variant: str = "windows", rows: int = 3) -> None:
    """Legacy fms-tool layout: <barcode>.processing_parameters.csv + <variant>/<barcode>.csv."""
    d = root / barcode
    (d / variant).mkdir(parents=True)
    (d / f"{barcode}.processing_parameters.csv").write_text("Parameter,Value\nnuclei_channel_index,3\n")
    (d / variant / f"{barcode}.csv").write_text(_filelist_text(rows))


def test_resolve_projects_finds_built_plates(tmp_path):
    _build_plate(tmp_path, "3500008771")
    _build_plate(tmp_path, "3500008806")
    (tmp_path / "not_a_plate").mkdir()  # no params/filelist -> skipped
    got = {p.barcode for p in pat.resolve_projects(tmp_path, ["all"])}
    assert got == {"3500008771", "3500008806"}


def test_resolve_projects_accepts_plate_folder_directly(tmp_path):
    # User pointed at the plate folder itself (…/project/<barcode>), not its parent.
    _build_plate(tmp_path, "3500008771")
    got = pat.resolve_projects(tmp_path / "3500008771", ["3500008771"])
    assert [p.barcode for p in got] == ["3500008771"]
    # and 'all' works too from the plate folder
    assert [p.barcode for p in pat.resolve_projects(tmp_path / "3500008771", ["all"])] == ["3500008771"]


def test_resolve_projects_skips_reserved_run_dirs(tmp_path):
    _build_plate(tmp_path, "3500008771")
    # a run-type output dir under the same root must NOT be treated as a barcode
    _build_plate(tmp_path / "no_batch_norm", "3500008771")
    got = {p.barcode for p in pat.resolve_projects(tmp_path, ["all"])}
    assert got == {"3500008771"}  # no_batch_norm skipped


def test_prepare_run_dir_copies_scaffolding(tmp_path):
    _build_plate(tmp_path, "3500008771")
    template = tmp_path / "3500008771"
    dest = pat.prepare_run_dir(template, tmp_path / "no_batch_norm")
    assert dest == tmp_path / "no_batch_norm" / "3500008771"
    assert (dest / "configs" / "processing_parameters.csv").exists()
    assert (dest / "paths_csv" / "file_list.csv").exists()


def test_prepare_run_dir_guarantees_canonical_from_variant_layout(tmp_path):
    # Legacy fms-tool build (root params + windows/<bc>.csv, no configs/ or paths_csv/file_list.csv):
    # the run dir must STILL come out GUI-reloadable (configs + paths_csv/file_list.csv present).
    _build_plate_variant(tmp_path, "3500008771", variant="windows", rows=3)
    template = tmp_path / "3500008771"
    dest = pat.prepare_run_dir(template, tmp_path / "no_batch_norm", variant="windows")
    assert (dest / "configs" / "processing_parameters.csv").exists()
    assert (dest / "paths_csv" / "file_list.csv").exists()
    # the derived file_list.csv is the windows variant content (same 16-col format)
    assert (dest / "paths_csv" / "file_list.csv").read_text() == _filelist_text(3)


def test_ensure_run_dir_canonical_reports_missing_when_nothing_to_derive(tmp_path):
    dest = tmp_path / "no_batch_norm" / "3500008771"
    dest.mkdir(parents=True)
    missing = pat.ensure_run_dir_canonical(dest, tmp_path / "3500008771", "3500008771", "windows")
    assert set(missing) == {"configs/processing_parameters.csv", "paths_csv/file_list.csv"}


def test_prepare_run_dir_scaffold_from_source(tmp_path):
    _build_plate(tmp_path, "3500008771")
    src = tmp_path / "no_batch_norm" / "3500008771"
    (src / "configs").mkdir(parents=True)
    (src / "paths_csv").mkdir(parents=True)
    (src / "configs" / "processing_parameters.csv").write_text("Parameter,Value\ndenoise_method,Constant\n")
    (src / "paths_csv" / "file_list.csv").write_text("path,selected\n/a.nd2,True\n")
    dest = pat.prepare_run_dir(tmp_path / "3500008771", tmp_path / "batch_norm", scaffold_from=src)
    got = {r[0]: r[1] for r in __import__("csv").reader((dest / "configs" / "processing_parameters.csv").open())}
    assert got["denoise_method"] == "Constant"  # inherited from the no_batch_norm run


def test_resolve_projects_canonical_layout_uses_configs_and_paths_csv(tmp_path):
    _build_plate(tmp_path, "3500008771")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    assert ref.params_csv == tmp_path / "3500008771" / "configs" / "processing_parameters.csv"
    assert ref.filelist == tmp_path / "3500008771" / "paths_csv" / "file_list.csv"


def test_resolve_projects_falls_back_to_variant_layout(tmp_path):
    _build_plate_variant(tmp_path, "3500008771")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    assert ref.filelist == tmp_path / "3500008771" / "windows" / "3500008771.csv"


def test_resolve_projects_filters_and_orders_by_barcodes(tmp_path):
    for bc in ("3500008771", "3500008806", "3500008807"):
        _build_plate(tmp_path, bc)
    got = [p.barcode for p in pat.resolve_projects(tmp_path, ["3500008807", "3500008771"])]
    assert got == ["3500008807", "3500008771"]  # order follows the request


def test_limit_selected_marks_first_n_true():
    rows = [["path", "selected", "scenes"], ["a", "True", "0"], ["b", "True", "1"], ["c", "True", "2"]]
    out = pat.limit_selected(rows, 2)
    assert [r[1] for r in out[1:]] == ["True", "True", "False"]


def test_limit_selected_zero_is_noop():
    rows = [["path", "selected"], ["a", "True"], ["b", "True"]]
    assert pat.limit_selected(rows, 0) == rows


def test_write_limited_filelist_is_non_destructive(tmp_path):
    _build_plate(tmp_path, "3500008771", rows=4)
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    original = ref.filelist.read_text()
    out = pat.write_limited_filelist(ref.filelist, 2)
    assert out.name == "file_list.limited2.csv" and out.parent.name == "limited" and out != ref.filelist
    assert ref.filelist.read_text() == original  # original untouched
    selected = [ln.split(",")[1] for ln in out.read_text().splitlines()[1:]]
    assert selected == ["True", "True", "False", "False"]


def test_write_limited_filelist_zero_returns_original(tmp_path):
    _build_plate(tmp_path, "3500008771")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    assert pat.write_limited_filelist(ref.filelist, 0) == ref.filelist


def test_set_params_value_updates_existing_and_appends_missing(tmp_path):
    _build_plate(tmp_path, "3500008771")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    pat.set_params_value(ref.params_csv, "nuclei_channel_index", "9")  # existing -> updated
    pat.set_params_value(ref.params_csv, "cp3_python", r"C:\x\python.exe")  # missing -> appended
    rows = {r[0]: r[1] for r in __import__("csv").reader(ref.params_csv.open())}
    assert rows["nuclei_channel_index"] == "9"
    assert rows["cp3_python"] == r"C:\x\python.exe"


def test_activate_params_variant_copies_to_canonical(tmp_path):
    d = tmp_path / "3500008771"
    (d / "configs").mkdir(parents=True)
    (d / "configs" / "processing_parameters.csv").write_text("Parameter,Value\ndenoise_method,Dynamic\n")
    (d / "configs" / "processing_parameters_batch_norm.csv").write_text("Parameter,Value\ndenoise_method,Constant\n")
    assert pat.activate_params_variant(d, "batch_norm") is True
    canonical = {r[0]: r[1] for r in __import__("csv").reader((d / "configs" / "processing_parameters.csv").open())}
    assert canonical["denoise_method"] == "Constant"


def test_activate_params_variant_default_is_noop(tmp_path):
    d = tmp_path / "3500008771"
    (d / "configs").mkdir(parents=True)
    (d / "configs" / "processing_parameters.csv").write_text("Parameter,Value\ndenoise_method,Dynamic\n")
    assert pat.activate_params_variant(d, "default") is False


def test_activate_params_variant_missing_variant_is_noop(tmp_path):
    d = tmp_path / "3500008771"
    (d / "configs").mkdir(parents=True)
    (d / "configs" / "processing_parameters.csv").write_text("Parameter,Value\ndenoise_method,Dynamic\n")
    assert pat.activate_params_variant(d, "batch_norm") is False  # variant file absent


def test_apply_cp3_python_sets_python_and_env_type(tmp_path):
    _build_plate(tmp_path, "3500008771")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    pat.apply_cp3_python(ref, r"D:\BFS\.venv-cp3\Scripts\python.exe")
    rows = {r[0]: r[1] for r in __import__("csv").reader(ref.params_csv.open())}
    assert rows["cp3_python"] == r"D:\BFS\.venv-cp3\Scripts\python.exe"
    assert rows["cp3_env_type"] == "venv"


def _csv_rows(params_csv):
    return list(__import__("csv").reader(params_csv.open()))


def test_apply_classifier_sets_model_file_with_classify_metadata(tmp_path):
    _build_plate(tmp_path, "3500008771")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    pat.apply_classifier(ref, r"D:\models\mitotic_rf.pkl")
    rows = _csv_rows(ref.params_csv)
    cls = next(r for r in rows if r and r[0] == "cls_model_file")
    assert cls[1] == r"D:\models\mitotic_rf.pkl"
    assert cls[2] == "classify"  # appended row tagged classify, not denoise
    assert not any(r and r[0] == "cls_model_type" for r in rows)  # model_type=None -> untouched


def test_apply_classifier_type_only_leaves_model_file_untouched(tmp_path):
    _build_plate(tmp_path, "3500008771")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    pat.apply_classifier(ref, model_type="svm")  # type supplied, model omitted
    rows = _csv_rows(ref.params_csv)
    assert not any(r and r[0] == "cls_model_file" for r in rows)  # model_file=None -> untouched
    cls_type = next(r for r in rows if r and r[0] == "cls_model_type")
    assert cls_type[1] == "svm"
    assert cls_type[2] == "classify"  # appended row tagged classify, not denoise


def test_apply_classifier_empty_model_clears_model_file(tmp_path):
    _build_plate(tmp_path, "3500008771")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    pat.apply_classifier(ref, r"D:\m.pkl")  # first set a model
    pat.apply_classifier(ref, "")  # explicit empty -> clear so classify trains a new model
    rows = {r[0]: r[1] for r in _csv_rows(ref.params_csv)}
    assert rows["cls_model_file"] == ""


def test_apply_classifier_is_idempotent(tmp_path):
    _build_plate(tmp_path, "3500008771")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    pat.apply_classifier(ref, "/m/gb.pkl", "gradient_boost")
    pat.apply_classifier(ref, "/m/gb2.pkl", "gradient_boost")  # re-apply updates in place
    csv_rows = _csv_rows(ref.params_csv)
    assert sum(1 for r in csv_rows if r and r[0] == "cls_model_file") == 1  # updated, not duplicated
    assert sum(1 for r in csv_rows if r and r[0] == "cls_model_type") == 1
    rows = {r[0]: r[1] for r in csv_rows}
    assert rows["cls_model_file"] == "/m/gb2.pkl"
    assert rows["cls_model_type"] == "gradient_boost"


def test_build_batch_argv_includes_gpu_and_stages(tmp_path):
    _build_plate(tmp_path, "3500008771")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    argv = pat.build_batch_argv(ref, stages="preprocess,segment", gpu=True)
    assert argv[:2] == ["bfs", "batch"]
    assert "--gpu" in argv and "preprocess,segment" in argv


def test_normalize_stages_reorders_to_canonical():
    # classify typed after track must be pulled back before it — bfs batch runs stages in order,
    # and classify must precede track for phenotype-based track splitting.
    assert (
        pat.normalize_stages("preprocess,segment,features,track,postprocess,classify")
        == "preprocess,segment,features,classify,track,postprocess"
    )


def test_normalize_stages_drops_unknown_and_dedupes(capsys):
    assert pat.normalize_stages("segment, foo ,SEGMENT,track") == "segment,track"
    assert "foo" in capsys.readouterr().err  # warned once about the unknown token


def test_normalize_stages_canonical_input_roundtrips():
    s = "preprocess,segment,features,classify,track,plugins,postprocess"
    assert pat.normalize_stages(s) == s


def test_main_rejects_stage_list_that_normalizes_to_empty(tmp_path, capsys):
    rc = pat.main(["--project-root", str(tmp_path), "--barcodes", "x", "--stages", "bogus"])
    assert rc == 2  # fails before the per-plate loop; never invokes bfs batch with empty --stages
    assert "No recognized pipeline stages" in capsys.readouterr().err


def test_main_stamps_classifier_model_into_plate_params(tmp_path, monkeypatch):
    _build_plate(tmp_path, "3500008771")

    class _Done:
        returncode = 0

    monkeypatch.setattr(pat.subprocess, "run", lambda *a, **k: _Done())  # don't shell out to bfs batch
    rc = pat.main(
        [
            "--project-root",
            str(tmp_path),
            "--barcodes",
            "3500008771",
            "--stages",
            "segment",
            "--classifier-model",
            "/models/mitotic_rf.pkl",
        ]
    )
    assert rc == 0
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    rows = {r[0]: r[1] for r in _csv_rows(ref.params_csv)}
    assert rows["cls_model_file"] == "/models/mitotic_rf.pkl"


def test_build_beaker_spec_argv_uses_beaker_filelist(tmp_path):
    _build_plate(tmp_path, "3500008771")
    d = tmp_path / "3500008771"
    (d / "beaker").mkdir()
    (d / "beaker" / "3500008771.csv").write_text("path,selected\ns3://x/a.nd2,True\n")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    argv = pat.build_beaker_spec_argv(
        ref,
        stages="preprocess,segment",
        cluster="ai2/c",
        budget="ai2/b",
        gpu_count=8,
        gpu_type="h100",
        num_nodes=1,
        spec_path=tmp_path / "s.yaml",
    )
    assert argv[:3] == ["bfs", "beaker", "spec"]
    assert str(d / "beaker" / "3500008771.csv") in argv  # S3 filelist, not the canonical
    assert "--cluster" in argv and "ai2/c" in argv


def test_beaker_filelist_falls_back_to_canonical(tmp_path):
    _build_plate(tmp_path, "3500008771")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    assert pat.beaker_filelist(ref) == ref.filelist  # no beaker/ dir -> canonical


def test_build_beaker_submit_argv():
    spec = Path("/x/s.yaml")
    argv = pat.build_beaker_submit_argv(spec, "ai2/ws")
    # str(Path(...)) is OS-native ("\\x\\s.yaml" on Windows) — assert against what the
    # function actually produces so the test is not tied to POSIX separators.
    assert argv == ["bfs", "beaker", "submit", str(spec), "--workspace", "ai2/ws"]


# --- optimize denoise contrast (2-pass) --------------------------------------


def _write_float_stats(
    project_dir: Path,
    ch: int,
    samples,
    *,
    with_input: bool = True,
    msp99: float | None = None,
    histogram: dict | None = None,
) -> None:
    """Write per-scene denoise ``float_stats_ch{ch}.json`` sidecars (one per (p99, mode, in999)).

    ``msp99`` adds ``input_stats.median_slice_p99`` (the debris-robust raw_max base batch_norm
    prefers); ``histogram`` adds the OUTPUT histogram that drives the P99.99 out_max override."""
    dn = project_dir / "preprocessed" / bn.STEP_FOLDERS["denoise"]
    for i, (p99, mode, in999) in enumerate(samples):
        scene = dn / f"00{i}_x_S0"
        scene.mkdir(parents=True, exist_ok=True)
        d: dict = {"p99": p99, "mode": mode}
        if with_input:
            d["input_stats"] = {"p99.9": in999}
            if msp99 is not None:
                d["input_stats"]["median_slice_p99"] = msp99
        if histogram is not None:
            d["histogram"] = histogram
        (scene / f"float_stats_ch{ch}.json").write_text(json.dumps({str(ch): d}))


def test_compute_optimize_contrast_edits_from_sidecars(tmp_path):
    proj = tmp_path / "3500008771"
    _write_float_stats(proj, 3, [(0.4, 0.02, 684.0), (0.6, 0.04, 720.0)])
    edits = pat.compute_optimize_contrast_edits(proj, {"nuclei": 3}, headroom=0.2)
    assert edits["const_ch3_out_min"] == "0.03"  # median(0.02, 0.04)
    # No histogram -> out_max falls back to OUTPUT p99 x (1 + headroom): median(0.4, 0.6) * 1.2.
    assert edits["const_ch3_out_max"] == f"{0.5 * 1.2:.6g}"
    # raw_max = nuclei mult (3.13) x input base; no median_slice_p99 -> p99.9 base median(684, 720).
    assert edits["const_ch3_raw_max"] == str(round(3.13 * 702.0))
    assert edits["denoise_method"] == "Constant Rescaling"


def test_compute_optimize_contrast_edits_matches_batch_norm_defaults(tmp_path):
    """out_max at OUTPUT P99.99 (from the histogram) and raw_max = mult x median-per-slice-p99,
    the recast 7_batch_norm.bat produces — NOT the P99/input-p99.9 recast the old path used."""
    proj = tmp_path / "3500008771"
    # counts put 99.98% of mass in the low bin so the 99.99th percentile lands on the high bin (0.9).
    hist = {"counts": [9998, 2], "bin_centers": [0.3, 0.9]}
    _write_float_stats(proj, 3, [(0.3, 0.02, 900.0)], msp99=500.0, histogram=hist)
    edits = pat.compute_optimize_contrast_edits(proj, {"nuclei": 3}, headroom=0.2)
    assert edits["const_ch3_out_max"] == f"{0.9 * 1.2:.6g}"  # P99.99 (0.9), NOT p99 (0.3)
    assert edits["const_ch3_raw_max"] == str(round(3.13 * 500.0))  # mult x median_slice_p99, NOT p99.9


def test_compute_optimize_contrast_edits_cyto_uses_higher_mult(tmp_path):
    """The cyto role gets the larger raw_max multiplier (5.87), matching batch_norm's per-role default."""
    proj = tmp_path / "3500008771"
    _write_float_stats(proj, 0, [(0.4, 0.02, 300.0)], msp99=500.0)
    edits = pat.compute_optimize_contrast_edits(proj, {"cyto": 0}, headroom=0.2)
    assert edits["const_ch0_raw_max"] == str(round(5.87 * 500.0))


def test_compute_optimize_contrast_edits_no_sidecars_is_empty(tmp_path):
    assert pat.compute_optimize_contrast_edits(tmp_path / "nope", {"nuclei": 3}, headroom=0.2) == {}


def test_compute_optimize_contrast_edits_skips_channel_without_input_stats(tmp_path):
    proj = tmp_path / "3500008771"
    _write_float_stats(proj, 3, [(0.4, 0.02, 0.0)], with_input=False)  # no input_stats -> raw_max NaN
    assert pat.compute_optimize_contrast_edits(proj, {"nuclei": 3}, headroom=0.2) == {}


def test_apply_const_ch_edits_updates_existing_and_appends_missing(tmp_path):
    p = tmp_path / "processing_parameters.csv"
    p.write_text(
        "Parameter,Value,Stage,Desc\ndenoise_method,Dynamic Rescaling,denoise,x\nconst_ch3_out_max,0.1,denoise,x\n"
    )
    pat.apply_const_ch_edits(
        p, {"const_ch3_out_max": "0.6", "const_ch3_out_min": "0.03", "denoise_method": "Constant Rescaling"}
    )
    d = {r[0]: r[1] for r in csv.reader(p.open()) if r}
    assert d["const_ch3_out_max"] == "0.6"  # existing -> updated
    assert d["denoise_method"] == "Constant Rescaling"  # existing -> updated
    assert d["const_ch3_out_min"] == "0.03"  # missing -> appended


def test_should_run_pass_b_true_when_const_ch_present():
    assert pat.should_run_pass_b({"const_ch3_out_max": "1", "denoise_method": "Constant Rescaling"}) is True


def test_should_run_pass_b_false_without_const_ch():
    assert pat.should_run_pass_b({}) is False
    assert pat.should_run_pass_b({"denoise_method": "Constant Rescaling"}) is False


class _RC:
    def __init__(self, rc):
        self.returncode = rc


def test_optimize_contrast_no_sidecars_completes_full_stages(tmp_path, monkeypatch):
    """With --optimize-contrast the first pass runs preprocess only; when there are no usable
    sidecars, Pass B must still run the FULL stages (un-optimized) so the plate isn't left with
    only preprocess output."""
    _build_plate(tmp_path, "3500008771")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    monkeypatch.setattr(pat, "compute_optimize_contrast_edits", lambda *a, **k: {})  # no sidecars
    calls: list[list[str]] = []
    monkeypatch.setattr(pat.subprocess, "run", lambda cmd, **k: calls.append(list(cmd)) or _RC(0))
    ok = pat._run_optimize_contrast_pass(
        ref, stages="preprocess,segment,features", gpu=False, filelist=ref.filelist, headroom=0.2
    )
    assert ok is True  # fallback full-stage processing succeeded
    assert any("segment" in " ".join(c) for c in calls)  # ran the remaining stages, not just preprocess


def test_optimize_contrast_no_sidecars_returns_false_on_failure(tmp_path, monkeypatch):
    """A failed fallback re-process returns False so main() can skip the (incomplete) plate."""
    _build_plate(tmp_path, "3500008771")
    ref = pat.resolve_projects(tmp_path, ["all"])[0]
    monkeypatch.setattr(pat, "compute_optimize_contrast_edits", lambda *a, **k: {})
    monkeypatch.setattr(pat.subprocess, "run", lambda cmd, **k: _RC(1))
    assert (
        pat._run_optimize_contrast_pass(
            ref, stages="preprocess,segment", gpu=False, filelist=ref.filelist, headroom=0.2
        )
        is False
    )


def test_reset_preprocessed_tree_removes_and_reports(tmp_path):
    proj = tmp_path / "3500008771"
    (proj / "preprocessed" / "BROffsetCorrected_Crop" / "s0").mkdir(parents=True)
    assert pat.reset_preprocessed_tree(proj) is True
    assert not (proj / "preprocessed").exists()


def test_reset_preprocessed_tree_clears_checkpoints_and_downstream(tmp_path):
    """The reset MUST remove .checkpoints/ (else bfs batch's per-file checkpoint skip makes the
    optimize-contrast re-denoise a no-op) and the downstream stage outputs (invalidated by the new
    recast) — not just preprocessed/."""
    proj = tmp_path / "3500008771"
    for sub in (".checkpoints/preprocess", "preprocessed/x", "segmented/x", "features/x", "tracked/x"):
        (proj / sub).mkdir(parents=True)
    (proj / "configs").mkdir()  # scaffolding must be preserved
    assert pat.reset_preprocessed_tree(proj) is True
    for sub in (".checkpoints", "preprocessed", "segmented", "features", "tracked"):
        assert not (proj / sub).exists(), f"{sub} should be removed"
    assert (proj / "configs").exists()  # scaffolding kept


def test_reset_preprocessed_tree_noop_when_absent(tmp_path):
    assert pat.reset_preprocessed_tree(tmp_path / "3500008771") is False


# ---------------------------------------------------------------------------
# --optimize-contrast-scope: plate (default) vs position
# ---------------------------------------------------------------------------


def test_optimize_contrast_scope_defaults_to_plate():
    args = pat._parser().parse_args(["--project-root", "x"])
    assert args.optimize_contrast_scope == "plate"


def test_optimize_contrast_scope_accepts_position():
    args = pat._parser().parse_args(
        ["--project-root", "x", "--optimize-contrast", "--optimize-contrast-scope", "position"]
    )
    assert args.optimize_contrast_scope == "position"


def _stub_reprocess(monkeypatch):
    """Neutralize the Pass-B re-run (reset tree + bfs batch subprocess) so the test only exercises
    the recast-write branch of ``_run_optimize_contrast_pass``."""
    monkeypatch.setattr(pat, "reset_preprocessed_tree", lambda *_a, **_k: True)
    monkeypatch.setattr(pat, "build_batch_argv", lambda *_a, **_k: ["bfs", "batch"])
    monkeypatch.setattr(pat, "resolve_bfs_argv", lambda cmd: cmd)

    class _R:
        returncode = 0

    monkeypatch.setattr(pat.subprocess, "run", lambda *_a, **_k: _R())


def test_run_optimize_contrast_pass_position_writes_filelist_and_clears_csv(tmp_path, monkeypatch):
    """scope='position' writes each position's recast as per-row filelist columns (same key names)
    and clears the plate const_ch keys in the params CSV; scope routing lives in the pass runner."""
    import pandas as pd

    from bfs2.config.params_io import load_params_csv

    barcode = "3500008771"
    proj_dir = tmp_path / barcode
    (proj_dir / "configs").mkdir(parents=True)
    (proj_dir / "paths_csv").mkdir(parents=True)
    params_csv = proj_dir / "configs" / "processing_parameters.csv"
    params_csv.write_text(
        "Parameter,Value,Stage,Description\n"
        "nuclei_channel_index,3,segmentation,\n"
        "const_ch3_raw_max,2000,denoise,\n"
        "const_ch3_out_min,0.01,denoise,\n"
        "const_ch3_out_max,0.5,denoise,\n"
    )
    raw = str(tmp_path / "expA.nd2")
    filelist = proj_dir / "paths_csv" / "file_list.csv"
    pd.DataFrame(
        [{"path": raw, "scene_index": 0, "selected": True}, {"path": raw, "scene_index": 1, "selected": True}]
    ).to_csv(filelist, index=False)
    # Two positions with DIFFERENT sidecar stats -> different per-row recasts.
    dn = proj_dir / "preprocessed" / bn.STEP_FOLDERS["denoise"]
    for si, (p99, mode, in999, msp99) in ((0, (0.4, 0.02, 600.0, 500.0)), (1, (0.8, 0.05, 900.0, 800.0))):
        scene = dn / f"expA_S{si}"
        scene.mkdir(parents=True)
        (scene / "float_stats_ch3.json").write_text(
            json.dumps({"3": {"p99": p99, "mode": mode, "input_stats": {"p99.9": in999, "median_slice_p99": msp99}}})
        )

    project = pat.ProjectRef(barcode, proj_dir, params_csv, filelist)
    _stub_reprocess(monkeypatch)
    ok = pat._run_optimize_contrast_pass(
        project, stages="preprocess", gpu=False, filelist=filelist, headroom=0.2, scope="position"
    )
    assert ok is True

    df = pd.read_csv(filelist, keep_default_na=False, na_values=[""], dtype=str)
    for key in ("const_ch3_out_min", "const_ch3_out_max", "const_ch3_raw_max"):
        assert key in df.columns
    assert df.loc[0, "const_ch3_out_max"] != df.loc[1, "const_ch3_out_max"]  # per-position variation
    params = load_params_csv(params_csv)
    assert "const_ch3_out_max" not in params  # CSV keys cleared -> value lives only in the filelist
    assert params["denoise_method"] == "Constant Rescaling"


def test_run_optimize_contrast_pass_plate_writes_params_csv(tmp_path, monkeypatch):
    """scope='plate' (default) still writes ONE median recast into the params CSV and never touches
    the filelist."""
    barcode = "3500008771"
    proj_dir = tmp_path / barcode
    (proj_dir / "configs").mkdir(parents=True)
    (proj_dir / "paths_csv").mkdir(parents=True)
    params_csv = proj_dir / "configs" / "processing_parameters.csv"
    params_csv.write_text("Parameter,Value,Stage,Description\nnuclei_channel_index,3,segmentation,\n")
    filelist = proj_dir / "paths_csv" / "file_list.csv"
    filelist.write_text(_filelist_text(2))
    _write_float_stats(proj_dir, 3, [(0.4, 0.02, 600.0), (0.8, 0.05, 900.0)], msp99=500.0)

    project = pat.ProjectRef(barcode, proj_dir, params_csv, filelist)
    _stub_reprocess(monkeypatch)
    ok = pat._run_optimize_contrast_pass(
        project, stages="preprocess", gpu=False, filelist=filelist, headroom=0.2, scope="plate"
    )
    assert ok is True
    d = {r[0]: r[1] for r in csv.reader(params_csv.open()) if r}
    assert d["const_ch3_out_max"]  # plate recast landed in the params CSV
    # The filelist is untouched in plate mode (no per-row const_ch columns).
    assert "const_ch3_out_max" not in filelist.read_text()


def test_build_train_argv_joins_projects_and_keeps_seg_eval(tmp_path):
    _build_plate(tmp_path, "3500008771")
    _build_plate(tmp_path, "3500008806")
    refs = pat.resolve_projects(tmp_path, ["all"])
    argv = pat.build_train_argv(
        "labelfree_train.py",
        refs,
        init_nuclei="n.ckpt",
        init_cell="c.ckpt",
        compartments="nuclei,cell",
        scope="per-barcode",
        n_epochs=5,
        test_split=0.2,
        output_dir="training",
        gpu_devices="0,1",
    )
    spec = argv[argv.index("--projects") + 1]
    assert "3500008771=" in spec and "3500008806=" in spec
    assert "--no-seg-eval" not in argv  # seg-eval (report vs FL ground truth) stays ON
    assert "--n-epochs" in argv and "5" in argv


def test_build_train_argv_forwards_extra_args_for_cli_parity(tmp_path):
    """Unknown training flags (cnr_gate*, oversample_fraction, ...) are appended verbatim so the
    process+train run path stays at parity with a direct bfs train_labelfree_select call."""
    _build_plate(tmp_path, "3500008771")
    refs = pat.resolve_projects(tmp_path, ["all"])
    extra = ["--cnr-gate", "--cnr-gate-min", "5", "--oversample-fraction", "0.3"]
    argv = pat.build_train_argv(
        "labelfree_train.py",
        refs,
        init_nuclei="n.ckpt",
        init_cell="c.ckpt",
        compartments="nuclei,cell",
        scope="per-barcode",
        n_epochs=100,
        test_split=0.2,
        output_dir="training",
        gpu_devices="0,1",
        extra_args=extra,
    )
    # extras appended verbatim, after the declared args, in order.
    assert argv[-len(extra) :] == extra


def test_main_forwards_unknown_flags_as_train_passthrough(tmp_path, monkeypatch, capsys):
    """process_and_train.main uses parse_known_args so unknown flags become train passthrough
    (feature parity) instead of erroring out."""
    _build_plate(tmp_path, "3500008771")
    # No plates match -> main returns before processing, but parse_known_args must not reject the
    # unknown --cnr-gate flag (the disparity being fixed).
    rc = pat.main(
        [
            "--project-root",
            str(tmp_path),
            "--barcodes",
            "does-not-exist",
            "--cnr-gate",
            "--oversample-fraction",
            "0.3",
        ]
    )
    out = capsys.readouterr().out
    assert "forwarding to labelfree_train.py: --cnr-gate --oversample-fraction 0.3" in out
    assert rc != 0  # no matching plate -> non-zero, but the unknown flags did NOT crash argparse


@pytest.mark.parametrize(
    "method,expected",
    [
        ("Constant (self-calibrated)", True),
        ("selfcal", True),
        ("Constant Rescaling", False),
        ("Dynamic", False),
        ("", False),
    ],
)
def test_is_selfcal_method(method, expected):
    assert pat._is_selfcal_method(method) is expected


@pytest.mark.parametrize(
    "submit_rc,expect_rc,expect_processed",
    [
        (0, 0, True),  # submit succeeded -> plate counts as processed
        (1, 1, False),  # submit failed -> plate must NOT count as processed
    ],
)
def test_beaker_submit_failure_does_not_count_the_plate_as_processed(
    tmp_path, monkeypatch, capsys, submit_rc, expect_rc, expect_processed
):
    """A failing `bfs beaker submit` must not be reported as an emitted spec.

    `subprocess.run` for the submit was called with no return-code check, so a
    plate whose job was never queued still landed in `processed` and the tool
    exited 0 claiming the spec was emitted. Any wrapper gating on that exit
    code (the .bat installers, the process-datasets watcher) then moved on to
    training against jobs that do not exist.
    """
    _build_plate(tmp_path, "3500008771")

    calls: list[list[str]] = []

    class _Completed:
        def __init__(self, rc: int) -> None:
            self.returncode = rc

    def fake_run(argv, *a, **kw):
        calls.append(list(argv))
        # `bfs beaker spec ...` succeeds; `bfs beaker submit ...` uses the param.
        return _Completed(submit_rc if "submit" in argv else 0)

    monkeypatch.setattr(pat.subprocess, "run", fake_run)
    monkeypatch.setattr(pat, "resolve_bfs_argv", lambda argv: list(argv))

    rc = pat.main(
        [
            "--project-root",
            str(tmp_path),
            "--barcodes",
            "3500008771",
            "--target",
            "beaker",
            "--beaker-submit",
            "--beaker-workspace",
            "ai2/ws",
        ]
    )

    assert any("submit" in c for c in calls), "the submit subprocess should have been attempted"
    out = capsys.readouterr()
    assert rc == expect_rc
    if expect_processed:
        assert "Emitted 1 beaker spec(s)" in out.out
    else:
        assert "beaker submit failed for 3500008771 (exit 1)" in out.err
        assert "Emitted" not in out.out
