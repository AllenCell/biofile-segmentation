"""Tests for the packaged alignment orchestration and QC record helpers.

These moved out of ``tests/test_tools/`` when the workflow moved from ``scripts/`` into ``bfs2``:
``scripts/`` is excluded from the wheel (``pyproject.toml``) and from coverage, so this logic was
both unreachable from an install and unmeasured by CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bfs2.preprocessing import alignment_qc as aqc
from bfs2.preprocessing import alignment_run as arun

pytestmark = pytest.mark.unit


def test_resolve_channels_auto_partitions_by_reference_camera():
    """640 shares the reference camera with TL, so neither is warped and 640 is the fit target
    (beads need a fluorescence channel). Everything else transforms, including names the role
    table has never seen."""
    ref, camera, moving = arun.resolve_channels(["Dummy", "TL", "405", "488", "560", "640"])
    assert ref == "640"
    assert sorted(camera) == ["640", "TL"]
    assert moving == ["405", "488", "560"]  # Dummy is a blank channel, excluded


def test_resolve_channels_honours_explicit_names_for_any_convention():
    """Names come from the microscope, so a site using its own vocabulary configures the split."""
    ref, camera, moving = arun.resolve_channels(
        ["Trans", "Blue", "Green", "Far Red"],
        ref_channel="Far Red",
        ref_camera_channels="Trans,Far Red",
    )
    assert (ref, sorted(camera), moving) == ("Far Red", ["Far Red", "Trans"], ["Blue", "Green"])


def test_resolve_channels_align_channels_narrows_the_moving_set():
    """--align-channels restricts what is transformed without changing the reference camera."""
    ref, _camera, moving = arun.resolve_channels(["TL", "405", "488", "640"], align_channels="488")
    assert (ref, moving) == ("640", ["488"])


def test_resolve_channels_fails_loud_on_unrecognized_names():
    """Custom naming with no config must name the params to set, not silently guess a reference."""
    with pytest.raises(ValueError, match="align_ref_camera_channels"):
        arun.resolve_channels(["Trans", "Blue", "Green", "Far Red"])


def _fake_summary(kind="affine"):
    """Minimal generate_channel_alignment summary shape for the record-writing helpers."""
    transform = (
        [[1.0, 0.0, 0.0, 0.5], [0.0, 1.02, 0.01, -1.5], [0.0, -0.01, 0.98, 2.25]]
        if kind == "affine"
        else [0.5, -1.5, 2.25]
    )
    result = {
        "transform": transform,
        "n_beads_matched": 42,
        "pre": {"median_um": 0.8, "p95": 1.2},
        "post": {"median_um": 0.1, "p95": 0.2},
        "ncc_pre": 0.4,
        "ncc_post": 0.9,
    }
    return {
        "channels": ["488"],
        "ref_channel": "640",
        "transform_kind": kind,
        "voxel_um": [0.5, 0.16, 0.16],
        "per_channel": {"488": {"result": result}},
    }


def test_transform_rows_records_the_affine_equation():
    """The fitted matrix is persisted, not just the residuals — one row per channel."""
    (row,) = arun.transform_rows("3500001234", _fake_summary("affine"))
    assert row["barcode"] == "3500001234"
    assert row["channel"] == "488"
    assert row["reference"] == "640"
    assert row["transform"] == "affine"
    assert row["a11"] == 1.02 and row["b2"] == 2.25  # linear part + translation column
    assert "dz" not in row  # translation-only columns stay blank for an affine


def test_transform_rows_records_a_translation_shift():
    (row,) = arun.transform_rows("bc", _fake_summary("translation"))
    assert (row["dz"], row["dy"], row["dx"]) == (0.5, -1.5, 2.25)
    assert "a00" not in row


def test_write_transform_csv_round_trips_the_matrix(tmp_path):
    """The CSV holds the same numbers the pipeline reads from the JSON."""
    import csv

    out = tmp_path / "channel_alignment.csv"
    arun.write_transform_csv(out, arun.transform_rows("bc", _fake_summary("affine")))
    with open(out, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert float(rows[0]["a11"]) == 1.02
    assert float(rows[0]["b2"]) == 2.25
    assert rows[0]["dz"] == ""  # one schema covers both kinds; N/A columns blank
    assert rows[0]["reference"] == "640"


def test_bead_qc_manifest_skips_regeneration_until_the_bead_image_changes(tmp_path):
    """QC depends only on the bead dataset, so it is written once and skipped thereafter."""
    beads = tmp_path / "beads.nd2"
    beads.write_bytes(b"x" * 32)
    qc_dir = tmp_path / "bead_qc"

    sig = aqc.bead_qc_signature(beads, ["488", "405"], "affine")
    assert aqc.bead_qc_is_current(qc_dir, sig) is False  # nothing written yet
    aqc.write_bead_qc_manifest(qc_dir, sig)
    assert aqc.bead_qc_is_current(qc_dir, sig) is True

    # A different channel set or transform is different QC.
    assert aqc.bead_qc_is_current(qc_dir, aqc.bead_qc_signature(beads, ["488"], "affine")) is False
    assert aqc.bead_qc_is_current(qc_dir, aqc.bead_qc_signature(beads, ["488", "405"], "translation")) is False

    # A changed bead image regenerates.
    beads.write_bytes(b"y" * 64)
    assert aqc.bead_qc_is_current(qc_dir, aqc.bead_qc_signature(beads, ["488", "405"], "affine")) is False


def test_bead_qc_is_current_tolerates_a_corrupt_manifest(tmp_path):
    """A truncated manifest means regenerate, not crash."""
    qc_dir = tmp_path / "bead_qc"
    qc_dir.mkdir()
    (qc_dir / aqc.BEAD_QC_MANIFEST).write_text("{not json")
    assert aqc.bead_qc_is_current(qc_dir, {"bead_path": "x"}) is False


def test_resolve_denoise_dir_prefers_the_crop_layout(tmp_path):
    """The crop layout wins when present; otherwise the plain denoise folder is used, so a project
    preprocessed with cropping disabled is still found (it used to be hardcoded to _Crop)."""
    (tmp_path / arun.DENOISE_FOLDER_NOCROP).mkdir()
    assert arun._resolve_denoise_dir(tmp_path).name == arun.DENOISE_FOLDER_NOCROP
    (tmp_path / arun.DENOISE_FOLDER).mkdir()
    assert arun._resolve_denoise_dir(tmp_path).name == arun.DENOISE_FOLDER


def test_sibling_crop_dirs_matches_the_denoise_dirs_crop_suffix(tmp_path):
    """Siblings are selected with the same crop suffix the denoise dir carries, and the denoise dir
    itself is never included."""
    for name in ("Raw_Crop", "BROffsetCorrected_Crop", arun.DENOISE_FOLDER, "Raw", "scratch"):
        (tmp_path / name).mkdir()
    dn = tmp_path / arun.DENOISE_FOLDER
    got = {d.name for d in arun._sibling_crop_dirs(tmp_path, dn)}
    assert got == {"Raw_Crop", "BROffsetCorrected_Crop"}


def test_sibling_crop_dirs_without_crop_suffix(tmp_path):
    """A project preprocessed without cropping still gets its plain outputs cropped to match."""
    for name in ("Raw", "BROffsetCorrected", arun.DENOISE_FOLDER_NOCROP, "notes"):
        (tmp_path / name).mkdir()
    dn = tmp_path / arun.DENOISE_FOLDER_NOCROP
    got = {d.name for d in arun._sibling_crop_dirs(tmp_path, dn)}
    assert got == {"Raw", "BROffsetCorrected"}


def _project(tmp_path, barcode="3500001234"):
    """A minimal processed project: params CSV + beads sidecar, enough for align_project."""
    proj = tmp_path / barcode
    (proj / "configs").mkdir(parents=True)
    (proj / "configs" / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\nch0_name,TL,io,\nch1_name,488,io,\nch2_name,640,io,\n"
        "voxel_xy_um,0.16,io,\nvoxel_z_um,0.5,io,\n"
    )
    beads = tmp_path / "beads.nd2"
    beads.write_bytes(b"beadstack")
    # json.dumps, not an f-string: on Windows `beads` is C:\Users\..., and a raw backslash makes an
    # invalid JSON escape (\U) that only fails on the Windows runner.
    (proj / f"{barcode}.beads_source.json").write_text(json.dumps({"linux": str(beads), "windows": str(beads)}))
    return proj, beads


def _stub_summary(ref="640", channels=("488",)):
    result = {
        "transform": [[1.0, 0.0, 0.0, 0.5], [0.0, 1.02, 0.0, -1.5], [0.0, 0.0, 0.98, 2.25]],
        "n_beads_matched": 40,
        "pre": {"median_um": 0.8, "p95": 1.2},
        "post": {"median_um": 0.1, "p95": 0.2},
        "ncc_pre": 0.4,
        "ncc_post": 0.9,
        "radial_pre": [],
        "radial_post": [],
    }
    return {
        "channels": list(channels),
        "ref_channel": ref,
        "transform_kind": "affine",
        "voxel_um": [0.5, 0.16, 0.16],
        "transforms": {c: {"type": "affine", "matrix": result["transform"], "reference": ref} for c in channels},
        "per_channel": {c: {"result": result, "aligned": object(), "moving": object()} for c in channels},
        "volumes": {ref: object()},
    }


def test_align_project_writes_both_records_and_renders_qc_once(tmp_path, monkeypatch):
    """The JSON is what the pipeline reads; the CSV is the human record. QC depends only on the
    bead dataset, so a second run must not re-render it."""
    proj, _beads = _project(tmp_path)
    monkeypatch.setattr(arun, "generate_channel_alignment", lambda *a, **k: _stub_summary())
    rendered: list[str] = []
    monkeypatch.setattr(arun, "save_slice_png", lambda vol, out: rendered.append(out.name))

    first = arun.align_project(proj, dry_run=True)
    assert first["ref_channel"] == "640"
    assert (proj / "configs" / "channel_alignment.csv").exists()
    assert first["qc_written"] is True
    assert rendered  # before/after/reference slices written
    assert first["applied"] is None  # dry_run touches no TIFFs

    rendered.clear()
    second = arun.align_project(proj, dry_run=True)
    assert second["qc_written"] is False  # manifest matches the unchanged bead image
    assert rendered == []


def test_align_project_regenerates_qc_when_the_bead_image_changes(tmp_path, monkeypatch):
    proj, beads = _project(tmp_path)
    monkeypatch.setattr(arun, "generate_channel_alignment", lambda *a, **k: _stub_summary())
    monkeypatch.setattr(arun, "save_slice_png", lambda vol, out: None)
    assert arun.align_project(proj, dry_run=True)["qc_written"] is True
    assert arun.align_project(proj, dry_run=True)["qc_written"] is False
    beads.write_bytes(b"a different bead stack entirely")
    assert arun.align_project(proj, dry_run=True)["qc_written"] is True


def test_align_project_honours_no_qc(tmp_path, monkeypatch):
    proj, _ = _project(tmp_path)
    monkeypatch.setattr(arun, "generate_channel_alignment", lambda *a, **k: _stub_summary())
    monkeypatch.setattr(arun, "save_slice_png", lambda vol, out: pytest.fail("QC must not render"))
    assert arun.align_project(proj, qc=False, dry_run=True)["qc_written"] is False


def test_align_project_fails_loud_without_a_bead_image(tmp_path):
    proj = tmp_path / "bc"
    (proj / "configs").mkdir(parents=True)
    (proj / "configs" / "processing_parameters.csv").write_text("Parameter,Value,Stage,Description\n")
    with pytest.raises(FileNotFoundError, match="bead calibration image"):
        arun.align_project(proj, dry_run=True)


def test_align_projects_continues_past_a_failing_barcode(tmp_path, monkeypatch):
    """One bad plate must not abort a batch — it is recorded and the rest still run."""
    good, _ = _project(tmp_path, "GOOD")
    bad = tmp_path / "BAD"
    (bad / "configs").mkdir(parents=True)
    (bad / "configs" / "processing_parameters.csv").write_text("Parameter,Value,Stage,Description\n")

    monkeypatch.setattr(arun, "generate_channel_alignment", lambda *a, **k: _stub_summary())
    monkeypatch.setattr(arun, "save_slice_png", lambda vol, out: None)
    result = arun.align_projects(tmp_path, dry_run=True)

    assert [p["barcode"] for p in result["projects"]] == ["GOOD"]
    assert [name for name, _err in result["failed"]] == ["BAD"]
    assert Path(result["report_path"]).exists()  # cross-barcode report still written
    assert good.name in Path(result["report_path"]).read_text()


def test_align_projects_raises_when_no_project_is_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="No processed projects"):
        arun.align_projects(tmp_path / "nothing-here")


def test_align_projects_rejects_an_unknown_transform(tmp_path):
    """The fit dispatches on ``kind == "affine"``, so anything else silently ran as translation
    while the report still recorded the typed value. The wrappers take it from a free-text prompt."""
    with pytest.raises(ValueError, match="Unknown transform 'afine'"):
        arun.align_projects(tmp_path, transform="afine")


def test_bfs_align_subcommand_exposes_the_documented_flags():
    """`bfs align` is the installed entry point — guard against a signature regression that would
    silently drop flags from the Fire-derived CLI."""
    import inspect

    from bfs2.cli_entry import BFS2Console

    params = set(inspect.signature(BFS2Console.align).parameters) - {"self"}
    assert {
        "project_root",
        "barcodes",
        "align_channels",
        "ref_channel",
        "ref_camera_channels",
        "transform",
        # Fire has no --no-<flag> negation, so the parameter itself is named `no_qc` to give the
        # wrappers one `--no-qc` spelling across both the console and `python -m align_channels`.
        "no_qc",
        "force_qc",
        "dry_run",
    } <= params


def test_bfs_align_accepts_the_no_qc_flag_the_wrappers_pass(monkeypatch):
    """The 9_align_channels wrappers pass `--no-qc` to the console. Fire rejects argparse-style
    `--no-<flag>` negation unless the parameter is literally named `no_qc`, so a rename back to
    `qc` would make the wrapper's Skip-QC answer abort the run with 'Could not consume arg'."""
    import fire

    from bfs2.cli_entry import BFS2Console
    from bfs2.preprocessing import alignment_run

    seen = {}

    def fake_align_projects(project_root, **kwargs):
        seen.update(kwargs)
        return {"projects": [], "failed": [], "report_path": "r.csv"}

    monkeypatch.setattr(alignment_run, "align_projects", fake_align_projects)
    fire.Fire(BFS2Console, command=["align", "--project-root", "/p", "--no-qc"])
    assert seen["qc"] is False


def test_alignment_qc_degrades_when_matplotlib_is_missing(tmp_path, monkeypatch):
    """matplotlib is not a core dependency, so a missing plotting stack must warn and skip rather
    than fail the alignment run."""
    import builtins

    real_import = builtins.__import__

    def no_matplotlib(name, *args, **kwargs):
        if name.startswith("matplotlib"):
            raise ImportError("no matplotlib")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_matplotlib)
    out = tmp_path / "slice.png"
    aqc.save_slice_png(__import__("numpy").zeros((3, 4, 4)), out)  # must not raise
    assert not out.exists()


def test_resolve_channels_error_lists_the_available_movable_channels():
    """The message is the only place a user learns their dataset's actual channel names, so the
    pre-filter set has to survive into it — reporting the post-filter (always empty) list makes the
    error useless exactly when it fires."""
    with pytest.raises(ValueError, match=r"movable \['405', '488', '560'\]"):
        arun.resolve_channels(["TL", "405", "488", "560", "640"], align_channels="777")
