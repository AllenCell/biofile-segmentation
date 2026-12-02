"""Unit tests for the Data Viewer Streamlit launcher helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.ui.streamlit_app.pages.data_viewer_panel import build_dashboard_launch_args


@pytest.mark.unit
def test_launch_args_basic():
    args = build_dashboard_launch_args("/proj", [Path("/img")], [Path("/mask")], "tif", "sess1")
    assert args[:2] == ["-m", "bfs2.ui.dashboard.launch"]
    assert "--project-root" in args
    assert args[args.index("--project-root") + 1] == "/proj"
    assert args[args.index("--session-id") + 1] == "sess1"
    assert args[args.index("--source-type") + 1] == "tif"
    assert args[args.index("--image-dirs") + 1] == "/img"
    assert args[args.index("--mask-dirs") + 1] == "/mask"


@pytest.mark.unit
def test_launch_args_invalid_source_falls_back():
    args = build_dashboard_launch_args("/p", [], [], "bogus", "s")
    assert args[args.index("--source-type") + 1] == "tif"


@pytest.mark.unit
def test_launch_args_omits_empty_dirs():
    args = build_dashboard_launch_args("/p", [], [], "zarr", "s")
    assert "--image-dirs" not in args
    assert "--mask-dirs" not in args
    assert args[args.index("--source-type") + 1] == "zarr"


@pytest.mark.unit
def test_launch_args_multiple_dirs():
    args = build_dashboard_launch_args("/p", [Path("/a"), Path("/b")], [Path("/m")], "tif", "s")
    i = args.index("--image-dirs")
    assert args[i + 1] == "/a"
    assert args[i + 2] == "/b"


@pytest.mark.unit
def test_launch_args_omits_annotation_flags_by_default():
    # Default (annotation off) must produce the same argv as before — no leakage.
    args = build_dashboard_launch_args("/p", [Path("/img")], [Path("/m")], "tif", "s")
    assert "--annotation-mode" not in args
    assert "--annotation-classes" not in args
    assert "--annotation-save-name" not in args


@pytest.mark.unit
def test_launch_args_emits_annotation_flags_when_on():
    args = build_dashboard_launch_args(
        "/p",
        [Path("/img")],
        [Path("/m")],
        "tif",
        "s",
        annotation_mode=True,
        annotation_classes="healthy,apoptotic",
        annotation_save_name="myset",
        annotation_add_timestamp=False,
    )
    assert "--annotation-mode" in args
    assert args[args.index("--annotation-classes") + 1] == "healthy,apoptotic"
    assert args[args.index("--annotation-save-name") + 1] == "myset"
    assert args[args.index("--annotation-add-timestamp") + 1] == "0"


@pytest.mark.unit
def test_launch_args_annotation_flags_precede_nargs_dir_lists():
    # Scalar annotation flags must come BEFORE the nargs="*" dir lists so argparse
    # can't swallow a flag value into --image-dirs/--mask-dirs.
    args = build_dashboard_launch_args(
        "/p",
        [Path("/img")],
        [Path("/m")],
        "tif",
        "s",
        annotation_mode=True,
        annotation_classes="a,b",
    )
    assert args.index("--annotation-classes") < args.index("--image-dirs")
    assert args.index("--annotation-save-name") < args.index("--mask-dirs")


@pytest.mark.unit
def test_launch_args_annotation_on_without_classes_omits_classes_flag():
    args = build_dashboard_launch_args("/p", [], [], "tif", "s", annotation_mode=True, annotation_classes="")
    assert "--annotation-mode" in args
    assert "--annotation-classes" not in args  # empty -> no value flag
    assert "--annotation-save-name" in args


@pytest.mark.unit
def test_launch_args_emits_annotation_file_when_set():
    args = build_dashboard_launch_args(
        "/p",
        [Path("/img")],
        [Path("/m")],
        "tif",
        "s",
        annotation_mode=True,
        annotation_file="/p/annotations/prev.json",
    )
    assert args[args.index("--annotation-file") + 1] == "/p/annotations/prev.json"
    assert args.index("--annotation-file") < args.index("--image-dirs")


@pytest.mark.unit
def test_launch_args_omits_annotation_file_when_empty_or_off():
    on_no_file = build_dashboard_launch_args("/p", [], [], "tif", "s", annotation_mode=True)
    assert "--annotation-file" not in on_no_file
    off = build_dashboard_launch_args("/p", [], [], "tif", "s", annotation_file="/p/a.json")
    assert "--annotation-file" not in off  # annotation_mode off -> no annotation flags


@pytest.mark.unit
def test_launch_args_omits_debug_flag_by_default():
    args = build_dashboard_launch_args("/p", [], [], "tif", "s")
    assert "--debug" not in args


@pytest.mark.unit
def test_launch_args_emits_debug_flag_when_on():
    # --debug must precede the nargs="*" dir lists so argparse can't swallow it.
    args = build_dashboard_launch_args("/p", [Path("/img")], [Path("/m")], "tif", "s", debug=True)
    assert "--debug" in args
    assert args.index("--debug") < args.index("--image-dirs")


@pytest.mark.unit
def test_launch_args_compare_projects_after_every_scalar_flag():
    args = build_dashboard_launch_args(
        "/p", [Path("/img")], [], "tif", "s", project_roots=["C:\\a", "/b", "/b"], chain="BROffsetCorrected_Crop"
    )
    assert "--project-root" not in args
    roots_at = args.index("--project-roots")
    assert args[roots_at + 1 : roots_at + 3] == ["C:/a", "/b"]
    assert args[args.index("--chain") + 1] == "BROffsetCorrected_Crop"
    assert args.index("--chain") < roots_at < args.index("--image-dirs")
    # The launcher parses it back as a comparison of the two roots.
    from bfs2.ui.dashboard.launch import parse_args

    parsed = parse_args(args[2:])
    assert parsed.project_roots == ["C:/a", "/b"] and parsed.image_dirs == ["/img"]


@pytest.mark.unit
def test_launch_args_one_compared_project_is_a_single_project_launch():
    args = build_dashboard_launch_args("/p", [], [], "tif", "s", project_roots=["/p"], chain="X")
    assert args[args.index("--project-root") + 1] == "/p"
    assert "--project-roots" not in args and "--chain" not in args


@pytest.mark.unit
def test_comparison_home_matches_the_launched_viewer(tmp_path, monkeypatch):
    from bfs2.analytics.workspace import comparison_workspace
    from bfs2.ui.streamlit_app.pages import data_viewer_panel

    monkeypatch.setattr(data_viewer_panel, "workspaces_home", lambda: tmp_path / "ws")
    monkeypatch.setattr("bfs2.analytics.workspace.workspaces_home", lambda: tmp_path / "ws")
    roots = [tmp_path / "A", tmp_path / "B"]
    assert data_viewer_panel.comparison_home(roots) == comparison_workspace(roots).home()


@pytest.mark.unit
def test_compare_candidates_lists_sibling_projects_with_features(tmp_path):
    from bfs2.ui.streamlit_app.pages.data_viewer_panel import compare_candidates

    for name in ("A", "B"):
        (tmp_path / name / "features").mkdir(parents=True)
        (tmp_path / name / "features" / "BROffsetCorrected_Crop_features.csv").write_text("x\n1\n", encoding="utf-8")
    (tmp_path / "no_features").mkdir()
    found = compare_candidates(tmp_path, tmp_path / "B")
    assert found[0] == (tmp_path / "B").resolve().as_posix()
    assert set(found) == {(tmp_path / n).resolve().as_posix() for n in ("A", "B")}
    assert compare_candidates("", tmp_path / "B") == [(tmp_path / "B").resolve().as_posix()]
