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
