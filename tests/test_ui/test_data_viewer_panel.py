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
