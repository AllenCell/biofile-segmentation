"""``bfs data_viewer``: one project, several compared, or a saved workspace (P3-10).

Asserted through the console Fire actually routes, not ``BFS2CLI().data_viewer``
(a direct call proves nothing about reachability, CLAUDE.md).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import fire
import pytest

from bfs2.cli import _data_viewer_argv
from bfs2.cli_entry import BFS2Console
from bfs2.ui.dashboard.launch import parse_args

pytestmark = pytest.mark.unit


def test_data_viewer_argv_opens_one_project():
    # Native separators in ("D:\\p" on Windows; a backslash is not one on Linux CI), "/" out.
    argv = _data_viewer_argv(str(Path("D:/p")), "", "", session_id="s")
    assert argv[argv.index("--project-root") + 1] == "D:/p"
    assert parse_args(argv).project_root == "D:/p"


def test_data_viewer_argv_compares_several_projects_last_after_the_scalars():
    argv = _data_viewer_argv("", "D:/a;D:/b", "", chain="BR_Crop", mode="plate", session_id="s", port=8326, debug=True)
    assert argv[-3:] == ["--project-roots", "D:/a", "D:/b"]
    args = parse_args(argv)
    assert args.project_roots == ["D:/a", "D:/b"] and args.chain == "BR_Crop" and args.mode == "plate"
    assert args.port == 8326 and args.debug is True
    # Fire may hand a ';'-list back as a tuple; one root is a single project.
    assert _data_viewer_argv("", ("D:/a",), "", session_id="s")[-2:] == ["--project-root", "D:/a"]


def test_data_viewer_argv_opens_a_saved_workspace():
    assert parse_args(_data_viewer_argv("", "", "laser", session_id="s")).workspace == "laser"


@pytest.mark.parametrize(
    ("project", "roots", "workspace"),
    [("", "", ""), ("D:/p", "D:/a;D:/b", ""), ("D:/p", "", "w"), ("", "D:/a;D:/b", "w")],
)
def test_data_viewer_argv_needs_exactly_one_target(project, roots, workspace):
    with pytest.raises(ValueError, match="exactly one"):
        _data_viewer_argv(project, roots, workspace, session_id="s")


def test_bfs_data_viewer_routes_through_the_console_to_the_launcher():
    with patch("bfs2.ui.dashboard.launch.main", return_value=0) as launch_main:
        result = fire.Fire(BFS2Console(), command=["data_viewer", "--project_roots", "D:/a;D:/b", "--chain", "BR_Crop"])
    assert result == 0
    argv = launch_main.call_args.args[0]
    assert argv[-3:] == ["--project-roots", "D:/a", "D:/b"] and "BR_Crop" in argv
    assert argv[argv.index("--session-id") + 1]


def test_bfs_data_viewer_refuses_two_targets_without_launching(capsys):
    with patch("bfs2.ui.dashboard.launch.main") as launch_main:
        result = fire.Fire(BFS2Console(), command=["data_viewer", "D:/p", "--workspace", "w"])
    assert result == 1 and not launch_main.called
    assert "exactly one" in capsys.readouterr().out
