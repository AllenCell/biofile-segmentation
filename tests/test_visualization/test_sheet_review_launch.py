"""Building and finding what the reviewer needs to be launched.

Three callers spawn it — the CLI, the annotator's button, the Streamlit tab —
so the command is built in one place. A flag added for one caller and missing
from the others is invisible until someone tries the feature from the wrong
entry point.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from bfs2.visualization.sheet_review_launch import (
    INDEX_FILENAME,
    build_reviewer_command,
    find_index_csvs,
)

# Repository root, so these guards do not depend on pytest's working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]


def _files(tmp_path):
    index = tmp_path / "v" / INDEX_FILENAME
    index.parent.mkdir(parents=True)
    index.write_text("scene_id,object_id\n")
    annotations = tmp_path / "annotations.json"
    annotations.write_text("{}")
    return index, annotations


@pytest.mark.unit
class TestBuildCommand:
    def test_the_minimum_is_the_two_required_paths(self, tmp_path):
        index, annotations = _files(tmp_path)
        cmd = build_reviewer_command(index, annotations)

        assert cmd[:4] == [sys.executable, "-u", "-m", "bfs2.scripts.launch_sheet_reviewer"]
        assert "--index_csv" in cmd and "--annotations_file" in cmd
        # Nothing optional leaks in: each absent flag is what disables a feature
        # cleanly rather than half-enabling it.
        for flag in ("--raw_dir", "--mask_dir", "--project_root", "--reviewer"):
            assert flag not in cmd

    def test_unbuffered_so_a_crash_log_is_not_truncated(self, tmp_path):
        """Redirected stdout is block-buffered; the lost tail is the useful part."""
        index, annotations = _files(tmp_path)
        assert "-u" in build_reviewer_command(index, annotations)

    def test_paths_are_resolved_not_relative(self, tmp_path, monkeypatch):
        """Streamlit, the annotator and a shell each start somewhere different."""
        index, annotations = _files(tmp_path)
        monkeypatch.chdir(tmp_path)
        cmd = build_reviewer_command(Path("v") / INDEX_FILENAME, Path("annotations.json"))
        assert Path(cmd[cmd.index("--index_csv") + 1]).is_absolute()
        assert Path(cmd[cmd.index("--annotations_file") + 1]).is_absolute()

    def test_data_sources_enable_the_napari_button(self, tmp_path):
        index, annotations = _files(tmp_path)
        cmd = build_reviewer_command(index, annotations, raw_dir=tmp_path, mask_dir=tmp_path)
        assert "--raw_dir" in cmd and "--mask_dir" in cmd

    def test_voxel_size_rides_along_with_a_data_source(self, tmp_path):
        """Anisotropy is derived from it, and it means nothing without the data."""
        index, annotations = _files(tmp_path)
        assert "--voxel_z" not in build_reviewer_command(index, annotations, voxel_z=0.9)
        with_data = build_reviewer_command(index, annotations, mask_dir=tmp_path, voxel_z=0.9)
        assert with_data[with_data.index("--voxel_z") + 1] == "0.9"

    def test_reseg_arguments_are_passed_when_given(self, tmp_path):
        index, annotations = _files(tmp_path)
        cmd = build_reviewer_command(
            index,
            annotations,
            project_root=tmp_path,
            segmented_variant="v_3d_flows",
            params_csv=annotations,
            seg_model="cpsam",
            gpu_device=1,
        )
        assert cmd[cmd.index("--segmented_variant") + 1] == "v_3d_flows"
        assert cmd[cmd.index("--seg_model") + 1] == "cpsam"
        assert cmd[cmd.index("--gpu_device") + 1] == "1"

    def test_gpu_device_zero_is_passed_not_dropped(self, tmp_path):
        """0 is a real device id; a falsy check would silently drop it."""
        index, annotations = _files(tmp_path)
        cmd = build_reviewer_command(index, annotations, project_root=tmp_path, gpu_device=0)
        assert cmd[cmd.index("--gpu_device") + 1] == "0"

    def test_the_command_matches_the_launchers_parser(self, tmp_path):
        """Every flag emitted must be one the reviewer actually accepts."""
        from bfs2.scripts.launch_sheet_reviewer import build_parser

        index, annotations = _files(tmp_path)
        cmd = build_reviewer_command(
            index,
            annotations,
            reviewer="me",
            raw_dir=tmp_path,
            mask_dir=tmp_path,
            project_root=tmp_path,
            segmented_variant="v",
            params_csv=annotations,
            seg_model="cpsam",
            gpu_device=0,
        )
        # Parsing raises SystemExit on an unknown flag, so this is the real check.
        args = build_parser().parse_args(cmd[4:])
        assert args.index_csv and args.annotations_file and args.segmented_variant == "v"


@pytest.mark.unit
class TestFindIndexCsvs:
    def test_it_finds_exports_at_any_depth(self, tmp_path):
        for name in ("contact_sheets/setA", "contact_sheets/setB/nested"):
            path = tmp_path / name / INDEX_FILENAME
            path.parent.mkdir(parents=True)
            path.write_text("x")
        assert len(find_index_csvs(tmp_path)) == 2

    def test_newest_first(self, tmp_path):
        """The export just made is the one being reviewed."""
        import os
        import time

        older = tmp_path / "old" / INDEX_FILENAME
        newer = tmp_path / "new" / INDEX_FILENAME
        for path in (older, newer):
            path.parent.mkdir(parents=True)
            path.write_text("x")
        os.utime(older, (time.time() - 500, time.time() - 500))

        assert find_index_csvs(tmp_path)[0] == newer

    def test_a_missing_directory_is_empty_not_an_error(self, tmp_path):
        assert find_index_csvs(tmp_path / "nope") == []

    def test_other_csvs_are_ignored(self, tmp_path):
        (tmp_path / "corrections.csv").write_text("x")
        assert find_index_csvs(tmp_path) == []


@pytest.mark.unit
class TestLaunchersAreWiredUp:
    """A reviewer reachable only by typing a CLI command does not get used."""

    def test_the_annotator_has_a_review_button(self):
        source = (REPO_ROOT / "bfs2/visualization/annotation_widget.py").read_text(encoding="utf-8")
        assert "Review contact sheets" in source
        assert "build_reviewer_command" in source
        # And it remembers the export just made, so the button needs no typing.
        assert "_last_sheet_index" in source

    def test_the_streamlit_page_has_a_launcher(self):
        source = (REPO_ROOT / "bfs2/ui/streamlit_app/pages/classification.py").read_text(encoding="utf-8")
        assert "_render_sheet_reviewer_panel" in source
        assert "Launch Sheet Reviewer" in source

    def test_all_three_callers_use_the_shared_builder(self):
        """Three hand-rolled commands drift three ways."""
        for path in (
            "bfs2/cli.py",
            "bfs2/visualization/annotation_widget.py",
            "bfs2/ui/streamlit_app/pages/classification.py",
        ):
            source = (REPO_ROOT / path).read_text(encoding="utf-8")
            assert "build_reviewer_command" in source, f"{path} builds its own command"
            assert "launch_sheet_reviewer" not in source.replace("bfs2.scripts.launch_sheet_reviewer", ""), (
                f"{path} references the module directly"
            )
