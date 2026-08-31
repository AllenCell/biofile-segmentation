"""``bfs profile-timing`` must profile every file and scene it was asked for.

The command is the only surface scientists will use to check whether a
timelapse's real interval matches the one its metadata declares, so a file that
cannot be profiled has to be reported and skipped -- never allowed to abort the
sweep over the rest of the folder.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from bfs2.io.timelapse_timing import StackTiming, TimelapseTimingProfile


def _profile(path: str, scene: int) -> TimelapseTimingProfile:
    return TimelapseTimingProfile(
        path=path,
        scene=scene,
        num_timepoints=2,
        num_scenes=2,
        num_channels=1,
        num_z=2,
        nominal_interval_s=600.0,
        stacks=[
            StackTiming(timepoint=0, start_s=0.0, duration_s=20.0, interval_s=None),
            StackTiming(timepoint=1, start_s=615.0, duration_s=21.0, interval_s=615.0),
        ],
    )


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch):
    """A BFS2CLI whose file access is stubbed out: every file holds 2 scenes."""
    import bfs2.io.timelapse_timing as timelapse_timing
    from bfs2.cli import BFS2CLI

    monkeypatch.setattr(timelapse_timing, "scene_indices", lambda path: [0, 1])
    monkeypatch.setattr(timelapse_timing, "profile_timing", lambda path, scene=0: _profile(path, scene))
    return BFS2CLI()


@pytest.mark.unit
def test_profile_timing_directory_profiles_every_file(cli, tmp_path: Path, capsys):
    """Test that a directory is swept for timelapse files rather than treated as one file."""
    for name in ("a.nd2", "b.nd2"):
        (tmp_path / name).touch()
    (tmp_path / "notes.txt").touch()

    cli.profile_timing(str(tmp_path))

    out = capsys.readouterr().out
    assert "a.nd2" in out and "b.nd2" in out
    assert "notes.txt" not in out


@pytest.mark.unit
def test_profile_timing_scene_all_profiles_every_scene(cli, tmp_path: Path, capsys):
    """Test that ``--scene all`` covers each scene, since only some may lag."""
    nd2 = tmp_path / "a.nd2"
    nd2.touch()

    cli.profile_timing(str(nd2), scene="all")

    out = capsys.readouterr().out
    assert "[scene 0 of 2]" in out
    assert "[scene 1 of 2]" in out


@pytest.mark.unit
def test_profile_timing_skips_scene_not_in_file(cli, tmp_path: Path, capsys):
    """Test that a scene the file does not hold is reported, not profiled as if it did."""
    nd2 = tmp_path / "a.nd2"
    nd2.touch()

    cli.profile_timing(str(nd2), scene="5")

    out = capsys.readouterr().out
    assert "scene 5 not present" in out


@pytest.mark.unit
@pytest.mark.parametrize("scene", ["-1", "0,-2"])
def test_profile_timing_skips_a_negative_scene(cli, tmp_path: Path, capsys, scene: str):
    """Test that a negative scene is refused, not passed down to be wrapped.

    Negative indices resolve against the end of the frame-time array, so an
    unguarded ``--scene -1`` prints a complete report built from other frames.
    """
    nd2 = tmp_path / "a.nd2"
    nd2.touch()

    cli.profile_timing(str(nd2), scene=scene)

    out = capsys.readouterr().out
    assert "not present" in out
    assert "[scene -1" not in out and "[scene -2" not in out


@pytest.mark.unit
def test_profile_timing_unreadable_scene_selector_is_refused(cli, tmp_path: Path, capsys):
    """Test that a typo in --scene stops the run instead of meaning "all".

    ``_parse_scene_indices`` answers None for both "all" and garbage, so without
    this guard ``--scene abc`` would quietly profile every scene.
    """
    nd2 = tmp_path / "a.nd2"
    nd2.touch()

    cli.profile_timing(str(nd2), scene="abc")

    out = capsys.readouterr().out
    assert "Could not read --scene" in out
    assert "[scene 0" not in out


@pytest.mark.unit
def test_profile_timing_writes_csv_rows(cli, tmp_path: Path):
    """Test that the CSV carries one row per timepoint per profiled scene."""
    nd2 = tmp_path / "a.nd2"
    nd2.touch()
    out_csv = tmp_path / "reports" / "timing.csv"

    cli.profile_timing(str(nd2), scene="0,1", output_csv=str(out_csv))

    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert len(rows) == 4, "2 timepoints x 2 scenes"
    assert {r["scene"] for r in rows} == {"0", "1"}
    assert rows[1]["interval_s"] == "615.0"


@pytest.mark.unit
def test_profile_timing_unprofilable_file_does_not_stop_the_sweep(
    cli, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    """Test that one bad file is reported while the rest of the folder is still profiled."""
    import bfs2.io.timelapse_timing as timelapse_timing

    def _profile_or_raise(path: str, scene: int = 0) -> TimelapseTimingProfile:
        if Path(path).name == "broken.nd2":
            raise ValueError("chunkmap is truncated")
        return _profile(path, scene)

    monkeypatch.setattr(timelapse_timing, "profile_timing", _profile_or_raise)
    for name in ("broken.nd2", "good.nd2"):
        (tmp_path / name).touch()

    cli.profile_timing(str(tmp_path), scene="0")

    out = capsys.readouterr().out
    assert "broken.nd2: failed to profile (ValueError: chunkmap is truncated)" in out
    assert "good.nd2" in out


@pytest.mark.unit
def test_profile_timing_file_without_acquisition_times_is_reported(
    cli, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    """Test that a file with no per-frame times says so instead of printing an empty report."""
    import bfs2.io.timelapse_timing as timelapse_timing

    monkeypatch.setattr(timelapse_timing, "profile_timing", lambda path, scene=0: None)
    nd2 = tmp_path / "a.nd2"
    nd2.touch()

    cli.profile_timing(str(nd2))

    assert "no per-frame acquisition times recorded" in capsys.readouterr().out


@pytest.mark.unit
def test_profile_timing_directory_profiles_both_formats(cli, tmp_path: Path, capsys):
    """Test that a mixed folder profiles Nikon and Zeiss files in one sweep."""
    for name in ("nikon.nd2", "zeiss.czi"):
        (tmp_path / name).touch()

    cli.profile_timing(str(tmp_path), scene="0")

    out = capsys.readouterr().out
    assert "nikon.nd2" in out and "zeiss.czi" in out


@pytest.mark.unit
def test_profile_timing_unsupported_file_names_the_supported_formats(cli, tmp_path: Path, capsys):
    """Test that an unreadable format is refused clearly instead of failing inside a parser."""
    tif = tmp_path / "a.tif"
    tif.touch()

    cli.profile_timing(str(tif))

    assert "reads .nd2 and .czi files" in capsys.readouterr().out


def _write_filelist(path: Path, rows: list[dict[str, object]], fields: list[str] | None = None) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.mark.unit
def test_profile_timing_reads_paths_from_a_filelist(cli, tmp_path: Path, capsys):
    """Test that a CSV of paths is profiled, so a cohort needs no shell loop."""
    _write_filelist(
        tmp_path / "manifest.csv",
        [{"file_path": str(tmp_path / "a.nd2")}, {"file_path": str(tmp_path / "b.czi")}],
    )

    cli.profile_timing(str(tmp_path / "manifest.csv"), scene="0")

    out = capsys.readouterr().out
    assert "2 file(s) to profile (2 from 'file_path')" in out
    assert "a.nd2" in out and "b.czi" in out


@pytest.mark.unit
def test_profile_timing_filelist_keeps_urls_intact(cli, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    """Test that a remote path reaches the profiler byte-for-byte.

    ``Path("https://host/key.nd2")`` stringifies back as ``https:/host/key.nd2``
    -- one slash -- so a target that round-trips through ``Path`` is silently
    corrupted into an unreachable URL.
    """
    import bfs2.io.timelapse_timing as timelapse_timing

    url = "https://s3.us-west-2.amazonaws.com/production.files.allencell.org/dbe/9f1/experiment.nd2"
    seen: list[str] = []
    monkeypatch.setattr(
        timelapse_timing, "profile_timing", lambda path, scene=0: seen.append(path) or _profile(path, scene)
    )
    _write_filelist(tmp_path / "manifest.csv", [{"file_path": url}])

    cli.profile_timing(str(tmp_path / "manifest.csv"), scene="0")

    assert seen == [url], f"the URL reached the profiler as {seen!r}"
    assert "experiment.nd2" in capsys.readouterr().out


@pytest.mark.unit
def test_profile_timing_filelist_deduplicates_scene_rows(cli, tmp_path: Path, capsys):
    """Test that a per-scene file list profiles each file once, not once per row."""
    nd2 = str(tmp_path / "a.nd2")
    _write_filelist(
        tmp_path / "filelist.csv",
        [{"path": nd2, "scene_index": 0}, {"path": nd2, "scene_index": 1}, {"path": nd2, "scene_index": 2}],
    )

    cli.profile_timing(str(tmp_path / "filelist.csv"), scene="0")

    out = capsys.readouterr().out
    assert "1 file(s) to profile (1 from 'path')" in out
    assert out.count("[scene 0 of 2]") == 1


@pytest.mark.unit
def test_profile_timing_filelist_honors_the_selected_column(cli, tmp_path: Path, capsys):
    """Test that an unselected row is skipped, as the pipeline stages do.

    ``selected`` round-trips through Excel as the strings "TRUE"/"FALSE", where
    the naive bool() cast makes every row truthy.
    """
    _write_filelist(
        tmp_path / "filelist.csv",
        [
            {"path": str(tmp_path / "wanted.nd2"), "selected": "TRUE"},
            {"path": str(tmp_path / "skipped.nd2"), "selected": "FALSE"},
        ],
    )

    cli.profile_timing(str(tmp_path / "filelist.csv"), scene="0")

    out = capsys.readouterr().out
    assert "wanted.nd2" in out
    assert "skipped.nd2" not in out


@pytest.mark.unit
def test_profile_timing_filelist_prefers_the_local_share_path(cli, tmp_path: Path, capsys):
    """Test that a row with both paths is read off VAST, not streamed from S3.

    Both columns name the same file; the share is far faster, so the S3 URL is
    only a fallback.
    """
    _write_filelist(
        tmp_path / "manifest.csv",
        [
            {
                "file_path": "https://s3.example/slow.nd2",
                "File Path (Local VAST)": "/allen/programs/allencell/data/proj0/fast.nd2",
            }
        ],
    )

    cli.profile_timing(str(tmp_path / "manifest.csv"), scene="0")

    out = capsys.readouterr().out
    assert "1 from 'File Path (Local VAST)'" in out
    assert "fast.nd2" in out
    assert "slow.nd2" not in out


@pytest.mark.unit
def test_profile_timing_filelist_falls_back_to_s3_per_row(cli, tmp_path: Path, capsys):
    """Test that a row with no VAST path still profiles, from its URL.

    FMS leaves the local path empty for files whose content-store leaf never
    materialized on /allen, so within one manifest some rows come off the share
    and others must stream.
    """
    _write_filelist(
        tmp_path / "manifest.csv",
        [
            {"File Path (Local VAST)": "/allen/programs/on_share.nd2", "file_path": "https://s3.example/a.nd2"},
            {"File Path (Local VAST)": "", "file_path": "https://s3.example/only_remote.nd2"},
        ],
    )

    cli.profile_timing(str(tmp_path / "manifest.csv"), scene="0")

    out = capsys.readouterr().out
    assert "2 file(s) to profile" in out
    assert "1 from 'File Path (Local VAST)'" in out and "1 from 'file_path'" in out
    assert "on_share.nd2" in out and "only_remote.nd2" in out


@pytest.mark.unit
def test_profile_timing_filelist_path_column_override_pins_the_source(cli, tmp_path: Path, capsys):
    """Test that --path-column overrides the local-first preference."""
    _write_filelist(
        tmp_path / "manifest.csv",
        [
            {
                "file_path": "https://s3.example/wanted.nd2",
                "File Path (Local VAST)": "/allen/programs/allencell/unwanted.nd2",
            }
        ],
    )

    cli.profile_timing(str(tmp_path / "manifest.csv"), path_column="file_path", scene="0")

    out = capsys.readouterr().out
    assert "wanted.nd2" in out
    assert "unwanted.nd2" not in out


@pytest.mark.unit
def test_profile_timing_filelist_vast_path_is_normalized_for_the_platform(
    cli, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Test that a share path reaches the reader in the form this platform mounts.

    A manifest writes /allen/... posix-style, which resolves nowhere on Windows;
    the UNC form does.
    """
    import bfs2.cli as cli_module
    import bfs2.io.timelapse_timing as timelapse_timing

    seen: list[str] = []
    monkeypatch.setattr(
        timelapse_timing, "profile_timing", lambda path, scene=0: seen.append(path) or _profile(path, scene)
    )
    _write_filelist(tmp_path / "manifest.csv", [{"File Path (Local VAST)": "/allen/programs/allencell/a.nd2"}])

    monkeypatch.setattr(cli_module.sys, "platform", "win32")
    cli.profile_timing(str(tmp_path / "manifest.csv"), scene="0")
    assert seen == ["\\\\allen\\programs\\allencell\\a.nd2".replace("\\\\", "\\\\")], seen


@pytest.mark.unit
def test_profile_timing_filelist_without_a_path_column_is_refused(cli, tmp_path: Path, capsys):
    """Test that a CSV with no usable path column names what it expected."""
    _write_filelist(tmp_path / "manifest.csv", [{"barcode": "3500008044", "notes": "x"}])

    cli.profile_timing(str(tmp_path / "manifest.csv"))

    out = capsys.readouterr().out
    assert "No path column found" in out
    assert "scene_path, path, file_path, input_path" in out


@pytest.mark.unit
def test_profile_timing_filelist_unknown_override_column_is_refused(cli, tmp_path: Path, capsys):
    """Test that a misspelled --path-column is reported, not silently ignored."""
    _write_filelist(tmp_path / "manifest.csv", [{"file_path": str(tmp_path / "a.nd2")}])

    cli.profile_timing(str(tmp_path / "manifest.csv"), path_column="Local Path")

    out = capsys.readouterr().out
    assert "'Local Path' not in the CSV" in out
    assert "a.nd2" not in out


@pytest.mark.unit
def test_profile_timing_filelist_skips_rows_that_are_not_timelapses(cli, tmp_path: Path, capsys):
    """Test that non-image rows are counted and skipped rather than attempted."""
    _write_filelist(
        tmp_path / "manifest.csv",
        [
            {"file_path": str(tmp_path / "a.nd2")},
            {"file_path": str(tmp_path / "notes.txt")},
            {"file_path": ""},
        ],
    )

    cli.profile_timing(str(tmp_path / "manifest.csv"), scene="0")

    out = capsys.readouterr().out
    assert "1 file(s) to profile" in out
    assert "skipped 1 row(s)" in out
    assert "notes.txt" not in out


@pytest.mark.unit
def test_profile_timing_filelist_with_no_usable_rows_says_so(cli, tmp_path: Path, capsys):
    """Test that a manifest holding no timelapses reports that, not silence."""
    _write_filelist(tmp_path / "manifest.csv", [{"file_path": str(tmp_path / "notes.txt")}])

    cli.profile_timing(str(tmp_path / "manifest.csv"))

    assert "no .nd2 or .czi paths to profile" in capsys.readouterr().out


@pytest.mark.unit
def test_profile_timing_empty_directory_reports_nothing_found(cli, tmp_path: Path, capsys):
    """Test that a folder holding no timelapse files says so rather than failing silently."""
    cli.profile_timing(str(tmp_path))

    assert "No .nd2 or .czi files found" in capsys.readouterr().out


@pytest.mark.unit
def test_profile_timing_writes_an_html_report(cli, tmp_path: Path, capsys):
    """Test that --report-html renders a report for the files just profiled."""
    nd2 = tmp_path / "a.nd2"
    nd2.touch()
    report = tmp_path / "reports" / "timing.html"

    cli.profile_timing(str(nd2), report_html=str(report))

    assert "a.nd2" in report.read_text(encoding="utf-8")
    assert f"Wrote report to {report}" in capsys.readouterr().out


@pytest.mark.unit
def test_profile_timing_saved_rows_csv_is_rendered_without_reprofiling(
    cli, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    """Test that a CSV of saved rows is re-read instead of profiling the files again."""
    import bfs2.io.timelapse_timing as timelapse_timing

    nd2 = tmp_path / "a.nd2"
    nd2.touch()
    rows_csv = tmp_path / "timing.csv"
    cli.profile_timing(str(nd2), output_csv=str(rows_csv))

    def _fail(*args, **kwargs):  # pragma: no cover - the test fails if it runs
        raise AssertionError("saved rows must not be re-profiled")

    monkeypatch.setattr(timelapse_timing, "profile_timing", _fail)
    monkeypatch.setattr(timelapse_timing, "scene_count", _fail)
    report = tmp_path / "timing.html"

    cli.profile_timing(str(rows_csv), report_html=str(report))

    out = capsys.readouterr().out
    assert "1 saved profile(s)" in out
    assert "a.nd2" in report.read_text(encoding="utf-8")


@pytest.mark.unit
def test_profile_timing_filelist_is_not_mistaken_for_saved_rows(cli, tmp_path: Path, capsys):
    """Test that a file list still profiles its files rather than being read as rows."""
    nd2 = tmp_path / "a.nd2"
    nd2.touch()
    filelist = _write_filelist(tmp_path / "files.csv", [{"file_path": str(nd2)}])

    cli.profile_timing(str(filelist))

    out = capsys.readouterr().out
    assert "1 file(s) to profile" in out
    assert "saved profile(s)" not in out
