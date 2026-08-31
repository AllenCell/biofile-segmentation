"""Launch logs must never overwrite each other.

A formatted timestamp is an identifier only by luck. Two launches landing in
the same clock tick both opened the same path with mode "w", and the second
truncated the first — losing exactly the crash log someone double-clicked the
button to capture.
"""

from __future__ import annotations

import pytest

from bfs2.utils.logging_setup import open_new_log_file


@pytest.mark.unit
def test_identical_timestamps_yield_distinct_files(tmp_path):
    names = []
    for _ in range(3):
        path, handle = open_new_log_file(tmp_path, "annotator_launch_", timestamp="20260813_120000_000000")
        handle.write("x")
        handle.close()
        names.append(path.name)

    assert len(set(names)) == 3, "a same-tick collision must not truncate the earlier log"
    assert names[0] == "annotator_launch_20260813_120000_000000.log"
    assert all(p.read_text() == "x" for p in tmp_path.iterdir())


@pytest.mark.unit
def test_the_directory_is_created(tmp_path):
    target = tmp_path / "nested" / "logs"
    path, handle = open_new_log_file(target, "napari_launch_")
    handle.close()

    assert path.parent == target
    assert path.exists()


@pytest.mark.unit
def test_the_handle_is_writable_and_utf8(tmp_path):
    path, handle = open_new_log_file(tmp_path, "x_")
    handle.write("café ✓")
    handle.close()

    assert path.read_text(encoding="utf-8") == "café ✓"


@pytest.mark.unit
def test_an_existing_file_is_never_reopened(tmp_path):
    first = tmp_path / "p_STAMP.log"
    first.write_text("original")

    path, handle = open_new_log_file(tmp_path, "p_", timestamp="STAMP")
    handle.close()

    assert path != first
    assert first.read_text() == "original", "exclusive creation, not truncation"
