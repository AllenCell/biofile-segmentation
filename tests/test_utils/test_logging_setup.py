"""One Streamlit session must produce one JSONL, not a pile of empty ones.

``configure_logging`` runs on EVERY rerun. Minting a fresh timestamped filename
each time scattered a session's events across dozens of files — nearly all of
them 0 KB — so the on-disk event log was useless exactly when it was needed to
diagnose a live GUI problem.
"""

from __future__ import annotations

import logging
import sys

import pytest

# Module scope: the file-handler behaviour under test only exists on the
# structlog path, and the autouse fixture below touches that module too.
pytest.importorskip("structlog")


@pytest.fixture(autouse=True)
def _reset_logging_state():
    """configure_logging keeps module globals; isolate each test from the rest."""
    import bfs2.utils.logging_setup as ls

    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    saved_path = ls._log_file_path
    saved_configured = ls._configured
    ls._log_file_path = None
    # Cleared as well: a test inheriting _configured=True from an earlier test
    # would be exercising a different entry state than a fresh process.
    ls._configured = False
    try:
        yield
    finally:
        ls._remove_bfs2_handlers(root)
        root.handlers = saved_handlers
        root.setLevel(saved_level)
        ls._log_file_path = saved_path
        ls._configured = saved_configured


def _advance_clock(monkeypatch, module):
    """Make each ``datetime.now()`` return a later second than the last."""
    from datetime import datetime as _real_datetime

    ticks = iter(range(1, 60))

    class _Clock(_real_datetime):
        @classmethod
        def now(cls, tz=None):
            return _real_datetime(2026, 8, 17, 9, 0, next(ticks))

    monkeypatch.setattr(module, "datetime", _Clock)


@pytest.mark.unit
def test_configure_logging_reuses_the_session_log_file_across_reruns(tmp_path, monkeypatch):
    """Streamlit reconfigures on every rerun; one session must be one file.

    Minting a fresh timestamped name per call scattered the events across
    dozens of files, nearly all 0 KB, and left the user with no usable log.
    """
    import bfs2.utils.logging_setup as ls

    log_dir = tmp_path / "logs"
    # Force the clock forward between calls. Without this both configure calls
    # land in the same second, mint the same filename by luck, and the test
    # passes against the very bug it exists to catch.
    _advance_clock(monkeypatch, ls)

    first = ls.configure_logging(log_dir=log_dir, console_output=False)
    logging.getLogger("bfs2.test").info("first rerun")
    second = ls.configure_logging(log_dir=log_dir, console_output=False)
    logging.getLogger("bfs2.test").info("second rerun")

    assert first == second, "each rerun started a new JSONL instead of appending"
    assert len(list(log_dir.glob("*.jsonl"))) == 1
    body = first.read_text(encoding="utf-8")
    assert "first rerun" in body and "second rerun" in body


@pytest.mark.unit
def test_configure_logging_starts_a_new_file_for_a_different_directory(tmp_path):
    """Switching projects must not keep appending to the old project's log."""
    import bfs2.utils.logging_setup as ls

    first = ls.configure_logging(log_dir=tmp_path / "a", console_output=False)
    second = ls.configure_logging(log_dir=tmp_path / "b", console_output=False)

    assert first is not None and second is not None
    assert first.parent != second.parent


@pytest.mark.unit
@pytest.mark.parametrize(
    ("line", "level", "message", "tag"),
    [
        ("[INFO] Loaded 1409 annotations", logging.INFO, "Loaded 1409 annotations", "INFO"),
        ("[WARN] No tracking data found", logging.WARNING, "No tracking data found", "WARN"),
        ("[ERROR] boom", logging.ERROR, "boom", "ERROR"),
        ("[DEBUG] Returning early", logging.DEBUG, "Returning early", "DEBUG"),
        ("[TIMING] row click: total=329ms", logging.INFO, "row click: total=329ms", "TIMING"),
        ("plain text", logging.INFO, "plain text", None),
        ("[not-a-level] text", logging.INFO, "[not-a-level] text", None),
    ],
)
def test_console_lines_keep_their_severity(line, level, message, tag):
    """Without this every mirrored line lands at INFO and a crash reads as chatter."""
    from bfs2.utils.logging_setup import classify_console_line

    assert classify_console_line(line) == (level, message, tag)


@pytest.mark.unit
def test_prints_reach_the_jsonl(tmp_path):
    import bfs2.utils.logging_setup as ls

    path = ls.configure_logging(log_dir=tmp_path, console_output=False)
    restore = ls.mirror_prints_to_log("bfs2.test_mirror")
    try:
        print("[INFO] annotator started")
        print("[WARN] no tracking data")
    finally:
        restore()

    body = path.read_text(encoding="utf-8")
    assert "annotator started" in body
    assert "no tracking data" in body


@pytest.mark.unit
def test_the_mirror_does_not_recurse_through_the_console_handler(tmp_path):
    """The failure this design exists to prevent.

    A console handler bound to the replaced stdout would log a line, write it
    to the mirror, log it again — unbounded. The mirror logger takes the file
    handler directly and does not propagate, so nothing in the emit path
    touches the replaced stream.
    """
    import bfs2.utils.logging_setup as ls

    path = ls.configure_logging(log_dir=tmp_path, console_output=True)
    restore = ls.mirror_prints_to_log("bfs2.test_mirror")
    try:
        print("[INFO] one line only")
    finally:
        restore()

    assert path.read_text(encoding="utf-8").count("one line only") == 1


@pytest.mark.unit
def test_console_output_is_unchanged(tmp_path, capsys):
    """Mirroring must not swallow or alter what the terminal shows."""
    import bfs2.utils.logging_setup as ls

    ls.configure_logging(log_dir=tmp_path, console_output=False)
    restore = ls.mirror_prints_to_log("bfs2.test_mirror")
    try:
        print("[INFO] still on screen")
    finally:
        restore()

    assert "[INFO] still on screen" in capsys.readouterr().out


@pytest.mark.unit
def test_a_partial_line_is_not_split_into_two_records(tmp_path):
    """print() emits text and terminator separately; per-write logging shreds it."""
    import bfs2.utils.logging_setup as ls

    path = ls.configure_logging(log_dir=tmp_path, console_output=False)
    restore = ls.mirror_prints_to_log("bfs2.test_mirror")
    try:
        sys.stdout.write("[INFO] half ")
        sys.stdout.write("a message\n")
    finally:
        restore()

    body = path.read_text(encoding="utf-8")
    assert "half a message" in body
    assert body.count("half") == 1


@pytest.mark.unit
def test_restore_puts_the_real_streams_back(tmp_path):
    import bfs2.utils.logging_setup as ls

    ls.configure_logging(log_dir=tmp_path, console_output=False)
    before_out, before_err = sys.stdout, sys.stderr
    restore = ls.mirror_prints_to_log("bfs2.test_mirror")
    assert sys.stdout is not before_out
    restore()
    assert sys.stdout is before_out
    assert sys.stderr is before_err


@pytest.mark.unit
def test_mirroring_without_a_configured_file_is_a_harmless_no_op():
    """An ad-hoc invocation with no project logs dir must still run."""
    import bfs2.utils.logging_setup as ls

    ls._remove_bfs2_handlers(logging.getLogger())
    before = sys.stdout
    restore = ls.mirror_prints_to_log("bfs2.test_mirror")
    assert sys.stdout is before, "streams were replaced with nowhere to write"
    restore()


@pytest.mark.unit
def test_the_mirror_keeps_a_usable_file_descriptor(tmp_path):
    """faulthandler writes to the raw fd of sys.stderr.

    The annotator re-arms its GUI watchdog on a QTimer AFTER the mirror is
    installed, so a mirror without fileno() raises UnsupportedOperation every
    tick and kills the stack dump that diagnoses a wedged GUI.
    """
    import faulthandler

    import bfs2.utils.logging_setup as ls

    ls.configure_logging(log_dir=tmp_path, console_output=False)
    restore = ls.mirror_prints_to_log("bfs2.test_mirror")
    try:
        assert isinstance(sys.stderr.fileno(), int)
        faulthandler.dump_traceback_later(30, exit=False, file=sys.stderr)
        faulthandler.cancel_dump_traceback_later()
    finally:
        restore()
