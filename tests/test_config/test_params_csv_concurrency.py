"""Reading the project config while another process rewrites it must be safe.

``bfs batch`` migrates ``processing_parameters.csv`` at startup, so launching it
as N shards against one project has N processes touching that file at once. The
write used to be ``df.to_csv(path)`` — truncate, then refill — so a reader could
observe a partial file. Every parameter not yet written is simply *absent*, and
each caller then falls back to that parameter's default.

Observed on a 4-shard run: two shards came up with ``crop_enabled``,
``denoise`` and ``black_reference`` all False, ran with no crop or correction,
and wrote 110 GB of uncropped output while reporting success.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from bfs2.config._default_params import PARAMS_COLUMNS
from bfs2.config.params_io import load_params_csv, migrate_params_csv, save_params_csv


def _rows(n: int = 400) -> list[dict[str, str]]:
    """Build a params table big enough that a torn write is observable."""
    return [
        {
            "Parameter": f"param_{i:04d}",
            "Value": f"value_{i:04d}",
            "Stage": "preprocessing",
            "Description": "x" * 120,
        }
        for i in range(n)
    ]


@pytest.mark.unit
def test_save_params_csv_is_atomic_under_concurrent_reads(tmp_path: Path):
    """Test that a reader never sees a partially written params CSV.

    The reader thread hammers ``load_params_csv`` while the writer rewrites the
    same path. Every successful read must return the *complete* table; a short
    read is the bug — it silently degrades to defaults rather than raising.
    """
    csv_path = tmp_path / "processing_parameters.csv"
    rows = _rows()
    save_params_csv(csv_path, rows, backup=False)
    expected = len(rows)

    short_reads: list[int] = []
    errors: list[BaseException] = []
    stop = threading.Event()

    def reader() -> None:
        while not stop.is_set():
            # A brief yield between reads. On Windows the writer's rename cannot
            # proceed while a reader holds the destination open, so a reader that
            # never lets go would starve the writer rather than test it.
            time.sleep(0.001)
            try:
                got = load_params_csv(csv_path)
            except Exception as exc:  # noqa: BLE001 - recorded, asserted below
                errors.append(exc)
                continue
            # No truthiness guard: an empty result is the most severe partial
            # read there is, and `if got` would hide exactly that case.
            if len(got) != expected:
                short_reads.append(len(got))

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    try:
        for _ in range(60):
            save_params_csv(csv_path, rows, backup=False)
    finally:
        stop.set()
        t.join(timeout=10)

    assert not short_reads, (
        f"reader observed {len(short_reads)} partial params file(s) "
        f"(e.g. {short_reads[:3]} of {expected} rows). Missing parameters fall back to "
        f"their defaults, which is how sharded runs silently lost crop_enabled/denoise."
    )
    assert not errors, f"reader hit {len(errors)} error(s), first: {errors[0]!r}"


@pytest.mark.unit
def test_save_params_csv_leaves_no_temp_files(tmp_path: Path):
    """Test that the atomic write cleans up after itself.

    The temp file lives in the target directory (os.replace cannot cross
    filesystems), so a leak would litter the user's ``configs/`` folder.
    """
    csv_path = tmp_path / "processing_parameters.csv"
    save_params_csv(csv_path, _rows(5), backup=False)

    leftovers = [p.name for p in tmp_path.iterdir() if p.name != csv_path.name]
    assert not leftovers, f"atomic write left temp files behind: {leftovers}"


@pytest.mark.unit
def test_migrate_params_csv_does_not_rewrite_an_already_current_file(tmp_path: Path):
    """Test that a no-op migration leaves the file (and its mtime) alone.

    Every ``bfs batch`` run migrates the project config. Rewriting an
    already-current file on each run mutates the user's tuned CSV, drops another
    timestamped backup beside it, and — with several runs starting at once —
    opens the window this module's first test guards.
    """
    csv_path = tmp_path / "processing_parameters.csv"
    migrate_params_csv(csv_path)  # absent file: no-op, must not create anything
    assert not csv_path.exists()

    save_params_csv(csv_path, _rows(20), backup=False)
    migrate_params_csv(csv_path)  # first pass legitimately heals stages/defaults
    # Drop the healing pass's backup so the assertions below see only what the
    # subsequent no-op migrations produce.
    for stale in tmp_path.glob("processing_parameters_*.csv"):
        stale.unlink()
    settled = csv_path.read_bytes()
    before_mtime = csv_path.stat().st_mtime_ns

    for _ in range(3):
        migrate_params_csv(csv_path)

    assert csv_path.read_bytes() == settled, "a settled config was rewritten by a no-op migration"
    assert csv_path.stat().st_mtime_ns == before_mtime, (
        "a no-op migration touched the file; every bfs batch run would keep mutating "
        "the tuned config and spawning timestamped backups."
    )
    backups = [p.name for p in tmp_path.glob("processing_parameters_*.csv")]
    assert not backups, f"no-op migration created timestamped backups: {backups}"


@pytest.mark.unit
def test_migrate_params_csv_still_heals_a_stale_file(tmp_path: Path):
    """Test that the no-op guard did not disable real migrations.

    Skipping the write when nothing changed must not skip it when something
    did — a legacy duplicate still has to be removed and persisted.
    """
    csv_path = tmp_path / "processing_parameters.csv"
    rows = _rows(5)
    rows.append(
        {"Parameter": "voxel_size_z_um", "Value": "0.5", "Stage": "metadata", "Description": "legacy duplicate"}
    )
    save_params_csv(csv_path, rows, backup=False)

    migrate_params_csv(csv_path)

    healed = load_params_csv(csv_path)
    assert "voxel_size_z_um" not in healed, (
        "the legacy duplicate survived; the no-op guard must not suppress a real migration"
    )


@pytest.mark.unit
def test_saved_params_keep_the_canonical_columns(tmp_path: Path):
    """Test that the atomic path still writes the expected schema."""
    csv_path = tmp_path / "processing_parameters.csv"
    save_params_csv(csv_path, _rows(3), backup=False)

    header = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == list(PARAMS_COLUMNS)


@pytest.mark.unit
def test_atomic_replace_retries_a_locked_destination(tmp_path: Path, monkeypatch):
    """Test that a transiently locked destination is retried, not raised.

    Windows ``MoveFileEx`` fails with PermissionError while another handle has
    the destination open — precisely the concurrent-reader case the atomic write
    exists for. Windows CI hit this on the very test that guards the fix, so the
    retry is simulated here rather than left to a platform-specific run.
    """
    import os as _os

    from bfs2.utils import path_utils

    src = tmp_path / "src.txt"
    dst = tmp_path / "dst.txt"
    src.write_text("new", encoding="utf-8")
    dst.write_text("old", encoding="utf-8")

    calls = {"n": 0}
    real_replace = _os.replace

    def _flaky(a, b):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError(5, "Access is denied")
        return real_replace(a, b)

    monkeypatch.setattr(path_utils.os, "name", "nt")
    monkeypatch.setattr(path_utils.os, "replace", _flaky)

    path_utils.atomic_replace(src, dst, attempts=10, delay=0)

    assert calls["n"] == 3, f"expected 2 retries then success, got {calls['n']} call(s)"
    assert dst.read_text(encoding="utf-8") == "new"


@pytest.mark.unit
def test_atomic_replace_gives_up_and_raises(tmp_path: Path, monkeypatch):
    """Test that a permanently locked destination still surfaces the error.

    Retrying forever would hang a run; the caller must eventually see it.
    """
    import os as _os

    from bfs2.utils import path_utils

    src = tmp_path / "src.txt"
    dst = tmp_path / "dst.txt"
    src.write_text("new", encoding="utf-8")
    dst.write_text("old", encoding="utf-8")

    def _always_locked(a, b):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(path_utils.os, "name", "nt")
    monkeypatch.setattr(path_utils.os, "replace", _always_locked)

    with pytest.raises(PermissionError):
        path_utils.atomic_replace(src, dst, attempts=3, delay=0)


@pytest.mark.unit
def test_atomic_replace_does_not_retry_on_posix(tmp_path: Path, monkeypatch):
    """Test that POSIX surfaces a PermissionError immediately.

    Rename-over is unconditional on POSIX, so a PermissionError there is a real
    permissions problem — masking it behind two seconds of retries would only
    delay the report.
    """
    import os as _os

    from bfs2.utils import path_utils

    src = tmp_path / "src.txt"
    dst = tmp_path / "dst.txt"
    src.write_text("new", encoding="utf-8")
    dst.write_text("old", encoding="utf-8")

    calls = {"n": 0}

    def _denied(a, b):
        calls["n"] += 1
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(path_utils.os, "name", "posix")
    monkeypatch.setattr(path_utils.os, "replace", _denied)

    with pytest.raises(PermissionError):
        path_utils.atomic_replace(src, dst, attempts=10, delay=0)
    assert calls["n"] == 1, "POSIX must not retry"


@pytest.mark.unit
def test_load_params_csv_retries_a_transient_read_failure(tmp_path: Path, monkeypatch):
    """Test that a momentarily unreadable file is retried, not read as empty.

    On Windows, opening a file while another process renames over it can fail
    with a sharing violation. The fallback is an empty dict, which every caller
    reads as "no parameters set" and replaces with defaults — the same silent
    degradation the atomic write exists to prevent. Windows CI observed a reader
    getting 0 of 400 rows mid-write.
    """
    import bfs2.config.params_io as mod

    csv_path = tmp_path / "processing_parameters.csv"
    save_params_csv(csv_path, _rows(5), backup=False)

    calls = {"n": 0}
    real_read = mod.pd.read_csv

    def _flaky(path, **kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError(5, "Access is denied")
        return real_read(path, **kwargs)

    monkeypatch.setattr(mod.pd, "read_csv", _flaky)

    got = mod.load_params_csv(csv_path, attempts=10, delay=0)

    assert calls["n"] == 3, f"expected 2 retries then success, got {calls['n']}"
    assert len(got) == 5, f"transient failure still degraded to {len(got)} params"


@pytest.mark.unit
def test_load_params_csv_still_degrades_on_a_malformed_file(tmp_path: Path):
    """Test that a genuinely broken CSV still returns {} rather than retrying.

    Retrying a malformed file would just stall; only the transient OS-level case
    is worth another attempt.
    """
    csv_path = tmp_path / "processing_parameters.csv"
    csv_path.write_text("not,a,params,table\n1,2,3,4\n", encoding="utf-8")

    assert load_params_csv(csv_path) == {}


@pytest.mark.unit
def test_load_params_csv_retries_a_file_windows_reports_missing_mid_replace(tmp_path: Path, monkeypatch):
    """Test that a file Windows reports as missing while it is replaced is still read.

    During ``os.replace`` the destination is briefly delete-pending: ``os.path.exists`` returns
    False and ``open`` fails with access denied. An ``exists()`` pre-check returned ``{}`` from
    that window, which is the 0-of-400-rows read Windows CI kept observing.
    """
    import bfs2.config.params_io as mod

    csv_path = tmp_path / "processing_parameters.csv"
    save_params_csv(csv_path, _rows(5), backup=False)

    calls = {"n": 0}
    real_read = mod.pd.read_csv

    def _delete_pending(path, **kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError(5, "Access is denied")
        return real_read(path, **kwargs)

    monkeypatch.setattr(mod.pd, "read_csv", _delete_pending)
    monkeypatch.setattr(Path, "exists", lambda self, **kwargs: False)

    assert len(mod.load_params_csv(csv_path, attempts=10, delay=0)) == 5


@pytest.mark.unit
def test_load_params_csv_returns_empty_for_a_missing_file_without_retrying(tmp_path: Path, monkeypatch):
    """Test that a file that is genuinely absent is not retried."""
    import bfs2.config.params_io as mod

    calls = {"n": 0}
    real_read = mod.pd.read_csv

    def _counting(path, **kwargs):
        calls["n"] += 1
        return real_read(path, **kwargs)

    monkeypatch.setattr(mod.pd, "read_csv", _counting)

    assert mod.load_params_csv(tmp_path / "absent.csv", attempts=10, delay=0) == {}
    assert calls["n"] == 1
