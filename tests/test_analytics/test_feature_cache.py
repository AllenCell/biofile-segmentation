"""Unit tests for the Data Viewer's features parquet cache (bfs2.analytics.feature_cache)."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")

from bfs2.analytics import feature_cache  # noqa: E402
from bfs2.analytics.feature_cache import cache_status, cached_parquet  # noqa: E402

_CSV_TEXT = (
    "scene_id,timepoint,object_id,gpu_volume_um3,is_edge,acq_date,acq_time,my col\n"
    "S0,0,1,12.5,true,2025-11-18,2025-11-18 10:00:00,a\n"
    'S0,0,2,,false,2025-11-18,2025-11-18 10:00:01,"b, c"\n'
    "S1,1,1,nan,true,2025-11-19,2025-11-19 10:00:00,\n"
    "S1,1,7,3.25,false,2025-11-19,2025-11-19 10:00:02,d\n"
)


def _write_csv(path: Path, text: str = _CSV_TEXT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _bump(path: Path, extra: str) -> None:
    """Append rows and move the mtime forward so the key changes even on a coarse clock."""
    st = path.stat()
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(extra)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))


def _rows(path: Path) -> int:
    con = duckdb.connect()
    try:
        safe = path.as_posix().replace("'", "''")
        return int(con.execute(f"SELECT count(*) FROM read_parquet('{safe}')").fetchone()[0])
    finally:
        con.close()


def _tmp_files(d: Path) -> list[Path]:
    return sorted(d.rglob("*.tmp")) if d.exists() else []


@pytest.fixture(autouse=True)
def _user_cache(tmp_path, monkeypatch):
    home = tmp_path / "user_cache"
    monkeypatch.setattr(feature_cache, "USER_CACHE_HOME", home)
    return home


@pytest.fixture
def project_csv(tmp_path) -> Path:
    return _write_csv(tmp_path / "proj" / "features" / "Raw_Crop_features.csv")


@pytest.fixture
def copy_calls(monkeypatch) -> list[Path]:
    calls: list[Path] = []
    real = feature_cache._copy_csv_to_parquet

    def spy(con, src, dest, key):
        calls.append(dest)
        return real(con, src, dest, key)

    monkeypatch.setattr(feature_cache, "_copy_csv_to_parquet", spy)
    return calls


@pytest.mark.unit
def test_cached_parquet_first_call_converts_second_call_hits(project_csv, copy_calls):
    first = cached_parquet(project_csv)
    second = cached_parquet(project_csv)

    assert first == second
    assert len(copy_calls) == 1
    assert first.parent == project_csv.parent.parent / ".data_viewer" / "cache"
    assert first.suffix == ".parquet"
    assert _rows(first) == 4
    assert _tmp_files(first.parent) == []


@pytest.mark.unit
def test_cached_parquet_matches_the_viewer_csv_scan_exactly(project_csv):
    pq = cached_parquet(project_csv)

    con = duckdb.connect()
    try:
        csv_safe = project_csv.as_posix().replace("'", "''")
        pq_safe = pq.as_posix().replace("'", "''")
        csv_expr = f"read_csv_auto('{csv_safe}', union_by_name=true)"
        pq_expr = f"read_parquet('{pq_safe}')"
        assert (
            con.execute(f"DESCRIBE SELECT * FROM {pq_expr}").fetchall()
            == con.execute(f"DESCRIBE SELECT * FROM {csv_expr}").fetchall()
        )
        types = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM {pq_expr}").fetchall()}
        pd.testing.assert_frame_equal(
            con.execute(f"SELECT * FROM {pq_expr}").df(), con.execute(f"SELECT * FROM {csv_expr}").df()
        )
    finally:
        con.close()
    # The fixture exercises every type the sniffer produces here, not just VARCHAR.
    assert types["timepoint"] == "BIGINT"
    assert types["gpu_volume_um3"] == "DOUBLE"
    assert types["is_edge"] == "BOOLEAN"
    assert types["acq_date"] == "DATE"
    assert types["acq_time"] == "TIMESTAMP"
    assert types["my col"] == "VARCHAR"


@pytest.mark.unit
def test_cached_parquet_source_change_rebuilds_and_prunes_the_old_entry(project_csv, copy_calls):
    old = cached_parquet(project_csv)
    _bump(project_csv, "S2,2,1,1.0,true,2025-11-20,2025-11-20 10:00:00,e\n")

    new = cached_parquet(project_csv)

    assert new != old
    assert len(copy_calls) == 2
    assert _rows(new) == 5
    assert not old.exists()
    assert sorted(new.parent.glob("*.parquet")) == [new]


@pytest.mark.unit
def test_cached_parquet_falls_back_to_user_cache_when_project_is_read_only(project_csv, monkeypatch, _user_cache):
    project_root = project_csv.parent.parent
    real_access = os.access

    def fake_access(path, mode, *args, **kwargs):
        if Path(path).resolve().is_relative_to(project_root.resolve()):
            return False
        return real_access(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "access", fake_access)

    pq = cached_parquet(project_csv)

    assert pq.is_relative_to(_user_cache)
    assert _rows(pq) == 4
    assert not (project_root / ".data_viewer").exists()
    # A second call finds the fallback entry instead of converting again.
    assert cached_parquet(project_csv) == pq


@pytest.mark.unit
def test_cached_parquet_with_no_writable_directory_raises_permission_error(project_csv, monkeypatch):
    monkeypatch.setattr(os, "access", lambda *a, **k: False)

    with pytest.raises(PermissionError, match="cache_root=<a writable directory>"):
        cached_parquet(project_csv)


@pytest.mark.unit
def test_cached_parquet_unusable_cache_root_names_the_reason(project_csv, tmp_path):
    blocker = tmp_path / "a_file"
    blocker.write_text("x", encoding="utf-8")

    with pytest.raises(PermissionError, match="a_file"):
        cached_parquet(project_csv, cache_root=blocker / "cache")


@pytest.mark.unit
def test_unlink_quietly_tolerates_a_file_held_open(tmp_path, monkeypatch):
    target = tmp_path / "held.parquet"
    target.write_bytes(b"x")

    def held(self, missing_ok=False):
        raise PermissionError(13, "in use", str(self))

    monkeypatch.setattr(Path, "unlink", held)
    feature_cache._unlink_quietly(target)
    monkeypatch.undo()

    assert target.exists()


@pytest.mark.unit
def test_cached_parquet_row_count_mismatch_deletes_and_rebuilds(project_csv, monkeypatch, copy_calls):
    real = feature_cache._footer_rows
    lies = [1]

    def flaky(con, path, key):
        rows = real(con, path, key)
        if lies and path.suffix == ".tmp":
            lies.pop()
            return None if rows is None else rows + 1
        return rows

    monkeypatch.setattr(feature_cache, "_footer_rows", flaky)

    pq = cached_parquet(project_csv)

    assert len(copy_calls) == 2
    assert not copy_calls[0].exists()
    assert _rows(pq) == 4
    assert _tmp_files(pq.parent) == []


@pytest.mark.unit
def test_cached_parquet_row_count_mismatch_twice_raises_and_leaves_nothing(project_csv, monkeypatch):
    monkeypatch.setattr(feature_cache, "_footer_rows", lambda con, path, key: -5)

    with pytest.raises(RuntimeError, match="wrong number of rows twice"):
        cached_parquet(project_csv)

    cache_dir = project_csv.parent.parent / ".data_viewer" / "cache"
    assert list(cache_dir.iterdir()) == []


@pytest.mark.unit
@pytest.mark.parametrize("content", ["garbage", "foreign"])
def test_cached_parquet_replaces_an_unreadable_or_foreign_entry(project_csv, copy_calls, content):
    target = cache_status(project_csv).cache_path
    target.parent.mkdir(parents=True)
    if content == "garbage":
        target.write_bytes(b"not a parquet file")
    else:  # a valid parquet without this source's key in its footer
        con = duckdb.connect()
        safe = target.as_posix().replace("'", "''")
        con.execute(f"COPY (SELECT 1 AS x) TO '{safe}' (FORMAT parquet)")
        con.close()
    assert cache_status(project_csv).state == "stale"

    pq = cached_parquet(project_csv)

    assert pq == target
    assert len(copy_calls) == 1
    assert _rows(pq) == 4
    assert cache_status(project_csv).state == "fresh"


@pytest.mark.unit
def test_cached_parquet_never_writes_inside_features(project_csv):
    features_dir = project_csv.parent

    pq = cached_parquet(project_csv)

    assert not pq.resolve().is_relative_to(features_dir.resolve())
    assert sorted(p.name for p in features_dir.rglob("*")) == [project_csv.name]


@pytest.mark.unit
@pytest.mark.parametrize("sub", ["", "cache", "nested/deeper"])
def test_cached_parquet_refuses_a_cache_root_inside_features(project_csv, sub):
    root = project_csv.parent / sub if sub else project_csv.parent

    with pytest.raises(ValueError, match="features table"):
        cached_parquet(project_csv, cache_root=root)
    with pytest.raises(ValueError, match="features table"):
        cache_status(project_csv, cache_root=root)


@pytest.mark.unit
def test_cached_parquet_explicit_cache_root_is_used(project_csv, tmp_path):
    root = tmp_path / "scratch cache"

    pq = cached_parquet(str(project_csv), cache_root=str(root))

    assert pq.parent == root
    assert not (project_csv.parent.parent / ".data_viewer").exists()


@pytest.mark.unit
def test_cached_parquet_csv_outside_a_features_dir_caches_beside_it(tmp_path):
    csv = _write_csv(tmp_path / "loose" / "table.csv")

    pq = cached_parquet(csv)

    assert pq.parent == csv.parent / ".data_viewer" / "cache"


@pytest.mark.unit
def test_cached_parquet_source_changed_during_conversion_raises_and_discards(project_csv, monkeypatch):
    real = feature_cache._copy_csv_to_parquet

    def copy_then_touch(con, src, dest, key):
        rows = real(con, src, dest, key)
        _bump(src, "S9,9,9,9.0,true,2025-11-20,2025-11-20 10:00:00,z\n")
        return rows

    monkeypatch.setattr(feature_cache, "_copy_csv_to_parquet", copy_then_touch)

    with pytest.raises(RuntimeError, match="changed while it was being converted"):
        cached_parquet(project_csv)

    assert list((project_csv.parent.parent / ".data_viewer" / "cache").iterdir()) == []


@pytest.mark.unit
def test_cached_parquet_concurrent_callers_share_one_valid_file(project_csv):
    barrier = threading.Barrier(4)

    def worker() -> Path:
        barrier.wait()
        return cached_parquet(project_csv)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker) for _ in range(4)]
        results = [f.result(timeout=120) for f in futures]

    assert len(set(results)) == 1
    pq = results[0]
    assert _rows(pq) == 4
    assert sorted(pq.parent.iterdir()) == [pq]


@pytest.mark.unit
def test_cached_parquet_handles_a_quote_in_the_path(tmp_path):
    csv = _write_csv(tmp_path / "o'brien proj" / "features" / "x_features.csv")

    pq = cached_parquet(csv)

    assert _rows(pq) == 4
    assert cache_status(csv).state == "fresh"


@pytest.mark.unit
def test_cached_parquet_header_only_csv_caches_zero_rows(tmp_path):
    csv = _write_csv(tmp_path / "proj" / "features" / "empty_features.csv", "scene_id,object_id\n")

    pq = cached_parquet(csv)

    assert _rows(pq) == 0


@pytest.mark.unit
def test_cached_parquet_rejects_a_non_csv_path(tmp_path):
    pq = tmp_path / "proj" / "features" / "features.parquet"
    pq.parent.mkdir(parents=True)
    pq.write_bytes(b"")

    with pytest.raises(ValueError, match="Only CSV feature tables"):
        cached_parquet(pq)


@pytest.mark.unit
def test_cached_parquet_missing_csv_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run feature extraction"):
        cached_parquet(tmp_path / "proj" / "features" / "gone.csv")


@pytest.mark.unit
def test_cache_status_reports_missing_then_fresh_then_stale(project_csv):
    missing = cache_status(project_csv)
    assert missing.state == "missing"
    assert missing.cache_path.parent == project_csv.parent.parent / ".data_viewer" / "cache"
    assert missing.source_bytes == project_csv.stat().st_size
    assert missing.cache_bytes is None and missing.rows is None
    # Read-only: reporting creates nothing.
    assert not (project_csv.parent.parent / ".data_viewer").exists()

    pq = cached_parquet(project_csv)
    fresh = cache_status(project_csv)
    assert (fresh.state, fresh.cache_path, fresh.rows) == ("fresh", pq, 4)
    assert fresh.cache_bytes == pq.stat().st_size

    _bump(project_csv, "S2,2,1,1.0,true,2025-11-20,2025-11-20 10:00:00,e\n")
    stale = cache_status(project_csv)
    assert (stale.state, stale.cache_path) == ("stale", pq)
    assert stale.source_bytes == project_csv.stat().st_size


@pytest.mark.unit
def test_cache_status_finds_a_fallback_entry(project_csv, monkeypatch, _user_cache):
    project_root = project_csv.parent.parent
    real_access = os.access
    monkeypatch.setattr(
        os,
        "access",
        lambda p, m, *a, **k: False if Path(p).resolve().is_relative_to(project_root.resolve()) else real_access(p, m),
    )
    pq = cached_parquet(project_csv)

    status = cache_status(project_csv)

    assert (status.state, status.cache_path) == ("fresh", pq)


@pytest.mark.unit
def test_commit_keeps_a_valid_target_another_builder_holds_open(project_csv, monkeypatch):
    final = cached_parquet(project_csv)
    key = feature_cache._source_key(project_csv)
    tmp = final.with_name(final.name + ".1-abc.tmp")
    tmp.write_bytes(final.read_bytes())

    def locked(src, dst):
        raise PermissionError(13, "The process cannot access the file", str(dst))

    monkeypatch.setattr(os, "replace", locked)
    con = duckdb.connect()
    try:
        feature_cache._commit(con, tmp, final, key)
    finally:
        con.close()

    assert not tmp.exists()
    assert _rows(final) == 4


@pytest.mark.unit
def test_commit_retries_a_transient_sharing_violation(tmp_path, monkeypatch):
    tmp, final = tmp_path / "a.tmp", tmp_path / "a.parquet"
    tmp.write_bytes(b"x")
    real_replace = os.replace
    failures = [1, 2]

    def flaky(src, dst):
        if failures:
            failures.pop()
            raise PermissionError(13, "in use", str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    key = feature_cache._SourceKey("x", 1, 1)
    con = duckdb.connect()
    try:
        feature_cache._commit(con, tmp, final, key)
    finally:
        con.close()

    assert final.read_bytes() == b"x"
    assert not tmp.exists()


@pytest.mark.unit
def test_commit_gives_up_when_the_target_stays_locked_and_invalid(tmp_path, monkeypatch):
    tmp, final = tmp_path / "a.tmp", tmp_path / "a.parquet"
    tmp.write_bytes(b"x")
    final.write_bytes(b"not parquet")
    attempts = []

    def locked(src, dst):
        attempts.append(dst)
        raise PermissionError(13, "in use", str(dst))

    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    con = duckdb.connect()
    try:
        with pytest.raises(PermissionError):
            feature_cache._commit(con, tmp, final, feature_cache._SourceKey("x", 1, 1))
    finally:
        con.close()

    assert len(attempts) == feature_cache._REPLACE_ATTEMPTS


@pytest.mark.unit
def test_prune_removes_dead_temp_files_and_keeps_live_ones(project_csv):
    pq = cached_parquet(project_csv)
    dead = pq.with_name(pq.name + ".111-dead.tmp")
    live = pq.with_name(pq.name + ".222-live.tmp")
    other_source = pq.parent / "Other_features.0123456789ab.0000000000000000.parquet"
    for p in (dead, live, other_source):
        p.write_bytes(b"x")
    old = time.time() - feature_cache._STALE_TMP_SECONDS - 60
    os.utime(dead, (old, old))

    feature_cache._prune(pq, project_csv)

    assert not dead.exists()
    assert live.exists()
    assert other_source.exists()
    assert pq.exists()
