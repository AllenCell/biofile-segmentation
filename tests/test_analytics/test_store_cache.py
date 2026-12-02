"""Unit tests for the Data Viewer's persistent merged-table cache (bfs2.analytics.store_cache)."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")

from bfs2.analytics import store_cache  # noqa: E402
from bfs2.analytics.store_cache import (  # noqa: E402
    MAX_CACHE_ENTRIES,
    STORE_CACHE_VERSION,
    cache_dir,
    cache_entry,
    code_fingerprint,
    open_cached,
    prune_cache_dir,
    release,
    write_cache,
)
from bfs2.analytics.track_data import discover_sources  # noqa: E402

_FP = "fingerprint-a"
_HOUR_AGO = time.time() - 3600


def _make_project(root: Path, *, classes=("G1", "S", "G1", "M"), second_run: bool = False) -> Path:
    """Features parquet + one LUT + one (or two) prediction runs, all mtimes an hour old."""
    (root / "features").mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "volume": [10.0, 11.0, 20.0, 21.0],
        }
    ).to_parquet(root / "features" / "features.parquet")
    lut_dir = root / "tracked" / "Position_S0"
    lut_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "track_id": [100, 100, 200, 200],
            "parent_id": [-1, -1, -1, -1],
        }
    ).to_csv(lut_dir / "object_id_to_track_id.csv", index=False)
    runs = ["run_a", "run_b"] if second_run else ["run_a"]
    for i, run in enumerate(runs):
        d = root / "classifier_predictions" / run
        d.mkdir(parents=True)
        pd.DataFrame(
            {
                "scene_id": ["S0"] * 4,
                "timepoint": [0, 1, 0, 1],
                "object_id": [1, 1, 2, 2],
                "predicted_class": list(classes) if i == 0 else ["M", "M", "S", "S"],
                "confidence": [0.9, 0.8, 0.7, 0.95],
            }
        ).to_csv(d / "predictions.csv", index=False)
    _age(root)
    return root


def _age(root: Path, when: float = _HOUR_AGO) -> None:
    """Move every input's mtime out of the racy window (store_cache.RACY_MARGIN_NS)."""
    for p in root.rglob("*"):
        if p.is_file() and ".data_viewer" not in p.parts:
            os.utime(p, (when, when))


def _merged_con(rows: int = 4):
    con = duckdb.connect()
    con.execute(
        f"CREATE TABLE merged AS SELECT range AS object_id, range * 1.5 AS volume, "
        f"'c' || (range % 3)::VARCHAR AS predicted_class FROM range({rows})"
    )
    return con


def _entry(root: Path, **kw):
    entry = cache_entry(discover_sources(root, **kw), fingerprint=_FP)
    assert entry is not None
    return entry


# ----------------------------------------------------------------- cache key


@pytest.mark.unit
def test_cache_entry_key_is_stable_for_unchanged_inputs(tmp_path):
    root = _make_project(tmp_path)
    a, b = _entry(root), _entry(root)
    assert a.key == b.key
    assert a.racy_reason is None
    assert a.payload["version"] == STORE_CACHE_VERSION
    assert a.payload["duckdb"] == duckdb.__version__
    # Every input is in the key: features, LUT, predictions.
    rels = [i[0] for i in a.inputs]
    assert rels == [
        "features/features.parquet",
        "tracked/Position_S0/object_id_to_track_id.csv",
        "classifier_predictions/run_a/predictions.csv",
    ]


@pytest.mark.unit
def test_cache_entry_key_changes_when_an_input_size_or_mtime_changes(tmp_path):
    root = _make_project(tmp_path)
    base = _entry(root).key
    pred = root / "classifier_predictions" / "run_a" / "predictions.csv"
    os.utime(pred, (_HOUR_AGO + 10, _HOUR_AGO + 10))
    touched = _entry(root).key
    assert touched != base
    # Same mtime as `touched`, different size.
    pred.write_text(pred.read_text(encoding="utf-8") + "S0,2,3,G1,0.5\n", encoding="utf-8")
    os.utime(pred, (_HOUR_AGO + 10, _HOUR_AGO + 10))
    assert _entry(root).key not in (base, touched)


@pytest.mark.unit
def test_cache_entry_key_changes_with_classifier_selection_and_code(tmp_path):
    root = _make_project(tmp_path, second_run=True)
    default = _entry(root)  # equal mtimes: newest-first falls back to name order, so run_a
    assert default.key == _entry(root, predictions_name="classifier_predictions/run_a").key
    primary_b = _entry(root, predictions_name="classifier_predictions/run_b")
    with_extra = _entry(
        root,
        predictions_name="classifier_predictions/run_a",
        extra_predictions_names=["classifier_predictions/run_b"],
    )
    assert len({default.key, primary_b.key, with_extra.key}) == 3
    other_code = cache_entry(discover_sources(root), fingerprint="fingerprint-b")
    assert other_code is not None and other_code.key != default.key


@pytest.mark.unit
def test_cache_entry_key_survives_moving_the_project(tmp_path):
    # Paths are project-relative, so a project copied with its mtimes keeps its cache.
    a = _make_project(tmp_path / "a")
    before = _entry(a).key
    b = tmp_path / "b"
    a.rename(b)  # a rename keeps every mtime
    assert _entry(b).key == before


@pytest.mark.unit
def test_cache_entry_marks_freshly_written_inputs_racy(tmp_path):
    root = _make_project(tmp_path)
    (root / "features" / "features.parquet").touch()
    entry = _entry(root)
    assert entry.racy_reason is not None
    assert "features/features.parquet was modified less than 2 s ago" in entry.racy_reason
    # A timestamp in the future (clock skew on a share) can never be trusted either.
    future = time.time() + 3600
    os.utime(root / "features" / "features.parquet", (future, future))
    assert "has a modification time in the future" in _entry(root).racy_reason


@pytest.mark.unit
def test_cache_entry_none_without_project_root_or_with_a_missing_input(tmp_path):
    root = _make_project(tmp_path)
    sources = discover_sources(root)
    from dataclasses import replace

    assert cache_entry(replace(sources, project_root=""), fingerprint=_FP) is None
    (root / "tracked" / "Position_S0" / "object_id_to_track_id.csv").unlink()
    assert cache_entry(sources, fingerprint=_FP) is None


@pytest.mark.unit
def test_code_fingerprint_tracks_source_and_extra():
    def f():
        return 1

    def g():
        return 2

    assert code_fingerprint(f) == code_fingerprint(f)
    assert code_fingerprint(f) != code_fingerprint(g)
    assert code_fingerprint(f, extra=("a",)) != code_fingerprint(f, extra=("b",))
    # Objects without retrievable source (builtins) fall back to their name.
    assert code_fingerprint(len) == code_fingerprint(len)
    assert len(code_fingerprint(f)) == 16


# ------------------------------------------------------------ write and open


@pytest.mark.unit
def test_write_then_open_round_trips_the_table_in_order(tmp_path):
    root = _make_project(tmp_path)
    entry = _entry(root)
    src = _merged_con(rows=5000)
    path = write_cache(src, entry, build_seconds=1.25)
    assert path == entry.parquet_path and path.is_file()
    manifest = json.loads(entry.manifest_path.read_text(encoding="utf-8"))
    assert manifest["key"] == entry.key
    assert manifest["rows"] == 5000
    assert manifest["build_seconds"] == 1.25
    assert not list(entry.directory.glob("*.tmp")), "temp files must be renamed or removed"

    con = duckdb.connect()
    assert open_cached(con, entry)
    try:
        kind = con.execute("SELECT table_type FROM information_schema.tables WHERE table_name = 'merged'").fetchone()
        assert kind == ("VIEW",)
        expected = src.execute("SELECT * FROM merged").fetch_df()
        got = con.execute("SELECT * FROM merged").fetch_df()
        pd.testing.assert_frame_equal(got, expected, check_exact=True)
    finally:
        release(entry.parquet_path)


@pytest.mark.unit
def test_open_cached_misses_without_files_or_with_another_key(tmp_path):
    root = _make_project(tmp_path)
    entry = _entry(root)
    assert not open_cached(duckdb.connect(), entry)
    write_cache(_merged_con(), entry)
    manifest = json.loads(entry.manifest_path.read_text(encoding="utf-8"))
    manifest["key"] = "0" * 64
    entry.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert not open_cached(duckdb.connect(), entry)


@pytest.mark.unit
def test_open_cached_rejects_and_deletes_a_corrupt_file(tmp_path, caplog):
    root = _make_project(tmp_path)
    entry = _entry(root)
    write_cache(_merged_con(), entry)
    entry.parquet_path.write_bytes(b"not a parquet file")
    con = duckdb.connect()
    with caplog.at_level(logging.WARNING, logger="bfs2.analytics.store_cache"):
        assert not open_cached(con, entry)
    assert "unreadable" in caplog.text
    assert not entry.parquet_path.exists() and not entry.manifest_path.exists()
    # The failed attempt leaves no half-made view behind for the fallback build.
    assert con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'merged'").fetchone() == (0,)


@pytest.mark.unit
def test_open_cached_rejects_a_file_that_disagrees_with_its_manifest(tmp_path):
    root = _make_project(tmp_path)
    entry = _entry(root)
    write_cache(_merged_con(rows=4), entry)
    manifest = json.loads(entry.manifest_path.read_text(encoding="utf-8"))
    manifest["rows"] = 5
    entry.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert not open_cached(duckdb.connect(), entry)


@pytest.mark.unit
def test_write_cache_skips_a_racy_entry(tmp_path):
    root = _make_project(tmp_path)
    (root / "features" / "features.parquet").touch()
    entry = _entry(root)
    assert write_cache(_merged_con(), entry) is None
    assert not cache_dir(root).exists()


@pytest.mark.unit
def test_write_cache_skips_when_an_input_changed_during_the_build(tmp_path):
    root = _make_project(tmp_path)
    entry = _entry(root)
    os.utime(root / "features" / "features.parquet", (_HOUR_AGO + 5, _HOUR_AGO + 5))
    assert write_cache(_merged_con(), entry) is None
    assert not entry.parquet_path.exists()
    assert not list(entry.directory.glob("*.tmp"))


@pytest.mark.unit
def test_write_cache_returns_none_when_the_folder_is_not_writable(tmp_path, caplog):
    root = _make_project(tmp_path)
    entry = _entry(root)
    # A FILE where the cache directory should be: mkdir fails on every platform.
    (root / ".data_viewer").mkdir()
    cache_dir(root).write_text("blocker", encoding="utf-8")
    with caplog.at_level(logging.INFO, logger="bfs2.analytics.store_cache"):
        assert write_cache(_merged_con(), entry) is None
    assert "not written" in caplog.text


@pytest.mark.unit
def test_write_cache_refuses_a_type_parquet_cannot_round_trip(tmp_path, caplog):
    # HUGEINT is written to parquet as DOUBLE: publishing it would change the table.
    root = _make_project(tmp_path)
    entry = _entry(root)
    con = duckdb.connect()
    con.execute("CREATE TABLE merged AS SELECT range::HUGEINT AS big FROM range(3)")
    with caplog.at_level(logging.WARNING, logger="bfs2.analytics.store_cache"):
        assert write_cache(con, entry) is None
    assert "round-trip" in caplog.text
    assert not entry.parquet_path.exists()
    assert not list(entry.directory.glob("*.tmp"))


# --------------------------------------------------------------------- prune


def _write_entry(root: Path, **kw):
    entry = _entry(root, **kw)
    assert write_cache(_merged_con(), entry) is not None
    return entry


@pytest.mark.unit
def test_prune_removes_stale_entries_and_abandoned_temp_files(tmp_path):
    root = _make_project(tmp_path)
    old = _write_entry(root)
    abandoned = cache_dir(root) / "merged-x.123.abcd.tmp"
    abandoned.write_bytes(b"partial")
    os.utime(abandoned, (_HOUR_AGO - 60, _HOUR_AGO - 60))
    recent_tmp = cache_dir(root) / "merged-y.456.abcd.tmp"
    recent_tmp.write_bytes(b"still being written")
    # An input changes: the old entry can never be hit again.
    os.utime(root / "features" / "features.parquet", (_HOUR_AGO + 30, _HOUR_AGO + 30))
    new = _write_entry(root)
    assert new.key != old.key
    assert new.parquet_path.exists() and new.manifest_path.exists()
    assert not old.parquet_path.exists() and not old.manifest_path.exists()
    assert not abandoned.exists()
    assert recent_tmp.exists(), "a temp file another writer may still own must survive"


@pytest.mark.unit
def test_prune_keeps_valid_selections_up_to_the_cap(tmp_path):
    assert MAX_CACHE_ENTRIES == 2
    root = _make_project(tmp_path, second_run=True)
    first = _write_entry(root, predictions_name="classifier_predictions/run_a")
    second = _write_entry(root, predictions_name="classifier_predictions/run_b")
    assert first.parquet_path.exists(), "the previous selection is still valid and within the cap"
    third = _write_entry(
        root,
        predictions_name="classifier_predictions/run_a",
        extra_predictions_names=["classifier_predictions/run_b"],
    )
    assert third.parquet_path.exists() and second.parquet_path.exists()
    assert not first.parquet_path.exists(), "the least recently used entry beyond the cap is removed"


@pytest.mark.unit
def test_prune_never_deletes_an_entry_open_in_this_process(tmp_path):
    root = _make_project(tmp_path)
    old = _write_entry(root)
    con = duckdb.connect()
    assert open_cached(con, old)
    try:
        os.utime(root / "features" / "features.parquet", (_HOUR_AGO + 30, _HOUR_AGO + 30))
        _write_entry(root)
        assert old.parquet_path.exists(), "a store still reading this file must keep working"
        assert con.execute("SELECT COUNT(*) FROM merged").fetchone() == (4,)
    finally:
        release(old.parquet_path)
    removed = prune_cache_dir(_entry(root))
    assert old.parquet_path in removed


@pytest.mark.unit
def test_release_counts_each_open_store(tmp_path):
    root = _make_project(tmp_path)
    entry = _write_entry(root)
    assert open_cached(duckdb.connect(), entry)
    assert open_cached(duckdb.connect(), entry)
    release(entry.parquet_path)
    assert store_cache._is_live(entry.parquet_path)
    release(entry.parquet_path)
    assert not store_cache._is_live(entry.parquet_path)
    release(entry.parquet_path)  # an extra release is harmless
    assert not store_cache._is_live(entry.parquet_path)
