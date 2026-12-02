"""Tests for bfs2.analytics.explore.views: project views, the merged parquet cache, column semantics."""

from __future__ import annotations

import os
import threading
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

duckdb = pytest.importorskip("duckdb")
pd = pytest.importorskip("pandas")

from bfs2.analytics.explore import views as V  # noqa: E402
from bfs2.analytics.track_data import DataSources  # noqa: E402

pytestmark = pytest.mark.unit

STEM = "3500008161_20251118_Nikon1_25.23_40.6"
CHAIN = "_BROffsetCorrected_Crop"


def _project(
    root: Path,
    *,
    scenes: int = 3,
    per_scene: int = 4,
    timepoints: int = 1,
    classes: bool = True,
    tracking_runs: int = 0,
) -> Path:
    """A tiny project: features (parquet), optional classifier run, optional tracking runs of scene S0."""
    rows = []
    for s in range(scenes):
        for t in range(timepoints):
            for o in range(1, per_scene + 1):
                rows.append(
                    {
                        "scene_id": f"{STEM}_S{s}",
                        "timepoint": t,
                        "object_id": o,
                        f"gpu_volume_um3_C0_nuclei{CHAIN}": float(100 * (s + 1) + o),
                        f"gpu_int_mean_C0_nuclei{CHAIN}": float(10 * o),
                    }
                )
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "features" / "features.parquet")
    if classes:
        run = root / "classifier_predictions" / "rf_20260101"
        run.mkdir(parents=True)
        pred = pd.DataFrame(
            [
                {"scene_id": r["scene_id"], "timepoint": r["timepoint"], "object_id": r["object_id"]}
                | {"predicted_class": "a" if r["object_id"] % 2 else "b", "confidence": 0.9}
                for r in rows
            ]
        )
        pred.to_csv(run / "predictions.csv", index=False)
    for i in range(tracking_runs):
        folder = root / "tracked" / f"run{i}" / f"{STEM}_S0"
        folder.mkdir(parents=True)
        lut = pd.DataFrame(
            [
                {"scene_id": f"{STEM}_S0", "timepoint": t, "object_id": o, "track_id": o + 100 * i, "parent_id": None}
                for t in range(timepoints)
                for o in range(1, per_scene + 1)
            ]
        )
        lut.to_csv(folder / "object_id_to_track_id.csv", index=False)
        stamp = time.time() - 1000 + 100 * i
        os.utime(folder / "object_id_to_track_id.csv", (stamp, stamp))
    return root


# --------------------------------------------------------------------------- one run per scene


def _touch(path: Path, mtime: float) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")
    os.utime(path, (mtime, mtime))
    return path.as_posix()


def test_run_folder_scene_uses_last_delimited_token(tmp_path):
    """The views select runs by the store's rule (track_data._run_scene_key)."""
    from bfs2.analytics.track_data import _run_scene_key

    assert _run_scene_key(tmp_path / f"{STEM}_S0", None, None) == "S0"
    assert _run_scene_key(tmp_path / f"{STEM}_S0_BASELINE_r25", None, None) == "S0"
    assert _run_scene_key(tmp_path / "Lattice_AICS61_H2B_S3", None, None) == "S3"
    assert _run_scene_key(tmp_path / "plainname", None, None) == "plainname"


def test_select_one_tracking_run_per_scene_keeps_newest_lut_and_its_stats(tmp_path):
    tracked = tmp_path / "tracked"
    old = _touch(tracked / "a" / f"{STEM}_S0" / "object_id_to_track_id.csv", 1000)
    new = _touch(tracked / "b" / f"{STEM}_S0_BASELINE_r25" / "object_id_to_track_id.csv", 2000)
    other = _touch(tracked / "a" / f"{STEM}_S1" / "object_id_to_track_id.csv", 500)
    stats_new = _touch(tracked / "b" / f"{STEM}_S0_BASELINE_r25" / "tracking_statistics.csv", 2000)
    stats_old = _touch(tracked / "a" / f"{STEM}_S0" / "tracking_statistics.csv", 3000)
    sources = DataSources(
        features_glob="f.parquet",
        features_is_parquet=True,
        lut_globs=[old, new, other],
        tracking_stats_globs=[stats_old, stats_new],
        project_root=tmp_path.as_posix(),
    )
    narrowed, runs = V.select_one_tracking_run_per_scene(sources)
    assert narrowed.lut_globs == sorted([new, other])
    assert narrowed.tracking_stats_globs == [stats_new]  # same folder as the chosen LUT, not the newer stats
    assert set(runs) == {f"b/{STEM}_S0_BASELINE_r25", f"a/{STEM}_S1"}
    again, _ = V.select_one_tracking_run_per_scene(narrowed)
    assert again.lut_globs == narrowed.lut_globs


def test_select_one_tracking_run_per_scene_never_borrows_another_runs_stats(tmp_path, caplog):
    """Follow-up 13: the chosen LUT's folder has no statistics, so its scene gets none (and the log says why)."""
    tracked = tmp_path / "tracked"
    old = _touch(tracked / "a" / f"{STEM}_S0" / "object_id_to_track_id.csv", 1000)
    new = _touch(tracked / "b" / f"{STEM}_S0" / "object_id_to_track_id.csv", 2000)
    stats_old = _touch(tracked / "a" / f"{STEM}_S0" / "tracking_statistics.csv", 1000)
    sources = DataSources(
        features_glob="f.parquet",
        features_is_parquet=True,
        lut_globs=[old, new],
        tracking_stats_globs=[stats_old],
        project_root=tmp_path.as_posix(),
    )
    with caplog.at_level("WARNING", logger="bfs2.analytics.track_data"):
        narrowed, runs = V.select_one_tracking_run_per_scene(sources)
    assert narrowed.lut_globs == [new]
    assert narrowed.tracking_stats_globs == []
    assert runs == (f"b/{STEM}_S0",)
    assert f"'a/{STEM}_S0'" in caplog.text


def test_select_one_tracking_run_per_scene_groups_positions_without_a_scene_token(tmp_path):
    """Follow-up 15: ``Pos1_C1``/``Pos1_C2`` hold the same position's LUT (scene_id ``Pos1``); only the newest stays."""
    tracked = tmp_path / "tracked"
    paths = []
    for folder, mtime in (("Pos1_C1", 1000), ("Pos1_C2", 2000)):
        lut = tracked / "run" / folder / "object_id_to_track_id.csv"
        lut.parent.mkdir(parents=True)
        lut.write_text("scene_id,timepoint,object_id,track_id,parent_id\nPos1,0,1,1,\n", encoding="utf-8")
        os.utime(lut, (mtime, mtime))
        paths.append(lut.as_posix())
    sources = DataSources(
        features_glob="f.parquet", features_is_parquet=True, lut_globs=paths, project_root=tmp_path.as_posix()
    )
    narrowed, runs = V.select_one_tracking_run_per_scene(sources)
    assert narrowed.lut_globs == [paths[1]]
    assert runs == ("run/Pos1_C2",)


def test_open_view_never_fans_out_when_a_scene_was_tracked_twice(tmp_path):
    root = _project(tmp_path / "p", scenes=1, per_scene=5, tracking_runs=2)
    view = V.open_view(root, cache_root=tmp_path / "cache")
    try:
        assert view.execute("SELECT COUNT(*) FROM merged")[0][0] == 5
        assert view.tracking_runs == (f"run1/{STEM}_S0",)
        assert view.execute("SELECT MIN(track_id) FROM merged")[0][0] == 101  # the newer run's ids
    finally:
        view.close()


# --------------------------------------------------------------------------- cache


def test_open_view_builds_then_hits_the_project_cache(tmp_path):
    root = _project(tmp_path / "p")
    first = V.open_view(root)
    first.close()
    assert first.cache_state == "built"
    assert first.cache_path.parent == root / ".data_viewer" / "cache"
    assert not any((root / "features").glob("explore_*"))
    second = V.open_view(root, label="plate")
    try:
        assert second.cache_state == "hit"
        assert second.cache_path == first.cache_path
        assert second.label == "plate"
        assert second.features_file == "features/features.parquet"
        assert second.features_format == "parquet"
        assert [r.class_column for r in second.classifier_runs] == ["predicted_class"]
    finally:
        second.close()


def test_open_view_rebuilds_and_prunes_when_a_source_changes(tmp_path):
    root = _project(tmp_path / "p")
    old = V.open_view(root)
    old.close()
    pred = root / "classifier_predictions" / "rf_20260101" / "predictions.csv"
    pred.write_text(pred.read_text(encoding="utf-8").replace(",a,", ",c,"), encoding="utf-8")
    new = V.open_view(root)
    try:
        assert new.cache_state == "built"
        assert new.cache_path != old.cache_path
        assert not old.cache_path.exists()
        assert new.execute("SELECT COUNT(*) FROM merged WHERE predicted_class = 'c'")[0][0] > 0
    finally:
        new.close()


def test_open_view_rebuilds_when_the_plate_map_changes(tmp_path):
    from bfs2.analytics.plate_map import plate_map_path, write_plate_map

    root = _project(tmp_path / "p")

    def plate_map(compound: str) -> None:
        frame = pd.DataFrame(
            {
                "scene_id": [f"{STEM}_S{s}" for s in range(3)],
                "Metadata_Plate": ["P1"] * 3,
                "Metadata_Well": ["A01", "A02", "A03"],
                "Metadata_Compound": [compound] * 3,
            }
        )
        write_plate_map(plate_map_path(root), frame)

    plate_map("DMSO")
    old = V.open_view(root)
    old.close()
    plate_map("Taxol")
    new = V.open_view(root)
    try:
        assert new.cache_state == "built"
        assert new.execute("SELECT DISTINCT Metadata_Compound FROM merged") == [("Taxol",)]
    finally:
        new.close()


def test_open_view_falls_back_to_user_cache_when_project_is_read_only(tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    monkeypatch.setattr(V, "USER_CACHE_HOME", tmp_path / "home")
    real_access = os.access
    monkeypatch.setattr(V.os, "access", lambda p, mode: False if Path(p) == root else real_access(p, mode))
    view = V.open_view(root)
    try:
        assert view.cache_path.is_relative_to(tmp_path / "home")
        assert not (root / ".data_viewer").exists()
    finally:
        view.close()


def test_candidate_cache_dirs_refuses_features_folder(tmp_path):
    with pytest.raises(V.ExploreError, match="features"):
        V.candidate_cache_dirs(tmp_path, tmp_path / "features" / "cache")
    dirs = V.candidate_cache_dirs(tmp_path, None)
    assert dirs[0] == tmp_path / ".data_viewer" / "cache"


def test_open_view_without_features_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="feature extraction"):
        V.open_view(tmp_path)


def test_concurrent_cold_opens_build_once(tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    calls = []
    real = V._copy_store_to_parquet

    def counting(*args, **kwargs):
        calls.append(1)
        time.sleep(0.2)
        return real(*args, **kwargs)

    monkeypatch.setattr(V, "_copy_store_to_parquet", counting)
    opened: list[V.ProjectView] = []
    threads = [threading.Thread(target=lambda: opened.append(V.open_view(root))) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1
    assert sorted(v.cache_state for v in opened) == ["built", "hit"]
    for v in opened:
        v.close()


def test_cache_stores_nan_as_null(tmp_path):
    root = tmp_path / "p"
    (root / "features").mkdir(parents=True)
    con = duckdb.connect()
    target = (root / "features" / "features.parquet").as_posix()
    con.execute(
        "COPY (SELECT 'S' || (range % 2) AS scene_id, 0 AS timepoint, range AS object_id, "
        "CASE WHEN range = 1 THEN 'NaN'::DOUBLE ELSE range::DOUBLE END AS gpu_volume_um3_C0_nuclei "
        f"FROM range(4)) TO '{target}' (FORMAT parquet)"
    )
    con.close()
    view = V.open_view(root)
    try:
        assert view.execute("SELECT COUNT(*) - COUNT(gpu_volume_um3_C0_nuclei) FROM merged")[0][0] == 1
        assert view.missing_expr("gpu_volume_um3_C0_nuclei") == '("gpu_volume_um3_C0_nuclei" IS NULL)'
    finally:
        view.close()


# --------------------------------------------------------------------------- connection


def test_view_connection_can_read_nothing_but_its_cache(tmp_path):
    root = _project(tmp_path / "p")
    other = tmp_path / "secret.csv"
    other.write_text("a\n1\n", encoding="utf-8")
    view = V.open_view(root)
    try:
        with pytest.raises(duckdb.Error):
            view.execute(f"SELECT * FROM read_csv_auto('{other.as_posix()}')")
        with pytest.raises(duckdb.Error):
            view.execute("SET enable_external_access=true")
    finally:
        view.close()


def test_execute_interrupts_a_slow_query(tmp_path):
    root = _project(tmp_path / "p")
    view = V.open_view(root, limits=V.ViewLimits(memory_limit_mb=256, threads=1, timeout_s=0.2))
    try:
        with pytest.raises(V.QueryTimeout, match="was stopped"):
            view.execute("SELECT COUNT(*) FROM range(100000000000) a")
        assert view.execute("SELECT 1")[0][0] == 1
    finally:
        view.close()


def test_closed_view_refuses_queries(tmp_path):
    view = V.open_view(_project(tmp_path / "p"))
    view.close()
    view.close()
    assert view.closed
    with pytest.raises(V.ExploreError, match="closed"):
        view.execute("SELECT 1")


def test_execute_waiting_on_a_close_refuses_instead_of_using_the_closed_connection(tmp_path):
    """Test that a query queued behind close() raises ExploreError, not a DuckDB connection error.

    Regression: execute() checked ``_closed`` before taking the lock, so a query that passed the
    check and then waited while close() ran went on to the closed connection.
    """
    view = V.open_view(_project(tmp_path / "p"))
    inner = threading.Lock()
    waiting = threading.Event()

    class _SignallingLock:
        def __enter__(self):
            waiting.set()
            inner.acquire()

        def __exit__(self, *exc):
            inner.release()

    inner.acquire()  # stands in for close() holding the view's lock
    view._lock = _SignallingLock()  # type: ignore[assignment]
    errors: list[BaseException] = []

    def query() -> None:
        try:
            view.execute("SELECT 1")
        except BaseException as exc:  # noqa: BLE001 - the test asserts on the type
            errors.append(exc)

    worker = threading.Thread(target=query)
    worker.start()
    try:
        assert waiting.wait(5)
        view._closed = True
        view.con.close()
    finally:
        # Also on a failed wait: a worker reaching the lock late must not block on it forever.
        inner.release()
        worker.join(5)
    assert len(errors) == 1 and isinstance(errors[0], V.ExploreError), errors


class _TimedOutEvent(threading.Event):
    """An Event whose wait() reports a timeout at once, as if the worker reached the lock late."""

    def wait(self, timeout: float | None = None) -> bool:
        return False


def test_close_race_test_frees_its_worker_when_its_wait_times_out(tmp_path, monkeypatch):
    """Test that a timed-out wait in the close-race test above cannot strand its worker thread.

    Regression: ``assert waiting.wait(5)`` ran before ``inner.release()`` with no cleanup, so a
    worker that reached the lock after the five seconds blocked on ``inner.acquire()`` for good,
    and that non-daemon thread kept the test process from ever exiting.
    """
    real = threading
    locks: list[threading.Lock] = []
    workers: list[threading.Thread] = []

    def make_lock() -> threading.Lock:
        locks.append(real.Lock())
        return locks[-1]

    def make_thread(*args, **kwargs) -> threading.Thread:
        workers.append(real.Thread(*args, **kwargs))
        return workers[-1]

    fake = SimpleNamespace(Lock=make_lock, Thread=make_thread, Event=_TimedOutEvent)
    monkeypatch.setitem(globals(), "threading", fake)
    try:
        with pytest.raises(AssertionError):
            test_execute_waiting_on_a_close_refuses_instead_of_using_the_closed_connection(tmp_path)
        assert len(workers) == 1
        workers[0].join(5)
        assert not workers[0].is_alive(), "the worker is still blocked on the test's lock"
    finally:
        for lock in locks:  # unblock a stranded worker so this test itself cannot hang the run
            if lock.locked():
                lock.release()
        for worker in workers:
            worker.join(5)


def test_view_column_helpers(tmp_path):
    view = V.open_view(_project(tmp_path / "p"))
    try:
        vol = f"gpu_volume_um3_C0_nuclei{CHAIN}"
        assert view.is_numeric(vol)
        assert not view.is_numeric("scene_id")
        assert vol in view.numeric_columns()
    finally:
        view.close()


def test_default_limits_are_bounded():
    lim = V.default_limits()
    assert 256 <= lim.memory_limit_mb <= 4096
    assert lim.threads >= 2
    assert lim.timeout_s == 60.0


# --------------------------------------------------------------------------- ViewCache


def test_view_cache_reuses_until_sources_change(tmp_path):
    root = _project(tmp_path / "p")
    cache = V.ViewCache()
    try:
        a = cache.get(root)
        assert cache.get(root, label="x") is a and a.label == "x"
        feat = root / "features" / "features.parquet"
        os.utime(feat, (time.time() + 5, time.time() + 5))
        b = cache.get(root)
        assert b is not a and a.closed
    finally:
        cache.close()
    assert b.closed and len(cache) == 0


def test_view_cache_evicts_least_recently_used(tmp_path):
    p1, p2 = _project(tmp_path / "p1"), _project(tmp_path / "p2")
    cache = V.ViewCache(max_views=1)
    try:
        first = cache.get(p1)
        cache.get(p2)
        assert first.closed and len(cache) == 1
    finally:
        cache.close()


def test_view_cache_evicts_idle_views(tmp_path):
    now = [0.0]
    cache = V.ViewCache(idle_seconds=10, clock=lambda: now[0])
    try:
        view = cache.get(_project(tmp_path / "p"))
        now[0] = 11.0
        assert cache.evict_idle() == [view.label]
        assert view.closed
    finally:
        cache.close()


def test_projects_sharing_a_cache_root_keep_each_others_caches(tmp_path):
    """Test that building one project's cache in a shared cache_root never deletes another's.

    Regression: every project cached straight into ``cache_root`` and the build pruned every
    other ``explore_merged.*.parquet`` there, so alternating two projects rebuilt both every time.
    """
    shared = tmp_path / "cache"
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    first = V.open_view(a, cache_root=shared)
    first.close()
    V.open_view(b, cache_root=shared).close()
    assert first.cache_path.is_file()
    again = V.open_view(a, cache_root=shared)
    try:
        assert again.cache_state == "hit" and again.cache_path == first.cache_path
        assert again.cache_path.is_relative_to(shared)
    finally:
        again.close()


def test_view_cache_rejects_zero_size():
    with pytest.raises(ValueError, match="max_views"):
        V.ViewCache(max_views=0)


# --------------------------------------------------------------------------- helpers and semantics


def test_round_sig_and_quote_ident():
    assert V.round_sig(1234.5678) == 1235.0
    assert V.round_sig(0.000123456) == 0.0001235
    assert V.round_sig(Decimal("2.5")) == 2.5
    assert V.round_sig(float("nan")) is None
    assert V.round_sig(0.0) == 0.0
    assert V.round_sig(7) == 7 and V.round_sig(True) is True and V.round_sig("x") == "x"
    assert V.quote_ident('a"b') == '"a""b"'


@pytest.mark.parametrize(
    ("name", "family", "channel", "compartment"),
    [
        (f"gpu_volume_um3_C0_nuclei{CHAIN}", "morphology", "C0", "nuclei"),
        ("gpu_int_mean_C1_cell", "intensity", "C1", "cell"),
        ("gpu_centroid_z_um_C0_nuclei", "location", "C0", "nuclei"),
        ("cp_Contrast_3_00_64_C1_nuclei", "texture", "C1", "nuclei"),
        ("cp_Entropy_3_01_64_C0_cell", "texture", "C0", "cell"),
        ("cp_Location_CenterMassIntensity_X_C1_nuclei", "location", "C1", "nuclei"),
        ("cp_NeighborLabelIDs_C0_nuclei", "neighbors", "C0", "nuclei"),
        ("cp_Intensity_MeanIntensity_C0_nuclei", "intensity", "C0", "nuclei"),
        ("cp_Volume_C2_nuclei", "morphology", "C2", "nuclei"),
        ("cp_Correlation_Pearson_C0xC1_nuclei", "intensity", "C0xC1", "nuclei"),
        ("trk_final_age", "tracking", None, None),
        ("class__rf_2026", "classifier", None, None),
        ("confidence", "classifier", None, None),
        ("emb_0", "embedding", None, None),
        ("scene_id", "id", None, None),
        ("Metadata_Well", "metadata", None, None),
        ("something_else", "other", None, None),
    ],
)
def test_classify_column(name, family, channel, compartment):
    info = V.classify_column(name)
    assert (info.family, info.channel, info.compartment) == (family, channel, compartment)


def test_classify_column_strips_the_chain_into_the_stem():
    info = V.classify_column(f"gpu_volume_um3_C0_nuclei{CHAIN}")
    assert info.stem == "gpu_volume_um3_C0_nuclei"
    assert info.image_chain == CHAIN[1:]
    assert info.source == "gpu"


def test_common_suffix():
    cols = [f"gpu_volume_um3_C0_nuclei{CHAIN}", f"gpu_int_mean_C0_nuclei{CHAIN}", "scene_id"]
    assert V.common_suffix(cols) == CHAIN
    assert V.common_suffix(["scene_id", "cp_Volume_C0_nuclei"]) == ""


def test_resolve_column_exact_stem_case_ambiguous_unknown():
    cols = [f"gpu_volume_um3_C0_nuclei{CHAIN}", f"gpu_volume_um3_C1_nuclei{CHAIN}", "predicted_class"]
    assert V.resolve_column("predicted_class", cols) == "predicted_class"
    assert V.resolve_column("gpu_volume_um3_C0_nuclei", cols) == cols[0]
    assert V.resolve_column("PREDICTED_CLASS", cols) == "predicted_class"
    with pytest.raises(V.ColumnResolutionError) as amb:
        V.resolve_column("gpu_volume_um3", cols)
    assert amb.value.candidates == cols[:2]
    with pytest.raises(V.ColumnResolutionError, match="Did you mean") as unknown:
        V.resolve_column("gpu_volum_um3_C0_nuclei", cols)
    assert "gpu_volume_um3_C0_nuclei" in unknown.value.suggestions


def test_scene_name_tokens():
    tokens = V.scene_name_tokens("3500008161_20251118_Nikon1_25.23_40.6_S12")
    assert (tokens["barcode"], tokens["date"], tokens["instrument"], tokens["source"]) == (
        "3500008161",
        "20251118",
        "Nikon1",
        "parsed",
    )
    assert V.scene_name_tokens("3500008437_20260217_Nikon0_1stpass_S0")["instrument"] == "Nikon0"
    lattice = V.scene_name_tokens("20260220_H2B lumenoid_concatenated_4 stacks_5min_tp100-399_S0")
    assert lattice["barcode"] is None and lattice["date"] == "20260220" and lattice["instrument"] is None
    assert V.scene_name_tokens("x_20251399_S1")["date"] is None


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((10, 5, 1, False), "timelapse_tracked"),
        ((10, 0, 1, False), "timelapse_untracked"),
        ((1, 0, 25, True), "plate"),
        ((1, 0, 25, False), "single_timepoint_multiscene"),
        ((1, 0, 1, False), "single_timepoint"),
    ],
)
def test_infer_data_type(args, expected):
    assert V.infer_data_type(*args) == expected


def test_unreadable_cache_file_is_discarded_and_rebuilt(tmp_path):
    root = _project(tmp_path / "p")
    first = V.open_view(root)
    first.close()
    first.cache_path.write_bytes(b"not parquet")
    again = V.open_view(root)
    try:
        assert again.cache_state == "built"
        assert again.execute("SELECT COUNT(*) FROM merged")[0][0] == 12
    finally:
        again.close()


def test_no_writable_cache_directory_raises_permission_error(tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    monkeypatch.setattr(V.os, "access", lambda p, mode: False)
    with pytest.raises(PermissionError, match="cache_root"):
        V.open_view(root, cache_root=tmp_path / "c")


def test_replace_retries_a_sharing_violation(tmp_path, monkeypatch):
    calls = []
    real = os.replace

    def flaky(src, dst):
        calls.append(1)
        if len(calls) == 1:
            raise PermissionError("in use")
        real(src, dst)

    monkeypatch.setattr(V.os, "replace", flaky)
    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_text("x", encoding="utf-8")
    V._replace_into_place(src, dst)
    assert dst.read_text(encoding="utf-8") == "x" and len(calls) == 2


def test_every_classifier_run_becomes_a_column(tmp_path):
    root = _project(tmp_path / "p")
    older = root / "classifier_predictions" / "rf_20260101" / "predictions.csv"
    newer = root / "classifier_predictions" / "rf_20260202" / "predictions.csv"
    newer.parent.mkdir()
    newer.write_text(older.read_text(encoding="utf-8"), encoding="utf-8")
    stamp = time.time() - 3600
    os.utime(older, (stamp, stamp))
    view = V.open_view(root)
    try:
        runs = view.classifier_runs
        assert [r.primary for r in runs] == [True, False]
        assert runs[0].name.endswith("rf_20260202") and runs[1].class_column.startswith("class__")
        assert runs[1].confidence_column is not None and runs[1].confidence_column.startswith("conf__")
    finally:
        view.close()


def test_view_cache_reopens_when_the_cache_file_is_gone(tmp_path):
    root = _project(tmp_path / "p")
    cache = V.ViewCache()
    try:
        a = cache.get(root)
        a.cache_path.unlink()
        b = cache.get(root)
        assert b is not a and b.cache_state == "built"
        assert not V.ViewCache._is_current(a)
    finally:
        cache.close()


def test_features_parquet_directory_is_keyed_by_its_files(tmp_path):
    folder = tmp_path / "features" / "features.parquet"
    folder.mkdir(parents=True)
    pd.DataFrame({"scene_id": ["S0"], "timepoint": [0], "object_id": [1]}).to_parquet(folder / "part0.parquet")
    sources = DataSources(features_glob=f"{folder.as_posix()}/*.parquet", features_is_parquet=True)
    assert V._feature_files(sources) == [folder / "part0.parquet"]
    assert V.classify_column("cp_Number_Object_Number_C0_nuclei").family == "id"
