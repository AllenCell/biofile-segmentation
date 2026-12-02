"""Tests for the Data Viewer embedding job manager and its on-disk cache (PCA and fake UMAP only)."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.analytics import embedding as emb
from bfs2.analytics import embedding_jobs as jobs
from bfs2.analytics.embedding import EmbeddingConfig
from bfs2.analytics.embedding_jobs import EmbeddingJobManager

TIMEOUT = 60


@pytest.fixture(autouse=True)
def _cold_numba(monkeypatch):
    monkeypatch.setattr(emb, "_WARM", set())


def _frame(n: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "scene_key": np.repeat(["S0", "S1", "S2"], n // 3),
            "timepoint": 0,
            "object_id": np.arange(n),
            "cp_Extent_C0_cell": rng.normal(size=n),
            "cp_Solidity_C0_cell": rng.normal(size=n),
            "gpu_int_mean_C0_nuclei": rng.normal(size=n),
            "cp_Volume_um3_C0_nuclei": rng.normal(size=n),
        }
    )


class Supplier:
    """Counts calls; optionally blocks until released or raises."""

    def __init__(self, frame: pd.DataFrame | None = None, error: Exception | None = None):
        self.frame = frame if frame is not None else _frame()
        self.error = error
        self.calls = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def __call__(self, config):
        self.calls += 1
        self.entered.set()
        assert self.release.wait(TIMEOUT)
        if self.error is not None:
            raise self.error
        return self.frame, len(self.frame)


@pytest.fixture
def manager(tmp_path):
    supplier = Supplier()
    mgr = EmbeddingJobManager(tmp_path / "cache", supplier, signature_fn=lambda config: [("features.csv", 1)])
    yield mgr, supplier
    supplier.release.set()
    mgr.close(timeout=TIMEOUT)


def _fake_umap(calls: list):
    module = types.ModuleType("umap")

    class UMAP:
        def __init__(self, **kwargs):
            calls.append(("init", kwargs))

        def fit_transform(self, X):
            calls.append(("fit", X.shape))
            return np.asarray(X)[:, :2]

    module.UMAP = UMAP  # type: ignore[attr-defined]
    return module


@pytest.mark.unit
def test_submit_runs_writes_cache_and_resubmit_is_a_cache_hit(manager):
    mgr, supplier = manager
    key = mgr.submit(EmbeddingConfig(), slot="p1")
    status = mgr.wait(key, TIMEOUT)
    assert status["state"] == "done" and status["cache_hit"] is False
    assert status["n_embedded"] == 120 and status["n_total"] == 120 and status["n_features"] == 4
    assert {"loading", "preparing", "pca", "writing"} <= set(status["timings"])
    assert status["elapsed_s"] >= 0 and status["reused_input"] is False
    entry = mgr.cache_root / key[:16]
    assert {p.name for p in entry.iterdir()} == {"coords.parquet", "meta.json", "status.json"}
    meta = json.loads((entry / "meta.json").read_text(encoding="utf-8"))
    assert meta["key"] == key and meta["n_embedded"] == 120 and len(meta["components"]) == 4

    again = mgr.submit(EmbeddingConfig(), slot="p1")
    assert again == key and supplier.calls == 1
    status = mgr.status(key)
    assert status["state"] == "done" and status["cache_hit"] is True and status["stage"] == "cached"
    result = mgr.result(key)
    assert list(result.coords.columns) == ["scene_key", "timepoint", "object_id", "x", "y", "sample_rank"]
    fields = result.result_fields(cache_hit=True)
    assert fields["coords_path"] == entry / "coords.parquet" and fields["n_embedded"] == 120
    assert fields["cache_key"] == key and fields["cache_hit"] is True and fields["features_used"]


@pytest.mark.unit
def test_stages_are_reported_in_order(manager, monkeypatch):
    mgr, _ = manager
    stages: list[str] = []
    original = mgr._set_stage

    def record(job, stage):
        stages.append(stage)
        original(job, stage)

    monkeypatch.setattr(mgr, "_set_stage", record)
    mgr.wait(mgr.submit(EmbeddingConfig()), TIMEOUT)
    assert stages == ["loading features", "preparing 120 x 4", "PCA", "writing cache"]


@pytest.mark.unit
def test_latest_submit_supersedes_queued_jobs_of_the_same_slot(manager):
    mgr, supplier = manager
    supplier.release.clear()
    first = mgr.submit(EmbeddingConfig(), slot="p1")
    assert supplier.entered.wait(TIMEOUT)
    middle = mgr.submit(EmbeddingConfig(corr_threshold=0.8), slot="p1")
    other_slot = mgr.submit(EmbeddingConfig(corr_threshold=0.7), slot="p2")
    assert mgr.status(middle)["state"] == "queued"
    last = mgr.submit(EmbeddingConfig(corr_threshold=0.6), slot="p1")
    assert mgr.submit(EmbeddingConfig(corr_threshold=0.6), slot="p1") == last  # identical job is reused
    supplier.release.set()
    assert mgr.wait(first, TIMEOUT)["state"] == "done"
    assert mgr.wait(last, TIMEOUT)["state"] == "done"
    assert mgr.wait(other_slot, TIMEOUT)["state"] == "done"
    status = mgr.status(middle)
    assert status["state"] == "superseded" and "newer map" in status["message"]
    on_disk = json.loads((mgr.cache_root / middle[:16] / "status.json").read_text(encoding="utf-8"))
    assert on_disk["state"] == "superseded"


@pytest.mark.unit
def test_supplier_error_is_reported_with_its_message(tmp_path):
    supplier = Supplier(error=ValueError("no features table under features/"))
    mgr = EmbeddingJobManager(tmp_path / "cache", supplier)
    try:
        key = mgr.submit(EmbeddingConfig())
        status = mgr.wait(key, TIMEOUT)
        assert status["state"] == "error"
        assert status["message"] == "ValueError: no features table under features/"
        fresh = EmbeddingJobManager(tmp_path / "cache", supplier)
        assert fresh.status(key)["state"] == "error"
        assert fresh.status(key)["message"].startswith("ValueError")
        assert mgr.result(key) is None
    finally:
        mgr.close(timeout=TIMEOUT)


@pytest.mark.unit
def test_a_job_that_fails_at_once_keeps_its_error_on_disk(tmp_path, monkeypatch):
    # submit writes the queued status after the worker can already run the job. Its write is slowed here
    # and the supplier fails only once that snapshot is taken, so the worker's error is written first:
    # submit's older snapshot must not land on top of it (a fresh viewer then read "interrupted").
    submitter = threading.current_thread()
    snapshot_taken = threading.Event()
    write_json = jobs._write_json

    def slow_submit_write(path, payload):
        if threading.current_thread() is submitter:
            snapshot_taken.set()  # the worker may now fail the job while this write is pending
            time.sleep(0.3)
        write_json(path, payload)

    monkeypatch.setattr(jobs, "_write_json", slow_submit_write)
    supplier = Supplier(error=ValueError("no features table under features/"))
    supplier.release = snapshot_taken
    mgr = EmbeddingJobManager(tmp_path / "cache", supplier)
    try:
        key = mgr.submit(EmbeddingConfig())
        assert mgr.wait(key, TIMEOUT)["state"] == "error"
        assert EmbeddingJobManager(tmp_path / "cache", supplier).status(key)["state"] == "error"
    finally:
        mgr.close(timeout=TIMEOUT)


@pytest.mark.unit
def test_signature_fn_is_asked_about_the_config_it_keys(tmp_path):
    # Follow-up 22: the input signature depends on the config (a map that reads the predicted
    # class depends on the classifier's files, one that does not never does), so the manager
    # hands signature_fn the config it is keying.
    supplier = Supplier()
    asked: list[EmbeddingConfig] = []

    def signature(config: EmbeddingConfig) -> list:
        asked.append(config)
        return [("predictions.csv", 1)] if "predicted_class" in config.stratify_by else []

    mgr = EmbeddingJobManager(tmp_path / "cache", supplier, signature_fn=signature)
    try:
        plain = EmbeddingConfig()
        by_class = EmbeddingConfig(stratify_by=("predicted_class",))
        assert mgr.key_for({"method": "pca"}) == mgr.key_for(plain) != mgr.key_for(by_class)
        assert asked == [plain, plain, by_class]
        key = mgr.submit(by_class, slot="p1")
        assert key == mgr.key_for(by_class) and asked[-2:] == [by_class, by_class]
        assert mgr.wait(key, TIMEOUT)["state"] == "done"
    finally:
        mgr.close(timeout=TIMEOUT)


@pytest.mark.unit
def test_a_fresh_manager_reattaches_through_the_cache_and_status_file(manager, tmp_path):
    mgr, supplier = manager
    key = mgr.submit(EmbeddingConfig())
    mgr.wait(key, TIMEOUT)
    coords = mgr.result(key).coords
    fresh = EmbeddingJobManager(mgr.cache_root, supplier, signature_fn=lambda config: [("features.csv", 1)])
    status = fresh.status(key)
    assert status["state"] == "done" and status["cache_hit"] is True and status["n_embedded"] == 120
    pd.testing.assert_frame_equal(fresh.result(key).coords, coords)
    assert fresh.submit(EmbeddingConfig()) == key and supplier.calls == 1

    stale = "f" * 64
    (mgr.cache_root / stale[:16]).mkdir()
    (mgr.cache_root / stale[:16] / "status.json").write_text(
        json.dumps({"key": stale, "state": "running", "instance": "another-process"}), encoding="utf-8"
    )
    assert fresh.status(stale)["state"] == "interrupted"
    assert fresh.status("0" * 64)["state"] == "unknown"


@pytest.mark.unit
def test_a_layout_change_reuses_the_prepared_input(manager, monkeypatch):
    calls: list = []
    monkeypatch.setitem(sys.modules, "umap", _fake_umap(calls))
    mgr, supplier = manager
    mgr.wait(mgr.submit(EmbeddingConfig()), TIMEOUT)
    first = mgr.wait(mgr.submit(EmbeddingConfig(method="umap")), TIMEOUT)
    second = mgr.wait(mgr.submit(EmbeddingConfig(method="umap", min_dist=0.4)), TIMEOUT)
    assert supplier.calls == 1
    assert first["reused_input"] is True and second["reused_input"] is True
    assert "compile" in first["timings"] and "compile" not in second["timings"]
    assert "preparing" not in second["timings"] and "layout" in second["timings"]
    mgr.wait(mgr.submit(EmbeddingConfig(corr_threshold=0.5)), TIMEOUT)
    assert supplier.calls == 2
    mgr.wait(mgr.submit(EmbeddingConfig(corr_threshold=0.5, max_objects=60)), TIMEOUT)
    assert supplier.calls == 3  # a smaller sample is a different set of rows


@pytest.mark.unit
def test_warm_up_runs_once_on_the_worker(manager, monkeypatch):
    calls: list = []
    monkeypatch.setitem(sys.modules, "umap", _fake_umap(calls))
    mgr, _ = manager
    key = mgr.warm_up("umap")
    assert key == "warmup:umap:0"
    assert mgr.wait(key, TIMEOUT)["state"] == "done"
    assert mgr.warm_up("umap") is None
    assert [c[0] for c in calls] == ["init", "fit"]
    assert not (mgr.cache_root / key[:16]).exists()
    assert mgr.warm_up("pca") is None


@pytest.mark.unit
def test_warm_up_twice_before_it_runs_queues_one_job(manager, monkeypatch):
    calls: list = []
    monkeypatch.setitem(sys.modules, "umap", _fake_umap(calls))
    mgr, supplier = manager
    supplier.release.clear()
    blocker = mgr.submit(EmbeddingConfig())
    assert supplier.entered.wait(TIMEOUT)
    assert mgr.warm_up("umap") == mgr.warm_up("umap")
    supplier.release.set()
    mgr.wait(blocker, TIMEOUT)
    mgr.wait("warmup:umap:0", TIMEOUT)
    assert [c[0] for c in calls] == ["init", "fit"]


@pytest.mark.unit
def test_prune_keeps_the_newest_entries(manager):
    mgr, _ = manager
    keys = []
    for i, threshold in enumerate((0.95, 0.9, 0.85, 0.8)):
        key = mgr.submit(EmbeddingConfig(corr_threshold=threshold))
        mgr.wait(key, TIMEOUT)
        stamp = 1_000_000 + i
        for f in (mgr.cache_root / key[:16]).iterdir():
            os.utime(f, (stamp, stamp))
        keys.append(key)
    removed = mgr.prune(max_entries=2)
    assert sorted(removed) == sorted(k[:16] for k in keys[:2])
    assert mgr.result(keys[0]) is None and mgr.status(keys[0])["state"] == "unknown"
    assert mgr.result(keys[3]) is not None
    assert mgr.prune(max_entries=10, max_bytes=1) == [keys[3][:16], keys[2][:16]]
    assert not any(mgr.cache_root.iterdir())
    assert EmbeddingJobManager(mgr.cache_root.parent / "absent", Supplier()).prune() == []


@pytest.mark.unit
def test_a_file_vanishing_during_prune_does_not_fail_the_finished_map(manager, monkeypatch):
    mgr, _ = manager
    other = mgr.cache_root / "0123456789abcdef"
    other.mkdir(parents=True)
    (other / jobs.COORDS_FILE).write_bytes(b"x")
    tmp = other / f".{jobs.STATUS_FILE}.1-deadbeef.tmp"
    tmp.write_text("{}", encoding="utf-8")
    real_is_file = Path.is_file

    def racing_is_file(self, *args, **kwargs):
        found = real_is_file(self, *args, **kwargs)
        if self == tmp:
            self.unlink()  # a concurrent status write replaced it after iterdir() listed it
        return found

    monkeypatch.setattr(Path, "is_file", racing_is_file)
    key = mgr.submit(EmbeddingConfig())
    status = mgr.wait(key, TIMEOUT)
    assert status["state"] == "done", status.get("message")
    assert mgr.result(key) is not None
    assert not tmp.exists()


@pytest.mark.unit
def test_close_supersedes_queued_jobs_and_refuses_new_ones(tmp_path):
    supplier = Supplier()
    supplier.release.clear()
    mgr = EmbeddingJobManager(tmp_path / "cache", supplier)
    running = mgr.submit(EmbeddingConfig(), slot="a")
    assert supplier.entered.wait(TIMEOUT)
    queued = mgr.submit(EmbeddingConfig(corr_threshold=0.5), slot="b")
    mgr.close(timeout=0)
    assert mgr.status(queued)["state"] == "superseded"
    supplier.release.set()
    assert mgr.wait(running, TIMEOUT)["state"] == "done"
    mgr.close(timeout=TIMEOUT)
    with pytest.raises(RuntimeError, match="closed"):
        mgr.submit(EmbeddingConfig())


@pytest.mark.unit
def test_submit_accepts_request_like_objects_and_explicit_columns(manager):
    mgr, _ = manager

    class Request:
        method = "pca"
        corr_threshold = 0.99
        output_dir = Path("ignored")

    key = mgr.submit(Request(), columns=["cp_Extent_C0_cell", "cp_Solidity_C0_cell"])
    status = mgr.wait(key, TIMEOUT)
    assert status["state"] == "done" and status["n_features"] == 2
    assert key == mgr.key_for(EmbeddingConfig(corr_threshold=0.99), ["cp_Extent_C0_cell", "cp_Solidity_C0_cell"])
    assert key != mgr.key_for(EmbeddingConfig(corr_threshold=0.99))


@pytest.mark.unit
def test_read_cached_rejects_incomplete_foreign_or_corrupt_entries(manager):
    mgr, _ = manager
    key = mgr.submit(EmbeddingConfig())
    mgr.wait(key, TIMEOUT)
    entry = mgr.cache_root / key[:16]
    assert jobs.read_cached(mgr.cache_root, key) is not None
    assert jobs.read_cached(mgr.cache_root, key[:16] + "0" * 48) is None  # same directory, different key
    (entry / "coords.parquet").write_bytes(b"not a parquet file")
    assert jobs.read_cached(mgr.cache_root, key) is None
    (entry / "meta.json").write_text("{broken", encoding="utf-8")
    assert jobs.read_cached(mgr.cache_root, key) is None


@pytest.mark.unit
def test_default_cache_root_and_features_guard(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    assert jobs.default_cache_root(project) == project / ".data_viewer" / "cache" / "embeddings"
    monkeypatch.setattr(jobs, "_writable", lambda path: False)
    monkeypatch.setattr(jobs, "USER_CACHE_HOME", tmp_path / "home")
    fallback = jobs.default_cache_root(project)
    assert fallback.parent.parent == tmp_path / "home" and fallback.name == "embeddings"
    with pytest.raises(ValueError, match="features"):
        EmbeddingJobManager(project / "features" / "cache", Supplier())


@pytest.mark.unit
def test_writable_walks_up_to_an_existing_parent(tmp_path):
    assert jobs._writable(tmp_path / "a" / "b" / "c")


@pytest.mark.unit
def test_atomic_write_retries_a_locked_replace_then_gives_up(tmp_path, monkeypatch):
    target = tmp_path / "status.json"
    failures = {"left": 2}
    real_replace = os.replace

    def flaky(src, dst):
        if failures["left"]:
            failures["left"] -= 1
            raise PermissionError("locked")
        real_replace(src, dst)

    monkeypatch.setattr(jobs.os, "replace", flaky)
    monkeypatch.setattr(jobs.time, "sleep", lambda s: None)
    jobs._write_json(target, {"state": "done"})
    assert json.loads(target.read_text(encoding="utf-8")) == {"state": "done"}

    monkeypatch.setattr(jobs.os, "replace", lambda src, dst: (_ for _ in ()).throw(PermissionError("locked")))
    with pytest.raises(PermissionError):
        jobs._write_json(target, {"state": "error"})
    assert [p.name for p in tmp_path.iterdir()] == ["status.json"]  # no temp file left behind


@pytest.mark.unit
def test_status_write_failure_does_not_fail_the_job(manager, monkeypatch):
    mgr, _ = manager

    def broken(path, payload):
        raise OSError("disk full")

    monkeypatch.setattr(jobs, "_write_json", broken)
    monkeypatch.setattr(jobs, "write_cache", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    key = mgr.submit(EmbeddingConfig())
    status = mgr.wait(key, TIMEOUT)
    assert status["state"] == "error" and "disk full" in status["message"]
