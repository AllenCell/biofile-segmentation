"""Unit tests for OME-Zarr conversion atomicity and stage-thread unwinding (M06).

Two defects, both of which let a broken conversion look like a good one:

* A conversion that died partway left its half-written store at the published
  path. Its unwritten chunks read back as the fill value — zeros — and the
  ``exists()`` guard then reported the wreck as ``SKIPPED (exists)`` on the
  next run. ``convert_folder`` compounded it by reporting ``status="completed"``
  with ``failed=1``.
* A raise inside ``_compressor_stage`` stopped it draining ``read_q``, the
  reader threads blocked forever inside a full ``read_q.put()``, and
  ``reader_thread.join()`` ran before the ``_thread_errors`` check — so the
  process hung instead of reporting.

Plus the review round on the same code:

* The publish rename had no ``win_safe_path`` and no retry, and its ``finally``
  deleted the staging tree — so a transient Windows file lock destroyed a
  *completed* conversion, which is worse than the partial store it replaced.
* Only the position route was atomic; the per-file route and the combined time
  series still published in place.
* ``_wrap_stage`` caught ``Exception``, so a ``BaseException`` still stranded
  the other two stages, and the short-batch abort counted backwards when the
  compressor returned too many buffers.

And the round after that, where the atomicity promise turned out to be half
delivered:

* ``overwrite=True`` still ``rmtree``'d the previous good output *before* the
  conversion started, so a failure hours later left the operator with neither
  the old store nor a new one — and the publish deleted the destination and
  *then* renamed, so an ``rmtree`` that completed plus an ``os.replace`` that
  raised destroyed a good store to publish nothing.
* A staging tree left by a hard kill was never reaped, so every retry added
  another full-size partial store.
* ``convert_single_file`` rebuilt an existing output whatever ``overwrite``
  said, while both other routes skipped.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tifffile")
pytest.importorskip("zarr")

import tifffile  # noqa: E402

from bfs2.postprocessing import omezarr_converter as M  # noqa: E402

SHAPE = (4, 16, 16)


def _write_position(pos_dir, n_t: int = 4, n_c: int = 1, seed: int = 0) -> dict[tuple[int, int], np.ndarray]:
    """Write one small uint16 TIFF per (channel, timepoint) into a position folder."""
    pos_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    written: dict[tuple[int, int], np.ndarray] = {}
    for c in range(n_c):
        for t in range(n_t):
            vol = rng.integers(1, 500, size=SHAPE, dtype=np.uint16)
            tifffile.imwrite(pos_dir / f"img_C{c}_T{t}.tif", vol, photometric="minisblack")
            written[(c, t)] = vol
    return written


def _corrupt(path) -> None:
    """Make one source unreadable so the conversion fails partway through."""
    path.write_bytes(b"not a tiff at all")


def _convert(tmp_path, **kwargs):
    return M.convert_folder(
        input_dir=str(tmp_path / "Raw"),
        output_dir=str(tmp_path / "ZarrOut"),
        combine_time=False,
        clevel=1,
        threads=2,
        workers=1,
        voxel_xy_um=0.1,
        voxel_z_um=0.5,
        **kwargs,
    )


# ------------------------------------------------------------------ atomicity
@pytest.mark.unit
def test_failed_position_conversion_publishes_nothing(tmp_path):
    """Test that a conversion that fails partway leaves no store behind.

    Pre-fix the store was created at the published path up front, so the
    timepoints read before the failure stayed on disk and the rest read back as
    zeros — real-looking data next to a black plane, with nothing marking it as
    incomplete.
    """
    _write_position(tmp_path / "Raw" / "Position_S0")
    _corrupt(tmp_path / "Raw" / "Position_S0" / "img_C0_T3.tif")

    summary = _convert(tmp_path)

    assert summary["failed"] == 1
    out_dir = tmp_path / "ZarrOut"
    assert not (out_dir / "Position_S0.zarr").exists(), "a failed conversion published a partial store"
    assert sorted(p.name for p in out_dir.iterdir()) == [], "the staging store was left behind"


@pytest.mark.unit
def test_summary_status_is_failed_when_a_position_failed(tmp_path):
    """Test that the status does not read 'completed' while failed > 0."""
    _write_position(tmp_path / "Raw" / "Position_S0")
    _corrupt(tmp_path / "Raw" / "Position_S0" / "img_C0_T3.tif")

    summary = _convert(tmp_path)

    assert summary["failed"] == 1
    assert summary["status"] != "completed", "a run with failures reported itself as completed"
    assert summary["status"] == "failed"


@pytest.mark.unit
def test_successful_positions_publish_while_the_failed_one_does_not(tmp_path):
    """Test that one position failing does not withhold or corrupt the others.

    Publishing per position is what keeps the atomicity fix from turning a
    single bad file into a lost batch.
    """
    good = _write_position(tmp_path / "Raw" / "Position_S0", seed=1)
    _write_position(tmp_path / "Raw" / "Position_S1", seed=2)
    _corrupt(tmp_path / "Raw" / "Position_S1" / "img_C0_T3.tif")

    summary = _convert(tmp_path)

    assert (summary["success"], summary["failed"]) == (1, 1)
    assert summary["status"] == "failed"
    out_dir = tmp_path / "ZarrOut"
    assert sorted(p.name for p in out_dir.iterdir()) == ["Position_S0.zarr"]

    zarr = pytest.importorskip("zarr")
    arr = zarr.open_group(str(out_dir / "Position_S0.zarr"), mode="r")["0"]
    for (c, t), vol in good.items():
        assert np.array_equal(arr[t, c], vol), f"published store corrupted t={t} c={c}"


@pytest.mark.unit
def test_a_failed_conversion_is_not_skipped_as_existing_on_rerun(tmp_path):
    """Test that rerunning after a failure converts instead of skipping.

    This is what made the partial store dangerous rather than merely untidy:
    ``_convert_position_worker`` returns ``SKIPPED (exists)`` for any path that
    exists, so the wreck of the first run was reported as a success on the
    second and its zero planes were never rewritten.
    """
    _write_position(tmp_path / "Raw" / "Position_S0")
    good = tifffile.imread(tmp_path / "Raw" / "Position_S0" / "img_C0_T0.tif")
    _corrupt(tmp_path / "Raw" / "Position_S0" / "img_C0_T3.tif")

    assert _convert(tmp_path)["failed"] == 1

    # Repair the source and rerun exactly as an operator would: overwrite=False.
    tifffile.imwrite(tmp_path / "Raw" / "Position_S0" / "img_C0_T3.tif", good, photometric="minisblack")
    summary = _convert(tmp_path, overwrite=False)

    assert summary["status"] == "completed"
    zarr = pytest.importorskip("zarr")
    arr = zarr.open_group(str(tmp_path / "ZarrOut" / "Position_S0.zarr"), mode="r")["0"]
    assert np.count_nonzero(arr[3, 0]) > 0, "the rerun skipped the partial store and left a zero plane"


# ------------------------------------------------- publish under a file lock
def _replace_spy(fail_first: int, name: str = "Position_S0.zarr"):
    """Return (fake os.replace, call counter) that fails the publish N times.

    Windows raises ``PermissionError`` [WinError 32] from ``os.replace`` while an
    AV scanner or the search indexer momentarily holds a handle inside the tree.
    Only the *publish* rename is intercepted. Every other rename is delegated to
    the real call — zarr's own store writes, and, when the destination is already
    occupied, both halves of the displace/restore pair the publish does around it
    (matching on the destination alone would fail those too, and the test would
    then never reach the rename it means to break).
    """
    calls = {"n": 0}
    displaced_dirs: set[Path] = set()
    real_replace = os.replace

    def _flaky_replace(src, dst, *args, **kwargs):
        src_path, dst_path = Path(src), Path(dst)
        if src_path.name == name and dst_path.parent.name.startswith("."):
            # The publish moving an existing store aside into its own staging tree.
            displaced_dirs.add(dst_path.parent)
        elif dst_path.name == name and src_path.parent not in displaced_dirs:
            calls["n"] += 1
            if fail_first < 0 or calls["n"] <= fail_first:
                raise PermissionError(32, "The process cannot access the file because it is being used")
        return real_replace(src, dst, *args, **kwargs)

    return _flaky_replace, calls


@pytest.mark.unit
def test_publish_retries_a_transient_windows_file_lock(tmp_path, monkeypatch):
    """Test that a transient PermissionError on the publish is waited out, not fatal.

    A bare ``os.replace`` turned a scanner touching the output directory into a
    lost conversion: the rename raised and the staging tree was deleted on the
    way out, destroying a finished store. ``bfs2/visualization/ipc.py`` already
    carries this incident on its heartbeat files.
    """
    written = _write_position(tmp_path / "Raw" / "Position_S0")
    flaky, calls = _replace_spy(fail_first=2)
    monkeypatch.setattr(M.os, "replace", flaky)

    summary = _convert(tmp_path)

    assert calls["n"] >= 3, "the publish gave up on the first transient lock instead of retrying"
    assert summary["status"] == "completed"
    zarr = pytest.importorskip("zarr")
    arr = zarr.open_group(str(tmp_path / "ZarrOut" / "Position_S0.zarr"), mode="r")["0"]
    for (c, t), vol in written.items():
        assert np.array_equal(arr[t, c], vol), f"published store corrupted t={t} c={c}"
    assert [p.name for p in (tmp_path / "ZarrOut").iterdir()] == ["Position_S0.zarr"]


@pytest.mark.unit
def test_a_failed_publish_keeps_the_completed_store_and_says_where(tmp_path, monkeypatch):
    """Test that a store that converted but could not be published survives.

    This is the one case where deleting the staging tree is worse than the
    partial-store bug it replaced: the data is complete and correct, and a
    ``finally: shutil.rmtree(...)`` throws away hours of GPU conversion because
    a scanner held a handle for a moment.
    """
    written = _write_position(tmp_path / "Raw" / "Position_S0")
    flaky, calls = _replace_spy(fail_first=-1)  # never succeeds
    monkeypatch.setattr(M.os, "replace", flaky)

    summary = _convert(tmp_path)

    assert summary["status"] == "failed"
    assert calls["n"] >= 2, "the publish did not retry before giving up"

    out_dir = tmp_path / "ZarrOut"
    assert not (out_dir / "Position_S0.zarr").exists()
    staged_dirs = [p for p in out_dir.iterdir() if p.is_dir() and ".zarr.incomplete-" in p.name]
    assert staged_dirs, "the completed conversion was deleted when only the publish failed"

    staged_store = staged_dirs[0] / "Position_S0.zarr"
    zarr = pytest.importorskip("zarr")
    arr = zarr.open_group(str(staged_store), mode="r")["0"]
    for (c, t), vol in written.items():
        assert np.array_equal(arr[t, c], vol), f"preserved store is not the completed data at t={t} c={c}"

    detail = summary["failed_positions"][0][1]
    assert staged_dirs[0].name in detail, f"the failure must name where the completed store is kept: {detail}"


@pytest.mark.unit
def test_overwrite_rerun_that_fails_leaves_the_previous_store_readable(tmp_path):
    """Test that a failed re-conversion with overwrite=True keeps the previous output.

    ``overwrite=True`` used to ``shutil.rmtree`` the destination *before* the
    conversion started, so a failure hours later left the operator with neither
    the old store nor a new one. The early delete bought nothing: the publish
    replaces the destination anyway, and staging already holds a full second copy
    by then, so publish-time replacement has the same peak disk.
    """
    written = _write_position(tmp_path / "Raw" / "Position_S0")
    assert _convert(tmp_path)["status"] == "completed"

    _corrupt(tmp_path / "Raw" / "Position_S0" / "img_C0_T3.tif")
    summary = _convert(tmp_path, overwrite=True)

    assert summary["status"] == "failed"
    out_dir = tmp_path / "ZarrOut"
    published = out_dir / "Position_S0.zarr"
    assert published.exists(), "overwrite=True destroyed the previous good store before converting"

    zarr = pytest.importorskip("zarr")
    arr = zarr.open_group(str(published), mode="r")["0"]
    for (c, t), vol in written.items():
        assert np.array_equal(arr[t, c], vol), f"the surviving store is not the previous data at t={t} c={c}"
    assert [p.name for p in out_dir.iterdir()] == ["Position_S0.zarr"], (
        "the failed attempt left its staging tree behind"
    )


@pytest.mark.unit
def test_overwrite_replaces_an_existing_store_and_leaves_no_displaced_copy(tmp_path):
    """Test the ordinary overwrite path: the new data lands, the old copy goes.

    Companion to the failure tests — the previous store is displaced rather than
    deleted, so the success path has to be the one that actually removes it, or
    every overwrite leaks a full-size copy of the store it replaced.
    """
    pos = tmp_path / "Raw" / "Position_S0"
    _write_position(pos, seed=1)
    assert _convert(tmp_path)["status"] == "completed"

    replacement = _write_position(pos, seed=99)
    assert _convert(tmp_path, overwrite=True)["status"] == "completed"

    out_dir = tmp_path / "ZarrOut"
    assert [p.name for p in out_dir.iterdir()] == ["Position_S0.zarr"], (
        "the store that was replaced was left behind as a displaced copy"
    )
    zarr = pytest.importorskip("zarr")
    arr = zarr.open_group(str(out_dir / "Position_S0.zarr"), mode="r")["0"]
    for (c, t), vol in replacement.items():
        assert np.array_equal(arr[t, c], vol), f"overwrite=True did not publish the new data at t={t} c={c}"


def _publish_fixture(tmp_path):
    """A published store and a finished replacement waiting in staging."""
    final = tmp_path / "Position_S0.zarr"
    final.mkdir()
    (final / "previous.txt").write_text("the previously published store", encoding="utf-8")

    staged = tmp_path / ".Position_S0.zarr.incomplete-deadbeef" / "Position_S0.zarr"
    staged.mkdir(parents=True)
    (staged / "new.txt").write_text("the finished replacement", encoding="utf-8")
    return final, staged


@pytest.mark.unit
def test_a_publish_that_cannot_restore_the_previous_store_says_where_it_is(tmp_path, monkeypatch):
    """Test that a previous store which cannot be put back is kept and named.

    Every rename onto the destination fails here, so the publish cannot land and
    the displaced previous store cannot go back either. Deleting it would destroy
    the only copy of that data over a file lock, so it stays, marked, and the
    error says where.
    """
    final, staged = _publish_fixture(tmp_path)
    real_replace = os.replace

    def _fail_onto_final(src, dst, *args, **kwargs):
        if Path(dst) == final:
            raise PermissionError(32, "The process cannot access the file because it is being used")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(M.os, "replace", _fail_onto_final)

    with pytest.raises(M.PublishError) as excinfo:
        M._publish_staged_store(staged, final)

    kept = [p for p in tmp_path.iterdir() if p.is_dir() and ".zarr.incomplete-" in p.name and p != staged.parent]
    assert kept, "the previous store was destroyed instead of being kept"
    survivor = kept[0] / final.name / "previous.txt"
    assert survivor.exists(), f"the previous store's data is gone: {sorted(p.name for p in kept[0].rglob('*'))}"
    assert (kept[0] / "PUBLISH-FAILED.txt").exists(), "the kept previous store is unmarked, so a rerun would reap it"
    assert kept[0].name in str(excinfo.value), f"the error must name where the previous output is: {excinfo.value}"


@pytest.mark.unit
def test_a_publish_that_cannot_displace_the_previous_store_leaves_it_in_place(tmp_path, monkeypatch):
    """Test that a lock on the destination itself aborts rather than half-replacing.

    When the *displacing* rename is what fails, nothing has moved: the previous
    store must still be at the destination and no empty staging tree may be left
    behind for the reaper to walk over.
    """
    final, staged = _publish_fixture(tmp_path)
    real_replace = os.replace

    def _fail_moving_final(src, dst, *args, **kwargs):
        if Path(src) == final:
            raise PermissionError(32, "The process cannot access the file because it is being used")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(M.os, "replace", _fail_moving_final)

    with pytest.raises(M.PublishError):
        M._publish_staged_store(staged, final)

    assert (final / "previous.txt").exists(), "the previous store did not survive a failed displace"
    assert (staged / "new.txt").exists(), "the completed replacement was not kept for the operator"
    leftovers = [p for p in tmp_path.iterdir() if p.is_dir() and ".zarr.incomplete-" in p.name and p != staged.parent]
    assert leftovers == [], f"empty staging trees were left behind, one per retry: {leftovers}"


@pytest.mark.unit
def test_publish_that_never_succeeds_leaves_the_existing_store_untouched(tmp_path, monkeypatch):
    """Test that a failed publish does not destroy what was already published.

    The publish removed whatever sat at the destination and *then* renamed onto
    it. An ``rmtree`` that completes followed by an ``os.replace`` that raises
    leaves the operator with nothing at the published path even though the store
    that was there was complete and fine. The previous store has to be displaced,
    not deleted, and put back when the rename does not happen.
    """
    final = tmp_path / "Position_S0.zarr"
    final.mkdir()
    (final / "previous.txt").write_text("the previously published store", encoding="utf-8")

    staged = tmp_path / ".Position_S0.zarr.incomplete-deadbeef" / "Position_S0.zarr"
    staged.mkdir(parents=True)
    (staged / "new.txt").write_text("the finished replacement", encoding="utf-8")

    real_replace = os.replace

    def _fail_only_the_publish(src, dst, *args, **kwargs):
        # Only the rename of the *new* store onto the destination fails; putting
        # the displaced previous store back is a different source path.
        if Path(dst) == final and Path(src) == staged:
            raise PermissionError(32, "The process cannot access the file because it is being used")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(M.os, "replace", _fail_only_the_publish)

    with pytest.raises(M.PublishError):
        M._publish_staged_store(staged, final)

    assert (final / "previous.txt").exists(), (
        "the publish deleted the previously published store and then failed to replace it"
    )
    assert (staged / "new.txt").exists(), "the completed replacement was not kept for the operator"


@pytest.mark.unit
def test_overwrite_publish_failure_points_at_staging_not_at_a_rerun(tmp_path, monkeypatch):
    """Test that the two failure messages do not contradict each other.

    ``overwrite=True`` normally means "the previous output is gone, rerun". When
    the *publish* is what failed, the completed store is still on disk in
    staging, so telling the operator to reconvert would throw that away.
    """
    _write_position(tmp_path / "Raw" / "Position_S0")
    assert _convert(tmp_path)["status"] == "completed"

    flaky, calls = _replace_spy(fail_first=-1)
    monkeypatch.setattr(M.os, "replace", flaky)

    summary = _convert(tmp_path, overwrite=True)

    assert calls["n"] >= 1, "the publish rename was never attempted, so this proves nothing"
    detail = summary["failed_positions"][0][1]
    assert "could not be published" in detail
    assert ".zarr.incomplete-" in detail, "the message must point at the preserved store"
    assert "rerun the conversion to rebuild it" not in detail, (
        f"the completed store was kept; telling the operator to reconvert contradicts that: {detail}"
    )


# --------------------------------------------------------- staging tree reaping
@pytest.mark.unit
def test_stale_staging_trees_are_reaped_by_the_next_run(tmp_path):
    """Test that an abandoned staging tree does not survive the next conversion.

    ``_staged_store`` removes its directory only when the conversion failed or the
    publish succeeded, so a hard kill (or a crash inside the interpreter) leaves
    ``.<name>.zarr.incomplete-<hex8>`` on disk forever, and every retry mints a
    fresh uuid directory beside the last one — one full-size partial store per
    attempt until somebody notices the free space.
    """
    _write_position(tmp_path / "Raw" / "Position_S0")
    out_dir = tmp_path / "ZarrOut"
    abandoned = out_dir / ".Position_S0.zarr.incomplete-deadbeef"
    (abandoned / "Position_S0.zarr" / "0").mkdir(parents=True)

    assert _convert(tmp_path)["status"] == "completed"

    assert sorted(p.name for p in out_dir.iterdir()) == ["Position_S0.zarr"], (
        "the staging tree abandoned by an earlier run was left on disk"
    )


@pytest.mark.unit
def test_reaping_keeps_a_completed_store_whose_publish_failed(tmp_path, monkeypatch):
    """Test that the reaper does not delete the store the publish path preserved.

    A publish failure keeps its staging tree on purpose — the data is complete and
    the error tells the operator to move it by hand. Reaping "abandoned" trees on
    the next run would delete exactly that, which is the data loss the publish path
    went out of its way to avoid, so the kept tree marks itself.
    """
    _write_position(tmp_path / "Raw" / "Position_S0")
    flaky, _calls = _replace_spy(fail_first=-1)  # never succeeds
    monkeypatch.setattr(M.os, "replace", flaky)
    assert _convert(tmp_path)["status"] == "failed"

    out_dir = tmp_path / "ZarrOut"
    kept = [p for p in out_dir.iterdir() if p.is_dir() and ".zarr.incomplete-" in p.name]
    assert kept, "the completed conversion was deleted when only the publish failed"
    # The on-disk note is the contract: it is what the operator sees, and what the
    # reaper below tests for.
    assert (kept[0] / "PUBLISH-FAILED.txt").exists(), "the kept tree does not record why it is kept"

    monkeypatch.undo()
    assert _convert(tmp_path)["status"] == "completed"

    assert kept[0].exists(), "the next run reaped a completed store that had only failed to publish"


@pytest.mark.unit
def test_convert_single_file_leaves_an_existing_output_alone_when_overwrite_is_false(tmp_path):
    """Test that the per-file route honours overwrite=False instead of rebuilding.

    ``open_zarr_group`` opens ``mode="w"`` whatever the flag says, so this route
    wiped and rebuilt an existing store while the position route reported
    ``SKIPPED (exists)`` and ``_concatenate_timepoint_zarrs`` skipped outright.
    Staging then made that unasked-for rebuild cost a second full copy on disk
    beside the store it was about to replace.
    """
    raw = tmp_path / "Raw"
    raw.mkdir()
    src = raw / "img_C0_T0.tif"
    tifffile.imwrite(src, np.full(SHAPE, 7, dtype=np.uint16), photometric="minisblack")
    out_dir = tmp_path / "ZarrOut"
    M.convert_single_file(in_path=str(src), out_dir=str(out_dir), clevel=1, threads=2)

    # Same file name, different content: a rebuild is visible in the published store.
    tifffile.imwrite(src, np.full(SHAPE, 9, dtype=np.uint16), photometric="minisblack")
    out_path = M.convert_single_file(in_path=str(src), out_dir=str(out_dir), clevel=1, threads=2, overwrite=False)

    zarr = pytest.importorskip("zarr")
    arr = zarr.open_group(str(out_path), mode="r")["0"]
    assert int(np.asarray(arr[0, 0]).max()) == 7, "overwrite=False rebuilt an output the caller asked to keep"
    assert sorted(p.name for p in out_dir.iterdir()) == ["img_C0_T0.zarr"]


@pytest.mark.unit
def test_status_is_failed_when_a_single_file_conversion_failed(tmp_path):
    """Test the per-file (one zarr per TIFF) summary also refuses to say 'completed'.

    ``preserve_structure=False`` is what routes convert_folder past the
    position-folder branch to its own summary, which had the same bug.
    """
    raw = tmp_path / "Raw"
    raw.mkdir(parents=True)
    tifffile.imwrite(raw / "img_C0_T0.tif", np.ones(SHAPE, dtype=np.uint16), photometric="minisblack")
    _corrupt(raw / "img_C0_T1.tif")

    summary = _convert(tmp_path, preserve_structure=False)

    assert summary["failed"] == 1
    assert summary["status"] == "failed"


# ---------------------------------------------- per-file branch (no position folders)
def _write_flat_timepoints(tmp_path, n_t: int = 4) -> None:
    """Write TIFFs straight into ``Raw`` for the per-file branch tests."""
    raw = tmp_path / "Raw"
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    for t in range(n_t):
        tifffile.imwrite(
            raw / f"img_C0_T{t}.tif", rng.integers(1, 500, size=SHAPE, dtype=np.uint16), photometric="minisblack"
        )


def _fail_store_midway(darr, zds, threads=8):
    """Store one plane so the abandoned store looks real, then die mid-write."""
    zds[0] = np.asarray(darr[0])
    raise OSError("the source block went away mid-write")


@pytest.mark.unit
def test_a_failed_flat_folder_conversion_publishes_nothing(tmp_path, monkeypatch):
    """Test that the per-file (one zarr per TIFF) route publishes atomically too.

    ``preserve_structure=False`` is what routes convert_folder past the
    position-folder branch. ``write_omezarr`` created the store at the published
    path up front, so a write that died part-way left a readable ``img.zarr``
    group behind whose planes all read back as the fill value — zeros.
    """
    _write_flat_timepoints(tmp_path)
    monkeypatch.setattr(M, "_store_dask_array", _fail_store_midway)

    summary = _convert(tmp_path, preserve_structure=False)

    assert summary["failed"] == 4
    assert summary["status"] == "failed"
    assert sorted(p.name for p in (tmp_path / "ZarrOut").iterdir()) == [], (
        "a failed per-file conversion published a partial store"
    )


@pytest.mark.unit
def test_a_failed_time_concat_publishes_no_combined_series(tmp_path, monkeypatch):
    """Test the combine_time route does not leave a half-stacked series behind.

    ``combine_time=True`` is the default, and the combined store carried the
    same trap as the position path: a concat that died part-way left the partial
    series at ``combined_path``, where the ``overwrite=False`` guard reported it
    as "already exists, skipping" on every later run.
    """
    _write_flat_timepoints(tmp_path)
    real_store = M._store_dask_array

    def _fail_on_the_concat(darr, zds, threads=8):
        if darr.shape[0] > 1:  # the stacked time series, not a single timepoint
            return _fail_store_midway(darr, zds, threads=threads)
        return real_store(darr, zds, threads=threads)

    monkeypatch.setattr(M, "_store_dask_array", _fail_on_the_concat)

    summary = M.convert_folder(
        input_dir=str(tmp_path / "Raw"),
        output_dir=str(tmp_path / "ZarrOut"),
        combine_time=True,
        preserve_structure=False,
        clevel=1,
        threads=2,
        workers=1,
        voxel_xy_um=0.1,
        voxel_z_um=0.5,
    )

    assert summary["concat_failed"] == 1
    assert summary["status"] == "failed"
    # The per-timepoint stores stay so a rerun can rebuild; the combined series
    # (which has no _T token in its name) must not exist at all, half-written or
    # otherwise, and no staging directory may be left behind either.
    names = sorted(p.name for p in (tmp_path / "ZarrOut").iterdir())
    assert len(names) == 4 and all(n.startswith("img_C0_T") for n in names), (
        f"a partial combined series was published: {names}"
    )


# ------------------------------------------------------- stage-thread unwind
def _stage_pipeline_inputs(tmp_path, n_t: int):
    """Build sources plus a zarr array for a direct _direct_store_compressed call."""
    zarr = pytest.importorskip("zarr")
    rng = np.random.default_rng(3)
    organized: dict[tuple[int, int], str] = {}
    for t in range(n_t):
        path = tmp_path / f"c0_t{t}.tif"
        tifffile.imwrite(path, rng.integers(1, 500, size=(2, 8, 8), dtype=np.uint16), photometric="minisblack")
        organized[(0, t)] = str(path)

    root = zarr.open_group(str(tmp_path / "out.zarr"), mode="w")
    arr = M.create_zarr_array(
        root,
        "0",
        shape=(n_t, 1, 2, 8, 8),
        chunks=(1, 1, 2, 8, 8),
        dtype=np.dtype(np.uint16),
        clevel=1,
        compression_backend="blosc",
    )
    return organized, arr


@pytest.mark.unit
@pytest.mark.timeout(60)
def test_compressor_failure_reports_instead_of_hanging(tmp_path, monkeypatch):
    """Test that a raise inside the compressor stage surfaces instead of wedging.

    A real nvCOMP fault raises from both the batch encoder and the per-buffer
    fallback beside it. That killed ``_compressor_stage`` while the reader
    threads still had work queued, so they blocked forever on a ``read_q`` that
    nobody would drain again and ``reader_thread.join()`` never returned.
    ``read_q`` holds ``batch_size * n_gpus`` = 4 volumes, so 24 sources are far
    more than enough to fill it behind the dead stage.
    """
    organized, arr = _stage_pipeline_inputs(tmp_path, n_t=24)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("injected GPU encode failure")

    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(M, "encode_batch_on_gpu", _boom, raising=False)
    monkeypatch.setattr(M, "encode_on_gpu", _boom, raising=False)

    with pytest.raises(RuntimeError, match="injected GPU encode failure"):
        M._direct_store_compressed(
            organized=organized,
            zarr_array=arr,
            shape_5d=(24, 1, 2, 8, 8),
            dtype=np.dtype(np.uint16),
            threads=4,
        )


@pytest.mark.unit
@pytest.mark.timeout(60)
def test_writer_stage_failure_reports_instead_of_hanging(tmp_path, monkeypatch):
    """Test that the failure unwinds from the far end of the pipeline too.

    Same hazard one stage further down: a dead writer leaves the compressor
    parked in a full ``write_q.put()``, which in turn strands the readers. The
    writer pool is the only one built with ``thread_name_prefix='zarr-writer'``,
    so failing its ``submit`` kills that stage and nothing else.
    """
    organized, arr = _stage_pipeline_inputs(tmp_path, n_t=24)
    real_pool = M.ThreadPoolExecutor

    class _SubmitFailingPool:
        def submit(self, *_args, **_kwargs):
            # Stall first so the compressor is genuinely parked in a full
            # write_q when the writer dies — that is the wedged state.
            time.sleep(0.3)
            raise OSError("writer pool is gone")

        def shutdown(self, wait=True):
            pass

    def _pool_factory(*args, **kwargs):
        if kwargs.get("thread_name_prefix") == "zarr-writer":
            return _SubmitFailingPool()
        return real_pool(*args, **kwargs)

    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(M, "encode_batch_on_gpu", lambda bufs, **_kw: list(bufs), raising=False)
    monkeypatch.setattr(M, "encode_on_gpu", lambda buf, **_kw: buf, raising=False)
    monkeypatch.setattr(M, "ThreadPoolExecutor", _pool_factory)

    with pytest.raises(OSError, match="writer pool is gone"):
        M._direct_store_compressed(
            organized=organized,
            zarr_array=arr,
            shape_5d=(24, 1, 2, 8, 8),
            dtype=np.dtype(np.uint16),
            threads=4,
        )


@pytest.mark.unit
@pytest.mark.timeout(60)
def test_short_compressed_batch_aborts_instead_of_dropping_chunks(tmp_path, monkeypatch):
    """Test that a compressor returning fewer buffers than volumes aborts.

    The zip over (batch, comp_list) was ``strict=False``, so a short result
    silently dropped the tail of the batch and those chunks read back as zeros
    while the conversion reported success.
    """
    organized, arr = _stage_pipeline_inputs(tmp_path, n_t=8)

    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(M, "encode_batch_on_gpu", lambda bufs, **_kw: list(bufs)[:-1], raising=False)
    monkeypatch.setattr(M, "encode_on_gpu", lambda buf, **_kw: buf, raising=False)

    with pytest.raises(RuntimeError) as excinfo:
        M._direct_store_compressed(
            organized=organized,
            zarr_array=arr,
            shape_5d=(8, 1, 2, 8, 8),
            dtype=np.dtype(np.uint16),
            threads=2,
        )

    message = str(excinfo.value)
    assert "3 buffer(s) for 4 volume(s)" in message, "the abort must quantify what was dropped"
    assert "zeros" in message, "state why a dropped chunk is dangerous"


@pytest.mark.unit
@pytest.mark.timeout(60)
def test_over_long_compressed_batch_aborts_with_a_countable_message(tmp_path, monkeypatch):
    """Test the abort message is right when the compressor returns TOO MANY buffers.

    The abort is correct in both directions, but subtracting blindly rendered a
    longer ``comp_list`` as "-1 chunk(s) would read back as zeros" — a count that
    cannot happen and an explanation that does not apply.
    """
    organized, arr = _stage_pipeline_inputs(tmp_path, n_t=8)

    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(M, "encode_batch_on_gpu", lambda bufs, **_kw: [*list(bufs), b"extra"], raising=False)
    monkeypatch.setattr(M, "encode_on_gpu", lambda buf, **_kw: buf, raising=False)

    with pytest.raises(RuntimeError) as excinfo:
        M._direct_store_compressed(
            organized=organized,
            zarr_array=arr,
            shape_5d=(8, 1, 2, 8, 8),
            dtype=np.dtype(np.uint16),
            threads=2,
        )

    message = str(excinfo.value)
    assert "5 buffer(s) for 4 volume(s)" in message, "the abort must quantify the mismatch"
    assert "-1" not in message, f"the abort reported a negative count: {message}"
    assert "1 buffer(s) cannot be matched" in message


@pytest.mark.unit
@pytest.mark.timeout(60)
def test_baseexception_in_a_stage_unwinds_instead_of_hanging(tmp_path, monkeypatch):
    """Test that a BaseException in a stage still releases the other two.

    ``_wrap_stage`` caught only ``Exception``, so a ``SystemExit`` or
    ``KeyboardInterrupt`` raised inside a stage skipped ``_stop.set()`` and left
    the readers parked forever in a full ``read_q.put()`` — the original hang,
    reached by a door the stop event did not cover.
    """
    organized, arr = _stage_pipeline_inputs(tmp_path, n_t=24)

    class _Abort(BaseException):
        """Stands in for SystemExit/KeyboardInterrupt: not an Exception."""

    def _boom(*_args, **_kwargs):
        raise _Abort("the interpreter is going down")

    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(M, "encode_batch_on_gpu", _boom, raising=False)
    monkeypatch.setattr(M, "encode_on_gpu", _boom, raising=False)

    with pytest.raises(_Abort):
        M._direct_store_compressed(
            organized=organized,
            zarr_array=arr,
            shape_5d=(24, 1, 2, 8, 8),
            dtype=np.dtype(np.uint16),
            threads=4,
        )
