"""Unit tests for the OME-Zarr converter fixes (N15-N19).

The headline defect is N15: a source TIFF that could not be read was dropped
from the GPU pipeline, leaving its chunk unwritten. An unwritten chunk reads
back as the fill value — zeros — while the conversion reported success.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from pathlib import Path

import numcodecs
import numpy as np
import pytest

pytest.importorskip("tifffile")
pytest.importorskip("zarr")

import tifffile  # noqa: E402

from bfs2.postprocessing import omezarr_converter as M  # noqa: E402


# ------------------------------------------------------------------ N16
@pytest.mark.unit
@pytest.mark.parametrize("z", [1, 2, 3, 4, 5, 8, 9])
@pytest.mark.parametrize("factor", [2, 4, 8])
@pytest.mark.parametrize("method", ["mean", "nearest"])
def test_downsample_handles_thin_z_without_crashing(z: int, factor: int, method: str):
    """Test that a volume thinner than the factor downsamples instead of raising.

    The mean branch trimmed Z to ``(z // factor) * factor``, which is 0 when
    z < factor, giving a zero-length axis and a reshape error — while
    compute_pyramid_levels clamped the same axis to 1.
    """
    vol = np.random.default_rng(0).random((z, 32, 32)).astype(np.float32)
    out = M.downsample_volume(vol, factor, method=method)
    assert out.shape[0] >= 1
    assert out.shape[1:] == (32 // factor, 32 // factor)


@pytest.mark.unit
@pytest.mark.parametrize("z", [1, 2, 3, 4, 5, 7, 9])
@pytest.mark.parametrize("factor", [2, 4, 8])
def test_mean_and_nearest_agree_on_shape(z: int, factor: int):
    """Test that both methods produce the same shape for any Z and factor.

    A divergence writes an array whose shape does not match the one
    compute_pyramid_levels declared, and the assignment to lvl_arr[t] fails.

    Testing factor=2 alone is not enough: level 2 of a pyramid downsamples the
    source by 4, and an axis shorter than the factor is exactly where the two
    branches diverged (z=2 or 3 at factor=4 gave mean=z, nearest=1).
    """
    vol = np.random.default_rng(1).random((2, z, 32, 32)).astype(np.float32)
    assert (
        M.downsample_volume(vol, factor, method="mean").shape
        == M.downsample_volume(vol, factor, method="nearest").shape
    )


@pytest.mark.unit
@pytest.mark.parametrize("z,factor", [(2, 4), (3, 4), (2, 8), (5, 8)])
def test_short_axis_reduces_to_the_declared_level_shape(z: int, factor: int):
    """Test that a short axis collapses to the size compute_pyramid_levels declares.

    Retaining a short axis at full length returned Z=2 where the level array
    declares Z=1.
    """
    declared_z = max(1, z // factor)
    vol = np.random.default_rng(2).random((z, 32, 32)).astype(np.float32)
    for method in ("mean", "nearest"):
        assert M.downsample_volume(vol, factor, method=method).shape[0] == declared_z


@pytest.mark.unit
def test_downsample_preserves_values_for_nearest():
    """Test that nearest-neighbour downsampling still selects source voxels."""
    vol = np.arange(8 * 8 * 8, dtype=np.uint16).reshape(8, 8, 8)
    out = M.downsample_volume(vol, 2, method="nearest")
    assert out.shape == (4, 4, 4)
    assert out[0, 0, 0] == vol[0, 0, 0]
    assert np.isin(out, vol).all(), "nearest must not invent values"


# ------------------------------------------------------------------ N17
@pytest.mark.unit
def test_each_source_tiff_is_read_once_regardless_of_level_count(tmp_path, monkeypatch):
    """Test that pyramid generation reads each source exactly once.

    The read used to sit inside the level loop, so an N-level pyramid read the
    entire dataset N times over.
    """
    zarr = pytest.importorskip("zarr")

    n_t, n_c = 2, 2
    organized = {}
    for c in range(n_c):
        for t in range(n_t):
            path = tmp_path / f"c{c}_t{t}.tif"
            tifffile.imwrite(path, np.zeros((8, 32, 32), np.uint16))
            organized[(c, t)] = str(path)

    # three levels => the old code read every file three times
    level_shapes = [
        (n_t, n_c, 8, 32, 32),
        (n_t, n_c, 4, 16, 16),
        (n_t, n_c, 2, 8, 8),
    ]

    reads: list[str] = []
    real_imread = tifffile.imread

    def counting_imread(path, *a, **kw):
        reads.append(str(path))
        return real_imread(path, *a, **kw)

    # _generate_pyramid_levels imports tifffile inside the function, so patching
    # the module attribute is what it will resolve at call time.
    monkeypatch.setattr(tifffile, "imread", counting_imread)

    root = zarr.open_group(str(tmp_path / "out.zarr"), mode="w")
    M._generate_pyramid_levels(
        root=root,
        organized=organized,
        level_shapes=level_shapes,
        dtype=np.dtype(np.uint16),
        chunk_mode="fixed",
        xy_chunk=16,
        z_chunk=4,
        clevel=1,
        compression_backend="blosc",
        is_mask=False,
    )

    assert len(reads) == n_t * n_c, (
        f"expected {n_t * n_c} reads (one per source), got {len(reads)} — the read is back inside the level loop"
    )


@pytest.mark.unit
def test_levels_still_downsample_from_the_original_volume():
    """Test that a level is derived from the source, not from the level above.

    Deriving level k+1 from level k would halve the work again, but a mean of
    means is not the mean of the source block, and these are published outputs.
    """
    import inspect

    src = inspect.getsource(M._generate_pyramid_levels)
    assert "downsample_volume(vol_3d, factor" in src, "levels must downsample the source volume"
    assert "2**lvl_idx" in src, "the cumulative factor must be preserved"


# ------------------------------------------------------------------ N19
@pytest.mark.unit
def test_mask_dtype_scan_reduces_page_by_page(tmp_path):
    """Test that the dtype pre-scan does not materialise whole volumes.

    The scan exists only to choose a dtype, but imread() pulled every mask fully
    into RAM, doubling the read volume for the conversion.
    """
    import inspect

    src = inspect.getsource(M._convert_position_to_zarr)
    scan = src[src.index("global_max = -1") : src.index("if all_readable")]
    assert "page.asarray()" in scan, "the scan must reduce page by page"
    assert "_tf.imread(path)" not in scan, "the scan must not read whole volumes"


@pytest.mark.unit
def test_mask_dtype_scan_early_exits_once_the_answer_is_settled():
    """Test that the scan stops as soon as the range cannot fit 16-bit."""
    import inspect

    src = inspect.getsource(M._convert_position_to_zarr)
    scan = src[src.index("global_max = -1") : src.index("if all_readable")]
    assert scan.count("2**16") >= 2, "expected an early exit within and across files"


# ------------------------------------------------------------------ N18
@pytest.mark.unit
def test_level_zero_receives_a_shard_shape_when_sharding_is_enabled():
    """Test that sharding reaches the level-0 array, not only the pyramid.

    post_sharding_enabled was validated and threaded through five call layers
    but never applied to the array holding the full-resolution data.
    """
    import inspect

    src = inspect.getsource(M._convert_position_to_zarr)
    assert "lvl0_shards" in src, "level 0 must compute a shard shape"
    assert "shards=lvl0_shards" in src, "level 0 must pass its shard shape"


@pytest.mark.unit
def test_sharding_requires_zarr_v3():
    """Test that sharding is not silently attempted on a zarr v2 store."""
    import inspect

    src = inspect.getsource(M._convert_position_to_zarr)
    assert "zarr_format or 2) >= 3" in src or "zarr_format or 2) < 3" in src


@pytest.mark.unit
def test_raw_chunk_fast_paths_announce_that_sharding_is_dropped():
    """Test that the direct-write paths say sharding is not applied.

    They write chunk files directly and cannot shard; silently producing an
    unsharded array would contradict the requested configuration.
    """
    import inspect

    src = inspect.getsource(M._convert_position_to_zarr)
    assert src.count("Sharding is not supported on the raw-chunk fast path") == 2


@pytest.mark.unit
def test_compute_shard_shape_is_a_multiple_of_the_chunk_shape():
    """Test that shards tile chunks exactly, as zarr v3 requires."""
    level_shape = (1, 2, 64, 512, 512)
    chunk_shape = (1, 1, 16, 256, 256)
    shards = M.compute_shard_shape(level_shape, chunk_shape, shard_z_blocks=2)
    for s, c in zip(shards, chunk_shape, strict=True):
        assert s % c == 0, f"shard dim {s} is not a multiple of chunk dim {c}"


# ------------------------------------------------------------------ N15
@pytest.mark.unit
def test_unreadable_source_raises_instead_of_leaving_zero_chunks():
    """Test that a failed read aborts the conversion.

    A dropped source leaves its chunk unwritten, and an unwritten chunk reads
    back as the fill value — zeros — which is indistinguishable from real black
    data. Warning and returning normally published a silently incomplete array.
    """
    import inspect

    src = inspect.getsource(M)
    idx = src.index("if read_errors:")
    tail = src[idx : idx + 700]
    assert "raise RuntimeError" in tail, "read errors must abort, not warn"
    assert "zeros" in tail, "the reason should be stated for whoever reads this next"


@pytest.mark.unit
def test_read_error_message_names_the_failing_files():
    """Test that the abort message identifies what could not be read."""
    import inspect

    src = inspect.getsource(M)
    idx = src.index("if read_errors:")
    tail = src[idx : idx + 700]
    assert "join(read_errors" in tail, "the failing paths must be reported"


# --------------------------------------------------- CodeRabbit review of #606
def _write_sources(tmp_path, n_t: int, n_c: int, shape=(4, 16, 16)):
    """Write one small uint16 TIFF per (channel, timepoint) and return the map."""
    rng = np.random.default_rng(7)
    organized: dict[tuple[int, int], str] = {}
    volumes: dict[tuple[int, int], np.ndarray] = {}
    for c in range(n_c):
        for t in range(n_t):
            vol = rng.integers(1, 500, size=shape, dtype=np.uint16)
            path = tmp_path / f"c{c}_t{t}.tif"
            tifffile.imwrite(path, vol, photometric="minisblack")
            organized[(c, t)] = str(path)
            volumes[(c, t)] = vol
    return organized, volumes


class _WriteFailingArray:
    """Wraps a real zarr array but fails every ``arr[t, c] = vol`` assignment.

    Stands in for a full or read-only output volume, which is what makes the
    writer's fallback path fail after the direct chunk write already failed.
    """

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setitem__(self, key, value):
        raise OSError("No space left on device")


@pytest.mark.unit
def test_writer_failures_abort_instead_of_reporting_success(tmp_path, monkeypatch):
    """Test that a chunk that could not be written aborts the conversion.

    _writer_stage collected every _write_one future and merely logged the ones
    that raised. When the direct chunk write AND its reload-and-assign fallback
    both fail, read_errors stays empty, nothing raises, and the conversion
    returns normally over a chunk that was never stored — which reads back as
    the fill value, zeros, exactly like the N15 read-side defect.
    """
    zarr = pytest.importorskip("zarr")

    organized, _ = _write_sources(tmp_path, n_t=2, n_c=1)

    root = zarr.open_group(str(tmp_path / "out.zarr"), mode="w")
    arr = M.create_zarr_array(
        root,
        "0",
        shape=(2, 1, 4, 16, 16),
        chunks=(1, 1, 4, 16, 16),
        dtype=np.dtype(np.uint16),
        clevel=1,
        compression_backend="blosc",
    )

    # Drive the GPU pipeline (that is where _writer_stage lives) without a GPU:
    # claim nvcomp is present and hand it a pass-through "encoder".
    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(M, "encode_batch_on_gpu", lambda bufs, device_id=0, level=1, **_kw: list(bufs), raising=False)
    monkeypatch.setattr(M, "encode_on_gpu", lambda buf, device_id=0, level=1, **_kw: buf, raising=False)
    # No resolvable store path => the direct chunk write is skipped and every
    # item takes the fallback, which the wrapper above makes fail.
    monkeypatch.setattr(M, "_resolve_store_path", lambda _arr: None)

    with pytest.raises(RuntimeError) as excinfo:
        M._direct_store_compressed(
            organized=organized,
            zarr_array=_WriteFailingArray(arr),
            shape_5d=(2, 1, 4, 16, 16),
            dtype=np.dtype(np.uint16),
            threads=2,
        )

    message = str(excinfo.value)
    assert "could not be written" in message, "the abort must say the writes failed"
    assert "zeros" in message, "state why an unwritten chunk is dangerous"
    assert "c0_t0.tif" in message, "the failing source must be named to be actionable"


@pytest.mark.unit
@pytest.mark.parametrize("clevel", [0, 1])
def test_level_zero_drops_sharding_before_the_direct_writers(tmp_path, monkeypatch, clevel):
    """Test that level 0 is unsharded whenever a raw-chunk writer will run.

    Both direct writers put a single raw or compressed chunk at the chunk key,
    which is not a valid ShardingCodec payload (no inner-chunk index), so a
    sharded level 0 would be unreadable. The re-create that strips sharding was
    nested inside ``if full_spatial_chunks != chunks_eff``, so a volume whose
    resolved chunks already span the full spatial extent — the common case, and
    the case here — kept its shards and was written corrupt.

    clevel=0 exercises the mmap path, clevel=1 the compressed path.
    """
    pytest.importorskip("zarr")

    organized, volumes = _write_sources(tmp_path, n_t=2, n_c=2)

    # Keep the compressed path on its inline CPU branch (no GPU needed).
    monkeypatch.setattr(M, "HAVE_NVCOMP", False)

    calls: list[dict] = []
    real_create = M.create_zarr_array

    def recording_create(root, name, **kwargs):
        calls.append({"name": name, **kwargs})
        return real_create(root, name, **kwargs)

    monkeypatch.setattr(M, "create_zarr_array", recording_create)

    out = tmp_path / "out.zarr"
    M._convert_position_to_zarr(
        organized=organized,
        out_path=out,
        chunk_mode="fixed",
        xy_chunk=16,
        z_chunk=4,
        clevel=clevel,
        compression_backend="blosc",
        threads=2,
        zarr_format=3,
        enable_sharding=True,
        shard_z_blocks=2,
        pyramid_levels=0,
    )

    level0_calls = [c for c in calls if c["name"] == "0"]
    assert level0_calls, "level 0 must be created"
    # resolve_chunk_shape returns the full spatial extent for this volume, so
    # pre-fix there was exactly one level-0 create and it carried a shard shape.
    assert level0_calls[-1].get("shards") is None, (
        f"the array handed to the direct writer is still sharded: {level0_calls[-1].get('shards')}"
    )

    # And the data must survive the round trip.
    zarr_mod = pytest.importorskip("zarr")
    arr = zarr_mod.open_group(str(out), mode="r")["0"]
    for (c, t), vol in volumes.items():
        assert np.array_equal(arr[t, c], vol), f"level 0 round trip corrupted t={t} c={c}"


@pytest.mark.unit
@pytest.mark.parametrize(
    "zarr_format,expected_sharding",
    [(3, True), (2, False)],
)
def test_pyramid_generation_receives_the_sharding_configuration(tmp_path, monkeypatch, zarr_format, expected_sharding):
    """Test that the sharding request reaches the pyramid levels.

    _generate_pyramid_levels accepts enable_sharding/shard_z_blocks and creates
    sharded level arrays from them, but the call site passed neither, so every
    pyramid level fell back to the unsharded defaults while the request asked
    for sharding. On zarr v2, where sharding is unsupported, the levels must be
    told not to shard rather than inheriting the raw request.
    """
    pytest.importorskip("zarr")

    organized, _ = _write_sources(tmp_path, n_t=2, n_c=2)
    monkeypatch.setattr(M, "HAVE_NVCOMP", False)

    captured: dict = {}

    def recording_pyramid(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(M, "_generate_pyramid_levels", recording_pyramid)

    M._convert_position_to_zarr(
        organized=organized,
        out_path=tmp_path / "out.zarr",
        chunk_mode="fixed",
        xy_chunk=16,
        z_chunk=4,
        clevel=1,
        compression_backend="blosc",
        threads=2,
        zarr_format=zarr_format,
        enable_sharding=True,
        shard_z_blocks=2,
        pyramid_levels=1,
    )

    assert captured, "_generate_pyramid_levels must be called for a 2-level pyramid"
    assert "enable_sharding" in captured, "the sharding request never reached the pyramid levels"
    assert captured["enable_sharding"] is expected_sharding
    assert captured.get("shard_z_blocks") == 2, "the shard Z block count never reached the pyramid levels"


@pytest.mark.unit
def test_pyramid_generation_never_stacks_a_whole_timepoint(tmp_path, monkeypatch):
    """Test that pyramid levels downsample one channel at a time.

    The loop collected every channel of a timepoint into a list and then
    ``np.stack``-ed them into a second full ``(C, Z, Y, X)`` array, so peak
    memory was roughly twice a whole timepoint before a single level had been
    written. Downsampling per channel keeps exactly one source volume live.

    The discriminator is the rank of what reaches ``downsample_volume``: 4-D
    means a whole-timepoint stack was materialized, 3-D means it was not.
    """
    zarr = pytest.importorskip("zarr")

    n_t, n_c = 2, 3
    organized, volumes = _write_sources(tmp_path, n_t=n_t, n_c=n_c, shape=(4, 16, 16))

    seen_ndim: list[int] = []
    real_downsample = M.downsample_volume

    def recording_downsample(volume, factor, method="nearest"):
        seen_ndim.append(volume.ndim)
        return real_downsample(volume, factor, method=method)

    monkeypatch.setattr(M, "downsample_volume", recording_downsample)

    root = zarr.open_group(str(tmp_path / "out.zarr"), mode="w")
    level_shapes = [(n_t, n_c, 4, 16, 16), (n_t, n_c, 2, 8, 8)]
    M._generate_pyramid_levels(
        root=root,
        organized=organized,
        level_shapes=level_shapes,
        dtype=np.dtype(np.uint16),
        chunk_mode="fixed",
        xy_chunk=8,
        z_chunk=2,
        clevel=1,
        compression_backend="blosc",
        is_mask=False,
    )

    assert seen_ndim, "downsample_volume must be exercised"
    assert set(seen_ndim) == {3}, (
        f"a whole-timepoint (C, Z, Y, X) stack was built and downsampled: ranks seen {sorted(set(seen_ndim))}"
    )

    # Per-channel writing must land the same numbers in the same places.
    lvl1 = zarr.open_group(str(tmp_path / "out.zarr"), mode="r")["1"]
    for (c, t), vol in volumes.items():
        expected = real_downsample(vol.astype(np.uint16), 2, method="mean")
        assert np.array_equal(lvl1[t, c], expected), f"pyramid level 1 is wrong at t={t} c={c}"


@pytest.mark.unit
@pytest.mark.parametrize("clevel", [0, 3])
def test_sharded_array_creation_round_trips(tmp_path, clevel):
    """Test that a requested shard shape produces a real, readable sharded array.

    The sharding branch hand-built a ``ShardingCodec`` and passed it to
    ``Group.create_array(codecs=[...])``, which has no ``codecs`` parameter, so
    every sharded create raised TypeError, logged "ShardingCodec unavailable"
    and fell through to the plain unsharded path — the feature never once
    applied. The hand-built pipeline was invalid anyway: ``ZstdCodec`` is
    bytes-to-bytes and needs an array-to-bytes ``BytesCodec`` ahead of it.
    """
    zarr = pytest.importorskip("zarr")

    shape = (1, 2, 4, 16, 16)
    chunks = (1, 1, 2, 8, 8)
    shards = (1, 2, 4, 16, 16)

    root = M.open_zarr_group(str(tmp_path / "out.zarr"), overwrite=True, zarr_format=3)
    arr = M.create_zarr_array(
        root,
        "0",
        shape=shape,
        chunks=chunks,
        dtype=np.dtype(np.uint16),
        clevel=clevel,
        compression_backend="blosc",
        dimension_names=["t", "c", "z", "y", "x"],
        shards=shards,
    )

    assert arr.shards == shards, f"the array is not sharded (shards={arr.shards})"
    assert arr.chunks == chunks, f"inner chunk shape lost (chunks={arr.chunks})"

    data = np.random.default_rng(3).integers(1, 500, size=shape, dtype=np.uint16)
    arr[:] = data

    reopened = zarr.open_group(str(tmp_path / "out.zarr"), mode="r")["0"]
    assert np.array_equal(reopened[:], data), "sharded round trip corrupted the data"

    # The stored pipeline must be a sharding codec whose inner codecs start
    # with the array-to-bytes serializer.
    codecs = json.loads((tmp_path / "out.zarr" / "0" / "zarr.json").read_text())["codecs"]
    assert codecs[0]["name"] == "sharding_indexed", f"no sharding codec was written: {codecs}"
    inner = [c["name"] for c in codecs[0]["configuration"]["codecs"]]
    assert inner[0] == "bytes", f"inner pipeline lacks an array-to-bytes codec: {inner}"
    if clevel > 0:
        assert "zstd" in inner, f"compression was dropped from the shard pipeline: {inner}"


@pytest.mark.unit
def test_sharded_pyramid_levels_round_trip(tmp_path):
    """Test that a sharded pyramid level is written and read back intact.

    End-to-end counterpart to the unit test above: the pyramid is the only
    caller whose arrays keep their shards (level 0 always drops them before the
    raw-chunk writers), so this is where a broken sharding pipeline would ship
    corrupt output.
    """
    zarr = pytest.importorskip("zarr")

    n_t, n_c = 1, 2
    organized, volumes = _write_sources(tmp_path, n_t=n_t, n_c=n_c, shape=(4, 16, 16))

    root = M.open_zarr_group(str(tmp_path / "out.zarr"), overwrite=True, zarr_format=3)
    level_shapes = [(n_t, n_c, 4, 16, 16), (n_t, n_c, 2, 8, 8)]
    levels = M._generate_pyramid_levels(
        root=root,
        organized=organized,
        level_shapes=level_shapes,
        dtype=np.dtype(np.uint16),
        chunk_mode="fixed",
        xy_chunk=4,
        z_chunk=2,
        clevel=1,
        compression_backend="blosc",
        is_mask=False,
        enable_sharding=True,
        shard_z_blocks=1,
        zarr_format=3,
    )

    assert levels, "a 2-entry level_shapes must produce level 1"
    assert levels[0].shards is not None, "the pyramid level was not sharded"

    lvl1 = zarr.open_group(str(tmp_path / "out.zarr"), mode="r")["1"]
    for (c, t), vol in volumes.items():
        expected = M.downsample_volume(vol.astype(np.uint16), 2, method="mean")
        assert np.array_equal(lvl1[t, c], expected), f"sharded pyramid round trip corrupted t={t} c={c}"


@pytest.mark.unit
def test_two_devices_get_one_compressor_worker_each_and_every_chunk_lands(tmp_path, monkeypatch):
    """Test that a two-device run compresses on both devices and stores every chunk.

    The compressor stage used to be one thread picking device_ids[batch % n]
    -- devices alternated between sequential batches and the second GPU idled.
    It is now one worker per device sharing the read queue, which introduces
    two ways to lose data silently: a worker that never sees the sentinel
    (hangs, or its last partial batch is dropped) and a writer sentinel sent
    before every worker has drained. Both read back as missing chunks.
    """
    import tifffile

    zarr = pytest.importorskip("zarr")

    organized, _ = _write_sources(tmp_path, n_t=5, n_c=1)  # odd count: one worker ends on a partial batch

    root = zarr.open_group(str(tmp_path / "out.zarr"), mode="w")
    arr = M.create_zarr_array(
        root,
        "0",
        shape=(5, 1, 4, 16, 16),
        chunks=(1, 1, 4, 16, 16),
        dtype=np.dtype(np.uint16),
        clevel=1,
        compression_backend="blosc",
    )

    devices_used: list[int] = []
    zstd = numcodecs.Zstd(level=1)
    # The queue is work-stealing, so nothing forces both workers to take a
    # batch: an instant fake encoder lets one worker drain the queue before
    # the other has started. Hold the first batch until a second worker is
    # also inside encode, which makes "both devices compressed" deterministic.
    both_arrived = threading.Barrier(2, timeout=30)

    # Real zstd frames, so the direct chunk writes (not just the reload
    # fallback) are exercised and read back through the array's codec.
    def _fake_batch(bufs, device_id=0, level=1, **_kw):
        devices_used.append(device_id)
        if len(devices_used) <= 2:
            both_arrived.wait()
        return [zstd.encode(np.ascontiguousarray(b)) for b in bufs]

    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(M, "encode_batch_on_gpu", _fake_batch, raising=False)
    monkeypatch.setattr(
        M,
        "encode_on_gpu",
        lambda buf, device_id=0, level=1, **_kw: zstd.encode(np.ascontiguousarray(buf)),
        raising=False,
    )

    # Two devices normally hand the run to one subprocess per GPU; this test is
    # about the in-process workers, so make the store look un-reopenable.
    monkeypatch.setattr(M, "_store_root", lambda _arr: None)

    M._direct_store_compressed(
        organized=organized,
        zarr_array=arr,
        shape_5d=(5, 1, 4, 16, 16),
        dtype=np.dtype(np.uint16),
        threads=2,
        nvcomp_device_ids=[0, 1],
        batch_size=2,
    )

    assert set(devices_used) == {0, 1}, f"both devices must compress, saw {devices_used}"
    for (chan_idx, time_idx), path in organized.items():
        expected = tifffile.imread(path)
        np.testing.assert_array_equal(arr[time_idx, chan_idx], expected, err_msg=f"chunk t={time_idx} missing or wrong")


@pytest.mark.unit
def test_partition_round_robin_covers_every_key_exactly_once():
    organized = {(c, t): f"c{c}_t{t}.tif" for c in range(2) for t in range(5)}

    parts = M._partition_round_robin(organized, 3)

    assert sum(len(p) for p in parts) == len(organized)
    assert set().union(*parts) == set(organized)
    assert [len(p) for p in parts] == [4, 3, 3]


class _FakeProc:
    """Stands in for subprocess.Popen: records the payload, writes a log line."""

    launched: list = []
    returncode_for: dict = {}

    fail_launch_number: int | None = None

    def __init__(self, cmd, stdin=None, stdout=None, stderr=None, text=None):
        import io

        if _FakeProc.fail_launch_number == len(_FakeProc.launched) + 1:
            raise OSError("spawn failed")
        self.killed = False
        self.cmd = cmd
        self.pid = 4000 + len(_FakeProc.launched)
        self._payload = io.StringIO()
        self._log = stdout
        self.stdin = self
        self.returncode = None
        _FakeProc.launched.append(self)

    def write(self, data):
        self._payload.write(data)

    def close(self):
        self.payload = json.loads(self._payload.getvalue())

    def kill(self):
        self.killed = True

    def wait(self):
        self.waited = True
        dev = self.payload["device_id"]
        self._log.write(f"worker gpu{dev} ran\n")
        self.returncode = _FakeProc.returncode_for.get(dev, 0)
        if self.returncode:
            self._log.write("boom: nvcomp exploded\n")
        return self.returncode


@pytest.fixture
def two_device_run(tmp_path, monkeypatch):
    zarr = pytest.importorskip("zarr")
    organized, _ = _write_sources(tmp_path, n_t=5, n_c=1)
    root = zarr.open_group(str(tmp_path / "out.zarr"), mode="w")
    arr = M.create_zarr_array(
        root,
        "0",
        shape=(5, 1, 4, 16, 16),
        chunks=(1, 1, 4, 16, 16),
        dtype=np.dtype(np.uint16),
        clevel=1,
        compression_backend="blosc",
    )
    _FakeProc.launched = []
    _FakeProc.returncode_for = {}
    _FakeProc.fail_launch_number = None
    monkeypatch.setattr(M.subprocess, "Popen", _FakeProc)
    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    return organized, arr


@pytest.mark.unit
def test_two_devices_launch_one_worker_process_each_with_disjoint_partitions(two_device_run):
    """Test that a multi-device run is split across one subprocess per GPU.

    Volumes must never cross the process boundary, so each worker gets a
    partition of FILES, and the partitions together must cover every input
    exactly once -- a dropped or duplicated key is a missing or double-written
    chunk.
    """
    organized, arr = two_device_run

    M._direct_store_compressed(
        organized=organized,
        zarr_array=arr,
        shape_5d=(5, 1, 4, 16, 16),
        dtype=np.dtype(np.uint16),
        threads=2,
        nvcomp_device_ids=[0, 1],
        batch_size=2,
    )

    payloads = [p.payload for p in _FakeProc.launched]
    assert sorted(p["device_id"] for p in payloads) == [0, 1]
    keys = [tuple(item[:2]) for p in payloads for item in p["items"]]
    assert sorted(keys) == sorted(organized)
    for p in payloads:
        assert p["array_path"] == arr.path
        assert p["store_root"] == str(arr.store.root)
        assert p["dtype"] == np.dtype(np.uint16).str
    cmd = _FakeProc.launched[0].cmd
    assert cmd[1] == "-c", "workers must not go through multiprocessing spawn"
    # The worker must run the parent's module, not whichever bfs2 the
    # interpreter would find: pass the parent's package root explicitly.
    assert cmd[3] == str(Path(M.__file__).resolve().parents[2])
    assert "sys.path.insert(0, sys.argv[1])" in cmd[2]


@pytest.mark.unit
def test_a_failed_worker_process_aborts_and_names_the_device(two_device_run):
    """A worker that dies leaves its partition unwritten -- chunks of zeros."""
    organized, arr = two_device_run
    _FakeProc.returncode_for = {1: 3}

    with pytest.raises(RuntimeError) as excinfo:
        M._direct_store_compressed(
            organized=organized,
            zarr_array=arr,
            shape_5d=(5, 1, 4, 16, 16),
            dtype=np.dtype(np.uint16),
            threads=2,
            nvcomp_device_ids=[0, 1],
            batch_size=2,
        )

    message = str(excinfo.value)
    assert "GPU 1" in message and "exited 3" in message
    assert "nvcomp exploded" in message, "the worker's last log lines must be in the error"
    assert "zeros" in message


@pytest.mark.unit
def test_worker_main_reopens_the_array_and_runs_one_device(monkeypatch):
    import io

    seen = {}
    monkeypatch.setattr(M, "_direct_store_compressed", lambda **kw: seen.update(kw))
    monkeypatch.setattr(M.zarr, "open_array", lambda **kw: ("ARRAY", kw))
    payload = {
        "store_root": "/s",
        "array_path": "0",
        "items": [[0, 3, "a.tif"], [0, 1, "b.tif"]],
        "shape_5d": [5, 1, 4, 16, 16],
        "dtype": "<u2",
        "threads": 2,
        "gpu_concurrency": 2,
        "device_id": 1,
        "batch_size": 2,
    }
    monkeypatch.setattr(M.sys, "stdin", io.StringIO(json.dumps(payload)))

    M._gpu_partition_worker_main()

    assert seen["nvcomp_device_ids"] == [1]
    assert seen["organized"] == {(0, 3): "a.tif", (0, 1): "b.tif"}
    assert seen["zarr_array"] == ("ARRAY", {"store": "/s", "path": "0", "mode": "r+"})
    assert seen["shape_5d"] == (5, 1, 4, 16, 16)
    assert seen["dtype"] == np.dtype("<u2")


@pytest.mark.unit
def test_batch_is_sized_only_after_the_devices_are_released(tmp_path, monkeypatch):
    """Test that cupy's cached blocks are released before the batch cap is computed.

    The cap reads free device memory. A previous position converted in the
    same process leaves cupy's pool holding tens of GB of freed-but-cached
    blocks, and sizing against that collapsed the per-device workers to one
    volume per batch (observed: 16 single-volume batches where 4 were meant).
    """
    zarr = pytest.importorskip("zarr")
    organized, _ = _write_sources(tmp_path, n_t=2, n_c=1)
    root = zarr.open_group(str(tmp_path / "out.zarr"), mode="w")
    arr = M.create_zarr_array(
        root,
        "0",
        shape=(2, 1, 4, 16, 16),
        chunks=(1, 1, 4, 16, 16),
        dtype=np.dtype(np.uint16),
        clevel=1,
        compression_backend="blosc",
    )
    order: list[str] = []
    zstd = numcodecs.Zstd(level=1)
    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(M, "_release_device_memory", lambda dev: order.append(f"release{dev}"))
    monkeypatch.setattr(M, "cap_batch_for_device_memory", lambda b, v, d: (order.append("cap"), b)[1])
    monkeypatch.setattr(
        M,
        "encode_batch_on_gpu",
        lambda bufs, **_kw: [zstd.encode(np.ascontiguousarray(b)) for b in bufs],
        raising=False,
    )
    monkeypatch.setattr(M, "encode_on_gpu", lambda buf, **_kw: zstd.encode(np.ascontiguousarray(buf)), raising=False)

    M._direct_store_compressed(
        organized=organized,
        zarr_array=arr,
        shape_5d=(2, 1, 4, 16, 16),
        dtype=np.dtype(np.uint16),
        threads=2,
        nvcomp_device_ids=[0],
        batch_size=2,
    )

    assert order == ["release0", "cap"], f"release must precede the cap, saw {order}"


@pytest.mark.unit
@pytest.mark.parametrize("nbytes", [0, 1, 4095, 4096, 3 * 4096 + 123, (1 << 20) + 5])
def test_write_chunk_file_round_trips_unaligned_lengths_and_addresses(tmp_path, nbytes):
    """The cache-bypassing writer must produce a byte-exact file of the exact length.

    Runs the real unbuffered path on the Windows CI job (aligned address from
    the staging buffer, and an unaligned one from a bytes object) and the
    cached path elsewhere; both must agree with write_bytes.
    """
    from bfs2.postprocessing.nvcomp_codec import _staging_buffer

    rng = np.random.default_rng(nbytes)
    aligned = _staging_buffer(None, nbytes)
    aligned[:] = rng.integers(0, 256, size=nbytes, dtype=np.uint8)
    unaligned = b"\x00" + aligned.tobytes()  # bytes objects are not sector-aligned; this one is offset on purpose

    if sys.platform == "win32":
        # Call the unbuffered writer itself: the public wrapper falls back to a
        # cached write on any OSError, which once masked a SetEndOfFile failure
        # that made every chunk get written twice.
        M._write_chunk_file_unbuffered(tmp_path / "a.bin", memoryview(aligned))
        M._write_chunk_file_unbuffered(tmp_path / "b.bin", memoryview(unaligned)[1:])
    else:
        with pytest.raises(OSError):
            M._write_chunk_file_unbuffered(tmp_path / "x.bin", memoryview(aligned))
        M._write_chunk_file(tmp_path / "a.bin", memoryview(aligned))
        M._write_chunk_file(tmp_path / "b.bin", memoryview(unaligned)[1:])

    assert (tmp_path / "a.bin").read_bytes() == aligned.tobytes()
    assert (tmp_path / "b.bin").read_bytes() == aligned.tobytes()
    assert (tmp_path / "a.bin").stat().st_size == nbytes


@pytest.mark.unit
def test_a_failed_launch_reaps_the_workers_already_running(two_device_run):
    """A worker that outlives a failed sibling launch keeps writing into a store
    the caller is about to remove, so every launched worker must be killed,
    waited for, and have its log file removed before the error propagates."""
    organized, arr = two_device_run
    _FakeProc.fail_launch_number = 2
    created_logs: list[str] = []
    real_tmp = M.tempfile.NamedTemporaryFile

    def _recording_tmp(*a, **kw):
        f = real_tmp(*a, **kw)
        created_logs.append(f.name)
        return f

    monkeypatch_tmp = pytest.MonkeyPatch()
    monkeypatch_tmp.setattr(M.tempfile, "NamedTemporaryFile", _recording_tmp)

    with pytest.raises(OSError, match="spawn failed"):
        M._direct_store_compressed(
            organized=organized,
            zarr_array=arr,
            shape_5d=(5, 1, 4, 16, 16),
            dtype=np.dtype(np.uint16),
            threads=2,
            nvcomp_device_ids=[0, 1],
            batch_size=2,
        )

    monkeypatch_tmp.undo()
    assert len(_FakeProc.launched) == 1
    first = _FakeProc.launched[0]
    assert first.killed, "the running worker must be killed"
    assert first.waited, "and reaped, or it keeps writing chunks into a store the caller removes"
    assert len(created_logs) == 2, "one log per attempted launch"
    assert not any(Path(name).exists() for name in created_logs), "no log survives, including the failed launch's"


# =============================================================================
# zstd-strip pass-through: the source TIFF's frames ARE the chunk
# =============================================================================


def _write_zstd_stack(path, vol, **kw):
    import tifffile

    # minisblack: a leading dim of <=4 is otherwise read as samples per pixel
    # (one RGBA-style page), which is not a Z stack and is rightly rejected.
    tifffile.imwrite(path, vol, compression="zstd", photometric="minisblack", **kw)


@pytest.mark.unit
def test_tiff_zstd_strips_accepts_a_plain_zstd_stack_and_the_strips_decode_to_it(tmp_path):
    """The concatenated strips must decode, through the array's codec, to the exact volume."""
    pytest.importorskip("imagecodecs")
    vol = np.random.default_rng(0).integers(0, 900, size=(6, 40, 52), dtype=np.uint16)
    _write_zstd_stack(tmp_path / "s.tif", vol)

    strips = M._tiff_zstd_strips(str(tmp_path / "s.tif"))

    assert strips is not None
    assert strips.shape == (6, 40, 52) and strips.dtype == np.dtype(np.uint16)
    assert strips.nbytes == vol.nbytes
    assert sum(strips.sizes) == strips.payload.nbytes and len(strips.sizes) >= 6
    pre = M._precompressed_payload(strips)
    assert pre.payload is strips.payload, "the packed strips are the chunk; nothing is copied again"
    assert pre.payload.ctypes.data % 4096 == 0, "payloads are written unbuffered, so they must be aligned"
    decoded = np.frombuffer(numcodecs.Zstd().decode(pre.payload.tobytes()), np.uint16).reshape(vol.shape)
    np.testing.assert_array_equal(decoded, vol)


@pytest.mark.unit
def test_compact_runs_closes_the_gaps_in_place():
    """Runs read with their IFD gaps end up back to back at the buffer start."""
    rng = np.random.default_rng(3)
    buf = rng.integers(0, 256, size=64, dtype=np.uint8)
    span_start = 100
    runs = [(104, 10), (120, 20), (150, 5)]  # file offsets; gaps of 6 and 10 bytes
    expected = np.concatenate([buf[4:14], buf[20:40], buf[50:55]])

    assert M._compact_runs(buf, runs, span_start) == 35
    np.testing.assert_array_equal(buf[:35], expected)


@pytest.mark.unit
def test_read_file_falls_back_to_buffered_reads_when_the_unbuffered_open_fails(tmp_path, monkeypatch, caplog):
    """A share or device that refuses NO_BUFFERING still converts, and says so once."""
    payload = bytes(range(256)) * 4
    (tmp_path / "f.bin").write_bytes(payload)
    monkeypatch.setattr(M.sys, "platform", "win32")
    monkeypatch.setattr(M, "_read_span_unbuffered", lambda *a: (_ for _ in ()).throw(OSError(87, "no")))
    monkeypatch.setattr(M, "_unbuffered_read_warned", False)
    buf = M._staging_buffer(None, 4096)

    with caplog.at_level(logging.WARNING, logger=M.logger.name):
        assert M._read_file(str(tmp_path / "f.bin"), buf) == 1024
        assert M._read_file(str(tmp_path / "f.bin"), buf) == 1024

    assert bytes(buf[:1024]) == payload
    assert sum("Unbuffered read" in r.message for r in caplog.records) == 1


@pytest.mark.unit
def test_tiff_zstd_strips_rejects_a_file_truncated_after_its_header(tmp_path):
    """A strip run past the end of the file must not become a chunk of zeros."""
    pytest.importorskip("imagecodecs")
    vol = np.random.default_rng(5).integers(0, 900, size=(6, 40, 52), dtype=np.uint16)
    _write_zstd_stack(tmp_path / "s.tif", vol)
    whole = (tmp_path / "s.tif").read_bytes()
    assert M._tiff_zstd_strips(str(tmp_path / "s.tif")) is not None
    (tmp_path / "s.tif").write_bytes(whole[: len(whole) - 64])

    assert M._tiff_zstd_strips(str(tmp_path / "s.tif")) is None


@pytest.mark.unit
@pytest.mark.parametrize("n", [1, 100, 255, 256, 300, 70_000, 300_000, 5_000_000])
def test_zstd_frame_content_sizes_match_the_zstandard_parser(n):
    """Every header form the writer produces (1-, 2- and 4-byte size fields) is read back."""
    zstandard = pytest.importorskip("zstandard")
    frames = [numcodecs.Zstd(level=1).encode(np.random.default_rng(n).integers(0, 9, n, dtype=np.uint8))]
    frames.append(zstandard.ZstdCompressor(level=3).compress(b"x" * n))
    payload = np.frombuffer(b"".join(frames), np.uint8)
    starts = np.array([0, len(frames[0])])

    got = M._zstd_frame_content_sizes(payload, starts)

    expected = [zstandard.get_frame_parameters(f).content_size for f in frames]
    assert got.tolist() == expected == [n, n]


@pytest.mark.unit
def test_zstd_frame_content_sizes_reports_unknown_and_non_frames():
    zstandard = pytest.importorskip("zstandard")
    streamed = zstandard.ZstdCompressor().compressobj()
    unknown = streamed.compress(b"y" * 1000) + streamed.flush()  # streaming: no content size in the header
    payload = np.frombuffer(unknown + b"not a frame", np.uint8)

    got = M._zstd_frame_content_sizes(payload, np.array([0, len(unknown)]))

    assert zstandard.get_frame_parameters(unknown).content_size == zstandard.CONTENTSIZE_UNKNOWN
    assert got.tolist() == [-1, -1]


@pytest.mark.unit
def test_tiff_zstd_strips_rejects_a_strip_that_decodes_to_the_wrong_length(tmp_path):
    """A valid zstd frame of the wrong size would pass every metadata check and shift the volume."""
    pytest.importorskip("imagecodecs")
    import tifffile

    vol = np.random.default_rng(7).integers(0, 900, size=(3, 40, 52), dtype=np.uint16)
    _write_zstd_stack(tmp_path / "s.tif", vol)
    with tifffile.TiffFile(tmp_path / "s.tif") as tif:
        page = tif.pages[0]
        offset, count = int(page.dataoffsets[0]), int(page.databytecounts[0])
    short = numcodecs.Zstd(level=1).encode(np.ascontiguousarray(vol[0, :-1]))  # one row short
    assert len(short) <= count
    raw = bytearray((tmp_path / "s.tif").read_bytes())
    raw[offset : offset + len(short)] = short  # the bytecount stays; the frame now decodes to fewer rows
    (tmp_path / "s.tif").write_bytes(bytes(raw))

    assert M._tiff_zstd_strips(str(tmp_path / "s.tif")) is None


@pytest.mark.unit
def test_tiff_zstd_strips_declines_strips_stored_out_of_file_order(tmp_path, monkeypatch):
    """Compaction shifts runs left in place; a strip stored before its predecessor would be clobbered first.

    The layout must be declined *before* ``_compact_runs`` touches the buffer:
    once a run has been shifted over a later run's bytes, whether the damage is
    caught depends on the frame failing to decode, which is luck, not a check.
    """
    pytest.importorskip("imagecodecs")
    import struct

    import tifffile

    vol = np.random.default_rng(3).integers(0, 900, size=(2, 40, 52), dtype=np.uint16)
    _write_zstd_stack(tmp_path / "s.tif", vol, rowsperstrip=20)
    raw = bytearray((tmp_path / "s.tif").read_bytes())
    with tifffile.TiffFile(tmp_path / "s.tif") as tif:
        page = tif.pages[0]
        assert len(page.dataoffsets) == 2, "the fixture needs two strips per page"
        (o0, o1), (c0, c1) = (map(int, page.dataoffsets), map(int, page.databytecounts))
        assert o0 + c0 == o1, "tifffile writes a page's strips back to back"
        # Store strip 1's bytes first, then strip 0's, and point the tags at the
        # new places: the image is unchanged, but strip 0 now sits after strip 1.
        raw[o0 : o0 + c1], raw[o0 + c1 : o1 + c1] = raw[o1 : o1 + c1], raw[o0 : o0 + c0]
        tag = page.tags["StripOffsets"]
        code = {"SHORT": "H", "LONG": "I", "LONG8": "Q"}[tag.dtype_name]
        struct.pack_into(f"<2{code}", raw, tag.valueoffset, o0 + c1, o0)
    (tmp_path / "s.tif").write_bytes(bytes(raw))
    # Still a valid TIFF that decodes to the same volume.
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "s.tif"), vol)

    compacted: list[list[tuple[int, int]]] = []
    real_compact = M._compact_runs
    monkeypatch.setattr(
        M, "_compact_runs", lambda buf, runs, span: compacted.append(runs) or real_compact(buf, runs, span)
    )
    assert M._tiff_zstd_strips(str(tmp_path / "s.tif")) is None
    assert compacted == [], f"out-of-order strips reached _compact_runs: {compacted}"


@pytest.mark.unit
def test_tiff_zstd_strips_declines_a_file_with_a_broken_ifd_chain(tmp_path):
    """Malformed metadata hands the file to the normal decode instead of failing the reader."""
    pytest.importorskip("imagecodecs")
    vol = np.random.default_rng(8).integers(0, 900, size=(3, 40, 52), dtype=np.uint16)
    _write_zstd_stack(tmp_path / "s.tif", vol)
    raw = bytearray((tmp_path / "s.tif").read_bytes())
    raw[4:8] = (len(raw) + 4096).to_bytes(4, "little")  # first IFD offset past the end of the file
    (tmp_path / "s.tif").write_bytes(bytes(raw))

    assert M._tiff_zstd_strips(str(tmp_path / "s.tif")) is None


@pytest.mark.unit
def test_memfile_read_past_the_end_returns_nothing():
    fh = M._MemFile(memoryview(b"abc"), "mem")
    assert fh.seek(10) == 10
    assert fh.readinto(bytearray(4)) == 0


@pytest.mark.unit
def test_memfile_seeks_and_reads_like_a_file():
    data = bytes(range(64))
    fh = M._MemFile(memoryview(data), "mem")
    assert fh.read(4) == data[:4]
    assert fh.seek(10) == 10 and fh.read(3) == data[10:13]
    assert fh.seek(-2, 2) == 62 and fh.read() == data[62:]
    assert fh.seek(-1, 1) == 63 and fh.tell() == 63


@pytest.mark.unit
@pytest.mark.parametrize(
    ("label", "kw"),
    [
        ("uncompressed", {"compression": None}),
        ("predictor", {"predictor": True}),
        ("tiled", {"tile": (16, 16)}),
        ("big-endian", {"byteorder": ">"}),
    ],
)
def test_tiff_zstd_strips_rejects_layouts_whose_strips_are_not_the_volume(tmp_path, label, kw):
    """A strip that is not a plain zstd frame of C-ordered rows would decode to garbage."""
    import tifffile

    pytest.importorskip("imagecodecs")
    vol = np.random.default_rng(1).integers(0, 900, size=(3, 32, 32), dtype=np.uint16)
    kw = {"compression": "zstd", "photometric": "minisblack", **kw}
    tifffile.imwrite(tmp_path / "s.tif", vol, **kw)

    assert M._tiff_zstd_strips(str(tmp_path / "s.tif")) is None, label


def _zstd_sources(tmp_path, n_t, dtype=np.uint16):
    """ZSTD-compressed sources laid out like _write_sources, returning (organized, volumes)."""
    rng = np.random.default_rng(2)
    organized, volumes = {}, {}
    for t in range(n_t):
        vol = rng.integers(0, 900, size=(4, 16, 16)).astype(dtype)
        path = tmp_path / f"c0_t{t}.tif"
        _write_zstd_stack(path, vol)
        organized[(0, t)] = str(path)
        volumes[t] = vol
    return organized, volumes


@pytest.mark.unit
@pytest.mark.parametrize("have_nvcomp", [True, False], ids=["gpu-path", "cpu-path"])
def test_zstd_sources_bypass_decode_and_compression_entirely(tmp_path, monkeypatch, have_nvcomp):
    """Test that a zstd TIFF's strips are written as the chunk with nothing decoded or encoded.

    imread is made to raise and the compressor to raise: if either ran, the
    pass-through did not happen. The chunks must still read back exactly.
    """
    pytest.importorskip("imagecodecs")
    pytest.importorskip("zstandard")  # the array codec is a bare zstd frame only with it installed
    zarr = pytest.importorskip("zarr")
    organized, volumes = _zstd_sources(tmp_path, n_t=3)
    root = zarr.open_group(str(tmp_path / "out.zarr"), mode="w")
    arr = M.create_zarr_array(
        root,
        "0",
        shape=(3, 1, 4, 16, 16),
        chunks=(1, 1, 4, 16, 16),
        dtype=np.dtype(np.uint16),
        clevel=1,
        compression_backend="blosc",
    )

    def _boom(*a, **k):
        raise AssertionError("pass-through must not decode or compress")

    import tifffile

    monkeypatch.setattr(tifffile, "imread", _boom)
    monkeypatch.setattr(M, "HAVE_NVCOMP", have_nvcomp)
    monkeypatch.setattr(M, "encode_batch_on_gpu", _boom, raising=False)
    monkeypatch.setattr(M, "encode_on_gpu", _boom, raising=False)
    monkeypatch.setattr(M.numcodecs.Zstd, "encode", _boom)
    monkeypatch.setattr(M, "HAVE_ZSTANDARD", False)

    M._direct_store_compressed(
        organized=organized,
        zarr_array=arr,
        shape_5d=(3, 1, 4, 16, 16),
        dtype=np.dtype(np.uint16),
        threads=2,
        nvcomp_device_ids=[0],
        batch_size=2,
    )

    for t, vol in volumes.items():
        np.testing.assert_array_equal(arr[t, 0], vol, err_msg=f"t={t}")


@pytest.mark.unit
def test_a_zstd_source_needing_a_dtype_change_is_decoded_on_the_device(tmp_path, monkeypatch):
    """A uint32 mask downcast to uint16 cannot pass through; its strips go to the GPU decoder."""
    pytest.importorskip("imagecodecs")
    pytest.importorskip("zstandard")  # the array codec is a bare zstd frame only with it installed
    zarr = pytest.importorskip("zarr")
    organized, volumes = _zstd_sources(tmp_path, n_t=2, dtype=np.uint32)
    root = zarr.open_group(str(tmp_path / "out.zarr"), mode="w")
    arr = M.create_zarr_array(
        root,
        "0",
        shape=(2, 1, 4, 16, 16),
        chunks=(1, 1, 4, 16, 16),
        dtype=np.dtype(np.uint16),
        clevel=1,
        compression_backend="blosc",
    )
    decoded_calls: list = []
    zstd = numcodecs.Zstd(level=1)

    def _fake_gpu_decode(payload, sizes, shape, source_dtype, target_dtype, device_id):
        decoded_calls.append((shape, source_dtype, target_dtype, device_id))
        assert sum(sizes) == payload.nbytes
        return np.frombuffer(zstd.decode(payload.tobytes()), source_dtype).reshape(shape).astype(target_dtype)

    import tifffile

    def _no_cpu_decode(*a, **k):
        raise AssertionError("no CPU decode")

    monkeypatch.setattr(tifffile, "imread", _no_cpu_decode)
    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(M, "decode_zstd_strips_on_gpu", _fake_gpu_decode)
    monkeypatch.setattr(
        M,
        "encode_batch_on_gpu",
        lambda bufs, **_kw: [zstd.encode(np.ascontiguousarray(b)) for b in bufs],
        raising=False,
    )

    M._direct_store_compressed(
        organized=organized,
        zarr_array=arr,
        shape_5d=(2, 1, 4, 16, 16),
        dtype=np.dtype(np.uint16),
        threads=2,
        nvcomp_device_ids=[0],
        batch_size=2,
    )

    assert decoded_calls == [((4, 16, 16), np.dtype(np.uint32), np.dtype(np.uint16), 0)] * 2
    for t, vol in volumes.items():
        np.testing.assert_array_equal(arr[t, 0], vol.astype(np.uint16), err_msg=f"t={t}")


@pytest.mark.unit
def test_a_failed_device_decode_falls_back_to_the_cpu_and_still_converts(tmp_path, monkeypatch, caplog):
    """No cupy, or a poisoned nvCOMP, must cost speed, not the conversion."""
    pytest.importorskip("imagecodecs")
    pytest.importorskip("zstandard")  # the array codec is a bare zstd frame only with it installed
    zarr = pytest.importorskip("zarr")
    organized, volumes = _zstd_sources(tmp_path, n_t=2, dtype=np.uint32)
    root = zarr.open_group(str(tmp_path / "out.zarr"), mode="w")
    arr = M.create_zarr_array(
        root,
        "0",
        shape=(2, 1, 4, 16, 16),
        chunks=(1, 1, 4, 16, 16),
        dtype=np.dtype(np.uint16),
        clevel=1,
        compression_backend="blosc",
    )
    zstd = numcodecs.Zstd(level=1)

    def _no_device(*a, **k):
        raise RuntimeError("GPU decode needs cupy")

    import tifffile

    monkeypatch.setattr(tifffile, "imread", lambda *a, **k: pytest.fail("the strips were already read"))
    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(M, "decode_zstd_strips_on_gpu", _no_device)
    monkeypatch.setattr(
        M,
        "encode_batch_on_gpu",
        lambda bufs, **_kw: [zstd.encode(np.ascontiguousarray(b)) for b in bufs],
        raising=False,
    )

    with caplog.at_level(logging.WARNING, logger=M.logger.name):
        M._direct_store_compressed(
            organized=organized,
            zarr_array=arr,
            shape_5d=(2, 1, 4, 16, 16),
            dtype=np.dtype(np.uint16),
            threads=2,
            nvcomp_device_ids=[0],
            batch_size=2,
        )

    assert sum("Device decode failed" in r.message for r in caplog.records) == 2
    for t, vol in volumes.items():
        np.testing.assert_array_equal(arr[t, 0], vol.astype(np.uint16), err_msg=f"t={t}")
