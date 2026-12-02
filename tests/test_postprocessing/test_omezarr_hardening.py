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
    """Test that pyramid generation decodes each source plane exactly once.

    The read used to sit inside the level loop, so an N-level pyramid read the
    entire dataset N times over. Streaming keeps the guarantee per plane: every
    level is fed from the same slab, so each plane is decoded once in total.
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

    decoded: dict[str, list[int]] = {}
    real_read = M._TiffPlaneReader.read

    def recording_read(self, z0, z1):
        decoded.setdefault(self.path, []).extend(range(z0, z1))
        return real_read(self, z0, z1)

    monkeypatch.setattr(M._TiffPlaneReader, "read", recording_read)
    # One-plane slabs: several reads per source, each plane still exactly once.
    monkeypatch.setattr(M, "_STREAM_SLAB_TARGET_BYTES", 1)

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

    assert set(decoded) == set(organized.values()), "every source must be read"
    for path, planes in decoded.items():
        assert sorted(planes) == list(range(8)), f"{path}: planes decoded {sorted(planes)}, expected each of 0..7 once"


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.uint16, np.int16, np.float32])
def test_levels_still_downsample_from_the_original_volume(tmp_path, monkeypatch, dtype):
    """Test that every level equals downsample_volume of the ORIGINAL volume, bit for bit.

    Deriving level k+1 from level k would halve the work again, but a mean of
    means is not the mean of the source block, and these are published outputs.
    The streamed integer means come from exact block sums and the float means
    from whole z-blocks; levels 2 and 3 must still match the source-derived
    reference exactly, across many one-plane slabs and an odd shape.
    """
    zarr = pytest.importorskip("zarr")

    rng = np.random.default_rng(11)
    vol = (rng.random((19, 37, 45)) * 30000 - (10000 if dtype == np.int16 else 0)).astype(dtype)
    path = tmp_path / "src.tif"
    tifffile.imwrite(path, vol, photometric="minisblack", compression="zstd")
    level_shapes = M.compute_pyramid_levels((1, 1, *vol.shape), max_levels=3, min_yx=1)
    monkeypatch.setattr(M, "_STREAM_SLAB_TARGET_BYTES", 1, raising=False)

    root = zarr.open_group(str(tmp_path / "out.zarr"), mode="w")
    M._generate_pyramid_levels(
        root=root,
        organized={(0, 0): str(path)},
        level_shapes=level_shapes,
        dtype=np.dtype(dtype),
        chunk_mode="fixed",
        xy_chunk=16,
        z_chunk=2,
        clevel=1,
        compression_backend="blosc",
        is_mask=False,
    )

    out = zarr.open_group(str(tmp_path / "out.zarr"), mode="r")
    for lvl in range(1, len(level_shapes)):
        expected = M.downsample_volume(vol, 2**lvl, method="mean")
        got = out[str(lvl)][0, 0]
        assert got.dtype == expected.dtype
        assert got.tobytes() == expected.tobytes(), f"level {lvl} differs from the source-derived mean"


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
    assert "effective_zarr_format >= 3" in src


@pytest.mark.unit
def test_the_uncompressed_fast_path_announces_that_sharding_is_dropped():
    """Only the mmap writer still drops sharding, and it says so.

    It puts a raw chunk at the chunk key, which is not a valid ShardingCodec
    payload. The compressed path no longer has to: anything finer than one
    chunk per volume is encoded and placed by zarr, which shards correctly.
    """
    import inspect

    src = inspect.getsource(M._convert_position_to_zarr)
    assert src.count("Sharding is not supported on the raw-chunk fast path") == 1


@pytest.mark.unit
def test_compute_shard_shape_keeps_one_timepoint_and_channel_per_shard():
    """A shard spanning t or c is one file several writers update at once.

    zarr rewrites a whole shard to change any inner chunk, so two threads
    writing (t, c=0) and (t, c=1) of a (1, 2, ...) shard clobber each other --
    observed as a corrupted level 0 in about half of concurrent conversions.
    """
    shards = M.compute_shard_shape((4, 2, 64, 512, 512), (1, 1, 16, 256, 256), shard_z_blocks=2)

    assert shards[:2] == (1, 1), f"a shard must cover one (t, c) volume, got {shards}"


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
def test_level_zero_drops_sharding_before_the_mmap_writer(tmp_path, monkeypatch, clevel):
    """Test that level 0 is unsharded whenever the mmap writer will run.

    It puts a single raw chunk at the chunk key, which is not a valid
    ShardingCodec payload (no inner-chunk index), so a sharded level 0 would be
    unreadable. The compressed path keeps its shards: chunks finer than the
    volume are encoded and placed by zarr itself.

    clevel=0 exercises the mmap path; clevel=1 is the compressed path, which
    must KEEP the shards.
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
    shards = level0_calls[-1].get("shards")
    if clevel == 0:
        assert shards is None, f"the array handed to the mmap writer is still sharded: {shards}"
    else:
        assert shards is not None, "the compressed path must keep the requested sharding"
        chunks = level0_calls[-1]["chunks"]
        assert all(sh % ch == 0 for sh, ch in zip(shards, chunks, strict=True))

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
    """Test that pyramid levels are fed one channel at a time.

    The loop collected every channel of a timepoint into a list and then
    ``np.stack``-ed them into a second full ``(C, Z, Y, X)`` array, so peak
    memory was roughly twice a whole timepoint before a single level had been
    written. Streaming decodes one channel's z-slab at a time.

    The discriminator is the rank of what is decoded at once: 4-D means a
    whole-timepoint stack was materialized, 3-D means it was not.
    """
    zarr = pytest.importorskip("zarr")

    n_t, n_c = 2, 3
    organized, volumes = _write_sources(tmp_path, n_t=n_t, n_c=n_c, shape=(4, 16, 16))

    seen_ndim: list[int] = []
    real_read = M._TiffPlaneReader.read

    def recording_read(self, z0, z1):
        out = real_read(self, z0, z1)
        seen_ndim.append(out.ndim)
        return out

    monkeypatch.setattr(M._TiffPlaneReader, "read", recording_read)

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

    assert seen_ndim, "the sources must be decoded"
    assert set(seen_ndim) == {3}, (
        f"a whole-timepoint (C, Z, Y, X) stack was decoded at once: ranks seen {sorted(set(seen_ndim))}"
    )

    # Per-channel writing must land the same numbers in the same places.
    lvl1 = zarr.open_group(str(tmp_path / "out.zarr"), mode="r")["1"]
    for (c, t), vol in volumes.items():
        expected = M.downsample_volume(vol.astype(np.uint16), 2, method="mean")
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
def test_requested_sharding_with_an_unset_format_still_creates_a_v3_root(tmp_path, caplog):
    """create_zarr_array reads the PARENT group's format, so v3 must be chosen before it is opened."""
    pytest.importorskip("imagecodecs")
    zarr = pytest.importorskip("zarr")
    import tifffile

    pos = tmp_path / "in" / "S0"
    pos.mkdir(parents=True)
    # Uncompressed sources, so the strip pass-through cannot pick v3 for us.
    for t in range(2):
        tifffile.imwrite(
            str(pos / f"img_C0_T{t:04d}.tif"),
            np.random.default_rng(t).integers(0, 900, (4, 16, 16), dtype=np.uint16),
            photometric="minisblack",
        )

    with caplog.at_level(logging.WARNING, logger=M.logger.name):
        M.convert_folder(
            input_dir=str(tmp_path / "in"),
            output_dir=str(tmp_path / "out"),
            patterns="*.tif",
            workers=1,
            overwrite=True,
            zarr_format=None,
            enable_sharding=True,
            voxel_xy_um=0.5,
            voxel_z_um=2.0,
        )

    arr = zarr.open_array(str(next((tmp_path / "out").rglob("*.zarr")) / "0"), mode="r")
    # v3 is chosen before the group is opened, so `shards` is not silently
    # ignored for a v2 parent, and level 0 really is sharded.
    assert arr.metadata.zarr_format == 3
    assert arr.shards is not None
