"""Unit tests for the OME-Zarr converter fixes (N15-N19).

The headline defect is N15: a source TIFF that could not be read was dropped
from the GPU pipeline, leaving its chunk unwritten. An unwritten chunk reads
back as the fill value — zeros — while the conversion reported success.
"""

from __future__ import annotations

import json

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
    monkeypatch.setattr(M, "encode_batch_on_gpu", lambda bufs, device_id=0, level=1: list(bufs), raising=False)
    monkeypatch.setattr(M, "encode_on_gpu", lambda buf, device_id=0, level=1: buf, raising=False)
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
