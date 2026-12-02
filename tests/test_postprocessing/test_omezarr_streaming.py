"""Tests for z-slab streaming in the OME-Zarr converter.

A (t, c) volume used to be decoded whole and stored with ``zarr_array[t, c] = vol``
-- by ``threads`` volumes at once, and again for the pyramid -- which capped the
converter at ~12 Gvox per volume. Streaming reads whole TIFF pages a z-slab at a
time and writes whole chunk rows. These tests pin both halves of that contract:
memory stays bounded by slabs, and the stored bytes do not change.
"""

from __future__ import annotations

import functools
import threading
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tifffile")
zarr = pytest.importorskip("zarr")

import tifffile  # noqa: E402

from bfs2.postprocessing import omezarr_converter as M  # noqa: E402


def _image(shape, seed, dtype=np.uint16):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 4000, size=shape).astype(dtype)


def _labels(shape, seed, offset=0, dtype=np.uint32):
    rng = np.random.default_rng(seed)
    lab = np.zeros(shape, dtype=dtype)
    z, y, x = shape
    for i in range(60):
        cz, cy, cx = rng.integers(0, z), rng.integers(0, y), rng.integers(0, x)
        lab[max(0, cz - 2) : cz + 2, max(0, cy - 4) : cy + 4, max(0, cx - 4) : cx + 4] = offset + i + 1
    return lab


def _write(path: Path, vol: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, vol, photometric="minisblack", compression="zstd")
    return str(path)


def _chunk_files(root: Path) -> dict[str, bytes]:
    meta = {".zattrs", ".zarray", ".zgroup", ".zmetadata", "zarr.json"}
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file() and p.name not in meta
    }


# ------------------------------------------------------------------ memory


@pytest.mark.unit
@pytest.mark.parametrize(
    ("clevel", "pyramid_levels", "is_mask", "shape", "z_chunk", "xy_chunk"),
    [
        (1, 2, False, (64, 256, 256), 4, 64),
        (1, 0, False, (64, 256, 256), 4, 64),
        (0, 2, False, (64, 256, 256), 4, 64),
        (1, 2, True, (64, 256, 256), 4, 64),
        (1, 2, False, (128, 256, 256), 32, 32),
    ],
    ids=["chunked+pyramid", "chunked-only", "raw+pyramid", "mask+pyramid", "deep-z-chunks+pyramid"],
)
def test_conversion_never_holds_a_whole_volume(
    tmp_path, monkeypatch, clevel, pyramid_levels, is_mask, shape, z_chunk, xy_chunk
):
    """Test that converting a volume holds a few slabs, never the volume itself.

    Every level-0 writer and the pyramid used to ``imread`` the whole volume, so
    peak memory was at least one volume per thread: 353 GB for the 176 Gvox
    lattice image. With small slabs the traced peak must stay far below one
    volume -- for chunked, raw (clevel=0) and label output alike, and for chunks
    whose z-depth makes one chunk row many slabs deep (written in y-bands).
    """
    vol = _labels(shape, 1, offset=70000) if is_mask else _image(shape, 1)
    src = tmp_path / "src" / "P0"
    _write(src / "a_C0_T0000.tif", vol)
    # A few planes per slab; raising=False keeps the test meaningful on a tree
    # without streaming, where it must fail on the peak, not on the setattr.
    monkeypatch.setattr(M, "_STREAM_SLAB_TARGET_BYTES", 2 * shape[1] * shape[2] * vol.itemsize, raising=False)
    convert = functools.partial(
        M.convert_folder,
        patterns="*.tif",
        chunk_mode="fixed",
        xy_chunk=xy_chunk,
        z_chunk=z_chunk,
        clevel=clevel,
        threads=1,
        workers=1,
        pyramid_levels=pyramid_levels,
        is_mask=is_mask,
    )
    # Warm up untraced on a thin volume: the first conversion in a fresh environment
    # (a CI checkout, no bytecode yet) pays one-time initialisation that the trace
    # would count -- 5.2 MB cold against 1.7-2.0 MB warm under the CI pins.
    warm = tmp_path / "warm_src" / "P0"
    _write(warm / "a_C0_T0000.tif", vol[: 2 * z_chunk])  # full planes: several tiles per chunk row, like the real one
    convert(input_dir=str(tmp_path / "warm_src"), output_dir=str(tmp_path / "warm_out"))

    tracemalloc.start()
    try:
        summary = convert(input_dir=str(tmp_path / "src"), output_dir=str(tmp_path / "out"))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert summary["status"] == "completed", summary
    assert peak < 0.4 * vol.nbytes, f"peak traced memory {peak / 1e6:.1f} MB for a {vol.nbytes / 1e6:.1f} MB volume"
    arr = zarr.open_group(str(tmp_path / "out" / "P0.zarr"), mode="r")["0"]
    assert np.array_equal(arr[0, 0], vol)


@pytest.mark.unit
def test_ram_budget_limits_how_many_volumes_stream_at_once(tmp_path, monkeypatch):
    """Test that concurrency comes from the host-RAM budget, not the thread count.

    ``threads`` volumes used to be decoded at once whatever their size, so the
    defaults (8 threads x 4 workers) multiplied a big volume into an OOM. With a
    budget that fits one volume, four threads must decode one volume at a time.
    """
    src = tmp_path / "src" / "P0"
    for t in range(4):
        _write(src / f"a_C0_T{t:04d}.tif", _image((8, 64, 64), t))

    in_flight = 0
    peak_in_flight = 0
    lock = threading.Lock()
    real_asarray = tifffile.TiffFile.asarray

    def slow_asarray(self, *args, **kwargs):
        nonlocal in_flight, peak_in_flight
        with lock:
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
        try:
            time.sleep(0.05)
            return real_asarray(self, *args, **kwargs)
        finally:
            with lock:
                in_flight -= 1

    monkeypatch.setattr(tifffile.TiffFile, "asarray", slow_asarray)
    monkeypatch.setattr(M, "_host_ram_budget_bytes", lambda fraction, fallback: 1, raising=False)

    summary = M.convert_folder(
        input_dir=str(tmp_path / "src"),
        output_dir=str(tmp_path / "out"),
        patterns="*.tif",
        chunk_mode="fixed",
        xy_chunk=32,
        z_chunk=2,
        clevel=1,
        threads=4,
        workers=1,
        pyramid_levels=1,
    )

    assert summary["status"] == "completed", summary
    assert peak_in_flight == 1, f"{peak_in_flight} volumes were decoded at once under a one-volume budget"


@pytest.mark.unit
def test_ram_budget_admits_an_oversized_reservation_alone():
    """Test that a reservation bigger than the budget runs alone instead of deadlocking."""
    budget = M._RamBudget()
    order: list[str] = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(M, "_host_ram_budget_bytes", lambda fraction, fallback: 100)
        with budget.reserve(10**12):
            order.append("big")
            waiter = threading.Thread(target=lambda: _reserve_and_log(budget, 10, order))
            waiter.start()
            time.sleep(0.1)
            assert order == ["big"], "a second reservation ran beside one that already holds the whole budget"
        waiter.join(timeout=5)
    assert order == ["big", "small"]


def _reserve_and_log(budget, nbytes, order):
    with budget.reserve(nbytes):
        order.append("small")


@pytest.mark.unit
def test_ram_budget_runs_reservations_that_fit_side_by_side():
    """Test that reservations which fit together are admitted together."""
    budget = M._RamBudget()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(M, "_host_ram_budget_bytes", lambda fraction, fallback: 100)
        with budget.reserve(40), budget.reserve(40):
            assert budget._in_use == 80


# ------------------------------------------------------------------ exactness


def _reference_store(path: Path, volumes, shape_5d, dtype, kw, level_shapes, is_mask):
    """The old semantics, written independently: whole-volume assignment per level."""
    root = M.open_zarr_group(str(path), overwrite=True, zarr_format=kw["zarr_format"])
    method = "nearest" if is_mask else "mean"
    for lvl, lvl_shape in enumerate(level_shapes):
        chunks = M.resolve_chunk_shape(lvl_shape, dtype, chunk_mode="fixed", xy_chunk=kw["xy"], z_chunk=kw["z"])
        shards = M.compute_shard_shape(lvl_shape, chunks, kw.get("shard_z")) if kw.get("shard_z") else None
        arr = M.create_zarr_array(
            root,
            str(lvl),
            shape=lvl_shape,
            chunks=chunks,
            dtype=dtype,
            clevel=kw["clevel"],
            dimension_names=["t", "c", "z", "y", "x"],
            shards=shards,
        )
        for t in range(shape_5d[0]):
            for c in range(shape_5d[1]):
                vol = volumes.get((c, t))
                if vol is None:
                    if lvl == 0:
                        continue  # level 0 leaves a missing channel unwritten
                    vol = np.zeros(shape_5d[2:], dtype=dtype)
                arr[t, c] = M.downsample_volume(vol.astype(dtype), 2**lvl, method=method)


@pytest.mark.unit
@pytest.mark.parametrize(
    "kw",
    [
        {"zarr_format": 2, "xy": 32, "z": 4, "clevel": 1},
        {"zarr_format": 3, "xy": 48, "z": 3, "clevel": 3},
        {"zarr_format": 3, "xy": 32, "z": 2, "clevel": 1, "shard_z": 2},
    ],
    ids=["v2", "v3-odd-chunks", "v3-sharded"],
)
@pytest.mark.parametrize("kind", ["uint16", "float32", "labels-uint32"])
def test_streamed_store_matches_whole_volume_writes_byte_for_byte(tmp_path, monkeypatch, kw, kind):
    """Test that every chunk file equals what whole-volume writes produce.

    The reference is built independently from the old semantics -- the whole
    volume assigned per level, pyramid levels from downsample_volume of the
    original -- over an odd shape, two channels with one missing timepoint, and
    one-plane slabs, so every chunk row, shard and pyramid block crosses slabs.
    """
    is_mask = kind.startswith("labels")
    shape = (13, 70, 45)
    volumes: dict[tuple[int, int], np.ndarray] = {}
    src = tmp_path / "src" / "P0"
    for c in range(2):
        for t in range(2):
            if (c, t) == (1, 1):
                continue
            if is_mask:
                vol = _labels(shape, 10 * c + t, offset=70000)
            elif kind == "float32":
                vol = (_image(shape, 10 * c + t) / 7.0).astype(np.float32)
            else:
                vol = _image(shape, 10 * c + t)
            volumes[(c, t)] = vol
            _write(src / f"a_C{c}_T{t:04d}.tif", vol)
    monkeypatch.setattr(M, "_STREAM_SLAB_TARGET_BYTES", 1, raising=False)

    M.convert_folder(
        input_dir=str(tmp_path / "src"),
        output_dir=str(tmp_path / "out"),
        patterns="*.tif",
        chunk_mode="fixed",
        xy_chunk=kw["xy"],
        z_chunk=kw["z"],
        clevel=kw["clevel"],
        zarr_format=kw["zarr_format"],
        enable_sharding="shard_z" in kw,
        shard_z_blocks=kw.get("shard_z"),
        threads=2,
        workers=1,
        pyramid_levels=2,
        is_mask=is_mask,
    )

    dtype = next(iter(volumes.values())).dtype
    shape_5d = (2, 2, *shape)
    level_shapes = M.compute_pyramid_levels(shape_5d, max_levels=2, min_yx=1)
    _reference_store(tmp_path / "ref.zarr", volumes, shape_5d, dtype, kw, level_shapes, is_mask)

    got = _chunk_files(tmp_path / "out" / "P0.zarr")
    want = _chunk_files(tmp_path / "ref.zarr")
    assert got.keys() == want.keys(), f"chunk keys differ: {sorted(set(got) ^ set(want))[:10]}"
    differing = [k for k in want if got[k] != want[k]]
    assert not differing, f"{len(differing)} chunk file(s) differ, e.g. {differing[:5]}"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("shape", "levels"),
    [((3, 40, 36), 3), ((40, 6, 70), 4), ((17, 33, 31), 2), ((1, 64, 64), 2)],
    ids=["z-thinner-than-factor", "y-thinner-than-factor", "odd", "single-plane"],
)
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.uint32, np.int32, np.float32, np.float64])
@pytest.mark.parametrize("method", ["mean", "nearest"])
def test_streamed_levels_equal_downsample_volume(tmp_path, monkeypatch, shape, levels, dtype, method):
    """Test that every streamed level equals downsample_volume(whole volume) exactly.

    Covers the axes downsample_volume reduces into one block (an axis shorter
    than the factor), integer means built from exact sums, float means built
    from whole z-blocks, and nearest picks.
    """
    rng = np.random.default_rng(5)
    hi = 60000 if np.dtype(dtype).kind in "uf" else 30000
    vol = (rng.random(shape) * hi - (hi // 2 if np.dtype(dtype).kind == "i" else 0)).astype(dtype)
    path = _write(tmp_path / "src.tif", vol)
    level_shapes = M.compute_pyramid_levels((1, 1, *shape), max_levels=levels, min_yx=1)
    monkeypatch.setattr(M, "_STREAM_SLAB_TARGET_BYTES", 1, raising=False)

    root = M.open_zarr_group(str(tmp_path / "out.zarr"), overwrite=True, zarr_format=2)
    M._generate_pyramid_levels(
        root=root,
        organized={(0, 0): path},
        level_shapes=level_shapes,
        dtype=np.dtype(dtype),
        chunk_mode="fixed",
        xy_chunk=16,
        z_chunk=2,
        clevel=1,
        compression_backend="blosc",
        is_mask=method == "nearest",
    )

    out = zarr.open_group(str(tmp_path / "out.zarr"), mode="r")
    for lvl in range(1, len(level_shapes)):
        want = M.downsample_volume(vol, 2**lvl, method=method)
        got = out[str(lvl)][0, 0]
        assert got.tobytes() == want.tobytes(), f"level {lvl} differs"


@pytest.mark.unit
def test_missing_channel_streams_zeros_into_levels_and_skips_level_zero(tmp_path, monkeypatch):
    """Test that a missing (c, t) slot leaves level 0 unwritten and fills the levels with zeros."""
    src = tmp_path / "src" / "P0"
    _write(src / "a_C0_T0000.tif", _image((8, 32, 32), 0))
    _write(src / "a_C0_T0001.tif", _image((8, 32, 32), 1))
    _write(src / "a_C1_T0000.tif", _image((8, 32, 32), 2))
    M.convert_folder(
        input_dir=str(tmp_path / "src"),
        output_dir=str(tmp_path / "out"),
        patterns="*.tif",
        chunk_mode="fixed",
        xy_chunk=16,
        z_chunk=2,
        clevel=1,
        threads=2,
        workers=1,
        pyramid_levels=1,
    )
    store = tmp_path / "out" / "P0.zarr"
    assert not (store / "0" / "1" / "1").exists(), "level 0 of the missing slot must stay unwritten"
    lvl1 = zarr.open_group(str(store), mode="r")["1"]
    assert not lvl1[1, 1].any()


# ------------------------------------------------------------------ pieces


class _RecordingArray:
    """Stands in for a zarr array and records the z-range of every write."""

    def __init__(self, shape, chunks, shards=None):
        self.shape = shape
        self.chunks = chunks
        self.shards = shards
        self.dtype = np.dtype(np.uint16)
        self.path = "rec"
        self.writes: list[tuple[int, int]] = []

    def __setitem__(self, key, value):
        _t, _c, zs = key
        assert value.shape[0] == zs.stop - zs.start
        self.writes.append((zs.start, zs.stop))


@pytest.mark.unit
@pytest.mark.parametrize("unit", [1, 3, 4, 7])
@pytest.mark.parametrize("pieces", [[1] * 10, [3, 3, 4], [10], [2, 5, 3]])
def test_level_writer_writes_only_whole_units(unit, pieces):
    """Test that the writer covers whole chunk rows, ending with one tail write.

    A partial chunk write makes zarr read-modify-write the chunk, and two
    writers of one chunk lose an update; a partial shard is re-encoded in a
    different inner-chunk order.
    """
    arr = _RecordingArray((1, 1, 10, 4, 4), (1, 1, unit, 4, 4))
    writer = M._LevelWriter(arr, 0, 0)
    for n in pieces:
        writer.emit(np.zeros((n, 4, 4), np.uint16))
    writer.finish()

    assert arr.writes[0][0] == 0 and arr.writes[-1][1] == 10
    for (_a0, a1), (b0, _b1) in zip(arr.writes, arr.writes[1:], strict=False):
        assert a1 == b0, f"gap or overlap between writes {arr.writes}"
    for z0, z1 in arr.writes:
        assert z0 % unit == 0, f"write {z0}..{z1} starts inside a chunk row (unit {unit})"
        assert (z1 - z0) % unit == 0 or z1 == 10, f"write {z0}..{z1} ends inside a chunk row"


@pytest.mark.unit
def test_level_writer_refuses_to_finish_short():
    """Test that an incomplete level raises instead of leaving zero planes behind."""
    writer = M._LevelWriter(_RecordingArray((1, 1, 6, 4, 4), (1, 1, 2, 4, 4)), 0, 0)
    writer.emit(np.zeros((4, 4, 4), np.uint16))
    with pytest.raises(RuntimeError, match="would read back as zeros"):
        writer.finish()


@pytest.mark.unit
def test_level_writer_refuses_to_write_past_the_end():
    """Test that surplus planes raise instead of shifting the level."""
    writer = M._LevelWriter(_RecordingArray((1, 1, 4, 4, 4), (1, 1, 2, 4, 4)), 0, 0)
    with pytest.raises(RuntimeError, match="past the end"):
        writer.emit(np.zeros((6, 4, 4), np.uint16))


@pytest.mark.unit
def test_level_stream_rejects_a_level_shape_downsampling_cannot_produce():
    """Test that a mis-shaped level array is reported up front, not as a write error."""
    arr = _RecordingArray((1, 1, 5, 4, 4), (1, 1, 1, 4, 4))
    with pytest.raises(ValueError, match="downsampling"):
        M._LevelStream(arr, 0, 0, 2, "mean", (8, 8, 8), np.dtype(np.uint16))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("dtype", "count", "expected"),
    [
        (np.uint16, 8, np.uint32),
        (np.uint16, 32**3, np.uint32),
        (np.uint16, 64**3, np.uint64),
        (np.int16, 8, np.int32),
        (np.int16, 2**17, np.int64),
        (np.uint32, 64**3, np.uint64),
        (np.uint32, 2**21, np.uint64),  # 2**21 * (2**32 - 1) < 2**53: still exact
        (np.uint32, 2**22, None),  # 2**22 * (2**32 - 1) >= 2**53: float64 sums would round
        (np.uint64, 8, None),
        (np.float32, 8, None),
        (np.bool_, 8, None),
    ],
)
def test_exact_sum_dtype_bounds(dtype, count, expected):
    """Test that the exact-sum dtype holds the largest possible block sum, below 2**53."""
    got = M._exact_sum_dtype(np.dtype(dtype), count)
    assert got == (None if expected is None else np.dtype(expected))


@pytest.mark.unit
def test_plane_reader_reads_a_non_paged_tiff_whole(tmp_path):
    """Test that a TIFF without one page per plane is read whole and sliced, as before."""
    rgb = _image((3, 20, 24), 3, np.uint8)
    path = tmp_path / "planar.tif"
    tifffile.imwrite(path, rgb, photometric="rgb", planarconfig="separate")

    reader = M._TiffPlaneReader(str(path), (3, 20, 24))
    try:
        assert not reader.paged
        assert np.array_equal(reader.read(1, 3), rgb[1:3])
    finally:
        reader.close()


@pytest.mark.unit
def test_plane_reader_reads_page_ranges(tmp_path):
    """Test that a one-page-per-plane TIFF is read by page range."""
    vol = _image((9, 20, 24), 4)
    path = _write(tmp_path / "v.tif", vol)
    reader = M._TiffPlaneReader(path, vol.shape)
    try:
        assert reader.paged
        assert np.array_equal(reader.read(2, 7), vol[2:7])
        assert np.array_equal(reader.read(8, 9), vol[8:9])
    finally:
        reader.close()


@pytest.mark.unit
def test_single_file_conversion_reads_compressed_tiffs_in_slabs(tmp_path, monkeypatch):
    """Test that the single-file route splits a compressed TIFF into z-slab tasks.

    A zstd TIFF cannot be memory-mapped, and the fallback used to be ONE dask
    task returning the whole volume, held until every chunk was stored.
    """
    vol = _image((24, 32, 40), 6)
    path = _write(tmp_path / "v.tif", vol)
    monkeypatch.setattr(M, "_STREAM_SLAB_TARGET_BYTES", 4 * 32 * 40 * 2, raising=False)

    darr, dims = M.tiff_to_dask(path)

    assert dims == ("z", "y", "x")
    assert len(darr.chunks[0]) > 1, f"one task holds the whole volume: chunks {darr.chunks}"
    assert np.array_equal(darr.compute(), vol)


@pytest.mark.unit
@pytest.mark.parametrize("other", [(12, 32, 40), (8, 40, 32), (8, 32, 41)], ids=["more-planes", "transposed", "wider"])
def test_a_source_of_another_shape_fails_instead_of_being_cut_to_fit(tmp_path, other):
    """Test that a file whose shape differs from the first one fails the position.

    The whole-volume assignment raised for a transposed file but zarr silently
    CROPPED a larger one (extra planes or columns dropped, position "completed").
    A page-range reader must neither crop nor reshape a transposed page that
    happens to hold the same number of values: all three must fail.
    """
    src = tmp_path / "src" / "P0"
    _write(src / "a_C0_T0000.tif", _image((8, 32, 40), 0))
    _write(src / "a_C0_T0001.tif", _image(other, 1))

    summary = M.convert_folder(
        input_dir=str(tmp_path / "src"),
        output_dir=str(tmp_path / "out"),
        patterns="*.tif",
        chunk_mode="fixed",
        xy_chunk=16,
        z_chunk=2,
        clevel=1,
        threads=1,
        workers=1,
        pyramid_levels=1,
    )

    assert summary["status"] == "failed", "a mismatched source must fail the position, not be cut to fit"
    assert not (tmp_path / "out" / "P0.zarr").exists(), "a failed position must not be published"


@pytest.mark.unit
def test_deep_chunk_rows_are_written_in_whole_chunk_bands(tmp_path, monkeypatch):
    """Test that a chunk row deeper than a slab is read and written in y-bands of whole chunks.

    (64, 256, 256) chunks on a 2 GB plane make one level-0 chunk row 128 GB, so
    the row is read band by band (tifffile decodes only the strips a band
    touches) and every band covers whole chunks; the pyramid then reads planes.
    """
    vol = _image((24, 96, 40), 8)
    src = tmp_path / "src" / "P0"
    _write(src / "a_C0_T0000.tif", vol)
    monkeypatch.setattr(M, "_STREAM_SLAB_TARGET_BYTES", 1)

    bands: list[tuple[int, int, int, int]] = []
    real_read_rows = M._TiffPlaneReader.read_rows

    def recording_read_rows(self, z0, z1, y0, y1):
        bands.append((z0, z1, y0, y1))
        return real_read_rows(self, z0, z1, y0, y1)

    monkeypatch.setattr(M._TiffPlaneReader, "read_rows", recording_read_rows)
    M.convert_folder(
        input_dir=str(tmp_path / "src"),
        output_dir=str(tmp_path / "out"),
        patterns="*.tif",
        chunk_mode="fixed",
        xy_chunk=32,
        z_chunk=8,
        clevel=1,
        threads=1,
        workers=1,
        pyramid_levels=1,
    )

    assert sorted(bands) == [(z0, z0 + 8, y0, y0 + 32) for z0 in (0, 8, 16) for y0 in (0, 32, 64)]
    out = zarr.open_group(str(tmp_path / "out" / "P0.zarr"), mode="r")
    assert np.array_equal(out["0"][0, 0], vol)
    assert out["1"][0, 0].tobytes() == M.downsample_volume(vol, 2, method="mean").tobytes()
