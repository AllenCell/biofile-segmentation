"""Focused regression tests for Phase 4 / Workstream 4A IO resource-leak fixes.

Covers code-review findings I8, I10, I11, I12, I14, I19, I20, I27, and I31.
All tests are pure-logic (CPU only) and rely on small fakes / monkeypatching
plus tmp_path files rather than real microscope files, following the style of
``tests/test_io_remediation_1c.py`` / ``tests/test_io_remediation_2d.py``.

Each test asserts BOTH that the leak/race is fixed (handle closed, cache
bounded, single reader reused) AND that the returned data is unchanged.
"""

import ast
import builtins
import importlib
import inspect
import struct
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile


def _make_chunk_bytes(data: bytes, name: bytes = b"ImageDataSeq|0!") -> bytes:
    """Build a minimal but structurally valid ND2 chunk (header+name+data)."""
    header = struct.pack("<I", 0x0ABECEDA) + struct.pack("<I", len(name)) + struct.pack("<Q", len(data))
    return header + name + data


# ---------------------------------------------------------------------------
# I8 — the ND2 metadata cache must be guarded by a module lock
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI8Nd2MetadataCacheLock:
    @staticmethod
    def _full_cached_meta() -> dict:
        """Every key the cached `_initialize` branch reads."""
        return {
            "chunkmap": {b"ImageDataSeq|0!": (100, 80)},
            "version": (3, 0),
            "width": 6,
            "height": 5,
            "num_z": 2,
            "num_channels": 1,
            "num_timepoints": 1,
            "num_scenes": 1,
            "dtype": np.dtype(np.uint16),
            "bits_per_component": 16,
            "component_count": 1,
            "sequence_count": 2,
            "channels": ["Ch0"],
            "scene_names": ["Scene_0"],
            "scene_positions": [],
            "estimated_well_ids": [],
            "time_interval_ms": None,
            "voxel_size_x_um": 0.1,
            "voxel_size_y_um": 0.1,
            "voxel_size_z_um": 0.5,
            "loop_order": ["Z"],
            "loop_counts": {"Z": 2},
            "channels_interleaved": False,
            "channel_to_component": [0],
            "channel_stats": [],
        }

    class _RecordingLock:
        def __init__(self):
            self.acquisitions = 0
            self._lock = threading.Lock()

        def __enter__(self):
            self.acquisitions += 1
            self._lock.acquire()
            return self

        def __exit__(self, *args):
            self._lock.release()
            return False

    def test_lock_exists_and_guards_cached_init_and_clear(self, monkeypatch):
        import bfs2.io.remote_file_utils as rfu

        # The lock must exist at module level (mirrors czi_reader._cache_lock).
        assert hasattr(rfu, "_nd2_cache_lock")

        rec = self._RecordingLock()
        monkeypatch.setattr(rfu, "_nd2_cache_lock", rec)

        url = "https://example.com/i8_test.nd2"
        monkeypatch.setitem(rfu._nd2_metadata_cache, url, self._full_cached_meta())

        reader = rfu.RemoteND2Reader(url)
        try:
            # Cached metadata loaded correctly (behavior unchanged)...
            assert reader.num_z == 2
            assert reader.channels == ["Ch0"]
            # ...and the cache read went through the lock.
            assert rec.acquisitions >= 1
        finally:
            reader.close()

        before = rec.acquisitions
        rfu.clear_nd2_metadata_cache(url)
        assert rec.acquisitions == before + 1

    def test_concurrent_cached_init_is_safe(self, monkeypatch):
        import bfs2.io.remote_file_utils as rfu

        url = "https://example.com/i8_threads.nd2"
        monkeypatch.setitem(rfu._nd2_metadata_cache, url, self._full_cached_meta())

        errors: list[Exception] = []

        def _construct():
            try:
                r = rfu.RemoteND2Reader(url)
                assert r.num_z == 2
                r.close()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=_construct) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []


# ---------------------------------------------------------------------------
# I11 — thread-local open() handles must be closed after the executor exits
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI11ThreadLocalHandlesClosed:
    def _make_local_reader(self, path: str, num_z: int = 4):
        from bfs2.io.remote_file_utils import RemoteND2Reader

        reader = object.__new__(RemoteND2Reader)
        reader.url = path
        reader._is_local = True
        reader._file = None
        reader._block_size = 1024
        reader._channels_interleaved = False
        reader.height = 5
        reader.width = 6
        reader.dtype = np.dtype(np.uint16)
        reader.component_count = 1
        reader.num_z = num_z
        reader.num_channels = 2
        reader.num_scenes = 1
        reader.num_timepoints = 1
        reader.channels = ["Ch0", "Ch1"]
        reader.channel_stats = []
        reader._channel_to_component = [0, 1]
        reader._chunkmap = {f"ImageDataSeq|{z}!".encode(): (1000 + z, 80) for z in range(num_z)}
        return reader

    def _patch_io(self, monkeypatch, reader, interleaved=False):
        import bfs2.io.remote_file_utils as rfu

        def _fake_read_chunk(f, offset, known_total):
            # Encode the offset in the first data byte so decode can recover Z.
            return _make_chunk_bytes(bytes([offset % 251]) * 60)

        monkeypatch.setattr(rfu, "_read_chunk_from_handle", _fake_read_chunk)

        if interleaved:

            def _fake_decode(self_, raw_bytes):
                frame = np.zeros((self_.height, self_.width, self_.component_count), dtype=self_.dtype)
                for k in range(self_.component_count):
                    frame[:, :, k] = raw_bytes[0] + k
                return frame

        else:

            def _fake_decode(self_, raw_bytes):
                return np.full((self_.height, self_.width), raw_bytes[0], dtype=self_.dtype)

        monkeypatch.setattr(rfu.RemoteND2Reader, "_decode_frame", _fake_decode, raising=True)

    def _record_opens(self, monkeypatch, target_path: str):
        opened = []
        real_open = builtins.open

        def _rec_open(file, *args, **kwargs):
            fh = real_open(file, *args, **kwargs)
            if str(file) == str(target_path):
                opened.append(fh)
            return fh

        monkeypatch.setattr(builtins, "open", _rec_open)
        return opened

    def test_read_zstack_local_closes_handles_and_data_unchanged(self, tmp_path, monkeypatch):
        nd2_file = tmp_path / "i11.nd2"
        nd2_file.write_bytes(b"\x00" * 64)
        reader = self._make_local_reader(str(nd2_file), num_z=4)
        self._patch_io(monkeypatch, reader)
        opened = self._record_opens(monkeypatch, str(nd2_file))

        out = reader._read_zstack_local(t=0, c=0, s=0, max_workers=4)

        # Data: slice z carries (1000 + z) % 251 (round-tripped via the chunk).
        assert out.shape == (4, 5, 6)
        for z in range(4):
            assert np.all(out[z] == (1000 + z) % 251)

        # Leak: every thread-local handle opened on the file is now closed.
        assert opened, "expected the parallel path to open thread-local handles"
        assert all(fh.closed for fh in opened)

    def test_read_zstack_local_multichannel_closes_handles(self, tmp_path, monkeypatch):
        nd2_file = tmp_path / "i11_mc.nd2"
        nd2_file.write_bytes(b"\x00" * 64)
        reader = self._make_local_reader(str(nd2_file), num_z=3)
        reader._channels_interleaved = True
        reader.component_count = 2
        self._patch_io(monkeypatch, reader, interleaved=True)
        opened = self._record_opens(monkeypatch, str(nd2_file))

        out = reader._read_zstack_local_multichannel(t=0, channels=[0, 1], s=0, max_workers=3)

        for c in (0, 1):
            assert out[c].shape == (3, 5, 6)
            for z in range(3):
                assert np.all(out[c][z] == (1000 + z) % 251 + c)

        assert opened, "expected the parallel path to open thread-local handles"
        assert all(fh.closed for fh in opened)


# ---------------------------------------------------------------------------
# I12 — _initialize must close the fsspec/local parse handle after caching
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI12InitializeClosesParseHandle:
    def test_local_parse_handle_closed_after_init(self, tmp_path, monkeypatch):
        import bfs2.io.remote_file_utils as rfu

        nd2_file = tmp_path / "i12.nd2"
        nd2_file.write_bytes(b"\x00" * 128)
        rfu.clear_nd2_metadata_cache()

        # Stub the nd2 low-level parse so no real ND2 structure is needed.
        import nd2._parse._chunk_decode as chunk_decode

        monkeypatch.setattr(chunk_decode, "get_version", lambda fh: (3, 0))
        monkeypatch.setattr(chunk_decode, "get_chunkmap", lambda fh: {})

        def _fake_parse_metadata(self):
            self._channel_to_component = [0]
            self.channels = ["Ch0"]
            self.num_channels = 1

        monkeypatch.setattr(rfu.RemoteND2Reader, "_parse_metadata", _fake_parse_metadata, raising=True)
        monkeypatch.setattr(rfu.RemoteND2Reader, "_parse_experiment_loops", lambda self: None, raising=True)

        # Record the wrapped raw handle so we can assert it was really closed.
        created = []
        orig_wrapper = rfu._NamedFileWrapper

        class RecordingWrapper(orig_wrapper):
            def __init__(self, file_obj, name):
                super().__init__(file_obj, name)
                created.append(file_obj)

        monkeypatch.setattr(rfu, "_NamedFileWrapper", RecordingWrapper)

        reader = rfu.RemoteND2Reader(str(nd2_file))
        try:
            # The parse-time handle is closed and detached after __init__ ...
            assert reader._file is None
            assert created and created[0].closed

            # ... metadata was still parsed/cached normally ...
            assert str(nd2_file) in rfu._nd2_metadata_cache
            assert reader.channels == ["Ch0"]

            # ... and the lazy-reopen path still works for frame reads.
            reader._ensure_file_open()
            assert reader._file is not None
        finally:
            reader.close()
            rfu.clear_nd2_metadata_cache(str(nd2_file))


# ---------------------------------------------------------------------------
# I10 — CZI parallel reads must reuse pooled readers, capped by cache budget
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI10CziReaderPooling:
    @staticmethod
    def _install_fake_pylibczirw(monkeypatch, num_z=6, height=5, width=6, scene_bboxes=None, num_s=None):
        """Functional fake of ``_pylibCZIrw`` so CZIReader reads end-to-end.

        ``scene_bboxes`` maps a CZI scene index to its ``(x, y, w, h)`` bounding
        box, letting a test model a split acquisition whose scenes do not start
        at 0. ``num_s`` overrides the declared S size independently of those
        boxes, so a test can model a file whose sceneBoundingBoxes are sparser
        than the scene count it declares.
        """
        fake = types.ModuleType("_pylibCZIrw")

        class PixelType:
            Gray8 = "Gray8"
            Gray16 = "Gray16"
            Gray32 = "Gray32"
            Gray32Float = "Gray32Float"

        class RgbFloatColor:
            r = g = b = 0.0

        class IntRect:
            x = y = w = h = 0

        class SubBlockCacheOptions:
            def __init__(self):
                self.cacheType = None
                self.pruneOptions = SimpleNamespace(maxMemoryUsage=0, maxSubBlockCount=0)

        class CacheType:
            Standard = "Standard"

        class DimensionIndex:
            S, C, T, Z = "S", "C", "T", "Z"

        created: list = []

        class czi_reader:
            # libCZI's (stream_class, path, cache) overload — CZIReader names the
            # stream class explicitly so http(s) URLs go through curl.
            def __init__(self, stream_class, path, cache_opts):
                self.path = path
                self.closed = False
                self.calls: list = []
                created.append(self)

            def GetDimensionSize(self, dim):
                s = num_s if num_s is not None else max(1, len(scene_bboxes or {}))
                return {"S": s, "C": 1, "T": 1, "Z": num_z}[dim]

            def GetChannelPixelType(self, idx):
                return PixelType.Gray16

            def GetSubBlockStats(self):
                bbox = IntRect()
                bbox.x, bbox.y, bbox.w, bbox.h = 0, 0, width, height
                scenes = {}
                for scene_idx, (sx, sy, sw, sh) in (scene_bboxes or {}).items():
                    sb = IntRect()
                    sb.x, sb.y, sb.w, sb.h = sx, sy, sw, sh
                    scenes[scene_idx] = sb
                return SimpleNamespace(boundingBoxLayer0Only=bbox, sceneBoundingBoxes=scenes)

            def GetXmlMetadata(self):
                return "<ImageDocument/>"

            def GetSingleChannelScalingTileAccessorData(self, pixel_type, roi, tint, zoom, plane_spec, scene_spec):
                # plane_spec is "C{c} Z{z} T{t}" — fill the frame with z.
                self.calls.append((plane_spec, scene_spec, roi))
                z = int(plane_spec.split()[1][1:])
                return np.full(roi.h * roi.w, z, dtype=np.uint16)

            def close(self):
                self.closed = True

        fake.PixelType = PixelType
        fake.RgbFloatColor = RgbFloatColor
        fake.IntRect = IntRect
        fake.SubBlockCacheOptions = SubBlockCacheOptions
        fake.CacheType = CacheType
        fake.DimensionIndex = DimensionIndex
        fake.czi_reader = czi_reader

        monkeypatch.setitem(sys.modules, "_pylibCZIrw", fake)
        monkeypatch.delitem(sys.modules, "bfs2.io.czi_reader", raising=False)
        mod = importlib.import_module("bfs2.io.czi_reader")
        mod = importlib.reload(mod)
        return mod, created

    def test_parallel_read_reuses_pooled_readers_across_calls(self, monkeypatch):
        mod, created = self._install_fake_pylibczirw(monkeypatch, num_z=6)
        mod.clear_czi_metadata_cache()

        reader = mod.CZIReader("fake.czi")

        # Hold the first call's frames until all four workers are reading at once, so the
        # pool is full before reuse is asserted. With an instant fake read, the scheduler
        # could finish a call on one or two threads and leave a later, busier call to open
        # more: 3 == 2 under CI load.
        all_in = threading.Event()
        inside: set[int] = set()
        inside_lock = threading.Lock()
        read_frame = reader._read_frame

        def _gated_read_frame(*args, **kwargs):
            if threading.current_thread().name.startswith("czi_") and not all_in.is_set():
                with inside_lock:
                    inside.add(threading.get_ident())
                    if len(inside) == 4:
                        all_in.set()
                assert all_in.wait(timeout=10), "the parallel read never had four workers at once"
            return read_frame(*args, **kwargs)

        monkeypatch.setattr(reader, "_read_frame", _gated_read_frame)
        out1 = reader.read_zstack(t=0, c=0, max_workers=4)
        n_after_first = len(created)

        # Data identical to the sequential path.
        seq = reader.read_zstack(t=0, c=0, max_workers=1)
        np.testing.assert_array_equal(out1, seq)
        for z in range(6):
            assert np.all(out1[z] == z)

        # Primary + one reader per worker, and never more...
        assert n_after_first == 1 + 4

        def _rearm_gate() -> None:
            # Ungated, a later call could finish on one reader and pass with a pool that kept only one.
            inside.clear()
            all_in.clear()

        # ...and a second parallel read reuses all four pooled readers (no new readers).
        _rearm_gate()
        out2 = reader.read_zstack(t=0, c=0, max_workers=4)
        np.testing.assert_array_equal(out2, out1)
        assert len(created) == n_after_first

        # Multichannel path shares the same pool.
        _rearm_gate()
        out_mc = reader.read_zstack_multichannel(t=0, channels=[0], max_workers=4)
        np.testing.assert_array_equal(out_mc[0], out1)
        assert len(created) == n_after_first

        reader.close()

    def test_close_closes_all_pooled_readers(self, monkeypatch):
        mod, created = self._install_fake_pylibczirw(monkeypatch, num_z=6)
        mod.clear_czi_metadata_cache()

        reader = mod.CZIReader("fake.czi")
        reader.read_zstack(t=0, c=0, max_workers=4)
        assert not all(r.closed for r in created)

        reader.close()
        assert all(r.closed for r in created)
        assert reader._pool_readers == []

    def test_remote_readers_are_parked_and_reused_across_instances(self, monkeypatch):
        """A remote reopen must not re-open readers — that is the whole cost.

        Opening a reader over curl re-parses the subblock directory (~5.5s on a
        155k-subblock S3 file). Every call site is `with CZIReader(...)`, so
        before this the per-instance pool died each time and a parallel read
        paid that parse once per worker, every time.
        """
        mod, created = self._install_fake_pylibczirw(monkeypatch, num_z=6)
        url = "https://example.com/remote.czi"

        with mod.CZIReader(url) as reader:
            first = reader.read_zstack(t=0, c=0, max_workers=4)
        opened_first = len(created)
        assert opened_first > 1, "expected the parallel read to open worker readers"
        assert not any(r.closed for r in created), "remote readers must be parked, not closed"

        with mod.CZIReader(url) as reader:
            second = reader.read_zstack(t=0, c=0, max_workers=4)
        assert len(created) == opened_first, "second instance must reuse every parked reader"
        np.testing.assert_array_equal(second, first)

        mod.clear_czi_reader_pool()

    def test_local_readers_are_never_parked(self, monkeypatch):
        """Local files stay unpooled: a held handle blocks delete/move on Windows."""
        mod, created = self._install_fake_pylibczirw(monkeypatch, num_z=6)

        with mod.CZIReader("fake.czi") as reader:
            reader.read_zstack(t=0, c=0, max_workers=4)

        assert all(r.closed for r in created), "local readers must be closed on exit"
        assert mod._remote_reader_pool == {}

    def test_remote_pool_size_is_bounded_by_cache_memory_not_worker_count(self, monkeypatch):
        """A small cache must park many readers, so extraction stops re-opening.

        raw_extraction runs extraction_read_workers timepoints at once, each with
        its own CZIReader and nd2_reader_threads Z-threads (~96 readers). Sizing
        the pool by _max_parallel_workers (512 // 64 = 8) left most of those
        re-opened every cycle, re-paying the subblock-directory parse; sizing it
        by memory lets a single-pass workload trade its useless cache for pool
        residency.
        """
        mod, created = self._install_fake_pylibczirw(monkeypatch, num_z=6)
        url = "https://example.com/wide.czi"

        big = mod._REMOTE_POOL_MAX_MB // 64
        small = mod._REMOTE_POOL_MAX_MB // 8
        assert small > big, "a smaller cache must permit strictly more parked readers"

        with mod.CZIReader(url, cache_size_mb=8) as reader:
            reader.read_zstack(t=0, c=0, max_workers=6)
        parked = sum(len(v) for v in mod._remote_reader_pool.values())
        assert parked <= small
        opened = len(created)

        # Every reader came back, so the next cycle opens nothing.
        with mod.CZIReader(url, cache_size_mb=8) as reader:
            reader.read_zstack(t=0, c=0, max_workers=6)
        assert len(created) == opened, "steady-state extraction must not re-open readers"

        mod.clear_czi_reader_pool()

    def test_remote_read_width_defaults_to_the_measured_optimum(self, monkeypatch):
        """Remote defaults to 16 threads; local keeps 8. Measured, not derived.

        On an S3 CZI one z-stack took 6.83s at 8 threads and 4.32s at 16 (98 vs
        154 MB/s). The old cache-budget cap (512 // 64 = 8) held remote reads at
        8 no matter what the link would have rewarded.
        """
        mod, _created = self._install_fake_pylibczirw(monkeypatch, num_z=6)

        remote = mod.CZIReader("https://example.com/r.czi")
        local = mod.CZIReader("fake.czi")
        assert remote._resolve_workers(None) == mod._REMOTE_DEFAULT_WORKERS == 16
        assert local._resolve_workers(None) == 8
        # An explicit request always wins over the default.
        assert remote._resolve_workers(3) == 3
        remote.close()
        local.close()
        mod.clear_czi_reader_pool()

    def test_remote_worker_cap_is_concurrency_not_cache_budget(self, monkeypatch):
        """At the 64 MB default the memory heuristic allowed only 8 workers.

        Remote is latency-bound, so it is capped by the point past which more
        in-flight requests stop paying (16 measured; 32 was no better than 8),
        independent of cache size. Local keeps the memory bound.
        """
        mod, _created = self._install_fake_pylibczirw(monkeypatch, num_z=6)

        remote = mod.CZIReader("https://example.com/r.czi", cache_size_mb=64)
        local = mod.CZIReader("fake.czi", cache_size_mb=64)
        assert remote._max_parallel_workers(16) == 16
        assert local._max_parallel_workers(16) == 8  # 512 // 64
        # Neither exceeds its ceiling when asked for more.
        assert remote._max_parallel_workers(64) == mod._REMOTE_MAX_PARALLEL_WORKERS
        assert local._max_parallel_workers(64) == 8
        remote.close()
        local.close()
        mod.clear_czi_reader_pool()

    def test_remote_pool_evicts_the_oldest_key(self, monkeypatch):
        """Presigned URLs mint a new key each time they are re-signed, so bound it."""
        mod, _created = self._install_fake_pylibczirw(monkeypatch, num_z=6)

        for i in range(mod._REMOTE_POOL_MAX_KEYS + 2):
            with mod.CZIReader(f"https://example.com/f{i}.czi") as reader:
                reader.read_zstack(t=0, c=0, max_workers=2)

        assert len(mod._remote_reader_pool) == mod._REMOTE_POOL_MAX_KEYS
        # The oldest keys went first, so the most recent ones survive.
        newest = f"https://example.com/f{mod._REMOTE_POOL_MAX_KEYS + 1}.czi"
        assert any(key[0] == newest for key in mod._remote_reader_pool)
        # Pin the ordering the docstring claims: evicting the newest, or a middle
        # key, would satisfy the count and the newest-key check above.
        for evicted in ("https://example.com/f0.czi", "https://example.com/f1.czi"):
            assert not any(key[0] == evicted for key in mod._remote_reader_pool), evicted

        mod.clear_czi_reader_pool()

    def test_clear_czi_reader_pool_closes_parked_readers(self, monkeypatch):
        """The pool must be releasable — otherwise it is just a handle leak."""
        mod, created = self._install_fake_pylibczirw(monkeypatch, num_z=6)

        with mod.CZIReader("https://example.com/remote.czi") as reader:
            reader.read_zstack(t=0, c=0, max_workers=4)
        assert not any(r.closed for r in created)

        mod.clear_czi_reader_pool()
        assert mod._remote_reader_pool == {}
        assert all(r.closed for r in created)

    def test_workers_capped_by_cache_budget(self, monkeypatch):
        mod, _created = self._install_fake_pylibczirw(monkeypatch, num_z=6)
        mod.clear_czi_metadata_cache()

        # Default 64 MB cache: budget 512 MB allows the default 8 workers.
        reader64 = mod.CZIReader("fake.czi", cache_size_mb=64)
        assert reader64._max_parallel_workers(8) == 8
        reader64.close()

        # 256 MB cache per reader: only 2 fit in the 512 MB budget.
        reader256 = mod.CZIReader("fake.czi", cache_size_mb=256)
        assert reader256._max_parallel_workers(8) == 2
        # Reads still return correct data with the capped worker count.
        out = reader256.read_zstack(t=0, c=0, max_workers=8)
        for z in range(6):
            assert np.all(out[z] == z)
        reader256.close()

        # Oversized cache never drops below 1 worker.
        reader_big = mod.CZIReader("fake.czi", cache_size_mb=4096)
        assert reader_big._max_parallel_workers(8) == 1
        reader_big.close()

    def test_logical_scene_maps_to_non_zero_based_czi_scene_index(self, monkeypatch):
        # Split acquisitions can start at S=65 — a logical scene must resolve to
        # the file's real scene index and that scene's own bounding box.
        mod, created = self._install_fake_pylibczirw(
            monkeypatch, num_z=2, scene_bboxes={65: (7, 3, 4, 2), 66: (20, 3, 5, 2)}
        )
        mod.clear_czi_metadata_cache()

        reader = mod.CZIReader("split.czi")
        assert reader.scene_indices == [65, 66]
        assert reader.num_scenes == 2
        assert reader.scene_shape(1) == (2, 5)

        frame = reader.read_frame(t=0, c=0, z=1, s=1)
        assert frame.shape == (2, 5)
        plane_spec, scene_spec, roi = created[0].calls[-1]
        assert plane_spec == "C0 Z1 T0"
        assert scene_spec == "66"
        assert (roi.x, roi.y, roi.w, roi.h) == (20, 3, 5, 2)

        assert reader.get_xml_metadata() == "<ImageDocument/>"
        reader.close()

    def test_single_scene_file_keeps_zero_based_indexing(self, monkeypatch):
        mod, created = self._install_fake_pylibczirw(monkeypatch, num_z=2, height=5, width=6)
        mod.clear_czi_metadata_cache()

        reader = mod.CZIReader("single.czi")
        assert reader.scene_indices == [0]
        assert reader.scene_shape() == (5, 6)

        reader.read_frame(t=3, c=1, z=0)
        plane_spec, scene_spec, _roi = created[0].calls[-1]
        assert plane_spec == "C1 Z0 T3"
        assert scene_spec == ""  # single-scene files omit the scene spec
        reader.close()

    def test_sparse_scene_bboxes_do_not_shrink_the_declared_scene_count(self, monkeypatch):
        # sceneBoundingBoxes only covers scenes that actually have subblocks, so
        # it can be sparser than the declared S size. Deriving num_scenes from it
        # would hide declared scenes from callers entirely.
        mod, _created = self._install_fake_pylibczirw(monkeypatch, num_z=2, scene_bboxes={0: (0, 0, 4, 2)}, num_s=3)
        mod.clear_czi_metadata_cache()

        reader = mod.CZIReader("sparse.czi")
        assert reader.num_scenes == 3
        # Counts disagree, so indexing stays 0-based and every declared scene
        # remains addressable rather than collapsing to the single boxed one.
        assert reader.scene_indices == [0, 1, 2]
        reader.close()

    def test_out_of_range_scene_passes_through_untranslated(self, monkeypatch):
        # A caller asking for a scene the file doesn't have gets its index passed
        # through to libCZI, which reports the error, rather than an IndexError here.
        mod, _created = self._install_fake_pylibczirw(monkeypatch, num_z=2, scene_bboxes={65: (7, 3, 4, 2)})
        mod.clear_czi_metadata_cache()

        reader = mod.CZIReader("oob.czi")
        assert reader._czi_scene(0) == 65
        assert reader._czi_scene(9) == 9
        reader.close()


# ---------------------------------------------------------------------------
# I14 — filelist crop preview must reuse one reader per file and close it
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI14CropPreviewReaderReuse:
    @staticmethod
    def _install_fake_czi_reader(monkeypatch):
        fake = types.ModuleType("bfs2.io.czi_reader")
        instances: list = []

        class CZIReader:
            def __init__(self, path):
                self.path = path
                self.closed = False
                instances.append(self)

            def read_zstack(self, t, c, s=0, max_workers=8, crop=None):
                return np.full((5, 4, 4), s, dtype=np.uint16)

            def close(self):
                self.closed = True

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                self.close()

        fake.CZIReader = CZIReader
        monkeypatch.setitem(sys.modules, "bfs2.io.czi_reader", fake)
        return instances

    def test_czi_reader_reused_across_scenes_and_closed(self, tmp_path, monkeypatch):
        import bfs2.io.filelist_generator as fg

        instances = self._install_fake_czi_reader(monkeypatch)
        czi_path = tmp_path / "i14.czi"
        czi_path.write_bytes(b"\x00" * 32)

        cache: dict = {}
        out0 = fg._load_zstack_for_scene(str(czi_path), 0, timepoint=0, channel=0, cache=cache)
        out1 = fg._load_zstack_for_scene(str(czi_path), 1, timepoint=0, channel=0, cache=cache)

        # Data unchanged: (Z, Y, X) stacks per scene.
        assert out0.shape == (5, 4, 4) and np.all(out0 == 0)
        assert out1.shape == (5, 4, 4) and np.all(out1 == 1)

        # One reader for both scenes, closed by the cache teardown.
        assert len(instances) == 1
        assert not instances[0].closed

        fg._close_scene_loader_cache(cache)
        assert instances[0].closed
        assert cache == {}

    def test_czi_without_cache_closes_reader_immediately(self, tmp_path, monkeypatch):
        import bfs2.io.filelist_generator as fg

        instances = self._install_fake_czi_reader(monkeypatch)
        czi_path = tmp_path / "i14_nocache.czi"
        czi_path.write_bytes(b"\x00" * 32)

        out = fg._load_zstack_for_scene(str(czi_path), 2, timepoint=0, channel=0)

        assert out.shape == (5, 4, 4) and np.all(out == 2)
        # Uncached reads close the reader as soon as the stack is returned.
        assert len(instances) == 1
        assert instances[0].closed

    def test_nd2_reader_reused_across_scenes_and_closed(self, tmp_path, monkeypatch):
        import bfs2.io.filelist_generator as fg
        import bfs2.io.remote_file_utils as rfu

        init_count = [0]

        class FakeReader:
            def __init__(self, path):
                init_count[0] += 1
                self.closed = False

            def read_zstack(self, t, c, s):
                return np.full((2, 3, 3), s, dtype=np.uint16)

            def close(self):
                self.closed = True

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        monkeypatch.setattr(rfu, "RemoteND2Reader", FakeReader)

        nd2_path = tmp_path / "i14.nd2"
        nd2_path.write_bytes(b"\x00" * 32)

        cache: dict = {}
        out0 = fg._load_zstack_for_scene(str(nd2_path), 0, timepoint=0, channel=0, cache=cache)
        out1 = fg._load_zstack_for_scene(str(nd2_path), 1, timepoint=0, channel=0, cache=cache)

        assert np.all(out0 == 0) and np.all(out1 == 1)
        assert init_count[0] == 1  # one reader for both scenes

        reader = cache["nd2_reader"]
        fg._close_scene_loader_cache(cache)
        assert reader.closed

    def test_expand_single_file_shares_one_cache_and_closes_it(self, tmp_path, monkeypatch):
        import bfs2.io.filelist_generator as fg
        from bfs2.config.parameter_schema import CropParameters

        nd2_path = tmp_path / "i14_expand.nd2"
        nd2_path.write_bytes(b"\x00" * 32)

        meta = SimpleNamespace(n_scenes=3, scene_names=["S0", "S1", "S2"])
        monkeypatch.setattr(fg, "extract_metadata", lambda p, tiff_layout=None: meta)

        seen_caches: list = []

        def _fake_load(file_path, scene_idx, *, timepoint, channel, tiff_layout=None, cache=None):
            seen_caches.append(cache)
            return np.zeros((2, 4, 4), dtype=np.uint16)

        monkeypatch.setattr(fg, "_load_zstack_for_scene", _fake_load)
        monkeypatch.setattr(fg, "_compute_crop_for_scene", lambda vol, cp: (0, 2, 0, 4, 0, 4))

        closed: list = []
        orig_close = fg._close_scene_loader_cache
        monkeypatch.setattr(fg, "_close_scene_loader_cache", lambda c: (closed.append(c), orig_close(c)))

        rows, errors = fg._expand_single_file(
            fg.FilelistInputRow(path=str(nd2_path)),
            selected=None,
            crop_params=CropParameters(crop_enabled=True),
            cli_br_path=None,
            cli_tp_start=None,
            cli_tp_end=None,
            cli_channels="all",
        )

        assert errors == []
        assert len(rows) == 3
        assert [r["crop_z_min"] for r in rows] == [0, 0, 0]
        # All scenes shared ONE cache dict, and it was closed exactly once.
        assert len(seen_caches) == 3
        assert all(c is seen_caches[0] for c in seen_caches)
        assert seen_caches[0] is not None
        assert closed == [seen_caches[0]]


# ---------------------------------------------------------------------------
# I19 — is_zarr_directory: immediate root markers only, cached per path
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI19ZarrDirectoryCheck:
    @pytest.fixture(autouse=True)
    def _fresh_cache(self):
        from bfs2.io.metadata_extractor import clear_zarr_directory_cache

        clear_zarr_directory_cache()
        yield
        clear_zarr_directory_cache()

    def test_valid_stores_detected_via_root_markers(self, tmp_path):
        from bfs2.io.metadata_extractor import is_zarr_directory

        # OME-Zarr group root: .zgroup/.zattrs at root, .zarray one level down.
        store = tmp_path / "img.zarr"
        (store / "0").mkdir(parents=True)
        (store / ".zgroup").write_text("{}")
        (store / ".zattrs").write_text("{}")
        (store / "0" / ".zarray").write_text("{}")
        assert is_zarr_directory(str(store)) is True

        # Resolution level / bare array store: .zarray at root.
        assert is_zarr_directory(str(store / "0")) is True

        # Plain directory of TIFFs is not a zarr.
        plain = tmp_path / "tiffs"
        plain.mkdir()
        (plain / "a.tif").write_bytes(b"x")
        assert is_zarr_directory(str(plain)) is False

        # Missing path is not a zarr.
        assert is_zarr_directory(str(tmp_path / "nope")) is False

    def test_v3_store_detected_via_zarr_json(self, tmp_path):
        """Zarr v3 (OME-Zarr 0.5+) uses a single root zarr.json, not .zgroup."""
        from bfs2.io.metadata_extractor import is_zarr_directory

        store = tmp_path / "v3.zarr"
        store.mkdir()
        (store / "zarr.json").write_text("{}")
        assert is_zarr_directory(str(store)) is True

    def test_no_recursive_walk_for_unmarked_roots(self, tmp_path):
        """A deep nested .zarray without root markers is no longer scanned for."""
        from bfs2.io.metadata_extractor import is_zarr_directory

        root = tmp_path / "container"
        deep = root / "a" / "b" / "c"
        deep.mkdir(parents=True)
        (deep / ".zarray").write_text("{}")
        # Valid stores carry root markers; an unmarked container is not a store.
        assert is_zarr_directory(str(root)) is False

    def test_positive_result_cached_and_clearable(self, tmp_path):
        from bfs2.io.metadata_extractor import clear_zarr_directory_cache, is_zarr_directory

        store = tmp_path / "cached.zarr"
        store.mkdir()
        (store / ".zgroup").write_text("{}")
        assert is_zarr_directory(str(store)) is True

        # Remove the marker: the cached positive result is still served...
        (store / ".zgroup").unlink()
        assert is_zarr_directory(str(store)) is True

        # ...until the cache is cleared.
        clear_zarr_directory_cache()
        assert is_zarr_directory(str(store)) is False

    def test_negative_result_not_cached(self, tmp_path):
        """A store created after a failed check must still be detected."""
        from bfs2.io.metadata_extractor import is_zarr_directory

        store = tmp_path / "late.zarr"
        store.mkdir()
        assert is_zarr_directory(str(store)) is False

        (store / ".zgroup").write_text("{}")
        assert is_zarr_directory(str(store)) is True


# ---------------------------------------------------------------------------
# I20 — load_zstack_from_tiff_folder must reuse a caller-supplied scan df
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI20TiffFolderScanReuse:
    @staticmethod
    def _make_tiff_folder(tmp_path: Path) -> tuple[Path, dict[int, np.ndarray]]:
        folder = tmp_path / "stack_folder"
        folder.mkdir()
        rng = np.random.default_rng(7)
        volumes = {}
        for t in (0, 1):
            vol = rng.integers(0, 1000, size=(3, 4, 5), endpoint=False).astype(np.uint16)
            tifffile.imwrite(folder / f"T{t}_C0.tif", vol)
            volumes[t] = vol
        return folder, volumes

    def test_passed_df_skips_rescan_and_data_identical(self, tmp_path, monkeypatch):
        import bfs2.io.tiff_folder as tf

        folder, volumes = self._make_tiff_folder(tmp_path)
        layout = tf.TiffFolderLayout()
        df = tf.scan_tiff_folder(folder, layout)

        scan_calls = [0]
        orig_scan = tf.scan_tiff_folder

        def _counting_scan(path, lay):
            scan_calls[0] += 1
            return orig_scan(path, lay)

        monkeypatch.setattr(tf, "scan_tiff_folder", _counting_scan)

        # With a cached df: no re-scan, identical data.
        out_cached = tf.load_zstack_from_tiff_folder(folder, scene_idx=0, t=1, c=0, layout=layout, df=df)
        assert scan_calls[0] == 0
        np.testing.assert_array_equal(out_cached, volumes[1])

        # Default behavior (df=None) unchanged: scans once, same data.
        out_default = tf.load_zstack_from_tiff_folder(folder, scene_idx=0, t=1, c=0, layout=layout)
        assert scan_calls[0] == 1
        np.testing.assert_array_equal(out_default, out_cached)

    def test_filelist_loader_cache_scans_folder_once(self, tmp_path, monkeypatch):
        import bfs2.io.filelist_generator as fg
        import bfs2.io.tiff_folder as tf

        folder, volumes = self._make_tiff_folder(tmp_path)

        scan_calls = [0]
        orig_scan = tf.scan_tiff_folder

        def _counting_scan(path, lay):
            scan_calls[0] += 1
            return orig_scan(path, lay)

        monkeypatch.setattr(tf, "scan_tiff_folder", _counting_scan)

        cache: dict = {}
        out_t0 = fg._load_zstack_for_scene(str(folder), 0, timepoint=0, channel=0, cache=cache)
        out_t1 = fg._load_zstack_for_scene(str(folder), 0, timepoint=1, channel=0, cache=cache)

        # The folder was globbed/parsed exactly once for both loads.
        assert scan_calls[0] == 1
        np.testing.assert_array_equal(out_t0, volumes[0])
        np.testing.assert_array_equal(out_t1, volumes[1])
        fg._close_scene_loader_cache(cache)


# ---------------------------------------------------------------------------
# I27 — _PrefetchCache must be bounded by bytes, tied to available RAM
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI27PrefetchCacheByteBound:
    def test_ahead_capped_by_explicit_byte_budget(self):
        from bfs2.postprocessing.omezarr_converter import _PrefetchCache

        shape = (4, 16, 16)
        volume_bytes = int(np.prod(shape)) * np.dtype(np.uint16).itemsize
        cache = _PrefetchCache(
            paths=[f"p{i}.tif" for i in range(10)],
            shape=shape,
            dtype=np.dtype(np.uint16),
            ahead=8,
            max_bytes=3 * volume_bytes,
        )
        # 8 requested, but only 3 volumes fit in the byte budget.
        assert cache._ahead == 3
        assert cache._max_bytes == 3 * volume_bytes

    def test_default_budget_tied_to_available_ram(self, monkeypatch):
        import bfs2.postprocessing.omezarr_converter as oc

        budget = oc._prefetch_byte_budget()
        assert budget > 0

        shape = (4, 16, 16)
        volume_bytes = int(np.prod(shape)) * np.dtype(np.uint16).itemsize
        # Pretend the host only has room for 2 volumes.
        monkeypatch.setattr(oc, "_prefetch_byte_budget", lambda: 2 * volume_bytes)
        cache = oc._PrefetchCache(
            paths=[f"p{i}.tif" for i in range(10)],
            shape=shape,
            dtype=np.dtype(np.uint16),
            ahead=8,
        )
        assert cache._ahead == 2

        # A tiny budget still allows at least one volume in flight.
        monkeypatch.setattr(oc, "_prefetch_byte_budget", lambda: 1)
        cache_min = oc._PrefetchCache(
            paths=["p0.tif"],
            shape=shape,
            dtype=np.dtype(np.uint16),
            ahead=4,
        )
        assert cache_min._ahead == 1

    def test_data_identical_and_submissions_bounded(self, tmp_path):
        from bfs2.postprocessing.omezarr_converter import _PrefetchCache

        rng = np.random.default_rng(11)
        shape = (3, 8, 8)
        paths = []
        expected = {}
        for i in range(6):
            vol = rng.integers(0, 1000, size=shape, endpoint=False).astype(np.uint16)
            p = tmp_path / f"vol_{i}.tif"
            tifffile.imwrite(p, vol)
            paths.append(str(p))
            expected[str(p)] = vol

        volume_bytes = int(np.prod(shape)) * np.dtype(np.uint16).itemsize
        cache = _PrefetchCache(
            paths=paths,
            shape=shape,
            dtype=np.dtype(np.uint16),
            ahead=6,
            io_workers=2,
            max_bytes=2 * volume_bytes,
        )
        try:
            cache.start()
            # Initial read-ahead respects the byte-capped ahead (2), not 6.
            assert len(cache._submitted) == 2

            for p in paths:
                out = cache.get(p)
                # Returned data is byte-identical to the file contents.
                np.testing.assert_array_equal(out, expected[p])
                # Unconsumed cache never exceeds the byte budget.
                with cache._lock:
                    cached_bytes = sum(a.nbytes for a in cache._cache.values())
                assert cached_bytes <= cache._max_bytes
        finally:
            cache.shutdown()
        assert cache._cache == {}


# ---------------------------------------------------------------------------
# I31 — _extract_channel_names must log via the module logger, not print()
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI31ChannelNamesLogging:
    def test_no_print_calls_remain_in_function(self):
        import bfs2.io.metadata_extractor as me

        source = inspect.getsource(me._extract_channel_names)
        tree = ast.parse(source)
        print_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print"
        ]
        assert print_calls == [], "print() calls must be replaced by logger.debug (I31)"

    def test_names_extracted_with_quiet_stdout(self, capsys, caplog):
        import logging

        from bfs2.io.metadata_extractor import _extract_channel_names

        bio = SimpleNamespace(channel_names=["DAPI", "GFP"], ome_metadata=None)

        with caplog.at_level(logging.DEBUG, logger="bfs2.io.metadata_extractor"):
            result = _extract_channel_names(bio, 2)

        # Behavior unchanged: real names returned.
        assert result == ["DAPI", "GFP"]
        # stdout stays quiet; diagnostics go through the module logger.
        assert capsys.readouterr().out == ""
        assert any("_extract_channel_names" in rec.message for rec in caplog.records)

    def test_dict_channel_names_and_fallback_unchanged(self, capsys):
        from bfs2.io.metadata_extractor import _extract_channel_names

        bio_dict = SimpleNamespace(channel_names={1: "Red", 0: "Blue"}, ome_metadata=None)
        assert _extract_channel_names(bio_dict, 2) == ["Blue", "Red"]

        class _Boom:
            @property
            def channel_names(self):
                raise RuntimeError("reader exploded")

        assert _extract_channel_names(_Boom(), 3) == ["Channel_0", "Channel_1", "Channel_2"]
        assert capsys.readouterr().out == ""
