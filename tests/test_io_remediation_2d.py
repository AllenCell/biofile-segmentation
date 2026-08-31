"""Focused regression tests for Phase 2 / Workstream 2D IO remote-read fixes.

Covers code-review findings I1, I2, I3, and I15. Real S3/ND2 servers are not
available here, so these tests use small fakes / monkeypatching to assert the
*call structure* of the remote read paths (fsspec routing, exact byte ranges,
single-pass multichannel, scene applied) rather than touching real files.
"""

import struct
from unittest.mock import MagicMock

import numpy as np
import pytest


def _make_chunk_bytes(name: bytes = b"ImageDataSeq|0!", data: bytes = b"\x00" * 32) -> bytes:
    """Build a minimal but structurally valid ND2 chunk (header+name+data)."""
    header = struct.pack("<I", 0x0ABECEDA) + struct.pack("<I", len(name)) + struct.pack("<Q", len(data))
    return header + name + data


# ---------------------------------------------------------------------------
# I1 — remote byte-range reads must route s3:// through fsspec, not requests
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI1FsspecByteRange:
    def test_http_uses_pooled_session_range_request(self, monkeypatch):
        import bfs2.io.remote_file_utils as rfu

        captured = {}

        class _Raw:
            def read(self, decode_content=False):
                captured["decode_content"] = decode_content
                return b"abcdef"

        class _Resp:
            status_code = 206
            raw = _Raw()

            def raise_for_status(self):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class _Session:
            def get(self, url, headers=None, timeout=None, stream=False):
                captured["url"] = url
                captured["headers"] = headers
                captured["stream"] = stream
                return _Resp()

        monkeypatch.setattr(rfu, "_get_http_session", lambda url: _Session())

        out = rfu._fetch_byte_range("https://example.com/x.nd2", 100, 6)
        assert out == b"abcdef"
        # Exact, inclusive HTTP Range header for [100, 106).
        assert captured["headers"]["Range"] == "bytes=100-105"
        # The body is read in ONE pass (stream=True + raw.read) rather than via
        # resp.content, which materialises it in 10 KB chunks and joins them —
        # measured 2.3x slower at the 8-30 MB ranges this reader issues.
        assert captured["stream"] is True
        assert captured["decode_content"] is True

    def test_s3_routes_through_fsspec_not_requests(self, monkeypatch):
        import bfs2.io.remote_file_utils as rfu

        # A raw requests.get cannot sign s3:// — if the code reaches it, fail.
        def _boom_session(url):
            raise AssertionError("HTTP session must not be used for s3:// (I1)")

        monkeypatch.setattr(rfu, "_get_http_session", _boom_session)

        calls = {}

        class _FS:
            def cat_file(self, path, start=None, end=None):
                calls["path"] = path
                calls["start"] = start
                calls["end"] = end
                return b"S3BYTES!"

        fake_fsspec = MagicMock()
        fake_fsspec.core.url_to_fs.return_value = (_FS(), "bucket/key.nd2")
        monkeypatch.setitem(__import__("sys").modules, "fsspec", fake_fsspec)
        monkeypatch.setattr(rfu, "_s3_storage_options", lambda: {"anon": True})

        out = rfu._fetch_byte_range("s3://bucket/key.nd2", 10, 8)
        assert out == b"S3BYTES!"
        # fsspec cat_file uses [start, end) with end = offset + size.
        assert calls["start"] == 10
        assert calls["end"] == 18
        # s3 storage options were forwarded to url_to_fs.
        _, kwargs = fake_fsspec.core.url_to_fs.call_args
        assert kwargs == {"anon": True}


# ---------------------------------------------------------------------------
# I2 — two-step header-then-exact chunk read (no over/under reading)
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI2ExactChunkRead:
    def test_known_total_reads_exact_single_range(self, monkeypatch):
        import bfs2.io.remote_file_utils as rfu

        name = b"ImageDataSeq|0!"
        data = b"\x00" * 32
        full = _make_chunk_bytes(name, data)  # 16 + name + data
        ranges = []

        def _fake_range(url, offset, size):
            ranges.append((offset, size))
            return full[:size]

        monkeypatch.setattr(rfu, "_fetch_byte_range", _fake_range)

        out = rfu._fetch_chunk_remote("s3://b/k.nd2", offset=500, known_total=len(full))
        # known_total covers the whole chunk -> single read, no top-up.
        assert ranges == [(500, len(full))]
        assert out == full

    def test_known_total_short_tops_up_with_tail_only(self, monkeypatch):
        """Regression: chunkmap size under-reports name+data -> top up the shortfall.

        Mirrors the real-world ND2 where the cached chunkmap ``size`` was 4072
        bytes short of the header's ``name_len + data_len``, truncating the frame
        ("Frame data too small"). The helper must top up to the header length.

        The top-up fetches only the MISSING TAIL, not the whole range again. Every
        Z-slice hits this path on such a file, so re-fetching the full range meant
        two complete transfers per slice — measured 8.0x the returned bytes on the
        wire, halved to 4.0x (the interleaved-format floor) by the tail-only read.
        """
        import bfs2.io.remote_file_utils as rfu

        name = b"ImageDataSeq|7!"
        data = b"\xcd" * 200
        full = _make_chunk_bytes(name, data)
        short_total = len(full) - 64  # chunkmap under-reports by 64 bytes
        ranges = []

        def _fake_range(url, offset, size):
            ranges.append((offset, size))
            # Honour the offset: a tail top-up that returned the range's head would
            # assemble corrupt bytes, and this test has to be able to see that.
            return full[offset : offset + size]

        monkeypatch.setattr(rfu, "_fetch_byte_range", _fake_range)

        out = rfu._fetch_chunk_remote("s3://b/k.nd2", offset=0, known_total=short_total)
        # The short read, then ONLY the 64-byte shortfall — same request count as a
        # full re-fetch, but the second request is a few bytes instead of the range.
        assert ranges == [(0, short_total), (short_total, 64)]
        assert out == full  # and the assembled chunk is still byte-exact

    def test_known_total_oversized_is_harmless(self, monkeypatch):
        """chunkmap size larger than the real chunk -> single read, no top-up."""
        import bfs2.io.remote_file_utils as rfu

        name = b"ImageDataSeq|0!"
        data = b"\x11" * 48
        full = _make_chunk_bytes(name, data)
        ranges = []

        def _fake_range(url, offset, size):
            ranges.append((offset, size))
            # Server returns only what exists even if asked for more.
            return full[:size]

        monkeypatch.setattr(rfu, "_fetch_byte_range", _fake_range)

        out = rfu._fetch_chunk_remote("s3://b/k.nd2", offset=0, known_total=len(full) + 4096)
        assert ranges == [(0, len(full) + 4096)]
        # Read already covers the authoritative length -> no second fetch.
        assert out == full

    def test_unknown_total_reads_header_then_exact(self, monkeypatch):
        import bfs2.io.remote_file_utils as rfu

        name = b"ImageDataSeq|3!"
        data = b"\xab" * 64
        full = _make_chunk_bytes(name, data)
        ranges = []

        def _fake_range(url, offset, size):
            ranges.append((offset, size))
            return full[:size] if offset == 0 else full[offset : offset + size]

        monkeypatch.setattr(rfu, "_fetch_byte_range", _fake_range)

        out = rfu._fetch_chunk_remote("s3://b/k.nd2", offset=0, known_total=None)
        # First read the 16-byte header, then exactly 16 + name + data.
        assert ranges[0] == (0, 16)
        assert ranges[1] == (0, 16 + len(name) + len(data))
        assert out == full

    def test_invalid_signature_raises(self, monkeypatch):
        import bfs2.io.remote_file_utils as rfu

        bad = struct.pack("<I", 0xDEADBEEF) + b"\x00" * 12

        monkeypatch.setattr(rfu, "_fetch_byte_range", lambda url, o, s: bad[:s])
        with pytest.raises(ValueError, match="Invalid ND2 signature"):
            rfu._fetch_chunk_remote("s3://b/k.nd2", offset=0, known_total=None)

    def test_local_handle_short_known_total_tops_up(self):
        """Local/UNC path: short chunkmap size must top up from the file handle.

        This is the exact path in the reported traceback (_read_zstack_local ->
        read_and_decode_chunk -> _read_chunk_from_handle) where a 4072-byte-short
        chunkmap size truncated the frame.
        """
        import io

        import bfs2.io.remote_file_utils as rfu

        name = b"ImageDataSeq|5!"
        data = b"\x7e" * 256
        full = _make_chunk_bytes(name, data)
        # Place the chunk at a non-zero offset to exercise the seek.
        f = io.BytesIO(b"\x99" * 10 + full)
        short_total = len(full) - 4072 if len(full) > 4072 else len(full) - 16

        out = rfu._read_chunk_from_handle(f, offset=10, known_total=short_total)
        assert out == full

    def test_local_handle_invalid_signature_raises(self):
        import io

        import bfs2.io.remote_file_utils as rfu

        bad = struct.pack("<I", 0xDEADBEEF) + b"\x00" * 12 + b"payload"
        f = io.BytesIO(bad)
        with pytest.raises(ValueError, match="Invalid ND2 signature"):
            rfu._read_chunk_from_handle(f, offset=0, known_total=16)


# ---------------------------------------------------------------------------
# I3 — remote interleaved multichannel must read each frame ONCE
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI3RemoteSinglePassMultichannel:
    def _make_reader(self, num_z=4, num_channels=3):
        from bfs2.io.remote_file_utils import RemoteND2Reader

        reader = object.__new__(RemoteND2Reader)
        reader.url = "s3://bucket/file.nd2"
        reader._is_local = False
        reader._channels_interleaved = True
        reader.height = 5
        reader.width = 6
        reader.dtype = np.dtype(np.uint16)
        reader.component_count = num_channels
        reader.num_z = num_z
        reader.num_channels = num_channels
        reader.num_scenes = 1
        reader.num_timepoints = 1
        reader.channels = [f"Ch{i}" for i in range(num_channels)]
        reader._channel_to_component = list(range(num_channels))
        # chunkmap: one frame per z (interleaved -> channel ignored in index)
        reader._chunkmap = {f"ImageDataSeq|{z}!".encode(): (1000 + z, 80) for z in range(num_z)}
        return reader

    def test_single_pass_fetches_each_frame_once(self, monkeypatch):
        import bfs2.io.remote_file_utils as rfu

        reader = self._make_reader(num_z=4, num_channels=3)
        channels = [0, 1, 2]

        fetch_calls = []

        def _fake_fetch(url, offset, known_total):
            fetch_calls.append(offset)
            return _make_chunk_bytes()

        monkeypatch.setattr(rfu, "_fetch_chunk_remote", _fake_fetch)

        # Decode returns an (H, W, C) frame where component k is filled with k,
        # so we can verify each channel is extracted from the right component.
        def _fake_decode(self_, raw_bytes):
            frame = np.zeros((reader.height, reader.width, reader.component_count), dtype=reader.dtype)
            for k in range(reader.component_count):
                frame[:, :, k] = k
            return frame

        monkeypatch.setattr(rfu.RemoteND2Reader, "_decode_frame", _fake_decode, raising=True)

        out = reader.read_zstack_multichannel(t=0, channels=channels, s=0, max_workers=2)

        # Single pass: exactly num_z fetches total (NOT num_z * num_channels).
        assert len(fetch_calls) == reader.num_z
        assert sorted(fetch_calls) == [1000 + z for z in range(reader.num_z)]

        # Each channel array has the right shape and the right component values.
        for c in channels:
            assert out[c].shape == (reader.num_z, reader.height, reader.width)
            assert np.all(out[c] == c)

    def test_dispatch_falls_back_for_single_channel(self, monkeypatch):
        reader = self._make_reader(num_z=2, num_channels=3)

        called = {"multi": False}

        def _boom_multi(*a, **k):
            called["multi"] = True
            raise AssertionError("should not use multichannel path for 1 channel")

        monkeypatch.setattr(reader, "_read_zstack_remote_multichannel", _boom_multi)
        monkeypatch.setattr(reader, "read_zstack", lambda *a, **k: np.zeros((2, 5, 6), dtype=reader.dtype))

        out = reader.read_zstack_multichannel(t=0, channels=[1], s=0)
        assert list(out.keys()) == [1]
        assert called["multi"] is False


# ---------------------------------------------------------------------------
# I15 — scene selection must be applied to extracted metadata
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI15SceneApplied:
    def test_apply_scene_calls_set_scene(self):
        from bfs2.io.metadata_extractor import _apply_scene

        bio = MagicMock()
        bio.scenes = ["s0", "s1", "s2"]
        _apply_scene(bio, 2)
        bio.set_scene.assert_called_once_with(2)

    def test_apply_scene_out_of_range_raises(self):
        from bfs2.io.metadata_extractor import _apply_scene

        bio = MagicMock()
        bio.scenes = ["s0", "s1"]
        with pytest.raises(ValueError, match="out of range"):
            _apply_scene(bio, 5)
        bio.set_scene.assert_not_called()

    class _FakeReader:
        def __init__(self):
            self.width = 64
            self.height = 64
            self.num_z = 3
            self.num_channels = 2
            self.num_timepoints = 4
            self.num_scenes = 3
            self.channels = ["DAPI", "GFP"]
            self.scene_names = ["A1", "B2", "C3"]
            self.scene_positions = [(0.0, 0.0), (10.0, 10.0), (20.0, 20.0)]
            self.estimated_well_ids = ["A1", "B2", "C3"]
            self.time_interval_ms = 100.0
            self.voxel_size_x_um = 0.1
            self.voxel_size_y_um = 0.1
            self.voxel_size_z_um = 0.5

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def test_nd2_scene_selection_reflected_in_metadata(self, monkeypatch):
        import bfs2.io.metadata_extractor as me
        import bfs2.io.remote_file_utils as rfu

        monkeypatch.setattr(rfu, "RemoteND2Reader", lambda url: self._FakeReader())

        meta = me._extract_metadata_remote_nd2("s3://bucket/x.nd2", scene=1)
        # Scene 1's metadata is surfaced, not scene 0's.
        assert meta.scene_names == ["B2"]
        assert meta.scene_positions == [(10.0, 10.0)]
        assert meta.estimated_well_ids == ["B2"]

    def test_nd2_out_of_range_scene_raises(self, monkeypatch):
        import bfs2.io.metadata_extractor as me
        import bfs2.io.remote_file_utils as rfu

        monkeypatch.setattr(rfu, "RemoteND2Reader", lambda url: self._FakeReader())

        with pytest.raises(ValueError, match="out of range"):
            me._extract_metadata_remote_nd2("s3://bucket/x.nd2", scene=9)

    def test_nd2_no_scene_keeps_all_scenes(self, monkeypatch):
        import bfs2.io.metadata_extractor as me
        import bfs2.io.remote_file_utils as rfu

        monkeypatch.setattr(rfu, "RemoteND2Reader", lambda url: self._FakeReader())

        meta = me._extract_metadata_remote_nd2("s3://bucket/x.nd2", scene=None)
        assert meta.n_scenes == 3
        assert meta.scene_names == ["A1", "B2", "C3"]
