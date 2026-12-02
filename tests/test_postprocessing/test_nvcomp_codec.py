"""Tests for the nvCOMP Zstd codec's 2 GiB input limit handling.

nvCOMP rejects any single buffer of 2 GiB or more, and the OME-Zarr fast path
writes one chunk per volume — a 305x2048x2048 uint16 stack is 2.44 GB.  The
codec therefore splits oversized buffers into segments and concatenates the
resulting zstd frames.  These tests run without a GPU or nvcomp installed.
"""

import numcodecs
import numpy as np
import pytest

from bfs2.postprocessing import nvcomp_codec as M


@pytest.mark.unit
def test_split_for_nvcomp_returns_buffer_unchanged_when_it_fits():
    src = np.zeros(1024, dtype=np.uint8)
    parts = M._split_for_nvcomp(src, uncomp_chunk_size=256)
    assert len(parts) == 1
    assert parts[0] is src


@pytest.mark.unit
def test_split_for_nvcomp_keeps_every_segment_under_the_limit(monkeypatch):
    monkeypatch.setattr(M, "NVCOMP_MAX_INPUT_BYTES", 1000)
    src = np.arange(3500, dtype=np.uint8)
    parts = M._split_for_nvcomp(src, uncomp_chunk_size=100)
    assert len(parts) > 1
    assert all(part.size <= 1000 for part in parts)
    assert all(part.size % 100 == 0 for part in parts[:-1])
    assert np.array_equal(np.concatenate(parts), src)


@pytest.mark.unit
@pytest.mark.parametrize(
    "nbytes",
    [
        (1 << 31) - 1,  # largest input nvCOMP accepts
        1 << 31,  # one byte past it
        305 * 2048 * 2048 * 2,  # the 2.44 GB stack that failed in the field
    ],
)
def test_split_for_nvcomp_segments_real_volumes_to_the_throughput_target(nbytes):
    """Every segment is one nvCOMP chunk, and they still tile the input exactly."""
    assert M.NVCOMP_MAX_INPUT_BYTES == (1 << 31) - 1
    # Zero-stride view: the right size without allocating gigabytes in CI.
    src = np.broadcast_to(np.uint8(0), (nbytes,))

    parts = M._split_for_nvcomp(src, uncomp_chunk_size=1 << 22)

    assert len(parts) == -(-nbytes // M.NVCOMP_SEGMENT_BYTES)
    assert all(part.size <= M.NVCOMP_MAX_INPUT_BYTES for part in parts)
    assert sum(part.size for part in parts) == nbytes


@pytest.mark.unit
def test_split_for_nvcomp_caps_segments_at_the_hard_limit():
    """A segment target above 2 GiB must still be clamped — nvCOMP would reject it."""
    src = np.broadcast_to(np.uint8(0), (5 << 30,))

    parts = M._split_for_nvcomp(src, uncomp_chunk_size=1 << 22, segment_bytes=4 << 30)

    assert all(part.size <= M.NVCOMP_MAX_INPUT_BYTES for part in parts)
    assert sum(part.size for part in parts) == 5 << 30


@pytest.mark.unit
def test_encode_batch_on_gpu_rejoins_each_buffers_segments(monkeypatch):
    """Segments must regroup per buffer — a misaligned regroup corrupts chunks."""

    class _FakeEncoded:
        def __init__(self, payload):
            self._payload = payload

        def cpu(self):
            return self._payload

    class _FakeCodec:
        def encode(self, arrays):
            # One "frame" per segment, tagged with the segment's own bytes so
            # the test can detect any reordering or cross-buffer leakage.
            return [_FakeEncoded(a.payload) for a in arrays]

    class _FakeGpuArray:
        """Stands in for nvcomp.Array: ``as_array(seg).cuda()`` keeps the bytes."""

        def __init__(self, seg):
            self.payload = bytes(seg)

        def cuda(self):
            return self

    class _FakeNvcomp:
        @staticmethod
        def as_array(seg):
            return _FakeGpuArray(seg)

    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(M, "nvcomp", _FakeNvcomp)
    monkeypatch.setattr(M, "_set_cuda_device", lambda device_id: None)
    monkeypatch.setattr(M, "get_nvcomp_codec", lambda device_id, ucs: _FakeCodec())
    monkeypatch.setattr(M, "NVCOMP_SEGMENT_BYTES", 40)
    # The pinned-staging path needs real device arrays; the frame grouping under
    # test is shared by both paths, so exercise it on the cupy-less one.
    monkeypatch.setattr(M, "_get_cupy", lambda: None)

    buffers = [
        np.arange(0, 100, dtype=np.uint8).tobytes(),  # 4 segments
        np.arange(100, 130, dtype=np.uint8).tobytes(),  # 1 segment
    ]
    results = M.encode_batch_on_gpu(buffers, device_id=0, uncomp_chunk_size=10)

    assert [bytes(r) for r in results] == buffers


@pytest.mark.unit
def test_encode_batch_on_gpu_falls_back_when_the_binding_raises_typeerror(monkeypatch):
    """nvCOMP's pybind11 bindings raise TypeError, not RuntimeError."""

    class _Uploadable:
        def cuda(self):
            return self

    class _RejectingCodec:
        def encode(self, arrays):
            raise TypeError("Unable to cast Python instance of type <class 'int'> to C++ type '?'")

    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(M, "nvcomp", type("N", (), {"as_array": staticmethod(lambda seg: _Uploadable())}))
    monkeypatch.setattr(M, "_set_cuda_device", lambda device_id: None)
    monkeypatch.setattr(M, "get_nvcomp_codec", lambda device_id, ucs: _RejectingCodec())

    payload = np.arange(64, dtype=np.uint8).tobytes()
    results = M.encode_batch_on_gpu([payload], device_id=0, level=1)

    assert len(results) == 1
    assert numcodecs.Zstd().decode(bytes(results[0])) == payload


@pytest.mark.unit
def test_multithread_zstd_decodes_concatenated_frames():
    """A split nvCOMP chunk is several frames; decode must read across them."""
    pytest.importorskip("zstandard")

    src = np.arange(4096, dtype=np.uint16).view(np.uint8)
    zstd_codec = numcodecs.Zstd(level=1)
    multi_frame = zstd_codec.encode(src[: src.size // 2]) + zstd_codec.encode(src[src.size // 2 :])

    decoded = M.MultiThreadZstdCodec(level=1).decode(multi_frame)

    assert np.array_equal(np.frombuffer(decoded, dtype=np.uint8), src)


@pytest.fixture
def fake_nvcomp(monkeypatch):
    """Patch in an nvCOMP stand-in that really zstd-compresses each segment."""

    class _Encoded:
        def __init__(self, payload):
            self._payload = payload

        def cpu(self):
            return self._payload

    class _GpuArray:
        def __init__(self, seg):
            self.payload = bytes(seg)

        def cuda(self):
            return self

    class _Codec:
        def encode(self, arrays):
            zstd_codec = numcodecs.Zstd(level=1)
            return [_Encoded(zstd_codec.encode(np.frombuffer(a.payload, dtype=np.uint8))) for a in arrays]

    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(M, "nvcomp", type("N", (), {"as_array": staticmethod(_GpuArray)}))
    monkeypatch.setattr(M, "_set_cuda_device", lambda device_id: None)
    monkeypatch.setattr(M, "get_nvcomp_codec", lambda device_id, ucs: _Codec())
    monkeypatch.setattr(M, "_get_cupy", lambda: None)


@pytest.mark.unit
def test_nvcomp_zstd_compat_encode_splits_and_stays_decodable(monkeypatch, fake_nvcomp):
    monkeypatch.setattr(M, "NVCOMP_MAX_INPUT_BYTES", 64)
    src = np.arange(512, dtype=np.uint16)

    encoded = M.NvcompZstdCompat(level=1, device_id=0, uncomp_chunk_size=32).encode(src)

    # The declared codec is plain zstd, so the concatenated frames must decode
    # through it — that is what any reader of the store will use.
    assert np.array_equal(np.frombuffer(numcodecs.Zstd().decode(encoded), dtype=np.uint16), src)


@pytest.mark.unit
def test_cpu_zstd_falls_back_to_numcodecs_without_the_zstandard_package(monkeypatch):
    monkeypatch.setattr(M, "HAVE_ZSTANDARD", False)
    src = np.arange(256, dtype=np.uint8)

    assert numcodecs.Zstd().decode(M._cpu_zstd(src, level=1)) == src.tobytes()


@pytest.mark.unit
def test_cpu_zstd_uses_the_zstandard_package_when_present(monkeypatch):
    pytest.importorskip("zstandard")
    monkeypatch.setattr(M, "HAVE_ZSTANDARD", True)
    src = np.arange(256, dtype=np.uint8)

    assert numcodecs.Zstd().decode(M._cpu_zstd(src, level=1)) == src.tobytes()


@pytest.mark.unit
def test_single_frame_capacity_is_below_the_raw_nvcomp_limit():
    """Segments align down to the chunk size, so the one-frame limit is lower than the raw cap."""
    cap = M._single_frame_capacity(1 << 22)

    assert cap % (1 << 22) == 0
    assert cap <= M.NVCOMP_MAX_INPUT_BYTES
    assert cap + (1 << 22) > M.NVCOMP_MAX_INPUT_BYTES


@pytest.mark.unit
def test_batch_encode_sends_oversized_buffers_to_the_cpu_when_one_frame_is_required(monkeypatch):
    """A source nvCOMP cannot do in one frame must not be silently split into several."""
    cap = M._single_frame_capacity(1 << 22)
    small = np.zeros(16, dtype=np.uint8)

    class _Oversized:
        """Stands in for a buffer past the limit without allocating one."""

        size = cap + 1
        nbytes = cap + 1
        dtype = np.dtype(np.uint8)

    monkeypatch.setattr(M, "_as_uint8_view", lambda b: b if b is not small else small)
    cpu_calls: list = []
    monkeypatch.setattr(M, "_cpu_zstd", lambda src, level: cpu_calls.append(src) or b"cpu")
    gpu_batches: list = []

    def _fake_staged(codec, sources, device_id, ucs, stage_pinned, segment_bytes=None):
        gpu_batches.append(list(sources))
        return [np.frombuffer(b"gpu", np.uint8) for _ in sources], len(sources)

    monkeypatch.setattr(M, "_encode_staged", _fake_staged)
    monkeypatch.setattr(M, "HAVE_NVCOMP", True)  # the encoder refuses outright without it
    monkeypatch.setattr(M, "_set_cuda_device", lambda d: None)
    monkeypatch.setattr(M, "get_nvcomp_codec", lambda d, ucs: object())

    out = M.encode_batch_on_gpu([_Oversized(), small], device_id=0, level=1, single_frame=True)

    assert [bytes(o) for o in out] == [b"cpu", b"gpu"], "order must survive the split"
    assert len(cpu_calls) == 1, "only the oversized buffer goes to the CPU"
    assert gpu_batches == [[small]], "the GPU batch keeps just what it can do in one frame"


@pytest.mark.unit
def test_the_batch_retry_keeps_the_single_frame_requirement(monkeypatch):
    """encode_batch_on_gpu catches its own GPU failure, so its retry must not drop single_frame."""
    seen: list[bool] = []
    monkeypatch.setattr(M, "HAVE_NVCOMP", True)  # the encoder refuses outright without it
    monkeypatch.setattr(M, "_set_cuda_device", lambda d: None)
    monkeypatch.setattr(M, "get_nvcomp_codec", lambda d, ucs: object())
    monkeypatch.setattr(M, "_release_device_memory", lambda d: None)

    def _boom(*a, **k):
        raise RuntimeError("batch encode failed")

    monkeypatch.setattr(M, "_encode_staged", _boom)
    monkeypatch.setattr(
        M,
        "encode_on_gpu",
        lambda buf, device_id, level, ucs, stage_pinned, single_frame=False: seen.append(single_frame) or b"x",
    )

    M.encode_batch_on_gpu([np.zeros(8, np.uint8), np.zeros(8, np.uint8)], device_id=0, level=1, single_frame=True)

    assert seen == [True, True], f"the retry dropped single_frame: {seen}"


@pytest.mark.unit
def test_cpu_zstd_copies_a_device_array_to_the_host_first():
    """The GPU decoder's output reaches the CPU fallback after a failed encode."""
    host = np.arange(64, dtype=np.uint16)

    class _DeviceArray:
        __cuda_array_interface__ = {}

        def get(self):
            return host

    assert numcodecs.Zstd().decode(M._cpu_zstd(_DeviceArray(), level=1)) == host.tobytes()


@pytest.mark.unit
def test_nvcomp_zstd_compat_encode_falls_back_to_cpu_when_the_gpu_rejects_the_buffer(monkeypatch, caplog):
    class _RejectingCodec:
        def encode(self, arrays):
            raise TypeError("Unable to cast Python instance of type <class 'int'> to C++ type '?'")

    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(
        M,
        "nvcomp",
        type("N", (), {"as_array": staticmethod(lambda seg: type("A", (), {"cuda": lambda self: self})())}),
    )
    monkeypatch.setattr(M, "_set_cuda_device", lambda device_id: None)
    monkeypatch.setattr(M, "get_nvcomp_codec", lambda device_id, ucs: _RejectingCodec())
    monkeypatch.setattr(M, "_get_cupy", lambda: None)
    src = np.arange(256, dtype=np.uint8)

    with caplog.at_level("WARNING"):
        encoded = M.NvcompZstdCompat(level=1, device_id=0).encode(src)

    assert numcodecs.Zstd().decode(encoded) == src.tobytes()
    # The warning has to name the failure; a bare "encode failed" is what made
    # the field report undiagnosable.
    assert "Unable to cast" in caplog.text


@pytest.mark.unit
def test_encode_staged_lays_frames_out_back_to_back_in_order(monkeypatch):
    """The staged buffer IS the payload — a reordered or gappy layout corrupts chunks.

    Two sources here, so the per-source spans are checked too."""

    class _Encoded:
        def __init__(self, payload):
            self._payload = payload

        def cpu(self):
            return self._payload

    class _Codec:
        def encode(self, arrays):
            return [_Encoded(bytes(a)) for a in arrays]

    class _GpuArray:
        """`as_array(seg).cuda()` stand-in that keeps the segment's bytes."""

        def __init__(self, seg):
            self.payload = bytes(seg)

        def cuda(self):
            return self

        def __bytes__(self):
            return self.payload

    monkeypatch.setattr(M, "nvcomp", type("N", (), {"as_array": staticmethod(_GpuArray)}))
    monkeypatch.setattr(M, "_get_cupy", lambda: None)

    segments = [np.arange(0, 5, dtype=np.uint8), np.arange(5, 12, dtype=np.uint8)]

    payloads, n_segments = M._encode_staged(_Codec(), segments, device_id=0, uncomp_chunk_size=1 << 22)

    assert [bytes(p) for p in payloads] == [bytes(range(0, 5)), bytes(range(5, 12))]
    assert n_segments == 2
    assert all(p.ctypes.data % M.PAYLOAD_ALIGNMENT == 0 for p in payloads), "payloads must be sector-aligned"


@pytest.mark.unit
def test_staging_buffer_is_empty_for_a_zero_length_request():
    """sum(sizes) is 0 for an empty batch; cudaHostAlloc(0) must not be attempted."""

    class _FakeCupy:
        class cuda:
            @staticmethod
            def alloc_pinned_memory(n):
                raise AssertionError("should not allocate")

    assert M._staging_buffer(_FakeCupy, 0).size == 0


@pytest.mark.unit
def test_staging_buffer_skips_page_locking_when_not_asked_for_it():
    """Page-locking costs ~2.4 s/GiB, so a short run must be able to opt out."""

    class _FakeCupy:
        class cuda:
            @staticmethod
            def alloc_pinned_memory(n):
                raise AssertionError("should not page-lock")

    plain = M._staging_buffer(None, 128)

    assert plain.size == 128
    assert plain.dtype == np.uint8
    # and the pinned path is still reachable when it is asked for
    with pytest.raises(AssertionError, match="should not page-lock"):
        M._staging_buffer(_FakeCupy, 128)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("total_files", "batch_size", "expect_pinned"),
    [
        (4, 2, False),  # 2 batches — page-locking would cost more than it saves
        (18, 2, False),  # 9 batches, still short of break-even
        (20, 2, True),  # 10 batches — the measured break-even
        (400, 4, True),  # a real conversion
    ],
)
def test_converter_only_page_locks_when_the_run_can_amortise_it(total_files, batch_size, expect_pinned):
    """A short conversion measured 16.6 s pinned against 14.8 s unpinned.

    Asserts the flag the converter actually passes, not just the arithmetic --
    the threshold is useless if `_direct_store_compressed` never applies it.
    """
    import inspect

    from bfs2.postprocessing import omezarr_converter as OZ

    source = inspect.getsource(OZ._direct_store_compressed)
    assert "stage_pinned = n_batches >= NVCOMP_PINNED_MIN_BATCHES" in source
    assert "stage_pinned=stage_pinned" in source

    n_batches = -(-total_files // batch_size)
    assert (n_batches >= M.NVCOMP_PINNED_MIN_BATCHES) is expect_pinned


@pytest.mark.unit
def test_batch_fallback_runs_after_the_failed_attempt_is_released(monkeypatch):
    """The retry must not run inside the except block.

    An exception's traceback pins the frame that raised, and with it every
    device buffer of the failed batch; an 8-volume batch that OOMed left 28 GB
    "allocated so far" and the one-by-one retry OOMed as well.
    """
    import sys

    class _RejectingCodec:
        def encode(self, arrays):
            raise RuntimeError("out of memory")

    released: list[int] = []
    seen_exc: list = []

    def _fake_single(buf, device_id, level, ucs, stage_pinned, single_frame=False):
        seen_exc.append(sys.exc_info()[0])
        return b"ok"

    monkeypatch.setattr(M, "HAVE_NVCOMP", True)
    monkeypatch.setattr(
        M, "nvcomp", type("N", (), {"as_array": staticmethod(lambda s: type("A", (), {"cuda": lambda self: self})())})
    )
    monkeypatch.setattr(M, "_set_cuda_device", lambda device_id: None)
    monkeypatch.setattr(M, "get_nvcomp_codec", lambda device_id, ucs: _RejectingCodec())
    monkeypatch.setattr(M, "_get_cupy", lambda: None)
    monkeypatch.setattr(M, "_release_device_memory", lambda device_id: released.append(device_id))
    monkeypatch.setattr(M, "encode_on_gpu", _fake_single)

    results = M.encode_batch_on_gpu([np.zeros(8, np.uint8), np.zeros(8, np.uint8)], device_id=3, level=1)

    assert results == [b"ok", b"ok"]
    assert seen_exc == [None, None], "the failed attempt must be out of scope before the retry"
    assert released == [3], "cupy's cached blocks must be returned before the retry"


@pytest.mark.unit
def test_release_device_memory_frees_cupys_pool_on_the_right_device(monkeypatch):
    calls: list = []

    class _Pool:
        def free_all_blocks(self):
            calls.append("freed")

    class _Device:
        def __init__(self, d):
            calls.append(("device", d))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    fake = type(
        "C", (), {"cuda": type("cuda", (), {"Device": _Device}), "get_default_memory_pool": staticmethod(_Pool)}
    )
    monkeypatch.setattr(M, "_get_cupy", lambda: fake)

    M._release_device_memory(1)

    assert calls == [("device", 1), "freed"]


def _fake_cupy_with_free(free_by_device):
    class _Device:
        def __init__(self, d):
            self.d = d

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        @property
        def mem_info(self):
            return (free_by_device[self.d], 48 << 30)

    return type("C", (), {"cuda": type("cuda", (), {"Device": _Device})})


@pytest.mark.unit
def test_cap_batch_for_device_memory_uses_the_least_free_device(monkeypatch):
    """8 x 1669 MiB volumes OOMed a 48 GB card: the cap must come out at 4."""
    vol = 1669 << 20
    monkeypatch.setattr(M, "_get_cupy", lambda: _fake_cupy_with_free({0: int(46.4 * 2**30), 1: int(30 * 2**30)}))

    assert M.cap_batch_for_device_memory(8, vol, [0]) == 4
    assert M.cap_batch_for_device_memory(8, vol, [0, 1]) == 2, "the fuller device bounds the batch"
    assert M.cap_batch_for_device_memory(2, vol, [0]) == 2, "never raises a batch the user asked to keep small"
    assert M.cap_batch_for_device_memory(8, 100 << 30, [0]) == 1, "never below one volume"


@pytest.mark.unit
def test_cap_batch_for_device_memory_is_a_no_op_without_cupy(monkeypatch):
    monkeypatch.setattr(M, "_get_cupy", lambda: None)

    assert M.cap_batch_for_device_memory(8, 1 << 30, [0, 1]) == 8


@pytest.mark.unit
def test_release_device_memory_drops_the_cached_codec_for_that_device(monkeypatch):
    """A codec whose stream hit an allocation failure fails every later encode."""
    monkeypatch.setattr(M, "_get_cupy", lambda: None)
    monkeypatch.setattr(M, "_CODEC_CACHE", {(0, 1 << 22): "codec0", (1, 1 << 22): "codec1", (0, 1 << 16): "codec0b"})

    M._release_device_memory(0)

    assert M._CODEC_CACHE == {(1, 1 << 22): "codec1"}


@pytest.mark.unit
@pytest.mark.parametrize("nbytes", [1, 4095, 4096, 4097, 3 * 4096 + 123])
def test_staging_buffer_is_sector_aligned_and_exact(nbytes):
    """Unbuffered chunk writes need a sector-aligned address; the size must stay exact."""
    buf = M._staging_buffer(None, nbytes)

    assert buf.size == nbytes
    assert buf.ctypes.data % M.PAYLOAD_ALIGNMENT == 0
    buf[:] = 7  # writable, and the slack behind the view keeps the base alive
    assert int(buf[-1]) == 7


@pytest.mark.unit
def test_as_uint8_view_keeps_a_device_array_on_the_device():
    """A GPU-decoded volume must be viewed in place, never copied to the host."""

    class _DeviceArray:
        __cuda_array_interface__ = {"shape": (4,), "typestr": "<u2", "version": 3, "data": (0, False)}

        def __init__(self):
            self.calls = []

        def view(self, dtype):
            self.calls.append(("view", dtype))
            return self

        def reshape(self, shape):
            self.calls.append(("reshape", shape))
            return self

    arr = _DeviceArray()

    assert M._as_uint8_view(arr) is arr
    assert arr.calls == [("view", np.uint8), ("reshape", -1)]
