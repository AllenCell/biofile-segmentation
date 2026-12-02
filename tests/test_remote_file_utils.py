"""Tests for bfs2.io.remote_file_utils S3 credential handling."""

from __future__ import annotations

import struct

import pytest

from bfs2.io.remote_file_utils import _s3_storage_options, get_remote_path_and_kwargs

_AWS_ENV_VARS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_PROFILE",
    "AWS_ROLE_ARN",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
)


@pytest.fixture
def _no_aws_creds(monkeypatch, tmp_path):
    """Remove every AWS credential signal so the chain looks empty."""
    for var in _AWS_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    # Point HOME at an empty dir so ~/.aws/credentials does not exist.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("os.path.expanduser", lambda p: p.replace("~", str(tmp_path)))


@pytest.mark.unit
def test_s3_storage_options_anonymous_when_no_credentials(_no_aws_creds):
    """With no creds anywhere, fall back to anonymous for public buckets."""
    assert _s3_storage_options() == {"anon": True}


@pytest.mark.unit
def test_s3_storage_options_uses_chain_when_access_key_set(_no_aws_creds, monkeypatch):
    """An access key in the env disables anon so botocore can sign."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    assert _s3_storage_options() == {}


@pytest.mark.unit
def test_s3_storage_options_uses_chain_when_profile_set(_no_aws_creds, monkeypatch):
    """A named profile also counts as credentials present."""
    monkeypatch.setenv("AWS_PROFILE", "handoff")
    assert _s3_storage_options() == {}


@pytest.mark.unit
def test_s3_storage_options_uses_chain_when_credentials_file_exists(_no_aws_creds, tmp_path):
    """A populated ~/.aws/credentials counts as credentials present."""
    aws_dir = tmp_path / ".aws"
    aws_dir.mkdir()
    (aws_dir / "credentials").write_text("[default]\naws_access_key_id = x\n")
    assert _s3_storage_options() == {}


@pytest.fixture
def _no_bioio_czi(monkeypatch):
    """Simulate the optional 'czi' extra not being installed."""
    import builtins

    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        """Raise as if bioio_czi itself were absent; pass every other import through."""
        if name == "bioio_czi":
            raise ModuleNotFoundError("No module named 'bioio_czi'", name="bioio_czi")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)


@pytest.mark.unit
def test_gs_czi_without_bioio_czi_raises_actionable_error(_no_bioio_czi):
    """A gs:// CZI without the opt-in 'czi' extra names the extra to install.

    bioio-czi is GPL-3.0 and therefore opt-in (see the [czi] extra), so the
    ImportError must tell the user how to enable it rather than surfacing a
    bare 'No module named bioio_czi'. libCZI cannot stream gs://, so here the
    extra really is the only route (s3:// is presigned to https, #591).
    """
    with pytest.raises(ImportError, match=r"pip install 'bioio-czi") as excinfo:
        get_remote_path_and_kwargs("gs://bucket/image.czi")

    assert "GPL-3.0" in str(excinfo.value)


@pytest.mark.unit
@pytest.mark.parametrize("url", ["http://example.com/i.czi", "https://example.com/i.czi", "s3://bucket/i.czi"])
def test_http_czi_is_not_told_to_install_the_gpl_extra(_no_bioio_czi, url):
    """http(s) CZI has a plugin-free route, so the error must not demand GPL code.

    CZIReader streams http(s) through libCZI's curl stream. Reaching BioImage
    for such a URL means the caller picked the wrong reader; installing
    bioio-czi would mask that rather than fix it.
    """
    with pytest.raises(ImportError) as excinfo:
        get_remote_path_and_kwargs(url)

    message = str(excinfo.value)
    assert "pip install" not in message, "http(s) CZI must not be told to install the GPL extra"
    assert "CZIReader" in message


@pytest.mark.unit
def test_czi_url_needs_bioio_plugin_splits_on_scheme():
    """Only schemes libCZI cannot stream require the plugin."""
    from bfs2.io.remote_file_utils import czi_url_needs_bioio_plugin

    assert czi_url_needs_bioio_plugin("s3://bucket/i.czi") is False
    assert czi_url_needs_bioio_plugin("gs://bucket/i.czi") is True
    assert czi_url_needs_bioio_plugin("https://example.com/i.czi") is False
    assert czi_url_needs_bioio_plugin("http://example.com/i.czi") is False
    assert czi_url_needs_bioio_plugin("/local/i.czi") is False


@pytest.mark.unit
@pytest.mark.parametrize("scheme", ["https", "s3", "gs"])
def test_remote_czi_error_does_not_leak_presigned_url(_no_bioio_czi, scheme):
    """Neither CZI error branch may echo the URL — it may carry credentials."""
    signed = f"{scheme}://bucket.s3.amazonaws.com/i.czi?X-Amz-Signature=deadbeef&X-Amz-Credential=AKIAsecret"

    with pytest.raises(ImportError) as excinfo:
        get_remote_path_and_kwargs(signed)

    message = str(excinfo.value)
    for secret in ("X-Amz-Signature", "deadbeef", "X-Amz-Credential", "AKIAsecret", "bucket.s3"):
        assert secret not in message


@pytest.mark.unit
def test_remote_czi_reraises_nested_dependency_import_error(monkeypatch):
    """A broken dependency *inside* bioio_czi must not be reported as a missing extra."""
    import builtins

    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        """Simulate bioio_czi being present but failing on one of its own imports."""
        if name == "bioio_czi":
            raise ModuleNotFoundError("No module named 'some_inner_dep'", name="some_inner_dep")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    with pytest.raises(ModuleNotFoundError) as excinfo:
        get_remote_path_and_kwargs("https://example.com/image.czi")

    assert excinfo.value.name == "some_inner_dep"
    # No install guidance: a broken inner dependency is not a missing extra.
    assert "pip install" not in str(excinfo.value)


@pytest.mark.unit
def test_remote_non_czi_path_does_not_require_czi_extra(_no_bioio_czi):
    """Non-CZI remote formats resolve without touching the optional CZI import."""
    path, kwargs = get_remote_path_and_kwargs("https://example.com/image.nd2")
    assert path == "https://example.com/image.nd2"
    assert kwargs == {"_nd2_remote": True}


# --- _fetch_byte_range reads the body in one pass (perf + correctness) -------
#
# resp.content materialises via iter_content in 10 KB chunks and joins them.
# For the 8-30 MB ranges this reader issues that is thousands of chunked reads
# plus a concatenation per request, on every thread. Measured on an S3 ND2:
# 391 -> 788 MB/s at 32 streams, 356 -> 916 at 96, at lower CPU.


class _FakeRaw:
    def __init__(self, payload: bytes):
        self._payload = payload
        self.read_calls: list[dict] = []

    def read(self, *args, **kwargs):
        self.read_calls.append(kwargs)
        return self._payload


class _FakeResponse:
    def __init__(self, payload: bytes, status_code: int = 206):
        self.status_code = status_code
        self.raw = _FakeRaw(payload)
        self.closed = False
        # Present so a regression back to resp.content fails loudly here.
        self.content = b"CONTENT-PATH-SHOULD-NOT-BE-USED"

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.closed = True
        return False


class _FakeSession:
    def __init__(self, response):
        self._response = response
        self.kwargs: dict = {}

    def get(self, url, **kwargs):
        self.kwargs = kwargs
        return self._response


@pytest.mark.unit
def test_fetch_byte_range_streams_and_reads_once(monkeypatch):
    """The body must come from a single raw.read(), not chunked resp.content."""
    from bfs2.io import remote_file_utils as rfu

    response = _FakeResponse(b"payload-bytes")
    session = _FakeSession(response)
    monkeypatch.setattr(rfu, "_get_http_session", lambda _url: session)

    got = rfu._fetch_byte_range("https://example.com/a.nd2", 1024, 512)

    assert got == b"payload-bytes"
    assert session.kwargs["stream"] is True
    assert session.kwargs["headers"]["Range"] == "bytes=1024-1535"
    assert len(response.raw.read_calls) == 1
    assert response.raw.read_calls[0]["decode_content"] is True


@pytest.mark.unit
def test_fetch_byte_range_closes_the_response(monkeypatch):
    """stream=True holds the connection until released — it must not leak."""
    from bfs2.io import remote_file_utils as rfu

    response = _FakeResponse(b"x")
    monkeypatch.setattr(rfu, "_get_http_session", lambda _url: _FakeSession(response))

    rfu._fetch_byte_range("https://example.com/a.nd2", 0, 1)

    assert response.closed


@pytest.mark.unit
def test_fetch_byte_range_still_rejects_a_non_partial_response(monkeypatch):
    """A server ignoring Range answers 200 with the whole multi-GB object."""
    from bfs2.io import remote_file_utils as rfu

    response = _FakeResponse(b"whole-file", status_code=200)
    monkeypatch.setattr(rfu, "_get_http_session", lambda _url: _FakeSession(response))

    with pytest.raises(OSError, match="did not honor Range"):
        rfu._fetch_byte_range("https://example.com/a.nd2", 0, 10)

    # Rejected before the body was touched: with stream=True nothing transferred.
    assert response.raw.read_calls == []
    assert response.closed


# --- a short chunk is topped up with the tail, not re-fetched whole ----------
#
# Some ND2 writers under-report the chunkmap size. The top-up used to re-fetch
# the entire range, so on such a file EVERY frame cost two full downloads.
# Measured on an S3 ND2: 2 requests per Z-slice and 8.0x the returned bytes
# (2x here, times 4x for keeping one of four interleaved components).


@pytest.mark.unit
def test_short_chunk_fetches_only_the_missing_tail(monkeypatch):
    """The top-up must be the shortfall, not a second copy of the whole chunk."""
    from bfs2.io import remote_file_utils as rfu

    # 16-byte header declaring name_len=0, data_len=100 -> needs 116 bytes.
    header = struct.pack("<IIQ", 0x0ABECEDA, 0, 100)
    full = header + b"D" * 100
    calls: list[tuple[int, int]] = []

    def fake_fetch(url: str, offset: int, size: int) -> bytes:
        calls.append((offset, size))
        return full[offset : offset + size]

    monkeypatch.setattr(rfu, "_fetch_byte_range", fake_fetch)

    # chunkmap under-reports: says 80,true length is 116.
    got = rfu._fetch_chunk_remote("https://example.com/a.nd2", 0, 80)

    assert got == full
    assert calls == [(0, 80), (80, 36)], "second request must be the 36-byte tail"
    assert sum(size for _offset, size in calls) == 116  # no byte fetched twice


@pytest.mark.unit
def test_accurate_chunk_length_still_costs_one_request(monkeypatch):
    """The common case must not gain a request from the tail logic."""
    from bfs2.io import remote_file_utils as rfu

    header = struct.pack("<IIQ", 0x0ABECEDA, 0, 100)
    full = header + b"D" * 100
    calls: list[tuple[int, int]] = []

    def fake_fetch(url: str, offset: int, size: int) -> bytes:
        calls.append((offset, size))
        return full[offset : offset + size]

    monkeypatch.setattr(rfu, "_fetch_byte_range", fake_fetch)

    assert rfu._fetch_chunk_remote("https://example.com/a.nd2", 0, 116) == full
    assert calls == [(0, 116)]


@pytest.mark.unit
def test_truncated_object_falls_back_to_a_whole_range_refetch(monkeypatch):
    """An empty tail means the object is short — return a coherent read, not a stub."""
    from bfs2.io import remote_file_utils as rfu

    header = struct.pack("<IIQ", 0x0ABECEDA, 0, 100)
    calls: list[tuple[int, int]] = []

    def fake_fetch(url: str, offset: int, size: int) -> bytes:
        calls.append((offset, size))
        if offset:  # the tail request finds nothing left
            return b""
        return header[:size] if size <= 16 else header + b"D" * max(0, size - 16 - 60)

    monkeypatch.setattr(rfu, "_fetch_byte_range", fake_fetch)

    rfu._fetch_chunk_remote("https://example.com/a.nd2", 0, 80)

    assert len(calls) == 3  # short read, empty tail, whole-range refetch
    assert calls[-1] == (0, 116)


@pytest.mark.unit
def test_partial_tail_reads_keep_topping_up_until_complete(monkeypatch):
    """A server may answer a range with FEWER bytes than asked without erroring.

    Topping up only once then returned a still-short chunk silently — the same
    "Frame data too small" failure the top-up exists to prevent. Each pass must ask
    for what is still missing until the chunk is whole.
    """
    from bfs2.io import remote_file_utils as rfu

    name_len, data_len = 8, 100
    full = struct.pack("<IIQ", 0x0ABECEDA, name_len, data_len) + b"N" * name_len + b"D" * data_len
    needed = 16 + name_len + data_len
    calls: list[tuple[int, int]] = []

    def fake_fetch(url: str, offset: int, size: int) -> bytes:
        calls.append((offset, size))
        # Dribble the tail out 20 bytes at a time, always short of what was asked for.
        return full[offset : offset + min(size, 20)] if offset else full[:size]

    monkeypatch.setattr(rfu, "_fetch_byte_range", fake_fetch)

    out = rfu._fetch_chunk_remote("https://example.com/a.nd2", 0, needed - 64)

    assert out == full  # assembled whole despite every tail read coming up short
    assert len(calls) > 2  # more than one top-up was required
    assert all(off + size <= needed for off, size in calls)  # never over-reads
    assert calls[0] == (0, needed - 64)


@pytest.mark.unit
def test_open_remote_binary_names_the_block_size_each_filesystem_takes(monkeypatch):
    """fsspec.open hands extra keywords to the filesystem. S3FileSystem has no ``block_size``: the key reached
    aiobotocore's session and raised, so every s3:// ND2 read failed before it sent a request."""
    import fsspec

    from bfs2.io import remote_file_utils as rfu

    calls = []

    class Opened:
        def open(self):
            return "handle"

    def fake_open(url, **kwargs):
        calls.append((url, kwargs))
        return Opened()

    monkeypatch.setattr(fsspec, "open", fake_open)
    monkeypatch.setattr(rfu, "_s3_storage_options", lambda: {"anon": True})
    assert rfu.open_remote_binary("s3://bucket/plate.nd2", 1024) == "handle"
    assert rfu.open_remote_binary("https://host/plate.nd2", 2048) == "handle"
    assert calls == [
        ("s3://bucket/plate.nd2", {"mode": "rb", "default_block_size": 1024, "anon": True}),
        ("https://host/plate.nd2", {"mode": "rb", "block_size": 2048}),
    ]
