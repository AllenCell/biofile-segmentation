"""s3:// CZI reads through pylibczirw via a presigned https URL (#591).

libCZI streams only local paths and http(s), so an ``s3://`` CZI is presigned to
https at the reader boundary instead of being routed to the GPL ``bioio-czi``
plugin. The presigned URL carries credentials in its query string, so these tests
also pin that it never reaches a log line or an exception.
"""

from __future__ import annotations

import logging
import sys
import threading
import types

import numpy as np
import pytest

from bfs2.io import remote_file_utils as rfu

_SECRET = "X-Amz-Signature=deadbeefcafe&X-Amz-Credential=AKIASECRETKEY"
_AWS_ENV_VARS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_PROFILE",
    "AWS_ROLE_ARN",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_ENDPOINT_URL",
    "AWS_ENDPOINT_URL_S3",
)


@pytest.fixture(autouse=True)
def _clean_presign_state(monkeypatch, tmp_path):
    """Empty caches and an empty credential chain for every test."""
    monkeypatch.setattr(rfu, "_presigned_urls", {}, raising=False)
    monkeypatch.setattr(rfu, "_bucket_regions", {}, raising=False)
    for var in _AWS_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    def _no_network(*_a, **_k):
        raise rfu.requests.ConnectionError("tests do not reach S3")

    # A failed read probes S3 for an expired signature; never let that leave the box.
    monkeypatch.setattr(rfu.requests, "get", _no_network)
    monkeypatch.setattr("os.path.expanduser", lambda p: p.replace("~", str(tmp_path)))


class _FakeBotocore:
    """Stand-in for botocore's session/client, recording what was asked of it."""

    def __init__(self, region=None, token=None):
        self.region = region
        self.token = token
        self.clients: list[dict] = []
        self.presigns: list[dict] = []

    def install(self, monkeypatch):
        fake = self
        unsigned = object()
        self.UNSIGNED = unsigned

        class _Config:
            def __init__(self, signature_version=None):
                self.signature_version = signature_version

        class _Client:
            def __init__(self, record):
                self._record = record

            def generate_presigned_url(self, op, Params, ExpiresIn):  # noqa: N803 - botocore's names
                fake.presigns.append({"op": op, "params": Params, "expires": ExpiresIn, **self._record})
                n = len(fake.presigns)
                if self._record["signature"] is unsigned:
                    return f"https://{Params['Bucket']}.s3.amazonaws.com/{Params['Key']}"
                return f"https://{Params['Bucket']}.s3.amazonaws.com/{Params['Key']}?n={n}&{_SECRET}"

        class _Frozen:
            token = fake.token

        class _Creds:
            def get_frozen_credentials(self):
                return _Frozen()

        class _Session:
            def get_config_variable(self, name):
                return fake.region if name == "region" else None

            def create_client(self, service, region_name, config):
                record = {"service": service, "region": region_name, "signature": config.signature_version}
                fake.clients.append(record)
                return _Client(record)

            def get_credentials(self):
                return _Creds()

        botocore = types.ModuleType("botocore")
        botocore.UNSIGNED = unsigned
        session_mod = types.ModuleType("botocore.session")
        session_mod.get_session = _Session
        config_mod = types.ModuleType("botocore.config")
        config_mod.Config = _Config
        botocore.session = session_mod
        botocore.config = config_mod
        monkeypatch.setitem(sys.modules, "botocore", botocore)
        monkeypatch.setitem(sys.modules, "botocore.session", session_mod)
        monkeypatch.setitem(sys.modules, "botocore.config", config_mod)
        return self


@pytest.mark.unit
def test_presign_s3_url_signs_with_credentials_and_bounded_expiry(monkeypatch):
    """With credentials in the chain the URL is SigV4-signed, for a fixed, bounded TTL."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    fake = _FakeBotocore(region="us-west-2").install(monkeypatch)

    url = rfu.presign_s3_url("s3://bucket/dir/plate.czi")

    assert url.startswith("https://bucket.s3.amazonaws.com/dir/plate.czi?")
    assert fake.clients == [{"service": "s3", "region": "us-west-2", "signature": "s3v4"}]
    assert fake.presigns[0]["params"] == {"Bucket": "bucket", "Key": "dir/plate.czi"}
    assert fake.presigns[0]["expires"] == rfu._PRESIGN_TTL_S
    # SigV4 caps presigned URLs at 7 days; the reuse window leaves most of the TTL.
    assert rfu._PRESIGN_TTL_S <= 7 * 24 * 3600
    assert rfu._PRESIGN_REUSE_S < rfu._PRESIGN_TTL_S


@pytest.mark.unit
def test_presign_s3_url_anonymous_is_unsigned(monkeypatch):
    """No credentials: a public bucket gets a plain unsigned https URL."""
    fake = _FakeBotocore(region="us-west-2").install(monkeypatch)

    url = rfu.presign_s3_url("s3://public-bucket/a.czi")

    assert url == "https://public-bucket.s3.amazonaws.com/a.czi"
    assert fake.clients[0]["signature"] is fake.UNSIGNED


@pytest.mark.unit
def test_presign_s3_url_reuses_within_window_and_resigns_after(monkeypatch):
    """Later opens reuse the URL (so pooled readers match) until the reuse window ends."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    fake = _FakeBotocore(region="us-west-2").install(monkeypatch)
    clock = [1000.0]
    monkeypatch.setattr("time.monotonic", lambda: clock[0])

    first = rfu.presign_s3_url("s3://bucket/a.czi")
    clock[0] += rfu._PRESIGN_REUSE_S - 1
    assert rfu.presign_s3_url("s3://bucket/a.czi") == first
    clock[0] += 2
    assert rfu.presign_s3_url("s3://bucket/a.czi") != first
    assert len(fake.presigns) == 2


@pytest.mark.unit
def test_presign_s3_url_temporary_credentials_shorten_reuse(monkeypatch):
    """A session token can end before the TTL, so its URLs are re-signed sooner."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ASIAEXAMPLE")
    fake = _FakeBotocore(region="us-west-2", token="session-token").install(monkeypatch)
    clock = [1000.0]
    monkeypatch.setattr("time.monotonic", lambda: clock[0])

    rfu.presign_s3_url("s3://bucket/a.czi")
    clock[0] += rfu._PRESIGN_REUSE_TEMPORARY_CREDS_S + 1
    rfu.presign_s3_url("s3://bucket/a.czi")
    assert len(fake.presigns) == 2


@pytest.mark.unit
def test_presign_s3_url_looks_up_bucket_region_when_unconfigured(monkeypatch):
    """A SigV4 URL signed for the wrong region is refused, so an unset region is looked up once."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    fake = _FakeBotocore(region=None).install(monkeypatch)
    heads = []

    def _head(url, timeout):
        heads.append(url)
        return types.SimpleNamespace(headers={"x-amz-bucket-region": "us-west-2"})

    monkeypatch.setattr(rfu.requests, "head", _head)
    monkeypatch.setattr(rfu, "_PRESIGN_REUSE_S", -1)  # force a re-sign on the second call

    rfu.presign_s3_url("s3://bucket/a.czi")
    rfu.presign_s3_url("s3://bucket/b.czi")

    assert [c["region"] for c in fake.clients] == ["us-west-2", "us-west-2"]
    assert heads == ["https://s3.amazonaws.com/bucket"]


@pytest.mark.unit
def test_presign_s3_url_skips_region_lookup_for_custom_endpoint(monkeypatch):
    """An S3-compatible endpoint (MinIO, Ceph) is not AWS; do not ask AWS about it."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "https://minio.local:9000")
    fake = _FakeBotocore(region=None).install(monkeypatch)
    monkeypatch.setattr(rfu.requests, "head", lambda *a, **k: pytest.fail("no region lookup expected"))

    rfu.presign_s3_url("s3://bucket/a.czi")
    assert fake.clients[0]["region"] == "us-east-1"


@pytest.mark.unit
def test_presign_s3_url_region_lookup_failure_falls_back(monkeypatch):
    """A failed lookup falls back to us-east-1 and leaves the read to report the real error."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    fake = _FakeBotocore(region=None).install(monkeypatch)

    def _boom(*_a, **_k):
        raise rfu.requests.ConnectionError("offline")

    monkeypatch.setattr(rfu.requests, "head", _boom)
    rfu.presign_s3_url("s3://bucket/a.czi")
    assert fake.clients[0]["region"] == "us-east-1"


@pytest.mark.unit
@pytest.mark.parametrize("first_failure", ["network_error", "no_region_header"])
def test_presign_s3_url_does_not_cache_a_fallback_region(monkeypatch, first_failure):
    """One failed lookup must not pin us-east-1: the next presign asks again and gets the real region."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    fake = _FakeBotocore(region=None).install(monkeypatch)
    monkeypatch.setattr(rfu, "_PRESIGN_REUSE_S", -1)  # re-sign on every call
    responses = iter(
        [
            first_failure,
            types.SimpleNamespace(status_code=200, headers={"x-amz-bucket-region": "us-west-2"}),
        ]
    )

    def _head(*_a, **_k):
        answer = next(responses)
        if answer == "network_error":
            raise rfu.requests.ConnectionError("offline")
        if answer == "no_region_header":
            return types.SimpleNamespace(status_code=502, headers={})
        return answer

    monkeypatch.setattr(rfu.requests, "head", _head)

    rfu.presign_s3_url("s3://bucket/a.czi")
    rfu.presign_s3_url("s3://bucket/a.czi")
    rfu.presign_s3_url("s3://bucket/a.czi")  # resolved region is cached: no third lookup

    assert [c["region"] for c in fake.clients] == ["us-east-1", "us-west-2", "us-west-2"]
    assert rfu._bucket_regions == {"bucket": "us-west-2"}


@pytest.mark.unit
def test_presign_s3_url_rejects_bucket_only_url():
    with pytest.raises(ValueError, match="s3://<bucket>/<key>"):
        rfu.presign_s3_url("s3://bucket-only")


@pytest.mark.unit
def test_presign_s3_url_without_botocore_names_the_package(monkeypatch):
    """A missing botocore says what to install, without echoing the object URL."""
    monkeypatch.setitem(sys.modules, "botocore", None)
    monkeypatch.setitem(sys.modules, "botocore.session", None)
    with pytest.raises(ImportError, match="pip install s3fs") as excinfo:
        rfu.presign_s3_url("s3://bucket/a.czi")
    assert "bucket" not in str(excinfo.value)


@pytest.mark.unit
def test_presign_s3_url_with_real_botocore_is_signed_for_the_region(monkeypatch):
    """The real botocore produces a SigV4 URL for the configured region (offline, fake keys).

    botocore.auth logs the signature and credential at DEBUG while signing; with
    the root logger at DEBUG none of that may reach a handler.
    """
    pytest.importorskip("botocore")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAFAKEFAKEFAKE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake-secret")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")

    # Raw msg + args, not getMessage(): some botocore DEBUG records do not format.
    seen: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record):
            seen.append(f"{record.msg} {record.args!r}")

    # On the two loggers directly rather than the root, where pytest's own
    # handler would trip over those unformattable botocore records.
    handler = _Collect(level=logging.DEBUG)
    loggers = [logging.getLogger("botocore.auth"), logging.getLogger(rfu.__name__)]
    saved = [(lg.level, lg.propagate) for lg in loggers]
    for lg in loggers:
        lg.setLevel(logging.DEBUG)  # setLevel, not an attribute write: it clears the level cache
        lg.propagate = False
        lg.addHandler(handler)
    try:
        url = rfu.presign_s3_url("s3://mybucket/dir/plate.czi")
    finally:
        for lg, (level, propagate) in zip(loggers, saved, strict=True):
            lg.removeHandler(handler)
            lg.setLevel(level)
            lg.propagate = propagate

    text = "\n".join(seen)
    signature = url.split("X-Amz-Signature=")[1]
    assert signature not in text
    assert "AKIAFAKEFAKEFAKE" not in text
    assert "s3://mybucket/dir/plate.czi" in text
    assert url.startswith("https://")
    assert "X-Amz-Signature=" in url
    assert "%2Fus-west-2%2Fs3%2F" in url
    assert f"X-Amz-Expires={rfu._PRESIGN_TTL_S}" in url


@pytest.mark.unit
def test_czi_stream_url_passes_non_s3_through(monkeypatch):
    monkeypatch.setattr(rfu, "presign_s3_url", lambda _u: pytest.fail("must not presign"))
    for path in ("/data/a.czi", "https://host/a.czi?sig=1", "C:\\data\\a.czi"):
        assert rfu.czi_stream_url(path) == path


@pytest.mark.unit
def test_s3_czi_no_longer_needs_the_gpl_plugin():
    """s3:// is presigned for libCZI, so only schemes it cannot stream need bioio-czi."""
    assert rfu.czi_url_needs_bioio_plugin("s3://bucket/i.czi") is False
    assert rfu.czi_url_needs_bioio_plugin("gs://bucket/i.czi") is True


@pytest.mark.unit
def test_redact_url_replaces_url_and_bare_query():
    url = f"https://b.s3.amazonaws.com/a.czi?{_SECRET}"
    text = f'Error opening the file "{url}" (query was {_SECRET})'
    out = rfu.redact_url(text, url, "s3://b/a.czi")
    assert "deadbeef" not in out and "AKIASECRET" not in out
    assert "s3://b/a.czi" in out


@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "shown"),
    [
        (f"https://b.s3.amazonaws.com/a.czi?{_SECRET}#frag", "https://b.s3.amazonaws.com/a.czi"),
        (f"s3://bucket/key/a.nd2?{_SECRET}", "s3://bucket/key/a.nd2"),
        ("https://user:pw@host.example/a.czi", "https://host.example/a.czi"),
        ("s3://bucket/a.nd2", "s3://bucket/a.nd2"),
        ("/data/run?1/a.nd2", "/data/run?1/a.nd2"),
        (r"C:\data\a.nd2", r"C:\data\a.nd2"),
    ],
)
def test_url_for_display_drops_query_fragment_and_userinfo_but_keeps_local_paths(path, shown):
    assert rfu.url_for_display(path) == shown


# --- CZIReader boundary ------------------------------------------------------


def _fake_pylibczirw(monkeypatch, open_error=None, read_error=None):
    """Install a fake _pylibCZIrw whose reader records the location it was opened on."""
    opened = []

    class _Reader:
        def __init__(self, stream_class, location, _cache):
            if open_error is not None:
                raise RuntimeError(open_error.format(url=location))
            opened.append((stream_class, location))

        def GetDimensionSize(self, _d):  # noqa: N802 - libCZI's name
            return 1

        def GetChannelPixelType(self, _c):  # noqa: N802
            return 1

        def GetSubBlockStats(self):  # noqa: N802
            box = fake.IntRect()
            box.x, box.y, box.w, box.h = 0, 0, 4, 3
            return types.SimpleNamespace(boundingBoxLayer0Only=box, sceneBoundingBoxes={})

        def GetXmlMetadata(self):  # noqa: N802
            return "<ImageDocument/>"

        def GetSingleChannelScalingTileAccessorData(self, *_args):  # noqa: N802
            raise RuntimeError(read_error.format(url=opened[-1][1]))

        def close(self):
            pass

    fake = types.ModuleType("_pylibCZIrw")
    fake.czi_reader = _Reader
    fake.SubBlockCacheOptions = type(
        "SubBlockCacheOptions",
        (),
        {"__init__": lambda self: setattr(self, "pruneOptions", types.SimpleNamespace())},
    )
    fake.CacheType = type("CacheType", (), {"Standard": "Standard"})
    fake.PixelType = type("PixelType", (), {"Gray8": 0, "Gray16": 1, "Gray32": 2, "Gray32Float": 3})
    fake.RgbFloatColor = type("RgbFloatColor", (), {"r": 0.0, "g": 0.0, "b": 0.0})
    fake.IntRect = type("IntRect", (), {})
    fake.DimensionIndex = types.SimpleNamespace(S="S", C="C", T="T", Z="Z")
    monkeypatch.setitem(sys.modules, "_pylibCZIrw", fake)
    monkeypatch.delitem(sys.modules, "bfs2.io.czi_reader", raising=False)
    import bfs2.io.czi_reader as czi_reader

    monkeypatch.setattr(czi_reader, "_czi_metadata_cache", {})
    monkeypatch.setattr(czi_reader, "_remote_reader_pool", {})
    monkeypatch.setattr(czi_reader, "_cache_lock", threading.Lock())
    return czi_reader, opened


_SIGNED = f"https://bucket.s3.amazonaws.com/plate.czi?{_SECRET}"


@pytest.mark.unit
def test_czireader_opens_s3_through_curl_with_presigned_url(monkeypatch, caplog):
    """libCZI gets the presigned https URL; everything user-visible keeps s3://."""
    monkeypatch.setattr(rfu, "presign_s3_url", lambda _u: _SIGNED, raising=False)
    czi_reader, opened = _fake_pylibczirw(monkeypatch)

    with caplog.at_level(logging.DEBUG):
        reader = czi_reader.CZIReader("s3://bucket/plate.czi")
        reader.close()

    assert opened == [("curl", _SIGNED)]
    assert reader.path == "s3://bucket/plate.czi"
    assert "s3://bucket/plate.czi" in czi_reader._czi_metadata_cache
    assert "deadbeef" not in caplog.text and "AKIASECRET" not in caplog.text
    assert "s3://bucket/plate.czi" in caplog.text


@pytest.mark.unit
def test_czireader_open_error_does_not_leak_presigned_url(monkeypatch, caplog):
    """libCZI quotes the location it failed on; for s3:// that must be the s3:// form."""
    monkeypatch.setattr(rfu, "presign_s3_url", lambda _u: _SIGNED, raising=False)
    czi_reader, _ = _fake_pylibczirw(monkeypatch, open_error='Error opening the file "{url}": HTTP 403')

    with caplog.at_level(logging.DEBUG), pytest.raises(RuntimeError) as excinfo:
        czi_reader.CZIReader("s3://bucket/plate.czi")

    message = str(excinfo.value)
    assert "s3://bucket/plate.czi" in message
    assert "HTTP 403" in message
    for leaked in ("deadbeef", "AKIASECRET", "X-Amz-Signature"):
        assert leaked not in message
        assert leaked not in caplog.text
    # The original exception (which quotes the URL) must not ride along in the traceback.
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True


@pytest.mark.unit
def test_czireader_read_error_does_not_leak_presigned_url(monkeypatch):
    monkeypatch.setattr(rfu, "presign_s3_url", lambda _u: _SIGNED, raising=False)
    czi_reader, _ = _fake_pylibczirw(monkeypatch, read_error="curl failed on {url}")

    with czi_reader.CZIReader("s3://bucket/plate.czi") as reader:
        with pytest.raises(RuntimeError) as excinfo:
            reader.read_frame(0, 0, 0)

    assert "deadbeef" not in str(excinfo.value)
    assert "s3://bucket/plate.czi" in str(excinfo.value)


@pytest.mark.unit
def test_czireader_local_errors_are_untouched(monkeypatch):
    """No translation means nothing to redact: local errors propagate as they were."""
    czi_reader, _ = _fake_pylibczirw(monkeypatch, open_error="Error opening the file {url}")
    with pytest.raises(RuntimeError) as excinfo:
        czi_reader.CZIReader("/data/plate.czi")
    assert str(excinfo.value) == "Error opening the file /data/plate.czi"


@pytest.mark.unit
def test_extract_metadata_routes_s3_czi_to_pylibczirw(monkeypatch):
    """An s3:// CZI takes the pylibczirw path, not BioImage + the GPL plugin."""
    import bfs2.io.metadata_extractor as me

    sentinel = object()
    monkeypatch.setattr(me, "_extract_metadata_czi", lambda path, scene=None: sentinel)
    monkeypatch.setattr(me, "get_bioimage_kwargs", lambda _p: pytest.fail("s3:// CZI routed to BioImage"))

    assert me.extract_metadata("s3://bucket/plate.czi") is sentinel


# --- Expired signature: one re-sign and one retry ---------------------------

# What libCZI actually raises when its curl stream reads an expired URL: it does
# not check the HTTP status, so S3's 403 XML body is read as file bytes.
_LIBCZI_SHORT_READ = "Not enough data read at offset 0 -> requested: 544 bytes, actually got 365 bytes."
# S3's real body for a presigned URL past its X-Amz-Expires (captured from S3).
_S3_EXPIRED_BODY = (
    '<?xml version="1.0" encoding="UTF-8"?>\n<Error><Code>AccessDenied</Code>'
    "<Message>Request has expired</Message><X-Amz-Expires>1</X-Amz-Expires></Error>"
)


def _signing_sequence(monkeypatch):
    """presign_s3_url fake that mints a new URL each time the cache is empty."""
    minted: list[str] = []

    def fake_presign(url):
        cached = rfu._presigned_urls.get(url)
        if cached:
            return cached
        minted.append(f"https://bucket.s3.amazonaws.com/plate.czi?n={len(minted) + 1}&{_SECRET}")
        rfu._presigned_urls[url] = minted[-1]
        return minted[-1]

    monkeypatch.setattr(rfu, "presign_s3_url", fake_presign, raising=False)
    return minted


def _fake_s3_probe(monkeypatch, expired_urls, body=_S3_EXPIRED_BODY, status=403):
    """requests.get fake answering S3's expired-URL response for ``expired_urls``."""
    probes: list[str] = []

    def fake_get(url, headers=None, timeout=None):
        probes.append(url)
        if url in expired_urls:
            return types.SimpleNamespace(status_code=status, text=body)
        return types.SimpleNamespace(status_code=206, text="x")

    monkeypatch.setattr(rfu.requests, "get", fake_get)
    return probes


def _fake_expiring_pylibczirw(monkeypatch, expired_urls, error=_LIBCZI_SHORT_READ):
    """A _pylibCZIrw whose readers fail every read once their URL is in ``expired_urls``."""
    czi_reader, opened = _fake_pylibczirw(monkeypatch)
    base = czi_reader._pylibCZIrw.czi_reader
    reads: list[str] = []

    class _Reader(base):
        def __init__(self, stream_class, location, cache):
            super().__init__(stream_class, location, cache)
            self.location = location

        def GetSingleChannelScalingTileAccessorData(self, *_args):  # noqa: N802
            reads.append(self.location)
            if self.location in expired_urls:
                raise RuntimeError(error.format(url=self.location))
            return np.ones((3, 4), dtype=np.uint16)

    monkeypatch.setattr(czi_reader._pylibCZIrw, "czi_reader", _Reader)
    return czi_reader, opened, reads


@pytest.mark.unit
def test_presigned_url_expired_recognises_s3_expiry_responses(monkeypatch):
    signed = f"https://bucket.s3.amazonaws.com/plate.czi?{_SECRET}"
    _fake_s3_probe(monkeypatch, {signed})
    assert rfu.presigned_url_expired(signed) is True

    sts = "<Error><Code>ExpiredToken</Code><Message>The provided token has expired.</Message></Error>"
    _fake_s3_probe(monkeypatch, {signed}, body=sts, status=400)
    assert rfu.presigned_url_expired(signed) is True

    denied = "<Error><Code>AccessDenied</Code><Message>Access Denied</Message></Error>"
    _fake_s3_probe(monkeypatch, {signed}, body=denied)
    assert rfu.presigned_url_expired(signed) is False

    _fake_s3_probe(monkeypatch, set())
    assert rfu.presigned_url_expired(signed) is False


@pytest.mark.unit
def test_presigned_url_expired_never_probes_an_unsigned_url(monkeypatch):
    probes = _fake_s3_probe(monkeypatch, set())
    assert rfu.presigned_url_expired("https://bucket.s3.amazonaws.com/plate.czi") is False
    assert probes == []


@pytest.mark.unit
def test_presigned_url_expired_treats_a_failed_probe_as_not_expired(monkeypatch):
    def boom(*_a, **_k):
        raise rfu.requests.ConnectionError("down")

    monkeypatch.setattr(rfu.requests, "get", boom)
    assert rfu.presigned_url_expired(f"https://b.s3.amazonaws.com/k?{_SECRET}") is False


@pytest.mark.unit
@pytest.mark.parametrize("workers", [1, 4])
def test_czireader_expired_signature_is_resigned_once_and_retried(monkeypatch, caplog, workers):
    """A URL that expires mid-stack is re-signed once, and the stack still reads."""
    minted = _signing_sequence(monkeypatch)
    expired: set[str] = set()
    czi_reader, opened, _reads = _fake_expiring_pylibczirw(monkeypatch, expired)
    probes = _fake_s3_probe(monkeypatch, expired)
    monkeypatch.setattr(czi_reader.CZIReader, "_load_metadata", _three_z_metadata)

    with caplog.at_level(logging.DEBUG):
        with czi_reader.CZIReader("s3://bucket/plate.czi") as reader:
            reader.read_zstack(0, 0, max_workers=workers)
            expired.add(minted[0])  # the signature runs out between two stacks' reads
            stack = reader.read_zstack(0, 0, max_workers=workers)

    assert stack.shape == (3, 3, 4) and (stack == 1).all()
    assert len(minted) == 2, "exactly one re-sign"
    assert set(probes) == {minted[0]}
    assert any(loc == minted[1] for _cls, loc in opened)
    # Nothing opened on the dead URL is parked for the next CZIReader.
    assert all(url != minted[0] for url, _mb in czi_reader._remote_reader_pool)
    for leaked in ("deadbeef", "AKIASECRET", "X-Amz-Signature"):
        assert leaked not in caplog.text
    assert "s3://bucket/plate.czi" in caplog.text


@pytest.mark.unit
def test_czireader_non_expiry_error_is_not_retried(monkeypatch):
    minted = _signing_sequence(monkeypatch)
    broken: set[str] = set()
    czi_reader, _opened, reads = _fake_expiring_pylibczirw(monkeypatch, broken, error="Invalid subblock magic")
    probes = _fake_s3_probe(monkeypatch, set())  # S3 says the URL is fine
    monkeypatch.setattr(czi_reader.CZIReader, "_load_metadata", _three_z_metadata)

    with czi_reader.CZIReader("s3://bucket/plate.czi") as reader:
        broken.add(minted[0])
        with pytest.raises(RuntimeError, match="Invalid subblock magic"):
            reader.read_frame(0, 0, 0)

    assert len(minted) == 1, "no re-sign"
    assert len(reads) == 1, "no retry"
    assert probes == [minted[0]]


@pytest.mark.unit
def test_czireader_second_consecutive_expiry_is_raised_not_looped(monkeypatch, caplog):
    minted = _signing_sequence(monkeypatch)

    class _EveryUrl(set):
        def __contains__(self, _item):
            return True

    always = _EveryUrl()
    czi_reader, _opened, reads = _fake_expiring_pylibczirw(monkeypatch, always, error="curl read failed on {url}")
    _fake_s3_probe(monkeypatch, always)
    monkeypatch.setattr(czi_reader.CZIReader, "_load_metadata", _three_z_metadata)

    with caplog.at_level(logging.DEBUG):
        with czi_reader.CZIReader("s3://bucket/plate.czi") as reader:
            with pytest.raises(RuntimeError) as excinfo:
                reader.read_frame(0, 0, 0)
            # Once a fresh signature has failed too, later reads do not re-sign again.
            with pytest.raises(RuntimeError):
                reader.read_frame(0, 0, 1)

    assert len(minted) == 2, "one re-sign, then give up"
    assert len(reads) == 3, "first read, one retry, then the later read once"
    message = str(excinfo.value)
    assert message == "curl read failed on s3://bucket/plate.czi"
    assert excinfo.value.__cause__ is None and excinfo.value.__suppress_context__ is True
    for leaked in ("deadbeef", "AKIASECRET", "X-Amz-Signature"):
        assert leaked not in message
        assert leaked not in caplog.text


@pytest.mark.unit
def test_presigned_url_expiry_probe_does_not_log_the_url(monkeypatch, caplog):
    """urllib3 logs each request line, query string included, at DEBUG."""
    signed = f"https://bucket.s3.amazonaws.com/plate.czi?{_SECRET}"

    def fake_get(url, headers=None, timeout=None):
        logging.getLogger("urllib3.connectionpool").debug('https://bucket:443 "GET %s HTTP/1.1" 403 173', url)
        return types.SimpleNamespace(status_code=403, text=_S3_EXPIRED_BODY)

    monkeypatch.setattr(rfu.requests, "get", fake_get)
    with caplog.at_level(logging.DEBUG):
        assert rfu.presigned_url_expired(signed) is True
    assert "deadbeef" not in caplog.text and "AKIASECRET" not in caplog.text


@pytest.mark.unit
def test_czireader_idle_readers_on_the_expired_url_are_not_reused(monkeypatch):
    """A parallel read leaves readers on the old URL in the free-list; the retry must not take one."""
    minted = _signing_sequence(monkeypatch)
    expired: set[str] = set()
    czi_reader, opened, reads = _fake_expiring_pylibczirw(monkeypatch, expired)
    _fake_s3_probe(monkeypatch, expired)
    monkeypatch.setattr(czi_reader.CZIReader, "_load_metadata", _three_z_metadata)

    with czi_reader.CZIReader("s3://bucket/plate.czi") as reader:
        reader.read_zstack(0, 0, max_workers=3)
        assert reader._pool_readers, "the parallel read parks its readers on the instance"
        expired.add(minted[0])
        stack = reader.read_zstack(0, 0, max_workers=1)

    assert (stack == 1).all()
    assert len(minted) == 2
    assert reads.count(minted[0]) == 3 + 1, "one failed read on the old URL, then only the new one"


@pytest.mark.unit
def test_czireader_http_url_is_never_probed_or_resigned(monkeypatch):
    """A user-supplied https URL is not ours to re-sign: its errors propagate untouched."""
    url = f"https://example.org/plate.czi?{_SECRET}"
    czi_reader, _opened, reads = _fake_expiring_pylibczirw(monkeypatch, {url})
    probes = _fake_s3_probe(monkeypatch, {url})
    monkeypatch.setattr(czi_reader.CZIReader, "_load_metadata", _three_z_metadata)

    with czi_reader.CZIReader(url) as reader, pytest.raises(RuntimeError):
        reader.read_frame(0, 0, 0)
    assert probes == [] and len(reads) == 1


def _three_z_metadata(self):
    """Metadata for a 1T 1C 3Z 1S 3x4 uint16 file, without asking the fake reader."""
    self._apply_cached_metadata(
        {
            "num_scenes": 1,
            "num_channels": 1,
            "num_timepoints": 1,
            "num_z": 3,
            "absent_plane_dims": frozenset(),  # 1T 1C 3Z: every plane dimension is present
            "pixel_type": 1,
            "dtype": np.dtype("uint16"),
            "width": 4,
            "height": 3,
            "bbox_x": 0,
            "bbox_y": 0,
            "scene_bboxes": {},
            "scene_indices": [0],
            "pixel_size_xy": None,
            "pixel_size_y": None,
            "pixel_size_z": None,
        }
    )


class _Where(set):
    """A set-like view whose membership is decided by a predicate, so it can change mid-test."""

    def __init__(self, predicate):
        super().__init__()
        self._predicate = predicate

    def __contains__(self, item):
        return self._predicate(item)


@pytest.mark.unit
def test_czireader_a_non_expiry_retry_failure_does_not_block_a_later_renewal(monkeypatch):
    """One bad read after a re-sign must not disable renewal for the reader's life.

    The retry on the freshly signed URL fails for a reason that is not expiry (a
    transient network error: S3 says that URL is still valid). Latching on that
    made the next genuine expiry, hours into a long job, fail instead of renewing.
    """
    minted = _signing_sequence(monkeypatch)
    phase = {"second_url_expired": False}

    def url_number(url):
        return int(url.split("n=")[1].split("&")[0])

    failing = _Where(lambda url: url_number(url) in (1, 2))
    expired = _Where(lambda url: url_number(url) == 1 or (url_number(url) == 2 and phase["second_url_expired"]))
    czi_reader, _opened, _reads = _fake_expiring_pylibczirw(monkeypatch, failing, error="curl read failed on {url}")
    _fake_s3_probe(monkeypatch, expired)
    monkeypatch.setattr(czi_reader.CZIReader, "_load_metadata", _three_z_metadata)

    with czi_reader.CZIReader("s3://bucket/plate.czi") as reader:
        with pytest.raises(RuntimeError):
            reader.read_frame(0, 0, 0)  # 1 expires -> re-sign to 2 -> 2 fails transiently
        phase["second_url_expired"] = True  # later, 2 genuinely expires
        frame = reader.read_frame(0, 0, 1)

    assert frame.shape == (3, 4), "the later genuine expiry must be renewed and the read retried"
    assert len(minted) == 3, "re-signed once for each genuine expiry"


@pytest.mark.unit
def test_czireader_an_index_error_on_retry_never_latches_renewal(monkeypatch):
    """A bad plane index is the caller's error, not the signature's; do not even probe."""
    _signing_sequence(monkeypatch)
    probes = _fake_s3_probe(monkeypatch, set())
    czi_reader, _opened, _reads = _fake_expiring_pylibczirw(monkeypatch, set())
    monkeypatch.setattr(czi_reader.CZIReader, "_load_metadata", _three_z_metadata)

    with czi_reader.CZIReader("s3://bucket/plate.czi") as reader:
        reader._latch_renewal_if_fresh_url_expired(IndexError("Z index 3 out of range"))
        assert reader._renewal_failed is False
        assert probes == [], "an IndexError is not a reason to ask S3 anything"
