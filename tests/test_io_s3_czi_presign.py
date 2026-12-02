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
