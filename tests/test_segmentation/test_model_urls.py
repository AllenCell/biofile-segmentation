"""bfs2.segmentation.model_urls: weights named by URL are downloaded once, verified and cached.

A local ``http.server`` (tests/test_segmentation/conftest.py) stands in for S3/https: no network, no Cellpose.
The entry points that resolve the setting are covered in test_model_url_resolution.py.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

import bfs2.segmentation.model_urls as model_urls
from bfs2.segmentation.model_urls import (
    ModelURLError,
    cached_model_path,
    fetch_model_url,
    is_model_url,
    model_url_problem,
    parse_model_url,
)

pytestmark = pytest.mark.unit

SHA = hashlib.sha256(b"").hexdigest()


@pytest.fixture
def cache(model_cache, monkeypatch):
    """The empty cache, in a fresh process: nothing verified yet."""
    monkeypatch.setattr(model_urls, "_verified", {})
    return model_cache


def _leftovers(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.rglob("*") if ".part-" in p.name or p.name.endswith(".tmp"))


# ---------------------------------------------------------------- download, cache, reuse
def test_a_url_downloads_once_into_the_cellpose_cache_and_is_reused_without_a_second_download(
    cache, weights_server, caplog
):
    caplog.set_level("INFO", logger="bfs2.segmentation.model_urls")
    path = fetch_model_url(weights_server.url)

    assert path.read_bytes() == weights_server.weights
    assert path.name == "H2B_3D_compare_cpdino" and path.parent.parent == cache
    assert len(path.parent.name) == 12, "one folder per URL, named by a short hash of it"
    assert weights_server.gets == ["/models/H2B_3D_compare_cpdino"]
    assert fetch_model_url(weights_server.url) == path and len(weights_server.gets) == 1, "this process asks once"

    model_urls._verified.clear()  # a later run
    caplog.clear()
    assert fetch_model_url(weights_server.url) == path
    assert len(weights_server.gets) == 1, "a cached copy is reused without the network"
    assert any("Using cached" in r.message and weights_server.sha in r.message for r in caplog.records)


def test_without_a_pin_the_run_logs_the_sha256_of_what_it_loaded(cache, weights_server, caplog):
    caplog.set_level("INFO", logger="bfs2.segmentation.model_urls")
    fetch_model_url(f"{weights_server.base}/models/H2B_3D_compare_cpdino")
    assert any(r.levelname == "INFO" and f"sha256 {weights_server.sha}" in r.message for r in caplog.records)


def test_a_cached_copy_is_used_offline(cache, weights_server):
    path = fetch_model_url(weights_server.url)
    weights_server.shutdown()
    weights_server.server_close()
    model_urls._verified.clear()
    assert fetch_model_url(weights_server.url) == path
    assert model_url_problem(weights_server.url) is None, "the start-of-stage check accepts it offline"


# ---------------------------------------------------------------- integrity
def test_a_pin_the_download_does_not_match_is_refused_and_nothing_is_cached(cache, weights_server):
    url = f"{weights_server.base}/models/H2B_3D_compare_cpdino#sha256={'0' * 64}"
    with pytest.raises(ModelURLError, match=f"downloaded with sha256 {weights_server.sha}, but the URL pins 0+"):
        fetch_model_url(url)
    assert not cached_model_path(url).exists() and _leftovers(cache) == []


def test_a_cached_copy_whose_size_changed_is_verified_and_refused(cache, weights_server):
    path = fetch_model_url(weights_server.url)
    with open(path, "ab") as f:
        f.write(b"tail")
    model_urls._verified.clear()
    with pytest.raises(ModelURLError, match="changed on disk.*Delete it"):
        fetch_model_url(weights_server.url)
    # Without a pin, the sha256 recorded at download is the reference.
    with pytest.raises(ModelURLError, match="it had when downloaded"):
        fetch_model_url(weights_server.url.split("#")[0])


def test_a_same_size_replacement_of_a_cached_copy_is_caught(cache, weights_server):
    """Another process rewriting the file keeps its size but not its mtime."""
    path = fetch_model_url(weights_server.url)
    before = path.stat()
    path.write_bytes(bytes(reversed(weights_server.weights)))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 10**9))
    with pytest.raises(ModelURLError, match="changed on disk"):
        fetch_model_url(weights_server.url)  # this process, which already checked it once
    model_urls._verified.clear()
    with pytest.raises(ModelURLError, match="changed on disk"):
        fetch_model_url(weights_server.url)  # a later run


def _no_hard_links(src, dst):
    raise PermissionError(1, "Operation not permitted")


@pytest.mark.parametrize("hard_links", [True, False], ids=["hard links", "no hard links"])
def test_a_concurrent_download_of_other_bytes_never_replaces_the_file_a_pinned_caller_returns(
    cache, monkeypatch, hard_links
):
    """Another process (in a thread, since it does not share this one's lock) downloads the same URL after
    the file there changed, and finishes while this one is between publishing its verified copy and
    recording it."""
    first, second = b"weights v1" * 1000, b"weights v2" * 1000
    pin = hashlib.sha256(first).hexdigest()
    served = iter([first, second])

    @contextmanager
    def server(url):
        body = next(served)
        yield iter([body]), len(body)

    blocked = threading.Event()  # set once the other process has finished, or waits for this one

    class Clock:  # the module's ``time``: tells the test when the other process starts to wait
        def __getattr__(self, name):
            return getattr(time, name)

        def sleep(self, seconds):
            blocked.set()
            time.sleep(seconds)

    monkeypatch.setattr(model_urls, "_remote_chunks", server)
    if not hard_links:
        monkeypatch.setattr(model_urls.os, "link", _no_hard_links)
    monkeypatch.setattr(model_urls, "time", Clock())
    url = "https://example.org/models/w.pt"
    write_record = model_urls._write_record
    other: list[threading.Thread] = []
    errors: list[BaseException] = []

    def other_process(target):
        try:
            model_urls._download(url, None, target)  # unpinned, so it takes the new bytes
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
            errors.append(exc)
        finally:
            blocked.set()

    def record_while_another_process_publishes(target, shown, sha):
        if not other:
            other.append(threading.Thread(target=other_process, args=(target,), daemon=True))
            other[0].start()
            assert blocked.wait(30), "the other process neither finished nor waited"
        write_record(target, shown, sha)

    monkeypatch.setattr(model_urls, "_write_record", record_while_another_process_publishes)
    path = fetch_model_url(f"{url}#sha256={pin}")
    other[0].join(30)
    assert not other[0].is_alive() and errors == []
    assert path.read_bytes() == first, "the returned file holds the bytes this caller pinned"
    record = json.loads(path.with_name(f"{path.name}.source.json").read_text(encoding="utf-8"))
    assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(), "the record describes the file there"
    assert (record["size"], record["mtime_ns"]) == model_urls._stamp(path)
    assert _leftovers(cache) == [] and list(cache.rglob("*.claim")) == []


def test_a_filesystem_without_hard_links_still_publishes_the_download(cache, weights_server, monkeypatch):
    monkeypatch.setattr(model_urls.os, "link", _no_hard_links)
    path = fetch_model_url(weights_server.url)
    assert path.read_bytes() == weights_server.weights and _leftovers(cache) == []
    assert list(cache.rglob("*.claim")) == [], "the claim is released"


def test_a_hard_link_waits_for_the_claim_of_a_process_renaming_other_bytes_onto_the_target(cache, monkeypatch):
    """Two processes publish different bytes at once. This one, pinned, cannot hard-link, so it renames; the
    other (in a thread, since it does not share this one's lock) can. Once this one holds the claim and has
    found the target absent, the other tries to publish before this one renames. Linking then would put a
    file there that this rename replaces, and the other's record would describe a file it never wrote."""
    first, second = b"weights v1" * 1000, b"weights v2" * 1000
    pin = hashlib.sha256(first).hexdigest()
    served = iter([first, second])

    @contextmanager
    def server(url):
        body = next(served)
        yield iter([body]), len(body)

    renamer = threading.current_thread()
    tried = threading.Event()  # set once the other process has linked, waits for this one, or has finished
    returned = threading.Event()  # set once this process has published and returned
    link = os.link

    def link_only_in_the_other_process(src, dst):
        if threading.current_thread() is renamer:
            _no_hard_links(src, dst)
        link(src, dst)
        tried.set()
        assert returned.wait(30), "this process never returned"  # it renames and records before this records

    class Clock:  # the module's ``time``: tells the test when the other process starts to wait
        def __getattr__(self, name):
            return getattr(time, name)

        def sleep(self, seconds):
            tried.set()
            time.sleep(seconds)

    monkeypatch.setattr(model_urls, "_remote_chunks", server)
    monkeypatch.setattr(model_urls.os, "link", link_only_in_the_other_process)
    monkeypatch.setattr(model_urls, "time", Clock())
    url = "https://example.org/models/w.pt"
    target = cached_model_path(url)
    replace = model_urls.atomic_replace
    other: list[threading.Thread] = []
    errors: list[BaseException] = []

    def other_process():
        try:
            model_urls._download(url, None, target)  # unpinned, so it takes the other bytes
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
            errors.append(exc)
        finally:
            tried.set()

    def rename_once_the_other_process_tries_to_publish(src, dst):
        if not other:  # this process's rename onto the target: it holds the claim and found the target absent
            other.append(threading.Thread(target=other_process, daemon=True))
            other[0].start()
            assert tried.wait(30), "the other process neither linked, waited nor finished"
        replace(src, dst)

    monkeypatch.setattr(model_urls, "atomic_replace", rename_once_the_other_process_tries_to_publish)
    path = fetch_model_url(f"{url}#sha256={pin}")
    returned.set()
    other[0].join(30)
    assert not other[0].is_alive() and errors == []
    assert path == target and path.read_bytes() == first, "the returned file holds the bytes this caller pinned"
    record = json.loads(path.with_name(f"{path.name}.source.json").read_text(encoding="utf-8"))
    assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(), "the record describes the file there"
    assert (record["size"], record["mtime_ns"]) == model_urls._stamp(path)
    assert _leftovers(cache) == [] and list(cache.rglob("*.claim")) == []


def test_a_claim_older_than_the_wait_fails_naming_the_file_to_delete(cache, weights_server, monkeypatch):
    monkeypatch.setattr(model_urls.os, "link", _no_hard_links)
    monkeypatch.setattr(model_urls, "_CLAIM_STALE_S", 0.2)
    target = cached_model_path(weights_server.url)
    target.parent.mkdir(parents=True)
    claim = target.with_name(f"{target.name}.claim")
    claim.touch()
    with pytest.raises(ModelURLError, match=f"delete {re.escape(str(claim))} and run again"):
        fetch_model_url(weights_server.url)
    assert claim.exists(), "the claim is left for the user, who can tell whether its holder still runs"
    assert not target.exists() and _leftovers(cache) == []


def test_two_waiters_at_the_wait_limit_together_both_fail_and_neither_breaks_the_claim(cache, monkeypatch):
    """Both waiters (threads, since processes do not share this one's lock) are past the wait limit on one
    leftover claim before either acts. Were either to remove it, the second could remove the claim the
    first had just taken, and both would publish."""

    @contextmanager
    def server(url):
        yield iter([b"weights" * 1000]), 7000

    together = threading.Barrier(2, timeout=30)
    own = threading.local()  # each waiter's clock, which only a poll moves

    class Clock:  # the module's ``time``: one poll takes a waiter past the limit, and both read it there together
        def __getattr__(self, name):
            return getattr(time, name)

        def monotonic(self):
            if getattr(own, "polled", False) and not getattr(own, "met", False):
                own.met = True
                together.wait()
            return getattr(own, "now", 0.0)

        def sleep(self, seconds):
            own.polled = True
            own.now = getattr(own, "now", 0.0) + model_urls._CLAIM_STALE_S

    monkeypatch.setattr(model_urls, "_remote_chunks", server)
    monkeypatch.setattr(model_urls.os, "link", _no_hard_links)
    monkeypatch.setattr(model_urls, "time", Clock())
    url = "https://example.org/models/w.pt"
    target = cached_model_path(url)
    target.parent.mkdir(parents=True)
    claim = target.with_name(f"{target.name}.claim")
    claim.touch()
    errors: list[BaseException] = []

    def waiter():
        try:
            model_urls._download(url, None, target)
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
            errors.append(exc)

    waiters = [threading.Thread(target=waiter, daemon=True) for _ in range(2)]
    for thread in waiters:
        thread.start()
    for thread in waiters:
        thread.join(30)
    assert not any(thread.is_alive() for thread in waiters)
    assert [type(exc) for exc in errors] == [ModelURLError, ModelURLError], errors
    assert all(str(claim) in str(exc) for exc in errors)
    assert claim.exists() and not target.exists(), "neither removed the claim nor published"
    assert _leftovers(cache) == []


def test_a_new_pin_on_a_cached_copy_is_checked_against_the_file(cache, weights_server):
    plain = weights_server.url.split("#")[0]
    path = fetch_model_url(plain)
    assert fetch_model_url(f"{plain}#sha256={weights_server.sha.upper()}") == path, "the right pin, either case"
    with pytest.raises(ModelURLError, match="the URL pins it"):
        fetch_model_url(f"{plain}#sha256={'f' * 64}")


def test_a_cache_folder_that_cannot_be_created_fails_as_a_model_url_error(cache, weights_server):
    cache.parent.mkdir(parents=True)
    cache.write_text("a file where the cache folder goes", encoding="utf-8")
    with pytest.raises(ModelURLError, match="Cannot cache Cellpose weights .*CELLPOSE_LOCAL_MODELS_PATH"):
        fetch_model_url(weights_server.url)


def test_a_record_that_cannot_be_written_fails_as_a_model_url_error_and_keeps_the_weights(
    cache, weights_server, monkeypatch
):
    def refuse(*args):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(model_urls, "_write_record", refuse)
    with pytest.raises(ModelURLError, match="Cannot cache .*Permission denied"):
        fetch_model_url(weights_server.url)
    assert cached_model_path(weights_server.url).read_bytes() == weights_server.weights, "published, not removed"


def test_a_partial_download_is_never_used(cache, weights_server):
    url = f"{weights_server.base}/short/H2B_3D_compare_cpdino"
    with pytest.raises(ModelURLError, match="Could not download"):
        fetch_model_url(url)
    assert not cached_model_path(url).exists() and _leftovers(cache) == []


def test_a_short_download_the_transport_does_not_report_is_refused(cache, monkeypatch):
    """The byte count is checked even when nothing raises."""

    @contextmanager
    def short(url):
        yield iter([b"x" * 400]), 1000

    monkeypatch.setattr(model_urls, "_remote_chunks", short)
    url = "https://example.org/models/w.pt"
    with pytest.raises(ModelURLError, match="ended after 400 of 1000 bytes"):
        fetch_model_url(url)
    assert not cached_model_path(url).exists() and _leftovers(cache) == []


def test_an_interrupted_download_leaves_nothing_behind(cache, monkeypatch):
    def chunks():
        yield b"x" * 400
        raise KeyboardInterrupt

    @contextmanager
    def interrupted(url):
        yield chunks(), 1000

    monkeypatch.setattr(model_urls, "_remote_chunks", interrupted)
    url = "https://example.org/models/w.pt"
    with pytest.raises(KeyboardInterrupt):
        fetch_model_url(url)
    assert not cached_model_path(url).exists() and _leftovers(cache) == []


def test_an_s3_url_is_read_through_the_s3_helper(cache, monkeypatch):
    weights = b"cpsam weights"
    opened = []

    class _S3File(io.BytesIO):
        size = len(weights)

    def fake_open(url, block_size):
        opened.append((url, block_size))
        return _S3File(weights)

    monkeypatch.setattr(model_urls, "open_remote_binary", fake_open)
    pin = hashlib.sha256(weights).hexdigest()
    path = fetch_model_url(f"s3://bucket/models/cpsam_20250930_083829#sha256={pin}")
    assert path.read_bytes() == weights and path.name == "cpsam_20250930_083829"
    assert opened == [("s3://bucket/models/cpsam_20250930_083829", model_urls._CHUNK)]


# ---------------------------------------------------------------- naming and parsing
def test_two_urls_with_the_same_file_name_do_not_collide(cache):
    a = cached_model_path("https://a.example.org/run1/weights.pt")
    b = cached_model_path("https://b.example.org/run2/weights.pt")
    assert a.name == b.name == "weights.pt" and a != b


def test_a_pin_or_a_new_signature_names_the_same_cached_file(cache):
    plain = "https://bucket.s3.amazonaws.com/models/w"
    signed = f"{plain}?X-Amz-Algorithm=AWS4&X-Amz-Signature=aaa&X-Amz-Expires=3600"
    resigned = f"{plain}?X-Amz-Algorithm=AWS4&X-Amz-Signature=bbb&X-Amz-Expires=600"
    assert cached_model_path(signed) == cached_model_path(resigned) == cached_model_path(plain)
    assert cached_model_path(f"{plain}#sha256={SHA}") == cached_model_path(plain)
    assert cached_model_path(f"{plain}?version=2") != cached_model_path(plain), "a non-signing query names a file"
    gcs = "https://storage.googleapis.com/bucket/models/w"
    assert cached_model_path(f"{gcs}?X-Goog-Date=1&X-Goog-Signature=aaa") == cached_model_path(
        f"{gcs}?X-Goog-Date=2&X-Goog-Signature=bbb"
    )


def test_a_renewed_azure_sas_names_the_same_cached_file_and_another_blob_version_does_not(cache):
    blob = "https://acct.blob.core.windows.net/models/w.pt"
    first = f"{blob}?sv=2025-07-05&sr=b&sp=r&st=2026-11-01T00%3A00Z&se=2026-11-18T00%3A00Z&spr=https&sig=aaa%3D"
    renewed = f"{blob}?sv=2025-07-05&sr=b&sp=r&st=2026-11-18T00%3A00Z&se=2026-12-18T00%3A00Z&spr=https&sig=bbb%3D"
    assert cached_model_path(first) == cached_model_path(renewed) == cached_model_path(blob)
    delegated = (
        f"{blob}?sv=2025-07-05&sr=b&sp=r&se=2026-12-01T00%3A00Z&skoid=o&sktid=t&skt=2026-11-18T00%3A00Z"
        "&ske=2026-11-25T00%3A00Z&sks=b&skv=2025-07-05&sig=ccc%3D"
    )
    assert cached_model_path(delegated) == cached_model_path(blob), "a user delegation SAS too"

    v1, v2 = "versionid=2026-11-01T00%3A00%3A00.0000000Z", "versionid=2026-11-02T00%3A00%3A00.0000000Z"
    assert cached_model_path(f"{first}&{v1}") == cached_model_path(f"{renewed}&{v1}")
    assert cached_model_path(f"{first}&{v1}") != cached_model_path(f"{first}&{v2}"), "a blob version is a file"
    assert cached_model_path(f"{first}&snapshot=1") != cached_model_path(first), "so is a snapshot"
    assert cached_model_path(f"{blob}?se=1") != cached_model_path(f"{blob}?se=2"), "without sig, not a SAS"


def test_parse_reads_the_pin_and_refuses_what_it_cannot_use():
    assert parse_model_url(f"https://h/w.pt#sha256={SHA.upper()}") == ("https://h/w.pt", SHA)
    assert parse_model_url("s3://bucket/w") == ("s3://bucket/w", None)
    with pytest.raises(ModelURLError, match="64 hex"):
        parse_model_url("https://h/w.pt#sha256=abc")
    with pytest.raises(ModelURLError, match="only fragment"):
        parse_model_url(f"https://h/w.pt#md5={SHA[:32]}")
    with pytest.raises(ModelURLError, match="scheme"):
        parse_model_url("gs://bucket/w.pt")
    with pytest.raises(ModelURLError, match="names no file"):
        parse_model_url("https://h/models/")


@pytest.mark.parametrize(
    "value",
    ["https:///models/H2B", "s3:///models/H2B", "https://reader:PW-SECRET@/models/H2B?X-Amz-Signature=SIG-SECRET"],
)
def test_parse_refuses_a_url_that_names_no_host_without_quoting_its_credentials(value):
    with pytest.raises(ModelURLError, match="names no host") as caught:
        parse_model_url(value)
    assert "SECRET" not in str(caught.value) and "/models/H2B" in str(caught.value)


@pytest.mark.parametrize(
    ("value", "url"),
    [
        ("https://h/w.pt", True),
        ("s3://bucket/w", True),
        ("gs://bucket/w", True),  # a URL, refused by parse_model_url, never mistaken for a path
        ("cpsam", False),
        ("/models/w.pt", False),
        ("C://models/w.pt", False),  # a drive letter, not a scheme
        ("C:\\models\\w.pt", False),
        ("", False),
    ],
)
def test_is_model_url_tells_a_url_from_a_name_or_a_path(value, url):
    assert is_model_url(value) is url


def test_a_presigned_url_never_reaches_an_error_message(cache, weights_server):
    url = f"{weights_server.base}/models/missing.pt?X-Amz-Credential=KEYID&X-Amz-Signature=SECRET"
    with pytest.raises(ModelURLError) as caught:
        fetch_model_url(url)
    assert "SECRET" not in str(caught.value) and "KEYID" not in str(caught.value)
    assert "/models/missing.pt" in str(caught.value)


def test_credentials_in_a_url_reach_the_server_but_never_a_log_or_an_error(cache, weights_server, caplog):
    caplog.set_level("DEBUG")
    secret = "PW-SECRET"
    path = fetch_model_url(weights_server.url.replace("http://", f"http://reader:{secret}@"))
    assert path.read_bytes() == weights_server.weights
    assert weights_server.auth == ["Basic " + base64.b64encode(f"reader:{secret}".encode()).decode()]
    with pytest.raises(ModelURLError) as caught:
        fetch_model_url(f"{weights_server.base}/models/missing.pt".replace("http://", f"http://reader:{secret}@"))
    assert secret not in str(caught.value)
    assert not [r.getMessage() for r in caplog.records if secret in r.getMessage()]


@pytest.mark.parametrize(
    "query",
    [
        "X-Amz-Credential=KEYID&X-Amz-Signature=SECRET",  # AWS SigV4
        "AWSAccessKeyId=KEYID&Signature=SECRET&Expires=1700000000",  # AWS V2
        "X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Credential=KEYID&X-Goog-Signature=SECRET",  # GCS V4
        "GoogleAccessId=KEYID&Expires=1700000000&Signature=SECRET",  # GCS V2
        "sv=2022-11-02&sp=r&sig=SECRET",  # Azure SAS
    ],
)
def test_a_presigned_query_never_reaches_a_log_even_at_debug(cache, weights_server, caplog, query):
    caplog.set_level("DEBUG")
    fetch_model_url(f"{weights_server.base}/models/H2B_3D_compare_cpdino?{query}")
    assert weights_server.gets == [f"/models/H2B_3D_compare_cpdino?{query}"], "the server got the signed URL"
    assert "SECRET" not in caplog.text and "KEYID" not in caplog.text


def test_a_presigned_url_that_cannot_be_reached_never_reaches_a_log_even_at_debug(cache, unreachable_url, caplog):
    """urllib3 logs each retry with its URL, query included, from a logger of its own."""
    caplog.set_level("DEBUG")
    with pytest.raises(ModelURLError, match="Could not download"):
        fetch_model_url(f"{unreachable_url}?X-Amz-Credential=KEYID&X-Amz-Signature=SECRET")
    assert "SECRET" not in caplog.text and "KEYID" not in caplog.text


def test_the_early_check_refuses_an_unreachable_or_malformed_url_and_downloads_nothing(
    cache, weights_server, unreachable_url
):
    assert "Could not download" in (model_url_problem(unreachable_url) or "")
    assert "64 hex" in (model_url_problem("https://h/w.pt#sha256=abc") or "")
    assert "Invalid IPv6" in (model_url_problem("https://[::1/w.pt") or "")
    assert model_url_problem(weights_server.url) is None
    assert not cache.exists(), "a reachable URL is only asked, not downloaded"
