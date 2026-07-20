"""Tests for remote-URL helpers in bfs2.io.remote_file_utils."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.io.remote_file_utils import is_remote_url, unmangle_url

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "path,expected",
    [
        ("https://s3.us-west-2.amazonaws.com/b/x.nd2", True),
        ("http://host/x.nd2", True),
        ("s3://bucket/key.nd2", True),
        ("gs://bucket/key.nd2", True),
        ("/allen/programs/x.nd2", False),
        (r"\\allen\programs\x.nd2", False),
        (Path("/allen/x.nd2"), False),
    ],
)
def test_is_remote_url(path, expected):
    assert is_remote_url(path) is expected


def test_unmangle_url_repairs_path_collapsed_urls():
    # Path() collapses https:// -> https:/ ; unmangle_url restores it
    assert unmangle_url("https:/s3.us-west-2.amazonaws.com/b/br.nd2") == "https://s3.us-west-2.amazonaws.com/b/br.nd2"
    assert unmangle_url("s3:/bucket/key.nd2") == "s3://bucket/key.nd2"
    # already-correct URLs and local paths are untouched
    assert unmangle_url("https://host/x.nd2") == "https://host/x.nd2"
    assert unmangle_url("/allen/programs/x.nd2") == "/allen/programs/x.nd2"
    assert unmangle_url(r"\\allen\x.nd2") == r"\\allen\x.nd2"
