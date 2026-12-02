"""Tests for remote-URL helpers in bfs2.io.remote_file_utils."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.io.remote_file_utils import get_file_extension, is_remote_url, unmangle_url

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


@pytest.mark.parametrize(
    "path",
    [
        "sample",
        "folder.v1/sample",
        "https://example.org/sample?token=synthetic",
        # Real shapes seen in F: filelists: an extensionless TIFF-folder input,
        # and a directory under a dotted parent.
        r"F:\multi_channel_z_timelapse_ome_tif\tif_error_example",
        "/data/.checkpoints/features",
        r"\\allen\aics\lumenoid\data\3500008288_20260317_Nikon0_40X_Stacks",
    ],
)
def test_get_file_extension_extensionless_path_returns_empty(path):
    """Test that get_file_extension returns "" when the final component has no dot."""
    assert get_file_extension(path) == ""


@pytest.mark.parametrize(
    "path,expected",
    [
        ("folder.v1/SAMPLE.ND2?token=synthetic", "nd2"),
        ("https://host/b/x.nd2?X-Amz-Algorithm=AWS4-HMAC-SHA256", "nd2"),
        ("/data/stack.ome.tif", "tif"),
        (r"F:\project\Position_1.5\stack.TIF", "tif"),
        ("/data/store.zarr", "zarr"),
    ],
)
def test_get_file_extension_keeps_suffix_of_final_component(path, expected):
    """Test that get_file_extension still lowercases the real suffix and strips the query."""
    assert get_file_extension(path) == expected
