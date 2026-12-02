"""Phase 3 / 3E remote-awareness tests for omezarr_converter.

Covers two carried code-review findings:

- I23: ``bioimage_to_dask`` must route the source open through
  ``get_bioimage_kwargs`` so remote (s3://, http(s)://) sources receive the
  right reader / fsspec config instead of a bare ``BioImage(path)``.
- I26: ``_load_*_acquisition_metadata`` must probe source existence in a
  remote-aware way (fsspec) instead of a local-only ``Path.exists()`` that
  silently skips remote sources.

All tests use fakes / monkeypatching — no real S3 or network access.
"""

from __future__ import annotations

from unittest.mock import patch

import dask.array as da
import numpy as np
import pytest

import bfs2.postprocessing.omezarr_converter as oc

# ---------------------------------------------------------------------------
# I23: fsspec-aware source open via get_bioimage_kwargs
# ---------------------------------------------------------------------------


class _FakeXArray:
    """Minimal stand-in for BioImage.xarray_dask_data."""

    def __init__(self, darr: da.Array, dims: tuple[str, ...]) -> None:
        self.data = darr
        self.dims = dims


class _FakeBioImage:
    """Records the kwargs it was constructed with and yields a dask array."""

    last_path = None
    last_kwargs: dict | None = None

    def __init__(self, path, **kwargs):
        type(self).last_path = path
        type(self).last_kwargs = kwargs
        darr = da.zeros((2, 1, 3, 4, 5), chunks=(1, 1, 3, 4, 5), dtype=np.uint16)
        self.xarray_dask_data = _FakeXArray(darr, ("t", "c", "z", "y", "x"))


@pytest.mark.unit
def test_bioimage_to_dask_routes_remote_czi_kwargs():
    """Remote CZI open should receive the reader/fs_kwargs from get_bioimage_kwargs."""
    remote_kwargs = {"reader": object(), "use_aicspylibczi": False, "fs_kwargs": {"anon": True}}

    with (
        patch.object(oc, "BioImage", _FakeBioImage),
        patch.object(oc, "get_bioimage_kwargs", return_value=dict(remote_kwargs)) as gbk,
    ):
        darr, dims = oc.bioimage_to_dask("s3://bucket/sample.czi")

    gbk.assert_called_once_with("s3://bucket/sample.czi")
    assert _FakeBioImage.last_path == "s3://bucket/sample.czi"
    assert _FakeBioImage.last_kwargs == remote_kwargs
    assert dims == ("t", "c", "z", "y", "x")
    assert isinstance(darr, da.Array)


@pytest.mark.unit
def test_bioimage_to_dask_strips_private_routing_flags():
    """Private flags like _nd2_remote are not valid BioImage kwargs and must be dropped.

    Asserted on a CZI: ND2 no longer reaches BioImage here at all (it is read by
    RemoteND2Reader, local and remote alike), but get_bioimage_kwargs is shared
    across formats and can still return a private flag for any of them.
    """
    with (
        patch.object(oc, "BioImage", _FakeBioImage),
        patch.object(oc, "get_bioimage_kwargs", return_value={"_nd2_remote": True, "fs_kwargs": {}}),
    ):
        oc.bioimage_to_dask("s3://bucket/sample.czi")

    assert "_nd2_remote" not in (_FakeBioImage.last_kwargs or {})
    assert _FakeBioImage.last_kwargs == {"fs_kwargs": {}}


@pytest.mark.unit
def test_bioimage_to_dask_local_path_passes_no_kwargs():
    """Local paths produce empty kwargs -> behavior identical to bare BioImage(path)."""
    with (
        patch.object(oc, "BioImage", _FakeBioImage),
        patch.object(oc, "get_bioimage_kwargs", return_value={}) as gbk,
    ):
        oc.bioimage_to_dask(r"C:\\data\\local.czi")

    gbk.assert_called_once_with(r"C:\\data\\local.czi")
    assert _FakeBioImage.last_kwargs == {}


# ---------------------------------------------------------------------------
# I26: remote-aware existence check (_source_exists)
# ---------------------------------------------------------------------------


class _FakeFS:
    def __init__(self, exists: bool) -> None:
        self._exists = exists
        self.checked = None

    def exists(self, path):
        self.checked = path
        return self._exists


@pytest.mark.unit
def test_source_exists_local_uses_safe_path_exists():
    """Local paths must defer to the cross-platform local check, not fsspec."""
    with patch.object(oc, "safe_path_exists", return_value=True) as safe:
        assert oc._source_exists(r"C:\\data\\img.czi") is True
    safe.assert_called_once()


@pytest.mark.unit
def test_source_exists_remote_true_via_fsspec():
    """Remote path that exists is probed through fsspec, not Path.exists()."""
    fake_fs = _FakeFS(exists=True)

    import fsspec

    with (
        patch.object(oc, "_s3_storage_options", return_value={"anon": True}),
        patch.object(fsspec, "get_fs_token_paths", return_value=(fake_fs, "tok", ["bucket/x.czi"])) as gftp,
    ):
        assert oc._source_exists("s3://bucket/x.czi") is True

    gftp.assert_called_once()
    # storage_options propagated from _s3_storage_options, whatever credentials the machine has
    _, kwargs = gftp.call_args
    assert kwargs.get("storage_options") == {"anon": True}
    assert fake_fs.checked == "bucket/x.czi"


@pytest.mark.unit
def test_source_exists_remote_false_via_fsspec():
    """fsspec reporting a missing remote object yields False (source skipped)."""
    fake_fs = _FakeFS(exists=False)
    import fsspec

    with (
        patch.object(oc, "get_bioimage_kwargs", return_value={}),
        patch.object(fsspec, "get_fs_token_paths", return_value=(fake_fs, "tok", ["bucket/missing.czi"])),
    ):
        assert oc._source_exists("s3://bucket/missing.czi") is False


@pytest.mark.unit
def test_source_exists_remote_probe_error_is_optimistic():
    """A failed remote probe should not mask the source as missing; return True."""
    import fsspec

    with (
        patch.object(oc, "get_bioimage_kwargs", return_value={}),
        patch.object(fsspec, "get_fs_token_paths", side_effect=OSError("network down")),
    ):
        assert oc._source_exists("s3://bucket/x.czi") is True


@pytest.mark.unit
def test_load_czi_metadata_skips_when_remote_missing():
    """Remote source reported missing -> metadata is skipped without raising."""
    with patch.object(oc, "_source_exists", return_value=False) as se:
        channels, acq = oc._load_czi_acquisition_metadata("s3://bucket/missing.czi")

    se.assert_called_once_with("s3://bucket/missing.czi")
    assert channels is None
    assert acq is None


@pytest.mark.unit
def test_load_czi_metadata_proceeds_when_remote_exists():
    """Remote source reported present -> extractor is invoked (no local Path.exists gate)."""

    class _Ch:
        def to_dict(self):
            return {"label": "DAPI"}

    class _Acq:
        channels = [_Ch()]
        objective = "20x"
        instrument = "LSM"
        acquisition_date = "2026-01-01"

    fake_module = type("mod", (), {"extract_czi_metadata": staticmethod(lambda p: _Acq())})

    with (
        patch.object(oc, "_source_exists", return_value=True),
        patch.dict(
            "sys.modules",
            {"bfs2.io.czi_channel_metadata": fake_module},
        ),
    ):
        channels, acq = oc._load_czi_acquisition_metadata("s3://bucket/exists.czi")

    assert channels == [{"label": "DAPI"}]
    assert acq == {"objective": "20x", "instrument": "LSM", "acquisition_date": "2026-01-01"}


@pytest.mark.unit
@pytest.mark.parametrize(
    "path,expected_loader",
    [
        ("https://host/plate.nd2?signature=value", "_load_nd2_acquisition_metadata"),
        ("https://host/plate.czi?signature=value", "_load_czi_acquisition_metadata"),
        ("/data/plate.ND2", "_load_nd2_acquisition_metadata"),
        ("/data/plate.czi", "_load_czi_acquisition_metadata"),
    ],
)
def test_load_source_acquisition_metadata_handles_presigned_urls(monkeypatch, path, expected_loader):
    """Test that a query string does not hide the ND2/CZI extension from the dispatcher."""
    from bfs2.postprocessing import omezarr_converter

    called: list[str] = []
    for name in ("_load_nd2_acquisition_metadata", "_load_czi_acquisition_metadata"):
        monkeypatch.setattr(omezarr_converter, name, lambda p, _n=name: (called.append(_n), ([], {}))[1])

    omezarr_converter._load_source_acquisition_metadata(path)
    assert called == [expected_loader], f"{path} dispatched to {called} instead of {expected_loader}"


@pytest.mark.unit
def test_load_source_acquisition_metadata_returns_none_for_unsupported(monkeypatch):
    """Test that an unsupported extension still yields the (None, None) contract."""
    from bfs2.postprocessing import omezarr_converter

    assert omezarr_converter._load_source_acquisition_metadata("https://host/x.tif?a=b") == (None, None)
    assert omezarr_converter._load_source_acquisition_metadata("") == (None, None)
