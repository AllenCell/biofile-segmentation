"""Unit tests for TIFF-folder helpers in the Load Data page.

The Streamlit widget itself (``render_tiff_folder_setup``) needs the
Streamlit runtime; these tests cover the pure helpers it composes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile


def _write_tif(path: Path, *, ome: bool = False, ome_meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vol = np.zeros((3, 8, 8), dtype=np.uint16)
    if ome:
        tifffile.imwrite(str(path), vol, ome=True, metadata=ome_meta or {"axes": "ZYX"})
    else:
        tifffile.imwrite(str(path), vol)


@pytest.mark.unit
class TestDirectoryIsTiffFolder:
    def _import(self):
        # Lazy import: avoid pulling Streamlit at collection time.
        try:
            from bfs2.ui.streamlit_app.pages.load_data import _directory_is_tiff_folder
        except ImportError as exc:
            pytest.skip(f"load_data page unavailable: {exc}")
        return _directory_is_tiff_folder

    def test_flat_folder_with_tifs(self, tmp_path: Path):
        helper = self._import()
        _write_tif(tmp_path / "T001_C0.tif")
        assert helper(str(tmp_path)) is True

    def test_subdir_folder_with_tifs(self, tmp_path: Path):
        helper = self._import()
        _write_tif(tmp_path / "scene_a" / "T001_C0.tif")
        assert helper(str(tmp_path)) is True

    def test_folder_with_nd2_returns_false(self, tmp_path: Path):
        helper = self._import()
        _write_tif(tmp_path / "T001_C0.tif")
        (tmp_path / "data.nd2").write_bytes(b"")
        assert helper(str(tmp_path)) is False

    def test_folder_with_czi_returns_false(self, tmp_path: Path):
        helper = self._import()
        _write_tif(tmp_path / "T001_C0.tif")
        (tmp_path / "data.czi").write_bytes(b"")
        assert helper(str(tmp_path)) is False

    def test_empty_folder_returns_false(self, tmp_path: Path):
        helper = self._import()
        assert helper(str(tmp_path)) is False

    def test_zarr_folder_returns_false(self, tmp_path: Path):
        helper = self._import()
        zarr_root = tmp_path / "data.zarr"
        (zarr_root / "0").mkdir(parents=True)
        (zarr_root / "0" / ".zarray").write_text("{}")
        assert helper(str(zarr_root)) is False

    def test_nested_nd2_makes_directory_not_a_tiff_folder(self, tmp_path: Path):
        """Mixed tree (nested ND2 alongside TIFs) must NOT be treated as a TIFF folder."""
        helper = self._import()
        _write_tif(tmp_path / "scene_a" / "T001_C0.tif")
        (tmp_path / "scene_b").mkdir()
        (tmp_path / "scene_b" / "raw.nd2").write_bytes(b"")
        assert helper(str(tmp_path)) is False

    def test_uppercase_tif_extension_detected(self, tmp_path: Path):
        """Folders with .TIF files (common on Windows) are recognized as TIFF folders."""
        helper = self._import()
        _write_tif(tmp_path / "IMG_0001.tif")
        # Rename to uppercase extension.
        (tmp_path / "IMG_0001.tif").rename(tmp_path / "IMG_0001.TIF")
        assert helper(str(tmp_path)) is True

    def test_uppercase_nd2_in_subdir_excludes_folder(self, tmp_path: Path):
        """Nested uppercase .ND2 still gates the TIFF-folder routing."""
        helper = self._import()
        _write_tif(tmp_path / "scene_a" / "T001_C0.tif")
        (tmp_path / "scene_b").mkdir()
        (tmp_path / "scene_b" / "RAW.ND2").write_bytes(b"")
        assert helper(str(tmp_path)) is False

    def test_folder_of_zarr_stores_returns_false(self, tmp_path: Path):
        """A directory of zarr stores (v3) is not a TIFF folder."""
        helper = self._import()
        for name in ("a.zarr", "b.zarr"):
            store = tmp_path / name
            store.mkdir()
            (store / "zarr.json").write_text("{}")
        assert helper(str(tmp_path)) is False

    def test_does_not_descend_into_zarr_store(self, tmp_path: Path):
        """A .tif buried inside a zarr store's chunk tree must not count.

        The walk prunes zarr stores, so it never sees files inside them —
        which both avoids the O(chunks) hang on large stores and prevents a
        stray chunk from being misread as a TIFF-folder input.
        """
        helper = self._import()
        store = tmp_path / "img.zarr"
        (store / "0").mkdir(parents=True)
        (store / "zarr.json").write_text("{}")
        _write_tif(store / "0" / "stray.tif")
        assert helper(str(tmp_path)) is False
