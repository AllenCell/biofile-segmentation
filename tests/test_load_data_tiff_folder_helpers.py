"""Unit tests for TIFF-folder helpers in the Load Data page.

The Streamlit widget itself (``render_tiff_folder_setup``) needs the
Streamlit runtime; these tests cover the pure helpers it composes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile


@pytest.fixture(autouse=True)
def _reset_tiff_layout_snapshot():
    """Clear the module-level layout snapshot between tests.

    ``tiff_layout_from_params`` caches layouts resolved with a live
    Streamlit context so worker threads can reuse it. Under pytest there is
    never a context, so without this reset one test's layout leaks into the
    next and short-circuits its params.
    """
    try:
        from bfs2.ui.streamlit_app.pages import load_data
    except ImportError:
        yield
        return
    load_data._tiff_layout_snapshots.clear()
    yield
    load_data._tiff_layout_snapshots.clear()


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

    def test_folder_of_ome_tiffs_is_still_a_tiff_folder(self, tmp_path: Path):
        """Regression: OME-TIFF suffixes must not count as non-TIFF raw inputs.

        ``.ome.tif`` ends with ``.tif``, so building the "not a TIFF folder"
        suffix list with a plain set-difference against {".tif", ".tiff"} leaves
        ``.ome.tif``/``.ome.tiff`` in it and makes a folder of OME-TIFFs
        short-circuit to False.
        """
        helper = self._import()
        _write_tif(tmp_path / "T001_C0.ome.tif", ome=True)
        _write_tif(tmp_path / "T002_C0.ome.tiff", ome=True)
        assert helper(str(tmp_path)) is True

    def test_folder_with_lif_returns_false(self, tmp_path: Path):
        """A newly supported non-TIFF format also disqualifies a TIFF folder."""
        helper = self._import()
        _write_tif(tmp_path / "T001_C0.tif")
        (tmp_path / "data.lif").write_bytes(b"")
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


@pytest.mark.unit
class TestTiffLayoutFromParams:
    def _import(self):
        try:
            from bfs2.ui.streamlit_app.pages import load_data
        except ImportError as exc:
            pytest.skip(f"load_data page unavailable: {exc}")
        return load_data

    def test_falls_back_to_default_regex_when_param_blank(self, monkeypatch):
        from bfs2.io.tiff_folder import DEFAULT_REGEX_NAME, DEFAULT_REGEX_PRESETS

        load_data = self._import()
        monkeypatch.setattr(load_data, "get_params", lambda *a, **k: {})
        monkeypatch.setattr(load_data, "get_param", lambda params, key, default="": default)
        layout = load_data.tiff_layout_from_params()
        assert layout.regex == DEFAULT_REGEX_PRESETS[DEFAULT_REGEX_NAME]
        assert layout.kind == "auto"
        assert layout.voxel_xy_um is None and layout.voxel_z_um is None

    def test_reads_persisted_layout_and_voxel_overrides(self, monkeypatch):
        load_data = self._import()
        stored = {
            "tiff_scene_layout": "single_scene",
            "tiff_filename_regex": r"^T(?P<T>\d+)\.tif$",
            "voxel_xy_um": "0.325",
            "voxel_z_um": "1.0",
        }
        monkeypatch.setattr(load_data, "get_params", lambda *a, **k: stored)
        monkeypatch.setattr(load_data, "get_param", lambda params, key, default="": params.get(key, default))
        layout = load_data.tiff_layout_from_params()
        assert layout.kind == "single_scene"
        assert layout.regex == r"^T(?P<T>\d+)\.tif$"
        assert layout.voxel_xy_um == pytest.approx(0.325)
        assert layout.voxel_z_um == pytest.approx(1.0)

    def test_non_numeric_voxel_param_is_ignored(self, monkeypatch):
        load_data = self._import()
        stored = {"voxel_xy_um": "not-a-number"}
        monkeypatch.setattr(load_data, "get_params", lambda *a, **k: stored)
        monkeypatch.setattr(load_data, "get_param", lambda params, key, default="": params.get(key, default))
        assert load_data.tiff_layout_from_params().voxel_xy_um is None


@pytest.mark.unit
class TestLoadTiffFolderZstack:
    def _import(self):
        try:
            from bfs2.ui.streamlit_app.pages import load_data
        except ImportError as exc:
            pytest.skip(f"load_data page unavailable: {exc}")
        return load_data

    def _stub_params(self, load_data, monkeypatch):
        monkeypatch.setattr(load_data, "get_params", lambda *a, **k: {})
        monkeypatch.setattr(load_data, "get_param", lambda params, key, default="": default)

    def test_shifts_zero_based_timepoint_to_one_based(self, tmp_path: Path, monkeypatch):
        """Preview/crop pass 0-based T; TIF filenames and the filelist are 1-based."""
        load_data = self._import()
        self._stub_params(load_data, monkeypatch)
        for t in (1, 2):
            tifffile.imwrite(str(tmp_path / f"T{t:03d}_C0.tif"), np.full((3, 8, 8), t, dtype=np.uint16))
        vol = load_data._load_tiff_folder_zstack(str(tmp_path), timepoint=1, channel=0)
        assert vol is not None
        assert vol.shape == (3, 8, 8)
        assert int(vol[0, 0, 0]) == 2  # 0-based T=1 → file T002

    def test_reads_tc_from_a_single_hyperstack_file(self, tmp_path: Path, monkeypatch):
        load_data = self._import()
        self._stub_params(load_data, monkeypatch)
        vol = np.arange(2 * 4 * 3 * 8 * 8, dtype=np.uint16).reshape(2, 4, 3, 8, 8)
        tifffile.imwrite(str(tmp_path / "stack.tif"), vol, imagej=True, metadata={"axes": "TZCYX"})
        out = load_data._load_tiff_folder_zstack(str(tmp_path), timepoint=1, channel=2)
        assert out is not None
        np.testing.assert_array_equal(out, vol[1, :, 2])

    def test_returns_none_on_read_failure(self, tmp_path: Path, monkeypatch):
        load_data = self._import()
        self._stub_params(load_data, monkeypatch)
        assert load_data._load_tiff_folder_zstack(str(tmp_path), timepoint=0, channel=0) is None


@pytest.mark.unit
class TestTiffLayoutSnapshotOffMainThread:
    """Batch crop loads scenes from worker threads with no ScriptRunContext.

    ``st.session_state`` there is a fresh empty proxy, so re-reading params
    would silently yield the default regex/kind and remap every scene index.
    """

    def _import(self):
        try:
            from bfs2.ui.streamlit_app.pages import load_data
        except ImportError as exc:
            pytest.skip(f"load_data page unavailable: {exc}")
        return load_data

    def test_worker_thread_reuses_main_thread_layout(self, monkeypatch):
        import concurrent.futures as cf

        load_data = self._import()
        load_data._tiff_layout_snapshots.clear()
        stored = {"tiff_scene_layout": "flat_multi_scene", "tiff_filename_regex": r"^(?P<S>\w+)\.tif$"}
        monkeypatch.setattr(load_data, "get_params", lambda *a, **k: stored)
        monkeypatch.setattr(load_data, "get_param", lambda params, key, default="": params.get(key, default))

        # Main thread resolves and snapshots it.
        monkeypatch.setattr(load_data, "_has_script_run_ctx", lambda: True)
        resolved = load_data.tiff_layout_from_params("/data/acqA")
        assert resolved.kind == "flat_multi_scene"

        # Worker thread sees empty params but must still get the real layout.
        monkeypatch.setattr(load_data, "_has_script_run_ctx", lambda: False)
        monkeypatch.setattr(load_data, "get_params", lambda *a, **k: {})
        monkeypatch.setattr(load_data, "get_param", lambda params, key, default="": default)
        with cf.ThreadPoolExecutor(max_workers=1) as ex:
            from_thread = ex.submit(load_data.tiff_layout_from_params, "/data/acqA").result()
        assert from_thread.kind == "flat_multi_scene"
        assert from_thread.regex == r"^(?P<S>\w+)\.tif$"

    def test_falls_back_to_params_when_no_snapshot_yet(self, monkeypatch):
        load_data = self._import()
        load_data._tiff_layout_snapshots.clear()
        monkeypatch.setattr(load_data, "_has_script_run_ctx", lambda: False)
        monkeypatch.setattr(load_data, "get_params", lambda *a, **k: {"tiff_scene_layout": "single_scene"})
        monkeypatch.setattr(load_data, "get_param", lambda params, key, default="": params.get(key, default))
        assert load_data.tiff_layout_from_params().kind == "single_scene"


@pytest.mark.unit
class TestLayoutSnapshotIsPerPath:
    """One Streamlit session's layout must not be applied to another's data.

    All sessions share this process, so a single global snapshot could hand a
    worker thread the wrong regex/scene-kind and remap every scene index.
    """

    def _import(self):
        try:
            from bfs2.ui.streamlit_app.pages import load_data
        except ImportError as exc:
            pytest.skip(f"load_data page unavailable: {exc}")
        return load_data

    def test_snapshot_is_not_shared_across_paths(self, monkeypatch):
        load_data = self._import()
        load_data._tiff_layout_snapshots.clear()
        monkeypatch.setattr(load_data, "_has_script_run_ctx", lambda: True)

        # Session A resolves a layout for its own folder.
        a = {"tiff_scene_layout": "flat_multi_scene", "tiff_filename_regex": r"^(?P<S>A\d+)\.tif$"}
        monkeypatch.setattr(load_data, "get_params", lambda *x, **k: a)
        monkeypatch.setattr(load_data, "get_param", lambda p, key, default="": p.get(key, default))
        assert load_data.tiff_layout_from_params("/data/acqA").kind == "flat_multi_scene"

        # A ctx-less worker for a DIFFERENT folder must not inherit it.
        monkeypatch.setattr(load_data, "_has_script_run_ctx", lambda: False)
        monkeypatch.setattr(load_data, "get_params", lambda *x, **k: {"tiff_scene_layout": "single_scene"})
        monkeypatch.setattr(load_data, "get_param", lambda p, key, default="": p.get(key, default))
        assert load_data.tiff_layout_from_params("/data/acqB").kind == "single_scene"

        # ...while its own path still reuses the resolved layout.
        assert load_data.tiff_layout_from_params("/data/acqA").kind == "flat_multi_scene"
