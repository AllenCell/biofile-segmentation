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

    def test_blank_regex_param_resolves_to_auto(self, monkeypatch):
        """Test that a blank pattern means "work it out", not the STC preset.

        This previously asserted the ``named_groups_STC`` fallback. That fallback
        was the defect: it kept AUTO_REGEX unreachable from every UI consumer, so
        a folder whose filenames no preset matches read as a single timepoint.
        """
        from bfs2.io.tiff_folder import AUTO_REGEX

        load_data = self._import()
        monkeypatch.setattr(load_data, "get_params", lambda *a, **k: {})
        monkeypatch.setattr(load_data, "get_param", lambda params, key, default="": default)
        layout = load_data.tiff_layout_from_params()
        assert layout.regex == AUTO_REGEX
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


@pytest.mark.unit
def test_tiff_layout_from_params_resolves_a_blank_regex_to_auto(monkeypatch):
    """Test that a blank tiff_filename_regex reaches AUTO_REGEX, not the STC preset.

    Changing ``TiffFolderLayout.regex``'s default was not enough: this builder
    constructs the layout explicitly, and its own fallback to
    ``DEFAULT_REGEX_PRESETS[DEFAULT_REGEX_NAME]`` kept auto-detection unreachable
    from every UI consumer. A folder the presets do not match then still read as
    a single timepoint.
    """
    from bfs2.io.tiff_folder import AUTO_REGEX
    from bfs2.ui.streamlit_app.pages import load_data

    monkeypatch.setattr(load_data, "_has_script_run_ctx", lambda: True)
    monkeypatch.setattr(load_data, "get_params", lambda: {"tiff_filename_regex": "", "tiff_scene_layout": "auto"})

    layout = load_data.tiff_layout_from_params("/some/folder/blank-regex")

    assert layout.regex == AUTO_REGEX


@pytest.mark.unit
def test_tiff_layout_from_params_passes_an_explicit_regex_through(monkeypatch):
    """Test that a pattern the user actually chose is never second-guessed."""
    from bfs2.ui.streamlit_app.pages import load_data

    explicit = r"^my_(?P<T>\d+)\.tif$"
    monkeypatch.setattr(load_data, "_has_script_run_ctx", lambda: True)
    monkeypatch.setattr(load_data, "get_params", lambda: {"tiff_filename_regex": explicit, "tiff_scene_layout": "auto"})

    layout = load_data.tiff_layout_from_params("/some/folder/explicit-regex")

    assert layout.regex == explicit


@pytest.mark.unit
def test_raw_extraction_resolves_a_blank_regex_to_auto():
    """Test that the staging path resolves a blank pattern the same way the UI does.

    ``stage_tiff_folder_to_canonical`` had the same hardcoded preset fallback, so
    a pipeline run would stage a 200-timepoint folder as one timepoint even after
    the UI was fixed.
    """
    import inspect

    from bfs2.preprocessing import raw_extraction

    # Staging scans its source through _scan_staging_source, which owns the layout.
    source = inspect.getsource(raw_extraction._scan_staging_source)
    regex_line = next(line for line in source.splitlines() if line.strip().startswith("regex = (params.get("))

    assert "AUTO_REGEX" in regex_line
    assert "DEFAULT_REGEX_PRESETS" not in regex_line


@pytest.mark.unit
@pytest.mark.parametrize(
    ("root", "expected"),
    [
        pytest.param("", True, id="unset"),
        pytest.param("project", True, id="literal_fallback"),
        pytest.param("   ", True, id="whitespace"),
        pytest.param(r"F:\Lattice_20260626_AICS61_H2B", False, id="real_project"),
    ],
)
def test_using_fallback_project_root_detects_an_unbound_session(root, expected, monkeypatch):
    """Test that a session with no project root is detectable.

    With no project loaded, params resolve to a *relative* ``project/configs/
    processing_parameters.csv`` under the install directory, which
    ``ensure_default_params`` creates blank. Every value then reads empty from a
    file the user has never seen, with nothing on screen saying so.
    """
    import streamlit as st

    from bfs2.ui.streamlit_app.params import using_fallback_project_root

    monkeypatch.setitem(st.session_state, "project_root", root)

    assert using_fallback_project_root() is expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("root", "expected"),
    [
        pytest.param("", True, id="unset"),
        pytest.param("   ", True, id="whitespace"),
        pytest.param("/data/my_project", False, id="real_project"),
    ],
)
def test_using_fallback_project_root_can_test_a_root_the_session_has_not_stored(root, expected, monkeypatch):
    """Test that an explicit root overrides the session value.

    The sidebar reads its text input, warns, and only THEN writes the value back
    to ``project_root``. Testing the session value during that rerun told a user
    who had just typed a valid project root that no project was loaded.
    """
    import streamlit as st

    from bfs2.ui.streamlit_app.params import using_fallback_project_root

    monkeypatch.setitem(st.session_state, "project_root", "")

    assert using_fallback_project_root(root) is expected


@pytest.mark.unit
@pytest.mark.parametrize("root", ["", "   ", None])
def test_params_csv_path_never_lands_outside_the_fallback_project(root, monkeypatch):
    """Test that a blank/whitespace project root resolves under the fallback dir.

    ``Path("")`` is ``.``, so a blank root wrote ``configs/processing_parameters.csv``
    into whatever directory Streamlit was launched from, and ``Path("  ")`` made a
    directory literally named with spaces. Both were then read and written as if
    they were the project's CSV.
    """
    import streamlit as st

    from bfs2.ui.streamlit_app.params import FALLBACK_PROJECT_ROOT, get_params_csv_path

    monkeypatch.setitem(st.session_state, "project_root", root)

    path = get_params_csv_path()

    assert path.parts[0] == FALLBACK_PROJECT_ROOT, path
    assert path == Path(FALLBACK_PROJECT_ROOT) / "configs" / "processing_parameters.csv"


class TestCropCoordsSurviveFileTableRebuild:
    """Calculated crop coordinates must survive the file-table rebuild.

    ``render_single_file_mode`` rebuilds ``dataset_paths`` on any rerun where the
    scene count or labels differ, and it reset the crop columns to ``None`` and
    auto-saved that to the file list. The Load Data panel reads the in-memory
    table, so it kept showing "Stored crop coordinates" while the CSV on disk
    held blanks — and preprocessing then cropped nothing.
    """

    COLS = ("crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max")

    @staticmethod
    def _rebuild(previous, file_path, num_scenes):
        """Mirror the rebuild's crop-carryover, as written in load_data."""
        import pandas as pd

        existing: dict[int, dict] = {}
        if previous is not None and "crop_z_min" in previous.columns and "scene_index" in previous.columns:
            for _, prev in previous[previous["path"] == file_path].iterrows():
                if pd.isna(prev.get("scene_index")) or pd.isna(prev.get("crop_z_min")):
                    continue
                existing[int(prev["scene_index"])] = {
                    c: prev.get(c) for c in TestCropCoordsSurviveFileTableRebuild.COLS
                }
        rows = [
            {
                "path": file_path,
                "scene_index": i,
                **{c: existing.get(i, {}).get(c) for c in TestCropCoordsSurviveFileTableRebuild.COLS},
            }
            for i in range(num_scenes)
        ]
        return pd.DataFrame(rows)

    @pytest.mark.unit
    def test_a_calculated_crop_survives_the_rebuild(self):
        """Test that the real crop box is still present after the table is rebuilt."""
        import pandas as pd

        path = r"F:\Lattice\stitched_with_metadata"
        before = pd.DataFrame(
            [
                {
                    "path": path,
                    "scene_index": 0,
                    "crop_z_min": 8,
                    "crop_z_max": 710,
                    "crop_y_min": 210,
                    "crop_y_max": 1180,
                    "crop_x_min": 279,
                    "crop_x_max": 1293,
                }
            ]
        )

        after = self._rebuild(before, path, num_scenes=1)

        assert int(after.iloc[0]["crop_z_min"]) == 8
        assert int(after.iloc[0]["crop_z_max"]) == 710
        assert int(after.iloc[0]["crop_x_max"]) == 1293

    @pytest.mark.unit
    def test_scenes_without_a_crop_stay_empty(self):
        """Test that an uncalculated scene is not given another scene's box."""
        import pandas as pd

        path = "/data/folder"
        before = pd.DataFrame(
            [
                {
                    "path": path,
                    "scene_index": 0,
                    "crop_z_min": 8,
                    "crop_z_max": 710,
                    "crop_y_min": 210,
                    "crop_y_max": 1180,
                    "crop_x_min": 279,
                    "crop_x_max": 1293,
                },
            ]
        )

        after = self._rebuild(before, path, num_scenes=2)

        assert int(after.iloc[0]["crop_z_min"]) == 8
        # pandas coerces None to NaN in a numeric column; either means "unset".
        assert pd.isna(after.iloc[1]["crop_z_min"])

    @pytest.mark.unit
    def test_a_table_with_no_crop_columns_is_handled(self):
        """Test that a first-time build (no previous table) does not raise."""
        import pandas as pd

        after = self._rebuild(pd.DataFrame([{"path": "/data", "scene_index": 0}]), "/data", num_scenes=1)

        assert pd.isna(after.iloc[0]["crop_z_min"])

    @pytest.mark.unit
    def test_the_carryover_is_present_in_load_data(self):
        """Test that load_data actually performs the carryover, not just this mirror."""
        import inspect

        from bfs2.ui.streamlit_app.pages import load_data

        source = inspect.getsource(load_data.render_single_file_mode)
        assert "existing_crop" in source
        assert '"crop_z_min": None' not in source


@pytest.mark.unit
def test_bead_path_is_registered_so_gui_saves_keep_it():
    """Test that bead_path survives a GUI parameter save.

    ``save_params_csv_simple`` writes only registered rows, so an unregistered
    key is deleted on every save. bead_path was read by preprocessing and
    carried in the file list but never registered — and had no widget at all,
    so it could only be supplied by hand-editing the file list.
    """
    from bfs2.config._default_params import DEFAULT_PARAMS

    registered = {row["Parameter"] for row in DEFAULT_PARAMS}

    assert "bead_path" in registered
    assert "br_path" in registered  # the sibling it mirrors


@pytest.mark.unit
def test_load_data_exposes_a_bead_path_widget():
    """Test that Load Data offers a bead-path input, not just a black-reference one.

    The channel-alignment affine cannot be built without a bead stack, and the
    only code that set ``bead_path_input`` was the file-list reader.
    """
    import inspect

    from bfs2.ui.streamlit_app.pages import load_data

    source = inspect.getsource(load_data.render_single_path_mode)

    assert "Bead Calibration Path" in source
    assert 'set_param("bead_path", bead_path)' in source


@pytest.mark.unit
def test_sample_tiff_names_stops_after_the_limit(tmp_path, monkeypatch):
    """Test that sampling stops walking once enough TIFFs are found."""
    from bfs2.ui.streamlit_app.pages import load_data

    yielded = []

    def fake_rglob(self, pattern):
        for i in range(10_000):
            path = tmp_path / f"img_T{9999 - i:04d}.tif"
            yielded.append(path)
            yield path

    monkeypatch.setattr(Path, "rglob", fake_rglob)
    monkeypatch.setattr(Path, "is_file", lambda self: True)

    names = load_data.sample_tiff_names(tmp_path, limit=5)

    assert names == sorted(f"img_T{9999 - i:04d}.tif" for i in range(5))
    assert len(yielded) == 5


@pytest.mark.unit
def test_sample_tiff_names_returns_what_it_found_when_the_walk_fails(tmp_path, monkeypatch):
    """Test that an OSError mid-walk (a dropped share) returns the partial sample."""
    from bfs2.ui.streamlit_app.pages import load_data

    def failing_rglob(self, pattern):
        yield tmp_path / "b_T001.tif"
        yield tmp_path / "a_T000.tif"
        raise OSError("network share went away")

    monkeypatch.setattr(Path, "rglob", failing_rglob)
    monkeypatch.setattr(Path, "is_file", lambda self: True)

    assert load_data.sample_tiff_names(tmp_path) == ["a_T000.tif", "b_T001.tif"]


@pytest.mark.unit
def test_sample_tiff_names_skips_non_tiffs(tmp_path):
    """Test that only TIFF files under the folder are sampled, sorted."""
    from bfs2.ui.streamlit_app.pages import load_data

    (tmp_path / "sub").mkdir()
    for name in ("b.tif", "sub/a.TIFF", "notes.txt"):
        (tmp_path / name).write_bytes(b"")

    assert load_data.sample_tiff_names(tmp_path) == ["a.TIFF", "b.tif"]


@pytest.mark.unit
def test_render_tiff_folder_setup_survives_a_failed_tiff_probe(tmp_path):
    """Test that a TIFF probe that raises leaves the page rendering, not UnboundLocalError."""
    from streamlit.testing.v1 import AppTest

    _write_tif(tmp_path / "T000.tif")

    def app():
        import pathlib
        from unittest import mock

        import streamlit as st

        from bfs2.ui.streamlit_app.pages import load_data

        # Only the voxel probe's walk fails; the filename sampler is a separate walk.
        with (
            mock.patch.object(load_data, "set_param", lambda key, value: None),
            mock.patch.object(load_data, "sample_tiff_names", lambda directory, limit=200: ["T000.tif"]),
            mock.patch.object(pathlib.Path, "rglob", side_effect=OSError("share went away")),
        ):
            load_data.render_tiff_folder_setup(st.session_state["dir"], {})

    at = AppTest.from_function(app, default_timeout=120)
    at.session_state["dir"] = str(tmp_path)
    at.run()

    assert not at.exception, at.exception
