"""Integration tests for TIFF-folder staging in the preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile


def _write_acquisition_folder(
    root: Path,
    scenes: list[str],
    n_t: int,
    n_c: int,
    *,
    z: int = 4,
    y: int = 8,
    x: int = 8,
) -> None:
    """Synthesize a subdir-per-scene acquisition layout."""
    for scene in scenes:
        for t in range(1, n_t + 1):
            for c in range(n_c):
                p = root / scene / f"T{t:03d}_C{c}.tif"
                p.parent.mkdir(parents=True, exist_ok=True)
                vol = np.zeros((z, y, x), dtype=np.uint16)
                vol[:] = 100 + t  # mark per-timepoint so we can detect mixing
                tifffile.imwrite(str(p), vol, ome=True, metadata={"axes": "ZYX"})


@pytest.mark.unit
class TestStageTiffFolderToCanonical:
    def test_subdir_per_scene_produces_canonical_layout(self, tmp_path: Path):
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        acq = tmp_path / "acq"
        out = tmp_path / "Raw"
        _write_acquisition_folder(acq, ["D9_1", "E10_1"], n_t=2, n_c=2)

        stage_tiff_folder_to_canonical(
            raw_path=str(acq),
            output_dir=out,
            params={
                "tiff_scene_layout": "subdir_per_scene",
                "voxel_xy_um": "0.325",
                "voxel_z_um": "1.0",
            },
        )

        # Canonical layout: out/acq_S0/, acq_S1/
        scene0 = out / "acq_S0"
        scene1 = out / "acq_S1"
        assert scene0.is_dir()
        assert scene1.is_dir()

        # Each scene contains n_t × n_c TIFs with canonical names.
        files0 = sorted(p.name for p in scene0.glob("*.tif"))
        assert "acq_S0_C0_T0001.tif" in files0
        assert "acq_S0_C0_T0002.tif" in files0
        assert "acq_S0_C1_T0001.tif" in files0
        assert "acq_S0_C1_T0002.tif" in files0
        assert len(files0) == 4

    def test_voxel_overrides_embedded_in_ome(self, tmp_path: Path):
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        acq = tmp_path / "acq"
        out = tmp_path / "Raw"
        _write_acquisition_folder(acq, ["s0"], n_t=1, n_c=1)

        stage_tiff_folder_to_canonical(
            raw_path=str(acq),
            output_dir=out,
            params={
                "tiff_scene_layout": "subdir_per_scene",
                "voxel_xy_um": "0.108",
                "voxel_z_um": "0.29",
            },
        )

        staged = next((out / "acq_S0").glob("*.tif"))
        with tifffile.TiffFile(str(staged)) as tif:
            assert tif.is_ome
            ome_xml = tif.ome_metadata
            assert 'PhysicalSizeX="0.108"' in ome_xml
            assert 'PhysicalSizeZ="0.29"' in ome_xml

    def test_extract_scenes_to_tiff_dispatches_to_staging(self, tmp_path: Path):
        """The public extract_scenes_to_tiff() entry point should route TIFF folders."""
        from bfs2.preprocessing.raw_extraction import extract_scenes_to_tiff

        acq = tmp_path / "acq"
        out = tmp_path / "Raw"
        _write_acquisition_folder(acq, ["A", "B"], n_t=1, n_c=1)

        extract_scenes_to_tiff(
            raw_path=str(acq),
            output_dir=out,
            params={"tiff_scene_layout": "subdir_per_scene"},
        )

        assert (out / "acq_S0").is_dir()
        assert (out / "acq_S1").is_dir()

    def test_flat_multi_scene_layout(self, tmp_path: Path):
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        acq = tmp_path / "acq"
        acq.mkdir()
        for scene in ("D9_1", "E10_1"):
            for t in (1, 2):
                p = acq / f"{scene}_T{t:03d}_C0.tif"
                tifffile.imwrite(str(p), np.zeros((3, 8, 8), dtype=np.uint16))

        out = tmp_path / "Raw"
        stage_tiff_folder_to_canonical(
            raw_path=str(acq),
            output_dir=out,
            params={"tiff_scene_layout": "flat_multi_scene"},
        )

        assert (out / "acq_S0").is_dir()
        assert (out / "acq_S1").is_dir()

    def test_scene_selection_limits_staging(self, tmp_path: Path):
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        acq = tmp_path / "acq"
        out = tmp_path / "Raw"
        _write_acquisition_folder(acq, ["A", "B", "C"], n_t=1, n_c=1)

        stage_tiff_folder_to_canonical(
            raw_path=str(acq),
            output_dir=out,
            params={"tiff_scene_layout": "subdir_per_scene"},
            scenes="0,2",
        )

        assert (out / "acq_S0").is_dir()
        assert not (out / "acq_S1").exists()
        assert (out / "acq_S2").is_dir()

    def test_skip_if_already_staged(self, tmp_path: Path):
        """Re-running staging on an already-staged scene must not error or duplicate."""
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        acq = tmp_path / "acq"
        out = tmp_path / "Raw"
        _write_acquisition_folder(acq, ["s0"], n_t=2, n_c=1)

        params = {"tiff_scene_layout": "subdir_per_scene"}
        stage_tiff_folder_to_canonical(str(acq), out, params)
        first = sorted((out / "acq_S0").iterdir())
        first_mtimes = {p.name: p.stat().st_mtime_ns for p in first}

        stage_tiff_folder_to_canonical(str(acq), out, params)
        second = sorted((out / "acq_S0").iterdir())
        second_mtimes = {p.name: p.stat().st_mtime_ns for p in second}

        # Same files, untouched.
        assert first_mtimes == second_mtimes

    def test_source_voxel_sizes_preserved_when_no_overrides(self, tmp_path: Path):
        """Discovered OME PhysicalSize tags propagate into staged TIFFs even without user overrides."""
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        acq = tmp_path / "acq"
        for t in (1, 2):
            p = acq / "s0" / f"T{t:03d}_C0.tif"
            p.parent.mkdir(parents=True, exist_ok=True)
            vol = np.zeros((3, 8, 8), dtype=np.uint16)
            tifffile.imwrite(
                str(p),
                vol,
                ome=True,
                metadata={
                    "axes": "ZYX",
                    "PhysicalSizeX": 0.108,
                    "PhysicalSizeY": 0.108,
                    "PhysicalSizeZ": 0.29,
                },
            )

        out = tmp_path / "Raw"
        # No voxel_xy_um / voxel_z_um params — must still propagate.
        stage_tiff_folder_to_canonical(
            raw_path=str(acq), output_dir=out, params={"tiff_scene_layout": "subdir_per_scene"}
        )
        staged = next((out / "acq_S0").glob("*.tif"))
        with tifffile.TiffFile(str(staged)) as tif:
            assert tif.is_ome
            ome_xml = tif.ome_metadata
            assert 'PhysicalSizeX="0.108"' in ome_xml
            assert 'PhysicalSizeZ="0.29"' in ome_xml

    def test_channels_to_process_filters_staged_output(self, tmp_path: Path):
        """channels_to_process=0 stages only C0 files; C1 is skipped entirely."""
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        acq = tmp_path / "acq"
        _write_acquisition_folder(acq, ["s0"], n_t=2, n_c=2)
        out = tmp_path / "Raw"

        stage_tiff_folder_to_canonical(
            raw_path=str(acq),
            output_dir=out,
            params={"tiff_scene_layout": "subdir_per_scene", "channels_to_process": "0"},
        )
        files = sorted(p.name for p in (out / "acq_S0").glob("*.tif"))
        assert files == ["acq_S0_C0_T0001.tif", "acq_S0_C0_T0002.tif"]

    def test_tp_range_filters_staged_output(self, tmp_path: Path):
        """tp_range=2-3 limits staging to those timepoints across all channels."""
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        acq = tmp_path / "acq"
        _write_acquisition_folder(acq, ["s0"], n_t=4, n_c=1)
        out = tmp_path / "Raw"

        stage_tiff_folder_to_canonical(
            raw_path=str(acq),
            output_dir=out,
            params={"tiff_scene_layout": "subdir_per_scene", "tp_range": "2-3"},
        )
        files = sorted(p.name for p in (out / "acq_S0").glob("*.tif"))
        assert files == ["acq_S0_C0_T0002.tif", "acq_S0_C0_T0003.tif"]

    def test_parse_float_invalid_raises(self, tmp_path: Path):
        """Malformed voxel override surfaces ValueError, not silent fallback."""
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        acq = tmp_path / "acq"
        _write_acquisition_folder(acq, ["s0"], n_t=1, n_c=1)
        with pytest.raises(ValueError, match="voxel_xy_um"):
            stage_tiff_folder_to_canonical(
                raw_path=str(acq),
                output_dir=tmp_path / "Raw",
                params={"tiff_scene_layout": "subdir_per_scene", "voxel_xy_um": "not-a-number"},
            )

    def test_parse_float_non_positive_raises(self, tmp_path: Path):
        """Zero / negative voxel sizes are rejected with an actionable message."""
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        acq = tmp_path / "acq"
        _write_acquisition_folder(acq, ["s0"], n_t=1, n_c=1)
        with pytest.raises(ValueError, match="positive number"):
            stage_tiff_folder_to_canonical(
                raw_path=str(acq),
                output_dir=tmp_path / "Raw",
                params={"tiff_scene_layout": "subdir_per_scene", "voxel_z_um": "0"},
            )


@pytest.mark.unit
class TestOrchestratorTiffRouting:
    """Cover the new _process_csv_row TIFF-folder branch."""

    def _build_row(self, tmp_path: Path, file_path: Path, **extra) -> pd.Series:
        data = {
            "path": str(file_path),
            "scene_index": pd.NA,
            "scenes": pd.NA,
            "tp_start": pd.NA,
            "tp_end": pd.NA,
            "channels": pd.NA,
            "selected": True,
            "br_path": pd.NA,
            "tiff_layout_json": pd.NA,
        }
        data.update(extra)
        return pd.Series(data)

    def test_raw_tiff_folder_gets_staged_then_processed(self, tmp_path: Path, monkeypatch):
        """Non-canonical TIFF folder triggers staging into output_dir/Raw/<stem>_S*."""
        import bfs2.preprocessing.orchestrator as orch

        acq = tmp_path / "acq"
        _write_acquisition_folder(acq, ["a", "b"], n_t=1, n_c=1)

        calls = {}

        def _fake_process_tiff(tiff_dir, output_dir, params, **kwargs):
            calls["tiff_dir"] = Path(tiff_dir)
            calls["output_dir"] = Path(output_dir)
            return {"ok": True}

        monkeypatch.setattr(orch, "_process_tiff_directory", _fake_process_tiff)

        out = tmp_path / "out"
        row = self._build_row(tmp_path, acq)
        result = orch._process_csv_row(
            row,
            path_col="path",
            output_dir=out,
            params={"tiff_scene_layout": "subdir_per_scene"},
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="exp",
            denoise=False,
            denoise_model="",
        )
        assert result == {"ok": True}
        # Staging produced the canonical layout under out/Raw.
        assert (out / "Raw" / "acq_S0").is_dir()
        assert (out / "Raw" / "acq_S1").is_dir()
        # _process_tiff_directory was called with the staged root, not the raw input.
        assert calls["tiff_dir"] == out / "Raw"

    def test_already_canonical_root_skips_staging(self, tmp_path: Path, monkeypatch):
        """Pre-existing canonical layout (parent with *_S* children) must not be restaged."""
        import bfs2.preprocessing.orchestrator as orch

        # Pre-built canonical layout
        root = tmp_path / "pre_staged"
        for scene in ("foo_S0", "foo_S1"):
            for c in (0, 1):
                p = root / scene / f"foo_{scene[-2:]}_C{c}_T0001.tif"
                p.parent.mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(str(p), np.zeros((3, 8, 8), dtype=np.uint16))

        calls = {}

        def _fake_process_tiff(tiff_dir, output_dir, params, **kwargs):
            calls["tiff_dir"] = Path(tiff_dir)
            return {"ok": True}

        monkeypatch.setattr(orch, "_process_tiff_directory", _fake_process_tiff)

        out = tmp_path / "out"
        row = self._build_row(tmp_path, root)
        orch._process_csv_row(
            row,
            path_col="path",
            output_dir=out,
            params={},
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="exp",
            denoise=False,
            denoise_model="",
        )
        # No staging happened.
        assert not (out / "Raw").exists()
        # _process_tiff_directory was called with the original canonical root.
        assert calls["tiff_dir"] == root

    def test_already_canonical_scene_folder_skips_staging(self, tmp_path: Path, monkeypatch):
        """A direct path to a *_S*-style scene folder is itself canonical."""
        import bfs2.preprocessing.orchestrator as orch

        scene = tmp_path / "foo_S2"
        scene.mkdir()
        tifffile.imwrite(str(scene / "foo_S2_C0_T0001.tif"), np.zeros((3, 8, 8), dtype=np.uint16))

        calls = {}

        def _fake_process_tiff(tiff_dir, output_dir, params, **kwargs):
            calls["tiff_dir"] = Path(tiff_dir)
            return {"ok": True}

        monkeypatch.setattr(orch, "_process_tiff_directory", _fake_process_tiff)

        out = tmp_path / "out"
        row = self._build_row(tmp_path, scene)
        orch._process_csv_row(
            row,
            path_col="path",
            output_dir=out,
            params={},
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="exp",
            denoise=False,
            denoise_model="",
        )
        assert not (out / "Raw").exists()
        assert calls["tiff_dir"] == scene

    def test_already_canonical_parent_with_scene_index_narrows_to_scene_dir(self, tmp_path: Path, monkeypatch):
        """Canonical multi-scene parent + scene_index → process the specific scene subdir, not the parent."""
        import bfs2.preprocessing.orchestrator as orch

        # Pre-built canonical layout. Scene dirs follow the {parent_name}_S{idx}
        # convention that extract_scenes_to_tiff produces — that's the name shape
        # the orchestrator rebinding logic looks for.
        root = tmp_path / "pre_staged"
        for s_idx in (0, 1):
            scene = root / f"pre_staged_S{s_idx}"
            scene.mkdir(parents=True)
            for c in (0, 1):
                tifffile.imwrite(
                    str(scene / f"pre_staged_S{s_idx}_C{c}_T0001.tif"),
                    np.zeros((3, 8, 8), dtype=np.uint16),
                )

        calls = {}

        def _fake_process_tiff(tiff_dir, output_dir, params, **kwargs):
            calls["tiff_dir"] = Path(tiff_dir)
            return {"ok": True}

        monkeypatch.setattr(orch, "_process_tiff_directory", _fake_process_tiff)

        out = tmp_path / "out"
        row = self._build_row(tmp_path, root, scene_index=1)
        orch._process_csv_row(
            row,
            path_col="path",
            output_dir=out,
            params={},
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="exp",
            denoise=False,
            denoise_model="",
        )
        # No staging, and dispatch is narrowed to the requested scene child.
        assert not (out / "Raw").exists()
        assert calls["tiff_dir"] == root / "pre_staged_S1"

    def test_per_row_tiff_layout_json_used_for_staging(self, tmp_path: Path, monkeypatch):
        """tiff_layout_json in the row overrides params for the staging call."""
        import bfs2.preprocessing.orchestrator as orch
        from bfs2.io.filelist_generator import _layout_to_json
        from bfs2.io.tiff_folder import TiffFolderLayout

        acq = tmp_path / "acq"
        _write_acquisition_folder(acq, ["a"], n_t=1, n_c=1)

        captured_params: dict = {}

        def _fake_stage(raw_path, output_dir, params, scenes=None):
            captured_params.update(params)

        monkeypatch.setattr(orch, "_process_tiff_directory", lambda *a, **k: {"ok": True})
        from bfs2.preprocessing import raw_extraction

        monkeypatch.setattr(raw_extraction, "stage_tiff_folder_to_canonical", _fake_stage)

        layout = TiffFolderLayout(kind="flat_multi_scene", voxel_xy_um=0.5, voxel_z_um=2.0)
        row = self._build_row(tmp_path, acq, tiff_layout_json=_layout_to_json(layout))
        orch._process_csv_row(
            row,
            path_col="path",
            output_dir=tmp_path / "out",
            params={"tiff_scene_layout": "subdir_per_scene"},
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="exp",
            denoise=False,
            denoise_model="",
        )
        # Row layout won: kind = flat_multi_scene, voxels overridden.
        assert captured_params["tiff_scene_layout"] == "flat_multi_scene"
        assert captured_params["voxel_xy_um"] == 0.5
        assert captured_params["voxel_z_um"] == 2.0

    def test_invalid_tiff_layout_json_raises(self, tmp_path: Path, monkeypatch):
        """Malformed tiff_layout_json must raise ValueError, not silently fall back."""
        import bfs2.preprocessing.orchestrator as orch

        acq = tmp_path / "acq"
        _write_acquisition_folder(acq, ["a"], n_t=1, n_c=1)

        monkeypatch.setattr(orch, "_process_tiff_directory", lambda *a, **k: {"ok": True})

        row = self._build_row(tmp_path, acq, tiff_layout_json="not json {{")
        with pytest.raises(ValueError, match="Invalid tiff_layout_json"):
            orch._process_csv_row(
                row,
                path_col="path",
                output_dir=tmp_path / "out",
                params={},
                black_reference=False,
                black_reference_mode="offset",
                black_reference_offset=0,
                black_reference_path=None,
                z_attenuation=False,
                z_attenuation_model="exp",
                denoise=False,
                denoise_model="",
            )


@pytest.mark.unit
class TestCsvBatchContinuesOnFileError:
    """The multi-file sequential batch must not abort when one file fails."""

    def _write_csv(self, tmp_path: Path) -> Path:
        """Write a two-row CSV of distinct source files (sequential per-file path)."""
        # Two distinct source files → sequential per-file path (not stage-by-stage).
        df = pd.DataFrame(
            {
                "path": [str(tmp_path / "file_a.ome.zarr"), str(tmp_path / "file_b.ome.zarr")],
                "selected": [True, True],
            }
        )
        csv_path = tmp_path / "file_list.csv"
        df.to_csv(csv_path, index=False)
        return csv_path

    def _common_kwargs(self, output_dir: Path) -> dict:
        """Shared `_process_csv_batch` kwargs with denoise enabled (the failing stage)."""
        return {
            "output_dir": output_dir,
            "params": {},
            "black_reference": False,
            "black_reference_mode": "offset",
            "black_reference_offset": 0,
            "black_reference_path": None,
            "z_attenuation": False,
            "z_attenuation_model": "exp",
            "denoise": True,
            "denoise_model": "denoise_cyto3",
        }

    def test_first_file_failure_does_not_skip_second_file(self, tmp_path: Path, monkeypatch):
        """A RuntimeError on the first row (e.g. missing CP3 env) must still let row 2 run."""
        import bfs2.preprocessing.orchestrator as orch

        # Keep the test CPU-only and deterministic.
        monkeypatch.setattr(orch, "resolve_gpu_devices", lambda *a, **k: [])

        processed: list[str] = []

        def _fake_row(row, path_col, **kwargs):
            file_path = row[path_col]
            processed.append(file_path)
            if file_path.endswith("file_a.ome.zarr"):
                raise RuntimeError("Denoising failed for file_a (exit_code=1)")
            return {"success": True, "output_dir": tmp_path / "out", "stages_run": ["save_raw"]}

        monkeypatch.setattr(orch, "_process_csv_row", _fake_row)

        result = orch._process_csv_batch(
            csv_path=self._write_csv(tmp_path),
            **self._common_kwargs(tmp_path / "out"),
        )

        # Both files were attempted despite the first raising.
        assert len(processed) == 2
        assert processed[0].endswith("file_a.ome.zarr")
        assert processed[1].endswith("file_b.ome.zarr")
        # Batch reports partial success: one processed, one failure recorded.
        assert result["success"] is True
        assert result["files_processed"] == 1
        assert len(result["failed_files"]) == 1
        assert result["failed_files"][0][0].endswith("file_a.ome.zarr")

    def test_returned_failure_is_recorded_without_raising(self, tmp_path: Path, monkeypatch):
        """A row that returns success=False (no exception) is recorded in failed_files."""
        import bfs2.preprocessing.orchestrator as orch

        monkeypatch.setattr(orch, "resolve_gpu_devices", lambda *a, **k: [])

        def _fake_row(row, path_col, **kwargs):
            file_path = row[path_col]
            if file_path.endswith("file_a.ome.zarr"):
                return {"success": False, "error": "denoise produced no output"}
            return {"success": True, "output_dir": tmp_path / "out", "stages_run": ["save_raw"]}

        monkeypatch.setattr(orch, "_process_csv_row", _fake_row)

        result = orch._process_csv_batch(
            csv_path=self._write_csv(tmp_path),
            **self._common_kwargs(tmp_path / "out"),
        )

        assert result["success"] is True
        assert result["files_processed"] == 1
        assert len(result["failed_files"]) == 1
        assert result["failed_files"][0] == (
            str(tmp_path / "file_a.ome.zarr"),
            "denoise produced no output",
        )

    def test_all_files_failing_reports_unsuccessful(self, tmp_path: Path, monkeypatch):
        """When every file fails, the batch result is success=False (not silently True)."""
        import bfs2.preprocessing.orchestrator as orch

        monkeypatch.setattr(orch, "resolve_gpu_devices", lambda *a, **k: [])

        def _always_fail(row, path_col, **kwargs):
            raise RuntimeError("Denoising failed")

        monkeypatch.setattr(orch, "_process_csv_row", _always_fail)

        result = orch._process_csv_batch(
            csv_path=self._write_csv(tmp_path),
            **self._common_kwargs(tmp_path / "out"),
        )

        assert result["success"] is False
        assert result["files_processed"] == 0
        assert len(result["failed_files"]) == 2


def _write_hyperstack(path: Path, *, n_t: int, n_z: int, n_c: int, y: int = 8, x: int = 8) -> np.ndarray:
    """Write one ImageJ TZCYX hyperstack; return the array for comparison."""
    path.parent.mkdir(parents=True, exist_ok=True)
    vol = np.arange(n_t * n_z * n_c * y * x, dtype=np.uint16).reshape(n_t, n_z, n_c, y, x)
    tifffile.imwrite(str(path), vol, imagej=True, metadata={"axes": "TZCYX"})
    return vol


@pytest.mark.unit
class TestStageHyperstackSplitting:
    """A single file holding T/C internally must split into per-(t, c) files.

    Grouping only by the filename-parsed (t, c) emitted ONE
    ``_C0_T0001.tif`` containing the whole 5D array, which downstream stages
    then read as a single Z-stack.
    """

    def test_hyperstack_splits_into_per_tc_files(self, tmp_path: Path):
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        acq = tmp_path / "acq"
        ref = _write_hyperstack(acq / "stack.tif", n_t=3, n_z=5, n_c=2)
        out = tmp_path / "Raw"

        stage_tiff_folder_to_canonical(
            raw_path=str(acq),
            output_dir=out,
            params={"tiff_scene_layout": "single_scene", "voxel_xy_um": "0.5", "voxel_z_um": "1.0"},
            scenes="0",
        )

        staged = sorted(p.name for p in out.rglob("*.tif"))
        assert len(staged) == 6, staged  # 3 timepoints x 2 channels
        assert "acq_S0_C0_T0001.tif" in staged
        assert "acq_S0_C1_T0003.tif" in staged

        # Every staged volume must equal the matching source sub-volume.
        for t in range(1, 4):
            for c in range(2):
                got = tifffile.imread(str(out / "acq_S0" / f"acq_S0_C{c}_T{t:04d}.tif"))
                assert got.shape == (5, 8, 8)
                np.testing.assert_array_equal(got, ref[t - 1, :, c])

    def test_tp_range_and_channel_filters_apply_to_hyperstack(self, tmp_path: Path):
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        acq = tmp_path / "acq"
        _write_hyperstack(acq / "stack.tif", n_t=4, n_z=3, n_c=3)
        out = tmp_path / "Raw"

        stage_tiff_folder_to_canonical(
            raw_path=str(acq),
            output_dir=out,
            params={
                "tiff_scene_layout": "single_scene",
                "tp_range": "2-3",
                "channels_to_process": "0,2",
            },
            scenes="0",
        )
        staged = sorted(p.name for p in out.rglob("*.tif"))
        assert staged == [
            "acq_S0_C0_T0002.tif",
            "acq_S0_C0_T0003.tif",
            "acq_S0_C2_T0002.tif",
            "acq_S0_C2_T0003.tif",
        ], staged

    def test_plain_zstack_file_is_not_split(self, tmp_path: Path):
        """A file with no in-file T/C axes keeps the single-file behavior."""
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        acq = tmp_path / "acq"
        acq.mkdir()
        tifffile.imwrite(str(acq / "stack.tif"), np.zeros((4, 8, 8), dtype=np.uint16))
        out = tmp_path / "Raw"

        stage_tiff_folder_to_canonical(
            raw_path=str(acq),
            output_dir=out,
            params={"tiff_scene_layout": "single_scene", "voxel_xy_um": "0.5", "voxel_z_um": "1.0"},
            scenes="0",
        )
        staged = sorted(p.name for p in out.rglob("*.tif"))
        assert staged == ["acq_S0_C0_T0001.tif"]
        assert tifffile.imread(str(out / "acq_S0" / staged[0])).shape == (4, 8, 8)


@pytest.mark.unit
class TestSinglePathTiffStaging:
    """`_process_tiff_directory` must stage raw folders, like the CSV-row path.

    The API / ``bfs batch`` single-path route passed the raw acquisition folder
    straight to every stage, so the CP3 denoise runner aborted with "no input
    files were discovered".
    """

    def test_raw_folder_is_staged_to_canonical(self, tmp_path: Path):
        from bfs2.preprocessing.orchestrator import _ensure_canonical_tiff_input

        acq = tmp_path / "acq"
        _write_hyperstack(acq / "stack.tif", n_t=2, n_z=3, n_c=2)
        out = tmp_path / "out"

        staged = _ensure_canonical_tiff_input(acq, out, {"tiff_scene_layout": "single_scene"})

        assert staged == out / "Raw"
        assert sorted(p.name for p in staged.rglob("*.tif")) == [
            "acq_S0_C0_T0001.tif",
            "acq_S0_C0_T0002.tif",
            "acq_S0_C1_T0001.tif",
            "acq_S0_C1_T0002.tif",
        ]

    def test_already_canonical_scene_dir_is_passed_through(self, tmp_path: Path):
        from bfs2.preprocessing.orchestrator import _ensure_canonical_tiff_input

        acq = tmp_path / "canon"
        acq.mkdir()
        tifffile.imwrite(str(acq / "x_S0_C0_T0001.tif"), np.zeros((2, 4, 4), dtype=np.uint16))

        assert _ensure_canonical_tiff_input(acq, tmp_path / "out", {}) == acq
        assert not (tmp_path / "out").exists()  # no staging performed

    def test_already_canonical_multi_scene_root_is_passed_through(self, tmp_path: Path):
        from bfs2.preprocessing.orchestrator import _ensure_canonical_tiff_input

        root = tmp_path / "canon"
        (root / "x_S0").mkdir(parents=True)
        tifffile.imwrite(str(root / "x_S0" / "x_S0_C0_T0001.tif"), np.zeros((2, 4, 4), dtype=np.uint16))

        assert _ensure_canonical_tiff_input(root, tmp_path / "out", {}) == root


@pytest.mark.unit
class TestCanonicalStagingHonorsSceneSelection:
    """The staging helper must read the scene key the rest of the module writes.

    ``params["scene"]`` (singular) is what _run_preprocessing_stage and
    _process_single_raw_file read; looking up "scenes" always missed, so a
    per-scene request silently staged every scene in the folder.
    """

    def test_only_the_requested_scene_is_staged(self, tmp_path: Path):
        from bfs2.preprocessing.orchestrator import _ensure_canonical_tiff_input

        acq = tmp_path / "acq"
        _write_acquisition_folder(acq, ["s0", "s1"], n_t=1, n_c=1)
        out = tmp_path / "out"

        staged = _ensure_canonical_tiff_input(acq, out, {"tiff_scene_layout": "subdir_per_scene", "scene": "1"})
        scene_dirs = sorted(d.name for d in staged.iterdir() if d.is_dir())
        assert scene_dirs == ["acq_S1"], scene_dirs

    def test_missing_scene_key_stages_all(self, tmp_path: Path):
        from bfs2.preprocessing.orchestrator import _ensure_canonical_tiff_input

        acq = tmp_path / "acq"
        _write_acquisition_folder(acq, ["s0", "s1"], n_t=1, n_c=1)
        out = tmp_path / "out"

        staged = _ensure_canonical_tiff_input(acq, out, {"tiff_scene_layout": "subdir_per_scene"})
        scene_dirs = sorted(d.name for d in staged.iterdir() if d.is_dir())
        assert scene_dirs == ["acq_S0", "acq_S1"], scene_dirs


@pytest.mark.unit
class TestTiffDirectoryStagingFailureIsReported:
    """A staging failure must come back as {"success": False}, not an exception.

    _process_tiff_directory documents that contract for every other error, but
    the staging call sat outside its try block.
    """

    def test_folder_with_no_tiffs_returns_failure_result(self, tmp_path: Path):
        from bfs2.preprocessing.orchestrator import _process_tiff_directory

        empty = tmp_path / "empty"
        empty.mkdir()

        result = _process_tiff_directory(
            tiff_dir=empty,
            output_dir=tmp_path / "out",
            params={"tiff_scene_layout": "single_scene"},
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="exp",
            denoise=False,
            denoise_model="denoise_cyto3",
        )

        assert result["success"] is False
        assert result.get("error")


@pytest.mark.unit
class TestLabelFreeReadsStagedRawInput:
    """Label-free must read the STAGED raw dir, not the acquisition folder.

    The stage wants raw (uncorrected) input, but after staging was introduced
    ``tiff_dir`` is the acquisition folder, whose names carry no _C<c>_T<t>
    tokens -- so the brightfield glob matched nothing and the stage was still
    marked complete.
    """

    def _run(self, tmp_path: Path, params: dict):
        from bfs2.preprocessing.orchestrator import _process_tiff_directory

        return _process_tiff_directory(
            tiff_dir=tmp_path / "acq",
            output_dir=tmp_path / "out",
            params=params,
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="exp",
            denoise=False,
            denoise_model="denoise_cyto3",
            label_free_enabled=True,
            label_free_model_dir=str(tmp_path / "no_models"),
        )

    def test_missing_brightfield_channel_is_reported_not_silently_skipped(self, tmp_path: Path):
        """A channel index with no matching TIFFs must fail, not report success."""
        acq = tmp_path / "acq"
        _write_acquisition_folder(acq, ["s0"], n_t=1, n_c=1)  # only channel 0 exists

        result = self._run(tmp_path, {"tiff_scene_layout": "subdir_per_scene", "bf_channel_index": "7"})

        # A success that predicted nothing is the failure mode. Assert
        # unconditionally: either the run reports failure, or it succeeded
        # without claiming the label-free stage ran.
        assert result.get("success") is False or "label_free_prediction" not in result.get("stages_run", [])


@pytest.mark.unit
class TestBrightfieldDiscovery:
    """Exercises the production helpers, not a copy of their logic.

    stage_tiff_folder_to_canonical writes Raw/<stem>_S<n>/..., so a
    non-recursive glob of the Raw root matched nothing at all.
    """

    def _make_raw(self, tmp_path: Path, scenes=("acq_S0", "acq_S1"), channels=(0, 1), ext=".tif") -> Path:
        raw = tmp_path / "Raw"
        for scene in scenes:
            d = raw / scene
            d.mkdir(parents=True)
            for c in channels:
                tifffile.imwrite(str(d / f"{scene}_C{c}_T0001{ext}"), np.zeros((2, 4, 4), dtype=np.uint16))
        return raw

    def test_descends_into_scene_dirs_and_keeps_scene_output(self, tmp_path: Path):
        from bfs2.preprocessing.orchestrator import discover_brightfield_items

        raw = self._make_raw(tmp_path)
        out = tmp_path / "LabelFree"
        items = discover_brightfield_items(raw, 1, out)

        assert [f.name for f, _ in items] == ["acq_S0_C1_T0001.tif", "acq_S1_C1_T0001.tif"]
        assert [d.name for _, d in items] == ["acq_S0", "acq_S1"]

    def test_ignores_non_scene_sibling_directories(self, tmp_path: Path):
        from bfs2.preprocessing.orchestrator import discover_brightfield_items

        raw = self._make_raw(tmp_path, scenes=("acq_S0",))
        stray = raw / "QC_thumbnails"
        stray.mkdir()
        tifffile.imwrite(str(stray / "acq_C1_T0001.tif"), np.zeros((2, 4, 4), dtype=np.uint16))

        items = discover_brightfield_items(raw, 1, tmp_path / "LabelFree")
        assert [f.parent.name for f, _ in items] == ["acq_S0"], "must not descend into arbitrary siblings"

    @pytest.mark.parametrize("ext", [".tif", ".tiff", ".TIF"])
    def test_extension_matching_is_case_insensitive(self, tmp_path: Path, ext: str):
        from bfs2.preprocessing.orchestrator import collect_brightfield_tiffs

        d = tmp_path / "acq_S0"
        d.mkdir()
        tifffile.imwrite(str(d / f"acq_S0_C1_T0001{ext}"), np.zeros((2, 4, 4), dtype=np.uint16))
        assert len(collect_brightfield_tiffs(d, 1)) == 1

    def test_loose_channel_token_does_not_match_c10(self, tmp_path: Path):
        """The fallback must not let C1 also match C10/C12."""
        from bfs2.preprocessing.orchestrator import collect_brightfield_tiffs

        d = tmp_path / "acq_S0"
        d.mkdir()
        # No canonical _C<n>_ token, so the loose fallback is what runs.
        for name in ("scene-C1.tif", "scene-C10.tif", "scene-C12.tif"):
            tifffile.imwrite(str(d / name), np.zeros((2, 4, 4), dtype=np.uint16))
        assert [f.name for f in collect_brightfield_tiffs(d, 1)] == ["scene-C1.tif"]


@pytest.mark.unit
class TestLabelFreeBrightfieldChannelIsStaged:
    """Staging honors channels_to_process, so the BF channel must be kept in it."""

    def test_bf_channel_added_when_label_free_enabled(self):
        from bfs2.preprocessing.orchestrator import _ensure_label_free_bf_channel

        params = {"channels_to_process": "0,1", "bf_channel_index": "2"}
        _ensure_label_free_bf_channel(params, label_free_enabled=True)
        assert params["channels_to_process"] == "0,1,2"

    def test_untouched_when_label_free_disabled(self):
        from bfs2.preprocessing.orchestrator import _ensure_label_free_bf_channel

        params = {"channels_to_process": "0,1", "bf_channel_index": "2"}
        _ensure_label_free_bf_channel(params, label_free_enabled=False)
        assert params["channels_to_process"] == "0,1"

    def test_bf_channel_survives_staging_end_to_end(self, tmp_path: Path):
        """Wiring check: the staged Raw dir must actually contain the BF channel.

        Unit-testing the helper alone passes even if nothing calls it.
        """
        from bfs2.preprocessing.orchestrator import _process_tiff_directory

        acq = tmp_path / "acq"
        _write_acquisition_folder(acq, ["s0"], n_t=1, n_c=2)  # channels 0 and 1

        _process_tiff_directory(
            tiff_dir=acq,
            output_dir=tmp_path / "out",
            params={
                "tiff_scene_layout": "subdir_per_scene",
                "channels_to_process": "0",  # fluorescence only...
                "bf_channel_index": "1",  # ...but label-free needs channel 1
            },
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="exp",
            denoise=False,
            denoise_model="denoise_cyto3",
            label_free_enabled=True,
            label_free_model_dir=str(tmp_path / "no_models"),
        )

        staged = sorted(f.name for f in (tmp_path / "out" / "Raw").rglob("*.tif"))
        assert any("_C1_" in n for n in staged), f"brightfield channel was not staged: {staged}"

    @pytest.mark.parametrize("current", ["all", "", None])
    def test_all_or_empty_selection_untouched(self, current):
        from bfs2.preprocessing.orchestrator import _ensure_label_free_bf_channel

        params = {"bf_channel_index": "2"}
        if current is not None:
            params["channels_to_process"] = current
        _ensure_label_free_bf_channel(params, label_free_enabled=True)
        assert params.get("channels_to_process", "") == (current or "")


@pytest.mark.unit
class TestCanonicalDetectionIsCaseInsensitive:
    """Path.glob is case-sensitive on Linux, so a literal "*.tif" misses .tiff/.TIF."""

    @pytest.mark.parametrize("ext", [".tif", ".tiff", ".TIF", ".TIFF"])
    def test_already_canonical_folder_is_not_restaged(self, tmp_path: Path, ext: str):
        from bfs2.preprocessing.orchestrator import _is_canonical_tiff_layout

        d = tmp_path / "canon"
        d.mkdir()
        tifffile.imwrite(str(d / f"x_S0_C0_T0001{ext}"), np.zeros((2, 4, 4), dtype=np.uint16))
        assert _is_canonical_tiff_layout(d) is True

    def test_non_canonical_names_are_still_rejected(self, tmp_path: Path):
        from bfs2.preprocessing.orchestrator import _is_canonical_tiff_layout

        d = tmp_path / "acq"
        d.mkdir()
        tifffile.imwrite(str(d / "micropatterns_7min.tif"), np.zeros((2, 4, 4), dtype=np.uint16))
        assert _is_canonical_tiff_layout(d) is False
