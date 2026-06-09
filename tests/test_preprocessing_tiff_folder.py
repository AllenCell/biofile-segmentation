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
