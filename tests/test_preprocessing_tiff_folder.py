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

    def test_per_row_tiff_layout_voxel_z_reaches_the_label_free_stage(self, tmp_path: Path, monkeypatch):
        """lf_model_voxel_z_um resamples against the row's own z spacing, not the project's."""
        import bfs2.preprocessing.orchestrator as orch
        from bfs2.io.filelist_generator import _layout_to_json
        from bfs2.io.tiff_folder import TiffFolderLayout
        from bfs2.preprocessing import raw_extraction
        from bfs2.preprocessing.label_free_z_resample import resolve_lf_z_resample_factor

        acq = tmp_path / "acq"
        _write_acquisition_folder(acq, ["a"], n_t=1, n_c=1)
        seen: dict = {}

        def _fake_process_tiff(*args, **kwargs):
            seen.update(kwargs.get("params") or {})
            return {"ok": True}

        monkeypatch.setattr(orch, "_process_tiff_directory", _fake_process_tiff)
        monkeypatch.setattr(raw_extraction, "stage_tiff_folder_to_canonical", lambda *a, **k: None)

        layout = TiffFolderLayout(kind="flat_multi_scene", voxel_z_um=0.5)
        row = self._build_row(tmp_path, acq, tiff_layout_json=_layout_to_json(layout))
        orch._process_csv_row(
            row,
            path_col="path",
            output_dir=tmp_path / "out",
            params={"voxel_z_um": "1.0", "lf_model_voxel_z_um": "0.5"},
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="exp",
            denoise=False,
            denoise_model="",
        )
        assert seen["voxel_z_um"] == 0.5
        assert resolve_lf_z_resample_factor(seen) is None  # row already at the model's spacing

    def test_canonical_row_tiff_layout_voxel_z_reaches_the_label_free_stage(self, tmp_path: Path, monkeypatch):
        """A row that needs no staging still runs label-free at its own z spacing."""
        import bfs2.preprocessing.orchestrator as orch
        from bfs2.io.filelist_generator import _layout_to_json
        from bfs2.io.tiff_folder import TiffFolderLayout

        scene = tmp_path / "canon_S0"
        scene.mkdir()
        tifffile.imwrite(str(scene / "canon_S0_C0_T0001.tif"), np.zeros((3, 8, 8), dtype=np.uint16))
        seen: dict = {}

        def _fake_process_tiff(tiff_dir, output_dir, params, **kwargs):
            seen.update(params)
            return {"ok": True}

        monkeypatch.setattr(orch, "_process_tiff_directory", _fake_process_tiff)
        row = self._build_row(
            tmp_path, scene, tiff_layout_json=_layout_to_json(TiffFolderLayout(kind="single_scene", voxel_z_um=0.5))
        )
        orch._process_csv_row(
            row,
            path_col="path",
            output_dir=tmp_path / "out",
            params={"voxel_z_um": "1.0", "lf_model_voxel_z_um": "0.5"},
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="exp",
            denoise=False,
            denoise_model="",
        )
        assert not (tmp_path / "out" / "Raw").exists()  # canonical: not staged
        assert seen["voxel_z_um"] == 0.5

    def test_canonical_row_layout_is_not_read_when_label_free_z_resampling_is_off(self, tmp_path: Path, monkeypatch):
        """Without lf_model_voxel_z_um a canonical row runs as on main: its tiff_layout_json is not parsed."""
        import bfs2.preprocessing.orchestrator as orch

        scene = tmp_path / "canon_S0"
        scene.mkdir()
        tifffile.imwrite(str(scene / "canon_S0_C0_T0001.tif"), np.zeros((3, 8, 8), dtype=np.uint16))
        seen: dict = {}

        def _fake_process_tiff(tiff_dir, output_dir, params, **kwargs):
            seen.update(params)
            return {"ok": True}

        monkeypatch.setattr(orch, "_process_tiff_directory", _fake_process_tiff)
        row = self._build_row(tmp_path, scene, tiff_layout_json="not json {{")
        result = orch._process_csv_row(
            row,
            path_col="path",
            output_dir=tmp_path / "out",
            params={"voxel_z_um": "1.0", "lf_model_voxel_z_um": ""},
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
        assert seen["voxel_z_um"] == "1.0"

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


class TestStagingSplitsInFileChannels:
    """A many-file folder whose files each hold several channels internally.

    Externally stitched lattice exports are one CZYX file per timepoint, so the
    filenames carry no channel token. Grouping on the parsed ``(t, c)`` alone
    produced a single group with ``c=NaN``, which:
      * staged one "C0" file per timepoint holding BOTH channels, and
      * crashed writing it, because a 4-D array was handed to tifffile with
        ``metadata={"axes": "ZYX"}`` -> "axes do not match shape".
    """

    @staticmethod
    def _folder(tmp_path: Path, n_t: int = 3, n_c: int = 2, n_z: int = 4) -> Path:
        folder = tmp_path / "stitched"
        folder.mkdir()
        rng = np.random.default_rng(3)
        for i in range(n_t):
            vol = rng.integers(0, 500, size=(n_c, n_z, 6, 7), dtype=np.uint16)
            # Channel c is offset by 1000*c so the staged files are identifiable.
            for c in range(n_c):
                vol[c] += np.uint16(1000 * c)
            tifffile.imwrite(
                folder / f"stitched_TP{100 + i}_stitched.ome.tif",
                vol,
                photometric="minisblack",
                metadata={"axes": "CZYX"},
                ome=True,
            )
        return folder

    @pytest.mark.unit
    def test_each_internal_channel_is_staged_separately(self, tmp_path: Path):
        """Test that both channels reach disk as their own C-labelled Z-stack."""
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        folder = self._folder(tmp_path)
        out = tmp_path / "canonical"
        stage_tiff_folder_to_canonical(
            str(folder), out, {"voxel_xy_um": "0.145", "voxel_z_um": "0.145", "tiff_scene_layout": "single_scene"}
        )

        names = sorted(p.name for p in out.rglob("*.tif"))
        assert len(names) == 6, names  # 3 timepoints x 2 channels
        assert any("_C0_T0100" in n for n in names)
        assert any("_C1_T0100" in n for n in names)

    @pytest.mark.unit
    def test_the_staged_volume_is_zyx_and_holds_only_its_own_channel(self, tmp_path: Path):
        """Test that each staged file is 3-D and carries the right channel's data.

        The 1000-per-channel offset in the fixture makes a mixed-up or whole-file
        write immediately visible in the mean.
        """
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        folder = self._folder(tmp_path)
        out = tmp_path / "canonical"
        stage_tiff_folder_to_canonical(
            str(folder), out, {"voxel_xy_um": "0.145", "voxel_z_um": "0.145", "tiff_scene_layout": "single_scene"}
        )

        c0 = next(out.rglob("*_C0_T0100.tif"))
        c1 = next(out.rglob("*_C1_T0100.tif"))
        a0, a1 = tifffile.imread(c0), tifffile.imread(c1)

        assert a0.ndim == 3 and a1.ndim == 3
        assert a0.shape == (4, 6, 7)
        assert a1.mean() - a0.mean() == pytest.approx(1000, abs=50)

    @pytest.mark.unit
    def test_tp_range_counts_timepoints_from_one_not_from_the_filename(self, tmp_path: Path):
        """Test that "1-2" stages the first two timepoints, whatever they are numbered.

        ``tp_range`` is 1-based like the filelist's tp_start/tp_end, but it used
        to be matched against the absolute filename T. On a TP100.. series that
        selected nothing and the stage produced no files at all, silently.
        """
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        folder = self._folder(tmp_path, n_t=4)
        out = tmp_path / "canonical"
        stage_tiff_folder_to_canonical(
            str(folder),
            out,
            {
                "voxel_xy_um": "0.145",
                "voxel_z_um": "0.145",
                "tiff_scene_layout": "single_scene",
                "tp_range": "1-2",
            },
        )

        staged = sorted(p.name for p in out.rglob("*.tif"))
        assert staged, "tp_range 1-2 staged nothing"
        assert {n.split("_T")[-1] for n in staged} == {"0100.tif", "0101.tif"}


class TestOffsetStageWalksSceneDirs:
    """The fixed-offset stage must look inside the staged scene subdirectories.

    Staging lays out ``Raw/<stem>_S0/*.tif``, but ``apply_fixed_offset_to_tiffs``
    globs ONE directory non-recursively. ``_process_tiff_directory`` passed the
    parent, so the stage logged "No TIFF files found in ...\\Raw", returned
    without writing anything, and denoise then failed on an empty directory with
    "No files matched pattern." The two sibling call sites already iterated scene
    dirs; only this one did not. (The BR *image* path was always fine — it globs
    ``**/*.tif*``.)
    """

    @pytest.mark.unit
    def test_scene_subdirs_are_paired_with_matching_outputs(self, tmp_path: Path):
        """Test that each scene subdirectory maps to its own output subdirectory."""
        from bfs2.preprocessing.orchestrator import _iter_scene_dirs

        raw = tmp_path / "Raw"
        for scene in ("stack_S0", "stack_S1"):
            (raw / scene).mkdir(parents=True)
        out = tmp_path / "FixedOffsetCorrected"

        pairs = _iter_scene_dirs(raw, out)

        assert [(a.name, b.name) for a, b in pairs] == [("stack_S0", "stack_S0"), ("stack_S1", "stack_S1")]
        assert all(b.is_dir() for _, b in pairs)  # created, so the next stage finds them

    @pytest.mark.unit
    def test_a_flat_directory_is_passed_through_unchanged(self, tmp_path: Path):
        """Test that a layout with no scene subdirectories still works."""
        from bfs2.preprocessing.orchestrator import _iter_scene_dirs

        raw = tmp_path / "Raw"
        raw.mkdir()
        tifffile.imwrite(raw / "a.tif", np.zeros((2, 4, 4), dtype=np.uint16))
        out = tmp_path / "out"

        assert _iter_scene_dirs(raw, out) == [(raw, out)]

    @pytest.mark.unit
    def test_the_offset_reaches_files_inside_a_scene_subdir(self, tmp_path: Path):
        """Test the end-to-end shape: staged layout in, corrected files out.

        Before the fix this produced zero output files.
        """
        from bfs2.preprocessing.black_reference import apply_fixed_offset_to_tiffs
        from bfs2.preprocessing.orchestrator import _iter_scene_dirs

        raw = tmp_path / "Raw"
        scene = raw / "stack_S0"
        scene.mkdir(parents=True)
        tifffile.imwrite(scene / "stack_S0_C0_T0100.tif", np.full((2, 4, 4), 500, dtype=np.uint16))
        tifffile.imwrite(scene / "stack_S0_C1_T0100.tif", np.full((2, 4, 4), 300, dtype=np.uint16))
        out = tmp_path / "FixedOffsetCorrected"

        for scene_in, scene_out in _iter_scene_dirs(raw, out):
            apply_fixed_offset_to_tiffs(
                in_path=str(scene_in),
                out_path=str(scene_out),
                offset_value=100,
                skip_if_exists=False,
                channels_to_correct={1},
            )

        produced = sorted(p.name for p in out.rglob("*.tif"))
        assert len(produced) == 2, produced
        # Only the selected channel is corrected; the other is copied unchanged.
        assert tifffile.imread(out / "stack_S0" / "stack_S0_C0_T0100.tif").mean() == pytest.approx(500)
        assert tifffile.imread(out / "stack_S0" / "stack_S0_C1_T0100.tif").mean() == pytest.approx(200)


class TestOffsetStageCrops:
    """The fixed-offset stage must crop, like the BR-image stage always has.

    ``run_black_reference_subtraction`` takes a ``crop_region`` and applies it;
    ``apply_fixed_offset_to_tiffs`` took no crop argument at all. On a
    folder-of-TIFFs input in offset mode nothing cropped, yet the downstream
    folders were still named ``*_Crop`` — full-frame data in a directory that
    claims otherwise.
    """

    CROP = {"crop_y_min": 10, "crop_y_max": 30, "crop_x_min": 5, "crop_x_max": 25}

    @staticmethod
    def _scene(tmp_path: Path) -> Path:
        scene = tmp_path / "Raw" / "stack_S0"
        scene.mkdir(parents=True)
        tifffile.imwrite(scene / "stack_S0_C0_T0100.tif", np.full((3, 40, 40), 500, dtype=np.uint16))
        tifffile.imwrite(scene / "stack_S0_C1_T0100.tif", np.full((3, 40, 40), 300, dtype=np.uint16))
        return scene

    @pytest.mark.unit
    def test_the_corrected_channel_is_cropped(self, tmp_path: Path):
        """Test that the offset stage emits the crop box, not the full frame."""
        from bfs2.preprocessing.black_reference import apply_fixed_offset_to_tiffs

        scene = self._scene(tmp_path)
        out = tmp_path / "FixedOffsetCorrected_Crop"

        apply_fixed_offset_to_tiffs(
            in_path=str(scene),
            out_path=str(out),
            offset_value=100,
            skip_if_exists=False,
            channels_to_correct={1},
            crop_region=self.CROP,
        )

        arr = tifffile.imread(out / "stack_S0_C1_T0100.tif")
        assert arr.shape == (3, 20, 20)
        assert arr.mean() == pytest.approx(200)  # offset applied too

    @pytest.mark.unit
    def test_a_non_selected_channel_is_cropped_but_not_offset(self, tmp_path: Path):
        """Test that a pass-through channel lands on the same grid as the corrected one.

        Copying it uncropped would leave the two channels on different grids,
        which every later stage assumes cannot happen.
        """
        from bfs2.preprocessing.black_reference import apply_fixed_offset_to_tiffs

        scene = self._scene(tmp_path)
        out = tmp_path / "FixedOffsetCorrected_Crop"

        apply_fixed_offset_to_tiffs(
            in_path=str(scene),
            out_path=str(out),
            offset_value=100,
            skip_if_exists=False,
            channels_to_correct={1},
            crop_region=self.CROP,
        )

        arr = tifffile.imread(out / "stack_S0_C0_T0100.tif")
        assert arr.shape == (3, 20, 20)  # cropped
        assert arr.mean() == pytest.approx(500)  # but NOT offset

    @pytest.mark.unit
    def test_no_crop_region_leaves_the_frame_alone(self, tmp_path: Path):
        """Test that crop_enabled=False behaviour is unchanged."""
        from bfs2.preprocessing.black_reference import apply_fixed_offset_to_tiffs

        scene = self._scene(tmp_path)
        out = tmp_path / "FixedOffsetCorrected"

        apply_fixed_offset_to_tiffs(
            in_path=str(scene),
            out_path=str(out),
            offset_value=100,
            skip_if_exists=False,
            channels_to_correct={1},
            crop_region=None,
        )

        assert tifffile.imread(out / "stack_S0_C1_T0100.tif").shape == (3, 40, 40)

    @pytest.mark.unit
    def test_the_summary_counts_skipped_files(self, tmp_path: Path, caplog):
        """Test that a re-run skipping every file says so instead of "0 corrected, 0 copied"."""
        import logging

        from bfs2.preprocessing.black_reference import apply_fixed_offset_to_tiffs

        scene = self._scene(tmp_path)
        out = tmp_path / "FixedOffsetCorrected"
        kwargs = {"in_path": str(scene), "out_path": str(out), "offset_value": 100, "channels_to_correct": {1}}
        apply_fixed_offset_to_tiffs(skip_if_exists=False, **kwargs)

        with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.black_reference"):
            apply_fixed_offset_to_tiffs(skip_if_exists=True, **kwargs)

        assert "0 corrected, 0 copied unchanged, 2 skipped" in caplog.text

    @pytest.mark.unit
    def test_already_cropped_input_is_not_cropped_twice(self, tmp_path: Path):
        """Test that re-running over cropped output is a no-op, not a second crop."""
        from bfs2.preprocessing.black_reference import _crop_stack_to_region

        already = np.zeros((3, 20, 20), dtype=np.uint16)

        assert _crop_stack_to_region(already, self.CROP).shape == (3, 20, 20)


class TestStagingAppliesCrop:
    """Staging must crop, like ND2/CZI extraction writing Raw_Crop.

    The crop box is fixed on the Load Data page, so it is known at staging time.
    The TIFF-folder route ignored it and hardcoded the folder name to "Raw", so a
    cropped project got full-frame data in ``Raw`` while every later folder was
    named ``*_Crop`` — and the downstream ``f"Raw{suffix}"`` lookups never matched.
    """

    CROP = {
        "crop_enabled": "true",
        "crop_z_min": "1",
        "crop_z_max": "4",
        "crop_y_min": "10",
        "crop_y_max": "30",
        "crop_x_min": "5",
        "crop_x_max": "25",
    }

    @staticmethod
    def _folder(tmp_path: Path, n_t: int = 2, n_c: int = 2, n_z: int = 6) -> Path:
        folder = tmp_path / "stitched"
        folder.mkdir()
        rng = np.random.default_rng(11)
        for i in range(n_t):
            vol = rng.integers(0, 500, size=(n_c, n_z, 40, 40), dtype=np.uint16)
            tifffile.imwrite(
                folder / f"stitched_TP{100 + i}_stitched.ome.tif",
                vol,
                photometric="minisblack",
                metadata={"axes": "CZYX"},
                ome=True,
            )
        return folder

    @pytest.mark.unit
    def test_staged_volumes_are_cropped_in_z_and_xy(self, tmp_path: Path):
        """Test that the staged stacks carry the crop box, not the full frame."""
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        out = tmp_path / "Raw_Crop"
        stage_tiff_folder_to_canonical(
            str(self._folder(tmp_path)),
            out,
            {"voxel_xy_um": "0.145", "voxel_z_um": "0.145", "tiff_scene_layout": "single_scene", **self.CROP},
        )

        staged = sorted(out.rglob("*.tif"))
        assert staged, "nothing staged"
        assert tifffile.imread(staged[0]).shape == (3, 20, 20)  # Z 1:4, Y 10:30, X 5:25

    @pytest.mark.unit
    def test_crop_disabled_stages_the_full_frame(self, tmp_path: Path):
        """Test that the uncropped path is unchanged."""
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        out = tmp_path / "Raw"
        stage_tiff_folder_to_canonical(
            str(self._folder(tmp_path)),
            out,
            {"voxel_xy_um": "0.145", "voxel_z_um": "0.145", "tiff_scene_layout": "single_scene"},
        )

        assert tifffile.imread(sorted(out.rglob("*.tif"))[0]).shape == (6, 40, 40)

    @pytest.mark.unit
    def test_an_xy_only_crop_is_staged_with_the_full_z_extent(self, tmp_path: Path):
        """Test that blank Z bounds (crop_xy_only) still crop XY, keeping every plane.

        The box used to require all six bounds, so an XY-only project staged
        full-frame stacks into Raw_Crop and every later *_Crop stage ran uncropped.
        """
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        xy_only = {**self.CROP, "crop_xy_only": "True", "crop_z_min": "", "crop_z_max": ""}
        out = tmp_path / "Raw_Crop"
        stage_tiff_folder_to_canonical(
            str(self._folder(tmp_path, n_z=6)),
            out,
            {"voxel_xy_um": "0.145", "voxel_z_um": "0.145", "tiff_scene_layout": "single_scene", **xy_only},
        )

        shapes = {tifffile.imread(p).shape for p in out.rglob("*.tif")}
        assert shapes == {(6, 20, 20)}

    @pytest.mark.unit
    def test_a_partial_crop_box_is_ignored_rather_than_guessed(self, tmp_path: Path):
        """Test that a half-configured crop crops nothing instead of inventing edges."""
        from bfs2.preprocessing.raw_extraction import _staging_crop_box

        assert _staging_crop_box({"crop_enabled": "true", "crop_y_min": "10"}) is None
        assert (
            _staging_crop_box(
                {
                    "crop_enabled": "false",
                    **{k: v for k, v in TestStagingAppliesCrop.CROP.items() if k != "crop_enabled"},
                }
            )
            is None
        )
        assert _staging_crop_box(TestStagingAppliesCrop.CROP) == (1, 4, 10, 30, 5, 25)

    #: crop_enabled with a blank box, and ROI minimums small enough for a 64x64 frame.
    BLANK_BOX = {
        "crop_enabled": "true",
        "crop_use_gpu": "False",
        "crop_min_roi_z": "1",
        "crop_min_roi_y": "4",
        "crop_min_roi_x": "4",
        "voxel_xy_um": "0.145",
        "voxel_z_um": "0.145",
        "tiff_scene_layout": "single_scene",
        **dict.fromkeys(("crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"), ""),
    }

    @staticmethod
    def _bright_block_folder(tmp_path: Path) -> Path:
        """A one-timepoint, one-channel folder whose signal sits in Y 20:36, X 30:46."""
        folder = tmp_path / "blank_box"
        folder.mkdir()
        rng = np.random.default_rng(3)
        vol = rng.integers(90, 110, size=(6, 64, 64), dtype=np.uint16)
        vol[:, 20:36, 30:46] = 4000
        tifffile.imwrite(folder / "blank_box_TP1.ome.tif", vol, metadata={"axes": "ZYX"}, ome=True)
        return folder

    @pytest.mark.unit
    def test_a_blank_crop_box_is_computed_headlessly(self, tmp_path: Path):
        """Test that crop_enabled with a blank box crops to a detected box, not the full frame.

        Only the Load Data page computed a TIFF input's box, so a headless run staged
        full-frame data into Raw_Crop and every later *_Crop folder inherited it.
        """
        from bfs2.preprocessing.orchestrator import _ensure_canonical_tiff_input

        params = dict(self.BLANK_BOX)
        staged = _ensure_canonical_tiff_input(self._bright_block_folder(tmp_path), tmp_path / "preprocessed", params)

        box = [
            int(params[k]) for k in ("crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max")
        ]
        z0, z1, y0, y1, x0, x1 = box
        assert y0 <= 20 and y1 >= 36 and x0 <= 30 and x1 >= 46  # the signal is inside the box
        assert y1 - y0 < 64 and x1 - x0 < 64  # and it is smaller than the frame
        assert tifffile.imread(sorted(staged.rglob("*.tif"))[0]).shape == (z1 - z0, y1 - y0, x1 - x0)
        record = pd.read_csv(tmp_path / "configs" / "detected_crops.csv")
        assert record.iloc[-1].tolist() == ["blank_box", *box]

    @pytest.mark.unit
    def test_a_single_ome_tiff_records_its_box_under_the_staged_scene_stem(self, tmp_path: Path):
        """Test that the record's stem prefixes the staged scene folder and reads back for the BR crop."""
        import logging

        from bfs2.preprocessing.orchestrator import _ensure_canonical_tiff_input, _get_scene_crop_region

        src = self._bright_block_folder(tmp_path) / "blank_box_TP1.ome.tif"
        # An earlier run's record under the old .ome-stripped stem, with a different box.
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs" / "detected_crops.csv").write_text(
            "file_stem,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\nblank_box_TP1,0,6,1,2,3,4\n"
        )
        params = dict(self.BLANK_BOX)
        staged = _ensure_canonical_tiff_input(src, tmp_path / "preprocessed", params)

        stem = pd.read_csv(tmp_path / "configs" / "detected_crops.csv").iloc[-1]["file_stem"]
        assert stem == "blank_box_TP1.ome"
        assert [d.name for d in staged.iterdir() if d.is_dir()] == [f"{stem}_S0"]
        # A re-run with blank params recovers the same box from the record.
        region = _get_scene_crop_region(0, {}, src, logging.getLogger(__name__), tmp_path / "preprocessed")
        assert region == {k: int(params[k]) for k in ("crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max")}

    @pytest.mark.unit
    def test_the_csv_route_carries_a_computed_box_to_the_row_params(self, tmp_path: Path, monkeypatch):
        """Test that the box staging computes reaches the black-reference stages of that row."""
        import bfs2.preprocessing.orchestrator as orch

        seen: dict = {}

        def _fake_process_tiff(tiff_dir, output_dir, params, **kwargs):
            seen.update(params)
            return {"ok": True}

        monkeypatch.setattr(orch, "_process_tiff_directory", _fake_process_tiff)
        folder = self._bright_block_folder(tmp_path)
        row = pd.Series({"path": str(folder), "scene_index": pd.NA, "selected": True, "tiff_layout_json": pd.NA})
        orch._process_csv_row(
            row,
            path_col="path",
            output_dir=tmp_path / "preprocessed",
            params=dict(self.BLANK_BOX),
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="exp",
            denoise=False,
            denoise_model="",
        )

        assert seen.get("crop_y_min") not in (None, "")
        assert int(seen["crop_y_max"]) - int(seen["crop_y_min"]) < 64

    @pytest.mark.unit
    def test_a_partial_crop_box_is_refused_at_staging(self, tmp_path: Path):
        """Test that a half-filled XY box raises instead of staging full-frame into Raw_Crop."""
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        params = {**self.BLANK_BOX, "crop_y_min": "10"}
        with pytest.raises(ValueError, match="incomplete or unreadable"):
            stage_tiff_folder_to_canonical(str(self._bright_block_folder(tmp_path)), tmp_path / "Raw_Crop", params)

    @pytest.mark.unit
    def test_a_missing_crop_volume_is_refused(self, tmp_path: Path):
        """Test that a box with no ROI volume to detect on raises rather than staging the full frame."""
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        # The series holds two timepoints, so timepoint 7 has no volume.
        params = {**self.BLANK_BOX, "crop_use_specific_timepoint": "True", "crop_timepoint": "7"}
        with pytest.raises(ValueError, match="at timepoint 7"):
            stage_tiff_folder_to_canonical(str(self._folder(tmp_path)), tmp_path / "Raw_Crop", params)
        assert not list((tmp_path / "Raw_Crop").rglob("*.tif"))

    @pytest.mark.unit
    def test_a_virtual_crop_roi_channel_falls_back_to_brightfield(self, tmp_path: Path, monkeypatch):
        """Test that a label-free ROI channel the input cannot hold detects on bf_channel_index, as ND2/CZI do."""
        import bfs2.preprocessing.crop as crop
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        detected_on: list[int] = []
        real = crop.br_subtract_and_crop

        def _spy(roi_volume, z_extra_volumes, roi_channel, *args, **kwargs):
            detected_on.append(roi_channel)
            return real(roi_volume, z_extra_volumes, roi_channel, *args, **kwargs)

        monkeypatch.setattr(crop, "br_subtract_and_crop", _spy)
        params = {**self.BLANK_BOX, "crop_roi_channel": "5", "bf_channel_index": "1"}  # the series holds C0, C1
        stage_tiff_folder_to_canonical(str(self._folder(tmp_path)), tmp_path / "Raw_Crop", params)

        assert detected_on == [1]
        assert params["crop_y_min"] not in (None, "")

    @pytest.mark.unit
    def test_z_detect_channels_load_the_present_ones_and_skip_the_missing(
        self, tmp_path: Path, monkeypatch, caplog: pytest.LogCaptureFixture
    ):
        """Test that a missing Z-detect channel is skipped and a present one reaches detection.

        The filenames carry the channel, so the channel count comes from them, and each
        file is a single 2-D plane.
        """
        import bfs2.preprocessing.crop as crop
        from bfs2.io.tiff_folder import DEFAULT_REGEX_PRESETS
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        folder = tmp_path / "planes"
        folder.mkdir()
        rng = np.random.default_rng(5)
        for c in (0, 1):
            plane = rng.integers(90, 110, size=(64, 64), dtype=np.uint16)
            plane[20:36, 30:46] = 4000
            tifffile.imwrite(folder / f"T001_C{c}.tif", plane)

        seen: dict = {}
        real = crop.br_subtract_and_crop

        def _spy(roi_volume, z_extra_volumes, roi_channel, z_extra_channels, *args, **kwargs):
            seen["roi_ndim"] = roi_volume.ndim
            seen["extra"] = list(z_extra_channels)
            return real(roi_volume, z_extra_volumes, roi_channel, z_extra_channels, *args, **kwargs)

        monkeypatch.setattr(crop, "br_subtract_and_crop", _spy)
        # C2 is unreadable: an optional Z-detect channel that fails to read is skipped too.
        # channels_to_process keeps staging itself away from it.
        (folder / "T001_C2.tif").write_bytes(b"not a tiff")
        params = {
            **self.BLANK_BOX,
            "crop_z_detect_channels": "0,1,2,7",
            "channels_to_process": "0,1",
            "tiff_filename_regex": DEFAULT_REGEX_PRESETS["TC_only"],
        }
        with caplog.at_level("WARNING", logger="bfs2.preprocessing.raw_extraction"):
            stage_tiff_folder_to_canonical(str(folder), tmp_path / "Raw_Crop", params)

        assert seen == {"roi_ndim": 3, "extra": [1]}
        assert "Crop Z-detect channel 2 read failed" in caplog.text
        assert int(params["crop_x_max"]) - int(params["crop_x_min"]) < 64

    @pytest.mark.unit
    def test_a_failed_crop_detection_is_refused(self, tmp_path: Path, monkeypatch):
        """Test that a detector error raises instead of the ND2/CZI full-frame fallback."""
        import bfs2.preprocessing.crop as crop
        from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

        def _boom(*args, **kwargs):
            raise RuntimeError("no ROI found")

        monkeypatch.setattr(crop, "br_subtract_and_crop", _boom)
        with pytest.raises(ValueError, match="no ROI found"):
            stage_tiff_folder_to_canonical(
                str(self._bright_block_folder(tmp_path)), tmp_path / "Raw_Crop", dict(self.BLANK_BOX)
            )
        assert not list((tmp_path / "Raw_Crop").rglob("*.tif"))

    @pytest.mark.unit
    def test_the_staged_folder_takes_the_crop_suffix(self, tmp_path: Path):
        """Test that the staged root is Raw_Crop when cropping, matching the CZI route."""
        from bfs2.preprocessing.orchestrator import _ensure_canonical_tiff_input

        staged = _ensure_canonical_tiff_input(
            self._folder(tmp_path),
            tmp_path / "proj",
            {
                "voxel_xy_um": "0.145",
                "voxel_z_um": "0.145",
                "tiff_scene_layout": "single_scene",
                **self.CROP,
            },
        )

        assert staged.name == "Raw_Crop"


class TestFixedOffsetStageParams:
    """The TIFF-folder fixed-offset stage must read its CSV params as the user set them."""

    @staticmethod
    def _run(tmp_path: Path, monkeypatch, params: dict) -> list[dict]:
        import bfs2.preprocessing.black_reference as br
        import bfs2.preprocessing.orchestrator as orch

        staged = tmp_path / "out" / "Raw"
        staged.mkdir(parents=True)
        monkeypatch.setattr(orch, "_ensure_canonical_tiff_input", lambda *a, **k: staged)
        calls: list[dict] = []
        monkeypatch.setattr(br, "apply_fixed_offset_to_tiffs", lambda **kw: calls.append(kw))

        orch._process_tiff_directory(
            tmp_path / "in",
            tmp_path / "out",
            params,
            black_reference=True,
            black_reference_mode="offset",
            black_reference_offset=100,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="",
            denoise=False,
            denoise_model="",
        )
        assert calls, "the offset stage never ran"
        return calls

    @pytest.mark.unit
    def test_a_csv_false_turns_skip_if_exists_off(self, tmp_path: Path, monkeypatch):
        """Test that "False" from the CSV disables skipping (a non-empty string was truthy)."""
        calls = self._run(tmp_path, monkeypatch, {"blackref_skip_if_exists": "False"})
        assert [c["skip_if_exists"] for c in calls] == [False]

    @pytest.mark.unit
    def test_stale_crop_bounds_do_not_crop_when_cropping_is_off(self, tmp_path: Path, monkeypatch):
        """Test that crop_* left in params with crop_enabled off do not crop into an unsuffixed folder."""
        stale = {"crop_enabled": "False", "crop_y_min": "10", "crop_y_max": "30", "crop_x_min": "5", "crop_x_max": "25"}
        calls = self._run(tmp_path, monkeypatch, stale)
        assert [c["crop_region"] for c in calls] == [None]

    @pytest.mark.unit
    def test_the_crop_still_applies_when_cropping_is_on(self, tmp_path: Path, monkeypatch):
        """Test that the gate leaves the enabled case cropping."""
        on = {"crop_enabled": "True", "crop_y_min": "10", "crop_y_max": "30", "crop_x_min": "5", "crop_x_max": "25"}
        calls = self._run(tmp_path, monkeypatch, on)
        assert [c["crop_region"] for c in calls] == [
            {"crop_y_min": 10, "crop_y_max": 30, "crop_x_min": 5, "crop_x_max": 25}
        ]
