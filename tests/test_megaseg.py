"""Tests for MegaSeg / structure-segmentation integration (v2).

Covers pure helpers (filename, channel parsing, device resolution), the
structure-feature measurement, and the request/param plumbing. The predictor
itself (CUDA + 200 MB checkpoint) is exercised separately.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import tifffile

# Import the torch-free helpers from structure_segmentation so this module
# collects in environments without torch installed (e.g. CI).
from bfs2.segmentation.structure_segmentation import (
    _resolve_torch_device,
    parse_structure_channels,
    structure_mask_filename,
)


@pytest.fixture(autouse=True)
def _nellie_in_process(monkeypatch):
    """Batch tests fake Nellie in this process; spawn workers would import the real one. Explicit counts still apply."""
    from bfs2.segmentation import structure_segmentation

    monkeypatch.setattr(structure_segmentation, "NELLIE_MAX_AUTO_WORKERS", 1)


class TestStructureMaskFilename:
    def test_megaseg_suffix_preserves_channel(self):
        assert structure_mask_filename("Scene01_C2_T0001", "megaseg") == "Scene01_C2_T0001_megaseg_masks.tif"

    def test_nellie_suffix(self):
        assert structure_mask_filename("S0_C3_T0010", "nellie") == "S0_C3_T0010_nellie_masks.tif"


class TestParseStructureChannels:
    def test_comma_list(self):
        assert parse_structure_channels({"seg_structure_channels": "2,3"}) == [2, 3]

    def test_bracketed_list_string(self):
        assert parse_structure_channels({"seg_structure_channels": "[2, 3]"}) == [2, 3]

    def test_python_list(self):
        assert parse_structure_channels({"seg_structure_channels": [0, 2, 2]}) == [0, 2]

    def test_legacy_single_fallback(self):
        assert parse_structure_channels({"seg_structure_channel_index": "1"}) == [1]

    def test_empty(self):
        assert parse_structure_channels({}) == []

    def test_resolves_channel_names(self):
        params = {
            "channel_count": "3",
            "ch0_name": "DAPI",
            "ch1_name": "GFP",
            "ch2_name": "mCherry",
            "seg_structure_channels": "GFP,mCherry",
        }
        assert parse_structure_channels(params) == [1, 2]

    def test_numeric_channel_name_resolves_to_its_index(self):
        """A channel named after its wavelength ("488") is a name, not index 488."""
        params = {"channel_count": "2", "ch0_name": "TL740", "ch1_name": "488", "seg_structure_channels": "488"}
        assert parse_structure_channels(params) == [1]

    def test_index_inputs_stay_indices_when_a_name_is_numeric(self):
        """Integer list items and the legacy index key are indices, even if a channel is named "1"."""
        names = {"channel_count": "2", "ch0_name": "1", "ch1_name": "0"}
        assert parse_structure_channels({**names, "seg_structure_channels": [1]}) == [1]
        assert parse_structure_channels({**names, "seg_structure_channel_index": "1"}) == [1]
        assert parse_structure_channels({**names, "seg_structure_channels": "1"}) == [0]

    def test_resolves_disambiguated_name(self):
        params = {"channel_count": "3", "ch2_name": "mCherry", "seg_structure_channels": "mCherry (C2)"}
        assert parse_structure_channels(params) == [2]


class TestResolveTorchDevice:
    def test_cpu(self):
        assert _resolve_torch_device("cpu") == "cpu"

    def test_explicit_cuda(self):
        assert _resolve_torch_device("cuda:1") == "cuda:1"

    def test_int_device(self):
        torch = pytest.importorskip("torch")
        assert _resolve_torch_device(1) == ("cuda:1" if torch.cuda.is_available() else "cpu")

    def test_auto(self):
        torch = pytest.importorskip("torch")
        expected = "cuda:0" if torch.cuda.is_available() else "cpu"
        for token in ("auto", "gpu", "cuda"):
            assert _resolve_torch_device(token) == expected

    def test_auto_without_torch_is_cpu_safe(self):
        # Even without CUDA/torch the helper must never raise (falls back to cpu).
        assert _resolve_torch_device("auto") in ("cpu",) or _resolve_torch_device("auto").startswith("cuda")


class TestStructureFeatures:
    def test_volume_intensity_instances_per_compartment(self, tmp_path):
        from bfs2.features.structure_features import measure_structure_for_scene

        # Co-located scene folder holds compartment masks + structure mask.
        scene = tmp_path / "segmented" / "FixedOffset_3d_flows" / "S0"
        raw = tmp_path / "raw" / "S0"
        scene.mkdir(parents=True)
        raw.mkdir(parents=True)

        Z, Y, X = 4, 16, 16
        # Two nuclei (labels 1 and 2)
        nuc = np.zeros((Z, Y, X), np.uint16)
        nuc[1:3, 2:6, 2:6] = 1
        nuc[1:3, 9:14, 9:14] = 2
        tifffile.imwrite(scene / "S0_C0_T0001_cp_masks.tif", nuc)

        # Structure (megaseg) on channel C2: covers half of nucleus 1, none of nucleus 2.
        struct = np.zeros((Z, Y, X), np.uint8)
        struct[1:3, 2:4, 2:6] = 1  # 16 voxels, all inside nucleus 1
        tifffile.imwrite(scene / "S0_C2_T0001_megaseg_masks.tif", struct)

        # Raw C2 intensity (constant 300 where structure is)
        rawimg = np.full((Z, Y, X), 300, np.uint16)
        tifffile.imwrite(raw / "S0_C2_T0001.tif", rawimg)

        df = measure_structure_for_scene(
            scene_id="S0",
            scene_struct_dir=scene,
            compartment_dirs={"nuclei": scene},
            compartment_patterns={"nuclei": "*_cp_masks*.tif"},
            scene_raw_dir=raw,
            voxel_xy_um=0.1,
            voxel_z_um=0.5,
        ).compartments
        assert not df.empty
        r1 = df[df["object_id"] == 1].iloc[0]
        r2 = df[df["object_id"] == 2].iloc[0]
        # Nucleus 1: 16 structure voxels out of 32 -> fraction 0.5
        assert int(r1["struct_megaseg_C2_vol_voxels_nuclei"]) == 16
        assert float(r1["struct_megaseg_C2_frac_nuclei"]) == pytest.approx(0.5)
        assert float(r1["struct_megaseg_C2_vol_um3_nuclei"]) == pytest.approx(16 * 0.1 * 0.1 * 0.5)
        assert float(r1["struct_megaseg_C2_int_mean_nuclei"]) == pytest.approx(300.0)
        assert int(r1["struct_megaseg_C2_n_objects_nuclei"]) == 1
        # Nucleus 2: no structure
        assert int(r2["struct_megaseg_C2_vol_voxels_nuclei"]) == 0
        assert float(r2["struct_megaseg_C2_frac_nuclei"]) == 0.0
        assert int(r2["struct_megaseg_C2_n_objects_nuclei"]) == 0


def test_segmentation_request_v2_fields(tmp_path):
    from bfs2.types import SegmentationRequest

    # Use tmp_path (OS-correct absolute path) — SegmentationRequest rejects a
    # relative output_dir, and "/tmp/out" is not absolute on Windows.
    req = SegmentationRequest(
        input_path=str(tmp_path / "in"),
        channel="C0",
        output_dir=str(tmp_path / "out"),
        seg_structure_model="megaseg",
        seg_structure_channels="2,3",
    )
    assert req.seg_structure_model == "megaseg"
    assert req.seg_structure_channels == "2,3"
    assert req.megaseg_model_path == "models/megaseg"
    assert not hasattr(req, "megaseg_channel_index")


def test_feature_request_struct_toggles(tmp_path):
    from bfs2.types import FeatureRequest

    # tmp_path is OS-correct absolute; "/tmp/o" is not absolute on Windows.
    req = FeatureRequest(masks_dir=str(tmp_path / "m"), raw_dir=str(tmp_path / "r"), output_dir=str(tmp_path / "o"))
    assert req.struct_volume_per_compartment is True
    assert req.struct_intensity_stats is True
    assert req.struct_instance_counts is True
    assert not hasattr(req, "megaseg_channel_index")


def test_default_params_include_structure_v2():
    from bfs2.config._default_params import DEFAULT_PARAMS

    keys = {d["Parameter"] for d in DEFAULT_PARAMS}
    assert {
        "seg_structure_model",
        "seg_structure_channels",
        "megaseg_model_path",
        "feat_struct_volume",
        "feat_struct_intensity",
        "feat_struct_instances",
    } <= keys


class TestNellieKwargsFromParams:
    def test_defaults(self):
        from bfs2.segmentation.structure_segmentation import _nellie_kwargs_from_params

        kw = _nellie_kwargs_from_params({})
        assert kw["track"] is False and kw["extract_features"] is False
        assert kw["time_increment_s"] is None
        assert kw["device"] == "auto"
        assert kw["max_chunk_voxels"] == int(1e6)
        assert kw["filter_min_radius_um"] == 0.25
        assert kw["network_max_radius_um"] == 1.0
        assert kw["voxel_xy_um"] is None

    def test_custom_values_and_aliases(self):
        from bfs2.segmentation.structure_segmentation import _nellie_kwargs_from_params

        kw = _nellie_kwargs_from_params(
            {
                "seg_nellie_track": "true",
                "seg_nellie_features": "True",
                "frame_interval_min": "2",
                "seg_nellie_track_max_speed_um_min": "3.5",
                "seg_nellie_track_max_gap": "2",
                "seg_nellie_track_min_overlap_frac": "1.7",
                "seg_nellie_device": "weird",  # invalid -> auto
                "seg_nellie_low_memory": "true",
                "pixel_size_xy": "0.1",
                "voxel_size_z_um": "0.5",
                "seg_nellie_filter_min_radius_um": "0.3",
            }
        )
        assert kw["track"] is True and kw["extract_features"] is True
        assert kw["time_increment_s"] == 120.0
        assert kw["frame_interval_min"] == 2.0
        assert (kw["track_max_speed_um_min"], kw["track_max_gap"]) == (3.5, 2)
        assert kw["track_min_overlap_frac"] == 1.0, "clamped to 0-1"
        assert kw["device"] == "auto"
        assert kw["low_memory"] is True
        assert kw["voxel_xy_um"] == 0.1
        assert kw["voxel_z_um"] == 0.5
        assert kw["filter_min_radius_um"] == 0.3


class TestTunedNellieDefaults:
    """Max radius 1.75 um and Frobenius divisor 4, tuned on Tom20 (docs/nellie_structure_tuning.md), everywhere."""

    def test_every_layer_uses_the_tuned_defaults(self):
        import inspect

        from bfs2.config._default_params import DEFAULT_PARAMS
        from bfs2.config.parameter_schema import SegmentationParameters
        from bfs2.segmentation.nellie_wrapper import run_nellie_segmentation
        from bfs2.segmentation.structure_segmentation import _nellie_kwargs_from_params
        from bfs2.types.requests import SegmentationRequest
        from bfs2.ui.streamlit_app.pages.segment import _resolve_nellie_runtime_params

        registry = {r["Parameter"]: r["Value"] for r in DEFAULT_PARAMS}
        wrapper = inspect.signature(run_nellie_segmentation).parameters
        batch = _nellie_kwargs_from_params({})
        page = _resolve_nellie_runtime_params({})
        for key, value in (("max_radius_um", 1.75), ("frob_thresh_division", 4.0)):
            assert float(registry[f"seg_nellie_filter_{key}"]) == value
            assert getattr(SegmentationParameters, f"nellie_filter_{key}") == value
            assert SegmentationRequest.__dataclass_fields__[f"nellie_filter_{key}"].default == value
            assert wrapper[f"filter_{key}"].default == value
            assert batch[f"filter_{key}"] == value and page[f"filter_{key}"] == value
        assert float(registry["seg_nellie_min_volume_um3"]) == 0.1 == batch["min_volume_um3"]
        assert wrapper["min_volume_um3"].default == 0.1
        assert float(registry["seg_nellie_min_volume_um3"]) == float(registry["seg_nellie_track_min_volume_um3"])

    def test_a_frobenius_divisor_of_zero_turns_the_threshold_off_instead_of_taking_the_default(self):
        from bfs2.segmentation.structure_segmentation import _nellie_kwargs_from_params
        from bfs2.ui.streamlit_app.pages.segment import _resolve_nellie_runtime_params

        params = {"seg_nellie_filter_frob_thresh_division": "0"}
        assert _nellie_kwargs_from_params(params)["filter_frob_thresh_division"] == 0.0
        assert _resolve_nellie_runtime_params(params)["filter_frob_thresh_division"] == 0.0


class TestMegasegVolumeFloor:
    def test_drop_objects_uses_face_connectivity(self):
        from bfs2.segmentation.structure_segmentation import drop_objects

        m = np.zeros((1, 6, 6), np.uint8)
        m[0, 0, 0:3] = 1  # 3 voxels
        m[0, 4, 4] = m[0, 5, 5] = 1  # diagonal only: two 1-voxel objects
        out = drop_objects(m, 2)
        assert out.dtype == np.uint8 and out[0, 0, 0:3].all() and out.sum() == 3

    def test_floor_in_um3_becomes_voxels_and_needs_voxel_sizes(self, caplog):
        from bfs2.segmentation.structure_segmentation import _min_volume_voxels

        vox = {"voxel_xy_um": "0.1625", "voxel_z_um": "0.3"}  # 0.00792 um3 per voxel
        assert _min_volume_voxels(vox, "megaseg") == 13, "0.1 um3 by default"
        assert _min_volume_voxels({**vox, "megaseg_min_volume_um3": "0.2"}, "megaseg") == 26
        assert _min_volume_voxels({**vox, "megaseg_min_volume_um3": "0"}, "megaseg") == 0
        assert _min_volume_voxels({}, "megaseg") == 0 and "voxel_xy_um / voxel_z_um are not set" in caplog.text

    def test_batch_saves_masks_without_objects_below_the_floor(self, tmp_path, monkeypatch):
        pytest.importorskip("torch")  # megaseg_prediction imports torch; CI installs none
        from bfs2.segmentation import megaseg_prediction
        from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

        src = tmp_path / "preprocessed" / "Raw" / "S0"
        src.mkdir(parents=True)
        tifffile.imwrite(src / "S0_C1_T0001.tif", np.zeros((2, 8, 8), np.uint16))

        class FakePredictor:
            def predict(self, volume, threshold=None):
                m = np.zeros(volume.shape, np.uint8)
                m[0, 0:4, 0:4] = 1  # 16 voxels = 16 um3
                m[1, 7, 7] = 1  # a 1 um3 speck
                return m

        monkeypatch.setattr(megaseg_prediction, "preload_megaseg_models", lambda *a, **k: {})
        monkeypatch.setattr(megaseg_prediction, "borrow_megaseg_model", lambda pool, dev: FakePredictor())
        monkeypatch.setattr(megaseg_prediction, "return_megaseg_model", lambda pool, p: None)
        monkeypatch.setattr(megaseg_prediction, "close_megaseg_pool", lambda pool: None)
        params = {"voxel_xy_um": "1", "voxel_z_um": "1", "megaseg_min_volume_um3": "2"}

        res = run_structure_segmentation_batch(src, "megaseg", channels=[1], params=params, use_gpu=False)

        mask = tifffile.imread(res["mask_paths"][0])
        assert mask.sum() == 16 and mask[1, 7, 7] == 0


class TestDebrisFilter:
    """seg_structure_debris_filter: structure objects touching no nucleus/cell are dropped before masks are saved."""

    def test_objects_touching_no_compartment_are_dropped_and_partly_inside_ones_kept(self):
        from bfs2.segmentation.structure_segmentation import objects_to_drop

        labels = np.zeros((1, 4, 12), np.int64)
        labels[0, 1, 0:2] = 1  # inside
        labels[0, 1, 4:8] = 2  # straddles the edge
        labels[0, 1, 10:12] = 3  # outside
        inside = np.zeros(labels.shape, bool)
        inside[0, :, 0:6] = True

        assert list(np.flatnonzero(objects_to_drop(labels, inside=inside))) == [3]
        assert not objects_to_drop(labels).any(), "no floor and no compartment: nothing goes"

    def _project(self, tmp_path, *folders):
        struct = tmp_path / "preprocessed" / "Denoised_Crop" / "S0"
        struct.mkdir(parents=True)
        f = struct / "S0_C1_T0002.tif"
        tifffile.imwrite(f, np.zeros((1, 4, 12), np.uint16))
        for folder in folders:
            d = tmp_path / "segmented" / folder / "S0"
            d.mkdir(parents=True)
            cell = np.zeros((1, 4, 12), np.uint16)
            cell[0, :, 0:6] = 7
            tifffile.imwrite(d / "S0_C3_T0002_cp_masks.tif", cell)
            tifffile.imwrite(d / "S0_C2_T0002_cp_masks.tif", cell)
        return struct, f

    def test_loader_finds_the_label_free_cell_masks_by_timepoint(self, tmp_path):
        from bfs2.segmentation.structure_segmentation import debris_compartment_loader

        struct, f = self._project(tmp_path, "LabelFree_Crop_3d_flows")
        params = {"lf_nuclei_channel_index": "2", "lf_cell_channel_index": "3"}

        load = debris_compartment_loader(struct, params)  # cell by default

        inside = load(f)
        assert inside.dtype == bool and inside[0, 0, 0] and not inside[0, 0, 8]
        assert debris_compartment_loader(struct, {**params, "seg_structure_debris_filter": "nuclei"})(f) is not None
        assert debris_compartment_loader(struct, {**params, "seg_structure_debris_filter": "none"}) is None

    def test_loader_refuses_to_guess_between_segmentation_runs_or_timepoints(self, tmp_path, caplog):
        from bfs2.segmentation.structure_segmentation import debris_compartment_loader

        struct, f = self._project(tmp_path, "LabelFree_Crop_3d_flows", "LabelFree_3d_flows")
        params = {"lf_cell_channel_index": "3"}
        assert debris_compartment_loader(struct, params) is None
        assert "several folders hold cell masks" in caplog.text

        struct2, _ = self._project(tmp_path / "other", "LabelFree_Crop_3d_flows")
        load = debris_compartment_loader(struct2, params)
        assert load(struct2 / "S0_C1_T0009.tif") is None, "no mask for that timepoint: keep its objects"
        assert "kept unfiltered" in caplog.text

    def test_a_compartment_mask_that_does_not_fit_keeps_the_volume_floor(self, tmp_path, monkeypatch, caplog):
        """A crop mismatch disables only the debris filter: specks are still dropped."""
        pytest.importorskip("torch")  # megaseg_prediction imports torch; CI installs none
        from bfs2.segmentation import megaseg_prediction

        class FakePredictor:
            def predict(self, volume, threshold=None):
                m = np.zeros(volume.shape, np.uint8)
                m[0, 0:3, 0:3] = 1  # 9 voxels
                m[1, 7, 7] = 1  # speck
                return m

        src = tmp_path / "S0_C1_T0001.tif"
        tifffile.imwrite(src, np.zeros((2, 8, 8), np.uint16))
        res = megaseg_prediction.run_megaseg_segmentation(
            src,
            tmp_path / "out",
            "unused",
            predictor=FakePredictor(),
            min_volume_voxels=2,
            inside=np.ones((2, 6, 6), bool),  # another crop
        )

        mask = tifffile.imread(res["structure"])
        assert mask.sum() == 9 and mask[1, 7, 7] == 0
        assert "debris filter skipped" in caplog.text

    def test_a_2d_megaseg_image_keeps_its_objects_and_says_why(self, tmp_path, caplog):
        """A um3 floor has no meaning for a YX image, as for Nellie: nothing is dropped, and the log says so."""
        pytest.importorskip("torch")  # megaseg_prediction imports torch; CI installs none
        import logging

        from bfs2.segmentation import megaseg_prediction

        class FakePredictor:
            def predict(self, volume, threshold=None):
                m = np.zeros(volume.shape, np.uint8)
                m[0, 0, 0] = 1
                return m

        src = tmp_path / "S0_C1_T0001.tif"
        tifffile.imwrite(src, np.zeros((8, 8), np.uint16))
        with caplog.at_level(logging.INFO, logger="bfs2.segmentation.megaseg_prediction"):
            res = megaseg_prediction.run_megaseg_segmentation(
                src, tmp_path / "out", "unused", predictor=FakePredictor(), min_volume_voxels=5
            )

        assert tifffile.imread(res["structure"]).sum() == 1
        assert "not applied to the 2-D image" in caplog.text

    def test_megaseg_batch_drops_objects_outside_every_cell(self, tmp_path, monkeypatch):
        pytest.importorskip("torch")  # megaseg_prediction imports torch; CI installs none
        from bfs2.segmentation import megaseg_prediction
        from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

        struct, _ = self._project(tmp_path, "LabelFree_Crop_3d_flows")

        class FakePredictor:
            def predict(self, volume, threshold=None):
                m = np.zeros(volume.shape, np.uint8)
                m[0, 1, 0:3] = 1  # inside the cell
                m[0, 1, 9:12] = 1  # debris
                return m

        monkeypatch.setattr(megaseg_prediction, "preload_megaseg_models", lambda *a, **k: {})
        monkeypatch.setattr(megaseg_prediction, "borrow_megaseg_model", lambda pool, dev: FakePredictor())
        monkeypatch.setattr(megaseg_prediction, "return_megaseg_model", lambda pool, p: None)
        monkeypatch.setattr(megaseg_prediction, "close_megaseg_pool", lambda pool: None)
        params = {"voxel_xy_um": "1", "voxel_z_um": "1", "megaseg_min_volume_um3": "0", "lf_cell_channel_index": "3"}

        res = run_structure_segmentation_batch(struct, "megaseg", channels=[1], params=params, use_gpu=False)

        mask = tifffile.imread(res["mask_paths"][0])
        assert mask[0, 1, 0:3].all() and not mask[0, 1, 9:12].any()


class TestNellieWorkers:
    def test_worker_count_honours_the_setting_and_sizes_auto_by_cpu_and_ram(self, monkeypatch):
        import psutil

        from bfs2.segmentation import structure_segmentation as ss

        assert ss.nellie_worker_count({"seg_nellie_workers": "3"}, 100) == 3
        assert ss.nellie_worker_count({"seg_nellie_workers": "3"}, 2) == 2, "never more workers than timepoints"
        monkeypatch.setattr(ss, "NELLIE_MAX_AUTO_WORKERS", 8)
        monkeypatch.setattr(ss.os, "cpu_count", lambda: 32)
        monkeypatch.setattr(psutil, "virtual_memory", lambda: MagicMock(available=100 * 2**30))
        assert ss.nellie_worker_count({}, 100) == 1, "one worker unless asked: GPU steps queue across workers"
        assert ss.nellie_worker_count({"seg_nellie_workers": "auto"}, 100) == 8
        monkeypatch.setattr(psutil, "virtual_memory", lambda: MagicMock(available=20 * 2**30))
        assert ss.nellie_worker_count({"seg_nellie_workers": "auto"}, 100) == 2, "8 GB of RAM per worker"
        monkeypatch.setattr(ss.os, "cpu_count", lambda: 4)
        assert ss.nellie_worker_count({"seg_nellie_workers": "auto"}, 100) == 1

    def test_parallel_timepoints_each_get_their_own_mask_and_compartment(self, tmp_path, monkeypatch):
        """With workers the batch hands each timepoint its file, compartment mask path and GPU; results are collected."""
        from concurrent.futures import ThreadPoolExecutor

        from bfs2.segmentation import nellie_wrapper
        from bfs2.segmentation import structure_segmentation as ss

        src = tmp_path / "preprocessed" / "Raw" / "S0"
        src.mkdir(parents=True)
        cells = tmp_path / "segmented" / "LabelFree_3d_flows" / "S0"
        cells.mkdir(parents=True)
        for t in (1, 2, 3):
            tifffile.imwrite(src / f"S0_C1_T{t:04d}.tif", np.zeros((1, 4, 4), np.uint16))
            tifffile.imwrite(cells / f"S0_C3_T{t:04d}_cp_masks.tif", np.full((1, 4, 4), t, np.uint16))
        seen = []

        def fake(path, organelle_dir, branch_dir, *, inside=None, **kw):
            seen.append((Path(path).name, None if inside is None else bool(inside.all())))
            out = {}
            for kind, d in (("organelle", organelle_dir), ("branch", branch_dir)):
                d.mkdir(parents=True, exist_ok=True)
                out[kind] = [d / f"{Path(path).stem}_nellie_{kind}_masks.tif"]
                tifffile.imwrite(out[kind][0], np.zeros((1, 4, 4), np.uint16))
            return {**out, "features": []}

        monkeypatch.setattr(nellie_wrapper, "run_nellie_segmentation", fake)
        # Threads stand in for the spawn pool so the fake is visible; the pool call itself is unchanged.
        monkeypatch.setattr(ss, "ProcessPoolExecutor", lambda max_workers, mp_context: ThreadPoolExecutor(max_workers))
        params = {"seg_nellie_workers": "2", "lf_cell_channel_index": "3"}

        res = ss.run_structure_segmentation_batch(src, "nellie", channels=[1], params=params, use_gpu=False)

        assert res["processed"] == 3 and res["failed"] == 0
        assert sorted(seen) == [("S0_C1_T0001.tif", True), ("S0_C1_T0002.tif", True), ("S0_C1_T0003.tif", True)]


class TestStructureDiscovery:
    def test_channel_files_matches_only_channel(self, tmp_path):
        from bfs2.segmentation.structure_segmentation import _channel_files

        (tmp_path / "S0_C2_T0001.tif").write_bytes(b"x")
        (tmp_path / "S0_C2_T0002.tif").write_bytes(b"x")
        (tmp_path / "S0_C10_T0001.tif").write_bytes(b"x")  # must NOT match C1/C2
        got = sorted(p.name for p in _channel_files(tmp_path, 2))
        assert got == ["S0_C2_T0001.tif", "S0_C2_T0002.tif"]
        assert _channel_files(tmp_path, 10) == [tmp_path / "S0_C10_T0001.tif"]

    def test_discover_structure_masks(self, tmp_path):
        import numpy as np

        from bfs2.features.structure_features import discover_structure_masks

        tifffile.imwrite(tmp_path / "S0_C2_T0001_megaseg_masks.tif", np.zeros((2, 4, 4), np.uint8))
        tifffile.imwrite(tmp_path / "S0_C3_T0001_nellie_masks.tif", np.zeros((2, 4, 4), np.uint16))
        tifffile.imwrite(tmp_path / "S0_C0_T0001_cp_masks.tif", np.zeros((2, 4, 4), np.uint16))  # ignored
        found = discover_structure_masks(tmp_path)
        assert set(found) == {"megaseg", "nellie"}
        assert (2, 1) in found["megaseg"]
        assert (3, 1) in found["nellie"]


class TestBatchRunnerGuards:
    def test_no_matching_files_returns_zero(self, tmp_path):
        from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

        src = tmp_path / "preprocessed" / "Raw" / "S0"
        src.mkdir(parents=True)
        (src / "S0_C0_T0001.tif").write_bytes(b"x")
        res = run_structure_segmentation_batch(src, "megaseg", channels=[9], params={}, use_gpu=False)
        assert res == {
            "processed": 0,
            "failed": 0,
            "mask_paths": [],
            "output_dirs": {"megaseg": tmp_path / "segmented" / "Raw_megaseg" / "S0"},
        }

    def test_unknown_method_raises(self, tmp_path):
        from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

        src = tmp_path / "preprocessed" / "Raw" / "S0"
        src.mkdir(parents=True)
        (src / "S0_C0_T0001.tif").write_bytes(b"x")
        with pytest.raises(ValueError, match="bogus"):
            run_structure_segmentation_batch(src, "bogus", channels=[0], params={}, use_gpu=False)


class TestNellieBatch:
    """Nellie writes organelle and branch labels to their own folders; tracking links each channel's masks."""

    def _run(self, tmp_path, monkeypatch, params):
        from bfs2.segmentation import nellie_wrapper, structure_tracking
        from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

        src = tmp_path / "preprocessed" / "Raw_Crop" / "S0"
        src.mkdir(parents=True)
        for ch in (1, 2):
            for t in (1, 2, 3):
                (src / f"S0_C{ch}_T{t:04d}.tif").write_bytes(b"x")
        calls, tracked = [], []

        def fake(f, organelle_dir, branch_dir, **kw):
            calls.append((f.name, organelle_dir, branch_dir))
            assert "track" not in kw, "tracking is BFS2's, not a Nellie argument"
            return {
                "organelle": [organelle_dir / f"{f.stem}_nellie_organelle_masks.tif"],
                "branch": [branch_dir / f"{f.stem}_nellie_branch_masks.tif"],
                "features": [],
            }

        monkeypatch.setattr(nellie_wrapper, "run_nellie_segmentation", fake)
        monkeypatch.setattr(
            structure_tracking,
            "track_structure_series",
            lambda paths, out_dir, **kw: (
                tracked.append([p.name for p in paths]) or {"tracks": [], "lut": [], "events": []}
            ),
        )
        res = run_structure_segmentation_batch(src, "nellie", channels=[1, 2], params=params, use_gpu=False)
        return res, calls, tracked

    def test_each_timepoint_runs_alone_into_organelle_and_branch_folders(self, tmp_path, monkeypatch):
        res, calls, tracked = self._run(tmp_path, monkeypatch, {})

        assert [c[0] for c in calls] == [f"S0_C{ch}_T{t:04d}.tif" for ch in (1, 2) for t in (1, 2, 3)]
        seg = tmp_path / "segmented"
        assert {(c[1], c[2]) for c in calls} == {
            (seg / "Raw_Crop_nellie_organelle" / "S0", seg / "Raw_Crop_nellie_branch" / "S0")
        }
        assert res["processed"] == 6 and res["failed"] == 0
        assert tracked == []

    def test_tracking_links_each_channel_and_level(self, tmp_path, monkeypatch):
        _, _, tracked = self._run(
            tmp_path,
            monkeypatch,
            {"seg_nellie_track": "true", "voxel_xy_um": "0.16", "voxel_z_um": "0.3", "frame_interval_min": "0.07"},
        )

        assert tracked == [
            [f"S0_C{ch}_T{t:04d}_nellie_{kind}_masks.tif" for t in (1, 2, 3)]
            for kind in ("organelle", "branch")
            for ch in (1, 2)
        ]


class TestNellieBatchHygiene:
    def _setup(self, tmp_path, monkeypatch):
        from bfs2.segmentation import nellie_wrapper, structure_tracking

        src = tmp_path / "preprocessed" / "Raw" / "S0"
        src.mkdir(parents=True)
        (src / "S0_C1_T0001.tif").write_bytes(b"x")
        org = tmp_path / "segmented" / "Raw_nellie_organelle" / "S0"
        br = tmp_path / "segmented" / "Raw_nellie_branch" / "S0"

        def fake(f, organelle_dir, branch_dir, **kw):
            return {
                "organelle": [organelle_dir / f"{f.stem}_nellie_organelle_masks.tif"],
                "branch": [branch_dir / f"{f.stem}_nellie_branch_masks.tif"],
                "features": [],
            }

        tracked: list = []
        monkeypatch.setattr(nellie_wrapper, "run_nellie_segmentation", fake)
        monkeypatch.setattr(
            structure_tracking,
            "track_structure_series",
            lambda paths, out_dir, **kw: tracked.append(paths) or {"tracks": [], "lut": [], "events": []},
        )
        return src, org, br, tracked

    def test_stale_tracks_events_and_nellie_tables_of_the_channel_are_removed(self, tmp_path, monkeypatch):
        """An earlier run's derived files would join onto the new masks with wrong ids."""
        from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

        src, org, br, _ = self._setup(tmp_path, monkeypatch)
        stale = [
            org / "S0_C1_T0001_nellie_organelle_tracks.tif",
            org / "S0_C1_nellie_organelle_track_events.csv",
            org / "S0_C1_T0001_nellie_features_organelles.csv",
            br / "S0_C1_nellie_branch_track_events.csv",
        ]
        stale.append(tmp_path / "tracked" / "Raw_nellie_organelle_tracked" / "S0_C1" / "object_id_to_track_id.csv")
        other_channel = tmp_path / "tracked" / "Raw_nellie_organelle_tracked" / "S0_C2" / "object_id_to_track_id.csv"
        for p in (*stale, other_channel):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("old")

        run_structure_segmentation_batch(src, "nellie", channels=[1], params={}, use_gpu=False)

        assert not any(p.exists() for p in stale)
        assert other_channel.exists(), "only the channels being rerun are cleared"

    def test_tracking_is_skipped_without_voxel_sizes(self, tmp_path, monkeypatch, caplog):
        """The tracker's um thresholds would silently become pixels."""
        from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

        src, _, _, tracked = self._setup(tmp_path, monkeypatch)

        with caplog.at_level("WARNING"):
            run_structure_segmentation_batch(
                src, "nellie", channels=[1], params={"seg_nellie_track": "true"}, use_gpu=False
            )

        assert tracked == []
        assert "voxel_xy_um / voxel_z_um / frame_interval_min not set" in caplog.text

    def test_tracking_is_skipped_without_frame_interval(self, tmp_path, monkeypatch, caplog):
        """The speed limit is in um/min: without the interval it cannot become a distance per frame."""
        from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

        src, _, _, tracked = self._setup(tmp_path, monkeypatch)
        params = {"seg_nellie_track": "true", "voxel_xy_um": "0.16", "voxel_z_um": "0.3"}

        with caplog.at_level("WARNING"):
            run_structure_segmentation_batch(src, "nellie", channels=[1], params=params, use_gpu=False)

        assert tracked == []
        assert "frame_interval_min not set" in caplog.text

    def test_tracking_runs_with_voxel_sizes(self, tmp_path, monkeypatch):
        from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

        src, _, _, tracked = self._setup(tmp_path, monkeypatch)
        params = {"seg_nellie_track": "true", "voxel_xy_um": "0.16", "voxel_z_um": "0.3", "frame_interval_min": "0.07"}

        run_structure_segmentation_batch(src, "nellie", channels=[1], params=params, use_gpu=False)

        assert len(tracked) == 2  # organelle + branch


class TestNellieTrackingFailureCleanup:
    def test_failed_level_loses_only_its_own_tracks(self, tmp_path, monkeypatch):
        """Organelle tracking succeeded; branch tracking failed: only branch outputs are removed."""
        from bfs2.segmentation import nellie_wrapper, structure_tracking
        from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

        src = tmp_path / "preprocessed" / "Raw" / "S0"
        src.mkdir(parents=True)
        (src / "S0_C1_T0001.tif").write_bytes(b"x")

        def fake(f, organelle_dir, branch_dir, **kw):
            return {
                "organelle": [organelle_dir / f"{f.stem}_nellie_organelle_masks.tif"],
                "branch": [branch_dir / f"{f.stem}_nellie_branch_masks.tif"],
                "features": [],
            }

        def fake_track(paths, out_dir, **kw):
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "object_id_to_track_id.csv").write_text("t")
            if "_branch_" in Path(paths[0]).name:
                raise RuntimeError("branch tracking broke")
            return {"tracks": [], "lut": [], "events": []}

        monkeypatch.setattr(nellie_wrapper, "run_nellie_segmentation", fake)
        monkeypatch.setattr(structure_tracking, "track_structure_series", fake_track)
        params = {"seg_nellie_track": "true", "voxel_xy_um": "0.16", "voxel_z_um": "0.3", "frame_interval_min": "0.07"}

        run_structure_segmentation_batch(src, "nellie", channels=[1], params=params, use_gpu=False)

        tracked = tmp_path / "tracked"
        assert (tracked / "Raw_nellie_organelle_tracked" / "S0_C1" / "object_id_to_track_id.csv").exists()
        assert not (tracked / "Raw_nellie_branch_tracked" / "S0_C1" / "object_id_to_track_id.csv").exists()


class TestNellieTrackingRelinksFeatures:
    def test_tracking_after_features_relinks_the_structure_tables(self, tmp_path, monkeypatch):
        """Re-running tracking updates the per-object tables' track_id / lineage_id without re-running features."""
        import pandas as pd

        from bfs2.segmentation import nellie_wrapper
        from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

        src = tmp_path / "preprocessed" / "Raw" / "S0"
        src.mkdir(parents=True)
        for t in (1, 2):
            tifffile.imwrite(src / f"S0_C1_T{t:04d}.tif", np.zeros((1, 4, 16), np.uint16))

        def fake(path, organelle_dir, branch_dir, **kw):
            f = np.zeros((1, 4, 16), np.uint16)
            f[0, 1, 0:10] = 1
            out = {}
            for kind, d in (("organelle", organelle_dir), ("branch", branch_dir)):
                d.mkdir(parents=True, exist_ok=True)
                out[kind] = [d / f"{Path(path).stem}_nellie_{kind}_masks.tif"]
                tifffile.imwrite(out[kind][0], f)
            return {**out, "features": []}

        monkeypatch.setattr(nellie_wrapper, "run_nellie_segmentation", fake)
        table = tmp_path / "features" / "features_structure_nellie_organelle_C1.csv"
        table.parent.mkdir()
        pd.DataFrame({"scene_id": ["S0", "S0"], "timepoint": [1, 2], "object_id": [1, 1], "track_id": [40, 40]}).to_csv(
            table, index=False
        )
        params = {"seg_nellie_track": "true", "voxel_xy_um": "1", "voxel_z_um": "1", "frame_interval_min": "1"}

        run_structure_segmentation_batch(src, "nellie", channels=[1], params=params, use_gpu=False)

        got = pd.read_csv(table)
        assert list(got["track_id"]) == [1, 1] and list(got["lineage_id"]) == [1, 1]


class TestNellieTrackingSceneId:
    @pytest.mark.parametrize(("scene_folder", "expected"), [("S0", "S0"), (None, "default")])
    def test_lut_scene_id_matches_the_feature_rows(self, tmp_path, monkeypatch, scene_folder, expected):
        """Features call a scene-less layout "default"; the LUT must use the same scene_id to join."""
        from bfs2.segmentation import nellie_wrapper, structure_tracking
        from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

        src = tmp_path / "preprocessed" / "Raw"
        if scene_folder:
            src = src / scene_folder
        src.mkdir(parents=True)
        (src / "S0_C1_T0001.tif").write_bytes(b"x")
        seen: list = []

        def fake(f, organelle_dir, branch_dir, **kw):
            return {
                "organelle": [organelle_dir / f"{f.stem}_nellie_organelle_masks.tif"],
                "branch": [branch_dir / f"{f.stem}_nellie_branch_masks.tif"],
                "features": [],
            }

        monkeypatch.setattr(nellie_wrapper, "run_nellie_segmentation", fake)
        monkeypatch.setattr(
            structure_tracking,
            "track_structure_series",
            lambda paths, out_dir, **kw: seen.append(kw["scene_id"]) or {"tracks": [], "lut": [], "events": []},
        )
        params = {"seg_nellie_track": "true", "voxel_xy_um": "0.16", "voxel_z_um": "0.3", "frame_interval_min": "0.07"}

        run_structure_segmentation_batch(src, "nellie", channels=[1], params=params, use_gpu=False)

        assert seen == [expected, expected]


class TestStructureFeaturesEdges:
    def test_no_masks_returns_empty(self, tmp_path):
        from bfs2.features.structure_features import measure_structure_for_scene

        df = measure_structure_for_scene(
            "S0", tmp_path, {"nuclei": tmp_path}, {"nuclei": "*_cp_masks*.tif"}, tmp_path
        ).compartments
        assert df.empty

    def test_nellie_labeled_instances_counted(self, tmp_path):
        import numpy as np

        from bfs2.features.structure_features import measure_structure_for_scene

        Z, Y, X = 3, 12, 12
        nuc = np.zeros((Z, Y, X), np.uint16)
        nuc[1, 1:11, 1:11] = 1  # single nucleus
        tifffile.imwrite(tmp_path / "S0_C0_T0001_cp_masks.tif", nuc)
        # Two labelled structure instances inside the nucleus.
        struct = np.zeros((Z, Y, X), np.uint16)
        struct[1, 2:4, 2:4] = 1
        struct[1, 6:8, 6:8] = 2
        tifffile.imwrite(tmp_path / "S0_C2_T0001_nellie_masks.tif", struct)

        df = measure_structure_for_scene(
            "S0",
            tmp_path,
            {"nuclei": tmp_path},
            {"nuclei": "*_cp_masks*.tif"},
            tmp_path,
            voxel_xy_um=0.1,
            voxel_z_um=0.5,
            measure_intensity=False,
        ).compartments
        r = df[df["object_id"] == 1].iloc[0]
        assert int(r["struct_nellie_C2_n_objects_nuclei"]) == 2
        assert int(r["struct_nellie_C2_vol_voxels_nuclei"]) == 8


def test_predict_prob_confident_background_gives_zero_without_overflow_warning():
    pytest.importorskip("torch")
    import warnings

    from bfs2.segmentation.megaseg_prediction import MegasegPredictor

    predictor = MegasegPredictor.__new__(MegasegPredictor)
    predictor._predict_logits = lambda _v: np.array([-1000.0, 0.0, 1000.0], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        prob = predictor.predict_prob(np.zeros(3))
    assert prob.tolist() == [0.0, 0.5, 1.0]


def test_run_megaseg_segmentation_writes_zstd_uint8_mask(tmp_path):
    pytest.importorskip("torch")
    import tifffile

    from bfs2.segmentation.megaseg_prediction import run_megaseg_segmentation

    src = tmp_path / "S0_C1_T0001.tif"
    tifffile.imwrite(src, np.zeros((3, 8, 8), np.uint16))
    predictor = MagicMock()
    predictor.predict.side_effect = lambda vol, threshold: (np.arange(vol.size).reshape(vol.shape) % 2).astype(bool)

    out = run_megaseg_segmentation(src, tmp_path / "out", "unused", predictor=predictor)["structure"]

    assert out.name == "S0_C1_T0001_megaseg_masks.tif"
    with tifffile.TiffFile(out) as tif:
        assert tif.pages[0].compression == tifffile.COMPRESSION.ZSTD
        assert tif.series[0].dtype == np.uint8
    assert tifffile.imread(out).sum() == 3 * 8 * 8 // 2
