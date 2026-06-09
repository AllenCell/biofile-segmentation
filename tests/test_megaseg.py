"""Tests for MegaSeg / structure-segmentation integration (v2).

Covers pure helpers (filename, channel parsing, device resolution), the
structure-feature measurement, and the request/param plumbing. The predictor
itself (CUDA + 200 MB checkpoint) is exercised separately.
"""

from __future__ import annotations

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
        )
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
    req = FeatureRequest(
        masks_dir=str(tmp_path / "m"), raw_dir=str(tmp_path / "r"), output_dir=str(tmp_path / "o")
    )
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
        assert kw["label_level"] == "organelle"
        assert kw["device"] == "auto"
        assert kw["max_chunk_voxels"] == int(1e6)
        assert kw["filter_min_radius_um"] == 0.25
        assert kw["network_max_radius_um"] == 1.0
        assert kw["voxel_xy_um"] is None

    def test_custom_values_and_aliases(self):
        from bfs2.segmentation.structure_segmentation import _nellie_kwargs_from_params

        kw = _nellie_kwargs_from_params(
            {
                "seg_nellie_label_level": "branch",
                "seg_nellie_device": "weird",  # invalid -> auto
                "seg_nellie_low_memory": "true",
                "pixel_size_xy": "0.1",
                "voxel_size_z_um": "0.5",
                "seg_nellie_filter_min_radius_um": "0.3",
            }
        )
        assert kw["label_level"] == "branch"
        assert kw["device"] == "auto"
        assert kw["low_memory"] is True
        assert kw["voxel_xy_um"] == 0.1
        assert kw["voxel_z_um"] == 0.5
        assert kw["filter_min_radius_um"] == 0.3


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

        (tmp_path / "S0_C0_T0001.tif").write_bytes(b"x")
        res = run_structure_segmentation_batch(
            tmp_path, tmp_path / "out", "megaseg", channels=[9], params={}, use_gpu=False
        )
        assert res == {"processed": 0, "failed": 0, "mask_paths": []}

    def test_unknown_method_raises(self, tmp_path):
        from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

        (tmp_path / "S0_C0_T0001.tif").write_bytes(b"x")
        with pytest.raises(ValueError):
            run_structure_segmentation_batch(
                tmp_path, tmp_path / "out", "bogus", channels=[0], params={}, use_gpu=False
            )


class TestStructureFeaturesEdges:
    def test_no_masks_returns_empty(self, tmp_path):
        from bfs2.features.structure_features import measure_structure_for_scene

        df = measure_structure_for_scene(
            "S0", tmp_path, {"nuclei": tmp_path}, {"nuclei": "*_cp_masks*.tif"}, tmp_path
        )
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
        )
        r = df[df["object_id"] == 1].iloc[0]
        assert int(r["struct_nellie_C2_n_objects_nuclei"]) == 2
        assert int(r["struct_nellie_C2_vol_voxels_nuclei"]) == 8
