"""Every feature path measures the mask its compartment names.

A segmentation folder holds one ``<scene>_C<n>_T<t>_cp_masks.tif`` per segmented
compartment. With ``feat_mask_sets`` blank, the features stage measured the nuclei
compartment with the bare ``*_cp_masks*.tif``, which matches both masks: the GPU reader
took the last file (C1, the nuclei) and CellProfiler the first (C0, the cells), so a
validated spheroid run published cell-mask volumes as ``cp_*_nuclei`` columns beside
nuclei-mask ``gpu_*_nuclei`` columns of the same objects.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from bfs2.adapters.params_adapter import params_to_feature_request  # noqa: E402
from bfs2.cli import _feature_compartments  # noqa: E402
from bfs2.config._default_params import DEFAULT_PARAMS  # noqa: E402
from bfs2.config.params_io import deserialize_mask_sets  # noqa: E402
from bfs2.features.batch_processor import _find_mask_for_timepoint  # noqa: E402
from bfs2.features.image_readers import MaskReader  # noqa: E402
from bfs2.types import FeatureRequest  # noqa: E402

SCENE = "plate_S0"
SHAPE = (4, 24, 24)


def _nuclei_mask() -> np.ndarray:
    """Three small nuclei: 18, 32 and 48 voxels."""
    lab = np.zeros(SHAPE, dtype=np.uint16)
    lab[1:3, 2:5, 2:5] = 1
    lab[1:3, 2:6, 10:14] = 2
    lab[0:3, 14:18, 4:8] = 3
    return lab


def _cell_mask() -> np.ndarray:
    """Two large cells, 300 and 360 voxels, numbered from 1 like the nuclei."""
    lab = np.zeros(SHAPE, dtype=np.uint16)
    lab[0:3, 0:10, 0:10] = 1
    lab[0:3, 12:22, 0:12] = 2
    return lab


def _write(path: Path, arr: np.ndarray) -> None:
    tifffile.imwrite(path, arr, photometric="minisblack")


def _voxels(lab: np.ndarray) -> dict[int, int]:
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    return {int(i): int(c) for i, c in zip(ids, counts, strict=True)}


def _project(root: Path, *, with_cell: bool = True) -> tuple[Path, Path, Path]:
    """A project segmented on both compartments: cells on C0, nuclei on C1."""
    variant = root / "segmented" / "Raw_3d_flows"
    raw = root / "preprocessed" / "Raw"
    (variant / SCENE).mkdir(parents=True)
    (raw / SCENE).mkdir(parents=True)
    _write(variant / SCENE / f"{SCENE}_C1_T0001_cp_masks.tif", _nuclei_mask())
    if with_cell:
        _write(variant / SCENE / f"{SCENE}_C0_T0001_cp_masks.tif", _cell_mask())
    rng = np.random.default_rng(3)
    for c in (0, 1):
        _write(raw / SCENE / f"{SCENE}_C{c}_T0001.tif", rng.integers(100, 4000, SHAPE).astype(np.uint16))
    return variant, raw, variant / SCENE


def _csv_params(**overrides: str) -> dict[str, str]:
    """The relevant rows of a project CSV that segmented nuclei (C1) and cells (C0)."""
    params = {
        "nuclei_channel_index": "1",
        "cyto_channel_index": "0",
        "seg_run_nuclei": "True",
        "seg_run_cyto": "True",
        "seg_nuclei_input_source": "Raw (no preprocessing)",
        "feat_mask_sets": "",
        "voxel_xy_um": "1.0",
        "voxel_z_um": "1.0",
        "feature_use_gpu": "False",
        "feat_cp_enabled": "True",
        "cp_enable_sizeshape": "True",
        "cp_use_gpu": "False",
        "feat_basic_metrics": "voxels,int_mean",
        "feat_position_metrics": "centroid",
        "feature_output_format": "csv",
        "feat_output_add_timestamp": "False",
        "feat_io_workers": "1",
        "feat_compute_workers": "1",
        "feat_gpu_device": "0",
    }
    params.update(overrides)
    return params


# --------------------------------------------------------------------------
# One resolver for the GPU and CellProfiler paths
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_gpu_and_cp_lookups_agree_on_a_channel_specific_pattern(tmp_path):
    """Test that the GPU reader and the CP lookup read the same nuclei mask file."""
    _variant, _raw, scene_dir = _project(tmp_path)
    pattern = "*_C1_*_cp_masks*.tif"

    gpu_file = Path(MaskReader(str(scene_dir), pattern)._locate(1))
    cp_file = _find_mask_for_timepoint(scene_dir, pattern, 1)

    assert gpu_file == cp_file == scene_dir / f"{SCENE}_C1_T0001_cp_masks.tif"


@pytest.mark.unit
def test_a_pattern_matching_two_masks_at_one_timepoint_is_refused_on_both_paths(tmp_path):
    """Test that ``*_cp_masks*.tif`` over a nuclei + cell folder raises instead of picking a file.

    It used to resolve to the C1 nuclei mask on the GPU and the C0 cell mask in CP.
    """
    _variant, _raw, scene_dir = _project(tmp_path)

    with pytest.raises(ValueError, match=r"matches 2 files for t=1.*_C1_\*_cp_masks"):
        MaskReader(str(scene_dir), "*_cp_masks*.tif").get(1)
    with pytest.raises(ValueError, match="matches 2 files for t=1"):
        _find_mask_for_timepoint(scene_dir, "*_cp_masks*.tif", 1)


@pytest.mark.unit
def test_cp_lookup_does_not_fall_back_to_another_compartments_mask(tmp_path):
    """Test that a cell pattern with no cell mask finds nothing rather than the nuclei mask."""
    _variant, _raw, scene_dir = _project(tmp_path, with_cell=False)

    assert _find_mask_for_timepoint(scene_dir, "*_C0_*_cp_masks*.tif", 1) is None
    with pytest.raises(FileNotFoundError):
        MaskReader(str(scene_dir), "*_C0_*_cp_masks*.tif").get(1)


@pytest.mark.unit
def test_cp_timepoint_reports_a_compartment_whose_mask_is_missing(tmp_path, capsys):
    """Test that CP names the skipped compartment, timepoint and pattern instead of skipping it silently."""
    from bfs2.features.batch_processor import _process_timepoint_cp_unified
    from bfs2.features.cp_measure_wrapper import CPMeasureConfig

    _variant, _raw, scene_dir = _project(tmp_path, with_cell=False)
    empty_raw = tmp_path / "no_raw"
    empty_raw.mkdir()
    specs = [
        {"masks_dir": scene_dir, "pattern": "*_C1_*_cp_masks*.tif", "label": "nuclei"},
        {"masks_dir": scene_dir, "pattern": "*_C0_*_cp_masks*.tif", "label": "cell"},
    ]

    frames = _process_timepoint_cp_unified(
        1, specs, [{"idx": 1, "name": None}], empty_raw, CPMeasureConfig(), CPMeasureConfig(), SCENE, {}
    )

    assert frames == []
    warnings = [line for line in capsys.readouterr().err.splitlines() if line.startswith("[warn] CP: no ")]
    assert len(warnings) == 1, warnings
    assert "'cell' mask" in warnings[0]
    assert f"scene {SCENE} t=1" in warnings[0]
    assert "'*_C0_*_cp_masks*.tif'" in warnings[0]


@pytest.mark.unit
def test_locate_mask_file_keeps_template_and_untimed_lookups(tmp_path):
    """Test that ``{t}`` templates and untimed masks resolve as format_dir_path resolves them."""
    from bfs2.features.image_utils import locate_mask_file

    _write(tmp_path / "mask_T003.tif", np.zeros((1, 2, 2), np.uint16))
    assert locate_mask_file(str(tmp_path), "mask_T{t:03d}.tif", 3) == str(tmp_path / "mask_T003.tif")
    with pytest.raises(FileNotFoundError):
        locate_mask_file(str(tmp_path), "mask_T{t:03d}.tif", 4)

    untimed = tmp_path / "untimed"
    untimed.mkdir()
    for name in ("a_tracked.tif", "b_tracked.tif"):
        _write(untimed / name, np.zeros((1, 2, 2), np.uint16))
    assert locate_mask_file(str(untimed), "*_tracked.tif", 1) == str(untimed / "b_tracked.tif")


# --------------------------------------------------------------------------
# The default compartments when feat_mask_sets is blank
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_blank_mask_sets_measure_nuclei_only_from_the_nuclei_mask_at_every_layer(tmp_path, monkeypatch):
    """Test that registry, CLI, adapter, FeatureRequest and api agree: nuclei only, nuclei mask.

    The registry ships ``feat_mask_sets`` blank; ``bfs batch`` then passes no compartments;
    the adapter supplies the default; ``run_features`` hands the request's compartments to
    the pipeline unchanged. A FeatureRequest built without the CSV (``bfs features``, the
    REST service) keeps the label-only default, which the resolver refuses on this folder.
    """
    import bfs2.features.batch_processor as bp
    from bfs2.api import run_features

    registry = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}
    assert registry["feat_mask_sets"] == ""
    assert deserialize_mask_sets(registry["feat_mask_sets"]) == []

    variant, raw, scene_dir = _project(tmp_path)
    compartments = _feature_compartments(tmp_path, variant, deserialize_mask_sets(registry["feat_mask_sets"]))
    assert compartments is None

    request = params_to_feature_request(_csv_params(), variant, raw, tmp_path, [], compartments=compartments)
    assert request.compartments == [
        {"dir": "segmented/Raw_3d_flows", "pattern": "*_C1_*_cp_masks*.tif", "label": "nuclei"}
    ]
    assert MaskReader(str(scene_dir), request.compartments[0]["pattern"])._locate(1) == str(
        scene_dir / f"{SCENE}_C1_T0001_cp_masks.tif"
    )

    seen: list[object] = []

    def fake_pipeline(**kwargs):
        seen.append(kwargs["params"]["compartments"])
        return {"num_objects": 0, "num_features": 0, "feature_names": [], "output_path": None}

    monkeypatch.setattr(bp, "run_feature_extraction_pipeline", fake_pipeline)
    run_features(request)
    run_features(FeatureRequest(masks_dir=variant, raw_dir=raw, output_dir=tmp_path))
    assert seen == [request.compartments, ["nuclei"]]
    assert [c["label"] for c in request.compartments] == FeatureRequest(output_dir=tmp_path).compartments == ["nuclei"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "pattern"),
    [
        ({"nuclei_channel_index": "2"}, "*_C2_*_cp_masks*.tif"),
        (
            {"seg_nuclei_input_source": "Label-Free", "lf_nuclei_channel_index": "4", "nuclei_channel_index": "1"},
            "*_C4_*_cp_masks*.tif",
        ),
        ({"nuclei_channel_index": ""}, "*_cp_masks*.tif"),
        # Dual nuclei mode segments the merged channel (C4 here) but names the masks after the primary nuclei
        # channel (segmentation.channel_utils.nuclei_mask_stem), so a `_C4_` pattern would match no mask at all.
        (
            {
                "nuclei_channel_index": "0.0",  # a spreadsheet writes integers as floats
                "nuclei_channel_index_secondary": "1",
                "nuclei_merge_enabled": "True",
                "channel_count": "4",
            },
            "*_C0_*_cp_masks*.tif",
        ),
    ],
)
def test_default_nuclei_pattern_names_the_channel_segmentation_read_nuclei_from(tmp_path, overrides, pattern):
    """Test that the default pattern follows segmentation's nuclei channel, and stays bare without one."""
    from bfs2.adapters.params_adapter import default_feature_compartments

    compartments = default_feature_compartments(_csv_params(**overrides), tmp_path / "segmented" / "V", tmp_path)
    assert compartments == [{"dir": "segmented/V", "pattern": pattern, "label": "nuclei"}]


# --------------------------------------------------------------------------
# End to end: the rows labelled nuclei come from the nuclei mask on both paths
# --------------------------------------------------------------------------


def _run(project: Path, variant: Path, raw: Path, request: FeatureRequest | None = None):
    from bfs2.api import run_features

    if request is None:
        compartments = _feature_compartments(project, variant, [])
        request = params_to_feature_request(
            _csv_params(), variant, raw, project, [], use_gpu_flag=False, compartments=compartments
        )
    return run_features(request)


@pytest.mark.integration
def test_cp_and_gpu_nuclei_rows_both_measure_the_nuclei_mask(tmp_path):
    """Test that a blank-mask-set run measures the 3 nuclei on both paths, not the 2 cells in CP."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("cp_measure")
    variant, raw, _scene_dir = _project(tmp_path)

    result = _run(tmp_path, variant, raw)

    assert result.success, result.error_message
    df = pd.read_csv(result.features_path).set_index("object_id").sort_index()
    nuclei = _voxels(_nuclei_mask())
    assert df.index.tolist() == sorted(nuclei)
    # The _C<n> in a column name is the intensity channel; every one measures the same mask.
    volume_cols = [c for c in df.columns if c.startswith(("gpu_volume_um3_C", "cp_Volume_voxel_C"))]
    assert {c.split("_C")[0] for c in volume_cols} == {"gpu_volume_um3", "cp_Volume_voxel"}
    for col in volume_cols:
        assert df[col].round().to_dict() == {i: float(v) for i, v in nuclei.items()}, col
    assert not [c for c in df.columns if c.endswith("_cell")], "cells are measured only once a cell mask set is set"


@pytest.mark.integration
def test_label_only_nuclei_default_refuses_a_folder_holding_both_masks(tmp_path):
    """Test that a request without the CSV's channel (``bfs features``) fails instead of mixing masks."""
    pytest.importorskip("cp_measure")
    variant, raw, _scene_dir = _project(tmp_path)
    request = FeatureRequest(
        masks_dir=variant,
        raw_dir=raw,
        output_dir=tmp_path,
        use_gpu=False,
        cp_enabled=True,
        cp_enable_sizeshape=True,
        cp_use_gpu=False,
        output_format="csv",
        io_workers=1,
        compute_workers=1,
    )

    result = _run(tmp_path, variant, raw, request)

    assert not result.success
    assert "matches 2 files for t=1" in str(result.error_message)
