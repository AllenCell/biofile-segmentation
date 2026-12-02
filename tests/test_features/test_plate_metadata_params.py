"""The feat_plate_* params agree at every layer and reach the features stage.

Registry (DEFAULT_PARAMS), BFS2Configuration, FeatureRequest, the adapter and the
api's params dict each carry these keys; a layer that drops one silently runs a
plate without its Metadata_* columns.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from bfs2.adapters.params_adapter import params_to_feature_request
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.parameter_schema import BFS2Configuration
from bfs2.features.batch_processor import _load_plate_metadata_param
from bfs2.types.requests import FeatureRequest

pytestmark = pytest.mark.unit

# CSV key -> FeatureRequest field
PLATE_PARAMS = {
    "feat_plate_metadata_csv": "plate_metadata_csv",
    "feat_plate_annotations": "plate_annotations",
    "feat_plate_annotation_columns": "plate_annotation_columns",
}
_NON_DEFAULT = {
    "feat_plate_metadata_csv": "raw/plate_sites.csv",
    "feat_plate_annotations": "target2_wells.parquet",
    "feat_plate_annotation_columns": "Metadata_JCP2022,Metadata_pert_type",
}


def _adapt(params, root: Path):
    return params_to_feature_request(params, root / "masks", root / "raw", root, ["0"])


def test_plate_params_default_off_and_agree_at_every_layer(tmp_path):
    registry = {r["Parameter"]: r for r in DEFAULT_PARAMS}
    config = BFS2Configuration().features
    fields = FeatureRequest.__dataclass_fields__
    adapted = _adapt({}, tmp_path)
    for key, field_name in PLATE_PARAMS.items():
        assert registry[key]["Value"] == "", key
        assert registry[key]["Stage"] == "features", key
        assert getattr(config, key) == "", key
        assert fields[field_name].default == "", field_name
        assert getattr(adapted, field_name) == "", field_name


def test_fixture_sets_every_plate_param_to_a_non_default_value():
    assert set(_NON_DEFAULT) == set(PLATE_PARAMS)
    assert all(_NON_DEFAULT[k] != "" for k in PLATE_PARAMS)


def test_adapter_and_api_forward_every_plate_param(tmp_path):
    from bfs2.api import run_features

    request = _adapt(_NON_DEFAULT, tmp_path)
    for key, field_name in PLATE_PARAMS.items():
        assert getattr(request, field_name) == _NON_DEFAULT[key]

    (tmp_path / "masks").mkdir()
    (tmp_path / "raw").mkdir()
    request.use_gpu = False
    with patch("bfs2.features.batch_processor.run_feature_extraction_pipeline") as mock_feat:
        mock_feat.return_value = {"num_objects": 0, "num_features": 0, "feature_names": []}
        run_features(request)
    passed = mock_feat.call_args.kwargs["params"]
    for key in PLATE_PARAMS:
        assert passed[key] == _NON_DEFAULT[key], key


def test_annotations_without_site_table_raise_before_measuring():
    with pytest.raises(ValueError, match="feat_plate_metadata_csv is empty"):
        _load_plate_metadata_param({"feat_plate_annotations": "wells.parquet"})


def test_load_plate_metadata_param_off_and_on(tmp_path):
    assert _load_plate_metadata_param({}) is None
    sites = tmp_path / "plate_sites.csv"
    pd.DataFrame({"scene_id": ["p_A01_site1_S0"], "Metadata_Plate": ["p"], "Metadata_Well": ["A1"]}).to_csv(
        sites, index=False
    )
    plate = _load_plate_metadata_param({"feat_plate_metadata_csv": str(sites)})
    assert plate is not None
    assert plate["Metadata_Well"].tolist() == ["A01"]


def test_feature_pipeline_puts_plate_and_annotation_on_every_object(tmp_path):
    """A 2-site synthetic plate through the real features stage (CPU)."""
    np = pytest.importorskip("numpy")
    tifffile = pytest.importorskip("tifffile")
    from bfs2.features.batch_processor import run_feature_extraction_pipeline
    from bfs2.io.cellpainting_plates import scan_site_folder, write_plate_scenes

    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(0)
    for well in ("A01", "A02"):
        for ch in (1, 2):
            image = rng.integers(100, 4000, (32, 32)).astype(np.uint16)
            tifffile.imwrite(images / f"P1_{well}_T0001F001L01A01Z01C{ch:02d}.tif", image)
    sites = scan_site_folder(images, channel_names=["DNA", "ER"], source="s6", batch="b1")
    raw = tmp_path / "preprocessed" / "Raw"
    sites_csv = write_plate_scenes(sites, raw)
    masks = tmp_path / "segmented" / "Raw_masks"
    for scene in sites.scene_ids():
        mask = np.zeros((1, 32, 32), np.uint16)
        mask[0, 2:9, 2:9] = 1
        mask[0, 15:25, 12:22] = 2
        (masks / scene).mkdir(parents=True)
        tifffile.imwrite(masks / scene / f"{scene}_C0_T0001_cp_masks.tif", mask)
    annotations = tmp_path / "wells.csv"
    pd.DataFrame(
        {"Metadata_Plate": ["P1", "P1"], "Metadata_Well": ["A1", "A2"], "Metadata_pert_type": ["trt", "control"]}
    ).to_csv(annotations, index=False)

    result = run_feature_extraction_pipeline(
        masks,
        raw,
        tmp_path / "features",
        channels=["0", "1"],
        use_gpu=False,
        params={
            "basic_metrics": "voxels,int_mean",
            "position_metrics": "centroid",
            "output_format": "parquet",
            "feat_io_workers": 1,
            "feat_compute_workers": 1,
            "feat_plate_metadata_csv": str(sites_csv),
            "feat_plate_annotations": str(annotations),
        },
    )

    out = Path(result["output_path"])
    table = pd.read_parquet(out) if out.suffix == ".parquet" else pd.read_csv(out, dtype=str)
    assert len(table) == 4
    assert table[["Metadata_Source", "Metadata_Batch", "Metadata_Plate"]].drop_duplicates().values.tolist() == [
        ["s6", "b1", "P1"]
    ]
    by_well = table.groupby("Metadata_Well")["Metadata_pert_type"].unique().to_dict()
    assert {w: list(v) for w, v in by_well.items()} == {"A01": ["trt"], "A02": ["control"]}
    assert table["Metadata_Site"].tolist() == ["1"] * 4


def test_check_plate_scenes_fails_before_measuring_a_different_plate():
    from bfs2.features.batch_processor import _check_plate_scenes

    plate = pd.DataFrame({"scene_id": ["p_A01_site1_S0", "p_A01_site2_S0"]})
    _check_plate_scenes(plate, ["p_A01_site1_S0"], "sites.csv")  # a subset is fine
    _check_plate_scenes(plate, ["p_A01_site1_S0", "other_S0"], "sites.csv")  # partial: a warning
    with pytest.raises(ValueError, match="None of the 1 scenes"):
        _check_plate_scenes(plate, ["other_S0"], "sites.csv")
