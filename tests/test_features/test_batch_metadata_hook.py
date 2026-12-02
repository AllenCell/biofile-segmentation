"""The opt-in features-stage hook that writes features/batch_metadata.csv beside the features table.

Off by default (``feat_write_batch_metadata``, decision D14: the network header harvest stays
opt-in until it is timed). The file must never be mistaken for a features table, and a harvest
failure must never fail a stage whose table is already written.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pandas as pd
import pytest

from bfs2 import api
from bfs2.features import batch_processor
from bfs2.features.batch_processor import (
    BATCH_METADATA_CSV,
    _feature_table_scene_ids,
    write_batch_metadata_table,
)
from bfs2.types.requests import FeatureRequest
from bfs2.utils.folder_naming import is_main_features_table

pytestmark = pytest.mark.unit


def _features(root: Path, *, suffix: str = ".csv", scenes=("plate_S1", "plate_S0", "plate_S1")) -> Path:
    features = root / "features"
    features.mkdir(parents=True)
    frame = pd.DataFrame({"scene_id": list(scenes), "object_id": range(len(scenes)), "gpu_int_mean_C0_nuclei": 1.0})
    path = features / f"BROffsetCorrected_Crop_features{suffix}"
    if suffix == ".parquet":
        frame.to_parquet(path)
    else:
        frame.to_csv(path, index=False)
    return path


def test_the_file_name_is_not_a_features_table():
    assert not is_main_features_table(BATCH_METADATA_CSV)
    assert not is_main_features_table(Path("features") / BATCH_METADATA_CSV)


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_scene_ids_of_a_features_table(tmp_path, suffix):
    assert _feature_table_scene_ids(_features(tmp_path, suffix=suffix)) == ["plate_S0", "plate_S1"]


def test_scene_ids_of_an_hdf5_table(tmp_path, monkeypatch):
    """run_features converts an hdf5 table before the hook reads it: a fixed-format table, key "features", read whole."""
    path = tmp_path / "Raw_features.h5"
    seen: dict = {}

    def read_hdf(source, key):
        seen.update(source=source, key=key)
        return frame

    monkeypatch.setattr(batch_processor.pd, "read_hdf", read_hdf)
    frame = pd.DataFrame({"scene_id": ["plate_S1", "plate_S0", None, "plate_S1"], "object_id": range(4)})
    assert _feature_table_scene_ids(path) == ["plate_S0", "plate_S1"]
    assert seen == {"source": batch_processor.win_safe_path(path), "key": "features"}
    frame = pd.DataFrame({"object_id": [1]})
    assert _feature_table_scene_ids(path) == []


def test_scene_ids_of_a_real_hdf5_table(tmp_path):
    pytest.importorskip("tables")
    path = tmp_path / "Raw_features.h5"
    pd.DataFrame({"scene_id": ["plate_S1", "plate_S0"], "object_id": [1, 2]}).to_hdf(path, key="features", mode="w")
    assert _feature_table_scene_ids(path) == ["plate_S0", "plate_S1"]


def test_scene_ids_without_a_scene_column(tmp_path):
    path = tmp_path / "features.csv"
    pd.DataFrame({"object_id": [1]}).to_csv(path, index=False)
    assert _feature_table_scene_ids(path) == []
    parquet = tmp_path / "features.parquet"
    pd.DataFrame({"object_id": [1]}).to_parquet(parquet)
    assert _feature_table_scene_ids(parquet) == []


def test_hook_writes_one_row_per_scene_beside_the_table(tmp_path):
    table = _features(tmp_path / "proj")
    (tmp_path / "proj" / "configs").mkdir()
    (tmp_path / "proj" / "configs" / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\nch0_name,DAPI,io,\nvoxel_xy_um,0.108,io,\n", encoding="utf-8"
    )
    written = write_batch_metadata_table(table)
    assert written == table.parent / BATCH_METADATA_CSV
    assert b"\r\n" not in written.read_bytes()
    frame = pd.read_csv(written, dtype=str)
    assert frame["scene_id"].tolist() == ["plate_S0", "plate_S1"]
    assert frame["Metadata_Project"].unique().tolist() == ["proj"]
    assert frame["Metadata_FeatureChain"].unique().tolist() == ["BROffsetCorrected_Crop"]
    assert frame["Metadata_Ch0_Name"].unique().tolist() == ["DAPI"]
    assert frame["Metadata__source_Ch0_Name"].notna().all()


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_hook_reads_and_writes_through_the_windows_safe_path(tmp_path, monkeypatch, suffix):
    """A path past MAX_PATH opens only in win_safe_path's extended-length form; an alias folder stands in for it."""
    from bfs2.io.batch_metadata import ProjectBatchMetadata, SceneBatchMetadata

    real = _features(tmp_path / "real", suffix=suffix)
    alias = tmp_path / "alias" / "features" / real.name  # unreachable unless routed through win_safe_path
    monkeypatch.setattr(
        batch_processor, "win_safe_path", lambda p: str(p).replace(str(tmp_path / "alias"), str(tmp_path / "real"))
    )

    def harvest(root, scene_ids, **kwargs):
        return ProjectBatchMetadata("proj", Path(root), tuple(SceneBatchMetadata(s) for s in scene_ids))

    monkeypatch.setattr("bfs2.io.batch_metadata.harvest_project_metadata", harvest)
    assert write_batch_metadata_table(alias) == alias.parent / BATCH_METADATA_CSV
    written = pd.read_csv(real.parent / BATCH_METADATA_CSV, dtype=str)
    assert written["scene_id"].tolist() == ["plate_S0", "plate_S1"]


def test_hook_passes_the_project_root_and_timeout_to_the_harvester(tmp_path, monkeypatch):
    table = _features(tmp_path / "proj")
    seen: dict = {}

    def harvest(root, scene_ids, **kwargs):
        seen.update(root=root, scene_ids=scene_ids, **kwargs)
        raise OSError("share unreachable")

    monkeypatch.setattr("bfs2.io.batch_metadata.harvest_project_metadata", harvest)
    write_batch_metadata_table(table, header_timeout_s=2.5)
    assert seen["root"] == tmp_path / "proj"
    assert seen["scene_ids"] == ["plate_S0", "plate_S1"]
    assert seen["features_file"] == table and seen["header_timeout_s"] == 2.5


def test_a_harvest_failure_warns_and_never_fails_the_stage(tmp_path, monkeypatch, caplog):
    table = _features(tmp_path / "proj")

    def harvest(*args, **kwargs):
        raise RuntimeError("share unreachable")

    monkeypatch.setattr("bfs2.io.batch_metadata.harvest_project_metadata", harvest)
    with caplog.at_level(logging.WARNING, logger=batch_processor.__name__):
        assert write_batch_metadata_table(table) is None
    assert "share unreachable" in caplog.text
    assert not (table.parent / BATCH_METADATA_CSV).exists()


def _synthetic_sites(root: Path) -> tuple[Path, Path]:
    """``(masks_dir, raw_dir)`` of two one-plane sites, ``plate_S0`` and ``plate_S1``, with two nuclei each."""
    np = pytest.importorskip("numpy")
    tifffile = pytest.importorskip("tifffile")
    raw = root / "preprocessed" / "Raw"
    masks = root / "segmented" / "Raw_masks"
    rng = np.random.default_rng(0)
    for scene in ("plate_S0", "plate_S1"):
        (raw / scene).mkdir(parents=True)
        (masks / scene).mkdir(parents=True)
        tifffile.imwrite(raw / scene / f"{scene}_C0_T0001.tif", rng.integers(100, 4000, (1, 32, 32)).astype(np.uint16))
        mask = np.zeros((1, 32, 32), np.uint16)
        mask[0, 2:9, 2:9] = 1
        mask[0, 15:25, 12:22] = 2
        tifffile.imwrite(masks / scene / f"{scene}_C0_T0001_cp_masks.tif", mask)
    return masks, raw


def _feature_request(root: Path, masks: Path, raw: Path, **fields) -> FeatureRequest:
    return FeatureRequest(
        masks_dir=masks,
        raw_dir=raw,
        output_dir=root,
        channels=["0"],
        use_gpu=False,
        basic_metrics="voxels,int_mean",
        position_metrics="centroid",
        io_workers=1,
        compute_workers=1,
        **fields,
    )


def test_the_features_stage_writes_it_only_when_asked(tmp_path, monkeypatch):
    """Two synthetic sites through the real features stage (CPU), with the switch off and on."""
    monkeypatch.setattr(api, "_auto_register_features", lambda *args, **kwargs: None)  # no global catalog writes

    def run(root: Path, **fields) -> Path:
        result = api.run_features(_feature_request(root, *_synthetic_sites(root), output_format="csv", **fields))
        assert result.success, result.error_message
        return Path(result.features_path)

    off = run(tmp_path / "off")
    assert not (off.parent / BATCH_METADATA_CSV).exists()
    on = run(tmp_path / "on", write_batch_metadata=True)
    metadata = pd.read_csv(on.parent / BATCH_METADATA_CSV, dtype=str)
    assert sorted(metadata["scene_id"]) == sorted(pd.read_csv(on, dtype=str)["scene_id"].unique())


def _plain_table_pipeline(**kwargs) -> dict:
    """Stands in for the features pipeline: writes a plain ``Raw_features.csv`` (no timestamp) of two sites."""
    out = Path(kwargs["output_dir"]) / "Raw_features.csv"
    pd.DataFrame({"scene_id": ["plate_S0", "plate_S1"], "object_id": [1, 2]}).to_csv(out, index=False)
    return {"num_objects": 2, "num_features": 1, "feature_names": ["object_id"], "output_path": out}


@pytest.mark.parametrize("output_format", ["csv", "parquet"])
def test_a_plain_table_records_the_version_and_hash_of_the_run_that_wrote_it(tmp_path, monkeypatch, output_format):
    """Two plain-table runs (add_timestamp=False): each batch_metadata.csv names its own run's manifest.

    The harvest used to run inside the features pipeline, before the run's manifest existed, so the
    first run recorded no version or hash and the second recorded the first run's.
    """
    monkeypatch.setattr(api, "_auto_register_features", lambda *args, **kwargs: None)
    masks, raw = _synthetic_sites(tmp_path)

    hashes = []
    for batch_size in (100, 200):  # a different request, so a different config hash
        request = _feature_request(
            tmp_path,
            masks,
            raw,
            input_source="Raw",  # names the table Raw_features, so the harvest knows its chain
            output_format=output_format,
            write_batch_metadata=True,
            batch_size=batch_size,
        )
        result = api.run_features(request)
        assert result.success, result.error_message
        assert Path(result.features_path).name == f"Raw_features.{output_format}"
        manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
        metadata = pd.read_csv(tmp_path / "features" / BATCH_METADATA_CSV, dtype=str)
        assert metadata["scene_id"].tolist() == ["plate_S0", "plate_S1"]
        assert set(metadata["Metadata_ConfigHash"]) == {manifest["config_hash"]}
        assert set(metadata["Metadata_BFSVersion"]) == {manifest["bfs2_version"]}
        assert set(metadata["Metadata__source_ConfigHash"]) == {f"provenance:{result.manifest_path.name}"}
        hashes.append(manifest["config_hash"])
    assert hashes[0] != hashes[1]


def test_the_viewer_reads_the_file_until_a_run_rewrites_the_table_without_it(tmp_path, monkeypatch):
    """The Data Viewer joins the file for the table it was written for, never after a run that skipped the hook."""
    from bfs2.analytics import scene_metadata

    monkeypatch.setattr(api, "_auto_register_features", lambda *args, **kwargs: None)
    monkeypatch.setattr(batch_processor, "run_feature_extraction_pipeline", _plain_table_pipeline)
    masks = tmp_path / "segmented" / "Raw_masks"
    raw = tmp_path / "preprocessed" / "Raw"
    masks.mkdir(parents=True)
    raw.mkdir(parents=True)
    harvests: list[dict] = []

    def harvest(root, scene_ids, **kwargs):
        harvests.append(kwargs)
        return pd.DataFrame({"scene_id": list(scene_ids)}).astype("string")

    monkeypatch.setattr(scene_metadata, "harvest_batch_metadata", harvest)
    first = api.run_features(_feature_request(tmp_path, masks, raw, output_format="csv", write_batch_metadata=True))
    table = Path(first.features_path)
    frame = scene_metadata.harvested_metadata(tmp_path, ["plate_S0", "plate_S1"], features_file=table.as_posix())
    assert harvests == [] and frame["scene_id"].tolist() == ["plate_S0", "plate_S1"]  # read, not harvested

    second = api.run_features(_feature_request(tmp_path, masks, raw, output_format="csv"))  # the hook off
    assert Path(second.features_path) == table
    later = (table.parent / BATCH_METADATA_CSV).stat().st_mtime + 2  # its write came after the file's
    os.utime(table, (later, later))
    scene_metadata.harvested_metadata(tmp_path, ["plate_S0", "plate_S1"], features_file=table.as_posix())
    assert len(harvests) == 1


def test_no_harvest_when_the_run_failed_or_wrote_no_manifest(tmp_path, monkeypatch, caplog):
    """A failed run harvests nothing; without this run's manifest a plain table would take another run's."""
    calls: list[Path] = []
    monkeypatch.setattr(api, "_auto_register_features", lambda *args, **kwargs: None)
    monkeypatch.setattr(batch_processor, "write_batch_metadata_table", lambda path, **kwargs: calls.append(path))
    masks = tmp_path / "segmented" / "Raw_masks"
    raw = tmp_path / "preprocessed" / "Raw"
    masks.mkdir(parents=True)
    raw.mkdir(parents=True)

    def failing(**kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(batch_processor, "run_feature_extraction_pipeline", failing)
    result = api.run_features(_feature_request(tmp_path, masks, raw, output_format="csv", write_batch_metadata=True))
    assert not result.success and calls == []

    monkeypatch.setattr(batch_processor, "run_feature_extraction_pipeline", _plain_table_pipeline)
    monkeypatch.setattr(api, "_write_manifest", lambda request, result: None)
    with caplog.at_level(logging.WARNING):
        result = api.run_features(
            _feature_request(tmp_path, masks, raw, output_format="csv", write_batch_metadata=True)
        )
    assert result.success and calls == []
    assert f"{BATCH_METADATA_CSV} was not written" in caplog.text

    monkeypatch.setattr(api, "_write_manifest", lambda request, result: tmp_path / "provenance_feature_x.json")
    result = api.run_features(_feature_request(tmp_path, masks, raw, output_format="csv"))
    assert result.success and calls == []  # off unless asked
    result = api.run_features(_feature_request(tmp_path, masks, raw, output_format="csv", write_batch_metadata=True))
    assert calls == [Path(result.features_path)]
