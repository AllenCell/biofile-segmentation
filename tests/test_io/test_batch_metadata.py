"""Batch metadata harvester: what a BFS project records about each scene, with the source of every value."""

from __future__ import annotations

import csv
import json
import os
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

from bfs2.io import batch_metadata
from bfs2.io.batch_metadata import (
    SOURCE_PREFIX,
    AicsStem,
    apply_overrides,
    harvest_batch_metadata,
    harvest_project_metadata,
    parse_aics_stem,
    parse_scene_label,
    read_overrides,
)
from bfs2.io.czi_channel_metadata import CZIAcquisitionMetadata, CZIChannelMetadata
from bfs2.io.nd2_channel_metadata import ND2AcquisitionMetadata, ND2ChannelMetadata

ND2 = r"\\allen\programs\data\3500008161_20251118_Nikon1_3.15_40.6.nd2"
BR_19 = r"\\allen\aics\BlackReference\Nikon1\br_20251119\br_20251119_Nikon1.nd2"
BR_18 = r"\\allen\aics\BlackReference\Nikon1\br_20251118\br_20251118_Nikon1.nd2"
SCENES = ["3500008161_20251118_Nikon1_3.15_40.6_S0", "3500008161_20251118_Nikon1_3.15_40.6_S1"]
FILELIST_HEADER = ["path", "br_path", "scene_index", "valid", "selected", "scenes", "channels"]


def _write_filelist(root: Path, name: str, rows: list[dict[str, object]], *, age_s: int = 0) -> Path:
    """Write ``paths_csv/<name>``; a larger ``age_s`` makes it older."""
    path = root / "paths_csv" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    header = list(dict.fromkeys([*FILELIST_HEADER, *(k for row in rows for k in row)]))
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow({"valid": "True", "selected": "True", "channels": "0,1,3", **row})
    stamp = time.time_ns() - age_s * 1_000_000_000
    os.utime(path, ns=(stamp, stamp))
    return path


def _laser_rows(source: str = ND2, br_path: str = "") -> list[dict[str, object]]:
    return [
        {"path": source, "br_path": br_path, "scene_index": 0, "scenes": "Scene_0 (X=-31596, Y=12352) [F10]"},
        {"path": source, "br_path": br_path, "scene_index": 1, "scenes": "Scene_1 (X=-28368, Y=13160) [G10]"},
    ]


def _write_manifest(root: Path, name: str, stage: str, started_at: str, params: dict, **fields) -> Path:
    path = root / "performance_reports" / "provenance_run" / "some_scene" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"stage": stage, "success": True, "started_at": started_at, "request_params": params, **fields}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _preprocess_params(input_path: str = ND2, **overrides) -> dict:
    params = {
        "input_path": input_path,
        "black_reference": True,
        "black_reference_mode": "image",
        "black_reference_offset": 100,
        "black_reference_path": BR_19,
        "extra_params": {"ch0_name": "488", "ch1_name": "640"},
    }
    params.update(overrides)
    return params


def _write_params(root: Path, values: dict[str, str]) -> None:
    path = root / "configs" / "processing_parameters.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Parameter", "Value", "Stage", "Description"])
        for key, value in values.items():
            writer.writerow([key, value, "io", ""])


def _harvest(root: Path, scene_ids=SCENES, **kwargs) -> pd.DataFrame:
    kwargs.setdefault("read_headers", False)
    return harvest_batch_metadata(root, scene_ids, **kwargs).set_index("scene_id")


def _source(frame: pd.DataFrame, scene: str, column: str) -> object:
    return frame.loc[scene, SOURCE_PREFIX + column.removeprefix("Metadata_")]


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_parse_aics_stem_laser_scene_reads_plate_date_instrument_and_tag():
    """Test that an AICS scene id yields barcode, ISO date, instrument and the verbatim tail."""
    assert parse_aics_stem("3500008161_20251118_Nikon1_3.15_40.6_S0") == AicsStem(
        plate="3500008161", acquisition_date="2025-11-18", instrument="Nikon1", tag="3.15_40.6"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "stem",
    [
        "20260220_H2B lumenoid_concatenated_4 stacks_5min_tp100-399_S0",  # the lattice stem
        "001_3500008847_20260630_B2_1_S0",  # barcode not at the start
        "1234567890_12345678_Nikon1",  # ten digits then a non-date
        "35000081610_20251118_Nikon1",  # eleven digits
    ],
)
def test_parse_aics_stem_non_aics_stem_returns_none(stem):
    """Test that a stem that is not <barcode>_<date> gives no barcode at all."""
    assert parse_aics_stem(stem) is None


@pytest.mark.unit
def test_parse_aics_stem_instrument_starting_with_a_digit_is_left_in_the_tag():
    """Test that '20X' is not read as an instrument but kept verbatim in the tag."""
    stem = parse_aics_stem("3500008548_20260403_20X_Timelapse-01(15)")
    assert stem == AicsStem(plate="3500008548", acquisition_date="2026-04-03", tag="20X_Timelapse-01(15)")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Scene_0 (X=-28551, Y=-15074) [C10]", ("C10", "X=-28551, Y=-15074")),
        ("Scene_3 (X=12.5, Y=-3) [b9]", ("B09", "X=12.5, Y=-3")),
        ("P15-B9", ("B09", None)),
        ("Scene 0", (None, None)),
        ("", (None, None)),
    ],
)
def test_parse_scene_label_reads_well_and_stage_position(label, expected):
    """Test the ND2 '[C10]' and CZI 'P15-B9' well forms and the stage position."""
    assert parse_scene_label(label) == expected


# ---------------------------------------------------------------------------
# File lists, stem, black reference
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_harvest_laser_project_without_headers_fills_plate_well_instrument_and_date(tmp_path):
    """Test the headers-off harvest of a laser-style project against its file list and stem."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows(br_path=BR_18))

    frame = _harvest(tmp_path)

    assert list(frame["Metadata_Well"]) == ["F10", "G10"]
    assert set(frame["Metadata_Plate"]) == {"3500008161"}
    assert set(frame["Metadata_Instrument"]) == {"Nikon1"}
    assert set(frame["Metadata_AcquisitionDate"]) == {"2025-11-18"}
    assert set(frame["Metadata_SourceTag"]) == {"3.15_40.6"}
    assert set(frame["Metadata_BlackReference"]) == {"br_20251118_Nikon1"}
    assert list(frame["Metadata_SceneIndex"]) == ["0", "1"]
    assert frame.loc[SCENES[0], "Metadata_StageXY"] == "X=-31596, Y=12352"
    assert frame.loc[SCENES[0], "Metadata_SourceFile"] == ND2
    assert _source(frame, SCENES[0], "Metadata_Well") == "filelist:file_list_1.csv:scenes"
    assert _source(frame, SCENES[0], "Metadata_Instrument") == "stem"
    assert _source(frame, SCENES[0], "Metadata_BlackReference") == "filelist:file_list_1.csv"
    assert frame.loc[SCENES[0], "Metadata_Project"] == tmp_path.name
    assert _source(frame, SCENES[0], "Metadata_Project") == "project_dir"


@pytest.mark.unit
def test_harvest_empty_br_path_leaves_black_reference_missing(tmp_path):
    """Test that an empty br_path is not reported as '(none)': it means 'use the global setting'."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows(br_path=""))

    frame = _harvest(tmp_path)

    assert frame["Metadata_BlackReference"].isna().all()
    assert frame[SOURCE_PREFIX + "BlackReference"].isna().all()


@pytest.mark.unit
def test_harvest_preprocess_manifest_black_reference_wins_over_empty_newest_filelist(tmp_path):
    """Test the 3.15% laser project: an empty br_path in the newest list, br_20251119 in the run that ran."""
    _write_filelist(tmp_path, "file_list_old.csv", _laser_rows(br_path=BR_18), age_s=100)
    _write_filelist(tmp_path, "file_list_new.csv", _laser_rows(br_path=""))
    _write_manifest(tmp_path, "provenance_run_a.json", "preprocess", "2026-04-19T07:14:11", _preprocess_params())

    frame = _harvest(tmp_path, features_file=tmp_path / "features" / "BROffsetCorrected_Crop_features.csv")

    assert set(frame["Metadata_BlackReference"]) == {"br_20251119_Nikon1"}
    assert _source(frame, SCENES[0], "Metadata_BlackReference") == "provenance:provenance_run_a.json"


@pytest.mark.unit
def test_harvest_preprocess_manifest_through_a_filelist_input_covers_the_scenes_it_lists(tmp_path):
    """Test that a run whose input is a file list applies to the scenes that list holds, and only those."""
    _write_filelist(tmp_path, "file_list_run.csv", _laser_rows(br_path=""))
    _write_manifest(
        tmp_path,
        "provenance_run_a.json",
        "preprocess",
        "2026-04-19T07:14:11",
        _preprocess_params(input_path=r"F:\elsewhere\paths_csv\file_list_run.csv"),
    )
    _write_manifest(
        tmp_path,
        "provenance_run_b.json",
        "preprocess",
        "2026-04-20T07:14:11",
        _preprocess_params(input_path=r"F:\elsewhere\paths_csv\file_list_deleted.csv", black_reference_path=BR_18),
    )

    frame = _harvest(tmp_path)

    assert set(frame["Metadata_BlackReference"]) == {"br_20251119_Nikon1"}


@pytest.mark.unit
def test_harvest_black_reference_follows_the_feature_chain_mode(tmp_path):
    """Test that a FixedOffset chain takes the offset run and ignores a newer image-mode run."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows(br_path=BR_18))
    _write_manifest(
        tmp_path,
        "provenance_run_offset.json",
        "preprocess",
        "2026-04-19T00:00:00",
        _preprocess_params(black_reference_mode="offset", black_reference_path=None),
    )
    _write_manifest(tmp_path, "provenance_run_image.json", "preprocess", "2026-04-20T00:00:00", _preprocess_params())

    fixed = _harvest(tmp_path, features_file="FixedOffsetCorrected_Crop_features.csv")
    image = _harvest(tmp_path, features_file="BROffsetCorrected_Crop_features.csv")
    raw = _harvest(tmp_path, features_file="Raw_Crop_features.csv")

    assert set(fixed["Metadata_BlackReference"]) == {"offset 100"}
    assert set(image["Metadata_BlackReference"]) == {"br_20251119_Nikon1"}
    assert set(raw["Metadata_BlackReference"]) == {"(none)"}
    assert _source(raw, SCENES[0], "Metadata_BlackReference") == "features_file:Raw_Crop_features.csv"


@pytest.mark.unit
def test_harvest_failed_preprocess_run_is_not_used(tmp_path):
    """Test that a manifest with success=False records nothing about the scene."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows(br_path=BR_18))
    _write_manifest(
        tmp_path, "provenance_run_a.json", "preprocess", "2026-04-20T00:00:00", _preprocess_params(), success=False
    )

    frame = _harvest(tmp_path)

    assert set(frame["Metadata_BlackReference"]) == {"br_20251118_Nikon1"}


@pytest.mark.unit
def test_harvest_matches_each_scene_to_the_newest_filelist_that_holds_it(tmp_path):
    """Test the lattice project: the newest list describes another dataset, an older one holds the scene."""
    _write_filelist(tmp_path, "file_list_scene.csv", _laser_rows(br_path=BR_19), age_s=100)
    _write_filelist(
        tmp_path,
        "file_list_other.csv",
        [{"path": r"\\allen\other\3500008842_LLS_20260626\stitched", "scene_index": 0, "scenes": "Scene_0"}],
    )

    frame = _harvest(tmp_path)

    assert set(frame["Metadata_SourceFile"]) == {ND2}
    assert set(frame["Metadata_BlackReference"]) == {"br_20251119_Nikon1"}
    assert _source(frame, SCENES[0], "Metadata_SourceFile") == "filelist:file_list_scene.csv"


@pytest.mark.unit
def test_harvest_ignores_processing_parameters_pointing_at_another_projects_filelist(tmp_path):
    """Test the 12.6% laser project: params 'raw'/'file_list_csv' name the 25% project's list."""
    project = tmp_path / "Project_12.6"
    other = tmp_path / "Project_25"
    _write_filelist(project, "file_list_1.csv", _laser_rows(br_path=BR_19))
    other_list = _write_filelist(
        other,
        "file_list_25.csv",
        [
            {"path": ND2, "br_path": BR_18, "scene_index": 0, "scenes": "Scene_0 (X=1, Y=2) [B10]"},
            {"path": ND2, "br_path": BR_18, "scene_index": 1, "scenes": "Scene_1 (X=1, Y=2) [B10]"},
        ],
    )
    before = _harvest(project)
    _write_params(project, {"raw": str(other_list), "file_list_csv": str(other_list)})

    after = _harvest(project)

    pd.testing.assert_frame_equal(before, after)
    assert set(after["Metadata_Well"]) == {"F10", "G10"}
    assert set(after["Metadata_BlackReference"]) == {"br_20251119_Nikon1"}


@pytest.mark.unit
def test_harvest_filelist_metadata_cells_win_and_wells_are_normalized(tmp_path):
    """Test that a file list's own Metadata_* cells (FMS lists) beat the stem and the scene label."""
    rows = _laser_rows()
    for row in rows:
        row.update({"Metadata_Plate": "PLATE7", "Metadata_Well": "c3", "Metadata_Batch": "B1"})
    _write_filelist(tmp_path, "file_list_1.csv", rows)

    frame = _harvest(tmp_path)

    assert set(frame["Metadata_Plate"]) == {"PLATE7"}
    assert set(frame["Metadata_Well"]) == {"C03"}
    assert set(frame["Metadata_Batch"]) == {"B1"}
    assert _source(frame, SCENES[0], "Metadata_Batch") == "filelist:file_list_1.csv"


@pytest.mark.unit
def test_harvest_unmatched_scenes_keep_stem_values_and_warn(tmp_path):
    """Test that a scene no file list holds still gets its stem values, and the gap is reported."""
    meta = harvest_project_metadata(tmp_path, SCENES[:1], read_headers=False)

    scene = meta.scenes[0]
    assert scene.plate == "3500008161" and scene.instrument == "Nikon1"
    assert scene.source_file is None and scene.well is None
    assert any("have no row in" in w for w in meta.warnings)


@pytest.mark.unit
def test_harvest_skips_filelist_without_path_and_scene_index(tmp_path):
    """Test that a CSV in paths_csv without the required columns is skipped with a warning."""
    (tmp_path / "paths_csv").mkdir()
    (tmp_path / "paths_csv" / "notes.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    meta = harvest_project_metadata(tmp_path, SCENES, read_headers=False)

    assert any("notes.csv" in w and "skipped" in w for w in meta.warnings)


@pytest.mark.unit
def test_harvest_dataset_id_and_scene_id_cleanup(tmp_path):
    """Test the given dataset id, duplicate and non-string scene ids."""
    frame = harvest_batch_metadata(
        tmp_path, [SCENES[0], SCENES[0], None, float("nan"), "  "], dataset_id="L3.15", read_headers=False
    )

    assert list(frame["scene_id"]) == [SCENES[0]]
    assert frame.loc[0, "Metadata_Project"] == "L3.15"
    assert frame.loc[0, SOURCE_PREFIX + "Project"] == "dataset_id"


# ---------------------------------------------------------------------------
# Manifests, parameters, OME-Zarr
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_harvest_feature_manifest_of_the_chain_supplies_version_hash_and_voxel(tmp_path):
    """Test that the newest feature run of the features' chain wins over params and other chains."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows())
    _write_params(tmp_path, {"voxel_xy_um": "0.2", "voxel_z_um": "1.0"})
    feature_params = {"raw_dir": r"F:\p\preprocessed\BROffsetCorrected_Crop", "voxel_xy_um": 0.1625, "voxel_z_um": 0.5}
    _write_manifest(
        tmp_path, "provenance_run_f.json", "feature", "2026-04-20T00:00:00", feature_params, bfs2_version="2.8.4"
    )
    _write_manifest(
        tmp_path,
        "provenance_run_g.json",
        "feature",
        "2026-04-21T00:00:00",
        {**feature_params, "raw_dir": r"F:\p\preprocessed\Raw_Crop", "voxel_xy_um": 9.0},
        bfs2_version="9.9.9",
        config_hash="other",
    )
    _write_manifest(
        tmp_path, "provenance_run_h.json", "feature", "2026-04-19T00:00:00", feature_params, config_hash="older"
    )

    meta = harvest_project_metadata(
        tmp_path, SCENES, features_file="BROffsetCorrected_Crop_features.csv", read_headers=False
    )
    frame = meta.to_frame().set_index("scene_id")

    assert meta.feature_chain == "BROffsetCorrected_Crop"
    assert meta.bfs_version == "2.8.4"
    assert meta.config_hash is None  # the newest run of the chain recorded none; an older one is not used
    assert set(frame["Metadata_VoxelXY_um"]) == {"0.1625"}
    assert set(frame["Metadata_VoxelZ_um"]) == {"0.5"}
    assert _source(frame, SCENES[0], "Metadata_VoxelXY_um") == "provenance:provenance_run_f.json"
    assert _source(frame, SCENES[0], "Metadata_BFSVersion") == "provenance:provenance_run_f.json"


@pytest.mark.unit
def test_harvest_feature_manifest_is_the_run_that_wrote_the_table(tmp_path):
    """Test two timestamped runs of one chain: each table gets its own run's version, hash and voxel."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows())
    raw_dir = r"F:\p\preprocessed\BROffsetCorrected_Crop"
    for name, started, completed, version, voxel in (
        ("provenance_run_old.json", "2026-04-20T07:14:11.250", "2026-04-20T07:30:00.5", "2.8.4", 0.1625),
        ("provenance_run_new.json", "2026-04-21T09:00:00.75", "2026-04-21T09:20:00", "2.9.0", 0.2),
    ):
        _write_manifest(
            tmp_path,
            name,
            "feature",
            started,
            {"raw_dir": raw_dir, "add_timestamp": True, "voxel_xy_um": voxel},
            completed_at=completed,
            bfs2_version=version,
            config_hash=f"hash-{version}",
        )

    # The table's stamp is whole seconds, taken after the run started (07:14:11.250 -> 07:14:11).
    old = harvest_project_metadata(
        tmp_path, SCENES, features_file="BROffsetCorrected_Crop_features_20260420_071411.csv", read_headers=False
    )
    new = harvest_project_metadata(
        tmp_path, SCENES, features_file="BROffsetCorrected_Crop_features_20260421_090001.parquet", read_headers=False
    )
    orphan = harvest_project_metadata(
        tmp_path, SCENES, features_file="BROffsetCorrected_Crop_features_20260422_120000.csv", read_headers=False
    )
    plain = harvest_project_metadata(
        tmp_path, SCENES, features_file="BROffsetCorrected_Crop_features.csv", read_headers=False
    )

    assert (old.bfs_version, old.config_hash) == ("2.8.4", "hash-2.8.4")
    assert set(old.to_frame()["Metadata_VoxelXY_um"]) == {"0.1625"}
    assert (new.bfs_version, new.config_hash) == ("2.9.0", "hash-2.9.0")
    # No run wrote these: one ran after both, and a plain table comes only from a run without add_timestamp.
    assert (orphan.bfs_version, orphan.config_hash) == (None, None)
    assert (plain.bfs_version, plain.config_hash) == (None, None)
    assert orphan.to_frame()["Metadata_VoxelXY_um"].isna().all()


@pytest.mark.unit
def test_harvest_preprocess_run_of_one_scene_does_not_cover_the_others(tmp_path):
    """Test a newer run of S0 alone: S1 keeps the black reference and channel names of the run that processed it.

    The S0 run had skip-if-exists off, so it rewrote S0's outputs with its own black reference.
    """
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows())
    _write_manifest(tmp_path, "provenance_run_all.json", "preprocess", "2026-04-19T00:00:00", _preprocess_params())
    _write_manifest(
        tmp_path,
        "provenance_run_s0.json",
        "preprocess",
        "2026-04-20T00:00:00",
        _preprocess_params(
            black_reference_path=BR_18,
            scenes=[0],
            extra_params={"ch0_name": "DAPI", "blackref_skip_if_exists": "False"},
        ),
    )

    frame = _harvest(tmp_path, features_file="BROffsetCorrected_Crop_features.csv")

    assert frame.loc[SCENES[0], "Metadata_BlackReference"] == "br_20251118_Nikon1"
    assert _source(frame, SCENES[0], "Metadata_BlackReference") == "provenance:provenance_run_s0.json"
    assert frame.loc[SCENES[1], "Metadata_BlackReference"] == "br_20251119_Nikon1"
    assert _source(frame, SCENES[1], "Metadata_BlackReference") == "provenance:provenance_run_all.json"
    assert frame.loc[SCENES[1], "Metadata_Ch0_Name"] == "488"


def _rerun_with(root: Path, black_reference_path: str, skip: str | None, name: str = "provenance_run_new.json") -> None:
    """A newer run over the scenes of an older br_20251119 run, with ``blackref_skip_if_exists`` = ``skip``."""
    extra = {"ch0_name": "488"} if skip is None else {"ch0_name": "488", "blackref_skip_if_exists": skip}
    params = _preprocess_params(black_reference_path=black_reference_path, extra_params=extra)
    _write_manifest(root, name, "preprocess", "2026-04-20T00:00:00", params)


@pytest.mark.unit
@pytest.mark.parametrize("skip", [None, "True"], ids=["default", "on"])
def test_harvest_rerun_that_may_have_kept_the_older_outputs_leaves_a_differing_black_reference_unknown(
    tmp_path, caplog, skip
):
    """Test a rerun with another reference and skip-if-exists on: the scenes' outputs may still be the older run's."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows())
    _write_manifest(tmp_path, "provenance_run_old.json", "preprocess", "2026-04-19T00:00:00", _preprocess_params())
    _rerun_with(tmp_path, BR_18, skip)

    with caplog.at_level("WARNING", logger="bfs2.io.batch_metadata"):
        frame = _harvest(tmp_path, features_file="BROffsetCorrected_Crop_features.csv")

    assert frame["Metadata_BlackReference"].isna().all()
    assert _source(frame, SCENES[0], "Metadata_BlackReference") == (
        "conflict:provenance:provenance_run_new.json,provenance:provenance_run_old.json"
    )
    assert "blackref_skip_if_exists" in caplog.text and "2 of 2 scenes" in caplog.text


@pytest.mark.unit
def test_harvest_rerun_that_rewrote_the_outputs_takes_its_own_black_reference(tmp_path):
    """Test a rerun with skip-if-exists off: it subtracted its own reference from every scene it covered."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows())
    _write_manifest(tmp_path, "provenance_run_old.json", "preprocess", "2026-04-19T00:00:00", _preprocess_params())
    _rerun_with(tmp_path, BR_18, "False")

    frame = _harvest(tmp_path, features_file="BROffsetCorrected_Crop_features.csv")

    assert set(frame["Metadata_BlackReference"]) == {"br_20251118_Nikon1"}
    assert _source(frame, SCENES[0], "Metadata_BlackReference") == "provenance:provenance_run_new.json"


@pytest.mark.unit
def test_harvest_rerun_with_the_same_black_reference_is_credited_whether_or_not_it_skipped(tmp_path):
    """Test runs that agree: which one wrote the outputs does not matter, the newest is named."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows())
    _write_manifest(tmp_path, "provenance_run_old.json", "preprocess", "2026-04-19T00:00:00", _preprocess_params())
    _rerun_with(tmp_path, BR_19, None)

    frame = _harvest(tmp_path, features_file="BROffsetCorrected_Crop_features.csv")

    assert set(frame["Metadata_BlackReference"]) == {"br_20251119_Nikon1"}
    assert _source(frame, SCENES[0], "Metadata_BlackReference") == "provenance:provenance_run_new.json"


@pytest.mark.unit
def test_harvest_runs_older_than_the_last_rewrite_do_not_make_the_black_reference_unknown(tmp_path):
    """Test that a run with skip-if-exists off overwrote whatever the runs before it wrote."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows())
    oldest = _preprocess_params(black_reference_path=BR_18)
    _write_manifest(tmp_path, "provenance_run_oldest.json", "preprocess", "2026-04-18T00:00:00", oldest)
    rewrite = _preprocess_params(extra_params={"blackref_skip_if_exists": "false"})
    _write_manifest(tmp_path, "provenance_run_old.json", "preprocess", "2026-04-19T00:00:00", rewrite)
    _rerun_with(tmp_path, BR_19, "True")

    frame = _harvest(tmp_path, features_file="BROffsetCorrected_Crop_features.csv")

    assert set(frame["Metadata_BlackReference"]) == {"br_20251119_Nikon1"}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("old_br", "new_br", "expected"),
    [
        # One file name in two folders: two different images, though both read as "dark".
        (r"\\allen\aics\BlackReference\day1\dark.nd2", r"\\allen\aics\BlackReference\day2\dark.nd2", None),
        ("/data/day1/dark.nd2", "/data/day2/dark.nd2", None),
        # One file, spelled two ways: the runs agree.
        (BR_19, "//ALLEN/aics/BlackReference/Nikon1/./br_20251119/br_20251119_Nikon1.nd2", "br_20251119_Nikon1"),
        ("/data/day1/dark.nd2", "/data/day2/../day1/dark.nd2", "dark"),
    ],
    ids=["unc_same_name", "posix_same_name", "unc_spelling", "posix_spelling"],
)
def test_harvest_rerun_compares_black_references_by_path_not_by_name(tmp_path, old_br, new_br, expected):
    """Test that a skip-if-exists rerun conflicts with an older run whose reference is another file of the same name."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows())
    old = _preprocess_params(black_reference_path=old_br)
    _write_manifest(tmp_path, "provenance_run_old.json", "preprocess", "2026-04-19T00:00:00", old)
    _rerun_with(tmp_path, new_br, "True")

    frame = _harvest(tmp_path, features_file="BROffsetCorrected_Crop_features.csv")

    if expected is None:
        assert frame["Metadata_BlackReference"].isna().all()
        assert _source(frame, SCENES[0], "Metadata_BlackReference") == (
            "conflict:provenance:provenance_run_new.json,provenance:provenance_run_old.json"
        )
    else:
        assert set(frame["Metadata_BlackReference"]) == {expected}
        assert _source(frame, SCENES[0], "Metadata_BlackReference") == "provenance:provenance_run_new.json"


@pytest.mark.unit
def test_harvest_unknown_black_reference_never_falls_back_to_the_filelist_and_an_explicit_cell_wins(tmp_path):
    """Test that conflicting runs do not let a file list's br_path, or the conflict, replace an explicit cell."""
    rows = _laser_rows(br_path="")
    rows[0]["Metadata_BlackReference"] = "br_stated"
    _write_filelist(tmp_path, "file_list_1.csv", rows)
    _write_manifest(tmp_path, "provenance_run_old.json", "preprocess", "2026-04-19T00:00:00", _preprocess_params())
    _rerun_with(tmp_path, BR_18, None)

    frame = _harvest(tmp_path, features_file="BROffsetCorrected_Crop_features.csv")

    assert frame.loc[SCENES[0], "Metadata_BlackReference"] == "br_stated"
    assert _source(frame, SCENES[0], "Metadata_BlackReference") == "filelist:file_list_1.csv"
    assert pd.isna(frame.loc[SCENES[1], "Metadata_BlackReference"])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("params", "kept"),
    [
        ({}, True),  # preprocessing's default
        ({"extra_params": None}, True),
        ({"extra_params": {"ch0_name": "488"}}, True),
        ({"extra_params": {"blackref_skip_if_exists": "True"}}, True),
        ({"extra_params": {"blackref_skip_if_exists": "yes"}}, True),
        ({"extra_params": {"blackref_skip_if_exists": True}}, True),
        ({"extra_params": {"blackref_skip_if_exists": "False"}}, False),
        ({"extra_params": {"blackref_skip_if_exists": "0"}}, False),
        ({"extra_params": {"blackref_skip_if_exists": False}}, False),
    ],
)
def test_may_have_kept_outputs_reads_blackref_skip_if_exists_as_preprocessing_does(params, kept):
    assert batch_metadata._may_have_kept_outputs(params) is kept


@pytest.mark.unit
def test_subtracted_names_an_offset_a_row_br_path_or_the_runs_path():
    rows = {"list.csv": {"br_path": BR_18}}
    image = {"input_path": r"F:\p\paths_csv\list.csv", "black_reference_path": BR_19}
    assert batch_metadata._subtracted("r.json", {"black_reference_offset": 100}, "offset", rows) == (
        "offset 100",
        "provenance:r.json",
        "offset 100",
    )
    assert batch_metadata._subtracted("r.json", {}, "offset", rows) is None
    assert batch_metadata._subtracted("r.json", image, "image", rows) == (
        "br_20251118_Nikon1",
        "provenance:r.json+filelist:list.csv",
        "//allen/aics/blackreference/nikon1/br_20251118/br_20251118_nikon1.nd2",
    )
    assert batch_metadata._subtracted("r.json", image, "image", {}) == (
        "br_20251119_Nikon1",
        "provenance:r.json",
        "//allen/aics/blackreference/nikon1/br_20251119/br_20251119_nikon1.nd2",
    )
    assert batch_metadata._subtracted("r.json", {"black_reference_path": " "}, "image", {}) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "identity"),
    [
        (r" \\allen\aics\BR\day1\.\Dark.nd2 ", "//allen/aics/br/day1/dark.nd2"),  # UNC: case-insensitive
        (r"C:\BR\day2\..\day1\Dark.nd2", "c:/br/day1/dark.nd2"),  # drive letter: case-insensitive
        ("/data/BR/day1//Dark.nd2", "/data/BR/day1/Dark.nd2"),  # POSIX: case kept
        ("s3://bucket/BR/Dark.nd2", "s3://bucket/BR/Dark.nd2"),  # a URL is compared as written
    ],
)
def test_reference_identity_normalizes_the_spelling_of_a_path_only(path, identity):
    assert batch_metadata._reference_identity(path) == identity


@pytest.mark.unit
def test_fields_unknown_records_a_reason_only_for_a_column_without_a_value():
    fields = batch_metadata._Fields()
    fields.offer("Metadata_Well", "B10", "filelist:a.csv")
    fields.unknown("Metadata_Well", "conflict:x")
    fields.unknown("Metadata_BlackReference", "conflict:a,b")
    fields.unknown("Metadata_BlackReference", "conflict:c")
    assert fields.values == {"Metadata_Well": "B10"}
    assert fields.sources == {"Metadata_Well": "filelist:a.csv", "Metadata_BlackReference": "conflict:a,b"}


@pytest.mark.unit
def test_harvest_filelist_run_covers_only_the_rows_it_recorded_processing(tmp_path):
    """Test two runs over one list with different rows selected: each scene keeps the run that processed it."""
    _write_filelist(tmp_path, "file_list_run.csv", _laser_rows())
    list_path = r"F:\elsewhere\paths_csv\file_list_run.csv"
    _write_manifest(
        tmp_path,
        "provenance_run_s0.json",
        "preprocess",
        "2026-04-19T00:00:00",
        _preprocess_params(input_path=list_path),
        summary_metrics={"selected_scene_keys": [SCENES[0]]},
    )
    _write_manifest(
        tmp_path,
        "provenance_run_s1.json",
        "preprocess",
        "2026-04-20T00:00:00",
        _preprocess_params(input_path=list_path, black_reference_path=BR_18, extra_params={"ch0_name": "DAPI"}),
        summary_metrics={"selected_scene_keys": [SCENES[1]]},
    )

    frame = _harvest(tmp_path, features_file="BROffsetCorrected_Crop_features.csv")

    assert frame.loc[SCENES[0], "Metadata_BlackReference"] == "br_20251119_Nikon1"
    assert _source(frame, SCENES[0], "Metadata_BlackReference") == "provenance:provenance_run_s0.json"
    assert frame.loc[SCENES[0], "Metadata_Ch0_Name"] == "488"
    assert frame.loc[SCENES[1], "Metadata_BlackReference"] == "br_20251118_Nikon1"
    assert frame.loc[SCENES[1], "Metadata_Ch0_Name"] == "DAPI"


@pytest.mark.unit
def test_preprocess_filelist_runs_record_their_selected_rows_for_the_harvest(tmp_path):
    """Test the preprocessing stage itself: two list runs, each with other rows selected and its own black reference."""
    from unittest.mock import patch

    from bfs2.api import run_preprocessing
    from bfs2.types.requests import PreprocessRequest

    def run(selected: tuple[str, str], br_name: str, input_path: Path | None = None) -> dict:
        rows = [{**row, "selected": flag} for row, flag in zip(_laser_rows(), selected, strict=True)]
        listed = _write_filelist(tmp_path, "file_list_run.csv", rows)
        request = PreprocessRequest(
            input_path=input_path or listed,
            output_dir=tmp_path,
            black_reference=True,
            black_reference_mode="image",
            black_reference_path=tmp_path / f"{br_name}.nd2",
        )
        stub = {"success": True, "output_dir": tmp_path / "preprocessed", "stages_run": ["black_reference"]}
        with patch("bfs2.preprocessing.orchestrator.run_preprocessing_pipeline", return_value=stub):
            result = run_preprocessing(request)
        assert result.success, result.error_message
        return json.loads(result.manifest_path.read_text(encoding="utf-8"))["summary_metrics"]

    assert run(("True", "False"), "br_20251119_Nikon1")["selected_scene_keys"] == [SCENES[0]]
    assert run(("FALSE", "TRUE"), "br_20251118_Nikon1")["selected_scene_keys"] == [SCENES[1]]

    frame = _harvest(tmp_path, features_file="BROffsetCorrected_Crop_features.csv")

    assert frame.loc[SCENES[0], "Metadata_BlackReference"] == "br_20251119_Nikon1"
    assert frame.loc[SCENES[1], "Metadata_BlackReference"] == "br_20251118_Nikon1"

    # A list without a selected column runs every row and records none; so does a direct input.
    unselectable = tmp_path / "list_without_selected.csv"
    pd.DataFrame({"path": [ND2], "scene_index": [0]}).to_csv(unselectable, index=False)
    assert "selected_scene_keys" not in run(("True", "True"), "br", input_path=unselectable)
    source = tmp_path / "plate.nd2"
    source.write_bytes(b"")
    assert "selected_scene_keys" not in run(("True", "True"), "br", input_path=source)


@pytest.mark.unit
def test_harvest_filelist_run_records_the_rows_br_path_it_subtracted(tmp_path):
    """Test that a list row's br_path beats the run's black_reference_path, as preprocessing applies it."""
    rows = _laser_rows(br_path=BR_18)
    rows[1]["br_path"] = ""
    _write_filelist(tmp_path, "file_list_run.csv", rows)
    _write_manifest(
        tmp_path,
        "provenance_run_a.json",
        "preprocess",
        "2026-04-19T07:14:11",
        _preprocess_params(input_path=r"F:\elsewhere\paths_csv\file_list_run.csv"),
    )

    frame = _harvest(tmp_path, features_file="BROffsetCorrected_Crop_features.csv")

    assert frame.loc[SCENES[0], "Metadata_BlackReference"] == "br_20251118_Nikon1"
    assert (
        _source(frame, SCENES[0], "Metadata_BlackReference")
        == "provenance:provenance_run_a.json+filelist:file_list_run.csv"
    )
    # An empty br_path means the run's global setting.
    assert frame.loc[SCENES[1], "Metadata_BlackReference"] == "br_20251119_Nikon1"
    assert _source(frame, SCENES[1], "Metadata_BlackReference") == "provenance:provenance_run_a.json"


@pytest.mark.unit
def test_harvest_voxel_falls_back_to_processing_parameters(tmp_path):
    """Test params voxel sizes when no feature run is known, and a blank row stays missing."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows())
    _write_params(tmp_path, {"voxel_xy_um": "0.1625", "voxel_z_um": ""})

    frame = _harvest(tmp_path)

    assert set(frame["Metadata_VoxelXY_um"]) == {"0.1625"}
    assert frame["Metadata_VoxelZ_um"].isna().all()
    assert _source(frame, SCENES[0], "Metadata_VoxelXY_um") == "processing_parameters"


@pytest.mark.unit
def test_harvest_channel_names_come_from_a_single_source(tmp_path):
    """Test the reused lattice project: the run names 2 channels, stale params name 4; only the run's are kept."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows())
    _write_params(tmp_path, {"ch0_name": "640", "ch1_name": "488", "ch2_name": "Cam1 left", "ch3_name": "Cam2 back"})
    _write_manifest(
        tmp_path,
        "provenance_run_a.json",
        "preprocess",
        "2026-05-22T00:00:00",
        _preprocess_params(extra_params={"ch0_name": "LLS1_TL", "ch1_name": "LLS2_EGFP"}),
    )

    frame = _harvest(tmp_path)

    assert frame.loc[SCENES[0], "Metadata_Ch0_Name"] == "LLS1_TL"
    assert frame.loc[SCENES[0], "Metadata_Ch1_Name"] == "LLS2_EGFP"
    assert "Metadata_Ch2_Name" not in frame.columns
    assert _source(frame, SCENES[0], "Metadata_Ch0_Name") == "provenance:provenance_run_a.json"


@pytest.mark.unit
def test_harvest_channel_names_fall_back_to_processing_parameters(tmp_path):
    """Test params ch<i>_name when no header or covering run names any channel."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows())
    _write_params(tmp_path, {"ch0_name": "488", "ch1_name": "640", "ch2_name": ""})

    frame = _harvest(tmp_path)

    assert frame.loc[SCENES[0], "Metadata_Ch1_Name"] == "640"
    assert "Metadata_Ch2_Name" not in frame.columns
    assert _source(frame, SCENES[0], "Metadata_Ch0_Name") == "processing_parameters"


def _write_zarr(root: Path, chain: str, scene: str, *, v3: bool = True) -> None:
    store = root / "ZarrOut" / "preprocessed" / chain / f"{scene}.zarr"
    store.mkdir(parents=True)
    ome = {
        "multiscales": [
            {
                "axes": [
                    {"name": "t", "unit": "second"},
                    {"name": "c"},
                    {"name": "z", "unit": "micrometer"},
                    {"name": "y", "unit": "micrometer"},
                    {"name": "x", "unit": "micrometer"},
                ],
                "datasets": [{"coordinateTransformations": [{"type": "scale", "scale": [1, 1, 0.5, 0.145, 0.145]}]}],
            }
        ],
        "omero": {"channels": [{"label": f"{chain}_EGFP", "index": 1, "excitation_wavelength": 488.0}]},
        "bfs": {"instrument": "Lattice Lightsheet 7", "acquisition_date": "2026-02-20T10:11:12.1234567+01:00"},
    }
    if v3:
        (store / "zarr.json").write_text(json.dumps({"attributes": {"ome": ome}}), encoding="utf-8")
    else:
        (store / ".zattrs").write_text(json.dumps(ome), encoding="utf-8")


@pytest.mark.unit
@pytest.mark.parametrize("v3", [True, False])
def test_harvest_omezarr_provenance_fills_instrument_date_channel_and_voxel(tmp_path, v3):
    """Test that OME-Zarr bfs/omero/multiscales fill what headers would, ahead of the stem."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows())
    _write_zarr(tmp_path, "BROffsetCorrected_Crop", SCENES[0], v3=v3)

    frame = _harvest(tmp_path, features_file="BROffsetCorrected_Crop_features.csv")

    tag = f"omezarr:BROffsetCorrected_Crop/{SCENES[0]}.zarr"
    assert frame.loc[SCENES[0], "Metadata_Instrument"] == "Lattice Lightsheet 7"
    assert frame.loc[SCENES[0], "Metadata_AcquisitionDate"] == "2026-02-20"
    assert frame.loc[SCENES[0], "Metadata_Ch1_ExcitationNm"] == "488"
    assert pd.isna(frame.loc[SCENES[0], "Metadata_Ch1_Name"])  # layer-prefixed labels are not names
    assert frame.loc[SCENES[0], "Metadata_VoxelXY_um"] == "0.145"
    assert frame.loc[SCENES[0], "Metadata_VoxelZ_um"] == "0.5"
    assert _source(frame, SCENES[0], "Metadata_Instrument") == tag
    assert frame.loc[SCENES[1], "Metadata_Instrument"] == "Nikon1"  # no store: the stem


# ---------------------------------------------------------------------------
# Source headers
# ---------------------------------------------------------------------------


def _fake_nd2(calls: list[str]):
    def extract(path: str) -> ND2AcquisitionMetadata:
        calls.append(path)
        return ND2AcquisitionMetadata(
            objective="Plan Apo 40x WI",
            instrument="Ti2-E",
            acquisition_date="2025-11-18T14:02:11",
            channels=[
                ND2ChannelMetadata(index=0, label="488", excitation_wavelength=488.0, exposure_time_ms=50.0),
                ND2ChannelMetadata(index=1, label="C1", laser_power=40.6),
            ],
        )

    return extract


@pytest.fixture
def local_nd2(tmp_path):
    source = tmp_path / "src" / "3500008161_20251118_Nikon1_3.15_40.6.nd2"
    source.parent.mkdir()
    source.write_bytes(b"nd2")
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows(source=str(source)))
    return source


@pytest.mark.unit
def test_harvest_header_wins_over_stem_and_is_read_once_per_file(tmp_path, local_nd2, monkeypatch):
    """Test header instrument/objective/date/channels, the C<i> placeholder dropped, one read for two scenes."""
    calls: list[str] = []
    monkeypatch.setattr(batch_metadata, "extract_nd2_metadata", _fake_nd2(calls))

    frame = _harvest(tmp_path, read_headers=True)

    assert calls == [str(local_nd2)]
    assert set(frame["Metadata_Instrument"]) == {"Ti2-E"}
    assert set(frame["Metadata_Objective"]) == {"Plan Apo 40x WI"}
    assert set(frame["Metadata_AcquisitionDate"]) == {"2025-11-18"}
    assert frame.loc[SCENES[0], "Metadata_Ch0_Name"] == "488"
    assert frame.loc[SCENES[0], "Metadata_Ch0_ExposureMs"] == "50"
    assert pd.isna(frame.loc[SCENES[0], "Metadata_Ch1_Name"])
    assert frame.loc[SCENES[0], "Metadata_Ch1_LaserPower"] == "40.6"
    assert _source(frame, SCENES[0], "Metadata_Instrument") == f"header:{local_nd2.name}"
    assert set(frame["Metadata_Plate"]) == {"3500008161"}  # headers carry no plate: still the stem


@pytest.mark.unit
def test_harvest_header_timeout_falls_back_and_warns(tmp_path, local_nd2, monkeypatch):
    """Test that a hung header read is abandoned after the timeout and the stem is used."""
    release = threading.Event()

    def hang(path: str):
        release.wait(30)
        return ND2AcquisitionMetadata(instrument="late")

    monkeypatch.setattr(batch_metadata, "extract_nd2_metadata", hang)
    try:
        started = time.perf_counter()
        meta = harvest_project_metadata(tmp_path, SCENES, read_headers=True, header_timeout_s=0.2)
        elapsed = time.perf_counter() - started
    finally:
        release.set()

    # Far below the 30 s hang (waiting for it is the bug), far above the 0.2 s timeout so a
    # loaded CI worker cannot trip it.
    assert elapsed < 10
    assert {s.instrument for s in meta.scenes} == {"Nikon1"}
    assert sum("timed out after 0.2 s" in w for w in meta.warnings) == 1


@pytest.mark.unit
def test_harvest_header_exception_and_missing_file_fall_back_and_warn(tmp_path, local_nd2, monkeypatch):
    """Test that an extractor error and an unreachable source both degrade to the stem."""

    def boom(path: str):
        raise RuntimeError("corrupt header")

    monkeypatch.setattr(batch_metadata, "extract_nd2_metadata", boom)
    meta = harvest_project_metadata(tmp_path, SCENES, read_headers=True)
    assert {s.instrument for s in meta.scenes} == {"Nikon1"}
    assert any("RuntimeError: corrupt header" in w for w in meta.warnings)

    local_nd2.unlink()
    meta = harvest_project_metadata(tmp_path, SCENES, read_headers=True)
    assert any("FileNotFoundError" in w for w in meta.warnings)


@pytest.mark.unit
def test_harvest_header_cache_hits_until_the_source_changes(tmp_path, local_nd2, monkeypatch):
    """Test that a cached header is reused for the same size+mtime and re-read when the mtime changes."""
    calls: list[str] = []
    monkeypatch.setattr(batch_metadata, "extract_nd2_metadata", _fake_nd2(calls))
    cache = tmp_path / "cache" / "headers.json"

    first = _harvest(tmp_path, read_headers=True, header_cache=cache)
    second = _harvest(tmp_path, read_headers=True, header_cache=cache)
    stamp = local_nd2.stat().st_mtime_ns + 5_000_000_000
    os.utime(local_nd2, ns=(stamp, stamp))
    _harvest(tmp_path, read_headers=True, header_cache=cache)

    assert len(calls) == 2
    pd.testing.assert_frame_equal(first, second)
    assert json.loads(cache.read_text(encoding="utf-8"))["version"] == 1


@pytest.mark.unit
def test_harvest_empty_header_is_not_cached(tmp_path, local_nd2, monkeypatch):
    """Test that a header that parsed to nothing (e.g. reader library missing) is read again next time."""
    calls: list[str] = []

    def empty(path: str) -> ND2AcquisitionMetadata:
        calls.append(path)
        return ND2AcquisitionMetadata()

    monkeypatch.setattr(batch_metadata, "extract_nd2_metadata", empty)
    cache = tmp_path / "headers.json"

    meta = harvest_project_metadata(tmp_path, SCENES, read_headers=True, header_cache=cache)
    harvest_project_metadata(tmp_path, SCENES, read_headers=True, header_cache=cache)

    assert len(calls) == 2
    assert not cache.exists()
    assert any("records no instrument" in w for w in meta.warnings)


@pytest.mark.unit
def test_harvest_reads_czi_headers_and_never_remote_or_tiff_sources(tmp_path, monkeypatch):
    """Test the CZI extractor, an ISO timestamp cut to its date, and no header read for URL/TIFF sources."""
    czi = tmp_path / "src" / "20260220_H2B lumenoid_tp100-399.czi"
    czi.parent.mkdir()
    czi.write_bytes(b"czi")
    _write_filelist(
        tmp_path,
        "file_list_1.csv",
        [
            {"path": str(czi), "scene_index": 0, "scenes": "Scene 0"},
            {"path": "s3://bucket/3500008161_20251118_Nikon1_x.nd2", "scene_index": 0},
            {"path": str(tmp_path / "stitched_tiffs"), "scene_index": 0},
        ],
    )
    calls: list[str] = []

    def fake_czi(path: str) -> CZIAcquisitionMetadata:
        calls.append(path)
        return CZIAcquisitionMetadata(
            instrument="Lattice Lightsheet",
            objective="Objective Observation 44.83x NA 1 Water",
            acquisition_date="2026-02-21T08:15:00.1234567+01:00",
            channels=[CZIChannelMetadata(index=1, label="LLS2_EGFP", emission_wavelength=525.0)],
        )

    # _read_header turns any extractor exception into a warning, so the stub records each call
    # and the test asserts the list: raising alone would be swallowed.
    forbidden: list[str] = []

    def fail(path: str):
        forbidden.append(path)
        raise AssertionError(f"read a header that must not be read: {path}")

    monkeypatch.setattr(batch_metadata, "extract_czi_metadata", fake_czi)
    monkeypatch.setattr(batch_metadata, "extract_nd2_metadata", fail)
    lattice = "20260220_H2B lumenoid_tp100-399_S0"
    remote = "3500008161_20251118_Nikon1_x_S0"

    frame = _harvest(tmp_path, [lattice, remote, "stitched_tiffs_S0"], read_headers=True)

    assert calls == [str(czi)]
    assert forbidden == []
    assert frame.loc[lattice, "Metadata_Instrument"] == "Lattice Lightsheet"
    assert frame.loc[lattice, "Metadata_AcquisitionDate"] == "2026-02-21"
    assert frame.loc[lattice, "Metadata_Ch1_Name"] == "LLS2_EGFP"
    assert frame.loc[lattice, "Metadata_Ch1_EmissionNm"] == "525"
    assert pd.isna(frame.loc[lattice, "Metadata_Plate"])
    assert frame.loc[remote, "Metadata_Instrument"] == "Nikon1"


@pytest.mark.unit
def test_harvest_headers_off_never_calls_an_extractor(tmp_path, local_nd2, monkeypatch):
    """Test read_headers=False."""

    forbidden: list[str] = []

    def fail(path: str):
        forbidden.append(path)
        raise AssertionError("header read with read_headers=False")

    monkeypatch.setattr(batch_metadata, "extract_nd2_metadata", fail)

    frame = _harvest(tmp_path, read_headers=False)

    assert forbidden == []
    assert set(frame["Metadata_Instrument"]) == {"Nikon1"}


# ---------------------------------------------------------------------------
# Frame shape and overrides
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_to_frame_is_text_with_fixed_columns_and_missing_as_na(tmp_path):
    """Test the frame schema: scene_id first, every fixed column, string dtype, <NA> not a default."""
    frame = harvest_batch_metadata(tmp_path, ["not_an_aics_stem_S0"], read_headers=False)

    assert frame.columns[0] == "scene_id"
    for column in ("Metadata_Plate", "Metadata_Instrument", "Metadata_BlackReference", "Metadata_VoxelXY_um"):
        assert column in frame.columns
        assert SOURCE_PREFIX + column.removeprefix("Metadata_") in frame.columns
        assert pd.isna(frame.loc[0, column])
    assert all(isinstance(dtype, pd.StringDtype) for dtype in frame.dtypes)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "chain"),
    [
        ("BROffsetCorrected_Crop_features.csv", "BROffsetCorrected_Crop"),
        (
            "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_features_20260706_193945.csv",
            "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop",
        ),
        ("Raw_Crop_features.parquet", "Raw_Crop"),
        ("features.csv", None),
        ("cp_features_nuclei.csv", None),
        ("my_table.csv", None),
    ],
)
def test_harvest_feature_chain_from_the_features_file_name(tmp_path, name, chain):
    """Test the chain read from a main features table's name, and the warning when there is none."""
    meta = harvest_project_metadata(tmp_path, SCENES, features_file=name, read_headers=False)

    assert meta.feature_chain == chain
    assert any(name in w for w in meta.warnings) == (chain is None)


@pytest.mark.unit
def test_harvest_skips_unreadable_manifests_and_omezarr_metadata(tmp_path):
    """Test that corrupt run manifests and OME-Zarr metadata are skipped, not fatal."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows(br_path=BR_18))
    bad = tmp_path / "performance_reports" / "provenance_run" / "provenance_run_bad.json"
    bad.parent.mkdir(parents=True)
    bad.write_text("{not json", encoding="utf-8")
    for scene, content in ((SCENES[0], "{not json"), (SCENES[1], "[1, 2]")):
        store = tmp_path / "ZarrOut" / "preprocessed" / "BROffsetCorrected_Crop" / f"{scene}.zarr"
        store.mkdir(parents=True)
        (store / "zarr.json").write_text(content, encoding="utf-8")

    frame = _harvest(tmp_path, features_file="BROffsetCorrected_Crop_features.csv")

    assert set(frame["Metadata_Instrument"]) == {"Nikon1"}
    assert set(frame["Metadata_BlackReference"]) == {"br_20251118_Nikon1"}


@pytest.mark.unit
def test_harvest_corrupt_header_cache_is_ignored_and_rewritten(tmp_path, local_nd2, monkeypatch):
    """Test that an unreadable header cache costs a re-read, not a failure, and is replaced."""
    calls: list[str] = []
    monkeypatch.setattr(batch_metadata, "extract_nd2_metadata", _fake_nd2(calls))
    cache = tmp_path / "headers.json"
    cache.write_text("{not json", encoding="utf-8")

    frame = _harvest(tmp_path, read_headers=True, header_cache=cache)

    assert calls == [str(local_nd2)]
    assert set(frame["Metadata_Instrument"]) == {"Ti2-E"}
    assert len(json.loads(cache.read_text(encoding="utf-8"))["headers"]) == 1


def _write_overrides(path: Path, rows: list[tuple[str, str, str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dataset_id", "scene_id", "column", "value"])
        writer.writerows(rows)
    return path


@pytest.mark.unit
def test_apply_overrides_scene_rows_win_over_dataset_rows(tmp_path):
    """Test dataset-wide and scene-specific overrides, a new column, a cleared value and the source tag."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows(br_path=BR_19))
    frame = harvest_batch_metadata(tmp_path, SCENES, dataset_id="L3.15", read_headers=False)
    overrides = read_overrides(
        _write_overrides(
            tmp_path / "overrides.csv",
            [
                ("L3.15", SCENES[1], "Metadata_Batch", "session-2"),
                ("L3.15", "", "Metadata_Batch", "session-1"),
                ("L3.15", SCENES[0], "Metadata_Instrument", "Nikon2"),
                ("L3.15", "", "Metadata_BlackReference", ""),
                ("other", "", "Metadata_Batch", "never"),
            ],
        )
    )

    out = apply_overrides(frame, overrides).set_index("scene_id")

    assert out.loc[SCENES[0], "Metadata_Batch"] == "session-1"
    assert out.loc[SCENES[1], "Metadata_Batch"] == "session-2"
    assert out.loc[SCENES[0], "Metadata_Instrument"] == "Nikon2"
    assert out.loc[SCENES[1], "Metadata_Instrument"] == "Nikon1"
    assert out["Metadata_BlackReference"].isna().all()
    assert _source(out, SCENES[0], "Metadata_Instrument") == "override"
    assert _source(out, SCENES[1], "Metadata_Instrument") == "stem"
    assert frame["Metadata_Instrument"].eq("Nikon1").all()  # the input frame is not modified


@pytest.mark.unit
def test_apply_overrides_renaming_the_project_keeps_later_rows_on_their_dataset(tmp_path):
    """Test that a row overriding Metadata_Project does not stop the rows after it from finding the dataset."""
    _write_filelist(tmp_path, "file_list_1.csv", _laser_rows(br_path=BR_19))
    frame = harvest_batch_metadata(tmp_path, SCENES, dataset_id="P", read_headers=False)
    overrides = read_overrides(
        _write_overrides(
            tmp_path / "overrides.csv",
            [
                ("P", "", "Metadata_Project", "Q"),
                ("P", "", "Metadata_Batch", "session-1"),
                ("P", SCENES[1], "Metadata_Project", "R"),
                ("P", SCENES[1], "Metadata_Batch", "session-2"),
            ],
        )
    )

    out = apply_overrides(frame, overrides).set_index("scene_id")

    assert out["Metadata_Project"].tolist() == ["Q", "R"]
    assert out["Metadata_Batch"].tolist() == ["session-1", "session-2"]


@pytest.mark.unit
def test_read_overrides_missing_file_is_empty(tmp_path):
    """Test that no overrides file means no overrides."""
    overrides = read_overrides(tmp_path / "absent.csv")

    assert list(overrides.columns) == ["dataset_id", "scene_id", "column", "value"]
    assert overrides.empty


@pytest.mark.unit
@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("dataset_id,scene_id,column\nL,S0,Metadata_Batch\n", "missing column"),
        ("dataset_id,scene_id,column,value\nL,S0,Batch,x\n", "only Metadata_"),
        ("dataset_id,scene_id,column,value\nL,S0,Metadata__source_Batch,x\n", "only Metadata_"),
        ("dataset_id,scene_id,column,value\n,S0,Metadata_Batch,x\n", "no dataset_id"),
    ],
)
def test_read_overrides_rejects_malformed_files(tmp_path, content, message):
    """Test that a malformed overrides file raises an actionable error."""
    path = tmp_path / "overrides.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        read_overrides(path)
