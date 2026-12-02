"""Tests for bfs2.analytics.provenance_diff (processing provenance across projects)."""

from __future__ import annotations

import csv
import json
import os
import threading
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import pytest

from bfs2.analytics.provenance_diff import (
    ABSENT,
    CATEGORY_DESCRIPTIONS,
    AcquisitionFacts,
    ParamsSnapshot,
    ProjectProvenance,
    ProjectRef,
    acquisition_facts,
    chain_conflicts,
    check_snapshot,
    classify_param,
    diff_projects,
    diff_provenances,
    features_tables,
    find_features_snapshot,
    is_path_like,
    load_project_provenance,
    mask_sources,
    normalize_value,
    read_raw_header,
    resolve_features_table,
    select_snapshot,
    snapshot_timestamp,
    stem_tokens,
    table_chain,
)

pytestmark = pytest.mark.unit

CHAIN = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
MASKS_3D = (
    "Nuclei Segmentation - 3D (Cropped) [BROffsetCorrected AttenuationCorrected Denoised]"
    "|Cell Segmentation - 3D (Cropped) [BROffsetCorrected AttenuationCorrected Denoised]"
)
#: Switches of a project whose settings did produce CHAIN on 3D masks.
CONSISTENT = {
    "blackref_enabled": "true",
    "blackref_mode": "image",
    "zatt_enabled": "true",
    "denoise_enabled": "true",
    "denoise_input_source": "br_attenuationcorrected",
    "crop_enabled": "true",
    "seg_nuclei_method": "3d_flows",
    "seg_cell_method": "3d_flows",
    "feat_masks_selected": MASKS_3D,
}


def write_params(path: Path, params: Mapping[str, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Parameter", "Value", "Stage", "Description"])
        for key, value in params.items():
            writer.writerow([key, value, "", ""])
    return path


def touch(path: Path, when: datetime, content: str = "object_id\n1\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    os.utime(path, (when.timestamp(), when.timestamp()))
    return path


def make_project(
    root: Path,
    params: Mapping[str, str],
    *,
    chain: str = CHAIN,
    table_time: datetime = datetime(2026, 4, 20, 12, 30),
    snapshot_name: str = "processing_parameters_20260420_115729.csv",
    raw: str = r"\\share\data\3500008161_20251118_Nikon1_3.15_40.6.nd2",
    br_path: str = r"\\share\br\br_20251119_Nikon1.nd2",
) -> Path:
    touch(root / "features" / f"{chain}_features.csv", table_time)
    file_list = root / "paths_csv" / "file_list_20260419_153449.csv"
    file_list.parent.mkdir(parents=True, exist_ok=True)
    file_list.write_text(f"path,br_path,scene_index,selected\n{raw},{br_path},0,True\n", encoding="utf-8")
    write_params(root / "features" / snapshot_name, {**params, "file_list_csv": str(file_list)})
    return root


def provenance(label: str, params: Mapping[str, str], **overrides: object) -> ProjectProvenance:
    fields: dict[str, object] = {
        "label": label,
        "root": Path(label),
        "features_table": Path(f"{CHAIN}_features.csv"),
        "chain": CHAIN,
        "available_chains": (CHAIN,),
        "snapshot": ParamsSnapshot(path=Path("p.csv"), source="features_snapshot", timestamp=None, params=params),
        "upstream_status": "verified",
        "conflicts": (),
        "acquisition": AcquisitionFacts(),
    }
    fields.update(overrides)
    return ProjectProvenance(**fields)  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------- classification


@pytest.mark.parametrize(
    ("name", "category"),
    [
        ("denoise_method", "intensities"),
        ("const_ch1_out_min", "intensities"),
        ("zatt_max_gain", "intensities"),
        ("crop_percentage", "masks"),
        ("seg_nuclei_method", "masks"),
        ("cp_enable_texture", "features"),
        ("voxel_xy_um", "acquisition"),
        ("ch1_name", "acquisition"),
        ("track_max_z_step", "downstream"),
        ("cls_model_file", "downstream"),
        ("debug_mode", "cosmetic"),
        ("post_zarr_format", "cosmetic"),
        ("seg_use_gpu", "cosmetic"),
        ("zatt_save_plots", "cosmetic"),
        ("feat_gpu_device", "cosmetic"),
    ],
)
def test_classify_param_registered_rows_land_in_their_category(name: str, category: str) -> None:
    assert classify_param(name)[1] == category


def test_classify_param_reduced_precision_and_tiler_knobs_change_numbers() -> None:
    """GPU-named knobs that change masks or pixels must not fall to the runtime rule."""
    assert classify_param("seg_use_tensorrt")[1] == "masks"
    assert classify_param("seg_use_bfloat16")[1] == "masks"
    assert classify_param("denoise_gpu_tiler")[1] == "intensities"
    assert classify_param("feat_gpu_basic_enabled")[1] == "features"


def test_classify_param_split_token_only_matches_output_splits() -> None:
    assert classify_param("feat_split_scene")[1] == "cosmetic"
    assert classify_param("track_merge_split")[1] == "downstream"


def test_classify_param_unregistered_row_takes_its_prefix_stage() -> None:
    assert classify_param("seg_cell_2d_invert") == ("segment", "masks")
    assert classify_param("zatt_boost_only")[1] == "intensities"


def test_classify_param_unknown_row_is_unregistered_and_cosmetic() -> None:
    assert classify_param("qqq_something") == ("<unregistered>", "cosmetic")


# ------------------------------------------------------------------------------------------- values


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("True", "true"),
        ("False", "no"),
        ("0.20", "0.2"),
        ("115", "115.0"),
        ("0,1", "0, 1"),
        ("a|b", "a | b"),
        (r"C:\dev\a\models\cpsam_2025", "D:/other/MODELS/Cpsam_2025"),
    ],
)
def test_normalize_value_folds_spelling_that_cannot_change_a_run(left: str, right: str) -> None:
    assert normalize_value(left) == normalize_value(right)


@pytest.mark.parametrize(("left", "right"), [("0,1", "1,0"), ("auto", "0,1"), ("cpsam", "cpdino"), ("1", "true")])
def test_normalize_value_keeps_real_differences(left: str, right: str) -> None:
    assert normalize_value(left) != normalize_value(right)


def test_normalize_value_leaves_json_unsplit() -> None:
    assert normalize_value(' [{"dir": "a,b"}] ') == '[{"dir": "a,b"}]'


def test_is_path_like_detects_either_separator() -> None:
    assert is_path_like(r"F:\proj\x.csv")
    assert is_path_like("preprocessed/BROffsetCorrected_Crop")
    assert not is_path_like("Subfolder|Position")


# --------------------------------------------------------------------------------- tables, snapshots


def test_snapshot_timestamp_parses_dated_names_only() -> None:
    assert snapshot_timestamp(Path("processing_parameters_20260420_115729.csv")) == datetime(2026, 4, 20, 11, 57, 29)
    assert snapshot_timestamp(Path("processing_parameters.csv")) is None
    assert snapshot_timestamp(Path("processing_parameters_20261399_000000.csv")) is None


def test_select_snapshot_picks_newest_not_after_reference_and_ignores_later_runs() -> None:
    names = [
        Path(f"processing_parameters_{ts}.csv") for ts in ("20260419_185030", "20260420_115729", "20260420_150000")
    ]
    assert select_snapshot(names, datetime(2026, 4, 20, 12, 30)) == names[1]
    assert select_snapshot(names, datetime(2026, 4, 19, 0, 0)) is None


def test_table_chain_reads_the_chain_from_the_file_name() -> None:
    assert table_chain(Path(f"{CHAIN}_features.csv")) == CHAIN
    assert table_chain(Path("BROffsetCorrected_Crop_features_20260420_120000.parquet")) == "BROffsetCorrected_Crop"
    assert table_chain(Path("features.csv")) is None


def test_resolve_features_table_matches_the_viewer_and_honours_a_chain(tmp_path: Path) -> None:
    fdir = tmp_path / "features"
    older = touch(fdir / "BROffsetCorrected_Crop_features.csv", datetime(2026, 4, 20, 12, 14))
    newer = touch(fdir / f"{CHAIN}_features.csv", datetime(2026, 4, 20, 12, 46))
    touch(fdir / f"{CHAIN}_features_structure_megaseg_C1.csv", datetime(2026, 4, 20, 13, 0))
    touch(fdir / "cp_features_S0.csv", datetime(2026, 4, 20, 13, 5))
    assert set(features_tables(tmp_path)) == {older, newer}
    assert resolve_features_table(tmp_path) == newer
    assert resolve_features_table(tmp_path, "BROffsetCorrected_Crop") == older
    assert resolve_features_table(tmp_path, "Raw_Crop") is None
    literal = touch(fdir / "features.csv", datetime(2026, 4, 1))
    assert resolve_features_table(tmp_path) == literal


def test_resolve_features_table_without_features_folder_is_none(tmp_path: Path) -> None:
    assert features_tables(tmp_path) == []
    assert resolve_features_table(tmp_path) is None


def test_find_features_snapshot_prefers_features_time_copy_over_live_config(tmp_path: Path) -> None:
    """Regression: the live config of a real project named another project's file list."""
    write_params(tmp_path / "features" / "processing_parameters_20260420_115729.csv", {"denoise_method": "constant"})
    write_params(tmp_path / "features" / "processing_parameters_20260421_090000.csv", {"denoise_method": "later"})
    write_params(tmp_path / "configs" / "processing_parameters.csv", {"denoise_method": "dynamic"})
    snap = find_features_snapshot(tmp_path, datetime(2026, 4, 20, 12, 30))
    assert snap.source == "features_snapshot"
    assert snap.params["denoise_method"] == "constant"
    assert snap.timestamp == datetime(2026, 4, 20, 11, 57, 29)


def test_find_features_snapshot_falls_back_to_dated_config_then_live_then_missing(tmp_path: Path) -> None:
    write_params(tmp_path / "configs" / "processing_parameters_20260420_110000.csv", {"k": "backup"})
    write_params(tmp_path / "configs" / "processing_parameters.csv", {"k": "live"})
    assert find_features_snapshot(tmp_path, datetime(2026, 4, 20, 12)).params["k"] == "backup"
    live = find_features_snapshot(tmp_path, datetime(2026, 4, 19))
    assert (live.source, live.params["k"]) == ("configs_live", "live")
    missing = find_features_snapshot(tmp_path / "nowhere", datetime(2026, 4, 19))
    assert (missing.source, missing.path, dict(missing.params)) == ("missing", None, {})


# ------------------------------------------------------------------------------------- consistency


def test_chain_conflicts_accepts_settings_that_produce_the_chain() -> None:
    assert chain_conflicts(CHAIN, CONSISTENT) == []


def test_chain_conflicts_names_each_switch_the_chain_needs() -> None:
    off = {**CONSISTENT, "blackref_enabled": "False", "zatt_enabled": "False", "denoise_enabled": "False"}
    off["crop_enabled"] = "false"
    found = chain_conflicts(CHAIN, off)
    assert found is not None
    assert [c.split(" needs ")[0] for c in found] == ["BROffsetCorrected", "AttenuationCorrected", "Denoised", "Crop"]


def test_chain_conflicts_blackref_mode_must_match_the_base() -> None:
    params = {**CONSISTENT, "blackref_mode": "offset", "denoise_input_source": "raw"}
    assert chain_conflicts("BROffsetCorrected_Crop", params) == [
        "BROffsetCorrected needs blackref_mode=image, which is offset"
    ]
    assert chain_conflicts("FixedOffsetCorrected_Crop", params) == []
    assert chain_conflicts("Raw_Crop", {"crop_enabled": "true"}) == []


def test_chain_conflicts_reused_input_satisfies_earlier_steps() -> None:
    """Regression: a step switched off after a later step reused its folder is not a conflict.

    The 12.6% laser project disabled the black reference after its output existed and re-ran denoise from
    ``br_attenuationcorrected``; the features-time snapshot is the one that made its denoised chain.
    """
    # zatt pinned to raw, so only the denoise reuse can supply the black-reference base.
    params = {**CONSISTENT, "blackref_enabled": "false", "zatt_input_source": "raw"}
    assert chain_conflicts(CHAIN, params) == []
    assert chain_conflicts(CHAIN, {**params, "denoise_input_source": "raw"}) == [
        "BROffsetCorrected needs blackref_enabled, which is false"
    ]
    no_zatt = {"blackref_enabled": "false", "denoise_enabled": "true", "denoise_input_source": "br_corrected"}
    assert chain_conflicts("BROffsetCorrected_Denoised", no_zatt) == []


def test_chain_conflicts_zatt_on_auto_may_have_read_an_existing_black_reference_folder() -> None:
    """``zatt_input_source`` defaults to auto, which picks the most processed folder present at run time."""
    params = {**CONSISTENT, "blackref_enabled": "false", "denoise_input_source": "raw"}
    assert chain_conflicts(CHAIN, params) == []
    assert chain_conflicts(CHAIN, {**params, "zatt_input_source": "raw"}) == [
        "BROffsetCorrected needs blackref_enabled, which is false"
    ]


def test_chain_conflicts_open_input_source_cannot_be_judged_but_crop_and_denoise_still_must_be_on() -> None:
    params = {**CONSISTENT, "blackref_enabled": "false", "zatt_enabled": "false", "denoise_input_source": "auto"}
    assert chain_conflicts(CHAIN, params) == []
    assert chain_conflicts(CHAIN, {**params, "crop_enabled": "false"}) == ["Crop needs crop_enabled, which is false"]
    no_denoise = {**params, "denoise_enabled": "false"}
    assert "Denoised needs denoise_enabled, which is false" in (chain_conflicts(CHAIN, no_denoise) or [])


def test_chain_conflicts_unknown_vocabulary_is_not_judged() -> None:
    assert chain_conflicts("LabelFree_Crop", {}) is None
    assert chain_conflicts("MyFolder", {}) is None


def test_check_snapshot_flags_masks_segmented_with_another_method() -> None:
    """The 25% laser project's snapshot: everything off and 2D, beside a 3D-masked denoised table."""
    params = {
        **CONSISTENT,
        "blackref_enabled": "False",
        "zatt_enabled": "False",
        "denoise_enabled": "False",
        "crop_enabled": "false",
        "denoise_input_source": "raw",
        "seg_nuclei_method": "2d_stitched",
        "seg_cell_method": "2d_stitched",
    }
    status, conflicts = check_snapshot(params, CHAIN)
    assert status == "unverified"
    assert "nuclei masks are 3d_flows but seg_nuclei_method is 2d_stitched" in conflicts
    assert "cell masks are 3d_flows but seg_cell_method is 2d_stitched" in conflicts
    assert len(conflicts) == len(set(conflicts)) == 6


def test_check_snapshot_an_intermediate_of_an_explained_mask_chain_is_explained() -> None:
    """Regression: the 12.6% project's BROffsetCorrected_Crop table read as unverified.

    Its black reference was switched off after the BR folder existed; the masks' denoised chain is explained
    through ``denoise_input_source``, and the BR-only table is an intermediate of that same pipeline.
    """
    params = {**CONSISTENT, "blackref_enabled": "false", "zatt_input_source": "raw"}
    assert check_snapshot(params, "BROffsetCorrected_Crop") == ("verified", ())
    stale = {**params, "denoise_enabled": "false", "crop_enabled": "false"}
    status, conflicts = check_snapshot(stale, "BROffsetCorrected_Crop")
    assert status == "unverified"
    assert conflicts[0] == "BROffsetCorrected needs blackref_enabled, which is false"
    assert check_snapshot({**params, "feat_masks_selected": ""}, "BROffsetCorrected_Crop")[0] == "unverified"


def test_check_snapshot_verified_and_unchecked() -> None:
    assert check_snapshot(CONSISTENT, CHAIN) == ("verified", ())
    assert check_snapshot({"feat_masks_selected": "custom label"}, None) == ("unchecked", ())
    assert check_snapshot({"feat_masks_selected": MASKS_3D, **CONSISTENT}, None)[0] == "verified"


# ------------------------------------------------------------------------------------- acquisition


def test_stem_tokens_reads_barcode_date_instrument_and_rest() -> None:
    assert stem_tokens("3500008161_20251118_Nikon1_3.15_40.6") == {
        "barcode": "3500008161",
        "date": "2025-11-18",
        "instrument": "Nikon1",
        "name_tokens": "3.15_40.6",
    }


def test_stem_tokens_needs_a_date_before_an_instrument() -> None:
    assert stem_tokens("Lattice_AICS61_H2B") == {"name_tokens": "Lattice_AICS61_H2B"}
    assert stem_tokens("x_20261399_Nikon1") == {"name_tokens": "x_20261399_Nikon1"}


def test_read_raw_header_flattens_header_and_channels(tmp_path: Path) -> None:
    raw = touch(tmp_path / "a.nd2", datetime(2026, 1, 1))
    header = {"objective": "40x", "instrument": None, "channels": [{"label": "488", "laser_power": 3.15}]}
    facts, status = read_raw_header(str(raw), 1.0, reader=lambda _path: header)
    assert status == "ok"
    assert facts == {"header_objective": "40x", "header_ch0_label": "488", "header_ch0_laser_power": "3.15"}


def test_read_raw_header_gives_up_at_the_deadline(tmp_path: Path) -> None:
    raw = touch(tmp_path / "a.nd2", datetime(2026, 1, 1))
    release = threading.Event()

    def slow(_path: str) -> Mapping[str, object]:
        release.wait(5)
        return {"objective": "late"}

    try:
        assert read_raw_header(str(raw), 0.05, reader=slow) == ({}, "timed out after 0.05 s")
    finally:
        release.set()


def test_read_raw_header_reports_failure_missing_file_and_empty(tmp_path: Path) -> None:
    raw = touch(tmp_path / "a.czi", datetime(2026, 1, 1))

    def broken(_path: str) -> Mapping[str, object]:
        raise RuntimeError("bad header")

    assert read_raw_header(str(raw), 1.0, reader=broken) == ({}, "failed: bad header")
    assert read_raw_header(str(raw), 1.0, reader=lambda _path: {}) == ({}, "empty")
    assert read_raw_header(str(tmp_path / "gone.nd2"), 1.0) == ({}, "failed: file not reachable")
    tif = touch(tmp_path / "a.tif", datetime(2026, 1, 1))
    assert read_raw_header(str(tif), 1.0) == ({}, "failed: no header reader for .tif")


def test_read_raw_header_default_reader_dispatches_on_suffix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import bfs2.io.czi_channel_metadata as czi_meta
    import bfs2.io.nd2_channel_metadata as nd2_meta

    class Parsed:
        def __init__(self, data: dict[str, str]) -> None:
            self.data = data

        def to_dict(self) -> dict[str, str]:
            return self.data

    monkeypatch.setattr(nd2_meta, "extract_nd2_metadata", lambda _path: Parsed({"instrument": "Nikon1"}))
    monkeypatch.setattr(czi_meta, "extract_czi_metadata", lambda _path: Parsed({"objective": "Plan 40x"}))
    nd2 = touch(tmp_path / "a.nd2", datetime(2026, 1, 1))
    czi = touch(tmp_path / "b.CZI", datetime(2026, 1, 1))
    assert read_raw_header(str(nd2)) == ({"header_instrument": "Nikon1"}, "ok")
    assert read_raw_header(str(czi)) == ({"header_objective": "Plan 40x"}, "ok")


def test_acquisition_facts_reads_the_projects_own_file_list(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p", CONSISTENT, br_path="")
    params = {"file_list_csv": str(root / "paths_csv" / "file_list_20260419_153449.csv")}
    facts = acquisition_facts(root, params)
    assert facts.values["black_reference"] == "(none)"
    assert facts.values["instrument"] == "Nikon1"
    assert facts.values["name_tokens"] == "3.15_40.6"
    assert facts.sources["date"] == "raw file name"
    assert facts.header_status == "not read"


def test_acquisition_facts_ignores_a_file_list_in_another_project(tmp_path: Path) -> None:
    """Regression: a config pointing at another project's file list must not supply this one's facts."""
    root = make_project(tmp_path / "mine", CONSISTENT)
    other = tmp_path / "other" / "paths_csv" / "file_list_x.csv"
    other.parent.mkdir(parents=True)
    other.write_text("path,br_path,selected\n/x/9999999999_20200101_Zeiss2_1.nd2,,True\n", encoding="utf-8")
    facts = acquisition_facts(root, {"file_list_csv": str(other)})
    assert facts.values["instrument"] == "Nikon1"
    assert facts.sources["black_reference"] == "file list file_list_20260419_153449.csv"


def test_acquisition_facts_skips_unselected_rows_and_reads_a_header_on_request(tmp_path: Path) -> None:
    root = tmp_path / "p"
    raw = touch(tmp_path / "data" / "2222222222_20250202_Nikon1_b.nd2", datetime(2025, 2, 2))
    flist = root / "paths_csv" / "file_list_1.csv"
    flist.parent.mkdir(parents=True)
    flist.write_text(
        f"path,br_path,selected\n/d/1111111111_20250101_Nikon0_a.nd2,/b/br1.nd2,False\n{raw},/b/br2.nd2,True\n",
        encoding="utf-8",
    )
    seen: list[str] = []

    def reader(path: str) -> Mapping[str, object]:
        seen.append(path)
        return {"objective": "40x"}

    facts = acquisition_facts(root, {}, read_headers=True, header_reader=reader)
    assert facts.values["barcode"] == "2222222222"
    assert facts.values["black_reference"] == "br2.nd2"
    assert (facts.values["header_objective"], facts.header_status) == ("40x", "ok")
    assert facts.sources["header_objective"] == f"raw header of {raw.name}"
    assert seen == [str(raw)]
    assert acquisition_facts(root, {}).header_status == "not read"


def test_acquisition_facts_without_file_list(tmp_path: Path) -> None:
    facts = acquisition_facts(tmp_path, {})
    assert (dict(facts.values), facts.header_status) == ({}, "not read: no file list")


# ----------------------------------------------------------------------------------------- diffing


def test_diff_provenances_classifies_and_normalises() -> None:
    a = {
        **CONSISTENT,
        "denoise_method": "constant",
        "crop_percentage": "115",
        "debug_mode": "true",
        "cp_use_gpu": "True",
    }
    b = {
        **CONSISTENT,
        "denoise_method": "dynamic",
        "crop_percentage": "20",
        "debug_mode": "False",
        "cp_use_gpu": "true",
    }
    diff = diff_provenances([provenance("A", a), provenance("B", b)])
    by_key = {d.key: d for d in diff.differences}
    assert by_key["denoise_method"].category == "intensities"
    assert by_key["crop_percentage"].category == "masks"
    assert by_key["debug_mode"].category == "cosmetic"
    assert "cp_use_gpu" not in by_key
    assert diff.n_equal_after_normalization == 1
    assert {d.key for d in diff.material} == {"denoise_method", "crop_percentage"}
    assert not diff.chain_mismatch


def test_diff_provenances_missing_rows_show_absent_and_default_only_is_not_material() -> None:
    a = {"plugin_selected": "Spheroid", "post_layer_name_components": "Subfolder|Position", "seg_tile_grid": "anchored"}
    a["zatt_input_source"] = "auto"
    diff = diff_provenances([provenance("A", a), provenance("B", {})])
    by_key = {d.key: d for d in diff.differences}
    assert by_key["plugin_selected"].values == ("Spheroid", ABSENT)
    assert by_key["post_layer_name_components"].default_only
    assert by_key["zatt_input_source"].default_only
    assert not by_key["zatt_input_source"].material
    # A changed default: an absent row may mean the earlier default, so it is a real difference.
    assert not by_key["seg_tile_grid"].default_only
    assert by_key["seg_tile_grid"].material


def test_diff_provenances_switches_and_measured_chains_are_answered_by_the_chain() -> None:
    a = {**CONSISTENT, "feat_input_source": "preprocessed/A|preprocessed/B"}
    b = {**CONSISTENT, "blackref_enabled": "false", "feat_input_source": "preprocessed/B"}
    keys = {d.key for d in diff_provenances([provenance("A", a), provenance("B", b)]).differences}
    assert not keys & {"blackref_enabled", "feat_input_source"}
    unknown = provenance("B", b, chain=None)
    keys = {d.key for d in diff_provenances([provenance("A", a), unknown]).differences}
    assert {"blackref_enabled", "feat_input_source"} <= keys


def test_diff_provenances_marks_values_resting_on_an_unverified_snapshot() -> None:
    good = {**CONSISTENT, "denoise_method": "constant", "const_ch0_raw_max": "150", "cp_enable_texture": "true"}
    also = {**good, "const_ch0_raw_max": "650"}
    bad = {**good, "denoise_method": "dynamic", "const_ch0_raw_max": "2000", "cp_enable_texture": "False"}
    diff = diff_provenances(
        [
            provenance("L3", good),
            provenance("L12", also),
            provenance("L25", bad, upstream_status="unverified", conflicts=("Denoised needs denoise_enabled",)),
        ]
    )
    by_key = {d.key: d for d in diff.differences}
    assert by_key["denoise_method"].unverified == ("L25",)
    assert by_key["denoise_method"].only_unverified
    assert not by_key["const_ch0_raw_max"].only_unverified  # L3 and L12 differ on their own
    assert by_key["cp_enable_texture"].unverified == ()  # features-stage rows are what the run used
    findings = "\n".join(diff.findings())
    assert "L25: p.csv cannot have produced its table (Denoised needs denoise_enabled)" in findings
    assert "1 of them only through unverified values" in findings


def test_diff_provenances_chain_mismatch_reports_common_chains() -> None:
    a = provenance("A", CONSISTENT, available_chains=(CHAIN, "BROffsetCorrected_Crop"))
    b = provenance("B", CONSISTENT, chain="BROffsetCorrected_Crop", available_chains=("BROffsetCorrected_Crop",))
    diff = diff_provenances([a, b])
    assert diff.chain_mismatch
    assert diff.common_chains == ("BROffsetCorrected_Crop",)
    assert diff.findings()[0].startswith("Chain mismatch:")
    assert "Chains present in every project: BROffsetCorrected_Crop." in diff.findings()[0]


def test_diff_provenances_reports_snapshot_fallbacks_and_fact_differences() -> None:
    live = ParamsSnapshot(path=Path("processing_parameters.csv"), source="configs_live", timestamp=None, params={})
    facts_a = AcquisitionFacts(
        values={"black_reference": "(none)", "raw_files": "a.nd2"}, sources={"black_reference": "f"}
    )
    facts_b = AcquisitionFacts(
        values={"black_reference": "br.nd2", "raw_files": "b.nd2"}, sources={"black_reference": "f"}
    )
    diff = diff_provenances(
        [provenance("A", {}, acquisition=facts_a), provenance("B", {}, snapshot=live, acquisition=facts_b)]
    )
    assert [f.name for f in diff.fact_differences] == ["black_reference"]
    text = "\n".join(diff.findings())
    assert "B: no features-time snapshot; settings come from the live configs/processing_parameters.csv" in text
    assert "Acquisition fact black_reference differs (A: (none); B: br.nd2)." in text


def test_mask_sources_reads_method_and_chain_from_the_features_page_labels() -> None:
    params = {"feat_masks_selected": MASKS_3D + "|Nuclei Segmentation - 2D Stitched [Raw]|custom"}
    assert mask_sources(params) == [
        ("nuclei", "3d_flows", CHAIN),
        ("cell", "3d_flows", CHAIN),
        ("nuclei", "2d_stitched", "Raw"),
    ]
    assert mask_sources({}) == []


def test_diff_provenances_step_settings_follow_the_chains_the_tables_use() -> None:
    """On a non-denoised table, denoise settings reach the features only through denoised masks."""
    a = {**CONSISTENT, "const_ch0_raw_max": "150", "zatt_max_gain": "10.0", "blackref_channels": "0,1"}
    b = {**CONSISTENT, "const_ch0_raw_max": "650", "zatt_max_gain": "50.0", "blackref_channels": "all"}

    def categories(chain: str, masks: str) -> dict[str, str]:
        projects = [provenance(n, {**p, "feat_masks_selected": masks}, chain=chain) for n, p in (("A", a), ("B", b))]
        return {d.key: d.category for d in diff_provenances(projects).differences}

    assert categories(CHAIN, MASKS_3D) == {
        "const_ch0_raw_max": "intensities",
        "zatt_max_gain": "intensities",
        "blackref_channels": "intensities",
    }
    assert categories("BROffsetCorrected_Crop", MASKS_3D) == {
        "const_ch0_raw_max": "masks",
        "zatt_max_gain": "masks",
        "blackref_channels": "intensities",
    }
    raw_masks = "Nuclei Segmentation - 3D (Cropped) [BROffsetCorrected]"
    assert categories("BROffsetCorrected_Crop", raw_masks)["const_ch0_raw_max"] == "cosmetic"
    assert categories("BROffsetCorrected_Crop", "")["const_ch0_raw_max"] == "masks"  # masks unknown: assume used
    lines = diff_provenances(
        [provenance(n, p, chain="BROffsetCorrected_Crop") for n, p in (("A", a), ("B", b))]
    ).report_lines()
    assert any(
        line.startswith("  const_ch0_raw_max: 150 | 650  (step reaches these tables only via masks") for line in lines
    )


def test_report_lines_and_to_dict_are_complete_and_json_safe() -> None:
    a = {f"plugin_x_{i}": str(i) for i in range(5)}
    diff = diff_provenances([provenance("A", a), provenance("B", {})])
    lines = diff.report_lines(max_per_category=2)
    assert f"[cosmetic] 5 differ -- {CATEGORY_DESCRIPTIONS['cosmetic']}" in lines
    assert "  ... 3 more" in lines
    payload = json.loads(json.dumps(diff.to_dict()))
    assert payload["n_material"] == 0
    assert payload["projects"][0]["snapshot"]["n_settings"] == 5
    assert len(payload["differences"]) == 5


# -------------------------------------------------------------------------------------- end to end


def test_diff_projects_end_to_end_reads_only(tmp_path: Path) -> None:
    a = make_project(tmp_path / "L3.15", {**CONSISTENT, "const_ch0_raw_max": "150", "debug_mode": "True"})
    stale = {**CONSISTENT, "denoise_enabled": "False", "seg_nuclei_method": "2d_stitched", "const_ch0_raw_max": "2000"}
    b = make_project(
        tmp_path / "L25",
        stale,
        raw=r"\\share\data\3500008161_20251118_Nikon1_25.23_40.6.nd2",
        br_path=r"\\share\br\br_20251118_Nikon1.nd2",
    )
    # A later run's snapshot must not be used for this table.
    write_params(b / "features" / "processing_parameters_20260421_000000.csv", {**CONSISTENT, "const_ch0_raw_max": "9"})
    before = sorted((str(p), p.stat().st_mtime_ns) for p in tmp_path.rglob("*"))

    diff = diff_projects([ProjectRef(root=a, label="L3.15"), b])

    assert sorted((str(p), p.stat().st_mtime_ns) for p in tmp_path.rglob("*")) == before
    assert [p.label for p in diff.projects] == ["L3.15", "L25"]
    assert [p.upstream_status for p in diff.projects] == ["verified", "unverified"]
    raw_max = next(d for d in diff.differences if d.key == "const_ch0_raw_max")
    assert raw_max.values == ("150", "2000")
    assert raw_max.only_unverified
    assert {f.name for f in diff.fact_differences} == {"black_reference", "name_tokens"}


def test_diff_projects_uniquifies_labels_and_needs_two_projects(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p", CONSISTENT)
    diff = diff_projects([root, ProjectRef(root=root)])
    assert [p.label for p in diff.projects] == ["p", "p #2"]
    assert diff.differences == ()
    with pytest.raises(ValueError, match="at least two projects"):
        diff_projects([root])


def test_load_project_provenance_explicit_table_and_chain(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p", CONSISTENT)
    touch(root / "features" / "BROffsetCorrected_Crop_features.csv", datetime(2026, 4, 20, 12, 14))
    by_chain = load_project_provenance(ProjectRef(root=root, chain="BROffsetCorrected_Crop"))
    assert by_chain.chain == "BROffsetCorrected_Crop"
    assert by_chain.available_chains == (CHAIN, "BROffsetCorrected_Crop")
    explicit = load_project_provenance(ProjectRef(root=root, features_path=root / "features" / f"{CHAIN}_features.csv"))
    assert (explicit.chain, explicit.upstream_status) == (CHAIN, "verified")
    assert explicit.to_dict()["snapshot"]["source"] == "features_snapshot"
