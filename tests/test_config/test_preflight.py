"""The preflight: every enabled stage's start-of-stage checks and the simulated stage chain."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import bfs2.config.preflight as preflight_module
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.preflight import (
    MissingParamError,
    PreflightReport,
    nuclei_segmentation_channel,
    planned_preprocess_outputs,
    preflight,
)

pytestmark = pytest.mark.unit

DEFAULTS = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}
META = {"channels": ["BF", "H2B"], "num_channels": 2, "voxel_size_x_um": 0.2, "voxel_size_z_um": 0.5}
NO_REQUIRED: dict[str, dict[str, bool]] = {}


@pytest.fixture(autouse=True)
def _a_cuda_device(monkeypatch):
    """The checks below are about configuration; the GPU check has its own test."""
    monkeypatch.setattr(preflight_module, "cuda_available", lambda: True)


@pytest.fixture
def raw(tmp_path):
    image = tmp_path / "exp.nd2"
    image.write_bytes(b"x")
    return str(image)


def _errors(report: PreflightReport, stage: str | None = None) -> list[str]:
    return [i.message for i in report.issues if i.severity == "error" and stage in (None, i.stage)]


def _ready(params):
    return {
        **DEFAULTS,
        "channel_count": "2",
        "nuclei_channel_index": "1",
        "voxel_xy_um": "0.2",
        "voxel_z_um": "0.5",
        "anisotropy_ratio": "2.5",
        "cp3_python": sys.executable,  # the Cellpose 3 environment denoise runs in
        **params,
    }


# ---------------------------------------------------------------- the shared validator
def test_nuclei_segmentation_channel_routes_like_bfs_batch():
    assert nuclei_segmentation_channel({"nuclei_channel_index": "1"}, "Raw Denoised") == (1, "nuclei")
    assert nuclei_segmentation_channel({"lf_nuclei_channel_index": " 2 "}, "Label-Free") == (2, "label_free")
    merged = {"nuclei_merge_enabled": "True", "nuclei_channel_index": "0", "nuclei_channel_index_secondary": "1"}
    assert nuclei_segmentation_channel({**merged, "channel_count": "2"}, "Raw")[1] == "merged"
    with pytest.raises(MissingParamError, match="lf_nuclei_channel_index when using Label-Free"):
        nuclei_segmentation_channel({"nuclei_channel_index": "1", "lf_nuclei_channel_index": " "}, "Label Free")


def test_bfs_batch_segmentation_uses_the_shared_validator():
    """The stage and the preflight must not keep two copies of this check (they drifted before)."""
    import bfs2.cli

    source = Path(bfs2.cli.__file__).read_text(encoding="utf-8")
    assert "nuclei_segmentation_channel(params, input_source)" in source
    assert 'nuclei_idx_raw = optional_param("lf_nuclei_channel_index")' not in source


# ---------------------------------------------------------------- the stage chain
def test_planned_outputs_follow_the_enabled_steps():
    folders = lambda params: [p.folder for p in planned_preprocess_outputs({**DEFAULTS, **params})]  # noqa: E731
    assert folders({}) == ["preprocessed/Raw"]
    assert folders({"denoise_enabled": "True"}) == ["preprocessed/Raw", "preprocessed/Raw_Denoised"]
    assert folders({"blackref_enabled": "True", "zatt_enabled": "True", "denoise_enabled": "True"}) == [
        "preprocessed/FixedOffsetCorrected",
        "preprocessed/FixedOffsetCorrected_AttenuationCorrected",
        "preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised",
    ]
    assert folders({"blackref_enabled": "True", "blackref_mode": "image", "save_raw": "True"}) == [
        "preprocessed/Raw",
        "preprocessed/BROffsetCorrected",
    ]
    assert folders({"crop_enabled": "True"}) == ["preprocessed/Raw_Crop"]
    # A spreadsheet writes TRUE; the stages read it as on, so the plan must too.
    assert folders({"crop_enabled": "TRUE"}) == ["preprocessed/Raw_Crop"]


def test_planned_label_free_output_holds_the_virtual_channels():
    params = {**DEFAULTS, "channel_count": "3", "label_free_enabled": "True"}
    lf = planned_preprocess_outputs(params)[-1]
    assert (lf.folder, lf.channels) == ("preprocessed/LabelFree", (3, 4))
    assert planned_preprocess_outputs({**params, "lf_models_to_run": "nuclei"})[-1].channels == (3,)
    assert planned_preprocess_outputs({**params, "channels_to_process": "0,2"})[0].channels == (0, 2)


def test_planned_channels_are_the_ones_extraction_keeps():
    """Extraction drops a channel the data does not have, and extracts every channel when none is left."""
    from bfs2.preprocessing.raw_extraction import _resolve_channels_to_process

    for selection in ("[9]", "2,9", "-1,1", "none"):
        params = {**DEFAULTS, "channel_count": "4", "channels_to_process": selection}
        assert planned_preprocess_outputs(params)[0].channels == tuple(_resolve_channels_to_process(selection, 4))
    # Without a channel count there is nothing to check the list against.
    assert planned_preprocess_outputs({**DEFAULTS, "channels_to_process": "9"})[0].channels == (9,)


#: A dual nuclei project (Test_CellSorting): two H2B channels of a 4-channel ND2 merged into C4, which
#: preprocessing writes into the denoised folder and segmentation reads.
DUAL_NUCLEI = {
    "channel_count": "4",
    "nuclei_channel_index": "0",
    "nuclei_channel_index_secondary": "1",
    "nuclei_merge_enabled": "True",
    "nuclei_merge_method": "sum",
    "channels_to_process": "0,1,3",
    "crop_enabled": "true",
    "save_raw": "true",
    "blackref_enabled": "true",
    "blackref_mode": "offset",
    "blackref_channels": "0,1",
    "zatt_enabled": "true",
    "zatt_channels": "0,1",
    "denoise_enabled": "true",
    "denoise_channels": "0,1",
    "denoise_input_source": "fixedoffset_attenuationcorrected",
    "seg_nuclei_input_source": "Fixed Offset + Attenuation + Denoised",
}


def test_planned_dual_nuclei_merge_lands_in_the_last_folder_at_preprocessings_index():
    def held(**params):
        return [p.channels for p in planned_preprocess_outputs({**DEFAULTS, **DUAL_NUCLEI, **params})]

    assert held() == [(0, 1, 3)] * 3 + [(0, 1, 3, 4)]
    # Preprocessing adds a nuclei channel the list leaves out, so the merge has both.
    assert held(channels_to_process="0,3")[-1] == (0, 1, 3, 4)
    # Label-free claims C4 and C5, so the merge takes C6; a recorded index above that wins.
    assert held(label_free_enabled="True")[-2:] == [(0, 1, 3, 6), (4, 5)]
    assert held(merged_nuclei_channel_index="7")[-1] == (0, 1, 3, 7)
    assert held(nuclei_merge_enabled="False")[-1] == (0, 1, 3)


# ---------------------------------------------------------------- the checks
def test_a_dual_nuclei_project_segments_the_merged_channel_preprocessing_writes(raw):
    """Seen live: the preflight refused a correctly configured dual nuclei project ('reads nuclei from C4 ...
    which will hold C0, C1, C3 only') and so blocked the assistant: the plan left out the merged channel."""
    report = preflight(_ready({"raw": raw, **DUAL_NUCLEI}), ["preprocess", "segment", "track"], required=NO_REQUIRED)
    assert report.ok, report.to_dict()
    denoised = report.chain[3]
    assert denoised.folder == "preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop"
    assert denoised.channels == (0, 1, 3, 4)
    segment = next(p for p in report.chain if p.stage == "segment")
    assert (segment.channels, segment.note) == ((4,), "nuclei from merged")


def test_a_dual_nuclei_merge_that_cannot_run_or_is_not_read_is_caught(raw):
    def errors(**params):
        report = preflight(_ready({"raw": raw, **DUAL_NUCLEI, **params}), ["preprocess", "segment"], required={})
        return [i for i in report.issues if i.severity == "error"]

    (unset,) = errors(nuclei_channel_index_secondary="-1")
    assert "the merge needs two different nuclei channels" in unset.message
    assert "nuclei_channel_index_secondary=-1" in unset.message
    (same,) = errors(nuclei_channel_index_secondary="0")
    assert "nuclei_channel_index=0, nuclei_channel_index_secondary=0" in same.message
    # Extraction writes no C5 from a list naming it either, so both forms also fail segmentation's read of C6.
    for selection in ("0,1,3", "all"):
        absent = [i.message for i in errors(nuclei_channel_index_secondary="5", channels_to_process=selection)]
        assert any("the data has 4 channel(s) (C0-C3), so preprocessing writes no C5" in m for m in absent), selection
        assert any("reads nuclei from C6" in m for m in absent), selection

    (elsewhere,) = errors(seg_nuclei_input_source="Fixed Offset Corrected")
    assert (
        "C4, which preprocessing writes only to preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised;"
        in (elsewhere.message)
    )
    (fix,) = elsewhere.fixes
    assert (fix.key, fix.value) == ("seg_nuclei_input_source", "Fixed Offset + Attenuation + Denoised")


def test_a_denoise_selection_that_leaves_the_merge_without_its_inputs_is_caught(raw):
    """The merge combines the nuclei channels in the denoised folder, which holds what denoise_channels selects.
    Preprocessing adds both nuclei channels to a list of indices; denoise fails on 'none' or 'C0' and denoises
    at most C0 for an empty value, so the merged channel is never written there."""

    def run(value):
        params = _ready({"raw": raw, **DUAL_NUCLEI, "denoise_channels": value})
        return preflight(params, ["preprocess", "segment"], required={})

    for value in ("none", "C0", ""):
        report = run(value)
        assert 4 not in report.chain[3].channels, value
        assert any("leaves the dual nuclei merge without its inputs" in m for m in _errors(report, "preprocess")), value
    for value in ("all", "0", "[0]", "3"):
        assert run(value).ok, value


def test_label_free_segmentation_from_defaults_is_flagged_with_its_fixes(raw, tmp_path):
    """The real-session failure: label-free + segmentation configured without the GUI pages."""
    models = tmp_path / "models" / "nuclei"
    models.mkdir(parents=True)
    params = {
        **DEFAULTS,
        "raw": raw,
        "label_free_enabled": "True",
        "label_free_model_dir": str(models.parent),
        "seg_nuclei_input_source": "Label-Free",
    }
    report = preflight(params, ["preprocess", "segment"], metadata=META, required=NO_REQUIRED)
    assert not report.ok
    (issue,) = [i for i in report.issues if "lf_nuclei_channel_index" in i.message]
    assert issue.stage == "segment"
    assert {f.key: f.value for f in issue.fixes} == {"channel_count": "2", "lf_nuclei_channel_index": "2"}

    fixed = {**params, **{f.key: f.value for f in report.fixes()}}
    after = preflight(fixed, ["preprocess", "segment"], metadata=META, required=NO_REQUIRED)
    assert after.ok, after.to_dict()
    assert [p.folder for p in after.chain][-1] == "segmented/LabelFree_3d_flows"


def test_a_source_no_step_writes_is_caught_and_pointed_at_one_that_will_exist(raw):
    denoised = {"raw": raw, "seg_nuclei_input_source": "Raw Denoised"}
    report = preflight(_ready(denoised), ["preprocess", "segment"], required=NO_REQUIRED)
    (issue,) = report.issues
    assert "Raw Denoised" in issue.message and "needs denoise_enabled" in issue.message
    assert [(f.key, f.value) for f in issue.fixes] == [("seg_nuclei_input_source", "Raw (no preprocessing)")]
    assert preflight(
        _ready({**denoised, "denoise_enabled": "True"}), ["preprocess", "segment"], required=NO_REQUIRED
    ).ok


def test_an_auto_source_reads_the_folder_the_enabled_preprocessing_writes(raw):
    """auto (the registry default, #815) is resolved the way bfs batch resolves it, never read as a folder name."""

    def segmented(params):
        report = preflight(_ready({"raw": raw, **params}), ["preprocess", "segment"], required=NO_REQUIRED)
        assert report.ok, report.to_dict()
        return [p.folder for p in report.chain if p.stage == "segment"]

    assert DEFAULTS["seg_nuclei_input_source"] == DEFAULTS["seg_cell_input_source"] == "auto"
    assert segmented({}) == ["segmented/Raw_3d_flows"]
    assert segmented({"denoise_enabled": "True"}) == ["segmented/Raw_Denoised_3d_flows"]
    # The cell source never reads the denoised folder; Raw is written, so cell segmentation is fine.
    assert segmented({"denoise_enabled": "True", "seg_run_cyto": "True", "cyto_channel_index": "0"}) == [
        "segmented/Raw_Denoised_3d_flows"
    ]


def test_the_nuclei_channel_must_be_in_the_folder_segmentation_reads(raw):
    params = _ready({"raw": raw, "seg_nuclei_input_source": "Raw (no preprocessing)", "channels_to_process": "0"})
    assert any(
        "C1 in preprocessed/Raw" in m for m in _errors(preflight(params, ["preprocess", "segment"], required={}))
    )


def test_an_unset_fluorescent_nuclei_channel_lists_the_choices(raw):
    params = _ready({"raw": raw, "denoise_enabled": "True", "nuclei_channel_index": "", "ch0_name": "BF"})
    (message,) = _errors(preflight(params, ["preprocess", "segment"], required={}))
    assert "Choose the channel that holds the nuclei (C0=BF, C1=?)" in message


def test_unknown_z_calibration_blocks_segmentation_and_tracking_with_metadata_fixes(raw):
    params = _ready(
        {"raw": raw, "denoise_enabled": "True", "voxel_xy_um": "", "voxel_z_um": "", "anisotropy_ratio": ""}
    )
    report = preflight(params, ["preprocess", "segment", "track"], metadata=META, required={})
    assert len(_errors(report, "segment")) == 1 and len(_errors(report, "track")) == 1
    assert {f.key for f in report.fixes()} >= {"voxel_xy_um", "voxel_z_um", "anisotropy_ratio"}
    assert "\n" not in _errors(report, "track")[0]


def test_tracking_needs_masks_from_this_run_or_on_disk(raw, tmp_path):
    params = _ready({"raw": raw})
    assert any("Tracking needs segmentation masks" in m for m in _errors(preflight(params, ["track"], required={})))
    (tmp_path / "segmented").mkdir()
    assert preflight(params, ["track"], project_root=tmp_path, required={}).ok
    physical = preflight({**params, "track_physical_units": "True", "voxel_xy_um": ""}, ["track"], required={})
    assert any("track_physical_units" in m for m in _errors(physical))


def test_structure_segmentation_needs_a_written_source_and_a_channel(raw):
    params = _ready({"raw": raw, "denoise_enabled": "True", "seg_structure_enable": "True"})
    params["seg_structure_channel_index"] = ""
    errors = _errors(preflight(params, ["preprocess", "segment"], required={}))
    assert any("no channel is chosen" in m for m in errors)
    ok = {**params, "seg_structure_channels": "H2B", "ch1_name": "H2B"}
    assert preflight(ok, ["preprocess", "segment"], required={}).ok
    elsewhere = {**ok, "seg_structure_input_source": "Black Ref Subtracted"}
    assert any(
        "bfs batch would skip structure" in m
        for m in _errors(preflight(elsewhere, ["preprocess", "segment"], required={}))
    )


def test_a_cell_only_run_still_needs_the_nuclei_channel_bfs_batch_resolves(raw):
    """bfs batch resolves the nuclei channel even with seg_run_nuclei off, so the preflight must flag it."""
    params = _ready({"raw": raw, "denoise_enabled": "True", "seg_run_nuclei": "False", "seg_run_cyto": "True"})
    params.update(nuclei_channel_index="", seg_cell_input_source="Raw Denoised", cyto_channel_index="0")
    errors = _errors(preflight(params, ["preprocess", "segment"], required={}))
    assert any("Missing required processing_parameters.csv value for nuclei_channel_index" in m for m in errors)


def test_segmenting_without_preprocessed_images_says_to_add_preprocess(raw, tmp_path):
    """bfs batch segments the raw input itself when nothing is preprocessed: only a canonical folder works."""
    project = tmp_path / "project"
    project.mkdir()
    (message,) = _errors(preflight(_ready({"raw": raw}), ["segment"], project_root=project, required={}))
    assert "add preprocess to the stages" in message
    canonical = tmp_path / "scene_S0"
    canonical.mkdir()
    (canonical / "scene_S0_C1_T0001.tif").write_bytes(b"x")
    report = preflight(_ready({"raw": str(canonical)}), ["segment"], project_root=project, required={})
    assert report.ok, report.to_dict()
    missing = preflight(
        _ready({"raw": str(canonical), "nuclei_channel_index": ""}), ["segment"], project_root=project, required={}
    )
    assert any("nuclei_channel_index" in m for m in _errors(missing))


def test_cell_segmentation_checks_its_own_source(raw):
    params = _ready(
        {
            "raw": raw,
            "denoise_enabled": "True",
            "seg_run_cyto": "True",
            "seg_cell_input_source": "Fixed Offset Corrected",
        }
    )
    report = preflight(params, ["preprocess", "segment"], required={})
    assert any("seg_cell_input_source 'Fixed Offset Corrected'" in m for m in _errors(report))
    assert any("cyto_channel_index is empty" in i.message for i in report.issues if i.severity == "warning")


def test_the_input_must_exist_and_a_single_tiff_is_read_as_its_folder(tmp_path):
    assert any("raw is empty" in m for m in _errors(preflight({**DEFAULTS}, ["preprocess"], required={})))
    missing = preflight({**DEFAULTS, "raw": str(tmp_path / "gone.nd2")}, ["preprocess"], required={})
    assert any("does not exist" in m for m in _errors(missing))
    tiff = tmp_path / "plate" / "a.ome.tif"
    tiff.parent.mkdir()
    tiff.write_bytes(b"x")
    (issue,) = preflight({**DEFAULTS, "raw": str(tiff)}, ["preprocess"], required={}).issues
    assert [(f.key, f.value) for f in issue.fixes] == [("raw", str(tiff.parent))]
    file_list = preflight({**DEFAULTS, "input_mode": "CSV File of Paths"}, ["preprocess"], required={})
    assert any("file_list_csv is empty" in m for m in _errors(file_list))


def test_a_selection_of_absent_channels_stages_nothing_from_a_tiff_folder(raw, tmp_path):
    """ND2/CZI extraction extracts every channel when no selected channel is in range, but TIFF staging
    (stage_tiff_folder_to_canonical) stages none, so preprocessing would write no images."""

    def folder(name, pattern):
        path = tmp_path / name
        path.mkdir()
        for c in range(4):
            (path / pattern.format(c=c)).write_bytes(b"x")
        return str(path)

    tiffs = folder("plate", "T001_C{c}.tif")
    selection = {"channel_count": "4", "nuclei_channel_index": "0", "channels_to_process": "[9]"}

    def run(source, **params):
        params = _ready({"raw": source, "nuclei_merge_enabled": "False", **selection, **params})
        return preflight(params, ["preprocess"], required=NO_REQUIRED)

    tiff = run(tiffs)
    assert [p.channels for p in tiff.chain] == [()]
    (error,) = _errors(tiff, "preprocess")
    assert f"channels_to_process=[9] keeps none of the channels the TIFF folder {tiffs} holds (C0-C3)" in error
    nd2 = run(raw)
    assert nd2.ok, nd2.to_dict()
    assert [p.channels for p in nd2.chain] == [(0, 1, 2, 3)]
    # The dual nuclei injection still comes first, so staging keeps both nuclei channels for the merge.
    dual = run(tiffs, nuclei_merge_enabled="True", nuclei_channel_index_secondary="1")
    assert dual.ok, dual.to_dict()
    assert [p.channels for p in dual.chain] == [(0, 1, 4)]
    # Label-free adds its brightfield channel before staging, but only to a bare list: '9' stages C2 alone
    # and '[9]' still stages nothing, unless the dual nuclei injection, which runs first, wrote the list bare.
    lf = {"label_free_enabled": "True", "bf_channel_index": "2"}

    def staged(**params):
        return planned_preprocess_outputs({**DEFAULTS, "raw": tiffs, **selection, **lf, **params})[0].channels

    assert staged(channels_to_process="9") == (2,)
    assert staged() == ()
    assert any("channels_to_process=[9] keeps none" in m for m in _errors(run(tiffs, **lf), "preprocess"))
    assert staged(nuclei_merge_enabled="True", nuclei_channel_index_secondary="1") == (0, 1, 2, 6)
    # A canonical folder is not staged at all.
    canonical = {**DEFAULTS, **selection, "raw": folder("staged", "acq_S0_C{c}_T0001.tif")}
    assert planned_preprocess_outputs(canonical)[0].channels == (0, 1, 2, 3)


def test_label_free_models_must_be_where_bfs_batch_looks(raw, tmp_path, monkeypatch):
    params = {**DEFAULTS, "raw": raw, "label_free_enabled": "True", "channel_count": "2"}
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(tmp_path)
    assert any(
        "finds no models" in m for m in _errors(preflight(params, ["preprocess"], project_root=project, required={}))
    )
    # The GUI's working directory has them, but bfs batch runs in the project folder.
    (tmp_path / "models" / "labelfree" / "nuclei").mkdir(parents=True)
    report = preflight(params, ["preprocess"], project_root=project, required={})
    assert [(f.key, f.value) for f in report.fixes()] == [
        ("label_free_model_dir", str(tmp_path / "models" / "labelfree"))
    ]
    (project / "models" / "labelfree" / "cell").mkdir(parents=True)
    assert preflight(params, ["preprocess"], project_root=project, required={}).ok


def test_required_values_discovered_from_the_cli_are_checked_and_unknown_stages_refused(raw):
    report = preflight(
        {**DEFAULTS, "raw": raw, "seg_nuclei_flow_threshold": ""},
        ["preprocess", "bogus"],
        required={"preprocess": {"seg_nuclei_flow_threshold": True, "conditional_key": False}},
    )
    errors = _errors(report)
    assert any("'seg_nuclei_flow_threshold' has no value" in m for m in errors)
    assert any("Unknown stage(s): bogus" in m for m in errors)
    assert not any("conditional_key" in m for m in errors)


def test_the_discovered_required_values_pass_on_the_registry_defaults(raw):
    report = preflight(_ready({"raw": raw, "denoise_enabled": "True"}), ["preprocess", "segment", "track"])
    assert report.ok, report.to_dict()


def test_a_stale_derived_value_is_reported_once_with_its_fix(raw):
    params = _ready({"raw": raw, "denoise_enabled": "True", "anisotropy_ratio": "3.0769"})
    report = preflight(params, ["preprocess", "segment"], required={})
    assert report.ok
    (warning,) = report.issues
    assert warning.severity == "warning" and [f.key for f in warning.fixes] == ["anisotropy_ratio"]


def test_plugins_without_a_selection_warn_and_the_report_serializes(raw):
    report = preflight(_ready({"raw": raw}), ["plugins"], required={})
    data = report.to_dict()
    assert data["ready"] is True and data["stages"] == ["plugins"]
    assert data["warnings"][0]["stage"] == "plugins" and data["errors"] == [] and data["fixes"] == []


def test_denoise_needs_the_cellpose_3_environment_the_step_would_use(raw, monkeypatch):
    from bfs2.preprocessing import denoise

    monkeypatch.setattr(denoise, "_find_bfs_root_candidates", lambda: [])
    params = _ready({"raw": raw, "denoise_enabled": "True", "cp3_python": ""})
    (message,) = _errors(preflight(params, ["preprocess"], required={}))
    assert "Cellpose 3 environment it runs in was not found (cp3_env_type=venv" in message
    assert preflight({**params, "cp3_env_type": "conda"}, ["preprocess"], required={}).ok
    assert preflight({**params, "denoise_enabled": "False"}, ["preprocess"], required={}).ok


def test_segmenting_on_the_gpu_without_a_cuda_device_is_caught_with_its_fix(raw, monkeypatch):
    """Seen live: the run passed the preflight, then Cellpose failed every file with 'No CUDA GPUs are
    available' because seg_use_gpu was on; the user had turned off pipeline_use_gpu, which does not reach it."""
    monkeypatch.setattr(preflight_module, "cuda_available", lambda: False)
    params = _ready({"raw": raw, "pipeline_use_gpu": "False"})
    report = preflight(params, ["preprocess", "segment"], required=NO_REQUIRED)
    assert any("no CUDA device" in m for m in _errors(report, "segment")), report.to_dict()
    assert {f.key: f.value for f in report.fixes()}.get("seg_use_gpu") == "False"
    on_cpu = preflight({**params, "seg_use_gpu": "False"}, ["preprocess", "segment"], required=NO_REQUIRED)
    assert not any("CUDA" in m for m in _errors(on_cpu))
    assert not any("CUDA" in m for m in _errors(preflight(params, ["preprocess"], required=NO_REQUIRED))), (
        "only segmentation needs it"
    )
