import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from bfs2.preprocessing.orchestrator import (
    _align_after_row,
    _align_sibling_dirs,
    _build_preprocess_stage_list,
    _channel_name_to_index_map,
    _check_preprocess_stop,
    _denoise_scene_complete,
    _evaluate_scene_skip,
    _parse_channel_filter,
    _parse_tp_count,
    _resolve_expected_scene_indices,
    _run_align_stage,
    _scene_preprocessing_complete,
    run_preprocessing_pipeline,
    scene_crop_origins,
)
from bfs2.utils.stop_flag import StopProcessing


def _finished_tiff(path) -> None:
    """Write a tiny finished TIFF stack: skip-if-exists now opens an existing output before trusting it."""
    import numpy as np
    import tifffile

    tifffile.imwrite(path, np.zeros((2, 4, 4), dtype=np.uint16))


@pytest.mark.unit
def test_check_preprocess_stop_raises_when_requested(monkeypatch):
    """Issue #242: helper raises StopProcessing when the flag is set."""
    seen: dict[str, object] = {}

    def fake_is_stop_requested(project_root):
        seen["project_root"] = project_root
        return True

    monkeypatch.setattr("bfs2.utils.stop_flag.is_stop_requested", fake_is_stop_requested)
    with pytest.raises(StopProcessing):
        _check_preprocess_stop({"_project_root": "/tmp/proj"})
    # Must poll with the SAME project_root the UI wrote the flag to.
    assert seen["project_root"] == "/tmp/proj"


@pytest.mark.unit
def test_check_preprocess_stop_noop_when_not_requested(monkeypatch):
    """Issue #242: helper does nothing when no stop is requested."""
    monkeypatch.setattr("bfs2.utils.stop_flag.is_stop_requested", lambda project_root: False)
    _check_preprocess_stop({"_project_root": "/tmp/proj"})  # must not raise


@pytest.mark.unit
def test_build_preprocess_stage_list_appends_align_after_denoise_when_enabled():
    """The post-denoise align stage is appended LAST, after denoise, when enabled."""
    stages = _build_preprocess_stage_list(
        save_raw=False,
        black_reference=True,
        z_attenuation=True,
        denoise=True,
        align=True,
    )
    assert stages == ["black_reference", "z_attenuation", "denoise", "align"]


@pytest.mark.unit
def test_build_preprocess_stage_list_omits_align_when_disabled():
    """No 'align' stage is scheduled when align is off; extraction replaces black_reference."""
    stages = _build_preprocess_stage_list(
        save_raw=True,
        black_reference=False,
        z_attenuation=False,
        denoise=True,
        align=False,
    )
    assert "align" not in stages
    assert stages == ["save_raw", "extraction", "denoise"]


def _mk_dirs(root: Path, names: list[str]) -> None:
    for n in names:
        (root / n).mkdir(parents=True, exist_ok=True)


@pytest.mark.unit
def test_align_sibling_dirs_matches_the_crop_suffix_in_use(tmp_path):
    """With cropping ON, the _Crop outputs are selected and the denoise dir itself excluded."""
    _mk_dirs(
        tmp_path,
        [
            "Raw_Crop",
            "BROffsetCorrected_Crop",
            "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
            "LabelFree_Crop",
            "Raw",  # non-crop leftovers must not be swept in
            "some_other_folder",
        ],
    )
    dn = tmp_path / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
    got = {d.name for d in _align_sibling_dirs(tmp_path, dn, {"crop_enabled": "True"})}
    assert got == {"Raw_Crop", "BROffsetCorrected_Crop", "LabelFree_Crop"}


@pytest.mark.unit
def test_align_sibling_dirs_still_selects_outputs_when_cropping_is_disabled(tmp_path):
    """Regression: selecting on a literal '_Crop' suffix left every output uncropped (and so with
    mismatched dims) whenever crop_enabled=False. The suffix in use is '' — match that."""
    _mk_dirs(
        tmp_path,
        ["Raw", "BROffsetCorrected", "AttenuationCorrected", "BROffsetCorrected_Denoised", "notes"],
    )
    dn = tmp_path / "BROffsetCorrected_Denoised"
    got = {d.name for d in _align_sibling_dirs(tmp_path, dn, {"crop_enabled": "False"})}
    assert got == {"Raw", "BROffsetCorrected", "AttenuationCorrected"}


@pytest.mark.unit
def test_scene_crop_origins_reads_per_scene_rows_from_the_filelist(tmp_path):
    """Each scene's crop origin comes from its own filelist row, keyed by {stem}_S{scene_index}."""
    csv_path = tmp_path / "filelist.csv"
    csv_path.write_text(
        "path,scene_index,crop_z_min,crop_y_min,crop_x_min\n"
        f"{tmp_path / 'plate.nd2'},0,3,10,20\n"
        f"{tmp_path / 'plate.nd2'},1,4,11,21\n"
    )
    origins = scene_crop_origins({"file_list_csv": str(csv_path)}, tmp_path / "preprocessed", ["plate_S0", "plate_S1"])
    assert origins == {"plate_S0": (3, 10, 20), "plate_S1": (4, 11, 21)}


@pytest.mark.unit
def test_scene_crop_origins_falls_back_to_the_detected_crops_record(tmp_path):
    """A batch re-run skips extraction, so the auto-detected coords never reach params; the durable
    configs/detected_crops.csv record supplies them, matched by file-stem prefix."""
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "detected_crops.csv").write_text(
        "file_stem,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\nplate,2,40,7,700,9,900\n"
    )
    origins = scene_crop_origins({}, tmp_path / "preprocessed", ["plate_S0", "plate_S3", "other_S0"])
    assert origins == {"plate_S0": (2, 7, 9), "plate_S3": (2, 7, 9)}


@pytest.mark.unit
def test_scene_crop_origins_is_empty_without_any_crop_record(tmp_path):
    """An uncropped project yields no origins — nothing needs rebasing."""
    assert scene_crop_origins({}, tmp_path / "preprocessed", ["plate_S0"]) == {}


@pytest.mark.unit
def test_align_after_row_runs_alignment_and_records_the_stage(tmp_path):
    """The sequential per-file path must apply alignment too (it used to skip it entirely)."""
    called: dict[str, object] = {}

    def fake_align(output_dir, file_params, **kwargs):
        called["output_dir"] = output_dir
        called["file_stem"] = kwargs.get("file_stem")
        return {"scenes_aligned": 1}

    with patch("bfs2.preprocessing.orchestrator._run_align_stage", fake_align):
        out = _align_after_row(
            {"success": True, "stages_run": ["extraction", "denoise"]},
            output_dir=tmp_path,
            file_params={"align_enabled": "True"},
            z_attenuation=False,
            black_reference=True,
            black_reference_mode="image",
            file_stem="plate",
        )
    assert called["file_stem"] == "plate"
    assert out["stages_run"] == ["extraction", "denoise", "align"]
    assert out["success"] is True


@pytest.mark.unit
def test_align_after_row_skips_when_disabled_or_row_failed(tmp_path):
    """No alignment when align_enabled is off, or when the row itself failed."""
    with patch("bfs2.preprocessing.orchestrator._run_align_stage") as spy:
        disabled = _align_after_row(
            {"success": True, "stages_run": []},
            output_dir=tmp_path,
            file_params={"align_enabled": "False"},
            z_attenuation=False,
            black_reference=False,
            black_reference_mode="image",
            file_stem="plate",
        )
        failed = _align_after_row(
            {"success": False, "error": "boom"},
            output_dir=tmp_path,
            file_params={"align_enabled": "True"},
            z_attenuation=False,
            black_reference=False,
            black_reference_mode="image",
            file_stem="plate",
        )
    spy.assert_not_called()
    assert disabled["stages_run"] == []
    assert failed["error"] == "boom"


@pytest.mark.unit
def test_align_after_row_reports_alignment_failure_on_the_row(tmp_path):
    """An alignment error fails the row (with context) instead of aborting the whole batch."""
    with patch("bfs2.preprocessing.orchestrator._run_align_stage", side_effect=ValueError("no origin")):
        out = _align_after_row(
            {"success": True, "stages_run": ["denoise"]},
            output_dir=tmp_path,
            file_params={"align_enabled": "True"},
            z_attenuation=False,
            black_reference=False,
            black_reference_mode="image",
            file_stem="plate",
        )
    assert out["success"] is False
    assert "no origin" in out["error"]


@pytest.mark.unit
def test_channel_name_to_index_map_resolves_ch_name_rows():
    """ch{i}_name params rows map lower-cased channel names to their _C{idx}_ TIFF index."""
    params = {
        "ch0_name": "TL",
        "ch1_name": "488",
        "ch2_name": "",  # blank names are ignored
        "denoise_enabled": "True",
    }
    assert _channel_name_to_index_map(params) == {"tl": 0, "488": 1}


@pytest.mark.unit
def test_run_preprocessing_pipeline_aborts_when_stop_requested(tmp_path, monkeypatch):
    """Issue #242: a pre-requested stop aborts the run before heavy work."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _finished_tiff(input_dir / "sample_C0_T0001.tif")
    output_dir = tmp_path / "output"

    monkeypatch.setattr("bfs2.utils.stop_flag.is_stop_requested", lambda project_root: True)

    result = run_preprocessing_pipeline(
        input_path=input_dir,
        output_dir=output_dir,
        denoise=True,
        black_reference=False,
        z_attenuation=False,
    )

    assert result["success"] is False
    assert result.get("stopped") is True
    assert "stopped by user request" in result["error"].lower()


@pytest.mark.unit
def test_run_preprocessing_pipeline_uses_project_root_for_stop(tmp_path, monkeypatch):
    """Issue #242: explicit project_root is the one consulted by the stop poll."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _finished_tiff(input_dir / "sample_C0_T0001.tif")
    output_dir = tmp_path / "proj" / "preprocessed"
    project_root = tmp_path / "proj"

    polled: list[object] = []

    def fake_is_stop_requested(pr):
        polled.append(pr)
        return True

    monkeypatch.setattr("bfs2.utils.stop_flag.is_stop_requested", fake_is_stop_requested)

    run_preprocessing_pipeline(
        input_path=input_dir,
        output_dir=output_dir,
        denoise=True,
        black_reference=False,
        z_attenuation=False,
        project_root=project_root,
    )

    assert str(project_root) in [str(p) for p in polled]


def test_run_preprocessing_pipeline_fails_when_denoise_returns_nonzero(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _finished_tiff(input_dir / "sample_C0_T0001.tif")
    output_dir = tmp_path / "output"

    with patch("bfs2.preprocessing.denoise.denoise_cp3", return_value=(1, output_dir / "Raw_Denoised")):
        result = run_preprocessing_pipeline(
            input_path=input_dir,
            output_dir=output_dir,
            denoise=True,
            black_reference=False,
            z_attenuation=False,
        )

    assert result["success"] is False
    assert "Denoising failed" in result["error"]


def test_run_preprocessing_pipeline_fails_when_denoise_produces_no_tiffs(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _finished_tiff(input_dir / "sample_C0_T0001.tif")
    output_dir = tmp_path / "output"
    denoised_dir = output_dir / "Raw_Denoised"
    denoised_dir.mkdir(parents=True, exist_ok=True)

    with patch("bfs2.preprocessing.denoise.denoise_cp3", return_value=(0, denoised_dir)):
        result = run_preprocessing_pipeline(
            input_path=input_dir,
            output_dir=output_dir,
            denoise=True,
            black_reference=False,
            z_attenuation=False,
        )

    assert result["success"] is False
    assert "produced no TIFF outputs" in result["error"]


# --- _denoise_scene_complete tests ---


@pytest.mark.unit
def test_denoise_scene_complete_false_when_output_dir_missing(tmp_path):
    """Test that _denoise_scene_complete returns False when output_dir does not exist."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _finished_tiff(input_dir / "C0_T0001.tif")
    output_dir = tmp_path / "nonexistent_output"

    assert _denoise_scene_complete(input_dir, output_dir, {}) is False


@pytest.mark.unit
def test_denoise_scene_complete_true_when_all_outputs_exist(tmp_path):
    """Test that _denoise_scene_complete returns True when every input tif has an output."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    for name in ["C0_T0001.tif", "C0_T0002.tif"]:
        (input_dir / name).write_bytes(b"")
        (output_dir / name).write_bytes(b"")

    assert _denoise_scene_complete(input_dir, output_dir, {}) is True


@pytest.mark.unit
def test_denoise_scene_complete_false_when_output_incomplete(tmp_path):
    """Test that _denoise_scene_complete returns False when any input tif is missing from output."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    _finished_tiff(input_dir / "C0_T0001.tif")
    _finished_tiff(input_dir / "C0_T0002.tif")
    _finished_tiff(output_dir / "C0_T0001.tif")  # Only first output exists

    assert _denoise_scene_complete(input_dir, output_dir, {}) is False


@pytest.mark.unit
def test_denoise_scene_complete_no_input_tifs_no_tp_range(tmp_path):
    """Test fallback for non-TIFF input with no tp_range — checks for any output .tif."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    # No .tif files in input (e.g. .nd2 or .czi)
    (input_dir / "sample.nd2").write_bytes(b"")

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _finished_tiff(output_dir / "C0_T0001.tif")

    assert _denoise_scene_complete(input_dir, output_dir, {}) is True


@pytest.mark.unit
def test_denoise_scene_complete_no_input_tifs_empty_output(tmp_path):
    """Test fallback for non-TIFF input with empty output dir returns False."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    # No output tifs

    assert _denoise_scene_complete(input_dir, output_dir, {}) is False


@pytest.mark.unit
def test_denoise_scene_complete_tiff_input_returns_false_for_empty_output(tmp_path):
    """Test that TIFF input with missing outputs returns False."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    _finished_tiff(input_dir / "C0_T0001.tif")
    # No corresponding output

    assert _denoise_scene_complete(input_dir, output_dir, {}) is False


# --- _parse_channel_filter / _parse_tp_count tests ---


@pytest.mark.unit
def test_parse_channel_filter_returns_none_when_unset_or_all():
    assert _parse_channel_filter({}) is None
    assert _parse_channel_filter({"channels_to_process": "all"}) is None
    assert _parse_channel_filter({"channels_to_process": ""}) is None


@pytest.mark.unit
def test_parse_channel_filter_handles_bracketed_csv():
    assert _parse_channel_filter({"channels_to_process": "[0, 1, 3]"}) == {0, 1, 3}
    assert _parse_channel_filter({"channels_to_process": "0,1,3"}) == {0, 1, 3}


@pytest.mark.unit
def test_parse_channel_filter_returns_none_on_unparseable():
    assert _parse_channel_filter({"channels_to_process": "abc"}) is None


@pytest.mark.unit
def test_parse_tp_count_defaults_to_one():
    assert _parse_tp_count({}) == 1
    assert _parse_tp_count({"tp_range": ""}) == 1
    assert _parse_tp_count({"tp_range": "garbage"}) == 1


@pytest.mark.unit
def test_parse_tp_count_inclusive_range():
    assert _parse_tp_count({"tp_range": "1-1"}) == 1
    assert _parse_tp_count({"tp_range": "1-3"}) == 3
    assert _parse_tp_count({"timepoint_range": "2-5"}) == 4


# --- _scene_preprocessing_complete tests ---


@pytest.mark.unit
def test_scene_preprocessing_complete_missing_dir(tmp_path):
    complete, reason = _scene_preprocessing_complete(tmp_path / "ghost", channels=None)
    assert complete is False
    assert "does not exist" in reason


@pytest.mark.unit
def test_scene_preprocessing_complete_no_tifs(tmp_path):
    sd = tmp_path / "sample_S0"
    sd.mkdir()
    complete, reason = _scene_preprocessing_complete(sd, channels=None)
    assert complete is False
    assert "no *.tif" in reason


@pytest.mark.unit
def test_scene_preprocessing_complete_legacy_any_tif(tmp_path):
    sd = tmp_path / "sample_S0"
    sd.mkdir()
    _finished_tiff(sd / "sample_S0_C0_T0001.tif")
    complete, _ = _scene_preprocessing_complete(sd, channels=None)
    assert complete is True


@pytest.mark.unit
def test_scene_preprocessing_complete_all_channels_present(tmp_path):
    sd = tmp_path / "sample_S0"
    sd.mkdir()
    for ch in (0, 1, 3):
        _finished_tiff(sd / f"sample_S0_C{ch}_T0001.tif")
    complete, reason = _scene_preprocessing_complete(sd, channels={0, 1, 3}, tp_count=1)
    assert complete is True
    assert "all expected channels present" in reason


@pytest.mark.unit
def test_scene_preprocessing_complete_missing_channel(tmp_path):
    sd = tmp_path / "sample_S0"
    sd.mkdir()
    _finished_tiff(sd / "sample_S0_C0_T0001.tif")
    _finished_tiff(sd / "sample_S0_C1_T0001.tif")
    # Missing C3
    complete, reason = _scene_preprocessing_complete(sd, channels={0, 1, 3}, tp_count=1)
    assert complete is False
    assert "C3_T0001" in reason


@pytest.mark.unit
def test_scene_preprocessing_complete_missing_timepoint(tmp_path):
    sd = tmp_path / "sample_S0"
    sd.mkdir()
    _finished_tiff(sd / "sample_S0_C0_T0001.tif")
    # tp_count=2 expects T0001 and T0002
    complete, reason = _scene_preprocessing_complete(sd, channels={0}, tp_count=2)
    assert complete is False
    assert "C0_T0002" in reason


# --- _evaluate_scene_skip tests ---


@pytest.mark.unit
def test_evaluate_scene_skip_returns_true_when_all_scenes_complete(tmp_path, caplog):
    raw_dir = tmp_path / "Raw_Crop"
    raw_dir.mkdir()
    for s in (0, 1):
        sd = raw_dir / f"sample_S{s}"
        sd.mkdir()
        for ch in (0, 1, 3):
            _finished_tiff(sd / f"sample_S{s}_C{ch}_T0001.tif")

    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.orchestrator"):
        triggered = _evaluate_scene_skip(
            "save_raw",
            raw_dir,
            "sample",
            "0,1",
            {"channels_to_process": "0,1,3"},
            logging.getLogger("bfs2.preprocessing.orchestrator"),
        )
    assert triggered is True
    assert "Skip-if-exists triggered" in caplog.text


@pytest.mark.unit
def test_evaluate_scene_skip_logs_missing_scene(tmp_path, caplog):
    raw_dir = tmp_path / "Raw_Crop"
    raw_dir.mkdir()
    sd = raw_dir / "sample_S0"
    sd.mkdir()
    _finished_tiff(sd / "sample_S0_C0_T0001.tif")
    # S1 is missing entirely

    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.orchestrator"):
        triggered = _evaluate_scene_skip(
            "save_raw",
            raw_dir,
            "sample",
            "0,1",
            {},
            logging.getLogger("bfs2.preprocessing.orchestrator"),
        )
    assert triggered is False
    assert "Skip-if-exists NOT triggered" in caplog.text
    assert "sample_S1" in caplog.text


@pytest.mark.unit
def test_evaluate_scene_skip_logs_missing_channel(tmp_path, caplog):
    raw_dir = tmp_path / "Raw_Crop"
    raw_dir.mkdir()
    sd = raw_dir / "sample_S0"
    sd.mkdir()
    _finished_tiff(sd / "sample_S0_C0_T0001.tif")
    # Missing C1 and C3

    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.orchestrator"):
        triggered = _evaluate_scene_skip(
            "save_raw",
            raw_dir,
            "sample",
            "0",
            {"channels_to_process": "0,1,3"},
            logging.getLogger("bfs2.preprocessing.orchestrator"),
        )
    assert triggered is False
    assert "missing expected channel TIFFs" in caplog.text


@pytest.mark.unit
def test_evaluate_scene_skip_handles_all_scenes(tmp_path, caplog):
    raw_dir = tmp_path / "Raw_Crop"
    raw_dir.mkdir()
    for s in (0, 1):
        sd = raw_dir / f"sample_S{s}"
        sd.mkdir()
        _finished_tiff(sd / f"sample_S{s}_C0_T0001.tif")

    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.orchestrator"):
        triggered = _evaluate_scene_skip(
            "save_raw",
            raw_dir,
            "sample",
            "all",
            {},
            logging.getLogger("bfs2.preprocessing.orchestrator"),
        )
    assert triggered is True


@pytest.mark.unit
def test_evaluate_scene_skip_missing_output_dir_for_all(tmp_path, caplog):
    raw_dir = tmp_path / "Raw_Crop"  # never created
    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.orchestrator"):
        triggered = _evaluate_scene_skip(
            "save_raw",
            raw_dir,
            "sample",
            "all",
            {},
            logging.getLogger("bfs2.preprocessing.orchestrator"),
        )
    assert triggered is False
    assert "output dir does not exist" in caplog.text


@pytest.mark.unit
def test_evaluate_scene_skip_uses_absolute_path_in_log(tmp_path, caplog):
    raw_dir = tmp_path / "Raw_Crop"
    raw_dir.mkdir()
    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.orchestrator"):
        _evaluate_scene_skip(
            "save_raw",
            raw_dir,
            "sample",
            "0",
            {},
            logging.getLogger("bfs2.preprocessing.orchestrator"),
        )
    # The diagnostic log should contain the absolute path so users can verify location.
    assert str(raw_dir.resolve()) in caplog.text or str(raw_dir) in caplog.text


@pytest.mark.unit
def test_evaluate_scene_skip_with_expected_indices_rejects_partial(tmp_path, caplog):
    """Prior partial run left only S0; expected_scene_indices=[0,1,2] must NOT skip."""
    raw_dir = tmp_path / "Raw_Crop"
    raw_dir.mkdir()
    sd = raw_dir / "sample_S0"
    sd.mkdir()
    _finished_tiff(sd / "sample_S0_C0_T0001.tif")

    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.orchestrator"):
        triggered = _evaluate_scene_skip(
            "save_raw",
            raw_dir,
            "sample",
            "all",
            {},
            logging.getLogger("bfs2.preprocessing.orchestrator"),
            expected_scene_indices=[0, 1, 2],
        )
    assert triggered is False
    assert "sample S1" in caplog.text or "sample_S1" in caplog.text


@pytest.mark.unit
def test_evaluate_scene_skip_with_expected_indices_accepts_complete(tmp_path):
    raw_dir = tmp_path / "Raw_Crop"
    raw_dir.mkdir()
    for s in (0, 1, 2):
        sd = raw_dir / f"sample_S{s}"
        sd.mkdir()
        _finished_tiff(sd / f"sample_S{s}_C0_T0001.tif")

    triggered = _evaluate_scene_skip(
        "save_raw",
        raw_dir,
        "sample",
        "all",
        {},
        logging.getLogger("bfs2.preprocessing.orchestrator"),
        expected_scene_indices=[0, 1, 2],
    )
    assert triggered is True


@pytest.mark.unit
def test_evaluate_scene_skip_with_empty_expected_indices_returns_false(tmp_path, caplog):
    raw_dir = tmp_path / "Raw_Crop"
    raw_dir.mkdir()
    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.orchestrator"):
        triggered = _evaluate_scene_skip(
            "save_raw",
            raw_dir,
            "sample",
            "all",
            {},
            logging.getLogger("bfs2.preprocessing.orchestrator"),
            expected_scene_indices=[],
        )
    assert triggered is False


@pytest.mark.unit
def test_resolve_expected_scene_indices_parses_explicit_list(tmp_path):
    result = _resolve_expected_scene_indices(
        "0,2,4",
        str(tmp_path / "fake.nd2"),
        logging.getLogger("bfs2.preprocessing.orchestrator"),
    )
    assert result == [0, 2, 4]


@pytest.mark.unit
def test_resolve_expected_scene_indices_returns_none_on_unreadable_all(tmp_path):
    # "all" needs to open source metadata; a nonexistent path returns None.
    result = _resolve_expected_scene_indices(
        "all",
        str(tmp_path / "does-not-exist.nd2"),
        logging.getLogger("bfs2.preprocessing.orchestrator"),
    )
    assert result is None


@pytest.mark.unit
def test_resolve_expected_scene_indices_returns_none_on_unparseable(tmp_path):
    result = _resolve_expected_scene_indices(
        "not,a,number",
        str(tmp_path / "fake.nd2"),
        logging.getLogger("bfs2.preprocessing.orchestrator"),
    )
    assert result is None


@pytest.mark.unit
def test_z_attenuation_passthrough_pins_inner_scheduler_to_assigned_gpu(tmp_path):
    """When the outer orchestrator assigns a GPU, the inner z-attenuation
    scheduler must be pinned to that single device. Otherwise every concurrent
    scene spawns an inner multi-GPU pool across all GPUs, which races on both
    devices' memory pools and surfaces as cudaErrorIllegalAddress."""
    from bfs2.preprocessing.orchestrator import _run_z_attenuation_or_passthrough

    scene_dir = tmp_path / "input" / "scene_S1"
    scene_dir.mkdir(parents=True)
    _finished_tiff(scene_dir / "sample_C0_T0001.tif")
    za_output = tmp_path / "output"
    za_output.mkdir()

    with (
        patch("bfs2.preprocessing.orchestrator._is_single_z_scene", return_value=False),
        patch("bfs2.preprocessing.z_attenuation.run_z_attenuation_correction") as mock_run,
    ):
        _run_z_attenuation_or_passthrough(
            scene_subdirs=[scene_dir],
            za_output=za_output,
            stage="z_attenuation",
            z_attenuation_model="exp",
            file_params={},
            gpu_device=1,
        )

    mock_run.assert_called_once()
    assert mock_run.call_args.kwargs["gpu_devices"] == [1]


@pytest.mark.unit
def test_z_attenuation_passthrough_falls_back_to_auto_without_gpu_device(tmp_path):
    """CLI / non-orchestrator callers pass gpu_device=None; in that case the
    inner scheduler should keep its default multi-GPU behaviour (``"auto"``)."""
    from bfs2.preprocessing.orchestrator import _run_z_attenuation_or_passthrough

    scene_dir = tmp_path / "input" / "scene_S1"
    scene_dir.mkdir(parents=True)
    _finished_tiff(scene_dir / "sample_C0_T0001.tif")
    za_output = tmp_path / "output"
    za_output.mkdir()

    with (
        patch("bfs2.preprocessing.orchestrator._is_single_z_scene", return_value=False),
        patch("bfs2.preprocessing.z_attenuation.run_z_attenuation_correction") as mock_run,
    ):
        _run_z_attenuation_or_passthrough(
            scene_subdirs=[scene_dir],
            za_output=za_output,
            stage="z_attenuation",
            z_attenuation_model="exp",
            file_params={},
            gpu_device=None,
        )

    mock_run.assert_called_once()
    assert mock_run.call_args.kwargs["gpu_devices"] == "auto"


def test_get_scene_crop_region_empty_params_no_crash():
    """A headless params CSV with blank crop_* entries yields '' here; the fallback
    must skip empty strings rather than int('')-crash (regression)."""
    import logging

    from bfs2.preprocessing.orchestrator import _get_scene_crop_region

    params = {
        "crop_y_min": "",
        "crop_y_max": "",
        "crop_x_min": "",
        "crop_x_max": "",
    }
    # no file_list_csv -> straight to the params fallback
    assert _get_scene_crop_region(0, params, "s3://bucket/x.nd2", logging.getLogger("t")) is None


def test_get_scene_crop_region_valid_params_returns_region():
    """Populated crop coords (incl. 0) are honored by the params fallback."""
    import logging

    from bfs2.preprocessing.orchestrator import _get_scene_crop_region

    params = {"crop_y_min": "0", "crop_y_max": "556", "crop_x_min": "10", "crop_x_max": "621"}
    region = _get_scene_crop_region(0, params, "s3://bucket/x.nd2", logging.getLogger("t"))
    assert region == {"crop_y_min": 0, "crop_y_max": 556, "crop_x_min": 10, "crop_x_max": 621}


def test_offset_crop_region_keeps_a_zero_bound():
    """0 is a legal bound -- the natural value for a crop starting at the top or left edge.

    The old expression filtered on truthiness (``if params.get(k)``), so ``crop_y_min=0`` was
    dropped and a PARTIAL region went downstream. That was harmless only by coincidence:
    ``_crop_stack_to_region`` defaults the mins to 0 as well, so the pixels came out the same.
    It stops being harmless as soon as those defaults change, a consumer needs all four keys,
    or the params are normalised to ints upstream -- a CSV string "0" is truthy and survives,
    an int 0 does not.
    """
    from bfs2.preprocessing.orchestrator import _offset_crop_region

    region = _offset_crop_region({"crop_y_min": 0, "crop_y_max": 556, "crop_x_min": 10, "crop_x_max": 621})
    assert region == {"crop_y_min": 0, "crop_y_max": 556, "crop_x_min": 10, "crop_x_max": 621}


def test_offset_crop_region_treats_blank_and_nan_as_unset():
    """A blank CSV cell and a pandas NaN (a missing file-list column) both mean 'not set'.

    NaN is the subtle one: it is TRUTHY, so the old truthiness filter let it through to
    ``int(nan)``, which raises. It has to be filtered, not converted.
    """
    from bfs2.preprocessing.orchestrator import _offset_crop_region

    assert _offset_crop_region(None) is None
    assert _offset_crop_region({}) is None
    assert _offset_crop_region({"crop_y_min": "", "crop_y_max": "", "crop_x_min": "", "crop_x_max": ""}) is None
    assert _offset_crop_region({"crop_y_min": float("nan"), "crop_y_max": float("nan")}) is None


def test_offset_crop_region_keeps_a_partial_region():
    """Cropping Y and leaving X full is a SUPPORTED configuration: the consumer fills the
    missing bounds from the array extent (mins to 0, maxes to the array shape). Requiring all
    four keys would break it, which is why the all-or-nothing remedy was not taken."""
    from bfs2.preprocessing.orchestrator import _offset_crop_region

    assert _offset_crop_region({"crop_y_min": 0, "crop_y_max": 556}) == {"crop_y_min": 0, "crop_y_max": 556}


def test_get_scene_crop_region_recovers_from_detected_crops_csv(tmp_path):
    """Batch re-run gap: file list + params carry no crop coords, but the auto-detected
    box was persisted to <project>/configs/detected_crops.csv on the first run. The BR
    crop must be recovered from that record so it matches the already-cropped raw."""
    import logging

    from bfs2.preprocessing.orchestrator import _get_scene_crop_region

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "detected_crops.csv").write_text(
        "file_stem,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\nimg,0,151,208,764,201,822\n"
    )
    preprocessed = tmp_path / "preprocessed"
    preprocessed.mkdir()

    # No file_list_csv and blank params -> must fall through to the detected_crops.csv record.
    region = _get_scene_crop_region(0, {}, "/data/img.nd2", logging.getLogger("t"), output_dir=preprocessed)
    assert region == {"crop_y_min": 208, "crop_y_max": 764, "crop_x_min": 201, "crop_x_max": 822}


def test_get_scene_crop_region_detected_crops_no_match_returns_none(tmp_path):
    """A detected_crops.csv without a row for this file yields None (no false crop)."""
    import logging

    from bfs2.preprocessing.orchestrator import _get_scene_crop_region

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "detected_crops.csv").write_text(
        "file_stem,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\nother,0,151,208,764,201,822\n"
    )
    region = _get_scene_crop_region(0, {}, "/data/img.nd2", logging.getLogger("t"), output_dir=tmp_path)
    assert region is None


def test_record_detected_crop_appends_latest_wins(tmp_path):
    """A re-run with a CHANGED crop appends a fresh row so the record reflects the ACTUAL applied
    box (readers take the last row per file_stem), instead of freezing at a stale first-run value.
    Appending (not rewriting) keeps it race-free across parallel scene workers."""
    import csv

    from bfs2.preprocessing.orchestrator import _record_detected_crop

    params = {
        "crop_z_min": 0,
        "crop_z_max": 151,
        "crop_y_min": 208,
        "crop_y_max": 764,
        "crop_x_min": 201,
        "crop_x_max": 822,
    }
    _record_detected_crop(tmp_path, "E9-124_S0", params)
    _record_detected_crop(tmp_path, "E9-124_S0", {**params, "crop_z_max": 305})  # re-run, updated crop
    _record_detected_crop(tmp_path, "E9-125_S0", {**params, "crop_y_min": 210})
    rows = list(csv.DictReader(open(tmp_path / "configs" / "detected_crops.csv")))
    latest = {r["file_stem"]: r for r in rows}  # last-wins, as the readers do
    assert latest["E9-124_S0"]["crop_z_max"] == "305"  # updated, not the stale 151
    assert latest["E9-125_S0"]["crop_y_min"] == "210"


def test_record_detected_crop_skips_when_no_crop(tmp_path):
    from bfs2.preprocessing.orchestrator import _record_detected_crop

    _record_detected_crop(tmp_path, "E9-124_S0", {"crop_y_min": "", "crop_y_max": ""})
    assert not (tmp_path / "configs" / "detected_crops.csv").exists()


def test_record_detected_crop_writes_to_project_root_not_preprocessed(tmp_path):
    """output_dir is <project>/preprocessed; the record must land at <project>/configs/."""
    from bfs2.preprocessing.orchestrator import _record_detected_crop

    preprocessed = tmp_path / "preprocessed"
    preprocessed.mkdir()
    params = {
        "crop_z_min": 0,
        "crop_z_max": 151,
        "crop_y_min": 208,
        "crop_y_max": 764,
        "crop_x_min": 201,
        "crop_x_max": 822,
    }
    _record_detected_crop(preprocessed, "E9-124_S0", params)
    assert (tmp_path / "configs" / "detected_crops.csv").exists()
    assert not (preprocessed / "configs" / "detected_crops.csv").exists()


@pytest.mark.unit
def test_scene_crop_origins_treats_z_as_optional(tmp_path):
    """An XY-only crop leaves crop_z_min blank and the extractor uses z_start=0. Requiring Z here
    would turn a supported filelist into a hard affine-alignment failure."""
    csv_path = tmp_path / "filelist.csv"
    csv_path.write_text(f"path,scene_index,crop_z_min,crop_y_min,crop_x_min\n{tmp_path / 'plate.nd2'},0,,12,34\n")
    origins = scene_crop_origins({"file_list_csv": str(csv_path)}, tmp_path / "preprocessed", ["plate_S0"])
    assert origins == {"plate_S0": (0, 12, 34)}


@pytest.mark.unit
def test_scene_crop_origins_requires_the_xy_coords(tmp_path):
    """A row with no Y/X describes no crop at all — it must not yield a bogus (0,0,0) origin."""
    csv_path = tmp_path / "filelist.csv"
    csv_path.write_text(f"path,scene_index,crop_z_min,crop_y_min,crop_x_min\n{tmp_path / 'plate.nd2'},0,3,,\n")
    assert scene_crop_origins({"file_list_csv": str(csv_path)}, tmp_path / "preprocessed", ["plate_S0"]) == {}


@pytest.mark.unit
def test_run_align_stage_resolves_folders_and_forwards_origins(tmp_path, monkeypatch):
    """End-to-end wiring of the shared align step: denoise folder naming, transform-path lookup,
    sibling selection and per-scene origins all reach the apply helper."""
    out = tmp_path / "preprocessed"
    dn = out / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
    (dn / "plate_S0").mkdir(parents=True)
    (out / "Raw_Crop").mkdir()
    (out / "LabelFree_Crop").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "channel_alignment.json").write_text(
        '{"488": {"type": "affine", "matrix": [[1,0,0,0],[0,1,0,0],[0,0,1,0]], "voxel_um": [1,1,1]}}'
    )
    (tmp_path / "configs" / "detected_crops.csv").write_text(
        "file_stem,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\nplate,1,40,6,600,8,800\n"
    )

    captured: dict = {}

    def fake_apply(denoise_dir, transforms, name_to_idx, **kwargs):
        captured["denoise_dir"] = denoise_dir
        captured["transforms"] = transforms
        captured["kwargs"] = kwargs
        return {"scenes_aligned": 1, "tifs_skipped_shape": 0}

    monkeypatch.setattr("bfs2.preprocessing.channel_alignment.apply_channel_alignment_to_denoise_dir", fake_apply)
    summary = _run_align_stage(
        out,
        {"crop_enabled": "True", "ch0_name": "TL", "ch1_name": "488"},
        z_attenuation=True,
        black_reference=True,
        black_reference_mode="image",
        file_stem="plate",
    )
    assert summary["scenes_aligned"] == 1
    assert captured["denoise_dir"] == dn
    assert "488" in captured["transforms"]
    assert {d.name for d in captured["kwargs"]["also_crop_dirs"]} == {"Raw_Crop", "LabelFree_Crop"}
    # The affine needs the scene's crop origin; it comes from the detected-crops record.
    assert captured["kwargs"]["scene_origins"] == {"plate_S0": (1, 6, 8)}


@pytest.mark.unit
def test_run_align_stage_skips_when_no_transform_file(tmp_path, monkeypatch):
    """A project without configs/channel_alignment.json is a no-op, not an error."""
    monkeypatch.setattr(
        "bfs2.preprocessing.channel_alignment.apply_channel_alignment_to_denoise_dir",
        lambda *a, **k: pytest.fail("should not apply"),
    )
    (tmp_path / "preprocessed").mkdir()
    assert (
        _run_align_stage(
            tmp_path / "preprocessed",
            {},
            z_attenuation=False,
            black_reference=False,
            black_reference_mode="image",
        )
        is None
    )


def _align_project(tmp_path, denoise_folder):
    """A project whose denoise stage wrote `denoise_folder`, plus a transforms JSON."""
    out = tmp_path / "preprocessed"
    (out / denoise_folder / "plate_S0").mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "channel_alignment.json").write_text(
        '{"488": {"type": "translation", "shift": [0,0,0], "voxel_um": [1,1,1]}}'
    )
    return out


@pytest.mark.unit
def test_run_align_stage_honours_denoise_input_source(tmp_path, monkeypatch):
    """The denoise stage renames its output when `denoise_input_source` overrides the auto-detected
    input, so deriving the folder from the black_reference/z_attenuation toggles alone targets a
    folder that was never written. `denoise_input_source` defaults to "raw", not "auto", so this is
    the shipped config rather than an exotic one."""
    out = _align_project(tmp_path, "Raw_Denoised")  # denoise honoured the "raw" override
    captured: dict = {}
    monkeypatch.setattr(
        "bfs2.preprocessing.channel_alignment.apply_channel_alignment_to_denoise_dir",
        lambda denoise_dir, *a, **k: captured.setdefault("dir", denoise_dir) and None or {"scenes_aligned": 1},
    )

    _run_align_stage(
        out,
        {"ch0_name": "TL", "ch1_name": "488", "denoise_input_source": "raw"},
        z_attenuation=False,
        black_reference=True,  # toggles alone would say BROffsetCorrected_Denoised
        black_reference_mode="image",
    )
    assert captured["dir"] == out / "Raw_Denoised"


@pytest.mark.unit
def test_run_align_stage_honours_a_custom_denoise_input_source(tmp_path, monkeypatch):
    """`denoise_input_source="custom"` names the denoise output from the CUSTOM directory's name,
    sniffed through the same ladder. `INPUT_SOURCE_TO_FOLDER` has no "custom" key, so resolving it
    there falls back to the toggle-derived default and targets a folder denoise never wrote."""
    out = _align_project(tmp_path, "BROffsetCorrected_Denoised")
    custom = tmp_path / "BROffsetCorrected_Crop"  # what the user pointed denoise at
    custom.mkdir()
    captured: dict = {}
    monkeypatch.setattr(
        "bfs2.preprocessing.channel_alignment.apply_channel_alignment_to_denoise_dir",
        lambda denoise_dir, *a, **k: captured.setdefault("dir", denoise_dir) and None or {"scenes_aligned": 1},
    )

    _run_align_stage(
        out,
        {
            "ch0_name": "TL",
            "ch1_name": "488",
            "denoise_input_source": "custom",
            "denoise_input_path": str(custom),
        },
        z_attenuation=False,
        black_reference=False,  # toggles alone would say Raw_Denoised
        black_reference_mode="image",
    )
    assert captured["dir"] == out / "BROffsetCorrected_Denoised"


@pytest.mark.unit
def test_run_align_stage_fails_loud_when_the_denoise_output_is_missing(tmp_path, monkeypatch):
    """Alignment is configured but the denoised TIFFs aren't where we looked — name the params that
    decide the folder rather than letting it surface as 'matched ZERO TIFFs'."""
    monkeypatch.setattr(
        "bfs2.preprocessing.channel_alignment.apply_channel_alignment_to_denoise_dir",
        lambda *a, **k: pytest.fail("should not apply"),
    )
    out = _align_project(tmp_path, "Raw_Denoised")
    with pytest.raises(ValueError, match="denoise_input_source"):
        _run_align_stage(
            out,
            {"ch0_name": "TL", "ch1_name": "488"},  # no override -> looks for BROffsetCorrected_Denoised
            z_attenuation=False,
            black_reference=True,
            black_reference_mode="image",
        )


@pytest.mark.unit
def test_run_align_stage_tolerates_blank_csv_values(tmp_path, monkeypatch):
    """`params.get(k, default)` returns the default only when the key is ABSENT. A hand-edited
    processing_parameters.csv row left blank yields "", so int("") raises and Path("") resolves to
    the project root — which exists, so the 'skipping alignment' branch would be bypassed and
    read_text() would raise IsADirectoryError."""
    out = _align_project(tmp_path, "Raw_Denoised")
    captured: dict = {}

    def fake_apply(denoise_dir, transforms, name_to_idx, **kwargs):
        captured.update(kwargs)
        return {"scenes_aligned": 1}

    monkeypatch.setattr("bfs2.preprocessing.channel_alignment.apply_channel_alignment_to_denoise_dir", fake_apply)
    summary = _run_align_stage(
        out,
        {
            "ch0_name": "TL",
            "ch1_name": "488",
            "denoise_input_source": "raw",
            "align_interp_order": "",
            "align_transform_path": "",
        },
        z_attenuation=False,
        black_reference=False,
        black_reference_mode="image",
    )
    assert summary["scenes_aligned"] == 1
    assert captured["interp_order"] == 1  # blank -> the documented default, not a crash
