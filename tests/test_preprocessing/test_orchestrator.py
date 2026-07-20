import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from bfs2.preprocessing.orchestrator import (
    _build_preprocess_stage_list,
    _channel_name_to_index_map,
    _check_preprocess_stop,
    _denoise_scene_complete,
    _evaluate_scene_skip,
    _parse_channel_filter,
    _parse_tp_count,
    _resolve_expected_scene_indices,
    _scene_preprocessing_complete,
    run_preprocessing_pipeline,
)
from bfs2.utils.stop_flag import StopProcessing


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
    (input_dir / "sample_C0_T0001.tif").touch()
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
    (input_dir / "sample_C0_T0001.tif").touch()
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
    (input_dir / "sample_C0_T0001.tif").touch()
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
    (input_dir / "sample_C0_T0001.tif").touch()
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
    (input_dir / "C0_T0001.tif").write_bytes(b"")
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

    (input_dir / "C0_T0001.tif").write_bytes(b"")
    (input_dir / "C0_T0002.tif").write_bytes(b"")
    (output_dir / "C0_T0001.tif").write_bytes(b"")  # Only first output exists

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
    (output_dir / "C0_T0001.tif").write_bytes(b"")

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

    (input_dir / "C0_T0001.tif").write_bytes(b"")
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
    (sd / "sample_S0_C0_T0001.tif").write_bytes(b"")
    complete, _ = _scene_preprocessing_complete(sd, channels=None)
    assert complete is True


@pytest.mark.unit
def test_scene_preprocessing_complete_all_channels_present(tmp_path):
    sd = tmp_path / "sample_S0"
    sd.mkdir()
    for ch in (0, 1, 3):
        (sd / f"sample_S0_C{ch}_T0001.tif").write_bytes(b"")
    complete, reason = _scene_preprocessing_complete(sd, channels={0, 1, 3}, tp_count=1)
    assert complete is True
    assert "all expected channels present" in reason


@pytest.mark.unit
def test_scene_preprocessing_complete_missing_channel(tmp_path):
    sd = tmp_path / "sample_S0"
    sd.mkdir()
    (sd / "sample_S0_C0_T0001.tif").write_bytes(b"")
    (sd / "sample_S0_C1_T0001.tif").write_bytes(b"")
    # Missing C3
    complete, reason = _scene_preprocessing_complete(sd, channels={0, 1, 3}, tp_count=1)
    assert complete is False
    assert "C3_T0001" in reason


@pytest.mark.unit
def test_scene_preprocessing_complete_missing_timepoint(tmp_path):
    sd = tmp_path / "sample_S0"
    sd.mkdir()
    (sd / "sample_S0_C0_T0001.tif").write_bytes(b"")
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
            (sd / f"sample_S{s}_C{ch}_T0001.tif").write_bytes(b"")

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
    (sd / "sample_S0_C0_T0001.tif").write_bytes(b"")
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
    (sd / "sample_S0_C0_T0001.tif").write_bytes(b"")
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
        (sd / f"sample_S{s}_C0_T0001.tif").write_bytes(b"")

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
    (sd / "sample_S0_C0_T0001.tif").write_bytes(b"")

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
        (sd / f"sample_S{s}_C0_T0001.tif").write_bytes(b"")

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
    (scene_dir / "sample_C0_T0001.tif").touch()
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
    (scene_dir / "sample_C0_T0001.tif").touch()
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
