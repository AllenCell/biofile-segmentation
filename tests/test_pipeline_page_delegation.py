"""Tests for the Streamlit "Run Pipeline" tab delegation to BFS2CLI.

These tests guard against the regression described in
``.claude/plans/deep-jumping-robin.md``: the UI was building its own
``PreprocessRequest`` / ``SegmentationRequest`` / etc. with only a handful of
fields set and ``extra_params=None``, so downstream stages received roughly 26
keys instead of the full processing_parameters.csv. Channel names, CP3 env
settings, and black-reference mode were silently dropped.

The fix has ``run_full_pipeline`` delegate to ``BFS2CLI._run_batch_pipeline`` —
the same code path used by ``bfs batch`` — so headless and UI cannot drift.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest


@pytest.fixture
def sample_params() -> dict[str, str]:
    """A params dict shaped like the one load_params_csv returns for a real project.

    Includes the fields that previously got dropped: channel names, CP3 env,
    and black-reference mode. These must survive the round trip to
    ``_run_batch_pipeline``.
    """
    return {
        "input_mode": "Single Path",
        "raw": "/tmp/fake_input.nd2",
        "pipeline_run_preprocess": "true",
        "pipeline_run_segment": "false",
        "pipeline_run_features": "false",
        "pipeline_run_track": "false",
        "pipeline_run_classify": "false",
        "pipeline_run_postprocess": "false",
        "pipeline_use_gpu": "true",
        "pipeline_continue_on_error": "false",
        # Channel metadata (dropped before the fix)
        "channel_count": "3",
        "ch0_name": "DAPI",
        "ch1_name": "GFP",
        "ch2_name": "RFP",
        "ch3_name": "BF",
        # CP3 env (dropped before the fix)
        "cp3_env_type": "venv",
        "cp3_env_name": "bfs2-cp3",
        "cp3_env_path": "/home/user/envs/bfs2-cp3",
        "cp3_python": "/home/user/envs/bfs2-cp3/bin/python",
        # Black reference (previously defaulted to fixed offset / 100)
        "blackref_enabled": "true",
        "blackref_mode": "image",
        "blackref_pixel_offset": "42",
        "save_raw": "true",
    }


@pytest.mark.unit
def test_compute_enabled_stages_respects_flags(sample_params):
    """Only stages explicitly enabled in params should be returned, in CLI order."""
    from bfs2.ui.streamlit_app.pages.pipeline import _compute_enabled_stages

    params = dict(sample_params)
    params["pipeline_run_preprocess"] = "true"
    params["pipeline_run_segment"] = "true"
    params["pipeline_run_features"] = "false"
    params["pipeline_run_track"] = "true"

    stages = _compute_enabled_stages(params)
    assert stages == ["preprocess", "segment", "track"]


@pytest.mark.unit
def test_compute_enabled_stages_defaults_when_key_missing(sample_params):
    """Missing keys should fall back to the PIPELINE_STAGE_MAPPING defaults."""
    from bfs2.ui.streamlit_app.pages.pipeline import _compute_enabled_stages

    params = {k: v for k, v in sample_params.items() if not k.startswith("pipeline_run_")}
    stages = _compute_enabled_stages(params)
    # Defaults: preprocess, segment, features, track on; classify/postprocess off.
    assert stages == ["preprocess", "segment", "features", "track"]


@pytest.mark.unit
def test_filter_stages_from_continue_beginning_keeps_all():
    from bfs2.ui.streamlit_app.pages.pipeline import _filter_stages_from_continue

    stages = ["preprocess", "segment", "features", "track"]
    assert _filter_stages_from_continue(stages, "beginning") == stages
    assert _filter_stages_from_continue(stages, "last_completed") == stages
    assert _filter_stages_from_continue(stages, "") == stages


@pytest.mark.unit
def test_filter_stages_from_continue_maps_state_name_to_cli():
    from bfs2.ui.streamlit_app.pages.pipeline import _filter_stages_from_continue

    stages = ["preprocess", "segment", "features", "track"]
    # "segmentation" (state name) maps to "segment" (CLI name).
    assert _filter_stages_from_continue(stages, "segmentation") == ["segment", "features", "track"]
    assert _filter_stages_from_continue(stages, "features") == ["features", "track"]
    assert _filter_stages_from_continue(stages, "tracking") == ["track"]


@pytest.mark.unit
def test_filter_stages_from_continue_unknown_stage_keeps_all():
    from bfs2.ui.streamlit_app.pages.pipeline import _filter_stages_from_continue

    stages = ["preprocess", "segment"]
    # Continue_from refers to a stage not in the enabled list; keep everything.
    assert _filter_stages_from_continue(stages, "tracking") == stages
    assert _filter_stages_from_continue(stages, "not_a_stage") == stages


@pytest.mark.unit
def test_build_file_infos_single_path(sample_params):
    """Single Path mode should yield exactly one file_info with the full params."""
    from bfs2.ui.streamlit_app.pages.pipeline import _build_file_infos

    infos = _build_file_infos(sample_params, dataset_paths=None)

    assert len(infos) == 1
    info = infos[0]
    assert info["input_path"] == "/tmp/fake_input.nd2"
    assert info["stem"] == "fake_input"
    assert info["masks_path"] is None
    # CRITICAL: the full CSV must survive
    assert info["params"]["ch2_name"] == "RFP"
    assert info["params"]["cp3_env_path"] == "/home/user/envs/bfs2-cp3"
    assert info["params"]["blackref_mode"] == "image"


@pytest.mark.unit
def test_build_file_infos_single_path_missing_raw(sample_params):
    """Single Path with empty ``raw`` must raise a clear error (not silently default)."""
    from bfs2.ui.streamlit_app.pages.pipeline import _build_file_infos

    params = dict(sample_params)
    params["raw"] = ""
    with pytest.raises(ValueError, match="params\\['raw'\\] is empty"):
        _build_file_infos(params, dataset_paths=None)


@pytest.mark.unit
def test_build_file_infos_csv_of_paths_fans_out(sample_params):
    """CSV File of Paths should yield one file_info per row and propagate per-row metadata."""
    from bfs2.ui.streamlit_app.pages.pipeline import _build_file_infos

    params = dict(sample_params)
    params["input_mode"] = "CSV File of Paths"
    params["file_list_csv"] = "/tmp/file_list.csv"
    dataset = pd.DataFrame(
        {
            "scene_path": ["/data/a.nd2", "/data/b.nd2"],
            "tp_start": [1, 5],
            "tp_end": [10, 20],
            "scene": ["0", "1,2"],
            "br_path": [r"F:\BR\a_dark.nd2", r"F:\BR\b_dark.nd2"],
            "crop_y_min": [388, 400],
            "crop_y_max": [1488, 1500],
            "crop_x_min": [492, 500],
            "crop_x_max": [1364, 1370],
        }
    )

    infos = _build_file_infos(params, dataset)

    assert [i["input_path"] for i in infos] == ["/data/a.nd2", "/data/b.nd2"]
    assert infos[0]["params"]["tp_start"] == "1"
    assert infos[0]["params"]["scene"] == "0"
    assert infos[1]["params"]["tp_end"] == "20"
    assert infos[1]["params"]["scene"] == "1,2"
    # Per-row BR path must override the global br_path so the CLI builder can
    # wire it into PreprocessRequest.black_reference_path.
    assert infos[0]["params"]["br_path"] == r"F:\BR\a_dark.nd2"
    assert infos[1]["params"]["br_path"] == r"F:\BR\b_dark.nd2"
    # Per-row crop coords should also reach the params dict so the orchestrator's
    # _get_scene_crop_region can find them.
    assert infos[0]["params"]["crop_y_min"] == "388"
    assert infos[1]["params"]["crop_x_max"] == "1370"
    # Channel metadata still there for every file.
    assert infos[0]["params"]["ch2_name"] == "RFP"
    assert infos[1]["params"]["cp3_env_path"] == "/home/user/envs/bfs2-cp3"
    # CSV-of-paths mode forces the raw/file_list_csv keys to the list path.
    assert infos[0]["params"]["file_list_csv"] == "/tmp/file_list.csv"
    assert infos[0]["params"]["raw"] == "/tmp/file_list.csv"


@pytest.mark.unit
def test_build_file_infos_per_row_br_path_overrides_global(sample_params):
    """If the global params has a br_path, a per-row br_path on the file-list row wins."""
    from bfs2.ui.streamlit_app.pages.pipeline import _build_file_infos

    params = dict(sample_params)
    params["input_mode"] = "CSV File of Paths"
    params["file_list_csv"] = "/tmp/file_list.csv"
    params["br_path"] = r"F:\BR\global.nd2"
    dataset = pd.DataFrame(
        {
            "scene_path": ["/data/a.nd2", "/data/b.nd2"],
            # row 0 overrides with a per-file BR, row 1 leaves the global in place
            "br_path": [r"F:\BR\per_file_a.nd2", None],
        }
    )

    infos = _build_file_infos(params, dataset)
    assert infos[0]["params"]["br_path"] == r"F:\BR\per_file_a.nd2"
    assert infos[1]["params"]["br_path"] == r"F:\BR\global.nd2"


@pytest.mark.unit
def test_build_file_infos_csv_of_paths_requires_loaded_list(sample_params):
    """CSV mode with no DataFrame loaded must raise, not silently run nothing."""
    from bfs2.ui.streamlit_app.pages.pipeline import _build_file_infos

    params = dict(sample_params)
    params["input_mode"] = "CSV File of Paths"
    with pytest.raises(ValueError, match="no file list is loaded"):
        _build_file_infos(params, dataset_paths=None)
    with pytest.raises(ValueError, match="no file list is loaded"):
        _build_file_infos(params, dataset_paths=pd.DataFrame())


@pytest.mark.unit
def test_build_file_infos_csv_of_paths_rejects_missing_path_column(sample_params):
    """CSV mode with a DataFrame that has no path column must raise with a useful message."""
    from bfs2.ui.streamlit_app.pages.pipeline import _build_file_infos

    params = dict(sample_params)
    params["input_mode"] = "CSV File of Paths"
    dataset = pd.DataFrame({"name": ["a", "b"], "tp_start": [1, 2]})
    with pytest.raises(ValueError, match="missing a path column"):
        _build_file_infos(params, dataset)


def _patch_pipeline_common(monkeypatch, pipeline_mod, dataset_paths=None):
    """Install the common monkeypatches used by run_full_pipeline tests.

    Replaces session-state access, completion tracking, and the state log
    module so the pipeline runner can execute without a live Streamlit
    session.
    """

    def fake_get_state(key, default=None):
        if key == "dataset_paths":
            return dataset_paths
        return default

    monkeypatch.setattr(pipeline_mod, "get_state", fake_get_state)
    monkeypatch.setattr(pipeline_mod, "set_state", lambda *_a, **_kw: None)
    # Actions normally call add_completed_stage themselves; the pipeline
    # runner queries is_stage_completed afterwards to decide success. Force
    # both paths to behave as "action succeeded" in tests unless explicitly
    # overridden by the test itself.
    monkeypatch.setattr(pipeline_mod, "add_completed_stage", lambda _stage: None)
    monkeypatch.setattr(pipeline_mod, "is_stage_completed", lambda _stage: True)
    # ... and it reported itself complete during the call: a count that rises on every reading.
    reports = itertools.count()
    monkeypatch.setattr(pipeline_mod, "stage_reports", lambda _stage: next(reports))
    monkeypatch.setattr(pipeline_mod, "save_run_history", lambda *_a, **_kw: None)

    fake_state_module = SimpleNamespace(add_log_message=lambda *_a, **_kw: None)
    monkeypatch.setitem(
        __import__("sys").modules,
        "bfs2.ui.streamlit_app.state",
        fake_state_module,
    )


@pytest.mark.unit
def test_run_full_pipeline_forwards_full_params_to_action(sample_params, tmp_path, monkeypatch):
    """run_full_pipeline must pass the full params dict (not a subset) to the per-stage action.

    Regression test for the bug where the UI dropped channel names / CP3 env
    / blackref mode before the orchestrator saw them. The per-stage action
    functions are the same code path the individual page buttons use, so
    forwarding the full params dict is what keeps the two paths in sync.
    """
    from bfs2.ui.streamlit_app.pages import pipeline as pipeline_mod

    captured: list[dict] = []

    def fake_preprocess_action(params):
        captured.append(params)

    _patch_pipeline_common(monkeypatch, pipeline_mod)
    monkeypatch.setattr(
        pipeline_mod,
        "_stage_action_runners",
        lambda: {"preprocess": fake_preprocess_action},
    )

    with (
        patch.object(pipeline_mod.st, "progress", return_value=MagicMock()),
        patch.object(pipeline_mod.st, "empty", return_value=MagicMock()),
    ):
        pipeline_mod.run_full_pipeline(
            params=sample_params,
            project_root=tmp_path / "project",
            continue_from="beginning",
            force_rerun=False,
        )

    assert len(captured) == 1, f"Expected one action call, got {len(captured)}"
    fwd = captured[0]
    assert fwd["ch0_name"] == "DAPI"
    assert fwd["ch1_name"] == "GFP"
    assert fwd["ch2_name"] == "RFP"
    assert fwd["cp3_env_path"] == "/home/user/envs/bfs2-cp3"
    assert fwd["cp3_env_name"] == "bfs2-cp3"
    assert fwd["blackref_mode"] == "image"
    assert fwd["blackref_pixel_offset"] == "42"
    assert fwd["save_raw"] == "true"


@pytest.mark.unit
def test_run_full_pipeline_does_not_write_csv_to_project_root(sample_params, tmp_path, monkeypatch):
    """After the fix, run_full_pipeline must NOT drop processing_parameters.csv at project root.

    The earlier bug had a line ``save_params_csv(str(project_root / "processing_parameters.csv"))``
    that bypassed the configs/ default and created a stray CSV at the project root.
    """
    from bfs2.ui.streamlit_app.pages import pipeline as pipeline_mod

    class FakeCLI:
        def _run_batch_pipeline(self, **_kwargs):
            return True

    monkeypatch.setattr(pipeline_mod, "get_state", lambda key, default=None: default)
    monkeypatch.setattr(pipeline_mod, "set_state", lambda *_a, **_kw: None)
    monkeypatch.setattr(pipeline_mod, "add_completed_stage", lambda _s: None)
    monkeypatch.setattr(pipeline_mod, "save_run_history", lambda *_a, **_kw: None)

    fake_state_module = SimpleNamespace(add_log_message=lambda *_a, **_kw: None)
    monkeypatch.setitem(
        __import__("sys").modules,
        "bfs2.ui.streamlit_app.state",
        fake_state_module,
    )

    project_root = tmp_path / "project"
    with (
        patch.object(pipeline_mod.st, "progress", return_value=MagicMock()),
        patch.object(pipeline_mod.st, "empty", return_value=MagicMock()),
        patch("bfs2.cli.BFS2CLI", FakeCLI),
    ):
        pipeline_mod.run_full_pipeline(
            params=sample_params,
            project_root=project_root,
            continue_from="beginning",
            force_rerun=False,
        )

    assert not (project_root / "processing_parameters.csv").exists(), (
        "run_full_pipeline should not leave a stray processing_parameters.csv at project root; "
        "it belongs under configs/."
    )


@pytest.mark.unit
def test_cli_preprocess_request_propagates_br_path(sample_params, tmp_path, monkeypatch):
    """BFS2CLI._run_batch_pipeline must wire params['br_path'] into PreprocessRequest.black_reference_path.

    Regression test for the bug where the CLI's inline PreprocessRequest builder
    never read ``br_path`` from the CSV. With black_reference_path=None the
    orchestrator falls back to auto-detecting ``*_BR*`` inside the raw scene
    folder, which fails with ``No black reference files found``.
    """
    from bfs2 import cli as cli_mod

    # Minimum CSV shape required by the preprocess branch's require_param_* calls.
    params = dict(sample_params)
    params["denoise_enabled"] = "false"
    params["blackref_enabled"] = "true"
    params["blackref_mode"] = "image"
    params["blackref_pixel_offset"] = "100"
    params["zatt_enabled"] = "false"
    params["zatt_z_model"] = "exponential"
    params["crop_enabled"] = "false"
    params["crop_percentage"] = "0"
    params["save_raw"] = "true"
    params["br_path"] = r"F:\black_ref\dark_frame.nd2"

    captured: dict = {}

    def fake_run_preprocessing(request, progress_callback=None):
        captured["request"] = request
        return SimpleNamespace(success=True, error_message=None)

    monkeypatch.setattr(cli_mod, "run_preprocessing", fake_run_preprocessing)

    cli_mod.BFS2CLI()._run_batch_pipeline(
        input_path=str(tmp_path / "input.nd2"),
        output_dir=str(tmp_path / "project"),
        stages=["preprocess"],
        params=params,
        gpu=False,
        verbose=False,
    )

    assert "request" in captured, "run_preprocessing was not invoked"
    br = captured["request"].black_reference_path
    assert br == Path(r"F:\black_ref\dark_frame.nd2"), (
        f"black_reference_path did not propagate from params['br_path']; got {br!r}"
    )


@pytest.mark.unit
def test_cli_preprocess_request_empty_br_path_is_none(sample_params, tmp_path, monkeypatch):
    """When params['br_path'] is empty, black_reference_path should be None (not Path(''))."""
    from bfs2 import cli as cli_mod

    params = dict(sample_params)
    params.update(
        {
            "denoise_enabled": "false",
            "blackref_enabled": "false",
            "blackref_mode": "offset",
            "blackref_pixel_offset": "100",
            "zatt_enabled": "false",
            "zatt_z_model": "exponential",
            "crop_enabled": "false",
            "crop_percentage": "0",
            "save_raw": "false",
            "br_path": "",
        }
    )
    captured: dict = {}

    def fake_run_preprocessing(request, progress_callback=None):
        captured["request"] = request
        return SimpleNamespace(success=True, error_message=None)

    monkeypatch.setattr(cli_mod, "run_preprocessing", fake_run_preprocessing)

    cli_mod.BFS2CLI()._run_batch_pipeline(
        input_path=str(tmp_path / "input.nd2"),
        output_dir=str(tmp_path / "project"),
        stages=["preprocess"],
        params=params,
        gpu=False,
        verbose=False,
    )

    assert captured["request"].black_reference_path is None


@pytest.mark.unit
def test_run_full_pipeline_calls_each_action_exactly_once(sample_params, tmp_path, monkeypatch):
    """Preprocess + segment should fire exactly once each, regardless of CSV row count.

    Regression test for the bug where the pipeline runner re-invoked each
    stage once per file_info (which in practice was once per scene), causing
    preprocessing to run ~N times and segmentation to rebuild the model for
    every scene. The per-step page buttons each run their stage once and the
    underlying action iterates scenes internally — the pipeline runner must
    match that shape.
    """
    from bfs2.ui.streamlit_app.pages import pipeline as pipeline_mod

    params = dict(sample_params)
    params["input_mode"] = "CSV File of Paths"
    params["file_list_csv"] = str(tmp_path / "paths.csv")
    params["pipeline_run_preprocess"] = "true"
    params["pipeline_run_segment"] = "true"
    params["pipeline_run_features"] = "false"
    params["pipeline_run_track"] = "false"

    # A realistic multi-scene CSV (24 rows) — the original bug triggered
    # 24 preprocess + 24 segment invocations. Must still be one each.
    dataset = pd.DataFrame({"scene_path": [str(tmp_path / f"s{i}.nd2") for i in range(24)]})

    call_counts = {"preprocess": 0, "segment": 0}

    def fake_preprocess(_params):
        call_counts["preprocess"] += 1

    def fake_segment(_params):
        call_counts["segment"] += 1

    _patch_pipeline_common(monkeypatch, pipeline_mod, dataset_paths=dataset)
    monkeypatch.setattr(
        pipeline_mod,
        "_stage_action_runners",
        lambda: {"preprocess": fake_preprocess, "segment": fake_segment},
    )

    with (
        patch.object(pipeline_mod.st, "progress", return_value=MagicMock()),
        patch.object(pipeline_mod.st, "empty", return_value=MagicMock()),
    ):
        pipeline_mod.run_full_pipeline(
            params=params,
            project_root=tmp_path / "project",
            continue_from="beginning",
            force_rerun=False,
        )

    assert call_counts == {"preprocess": 1, "segment": 1}, (
        f"Each action must be called exactly once even for a {len(dataset)}-row dataset; got {call_counts}"
    )


@pytest.mark.unit
def test_run_full_pipeline_falls_back_to_cli_for_classify(sample_params, tmp_path, monkeypatch):
    """Stages without a per-step action (classify, postprocess) still use _run_batch_pipeline.

    Those pages don't expose a single-call action function, so the pipeline
    runner keeps its per-file fallback for them.
    """
    from bfs2.ui.streamlit_app.pages import pipeline as pipeline_mod

    params = dict(sample_params)
    params["input_mode"] = "CSV File of Paths"
    params["file_list_csv"] = str(tmp_path / "paths.csv")
    params["pipeline_run_preprocess"] = "false"
    params["pipeline_run_segment"] = "false"
    params["pipeline_run_features"] = "false"
    params["pipeline_run_track"] = "false"
    params["pipeline_run_classify"] = "true"

    dataset = pd.DataFrame({"scene_path": [str(tmp_path / "a.nd2"), str(tmp_path / "b.nd2")]})
    cli_stages: list[tuple[str, str]] = []

    class FakeCLI:
        def _run_batch_pipeline(self, **kwargs):
            cli_stages.append((kwargs["stages"][0], Path(kwargs["input_path"]).stem))
            return True

    _patch_pipeline_common(monkeypatch, pipeline_mod, dataset_paths=dataset)
    monkeypatch.setattr(pipeline_mod, "_stage_action_runners", lambda: {})

    with (
        patch.object(pipeline_mod.st, "progress", return_value=MagicMock()),
        patch.object(pipeline_mod.st, "empty", return_value=MagicMock()),
        patch("bfs2.cli.BFS2CLI", FakeCLI),
    ):
        pipeline_mod.run_full_pipeline(
            params=params,
            project_root=tmp_path / "project",
            continue_from="beginning",
            force_rerun=False,
        )

    assert cli_stages == [("classify", "a"), ("classify", "b")], (
        f"classify has no action fn, so should fall back to CLI per-file; got {cli_stages}"
    )
