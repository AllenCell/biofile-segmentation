"""A stage run from the Pipeline page must use the params its own page saved.

Regression coverage for the Cellpose model paths silently reverting: the Segment
tab saved a local weights path, ran fine, and the very next pipeline run asked
Cellpose for the *previous workstation's* path -- with the project CSV reverted
underneath it.

Mechanism: every ``run_*_action`` re-collects its page's widgets and saves them
(``batch_update_params(..., save=True)``) before building its request. The
collectors prefer ``st.session_state[key]`` over the params dict because on the
owning page that mirror is the live widget. On the Pipeline page those widgets
never render, so the mirror is a stale snapshot from
``sync_widget_state_from_params`` -- and collecting it wrote the stale value
into both the params dict and the CSV.

``widgets_offscreen()`` marks a cross-page stage invocation so the collectors
read the saved params instead. These tests pin both halves: the on-screen
precedence is unchanged, and the offscreen path can no longer resurrect a mirror.

The other half of "a pipeline run must behave like the per-step buttons" is
``force_rerun()``: the actions re-read the session params and ignore the dict the
pipeline hands them, so "Force Rerun All" reaches the per-stage skip-if-exists
flags through the same run-scoped context rather than by writing to the CSV.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from bfs2.ui.streamlit_app import stage_context, widget_collectors

_OLD_MODEL = r"C:\Users\other.user\BFS\models\segmentation_models\nuclei\H2B_3D_compare_cpdino"
_NEW_MODEL = r"C:\Users\me\BFS\models\segmentation_models\nuclei\H2B_3D_compare_cpdino\weights.pth"


class _FakeSessionState(dict):
    """Minimal stand-in for streamlit's SessionStateProxy (dict-like)."""


def _patched_collector(collect_fn, session: dict, params: dict | None = None):
    fake = _FakeSessionState(session)
    fake.setdefault("params", params if params is not None else {})
    with patch.object(widget_collectors, "st", MagicMock(session_state=fake)):
        return collect_fn()


# --------------------------------------------------------------------------- #
# The flag itself
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_widgets_are_offscreen_defaults_to_false():
    """Outside a stage invocation the live widgets are authoritative, as before."""
    assert stage_context.widgets_are_offscreen() is False


@pytest.mark.unit
def test_widgets_offscreen_sets_and_restores_the_flag():
    with stage_context.widgets_offscreen():
        assert stage_context.widgets_are_offscreen() is True
    assert stage_context.widgets_are_offscreen() is False


@pytest.mark.unit
def test_widgets_offscreen_restores_the_flag_when_the_stage_raises():
    """A failing stage must not leave every later collector reading params."""
    with pytest.raises(RuntimeError):
        with stage_context.widgets_offscreen():
            raise RuntimeError("stage blew up")
    assert stage_context.widgets_are_offscreen() is False


@pytest.mark.unit
def test_widgets_offscreen_nests():
    with stage_context.widgets_offscreen():
        with stage_context.widgets_offscreen():
            assert stage_context.widgets_are_offscreen() is True
        assert stage_context.widgets_are_offscreen() is True
    assert stage_context.widgets_are_offscreen() is False


# --------------------------------------------------------------------------- #
# get_widget_param
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_get_widget_param_prefers_the_live_widget_on_screen():
    """An unsaved edit on the owning page still takes effect."""
    fake = _FakeSessionState({"seg_nuclei_input_source": "Label-Free"})
    params = {"seg_nuclei_input_source": "Raw Denoised"}
    with patch.object(widget_collectors, "st", MagicMock(session_state=fake)):
        value = widget_collectors.get_widget_param(params, "seg_nuclei_input_source", "Raw Denoised")
    assert value == "Label-Free"


@pytest.mark.unit
def test_get_widget_param_uses_saved_params_when_offscreen():
    """The Pipeline page must not inherit the Segment page's stale mirror."""
    fake = _FakeSessionState({"seg_nuclei_input_source": "Label-Free"})
    params = {"seg_nuclei_input_source": "Raw Denoised"}
    with (
        patch.object(widget_collectors, "st", MagicMock(session_state=fake)),
        stage_context.widgets_offscreen(),
    ):
        value = widget_collectors.get_widget_param(params, "seg_nuclei_input_source", "Raw Denoised")
    assert value == "Raw Denoised"


@pytest.mark.unit
def test_get_widget_param_falls_back_to_default_for_an_unset_param():
    fake = _FakeSessionState({})
    with patch.object(widget_collectors, "st", MagicMock(session_state=fake)):
        assert widget_collectors.get_widget_param({}, "seg_use_cropped", False) is False


# --------------------------------------------------------------------------- #
# The model-path regression
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_collect_segment_keeps_the_live_model_selection_on_screen():
    """On the Segment page the selectbox is the freshest value — unchanged behavior."""
    values = _patched_collector(
        widget_collectors.collect_segment_widgets,
        {"seg_model_nuc": _NEW_MODEL},
        params={"seg_model_nuc": _OLD_MODEL},
    )
    assert values["seg_model_nuc"] == _NEW_MODEL


@pytest.mark.unit
def test_collect_segment_uses_saved_model_paths_when_offscreen():
    """The pipeline must run the model the Segment tab saved, not the stale mirror.

    session_state still holds the path this project's CSV was created with on a
    different workstation; the params dict holds what the user just picked and
    saved. Offscreen, the saved value wins — and since the collected values are
    written straight back to the CSV, this is also what stops the pipeline from
    reverting the CSV row.
    """
    values = _patched_collector(
        widget_collectors.collect_segment_widgets,
        {"seg_model_nuc": _OLD_MODEL, "seg_model_cyto": _OLD_MODEL},
        params={"seg_model_nuc": _NEW_MODEL, "seg_model_cyto": _NEW_MODEL},
    )
    with stage_context.widgets_offscreen():
        offscreen = _patched_collector(
            widget_collectors.collect_segment_widgets,
            {"seg_model_nuc": _OLD_MODEL, "seg_model_cyto": _OLD_MODEL},
            params={"seg_model_nuc": _NEW_MODEL, "seg_model_cyto": _NEW_MODEL},
        )
    assert values["seg_model_nuc"] == _OLD_MODEL, "on-screen precedence must be unchanged"
    assert offscreen["seg_model_nuc"] == _NEW_MODEL
    assert offscreen["seg_model_cyto"] == _NEW_MODEL


@pytest.mark.unit
def test_collect_segment_offscreen_still_emits_every_saved_key():
    """Offscreen collection reads params, so a saved key must not be dropped."""
    params = {
        "seg_model_nuc": _NEW_MODEL,
        "seg_run_nuclei": "true",
        "seg_nuclei_method": "3d_flows",
        "cellpose_variant": "nikon1",
    }
    with stage_context.widgets_offscreen():
        values = _patched_collector(widget_collectors.collect_segment_widgets, {}, params=params)
    for key, expected in params.items():
        assert values[key] == expected


@pytest.mark.unit
def test_collect_segment_offscreen_names_the_diverging_keys_in_the_log(caplog):
    """The override must be auditable — a silent one is what hid this for days."""
    with caplog.at_level("INFO", logger="bfs2.ui.streamlit_app.widget_collectors"):
        with stage_context.widgets_offscreen():
            _patched_collector(
                widget_collectors.collect_segment_widgets,
                {"seg_model_nuc": _OLD_MODEL},
                params={"seg_model_nuc": _NEW_MODEL},
            )
    assert "seg_model_nuc" in caplog.text


@pytest.mark.unit
def test_collect_segment_on_screen_logs_nothing(caplog):
    """No log line on the owning page — the mirror is the value being used there."""
    with caplog.at_level("INFO", logger="bfs2.ui.streamlit_app.widget_collectors"):
        _patched_collector(
            widget_collectors.collect_segment_widgets,
            {"seg_model_nuc": _OLD_MODEL},
            params={"seg_model_nuc": _NEW_MODEL},
        )
    assert caplog.text == ""


# --------------------------------------------------------------------------- #
# The same hazard on the other stages
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_collect_load_data_ignores_crop_aliases_when_offscreen():
    """The crop_* aliases only mean something while the Load Data page renders."""
    session = {"crop_roi_channel": [3]}
    params = {"crop_roi_channel": "1", "input_mode": "Single Path"}
    on_screen = _patched_collector(widget_collectors.collect_load_data_widgets, session, params=params)
    with stage_context.widgets_offscreen():
        offscreen = _patched_collector(widget_collectors.collect_load_data_widgets, session, params=params)
    assert on_screen["crop_roi_channel"] == "3"
    assert offscreen["crop_roi_channel"] == "1"


@pytest.mark.unit
def test_collect_preprocess_ignores_channel_checkboxes_when_offscreen():
    """The per-channel denoise checkboxes only exist while that page renders."""
    project_root = "project"
    proj_hash = hash(str(Path(project_root))) % 100000
    session = {
        "project_root": project_root,
        f"denoise_ch_{proj_hash}_0": True,
        f"denoise_ch_{proj_hash}_1": True,
    }
    params = {"channel_count": "2", "denoise_channels": "0"}
    on_screen = _patched_collector(widget_collectors.collect_preprocess_widgets, session, params=params)
    with stage_context.widgets_offscreen():
        offscreen = _patched_collector(widget_collectors.collect_preprocess_widgets, session, params=params)
    assert on_screen["denoise_channels"] == "all"
    assert offscreen["denoise_channels"] == "0"


@pytest.mark.unit
def test_collect_track_ignores_phenotype_split_widgets_when_offscreen():
    """pheno_split_* are Track-page widgets with no params row of their own."""
    session = {"pheno_split_preset": "Mitotic -> Interphase", "pheno_split_confidence": 0.75}
    params = {"phenotype_split_confidence": "0.5", "phenotype_split_transitions": "mitotic:interphase"}
    on_screen = _patched_collector(widget_collectors.collect_track_widgets, session, params=params)
    with stage_context.widgets_offscreen():
        offscreen = _patched_collector(widget_collectors.collect_track_widgets, session, params=params)
    assert on_screen["phenotype_split_confidence"] == "0.75"
    assert offscreen["phenotype_split_confidence"] == "0.5"
    assert offscreen["phenotype_split_transitions"] == "mitotic:interphase"


# --------------------------------------------------------------------------- #
# Pipeline wiring
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_run_full_pipeline_invokes_stage_actions_offscreen(tmp_path, monkeypatch):
    """Every per-stage action the pipeline calls must run under the guard."""
    from bfs2.ui.streamlit_app.pages import pipeline as pipeline_mod

    from .test_pipeline_page_delegation import _patch_pipeline_common

    seen: list[bool] = []

    def fake_action(_params):
        seen.append(stage_context.widgets_are_offscreen())

    _patch_pipeline_common(monkeypatch, pipeline_mod)
    monkeypatch.setattr(
        pipeline_mod,
        "_stage_action_runners",
        lambda: {"preprocess": fake_action, "segment": fake_action},
    )

    params = {
        "input_mode": "Single Path",
        "raw": "/tmp/fake.nd2",
        "pipeline_run_preprocess": "true",
        "pipeline_run_segment": "true",
        "pipeline_run_features": "false",
        "pipeline_run_track": "false",
        "pipeline_run_classify": "false",
        "pipeline_run_plugins": "false",
        "pipeline_run_postprocess": "false",
    }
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

    assert seen == [True, True]
    assert stage_context.widgets_are_offscreen() is False


# --------------------------------------------------------------------------- #
# One params file: every read and every write must hit the same CSV
# --------------------------------------------------------------------------- #


def _write_params_csv(path: Path, model: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"Parameter,Value,Stage,Description\nseg_model_nuc,{model},segment,nuclei model\n",
        encoding="utf-8",
    )


def _fake_params_session(cached_csv: Path, project_root: Path) -> _FakeSessionState:
    return _FakeSessionState(
        {
            "params_csv_path": str(cached_csv),
            "params_project_root": str(project_root),
            "project_root": str(project_root),
        }
    )


@pytest.mark.unit
def test_reload_params_from_csv_reads_the_file_the_saves_went_to(tmp_path):
    """A stage reloads what it just saved, not a same-named file under project_root.

    The stage actions save via batch_update_params (cached path) and immediately
    reload; reading the project-root-derived path instead re-read a different
    file whenever an imported or debug-auto-loaded CSV made the two diverge, and
    threw away the values the page had just written.
    """
    from bfs2.ui.streamlit_app import params as params_mod

    cached = tmp_path / "elsewhere" / "processing_parameters.csv"
    project = tmp_path / "project"
    _write_params_csv(cached, "SAVED_HERE")
    _write_params_csv(project / "configs" / "processing_parameters.csv", "STALE_PROJECT_COPY")

    session = _fake_params_session(cached, project)
    with patch.object(params_mod, "st", MagicMock(session_state=session)):
        loaded = params_mod.reload_params_from_csv()

    assert loaded["seg_model_nuc"] == "SAVED_HERE"


@pytest.mark.unit
def test_save_params_csv_simple_writes_the_file_the_saves_went_to(tmp_path):
    """The Pipeline page's Save button must not write to a different CSV."""
    from bfs2.ui.streamlit_app import params as params_mod

    cached = tmp_path / "elsewhere" / "processing_parameters.csv"
    project = tmp_path / "project"
    _write_params_csv(cached, "OLD")
    project_csv = project / "configs" / "processing_parameters.csv"
    _write_params_csv(project_csv, "OLD")

    session = _fake_params_session(cached, project)
    session["params"] = {"seg_model_nuc": "PICKED_ON_THE_SEGMENT_TAB"}
    with patch.object(params_mod, "st", MagicMock(session_state=session)):
        params_mod.save_params_csv_simple()

    assert "PICKED_ON_THE_SEGMENT_TAB" in cached.read_text(encoding="utf-8")
    assert "PICKED_ON_THE_SEGMENT_TAB" not in project_csv.read_text(encoding="utf-8")


@pytest.mark.unit
def test_reload_params_from_csv_reinitialises_after_a_project_switch(tmp_path):
    """A real project change still re-reads the new project's CSV."""
    from bfs2.ui.streamlit_app import params as params_mod

    old_project = tmp_path / "old"
    new_project = tmp_path / "new"
    _write_params_csv(old_project / "configs" / "processing_parameters.csv", "OLD_PROJECT")
    _write_params_csv(new_project / "configs" / "processing_parameters.csv", "NEW_PROJECT")

    session = _fake_params_session(old_project / "configs" / "processing_parameters.csv", old_project)
    session["project_root"] = str(new_project)
    with patch.object(params_mod, "st", MagicMock(session_state=session)):
        loaded = params_mod.reload_params_from_csv()

    assert loaded["seg_model_nuc"] == "NEW_PROJECT"
    assert Path(session["params_csv_path"]) == new_project / "configs" / "processing_parameters.csv"


# --------------------------------------------------------------------------- #
# Force Rerun All
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_apply_force_rerun_is_a_no_op_without_the_flag():
    """An ordinary run must get its own dict back, unchanged and un-copied.

    The actions mutate and pass on what they get (preprocessing writes
    file_list_csv into it, segment hands it to the request as extra_params), so
    handing back a copy on the common path would silently drop those writes.
    """
    params = {"seg_skip_if_exists": "true", "raw": "x.nd2"}
    assert stage_context.apply_force_rerun(params) is params


@pytest.mark.unit
def test_apply_force_rerun_turns_every_skip_flag_off():
    params = {"seg_skip_if_exists": "true", "feat_skip_if_exists": "True", "raw": "x.nd2"}
    with stage_context.force_rerun():
        forced = stage_context.apply_force_rerun(params)
    for key in stage_context.SKIP_IF_EXISTS_KEYS:
        assert forced[key] == "false", key
    assert forced["raw"] == "x.nd2", "unrelated params must survive"


@pytest.mark.unit
def test_apply_force_rerun_writes_absent_keys_too():
    """Absence is not "off": the preprocessing read sites default to True."""
    with stage_context.force_rerun():
        forced = stage_context.apply_force_rerun({})
    assert forced["raw_skip_if_exists"] == "false"
    assert forced["denoise_skip_if_exists"] == "false"
    assert forced["blackref_skip_if_exists"] == "false"
    assert forced["zatt_skip_if_exists"] == "false"


@pytest.mark.unit
def test_apply_force_rerun_does_not_mutate_the_saved_params():
    """The override is for one run — the saved checkbox must not change."""
    params = {"seg_skip_if_exists": "true"}
    with stage_context.force_rerun():
        forced = stage_context.apply_force_rerun(params)
    assert params["seg_skip_if_exists"] == "true"
    assert forced is not params


@pytest.mark.unit
def test_force_rerun_false_leaves_the_flags_alone():
    """`with force_rerun(checkbox_value)` must not force a run when unchecked."""
    with stage_context.force_rerun(False):
        assert stage_context.force_rerun_active() is False
        assert stage_context.apply_force_rerun({"seg_skip_if_exists": "true"})["seg_skip_if_exists"] == "true"


@pytest.mark.unit
def test_apply_force_rerun_active_argument_overrides_the_ambient_flag():
    """The per-file caller passes the answer it already has, in both directions."""
    params = {"seg_skip_if_exists": "true"}
    assert stage_context.apply_force_rerun(params, active=True)["seg_skip_if_exists"] == "false"
    with stage_context.force_rerun():
        assert stage_context.apply_force_rerun(params, active=False) is params


@pytest.mark.unit
def test_force_rerun_restores_the_flag_when_the_stage_raises():
    with pytest.raises(RuntimeError):
        with stage_context.force_rerun():
            raise RuntimeError("stage blew up")
    assert stage_context.force_rerun_active() is False


@pytest.mark.unit
def test_post_overwrite_is_not_forced():
    """Recomputing a mask is not the same as overwriting a published artifact."""
    assert "post_overwrite" not in stage_context.SKIP_IF_EXISTS_KEYS
    with stage_context.force_rerun():
        assert "post_overwrite" not in stage_context.apply_force_rerun({})


@pytest.mark.unit
@pytest.mark.parametrize("force", [True, False])
def test_run_full_pipeline_propagates_force_rerun_to_the_stage_actions(force, tmp_path, monkeypatch):
    """The checkbox must reach the action, which is where the params are loaded."""
    from bfs2.ui.streamlit_app.pages import pipeline as pipeline_mod

    from .test_pipeline_page_delegation import _patch_pipeline_common

    seen: list[dict] = []

    def fake_action(_params):
        # What the action does with its own freshly loaded params.
        seen.append(stage_context.apply_force_rerun({"seg_skip_if_exists": "true"}))

    _patch_pipeline_common(monkeypatch, pipeline_mod)
    monkeypatch.setattr(pipeline_mod, "_stage_action_runners", lambda: {"segment": fake_action})

    params = {
        "input_mode": "Single Path",
        "raw": "/tmp/fake.nd2",
        "pipeline_run_preprocess": "false",
        "pipeline_run_segment": "true",
        "pipeline_run_features": "false",
        "pipeline_run_track": "false",
        "pipeline_run_classify": "false",
        "pipeline_run_plugins": "false",
        "pipeline_run_postprocess": "false",
    }
    with (
        patch.object(pipeline_mod.st, "progress", return_value=MagicMock()),
        patch.object(pipeline_mod.st, "empty", return_value=MagicMock()),
    ):
        pipeline_mod.run_full_pipeline(
            params=params,
            project_root=tmp_path / "project",
            continue_from="beginning",
            force_rerun=force,
        )

    assert len(seen) == 1
    assert seen[0]["seg_skip_if_exists"] == ("false" if force else "true")
    assert stage_context.force_rerun_active() is False


@pytest.mark.unit
def test_run_full_pipeline_forces_the_cli_fallback_stages_too(tmp_path, monkeypatch):
    """classify / plugins / postprocess run on the dict the pipeline builds."""
    from bfs2.ui.streamlit_app.pages import pipeline as pipeline_mod

    from .test_pipeline_page_delegation import _patch_pipeline_common

    captured: list[dict] = []

    class _FakeCLI:
        def _run_batch_pipeline(self, **kwargs):
            captured.append(kwargs["params"])
            return True

    _patch_pipeline_common(monkeypatch, pipeline_mod)
    monkeypatch.setattr(pipeline_mod, "_stage_action_runners", lambda: {})
    monkeypatch.setitem(
        __import__("sys").modules,
        "bfs2.cli",
        MagicMock(BFS2CLI=_FakeCLI),
    )

    params = {
        "input_mode": "Single Path",
        "raw": "/tmp/fake.nd2",
        "seg_skip_if_exists": "true",
        "pipeline_run_preprocess": "false",
        "pipeline_run_segment": "false",
        "pipeline_run_features": "false",
        "pipeline_run_track": "false",
        "pipeline_run_classify": "true",
        "pipeline_run_plugins": "false",
        "pipeline_run_postprocess": "false",
    }
    with (
        patch.object(pipeline_mod.st, "progress", return_value=MagicMock()),
        patch.object(pipeline_mod.st, "empty", return_value=MagicMock()),
    ):
        pipeline_mod.run_full_pipeline(
            params=params,
            project_root=tmp_path / "project",
            continue_from="beginning",
            force_rerun=True,
        )

    assert len(captured) == 1
    assert captured[0]["seg_skip_if_exists"] == "false"


@pytest.mark.unit
def test_every_stage_action_routes_its_params_through_apply_force_rerun():
    """A new stage action that forgets this silently ignores Force Rerun All."""
    import ast

    actions = {
        "segment.py": "run_segmentation_action",
        "preprocessing.py": "run_preprocessing_action",
        "features.py": "run_features_action",
        "track.py": "run_tracking_action",
    }
    pages = Path(__file__).resolve().parents[1] / "bfs2" / "ui" / "streamlit_app" / "pages"
    for filename, action in actions.items():
        tree = ast.parse((pages / filename).read_text(encoding="utf-8"))
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == action)
        calls = {
            node.func.id for node in ast.walk(fn) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "apply_force_rerun" in calls, f"{filename}::{action} ignores Force Rerun All"
