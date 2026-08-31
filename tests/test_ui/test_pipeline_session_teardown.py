"""A reaped Streamlit session must not delete a pipeline run without trace.

A pipeline run executes *inside* the Streamlit script run. When the browser
disconnects for longer than ``server.disconnectedSessionTTL``, Streamlit reaps
the session and stops the script by raising ``StopException`` from the next
``st.*`` call. That exception derives from ``BaseException``, not ``Exception``,
so every ``except Exception`` in ``run_full_pipeline`` and in the stage actions
is blind to it: the run unwinds past all of them, writing no run history and no
log line.

Observed on a 10h47m preprocess of 379 ND2s -- preprocessing completed and wrote
its provenance, then segmentation and features never started and nothing said
why. The only artefacts were a clean provenance JSON and a log that simply
stopped.
"""

from __future__ import annotations

import inspect

import pytest

# The teardown behaviour is defined by Streamlit's own control-flow exceptions,
# so there is nothing meaningful to assert without it. The CI Test job installs
# requirements-ci.txt, which need not carry every UI dependency.
pytest.importorskip("streamlit")


@pytest.mark.unit
def test_script_control_exceptions_are_baseexception_derived():
    """Test that the caught types really are the BaseException-derived ones.

    If Streamlit ever moves them under ``Exception``, the dedicated handler is
    redundant and the ordering guards below can be relaxed -- but silently
    catching nothing is the failure mode to prevent.
    """
    from bfs2.ui.streamlit_app.pages.pipeline import _script_control_exceptions

    excs = _script_control_exceptions()
    assert excs, "Streamlit's script-control exceptions were not resolvable; the pipeline would abort silently again."
    for exc in excs:
        assert issubclass(exc, BaseException), f"{exc!r} is not an exception type"
        assert not issubclass(exc, Exception), (
            f"{exc.__name__} now derives from Exception, so the generic `except Exception` "
            f"handlers would catch it and this special case needs revisiting."
        )


@pytest.mark.unit
def test_resolved_exceptions_are_usable_in_an_except_clause():
    """Test that the resolved value is a tuple an ``except`` clause accepts.

    The module-level constant is evaluated at import time, so a shape Python
    rejects (a bare class list, ``None``) would break the pipeline page on
    import rather than at the point of failure.
    """
    from bfs2.ui.streamlit_app.pages.pipeline import _SCRIPT_CONTROL_EXCEPTIONS

    assert isinstance(_SCRIPT_CONTROL_EXCEPTIONS, tuple)
    with pytest.raises(ValueError, match="boom"):
        try:
            raise ValueError("boom")
        except _SCRIPT_CONTROL_EXCEPTIONS:  # a ValueError must fall straight through
            pytest.fail("a plain Exception must not be treated as a Streamlit teardown")


@pytest.mark.unit
def test_run_history_is_recorded_before_the_status_write():
    """Test that every terminal branch records history before touching st.*.

    A status write is exactly where a reaped session raises, so recording the
    outcome afterwards loses it. This is what left the failed run with no
    ``.bfs_history.json`` at all.
    """
    from bfs2.ui.streamlit_app.pages import pipeline

    source = inspect.getsource(pipeline.run_full_pipeline)
    for status_call, label in (
        ('status_text.warning("Pipeline stopped by user")', "stopped"),
        ('status_text.success("Pipeline completed successfully!")', "completed"),
        ('status_text.warning("Pipeline finished with errors")', "partial"),
    ):
        history_call = f'save_run_history(project_root, stages, "{label}")'
        assert history_call in source, f"missing history call for {label!r}"
        assert status_call in source, f"missing status call for {label!r}"
        assert source.find(history_call) < source.find(status_call), (
            f"save_run_history({label!r}) must precede its status write: the status write is "
            f"where a dead Streamlit session raises, which would drop the history entry."
        )


@pytest.mark.unit
def test_session_teardown_is_recorded_and_reraised():
    """Test that the teardown handler records the run and does not swallow the stop.

    Swallowing would leave the script running against a session Streamlit has
    already torn down; recording is what makes the abort diagnosable.
    """
    from bfs2.ui.streamlit_app.pages import pipeline

    source = inspect.getsource(pipeline.run_full_pipeline)
    assert "except _SCRIPT_CONTROL_EXCEPTIONS:" in source, (
        "run_full_pipeline no longer handles Streamlit's script-control exceptions; "
        "a disconnected browser would again abort the run silently."
    )
    handler = source[source.find("except _SCRIPT_CONTROL_EXCEPTIONS:") :]
    assert "aborted: UI session ended during" in handler, "the abort is not recorded in the run history"
    assert "raise" in handler, "the script-control exception must be re-raised for Streamlit's teardown"
    # It must sit on the outer try, ahead of the generic handler, so it also
    # covers the classify/postprocess fallback path — not just action runners.
    assert source.find("except _SCRIPT_CONTROL_EXCEPTIONS:") < source.find(
        "except Exception as e:  # noqa: BLE001\n        save_run_history"
    ), "the teardown handler must precede the outer generic handler"


@pytest.mark.unit
def test_preprocessing_marks_completion_before_any_ui_call():
    """Test that the preprocess action records its stage before rendering.

    ``add_completed_stage`` used to run *after* ``st.success`` and several
    ``set_param`` calls, so a session reaped during a long preprocess lost the
    completion marker -- the pipeline then reported "preprocess did not
    complete" on the next run and re-did ten hours of work.
    """
    from bfs2.ui.streamlit_app.pages import preprocessing

    source = inspect.getsource(preprocessing)
    start = source.find("if result.success:")
    assert start != -1, "the preprocess success branch moved; this guard needs rewriting"
    end = source.find('st.error(f"Preprocessing failed:', start)
    assert end != -1, "the preprocess failure branch moved; this guard needs rewriting"
    branch = source[start:end]

    marker = branch.find('add_completed_stage("preprocessing")')
    success_write = branch.find("st.success(")
    assert marker != -1, "the preprocess action no longer marks its stage complete"
    assert success_write != -1, "the preprocess success message vanished; this guard needs rewriting"

    # No st.* write may precede the marker: each one is a point at which a
    # reaped session raises StopException and discards it.
    first_ui_write = min(
        (pos for pos in (branch.find("st.success("), branch.find("st.info(")) if pos != -1),
        default=-1,
    )
    assert marker < first_ui_write, (
        "add_completed_stage('preprocessing') must precede every st.* write in the success "
        "branch: those calls are where a reaped Streamlit session raises, discarding the marker."
    )

    # ...but every routing param downstream stages read must be persisted first,
    # or the marker can claim success while segmentation points at a stale channel.
    for persist in ('set_param("preproc_output_folder"', "batch_update_params(", 'set_param("lf_nuclei_channel_index"'):
        pos = branch.find(persist)
        assert pos != -1, f"{persist!r} vanished from the success branch; this guard needs rewriting"
        assert pos < marker, (
            f"{persist!r} must be persisted before add_completed_stage('preprocessing'), or a "
            f"reaped session leaves the stage marked complete without its routing metadata."
        )


@pytest.mark.unit
def test_a_recorded_outcome_is_not_overwritten_by_the_abort_entry():
    """Test that a completed run reaped on its final status write stays 'completed'.

    The terminal branches record the outcome and only then render it, so a
    session reaped on that last ``status_text.*`` call has already been filed.
    Appending "aborted" from the teardown handler would replace a true outcome
    with a false one — the run did finish.
    """
    from bfs2.ui.streamlit_app.pages import pipeline

    source = inspect.getsource(pipeline.run_full_pipeline)
    assert "outcome_recorded = False" in source, "the outcome flag is not initialised"
    # Every branch that records an outcome must set the flag immediately after,
    # so a session reaped on the status write that follows cannot overwrite it.
    for label in ("stopped", "completed", "partial"):
        recorded = f'save_run_history(project_root, stages, "{label}")\n            outcome_recorded = True'
        assert recorded in source, (
            f"the {label!r} branch must set outcome_recorded immediately after save_run_history, "
            f"or a reaped session would overwrite that outcome with 'aborted'."
        )
    assert source.count("save_run_history(") == source.count("outcome_recorded = True") + 1, (
        "every save_run_history call except the teardown handler's own must be followed by "
        "outcome_recorded = True, otherwise that outcome can still be overwritten by 'aborted'."
    )
    handler = source[source.find("except _SCRIPT_CONTROL_EXCEPTIONS:") :]
    assert "if not outcome_recorded:" in handler, (
        "the teardown handler must not append an 'aborted' entry when the run already recorded a terminal outcome."
    )


@pytest.mark.unit
def test_fallback_stage_path_is_logged_like_the_action_runners():
    """Test that classify/postprocess are as diagnosable as the action stages.

    The fallback path runs per file via the CLI. Without the same stage
    start/complete/failure logging, a run that dies there leaves the same blind
    spot in the JSONL log that made the original abort untraceable.
    """
    from bfs2.ui.streamlit_app.pages import pipeline

    source = inspect.getsource(pipeline.run_full_pipeline)
    fallback = source[source.find("# Fallback path for classify / postprocess") :]
    assert "fallback path)" in fallback, "the fallback stage start is not logged"
    assert 'logger.exception("[pipeline] stage %s raised on %s"' in fallback, (
        "a fallback per-file exception must be logged with its traceback and input path"
    )
    assert 'logger.error("[pipeline] stage %s failed on %s"' in fallback, (
        "a fallback per-file failure must be logged with its input path"
    )


class _FakeStatus:
    """Stands in for the ``st.empty()`` placeholder."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def _record(self, kind: str):
        def _call(msg: str = "") -> None:
            self.calls.append((kind, msg))

        return _call

    def __getattr__(self, name: str):
        return self._record(name)


class _FakeProgress:
    """``st.progress()`` handle that can raise Streamlit's stop signal on cue."""

    def __init__(self, raise_at: float | None = None, exc: type[BaseException] | None = None) -> None:
        self.values: list[float] = []
        self._raise_at = raise_at
        self._exc = exc

    def progress(self, value: float) -> None:
        self.values.append(value)
        if self._raise_at is not None and value == self._raise_at and self._exc is not None:
            raise self._exc()


def _drive_pipeline(monkeypatch, tmp_path, *, action, progress, history):
    """Run ``run_full_pipeline`` for a single ``preprocess`` stage against fakes.

    ``history`` is appended to in place, so it stays observable on the paths
    where the call raises instead of returning -- which is the whole point here.
    """
    from bfs2.ui.streamlit_app import state as state_mod
    from bfs2.ui.streamlit_app.pages import pipeline

    store: dict = {"pipeline_stop_requested": False}
    status = _FakeStatus()

    class _FakeSt:
        @staticmethod
        def progress(_value):
            return progress

        @staticmethod
        def empty():
            return status

    monkeypatch.setattr(pipeline, "st", _FakeSt)
    monkeypatch.setattr(pipeline, "_compute_enabled_stages", lambda _p: ["preprocess"])
    monkeypatch.setattr(pipeline, "_stage_action_runners", lambda: {"preprocess": action})
    monkeypatch.setattr(pipeline, "is_stage_completed", lambda _s: True)
    monkeypatch.setattr(pipeline, "add_completed_stage", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline, "get_param", lambda _p, _k, default=None: default)
    monkeypatch.setattr(pipeline, "set_state", lambda k, v: store.__setitem__(k, v))
    monkeypatch.setattr(pipeline, "get_state", lambda k, default=None: store.get(k, default))
    monkeypatch.setattr(state_mod, "add_log_message", lambda *_a, **_k: None)
    monkeypatch.setattr(
        pipeline,
        "save_run_history",
        lambda _root, _stages, status_text: history.append(status_text),
    )

    pipeline.run_full_pipeline({}, tmp_path / "proj", "beginning", False)


@pytest.mark.unit
def test_session_teardown_during_a_stage_is_recorded_and_propagates(monkeypatch, tmp_path):
    """Test the real unwind: a stage whose st.* write is reaped mid-run.

    This is the failure that lost a 10h47m preprocess. StopException derives
    from BaseException, so it must pass straight through the stage's
    ``except Exception`` and reach the teardown handler, which records why
    before re-raising.
    """
    from bfs2.ui.streamlit_app.pages.pipeline import _SCRIPT_CONTROL_EXCEPTIONS

    stop_exc = _SCRIPT_CONTROL_EXCEPTIONS[0]
    history: list[str] = []

    def _action(_params):
        raise stop_exc()

    with pytest.raises(_SCRIPT_CONTROL_EXCEPTIONS):
        _drive_pipeline(monkeypatch, tmp_path, action=_action, progress=_FakeProgress(), history=history)

    assert history == ["aborted: UI session ended during preprocess"], (
        f"the teardown must be recorded, naming the stage it died in; got {history}. An empty "
        f"list is the original bug — the run vanished with no history entry at all."
    )


@pytest.mark.unit
def test_completed_run_reaped_on_the_final_render_stays_completed(monkeypatch, tmp_path):
    """Test that a run finishing all stages is filed as completed, not aborted.

    The terminal branch records "completed" and only then renders. If the
    session is reaped on that final ``progress_bar.progress(1.0)``, the
    teardown handler must leave the recorded outcome alone.
    """
    from bfs2.ui.streamlit_app.pages import pipeline
    from bfs2.ui.streamlit_app.pages.pipeline import _SCRIPT_CONTROL_EXCEPTIONS

    stop_exc = _SCRIPT_CONTROL_EXCEPTIONS[0]
    history: list[str] = []

    from bfs2.ui.streamlit_app import state as state_mod

    store: dict = {"pipeline_stop_requested": False}
    status = _FakeStatus()
    progress = _FakeProgress(raise_at=1.0, exc=stop_exc)

    class _FakeSt:
        @staticmethod
        def progress(_value):
            return progress

        @staticmethod
        def empty():
            return status

    monkeypatch.setattr(pipeline, "st", _FakeSt)
    monkeypatch.setattr(pipeline, "_compute_enabled_stages", lambda _p: ["preprocess"])
    monkeypatch.setattr(pipeline, "_stage_action_runners", lambda: {"preprocess": lambda _p: None})
    monkeypatch.setattr(pipeline, "is_stage_completed", lambda _s: True)
    monkeypatch.setattr(pipeline, "add_completed_stage", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline, "get_param", lambda _p, _k, default=None: default)
    monkeypatch.setattr(pipeline, "set_state", lambda k, v: store.__setitem__(k, v))
    monkeypatch.setattr(pipeline, "get_state", lambda k, default=None: store.get(k, default))
    monkeypatch.setattr(state_mod, "add_log_message", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline, "save_run_history", lambda _r, _s, text: history.append(text))

    with pytest.raises(_SCRIPT_CONTROL_EXCEPTIONS):
        pipeline.run_full_pipeline({}, tmp_path / "proj", "beginning", False)

    assert history == ["completed"], (
        f"a run that finished every stage must stay 'completed'; got {history}. Appending "
        f"'aborted' here would report a successful 10h run as failed."
    )


@pytest.mark.unit
def test_stop_is_recorded_before_any_stop_status_write():
    """Test that a user stop is filed as 'stopped', never as 'aborted'.

    The loop used to render ``status_text.warning("Stopped by user")`` the
    moment the stop flag was seen, before the terminal block records the
    outcome. A session reaped on that write would unwind to the teardown
    handler, which had no recorded outcome and filed "aborted" — turning a
    deliberate stop into a reported failure.
    """
    import inspect

    from bfs2.ui.streamlit_app.pages import pipeline

    source = inspect.getsource(pipeline.run_full_pipeline)
    assert 'status_text.warning("Stopped by user")' not in source, (
        "an early stop status write is back; it precedes save_run_history(..., 'stopped') "
        "and lets a reaped session record 'aborted' instead."
    )
    # The terminal block still reports the stop — recorded first, rendered second.
    record = source.find('save_run_history(project_root, stages, "stopped")')
    render = source.find('status_text.warning("Pipeline stopped by user")')
    assert record != -1 and render != -1, "the terminal stopped branch moved; this guard needs rewriting"
    assert record < render, "the stopped outcome must be recorded before it is rendered"


@pytest.mark.unit
def test_completed_stage_persistence_failure_is_logged_not_silent(monkeypatch, caplog):
    """Test that a failed completion write is reported rather than swallowed.

    ``add_completed_stage`` sets the in-memory marker and then persists it. The
    persistence used to fail with a bare ``pass``. The in-memory marker keeps the
    current session correct, so nothing looks wrong -- but the *persisted* record
    is what survives a session, and this PR exists precisely because a reaped
    session losing that marker re-runs ten hours of preprocessing.
    """
    import logging

    from bfs2.ui.streamlit_app import state as state_mod

    monkeypatch.setattr(state_mod, "get_state", lambda _k, default=None: [])
    monkeypatch.setattr(state_mod, "set_state", lambda _k, _v: None)

    def _boom(*_a, **_k):
        raise OSError("params CSV is read-only")

    import bfs2.ui.streamlit_app.params as params_mod

    monkeypatch.setattr(params_mod, "set_param", _boom)

    with caplog.at_level(logging.WARNING, logger=state_mod.__name__):
        state_mod.add_completed_stage("preprocessing")  # must not raise

    assert any("Could not persist completed stage" in r.message for r in caplog.records), (
        "a failed completion write left no trace; the marker is session-only and its loss "
        f"would be invisible. Captured: {[r.message for r in caplog.records]}"
    )
