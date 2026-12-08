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
import itertools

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
    from bfs2.ui.streamlit_app.script_control import script_control_exceptions

    excs = script_control_exceptions()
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
def test_preprocessing_completion_hook_persists_routing_then_marks_and_never_renders():
    """The preprocess completion hook writes state only, in the right order.

    ``add_completed_stage`` used to run *after* ``st.success`` and several
    ``set_param`` calls, so a session reaped during a long preprocess lost the
    completion marker -- the pipeline then reported "preprocess did not
    complete" on the next run and re-did ten hours of work. The stage now runs
    as a background job and its side effects live in one page-side hook: that
    hook must contain no ``st.*`` write at all (each one is where a reaped
    session raises), and every routing param downstream stages read must be
    persisted before the marker.
    """
    from bfs2.ui.streamlit_app.pages import preprocessing

    hook = inspect.getsource(preprocessing._preprocessing_on_complete)
    assert "st." not in hook, "the preprocess completion hook must not render; rendering belongs in the summary"

    marker = hook.find('add_completed_stage("preprocessing")')
    assert marker != -1, "the preprocess completion hook no longer marks its stage complete"
    for persist in ('set_param("preproc_output_folder"', "batch_update_params(", 'set_param("lf_nuclei_channel_index"'):
        pos = hook.find(persist)
        assert pos != -1, f"{persist!r} vanished from the completion hook; this guard needs rewriting"
        assert pos < marker, (
            f"{persist!r} must be persisted before add_completed_stage('preprocessing'), or a "
            f"reaped session leaves the stage marked complete without its routing metadata."
        )

    worker_src = inspect.getsource(preprocessing.run_preprocessing_action)
    body = worker_src[worker_src.index("def _preprocess_worker(") : worker_src.index("def _on_complete(")]
    assert "st." not in body, "the preprocess worker runs on a thread with no script context; no st.* allowed"


@pytest.mark.unit
def test_fallback_stage_path_is_logged_like_the_action_runners():
    """Test that classify/postprocess are as diagnosable as the action stages.

    The fallback path runs per file via the CLI. Without the same stage
    start/complete/failure logging, a run that dies there leaves the same blind
    spot in the JSONL log that made the original abort untraceable.
    """
    from bfs2.ui.streamlit_app.pages import pipeline

    source = inspect.getsource(pipeline.run_full_pipeline)
    fallback = source[source.find("# Fallback path for classify / plugins / postprocess") :]
    assert "fallback path)" in fallback, "the fallback stage start is not logged"
    # The per-file loop is the job worker now.
    fallback = inspect.getsource(pipeline._run_fallback_stage)
    assert 'logger.exception("[pipeline] stage %s raised on %s"' in fallback, (
        "a fallback per-file exception must be logged with its traceback and input path"
    )
    assert 'logger.error("[pipeline] stage %s failed on %s"' in fallback, (
        "a fallback per-file failure must be logged with its input path"
    )


class _FakeStatus:
    """Stands in for the ``st.empty()`` placeholder.

    ``error_exc`` reaps the session on the next ``.error()`` write, which is how
    a run dies between recording its outcome and rendering it.
    """

    def __init__(self, error_exc: type[BaseException] | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self._error_exc = error_exc

    def _record(self, kind: str):
        def _call(msg: str = "") -> None:
            self.calls.append((kind, msg))
            if kind == "error" and self._error_exc is not None:
                raise self._error_exc()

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


def _drive_pipeline(monkeypatch, tmp_path, *, action, progress, history, status=None):
    """Run ``run_full_pipeline`` for a single ``preprocess`` stage against fakes.

    ``history`` is appended to in place, so it stays observable on the paths
    where the call raises instead of returning -- which is the whole point here.
    """
    from bfs2.ui.streamlit_app import state as state_mod
    from bfs2.ui.streamlit_app.pages import pipeline

    store: dict = {"pipeline_stop_requested": False}
    status = status or _FakeStatus()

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
    reports = itertools.count()  # the action reported its stage complete during the call
    monkeypatch.setattr(pipeline, "stage_reports", lambda _s: next(reports))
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
    reports = itertools.count()  # the action reported its stage complete during the call
    monkeypatch.setattr(pipeline, "stage_reports", lambda _s: next(reports))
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
@pytest.mark.unit
def test_a_rerun_is_recorded_as_a_rerun_not_a_disconnect(monkeypatch, tmp_path):
    """Test that a Streamlit rerun is not filed as a browser disconnect.

    RerunException and StopException both derive from ScriptControlException and
    both end the run, but a rerun happens in a LIVE session — recording "UI
    session ended" there points the user at server.disconnectedSessionTTL and
    `bfs batch` for what was really a widget change elsewhere on the page.
    """
    try:
        from streamlit.runtime.scriptrunner_utils.exceptions import RerunData, RerunException
    except ImportError:  # pragma: no cover - depends on the installed Streamlit
        pytest.skip("this Streamlit does not expose RerunException at the expected path")

    history: list[str] = []

    def _action(_params):
        raise RerunException(RerunData())

    with pytest.raises(RerunException):
        _drive_pipeline(monkeypatch, tmp_path, action=_action, progress=_FakeProgress(), history=history)

    assert history == ["aborted: UI rerun during preprocess"], (
        f"a rerun must be recorded as a rerun, not as a session disconnect; got {history}"
    )


@pytest.mark.unit
def test_a_failed_stage_reaped_on_its_error_write_stays_failed(monkeypatch, tmp_path):
    """Test that a failure recorded just before its st.error is not relabelled.

    The non-continuable failure branches record "failed" and then render it. If
    the session is reaped on that render, the teardown handler must see the run
    as already filed — appending "aborted" would replace a real, diagnosable
    failure with a generic one and hide which stage broke.
    """
    from bfs2.ui.streamlit_app.pages.pipeline import _SCRIPT_CONTROL_EXCEPTIONS

    stop_exc = _SCRIPT_CONTROL_EXCEPTIONS[0]
    history: list[str] = []

    def _action(_params):
        raise RuntimeError("boom")

    with pytest.raises(_SCRIPT_CONTROL_EXCEPTIONS):
        _drive_pipeline(
            monkeypatch,
            tmp_path,
            action=_action,
            progress=_FakeProgress(),
            history=history,
            status=_FakeStatus(error_exc=stop_exc),
        )

    assert history == ["failed: preprocess: boom"], (
        f"the stage failure must survive a session reaped on its error write; got {history}"
    )
