"""Tests for bfs2.types.protocols callback protocols and helpers."""

from __future__ import annotations

import pytest

from bfs2.types.protocols import (
    ErrorCallback,
    ErrorCallbackType,
    OutputCallback,
    OutputCallbackType,
    ProgressCallback,
    ProgressCallbackType,
    StageCallback,
    StageCallbackType,
    null_output_callback,
    null_progress_callback,
    print_output_callback,
    print_progress_callback,
)


# ---------------------------------------------------------------------------
# ProgressCallback protocol
# ---------------------------------------------------------------------------


class _ValidProgress:
    def __call__(self, stage: str, current: int, total: int, message: str = "") -> None:
        pass


class _NotCallable:
    """Has no __call__ method at all."""

    pass


@pytest.mark.unit
def test_progress_callback_isinstance_valid_class():
    """Valid implementation satisfies the ProgressCallback protocol."""
    assert isinstance(_ValidProgress(), ProgressCallback)


@pytest.mark.unit
def test_progress_callback_isinstance_not_callable():
    """Object without __call__ does not satisfy ProgressCallback."""
    assert not isinstance(_NotCallable(), ProgressCallback)


@pytest.mark.unit
def test_progress_callback_isinstance_plain_object():
    """A plain object without __call__ is not a ProgressCallback."""
    assert not isinstance("not a callback", ProgressCallback)


# ---------------------------------------------------------------------------
# OutputCallback protocol
# ---------------------------------------------------------------------------


class _ValidOutput:
    def __call__(self, message: str, level: str = "info") -> None:
        pass


@pytest.mark.unit
def test_output_callback_isinstance_valid_class():
    assert isinstance(_ValidOutput(), OutputCallback)


@pytest.mark.unit
def test_output_callback_isinstance_not_callable():
    assert not isinstance(_NotCallable(), OutputCallback)


@pytest.mark.unit
def test_output_callback_isinstance_plain_object():
    assert not isinstance(42, OutputCallback)


# ---------------------------------------------------------------------------
# StageCallback protocol
# ---------------------------------------------------------------------------


class _ValidStage:
    def __call__(self, stage: str, event: str, details: dict | None = None) -> None:
        pass


@pytest.mark.unit
def test_stage_callback_isinstance_valid_class():
    assert isinstance(_ValidStage(), StageCallback)


@pytest.mark.unit
def test_stage_callback_isinstance_not_callable():
    assert not isinstance(_NotCallable(), StageCallback)


@pytest.mark.unit
def test_stage_callback_isinstance_plain_object():
    assert not isinstance([], StageCallback)


# ---------------------------------------------------------------------------
# ErrorCallback protocol
# ---------------------------------------------------------------------------


class _ValidError:
    def __call__(self, error: Exception, stage: str, context: dict | None = None) -> None:
        pass


@pytest.mark.unit
def test_error_callback_isinstance_valid_class():
    assert isinstance(_ValidError(), ErrorCallback)


@pytest.mark.unit
def test_error_callback_isinstance_not_callable():
    assert not isinstance(_NotCallable(), ErrorCallback)


@pytest.mark.unit
def test_error_callback_isinstance_plain_object():
    assert not isinstance(3.14, ErrorCallback)


# ---------------------------------------------------------------------------
# null_progress_callback
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_null_progress_callback_is_callable():
    assert callable(null_progress_callback)


@pytest.mark.unit
def test_null_progress_callback_returns_none():
    result = null_progress_callback("seg", 1, 10, "msg")
    assert result is None


@pytest.mark.unit
def test_null_progress_callback_returns_none_without_message():
    result = null_progress_callback("seg", 0, 5)
    assert result is None


# ---------------------------------------------------------------------------
# null_output_callback
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_null_output_callback_is_callable():
    assert callable(null_output_callback)


@pytest.mark.unit
def test_null_output_callback_returns_none():
    result = null_output_callback("hello", "warning")
    assert result is None


@pytest.mark.unit
def test_null_output_callback_returns_none_default_level():
    result = null_output_callback("hello")
    assert result is None


# ---------------------------------------------------------------------------
# print_progress_callback
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_print_progress_callback_basic_output(capsys):
    """Output includes stage, counts, and percentage."""
    print_progress_callback("tracking", 3, 10)
    captured = capsys.readouterr().out.strip()
    assert "[tracking]" in captured
    assert "3/10" in captured
    assert "30.0%" in captured


@pytest.mark.unit
def test_print_progress_callback_with_message(capsys):
    """When a message is provided it is appended after a dash."""
    print_progress_callback("seg", 5, 20, "processing frame")
    captured = capsys.readouterr().out.strip()
    assert "- processing frame" in captured
    assert "25.0%" in captured


@pytest.mark.unit
def test_print_progress_callback_zero_total(capsys):
    """Zero total should not raise and should show 0.0%."""
    print_progress_callback("seg", 0, 0)
    captured = capsys.readouterr().out.strip()
    assert "0.0%" in captured


@pytest.mark.unit
def test_print_progress_callback_complete(capsys):
    """100% progress when current equals total."""
    print_progress_callback("feat", 10, 10)
    captured = capsys.readouterr().out.strip()
    assert "100.0%" in captured


# ---------------------------------------------------------------------------
# print_output_callback
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_print_output_callback_default_level(capsys):
    """Default level is INFO."""
    print_output_callback("hello world")
    captured = capsys.readouterr().out.strip()
    assert "[INFO]" in captured
    assert "hello world" in captured


@pytest.mark.unit
def test_print_output_callback_custom_level(capsys):
    print_output_callback("something broke", "error")
    captured = capsys.readouterr().out.strip()
    assert "[ERROR]" in captured
    assert "something broke" in captured


@pytest.mark.unit
def test_print_output_callback_warning_level(capsys):
    print_output_callback("heads up", "warning")
    captured = capsys.readouterr().out.strip()
    assert "[WARNING]" in captured


# ---------------------------------------------------------------------------
# Type aliases exist and are accessible
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_type_aliases_are_accessible():
    """All type aliases should be importable and not None-valued themselves."""
    # They are type aliases (not None); just verify they exist as names.
    for alias in (
        ProgressCallbackType,
        OutputCallbackType,
        StageCallbackType,
        ErrorCallbackType,
    ):
        # Type aliases are types/unions, not None.
        assert alias is not None


# ---------------------------------------------------------------------------
# Concrete callbacks satisfy their protocols
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_null_progress_callback_satisfies_protocol():
    assert isinstance(null_progress_callback, ProgressCallback)


@pytest.mark.unit
def test_null_output_callback_satisfies_protocol():
    assert isinstance(null_output_callback, OutputCallback)


@pytest.mark.unit
def test_print_progress_callback_satisfies_protocol():
    assert isinstance(print_progress_callback, ProgressCallback)


@pytest.mark.unit
def test_print_output_callback_satisfies_protocol():
    assert isinstance(print_output_callback, OutputCallback)
