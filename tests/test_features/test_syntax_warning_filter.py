"""Tests for the third-party SyntaxWarning filter installed by ``bfs2.features``."""

import warnings

import pytest

from bfs2.features import ignore_third_party_escape_warnings

ESCAPE_MESSAGE = "invalid escape sequence '\\ '"

THIRD_PARTY = "/opt/venv/lib/python3.13/site-packages/cp_measure/core/measurecolocalization.py"
THIRD_PARTY_WIN = r"C:\dev\BFS\.venv\Lib\site-packages\mahotas\features\texture.py"
OWN_CODE = "/home/user/BFS/bfs2/features/cp_measure_wrapper.py"
OWN_CODE_WIN = r"C:\dev\BFS\bfs2\features\cp_measure_gpu\backend.py"


def _emit(filename: str, message: str = ESCAPE_MESSAGE) -> list[warnings.WarningMessage]:
    """Dispatch a compile-style SyntaxWarning through a freshly filtered registry.

    Mirrors how the byte-compiler reports one: ``module`` defaults to the
    filename with ``.py`` stripped, which is what the filter matches against.
    """
    with warnings.catch_warnings(record=True) as caught:
        # pytest installs its own filters per test, and the import-time call in
        # bfs2.features cannot re-run for an already-cached module — so reset to
        # a bare list and reinstall the filter under test.
        warnings.resetwarnings()
        ignore_third_party_escape_warnings()
        warnings.warn_explicit(message, SyntaxWarning, filename, 1, registry={})
    return caught


@pytest.mark.unit
@pytest.mark.parametrize("filename", [THIRD_PARTY, THIRD_PARTY_WIN])
def test_escape_warning_from_third_party_is_suppressed(filename):
    """Test that cp_measure/mahotas escape warnings are dropped, POSIX and Windows."""
    assert _emit(filename) == []


@pytest.mark.unit
@pytest.mark.parametrize("filename", [OWN_CODE, OWN_CODE_WIN])
def test_escape_warning_from_bfs2_code_is_kept(filename):
    """Test that BFS2's own modules still report escape warnings."""
    caught = _emit(filename)
    assert len(caught) == 1
    assert caught[0].category is SyntaxWarning


@pytest.mark.unit
def test_non_escape_syntax_warning_from_third_party_is_kept():
    """Test that the filter narrows to escape warnings, not every SyntaxWarning."""
    caught = _emit(THIRD_PARTY, message="assertion is always true, perhaps remove parentheses?")
    assert len(caught) == 1
    assert caught[0].category is SyntaxWarning
