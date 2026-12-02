"""Streamlit's script-control exceptions, named so stage code can log them.

Streamlit stops a script run by raising ``StopException`` (and restarts one
with ``RerunException``) from the next ``st.*`` call after the browser
disconnects or a widget changes. Both derive from ``BaseException``, *not*
``Exception``, so every ``except Exception`` in a stage action is blind to
them: the run unwinds silently, writing no run history and no log line.

Import-guarded because the module path has moved between Streamlit versions;
an empty tuple simply disables the special-casing.
"""

from __future__ import annotations


def script_control_exceptions() -> tuple[type[BaseException], ...]:
    try:
        from streamlit.runtime.scriptrunner_utils.exceptions import ScriptControlException

        return (ScriptControlException,)
    except ImportError:  # pragma: no cover - depends on the installed Streamlit
        try:
            from streamlit.runtime.scriptrunner.script_runner import (  # type: ignore[attr-defined]
                RerunException,
                StopException,
            )

            return (StopException, RerunException)
        except ImportError:
            return ()


SCRIPT_CONTROL_EXCEPTIONS: tuple[type[BaseException], ...] = script_control_exceptions()


def is_rerun(exc: BaseException) -> bool:
    """True for a rerun (widget changed / button clicked), False for a reaped session."""
    return type(exc).__name__ == "RerunException"
