"""Unit tests for exit-code propagation out of the BFS2 console.

Fire returns a command's return value but never turns it into a process exit
status. Every console command reports failure by returning a non-zero int, so
without the propagation in ``cli_entry.main`` a wholly-failed run exits 0.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from unittest.mock import patch

import pytest

from bfs2.cli_entry import main


@pytest.mark.unit
@pytest.mark.parametrize("rc", [-1, 1, 2, 130])
def test_main_nonzero_return_exits_with_that_code(rc: int) -> None:
    """Test that main exits with the command's code when a command returns non-zero."""
    with patch("bfs2.cli_entry.fire.Fire", return_value=rc):
        with pytest.raises(SystemExit) as exc:
            main()
    assert exc.value.code == rc


@pytest.mark.unit
@pytest.mark.parametrize("value", [0, None, "some output", {"rows": 3}, [1, 2]])
def test_main_success_or_non_int_does_not_exit(value: object) -> None:
    """Test that main returns normally when a command reports success or returns data."""
    with patch("bfs2.cli_entry.fire.Fire", return_value=value):
        main()  # must not raise SystemExit


@pytest.mark.unit
@pytest.mark.parametrize("value", [True, False])
def test_main_bool_return_does_not_exit(value: bool) -> None:
    """Test that main ignores bool returns, since bool is a subclass of int.

    A command returning ``True`` must not be read as exit code 1.
    """
    with patch("bfs2.cli_entry.fire.Fire", return_value=value):
        main()  # must not raise SystemExit


@pytest.mark.integration
def test_failed_console_command_exits_non_zero_in_a_real_process() -> None:
    """Test that a genuinely failing command yields a non-zero process exit code.

    ``run`` with neither --path nor --paths-csv is a validation failure that
    returns 1; the process must not report success.
    """
    code = textwrap.dedent(
        """
        import sys
        sys.argv = ["bfs", "run"]
        from bfs2.cli_entry import main
        main()
        """
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    ctx = f"\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    # Assert the specific validation message too: without it this test would also
    # pass if the child died before reaching the command (e.g. an import error).
    assert "Error: Provide exactly one of --path or --paths-csv." in proc.stdout, (
        f"command did not run to its validation check.{ctx}"
    )
    assert proc.returncode == 1, f"expected exit 1 from the failed command.{ctx}"
