"""The assistant package imports without mcp, so the app keeps working where mcp cannot load.

On Windows mcp loads pywin32, which can fail (a free-threaded Python with a retagged GIL wheel). A
project switch imports ``bfs2.ui.assistant.project`` and must not depend on mcp, and the router must
still start so that ``unavailable()`` can tell the user why Claude cannot. #905 broke both: its tool
mixins imported ``mcp.types`` at module level, and the router imports the mixins.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# sys.modules[name] = None makes ``import name`` raise ImportError, as a pywin32 load failure does.
BLOCK_MCP = "import sys\nfor name in ('mcp', 'mcp.types', 'mcp.server'):\n    sys.modules[name] = None\n"


def _run_without_mcp(code: str) -> subprocess.CompletedProcess[str]:
    # cwd is the repo root so that ``bfs2`` resolves to this checkout, not another editable install
    return subprocess.run(
        [sys.executable, "-c", BLOCK_MCP + code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.mark.integration
def test_assistant_package_without_mcp_imports_and_reports_unavailable(tmp_path):
    """Test that the assistant imports with mcp blocked and the router says Claude cannot start."""
    code = f"""
import bfs2
assert bfs2.__file__.startswith({str(REPO_ROOT)!r}), bfs2.__file__
from bfs2.config.params_io import ensure_default_params
from bfs2.ui.assistant import AssistantRouter, AssistantSession
from bfs2.ui.assistant.project import PARAMS_RELPATH
from bfs2.ui.assistant.tools import AssistantTools

from pathlib import Path

root = Path({str(tmp_path)!r})
csv = root / PARAMS_RELPATH
ensure_default_params(csv)
assert "bfs_plot" in AssistantTools.TOOL_NAMES
print(AssistantRouter(AssistantSession(root, csv)).unavailable())
"""
    result = _run_without_mcp(code)

    assert result.returncode == 0, result.stderr
    assert "could not load its MCP server" in result.stdout
