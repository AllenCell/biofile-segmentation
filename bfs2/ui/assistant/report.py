"""A "Report a problem" bundle: everything needed to see what the Claude assistant did, in one zip.

The user describes what went wrong; the zip adds the conversation state, every setting change with
its reason, the notes, the parameters CSV, the newest app logs and Claude Code's own transcripts of
this project's conversations (each tool call and result). It is written into the project, never
sent anywhere: the user hands the path to whoever fixes BFS2.
"""

from __future__ import annotations

import os
import platform
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

from .notes import SCOPES, notes_path
from .session import AssistantSession

#: Newest app logs and Claude Code transcripts included; older ones rarely matter to one problem.
MAX_LOGS = 3
MAX_TRANSCRIPTS = 5


def claude_projects_dir() -> Path:
    """Where Claude Code keeps transcripts: ``$CLAUDE_CONFIG_DIR/projects`` or ``~/.claude/projects``."""
    config = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    return (Path(config).expanduser() if config else Path.home() / ".claude") / "projects"


def transcript_dir(workdir: Path) -> Path:
    """Claude Code's folder for a working directory: the absolute path with each non-alphanumeric as '-'."""
    return claude_projects_dir() / re.sub(r"[^A-Za-z0-9]", "-", str(workdir.resolve()))


def _newest(paths: list[Path], count: int) -> list[Path]:
    return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)[:count]


def build_problem_report(session: AssistantSession, description: str) -> Path:
    """Write the bundle to ``.bfs_assistant/reports/`` and return its path."""
    from bfs2 import __version__

    root = session.project_root
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = session.state_dir / "reports" / f"problem_{stamp}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)

    transcripts = transcript_dir(session.state_dir / "cli")
    found = list(transcripts.glob("*.jsonl")) if transcripts.is_dir() else []
    logs = list((root / "logs").glob("*.jsonl")) if (root / "logs").is_dir() else []
    included: list[tuple[Path, str]] = [
        (session.state_dir / "state.json", "assistant/state.json"),
        (session.state_dir / "changes.jsonl", "assistant/changes.jsonl"),
        (session.params_csv, f"params/{session.params_csv.name}"),
        *((notes_path(root, scope), f"notes/{scope}.jsonl") for scope in SCOPES),
        *((p, f"logs/{p.name}") for p in _newest(logs, MAX_LOGS)),
        *((p, f"claude_transcripts/{p.name}") for p in _newest(found, MAX_TRANSCRIPTS)),
    ]
    missing = [arc for path, arc in included if not path.is_file()]
    summary = "\n".join(
        [
            f"Reported: {datetime.now().isoformat(timespec='seconds')}",
            f"Project: {root}",
            f"BFS2 {__version__}, Python {sys.version.split()[0]}, {platform.platform()}",
            f"Claude conversation: {session.claude_session_id or 'none'}",
            f"Claude Code transcripts folder: {transcripts}",
            f"Not found (left out): {', '.join(missing) or 'nothing'}",
            "",
            "What went wrong (the user's words):",
            description.strip() or "(no description)",
        ]
    )
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("README.txt", summary + "\n")
        for path, arcname in included:
            if path.is_file():
                bundle.write(path, arcname)
    return out


__all__ = ["build_problem_report", "claude_projects_dir", "transcript_dir"]
