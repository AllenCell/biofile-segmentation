"""Delete old versioned docs from gh-pages so the published site stays under 1 GB.

Every release publishes a full ``mike`` snapshot (40-80 MB each), and nothing ever
removed one: by 2.34.0 gh-pages held 41 versions and 1.35 GB, past GitHub Pages'
1 GB limit (issue #762). The retention policy kept here:

- ``dev`` and every version that carries an alias (``latest``) are always kept;
- of the ``KEEP_MINORS`` most recent ``major.minor`` lines, only the highest patch
  is kept (2.31.1 goes once 2.31.2 exists);
- every other ``X.Y.Z`` version is deleted;
- a name that is not plain ``X.Y.Z`` is left alone -- nothing here knows what it is.

Usage (from a checkout whose local ``gh-pages`` branch is current, i.e. right after
``mike deploy``)::

    python scripts/prune_docs_versions.py --dry-run
    python scripts/prune_docs_versions.py --push
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

KEEP_MINORS = 8
ALWAYS_KEEP = frozenset({"dev"})

_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def versions_to_delete(versions: Iterable[Mapping[str, Any]], keep_minors: int = KEEP_MINORS) -> list[str]:
    """Return the version names to delete, newest first.

    ``versions`` is the list ``mike list --json`` prints (the same shape as
    gh-pages' ``versions.json``): dicts with ``version`` and ``aliases``.
    """
    if keep_minors < 1:
        raise ValueError(f"keep_minors must be >= 1 (got {keep_minors}); 0 would delete every release")

    protected: set[str] = set(ALWAYS_KEEP)
    parsed: dict[str, tuple[int, int, int]] = {}
    for entry in versions:
        name = str(entry["version"])
        if entry.get("aliases"):
            protected.add(name)
        match = _SEMVER_RE.match(name)
        if match:
            major, minor, patch = (int(g) for g in match.groups())
            parsed[name] = (major, minor, patch)

    newest_patch: dict[tuple[int, int], str] = {}
    for name, key in parsed.items():
        line = key[:2]
        if line not in newest_patch or key > parsed[newest_patch[line]]:
            newest_patch[line] = name
    kept_lines = sorted(newest_patch, reverse=True)[:keep_minors]
    keep = protected | {newest_patch[line] for line in kept_lines}

    doomed = [name for name in parsed if name not in keep]
    return sorted(doomed, key=parsed.__getitem__, reverse=True)


def _load_versions(versions_json: Path | None) -> list[dict[str, Any]]:
    if versions_json is not None:
        return json.loads(versions_json.read_text(encoding="utf-8"))
    out = subprocess.run(["mike", "list", "--json"], check=True, capture_output=True, text=True, encoding="utf-8")
    return json.loads(out.stdout)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--keep-minors", type=int, default=KEEP_MINORS, help=f"minor lines to keep (default {KEEP_MINORS})"
    )
    parser.add_argument("--versions-json", type=Path, help="read this file instead of running `mike list --json`")
    parser.add_argument("--dry-run", action="store_true", help="print what would be deleted and change nothing")
    parser.add_argument("--push", action="store_true", help="pass --push to `mike delete`")
    args = parser.parse_args(argv)

    doomed = versions_to_delete(_load_versions(args.versions_json), args.keep_minors)
    if not doomed:
        print(f"Nothing to prune (keeping the newest patch of {args.keep_minors} minor lines).")
        return 0
    verb = "Would delete" if args.dry_run else "Deleting"
    print(f"{verb} {len(doomed)} docs version(s): {' '.join(doomed)}")
    if args.dry_run:
        return 0
    cmd = [
        "mike",
        "delete",
        *(["--push"] if args.push else []),
        "-m",
        f"Prune {len(doomed)} old docs versions",
        *doomed,
    ]
    subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
