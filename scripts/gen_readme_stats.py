#!/usr/bin/env python3
"""Refresh the counts quoted in README.md and the docs from the code.

The README and a few docs pages quote how many parameters, tests, built-in
plugins and recipes BFS2 has. Hand-typed, those numbers fell six releases
behind. Each one now sits between inline markers and is rewritten from the
repository:

    <!-- stat:params -->900+<!-- /stat --> parameters

Stats (the names used in the markers):
  params             DEFAULT_PARAMS entries, rounded down to 100   ("900+")
  test_functions     `def test_` functions under tests/, to 1,000  ("17,000+")
  test_files         test modules under tests/, to 100             ("800+")
  plugins            bfs2/plugins/plugin_*.py                      ("7")
  recipes            bfs2/recipe_library/*/recipe.json             ("10")
  recipes_validated  ... with status "validated"                   ("4")
  recipes_draft      ... with any other status                     ("6")

The large counts are rounded down so the text only changes when a threshold is
crossed, not on every pull request that adds a test.

Usage:
  python scripts/gen_readme_stats.py          # rewrite the marked values
  python scripts/gen_readme_stats.py --check  # exit 1 if a file would change (CI/pre-commit)

HTML comments show as text inside a fenced code block, so keep markers out of
code blocks.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULTS_PATH = REPO / "bfs2" / "config" / "_default_params.py"
TESTS_DIR = REPO / "tests"
PLUGINS_DIR = REPO / "bfs2" / "plugins"
RECIPES_DIR = REPO / "bfs2" / "recipe_library"

DOC_PATHS = [
    REPO / "README.md",
    REPO / "docs" / "index.md",
    REPO / "docs" / "about.md",
    REPO / "docs" / "TESTING.md",
]

STAT_RE = re.compile(r"(<!-- stat:(?P<name>[a-z_]+) -->)(?P<value>.*?)(<!-- /stat -->)")
TEST_DEF_RE = re.compile(r"^\s*(?:async\s+)?def test_", re.MULTILINE)


def round_down(count: int, step: int) -> str:
    """Format ``count`` rounded down to a multiple of ``step`` as e.g. ``17,000+``."""
    return f"{count // step * step:,}+"


def count_params() -> int:
    spec = importlib.util.spec_from_file_location("_default_params", DEFAULTS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {DEFAULTS_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return len(module.DEFAULT_PARAMS)


def count_tests() -> tuple[int, int]:
    """Return (test functions, test modules) under TESTS_DIR."""
    functions = 0
    files = 0
    for path in TESTS_DIR.rglob("*.py"):
        if not (path.name.startswith("test_") or path.name.endswith("_test.py")):
            continue
        files += 1
        functions += len(TEST_DEF_RE.findall(path.read_text(encoding="utf-8", errors="ignore")))
    return functions, files


def count_recipes() -> tuple[int, int]:
    """Return (recipes, validated recipes) in RECIPES_DIR."""
    statuses = [
        json.loads(path.read_text(encoding="utf-8")).get("status") for path in sorted(RECIPES_DIR.glob("*/recipe.json"))
    ]
    return len(statuses), statuses.count("validated")


def collect_stats() -> dict[str, str]:
    test_functions, test_files = count_tests()
    recipes, validated = count_recipes()
    return {
        "params": round_down(count_params(), 100),
        "test_functions": round_down(test_functions, 1000),
        "test_files": round_down(test_files, 100),
        "plugins": str(len(list(PLUGINS_DIR.glob("plugin_*.py")))),
        "recipes": str(recipes),
        "recipes_validated": str(validated),
        "recipes_draft": str(recipes - validated),
    }


def render(text: str, stats: dict[str, str]) -> str:
    """Rewrite every marked value in ``text``; an unknown stat name is an error."""

    def replace(match: re.Match[str]) -> str:
        name = match.group("name")
        if name not in stats:
            raise KeyError(f"unknown stat {name!r}; known: {', '.join(sorted(stats))}")
        return f"{match.group(1)}{stats[name]}{match.group(4)}"

    return STAT_RE.sub(replace, text)


def main(argv: list[str]) -> int:
    check_mode = "--check" in argv
    stats = collect_stats()

    stale = []
    for path in DOC_PATHS:
        # newline="" keeps the file's LF endings on Windows.
        with path.open(encoding="utf-8", newline="") as handle:
            existing = handle.read()
        try:
            new_content = render(existing, stats)
        except KeyError as exc:
            print(f"ERROR: {path.relative_to(REPO)}: {exc.args[0]}", file=sys.stderr)
            return 2
        if new_content == existing:
            continue
        stale.append(path)
        if not check_mode:
            with path.open("w", encoding="utf-8", newline="") as handle:
                handle.write(new_content)

    names = ", ".join(str(path.relative_to(REPO)) for path in stale)
    if not stale:
        if check_mode:
            print("OK: README and docs counts are up to date.")
        return 0
    if check_mode:
        print(
            f"ERROR: counts are out of date in {names}.\n  Run: python scripts/gen_readme_stats.py",
            file=sys.stderr,
        )
        return 1
    print(f"Updated counts in {names}.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
