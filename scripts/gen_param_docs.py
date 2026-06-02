#!/usr/bin/env python3
"""Regenerate docs/BFS2_Parameter_Guide.md from bfs2/config/_default_params.py.

`DEFAULT_PARAMS` in `bfs2/config/_default_params.py` is the canonical parameter
catalog — it is what `bfs2/config/params_io.py` reads to seed new project CSVs
and to fill in missing rows on existing CSVs. `processing_parameters.csv` in
the repo is just a working sample, not the schema.

This script renders DEFAULT_PARAMS as a grouped markdown reference so the docs
cannot silently drift from the code.

Usage:
  python scripts/gen_param_docs.py          # write docs/BFS2_Parameter_Guide.md
  python scripts/gen_param_docs.py --check  # exit 1 if file would change (CI/pre-commit)

The script preserves any hand-authored intro outside the generated markers, so
narrative content can live alongside the auto-generated tables.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULTS_PATH = REPO / "bfs2" / "config" / "_default_params.py"
DOC_PATH = REPO / "docs" / "BFS2_Parameter_Guide.md"

BEGIN_MARK = "<!-- BEGIN GENERATED PARAMS -->"
END_MARK = "<!-- END GENERATED PARAMS -->"

STAGE_ORDER = [
    "io",
    "preprocessing",
    "denoise",
    "segment",
    "track",
    "features",
    "classify",
    "postprocessing",
    "analytics",
    "visualization",
]

STAGE_TITLES = {
    "io": "I/O & Input Selection",
    "preprocessing": "Preprocessing",
    "denoise": "Denoising (Cellpose 3)",
    "segment": "Segmentation (Cellpose 4)",
    "track": "Tracking",
    "features": "Feature Extraction",
    "classify": "Classification",
    "postprocessing": "Postprocessing (OME-Zarr)",
    "analytics": "Analytics",
    "visualization": "Visualization",
}

DEFAULT_INTRO = """# BFS2 Parameter Guide

Every parameter that controls the BFS2 pipeline is defined in
[`bfs2/config/_default_params.py`](https://github.com/AllenCell/biofile-segmentation/blob/main/bfs2/config/_default_params.py)
as the `DEFAULT_PARAMS` list. That module is the canonical schema — it is what
`bfs2/config/params_io.py` reads to seed new project CSVs and to fill in
missing rows on existing CSVs. The `processing_parameters.csv` shipped in the
repo is a sample / working copy, not the schema.

This page is **auto-generated** from `DEFAULT_PARAMS`. If a parameter you care
about isn't here, it isn't in the pipeline yet.

- **Format**: `Parameter, Value, Stage, Description` (per `PARAMS_COLUMNS`)
- **Source of truth**: edit `bfs2/config/_default_params.py`, then regenerate
  via `python scripts/gen_param_docs.py`
- **Drift protection**: the pre-commit hook runs `--check` and blocks edits to
  the defaults that haven't been re-rendered into this page

Parameters are grouped by pipeline stage in the tables below.

"""


def escape_md(value: str) -> str:
    """Escape pipe characters for markdown tables."""
    return str(value).replace("|", "\\|").strip()


def load_default_params() -> list[dict[str, str]]:
    """Import DEFAULT_PARAMS directly without pulling in the bfs2 package.

    `_default_params.py` is intentionally a leaf module (imports nothing from
    bfs2 — see its docstring), so we can load it standalone.
    """
    spec = importlib.util.spec_from_file_location("_default_params", DEFAULTS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module spec from {DEFAULTS_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    defaults = getattr(module, "DEFAULT_PARAMS", None)
    if defaults is None:
        raise RuntimeError(
            f"{DEFAULTS_PATH} is missing DEFAULT_PARAMS. Define DEFAULT_PARAMS as a list of parameter dicts."
        )
    if not isinstance(defaults, list):
        raise RuntimeError(f"{DEFAULTS_PATH}: DEFAULT_PARAMS must be a list, got {type(defaults).__name__}.")
    raw = list(defaults)

    rows: list[dict[str, str]] = []
    for entry in raw:
        name = (entry.get("Parameter") or "").strip()
        if not name:
            continue
        rows.append(
            {
                "Parameter": name,
                "Value": str(entry.get("Value", "")).strip(),
                "Stage": str(entry.get("Stage", "")).strip().lower(),
                "Description": str(entry.get("Description", "")).strip(),
            }
        )
    return rows


def render_tables(rows: list[dict[str, str]]) -> str:
    by_stage: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_stage.setdefault(row["Stage"], []).append(row)

    out: list[str] = []

    total = len(rows)
    stage_counts = ", ".join(f"{s}: {len(by_stage.get(s, []))}" for s in STAGE_ORDER if by_stage.get(s))
    extras = sorted(s for s in by_stage if s not in STAGE_ORDER)
    if extras:
        stage_counts += ", " + ", ".join(f"{s or '(unset)'}: {len(by_stage[s])}" for s in extras)
    out.append(f"_Total parameters: **{total}** — {stage_counts}_")
    out.append("")

    ordered_stages = [s for s in STAGE_ORDER if s in by_stage] + extras

    for stage in ordered_stages:
        title = STAGE_TITLES.get(stage, stage.title() if stage else "Unstaged")
        out.append(f"## {title}")
        out.append("")
        out.append(f"_{len(by_stage[stage])} parameter(s) in stage `{stage or '(unset)'}`._")
        out.append("")
        out.append("| Parameter | Default | Description |")
        out.append("|---|---|---|")
        for row in by_stage[stage]:
            out.append(
                "| `{name}` | `{value}` | {desc} |".format(
                    name=escape_md(row["Parameter"]),
                    value=escape_md(row["Value"]) or "_(empty)_",
                    desc=escape_md(row["Description"]) or "_(no description)_",
                )
            )
        out.append("")

    return "\n".join(out).rstrip() + "\n"


def render_doc(rows: list[dict[str, str]], existing: str | None) -> str:
    tables = render_tables(rows)
    generated_block = f"{BEGIN_MARK}\n\n{tables}\n{END_MARK}\n"

    if existing and BEGIN_MARK in existing and END_MARK in existing:
        head, _, rest = existing.partition(BEGIN_MARK)
        _, _, tail = rest.partition(END_MARK)
        return f"{head}{generated_block}{tail.lstrip(chr(10))}"

    return f"{DEFAULT_INTRO}{generated_block}"


def main(argv: list[str]) -> int:
    check_mode = "--check" in argv

    if not DEFAULTS_PATH.exists():
        print(f"ERROR: {DEFAULTS_PATH} not found", file=sys.stderr)
        return 2

    rows = load_default_params()
    if not rows:
        print(f"ERROR: no parameters parsed from {DEFAULTS_PATH}", file=sys.stderr)
        return 2

    existing = DOC_PATH.read_text(encoding="utf-8") if DOC_PATH.exists() else None
    new_content = render_doc(rows, existing)

    if existing == new_content:
        if check_mode:
            print(f"OK: {DOC_PATH.relative_to(REPO)} is up to date ({len(rows)} parameters).")
        return 0

    if check_mode:
        print(
            f"ERROR: {DOC_PATH.relative_to(REPO)} is out of date.\n  Run: python scripts/gen_param_docs.py",
            file=sys.stderr,
        )
        return 1

    DOC_PATH.write_text(new_content, encoding="utf-8")
    print(f"Wrote {DOC_PATH.relative_to(REPO)} ({len(rows)} parameters).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
