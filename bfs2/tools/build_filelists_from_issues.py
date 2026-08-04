"""Fetch dataset-tracking GitHub issues and build a per-barcode filelist + params for each.

Glue over :mod:`github_issue_state` (list the SSO repo's issues via REST + ``GITHUB_TOKEN``)
and :mod:`fms_barcode_filelist` (query FMS, remap channels, write the CSVs): for every open
issue carrying the dataset label (title = plate barcode, body = black reference), invoke the
filelist builder so each dataset gets its **own** channel-layout-corrected
``<barcode>.processing_parameters.csv`` plus filelists.

The per-barcode params CSV is the whole point: the plates' channel *names/layouts differ*
(e.g. ``Dummy,TL,488,640`` vs ``640,488,Cam1 left,Cam2 back``), so a single shared params CSV
would mis-map channels. Each barcode's CSV is remapped by channel name, ready for GUI tuning
per dataset or a headless ``bfs batch``.

Requirements: ``GITHUB_TOKEN`` (an SSO-authorized fine-grained PAT) for the SSO repo, and
``aicsfiles`` importable for the live FMS query (install it into the run env first).

Usage::

    python -m bfs2.tools.build_filelists_from_issues \
        --repo AllenCell/lumenoid-program --label dataset --skip-done \
        --base-params <tuned>/processing_parameters.csv --output-root <project_root> \
        --variants windows,linux,beaker --file-type nd2,czi [--select-first 5]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from bfs2.tools.fms_barcode_filelist import parse_issue
from bfs2.tools.github_issue_state import _load_done_barcodes, filter_processable, issue_full_text, list_open_issues

BUILD_TIMEOUT_S = 1800  # per-barcode FMS build; guards against a hung FMS query


def _barcode_of(issue: dict[str, Any]) -> str | None:
    try:
        return parse_issue(issue.get("title", ""), issue.get("body", "") or "").barcode
    except Exception:  # noqa: BLE001 — an unparseable title has no barcode to match on
        return None


def select_issues_by_scope(issues: list[dict[str, Any]], spec: str) -> list[dict[str, Any]]:
    """Filter ``issues`` by a scope spec, preserving order.

    Spec grammar (comma-separated, like the /process-datasets skill):
    ``69-76`` a range of issue numbers, ``69,71,74`` a list, ``!70`` an exclusion,
    and a 6+ digit token is matched as a plate **barcode** (e.g. ``3500008771``).
    Empty / ``all`` / ``*`` keeps every issue. Exclusions apply on top of whatever
    the include tokens selected (or on top of all, if only exclusions are given).
    """
    s = spec.strip()
    if not s or s.lower() in ("all", "*"):
        return list(issues)

    inc_nums: set[int] = set()
    inc_barcodes: set[str] = set()
    exc_nums: set[int] = set()
    exc_barcodes: set[str] = set()
    for raw in s.split(","):
        tok = raw.strip()
        if not tok:
            continue
        exclude = tok.startswith("!")
        tok = tok.lstrip("!").strip()
        if "-" in tok and all(part.strip().isdigit() for part in tok.split("-", 1)):
            lo_s, hi_s = (part.strip() for part in tok.split("-", 1))
            lo, hi = int(lo_s), int(hi_s)
            (exc_nums if exclude else inc_nums).update(range(min(lo, hi), max(lo, hi) + 1))
        elif tok.isdigit() and len(tok) >= 6:
            (exc_barcodes if exclude else inc_barcodes).add(tok)
        elif tok.isdigit():
            (exc_nums if exclude else inc_nums).add(int(tok))

    base = (
        issues
        if not (inc_nums or inc_barcodes)
        else [i for i in issues if int(i.get("number", 0)) in inc_nums or _barcode_of(i) in inc_barcodes]
    )
    return [i for i in base if int(i.get("number", 0)) not in exc_nums and _barcode_of(i) not in exc_barcodes]


def plan_builds(
    issues: list[dict[str, Any]],
    *,
    done_barcodes: set[str] | None = None,
) -> list[tuple[int, str, str, str]]:
    """Pure: ``issues`` -> ordered ``[(number, barcode, title, body)]`` to build.

    Drops issues carrying a ``bfs-*`` status label or whose barcode is already in
    ``done_barcodes`` (via :func:`filter_processable`), and skips any whose title
    doesn't parse to a barcode.
    """

    def barcode_of(issue: dict[str, Any]) -> str:
        return parse_issue(issue.get("title", ""), issue.get("body", "") or "").barcode

    kept = filter_processable(issues, done_barcodes=done_barcodes or set(), barcode_of=barcode_of)
    plan: list[tuple[int, str, str, str]] = []
    for issue in kept:
        title = issue.get("title", "")
        body = issue.get("body", "") or ""
        try:
            barcode = parse_issue(title, body).barcode
        except Exception:  # noqa: BLE001 — an unparseable title just can't be built; skip it
            continue
        plan.append((int(issue.get("number", 0)), barcode, title, body))
    return plan


def _build_one(
    barcode: str,
    title: str,
    body: str,
    *,
    output_root: Path,
    base_params: str,
    variants: str,
    file_type: str,
    select_first: int | None,
    channels_scope: str,
    canonical_variant: str,
) -> int:
    """Run the filelist builder for one issue; copy its params into ``configs/`` for training."""
    out_dir = output_root / barcode
    builder = str(Path(__file__).with_name("fms_barcode_filelist.py"))
    cmd = [
        sys.executable,
        builder,
        "--issue-title",
        title,
        "--issue-body",
        body,
        "--file-type",
        file_type,
        "--variants",
        variants,
        "--base-params",
        base_params,
        "--channels-scope",
        channels_scope,
        "--output-dir",
        str(out_dir),
    ]
    if select_first is not None:
        cmd += ["--select-first", str(select_first)]
    try:
        result = subprocess.run(cmd, timeout=BUILD_TIMEOUT_S)  # noqa: S603 — argv list, no shell
    except subprocess.TimeoutExpired:
        print(
            f"  ! build timed out for {barcode} after {BUILD_TIMEOUT_S}s (hung FMS query?)",
            file=sys.stderr,
        )
        return 1
    if result.returncode != 0:
        return result.returncode
    # Lay each barcode out as a BFS-GUI/canonical project so it opens in the app and
    # `bfs batch` finds it by convention:
    #   <barcode>/configs/processing_parameters.csv   (params)
    #   <barcode>/paths_csv/file_list.csv             (filelist; windows-path variant)
    params = out_dir / f"{barcode}.processing_parameters.csv"
    if params.exists():
        configs = out_dir / "configs"
        configs.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(params, configs / "processing_parameters.csv")
    canonical_filelist = out_dir / canonical_variant / f"{barcode}.csv"
    if canonical_filelist.exists():
        paths_csv = out_dir / "paths_csv"
        paths_csv.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(canonical_filelist, paths_csv / "file_list.csv")
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="AllenCell/lumenoid-program", help="Issue tracker repo.")
    p.add_argument("--label", default="dataset", help="Only issues with this label (default: dataset).")
    p.add_argument(
        "--issues",
        default="",
        help="Which issues to build: a range '69-76', a list '69,71,74', exclusions '69-76,!70', "
        "or a 6+ digit plate barcode. Empty / 'all' = every labelled issue.",
    )
    p.add_argument("--base-params", required=True, help="Tuned processing_parameters.csv to remap per barcode.")
    p.add_argument("--output-root", required=True, help="Writes <output-root>/<barcode>/ per dataset.")
    p.add_argument("--variants", default="windows,linux,beaker", help="Path variants to emit (default: all three).")
    p.add_argument(
        "--canonical-variant",
        default="windows",
        choices=["windows", "linux"],
        help="Which path variant becomes the GUI-canonical paths_csv/file_list.csv (windows=\\\\allen, linux=/allen).",
    )
    p.add_argument("--file-type", default="nd2,czi", help="FMS file types that count as positions.")
    p.add_argument(
        "--channels-scope",
        default="fl+bf",
        choices=["fl+bf", "fl"],
        help="channels_to_process roles: 'fl+bf' (all non-empty) or 'fl' (fluorescent only for label-free).",
    )
    p.add_argument(
        "--select-first", type=int, default=None, help="Mark only the first N positions selected (small run)."
    )
    p.add_argument("--skip-done", action="store_true", help="Drop issues with a bfs-* status label or in --state-file.")
    p.add_argument("--state-file", default="", help="Local processed.json for --skip-done dedupe.")
    p.add_argument("--dry-run", action="store_true", help="Print the plan; build nothing.")
    p.add_argument(
        "--python",
        default="",
        help="Re-run under this external Python (Windows/pyenv with FMS + \\allen access) — for WSL2. "
        "Also read from $BFS_WIN_PYTHON. The per-barcode FMS subprocess inherits it.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    from bfs2.tools._winpy import maybe_reexec

    maybe_reexec(__file__, args.python)  # hand off to the FMS-capable Python if configured
    base = Path(args.base_params)
    if not base.exists():
        print(
            f"error: base params CSV not found: {base}\n"
            "  Point --base-params at a PRE-EXISTING tuned processing_parameters.csv (e.g. the "
            "installer's configs/processing_parameters.csv) -- NOT a per-barcode output of this build.",
            file=sys.stderr,
        )
        return 2
    out_root = Path(args.output_root).resolve()
    if out_root == base.resolve().parent or out_root in base.resolve().parents:
        print(
            f"error: --base-params ({base}) is inside --output-root ({out_root}). That's a build output, "
            "not a base config -- it gets overwritten per plate. Use a tuned CSV outside the output root.",
            file=sys.stderr,
        )
        return 2
    issues = list_open_issues(args.repo, label=args.label)
    issues = select_issues_by_scope(issues, args.issues)
    # Beads/black-ref blocks for a barcode are often posted in a later comment, not the
    # opening body — fold the whole thread into each issue's body before parsing.
    for issue in issues:
        issue["body"] = issue_full_text(args.repo, issue)
    done = _load_done_barcodes(args.state_file) if args.skip_done else set()
    plan = plan_builds(issues, done_barcodes=done)
    if not plan:
        scope = f", issues={args.issues!r}" if args.issues else ""
        print(f"No processable issues on {args.repo} (label={args.label!r}{scope}).")
        return 0

    output_root = Path(args.output_root)
    print(f"Building {len(plan)} dataset(s) into {output_root}:")
    for number, barcode, _title, _body in plan:
        print(f"  {args.repo}#{number}  {barcode}")
    if args.dry_run:
        return 0

    failures: list[str] = []
    for _number, barcode, title, body in plan:
        print(f"\n=== {barcode} ===")
        rc = _build_one(
            barcode,
            title,
            body,
            output_root=output_root,
            base_params=args.base_params,
            variants=args.variants,
            file_type=args.file_type,
            select_first=args.select_first,
            channels_scope=args.channels_scope,
            canonical_variant=args.canonical_variant,
        )
        if rc != 0:
            failures.append(barcode)
            print(f"  ! build failed for {barcode} (exit {rc})", file=sys.stderr)

    built = len(plan) - len(failures)
    print(f"\nBuilt {built}/{len(plan)} dataset(s) under {output_root}.")
    if failures:
        print(f"Failed: {', '.join(failures)}", file=sys.stderr)
        return 1
    print("Open a barcode's processing_parameters.csv in the BFS GUI to tune per dataset.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
