"""GitHub-issue-driven bead-alignment inspection (AICS/FMS-internal).

The alignment workflow itself lives in the **installed package** — run ``bfs align`` (see
:mod:`bfs2.preprocessing.alignment_run`). This script exists only for the modes that cannot be
packaged because they read AICS-internal infrastructure: scoring a bead file straight from a GitHub
issue thread, or a single bead file by path. Everything else is imported from ``bfs2`` so there is
exactly one implementation.

``--project-root`` still works and simply delegates to ``bfs align``.

Usage::

    python -m bfs2.tools.align_channels --issues 69-76 --repo <owner/repo>
    python -m bfs2.tools.align_channels --beads-file <path> [--transform affine]
    python -m bfs2.tools.align_channels --project-root <root>   # same as: bfs align --project-root ...
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

# Single source of truth: the registration math, QC rendering and per-project orchestration all
# live in the installed package, so this script and the pipeline can never diverge.
from bfs2.preprocessing.alignment_qc import (  # noqa: F401 - re-exported for the QC modes
    BEAD_QC_DIRNAME,
    max_projections,
    norm01,
    overlay_rgb,
    save_detection_qc,
    save_qc_stacks,
    save_slice_png,
    save_zbinned_zoom_montages,
    select_beads_by_radius,
    to_uint16_stretch,
    zbin_edges,
)
from bfs2.preprocessing.alignment_run import (  # noqa: F401 - re-exported public API
    TRANSFORM_CSV_FIELDS,
    align_projects,
    read_roles_and_names,
    resolve_channels,
    transform_rows,
    write_transform_csv,
)
from bfs2.preprocessing.channel_alignment import (  # noqa: F401 - re-exported public API
    align_backend,
    align_channel_dual,
    alignment_stats,
    apply_affine,
    apply_translation,
    coarse_shift,
    compute_channel_alignment,
    detect_beads,
    estimate_affine,
    estimate_translation,
    inlier_pairs,
    intensity_summary,
    load_channels,
    match_beads,
    match_channels_guided,
    ncc,
    radial_profile,
    reject_outlier_pairs,
    residuals_voxels,
    transform_points,
    transform_to_json,
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project-root", default="", help="Root holding <barcode>/ processed project folders.")
    p.add_argument("--barcodes", default="all", help="Comma list of barcodes, or 'all'.")
    p.add_argument(
        "--issues",
        default="",
        help="GitHub issue range/list (e.g. 69-76) — inspect calibration straight from the issues "
        "(the beads path lives in the issue, not FMS): fetch, load each bead image, score. No processed "
        "data needed; writes a report only. Needs GITHUB_TOKEN + FMS access.",
    )
    p.add_argument("--repo", default="AllenCell/lumenoid-program", help="Issue repo for --issues.")
    p.add_argument("--label", default="dataset", help="Issue label filter for --issues.")
    p.add_argument(
        "--beads-file",
        default="",
        help="Score a single bead image file directly (no GitHub/project needed): load it, infer BF "
        "from its channel names, score each --align-channels. Good for a quick one-off / stress test.",
    )
    p.add_argument("--barcode", default="", help="Label for --beads-file rows (default: the file stem).")
    p.add_argument("--issue", default="", help="GitHub issue number to record in the report (for --beads-file).")
    p.add_argument(
        "--align-channels",
        default="auto",
        help="Channel NAMES to transform onto the reference (default 'auto': every channel that is "
        "not on the reference camera).",
    )
    p.add_argument(
        "--ref-channel",
        default="",
        help="Reference channel NAME the fit registers against — a fluorescence channel on the "
        "reference camera. Default: auto-detect from the channel names.",
    )
    p.add_argument(
        "--ref-camera-channels",
        default="",
        help="Comma-separated channel NAMES sharing the reference camera; these are never warped. "
        "Default: auto-detect. Names come from the image metadata, so any convention works.",
    )
    p.add_argument(
        "--transform",
        default="affine",
        choices=["affine", "translation"],
        help="Transform model (default affine: also corrects rotation/scale/shear).",
    )
    p.add_argument("--beads", default="", help="Override bead image path (else read <barcode>.beads_source.json).")
    p.add_argument("--check-all-beads", action="store_true", help="Include the full per-bead radial residual profile.")
    p.add_argument(
        "--qc",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write human-QC outputs per bead dataset into <project>/configs/bead_qc: 4 Z-binned "
        "per-bead zoom montages (bottom->top of the stack; tight crops, raw/rigid/affine x 3 axes, "
        "per-bin residual), a bead-detection overlay, before/after slices, and 2-channel "
        "raw/rigid/affine z-stack TIFFs (reference+FL) for napari. Computes BOTH transform matrices "
        "regardless of --transform, so the montages compare them. Use --no-qc to skip.",
    )
    p.add_argument(
        "--force-qc",
        action="store_true",
        help="Regenerate QC even when it already matches the bead image (QC depends only on the "
        "bead dataset, so it is normally written once and skipped thereafter).",
    )
    p.add_argument("--qc-dir", default="", help="Override the QC output dir (default <project>/configs/bead_qc).")
    p.add_argument("--min-distance", type=int, default=5, help="Bead peak min separation (voxels).")
    p.add_argument("--threshold-rel", type=float, default=0.2, help="Bead peak relative intensity threshold.")
    p.add_argument("--dry-run", action="store_true", help="Compute + report only; do NOT modify any TIFFs.")
    p.add_argument("--output", default="", help="Report CSV (default <project-root>/alignment_report.csv).")
    p.add_argument(
        "--python",
        default="",
        help="Re-run under this external Python (e.g. the Windows/pyenv one with FMS + \\allen access) — "
        "needed when invoked from WSL2. Also read from $BFS_WIN_PYTHON.",
    )
    return p


def _qc_dir_for(args: argparse.Namespace, project: Path | None = None) -> Path:
    """Where this run's bead QC goes: ``--qc-dir``, else ``<project>/configs/bead_qc``."""
    if args.qc_dir:
        return Path(args.qc_dir)
    if project is not None:
        return project / "configs" / BEAD_QC_DIRNAME
    base = Path(args.output).parent if args.output else Path(".")
    return base / BEAD_QC_DIRNAME


def _safe_filename_part(text: str, limit: int = 120) -> str:
    """An issue title reduced to something every filesystem accepts.

    Issue titles routinely carry ``:``, ``?`` and ``"`` (barcode/date prefixes, questions), all of
    which are illegal in a Windows filename — so writing the raw title aborts the whole ``--issues``
    run with ``OSError`` after the GitHub fetch has already been paid for.
    """
    return re.sub(r"[^\w.\- ]+", "_", text).strip(" .")[:limit]


def _lookup_channel(vols: dict[str, Any], ch: str) -> Any:
    """Case-insensitive channel lookup by name; None if absent."""
    if ch in vols:
        return vols[ch]
    return next((v for n, v in vols.items() if n.strip().lower() == ch.lower()), None)


def _score_channel(  # pragma: no cover - image I/O
    label: str,
    mv: Any,
    bf_vol: Any,
    bf_name: str,
    ch: str,
    args: argparse.Namespace,
    qc_dir: Path,
    voxel_um: tuple[float, float, float] = (1.0, 1.0, 1.0),
    issue_num: Any = None,
    scope: str = "",
    date: str = "",
) -> dict[str, Any]:
    """Register one FL channel to BF, print + return the report row, and (if --qc) write
    the detection QC + montage + rigid/affine z-stack TIFFs. Detection/matching runs once on the
    GPU (when available); both transform matrices are estimated from the same beads when --qc."""
    kinds = ("translation", "affine") if args.qc else (args.transform,)
    alns, mm, ff = align_channel_dual(
        mv,
        bf_vol,
        ch,
        kinds=kinds,
        voxel_um=voxel_um,
        min_distance=args.min_distance,
        threshold_rel=args.threshold_rel,
    )
    result, _ = alns[args.transform]
    row = _report_row(label, ch, result, issue_num, scope, date)
    print(
        f"  {ch}->{bf_name}: {result['n_beads_matched']} matched / {result.get('n_beads_used', '?')} used for fit "
        f"({result['n_beads_fixed']} in {bf_name}), residual median "
        f"{result['pre']['median']:.2f}->{result['post']['median']:.2f} vox "
        f"({result['pre']['median_um']:.3f}->{result['post']['median_um']:.3f} um), "
        f"NCC {result['ncc_pre']:.3f}->{result['ncc_post']:.3f}, coarse={result['coarse_shift']}"
    )
    if args.check_all_beads:
        print(f"    radial pre : {[round(b['median_residual'], 2) for b in result['radial_pre']]}")
        print(f"    radial post: {[round(b['median_residual'], 2) for b in result['radial_post']]}")
    if args.qc:
        import numpy as np

        rigid_aln, affine_aln = alns["translation"][1], alns["affine"][1]
        rigid_t = np.asarray(alns["translation"][0]["transform"], dtype=np.float64)
        affine_t = np.asarray(alns["affine"][0]["transform"], dtype=np.float64)
        # Per-bead residuals over ALL matched beads (QC shows every bead, incl. rejected blobs).
        res_raw = residuals_voxels(mm, ff, np.zeros(3), "translation")
        res_rigid = residuals_voxels(mm, ff, rigid_t, "translation")
        res_affine = residuals_voxels(mm, ff, affine_t, "affine")
        n_fl, n_bf = save_detection_qc(
            qc_dir / f"{label}_{ch}_detect.png",
            bf_vol,
            mv,
            bf_name,
            ch,
            args.min_distance,
            args.threshold_rel,
            mm,
            ff,
        )
        n_z = save_zbinned_zoom_montages(
            qc_dir,
            label,
            ch,
            bf_vol,
            mv,
            rigid_aln,
            affine_aln,
            mm,
            ff,
            res_raw,
            res_rigid,
            res_affine,
            bf_name,
            voxel_um,
        )
        save_qc_stacks(qc_dir, label, ch, bf_vol, mv, rigid_aln, affine_aln)
        print(
            f"    detection QC -> {label}_{ch}_detect.png "
            f"({n_fl} matched beads shown at min_distance={args.min_distance}, threshold_rel={args.threshold_rel})"
        )
        print(
            f"    QC -> {n_z} Z-binned zoom montages {label}_{ch}_zoom_z*.png + "
            f"2-channel {label}_{ch}_{{raw,rigid,affine}}.tif (napari)"
        )
    return row


def align_one_file(args: argparse.Namespace) -> int:  # pragma: no cover - FMS/image I/O
    """Score a single bead image file directly (no GitHub, no project)."""
    label = args.barcode or Path(args.beads_file).stem
    print(f"Loading bead image: {args.beads_file}")
    vols = load_channels(args.beads_file)
    print(f"  channels: {list(vols)}")
    try:
        bf_name, camera, align_names = resolve_channels(
            list(vols),
            ref_channel=args.ref_channel,
            ref_camera_channels=args.ref_camera_channels,
            align_channels=args.align_channels,
        )
    except ValueError as exc:
        print(f"  {exc}", file=sys.stderr)
        return 1
    print(f"  reference camera {camera}, registering {align_names} against '{bf_name}'.")
    qc_dir = _qc_dir_for(args)
    scope, date = scope_and_date_from_name(Path(args.beads_file).name)
    rows: list[dict[str, Any]] = []
    for ch in align_names:
        if ch == bf_name:
            continue  # don't align the reference to itself
        mv = _lookup_channel(vols, ch)
        if mv is None:
            print(f"  {ch}: not in bead image; skipping.", file=sys.stderr)
            continue
        rows.append(
            _score_channel(
                label,
                mv,
                vols[bf_name],
                bf_name,
                ch,
                args,
                qc_dir,
                issue_num=args.issue or None,
                scope=scope,
                date=date,
            )
        )
    out = Path(args.output) if args.output else Path(f"alignment_{label}.csv")
    _write_report(out, rows)
    print(f"\nWrote {out}.")
    return 0


def align_from_issues(args: argparse.Namespace) -> int:  # pragma: no cover - github + FMS I/O
    """Inspect channel alignment straight from GitHub issues (beads path lives in the issue).
    For each issue: parse the beads path, load the bead image, infer BF from its channel names,
    score each FL channel, and record per-channel intensity. Writes a calibration report only."""
    from bfs2.tools.build_filelists_from_issues import select_issues_by_scope
    from bfs2.tools.fms_barcode_filelist import normalize_vast_path, parse_issue
    from bfs2.tools.github_issue_state import issue_full_text, list_open_issues

    issues = select_issues_by_scope(list_open_issues(args.repo, label=args.label), args.issues)
    style = "unc" if sys.platform.startswith("win") else "posix"
    # Beads/black-ref blocks are often posted in a later comment (per barcode), not the
    # opening body — so fetch the full thread (body + all comments) for each issue.
    full_text = {issue.get("number"): issue_full_text(args.repo, issue) for issue in issues}
    # Dump the raw issue texts alongside the report so every issue can be inspected.
    dump_dir = (Path(args.output).parent if args.output else Path(".")) / "issue_texts"
    dump_dir.mkdir(parents=True, exist_ok=True)
    combined = [f"# GitHub issues {args.repo} — alignment inspection\n"]
    for issue in issues:
        num, title = issue.get("number"), issue.get("title", "")
        body = full_text[num]
        (dump_dir / f"issue_{num}_{_safe_filename_part(title)}.txt").write_text(f"# {title} (#{num})\n\n{body}\n")
        combined.append(f"\n\n---\n\n## #{num}  {title}\n\n{body}\n")
    (dump_dir / "all_issues.md").write_text("".join(combined))
    print(f"Dumped {len(issues)} issue text(s) to {dump_dir}")
    qc_dir = _qc_dir_for(args)
    rows: list[dict[str, Any]] = []
    for issue in issues:
        try:
            ds = parse_issue(issue.get("title", ""), full_text[issue.get("number")])
        except Exception as exc:  # noqa: BLE001
            print(f"  #{issue.get('number')}: parse failed ({exc}); skipping", file=sys.stderr)
            continue
        if not ds.beads_vast_path_raw:
            print(f"  {ds.barcode} (#{issue.get('number')}): no beads block; skipping", file=sys.stderr)
            continue
        beads_path = normalize_vast_path(ds.beads_vast_path_raw, style)
        scope, date = scope_and_date_from_name(Path(beads_path).name)
        print(f"Issue #{issue.get('number')} {ds.barcode} ({scope} {date}): loading beads {beads_path}")
        vols = load_channels(beads_path)  # all channels
        try:
            bf_name, camera, chans = resolve_channels(
                list(vols),
                ref_channel=args.ref_channel,
                ref_camera_channels=args.ref_camera_channels,
                align_channels=args.align_channels,
            )
        except ValueError as exc:
            print(f"  {ds.barcode}: {exc}", file=sys.stderr)
            continue
        print(f"  {ds.barcode}: reference camera {camera}, registering {chans} against '{bf_name}'")
        for ch in chans:
            mv = _lookup_channel(vols, ch)
            if mv is None:
                continue
            rows.append(
                _score_channel(
                    ds.barcode,
                    mv,
                    vols[bf_name],
                    bf_name,
                    ch,
                    args,
                    qc_dir,
                    issue_num=issue.get("number"),
                    scope=scope,
                    date=date,
                )
            )
    out = Path(args.output) if args.output else Path("alignment_issues_report.csv")
    _write_report(out, rows)
    print(f"\nWrote {out} ({len(rows)} channel rows across the issues) — inspect residuals + intensity per scope.")
    return 0


def scope_and_date_from_name(name: str) -> tuple[str, str]:
    """Extract the Nikon microscope tag and 8-digit acquisition date from a bead filename
    (e.g. ``3500008293_20260616_40X_Nikon0_Beads.nd2`` -> ("Nikon0", "20260616")). Missing
    parts come back as empty strings."""
    scope = re.search(r"Nikon\s*\d+", name, re.IGNORECASE)
    date = re.search(r"(?:19|20)\d{6}", name)
    return (scope.group(0).replace(" ", "") if scope else "", date.group(0) if date else "")


def _report_row(
    barcode: str,
    ch: str,
    result: dict[str, Any],
    issue: Any = None,
    scope: str = "",
    date: str = "",
) -> dict[str, Any]:
    return {
        "issue": issue if issue is not None else "",
        "scope": scope,
        "date": date,
        "barcode": barcode,
        "channel": ch,
        "transform": result["transform_type"],
        "n_beads_matched": result["n_beads_matched"],
        "n_beads_used": result.get("n_beads_used", result["n_beads_matched"]),
        "n_beads_fl": result["n_beads_moving"],
        "n_beads_bf": result["n_beads_fixed"],
        "coarse_shift": result["coarse_shift"],
        "pre_median": result["pre"]["median"],
        "post_median": result["post"]["median"],
        "pre_p95": result["pre"]["p95"],
        "post_p95": result["post"]["p95"],
        "pre_median_um": result["pre"]["median_um"],
        "post_median_um": result["post"]["median_um"],
        "ncc_pre": result["ncc_pre"],
        "ncc_post": result["ncc_post"],
        "fl_mean": result["intensity_fl"]["mean"],
        "fl_p99": result["intensity_fl"]["p99"],
        "bf_mean": result["intensity_bf"]["mean"],
        "bf_p99": result["intensity_bf"]["p99"],
    }


def _write_report(out: Path, rows: list[dict[str, Any]]) -> None:
    import csv as _csv

    fields = [
        "issue",
        "scope",
        "date",
        "barcode",
        "channel",
        "transform",
        "n_beads_matched",
        "n_beads_used",
        "n_beads_fl",
        "n_beads_bf",
        "coarse_shift",
        "pre_median",
        "post_median",
        "pre_p95",
        "post_p95",
        "pre_median_um",
        "post_median_um",
        "ncc_pre",
        "ncc_post",
        "fl_mean",
        "fl_p99",
        "bf_mean",
        "bf_p99",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - orchestration/I-O
    args = _parser().parse_args(argv)
    from bfs2.tools._winpy import maybe_reexec

    maybe_reexec(__file__, args.python)  # hand off to the FMS-capable Python if configured
    if args.beads_file:
        return align_one_file(args)
    if args.issues:
        return align_from_issues(args)
    if not args.project_root:
        print("error: pass --project-root (processed projects) or --issues (inspect from GitHub).", file=sys.stderr)
        return 2

    # The project path is packaged — delegate rather than keeping a second implementation. This is
    # exactly what `bfs align` runs, so an installed environment needs no source checkout.
    from bfs2.cli_entry import BFS2Console

    return BFS2Console().align(
        project_root=args.project_root,
        barcodes=args.barcodes,
        align_channels=args.align_channels,
        ref_channel=args.ref_channel,
        ref_camera_channels=args.ref_camera_channels,
        transform=args.transform,
        beads=args.beads,
        check_all_beads=args.check_all_beads,
        # `no_qc`, not `qc`: Fire has no --no-<flag> negation, so the console parameter is named for
        # the flag the wrappers pass. argparse's BooleanOptionalAction gives us `args.qc`.
        no_qc=not args.qc,
        force_qc=args.force_qc,
        qc_dir=args.qc_dir,
        min_distance=args.min_distance,
        threshold_rel=args.threshold_rel,
        dry_run=args.dry_run,
        output=args.output,
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
