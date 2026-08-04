"""Per-project bead-alignment orchestration and the durable transform record.

This is the packaged entry point behind ``bfs align``: for each processed project it resolves the
channel partition, fits the transforms from the bead calibration image, writes them as both the
machine-read ``configs/channel_alignment.json`` and the readable ``configs/channel_alignment.csv``,
renders bead QC when it is stale, and applies the result to the denoised TIFFs — cropping every
preprocessing output to the common valid FOV so they all share dims.

The registration math and the apply live in :mod:`bfs2.preprocessing.channel_alignment`; the QC
rendering in :mod:`bfs2.preprocessing.alignment_qc`. This module is only the orchestration and the
record, and it returns a summary rather than printing, so the CLI, the UI and tests can all consume
it.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

from bfs2.preprocessing.alignment_qc import (
    BEAD_QC_DIRNAME,
    bead_qc_is_current,
    bead_qc_signature,
    save_slice_png,
    write_bead_qc_manifest,
)
from bfs2.preprocessing.channel_alignment import (
    apply_channel_alignment_to_denoise_dir,
    generate_channel_alignment,
    parse_channel_list,
)

logger = logging.getLogger(__name__)

DENOISE_FOLDER = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
#: Fallback when the project was preprocessed with cropping disabled, so nothing carries ``_Crop``.
DENOISE_FOLDER_NOCROP = "BROffsetCorrected_AttenuationCorrected_Denoised"


def _resolve_denoise_dir(preprocessed: Path) -> Path:
    """The denoise output folder to align, preferring the crop layout when it exists."""
    crop_dir = preprocessed / DENOISE_FOLDER
    return crop_dir if crop_dir.is_dir() else preprocessed / DENOISE_FOLDER_NOCROP


def _sibling_crop_dirs(preprocessed: Path, denoise_dir: Path) -> list[Path]:
    """Preprocessing outputs next to ``denoise_dir`` to crop to the same bead-aligned dims.

    Matches the crop suffix the denoise dir itself carries, so a project preprocessed without
    cropping keeps its plain ``Raw`` / ``BROffsetCorrected`` folders in sync too. The folder set is
    the orchestrator's, so adding a preprocessing output only has to be recorded in one place.
    """
    from bfs2.preprocessing.orchestrator import ALIGN_SIBLING_BASES

    suffix = "_Crop" if denoise_dir.name.endswith("_Crop") else ""
    wanted = {f"{base}{suffix}" for base in ALIGN_SIBLING_BASES}
    if not preprocessed.is_dir():
        return []
    return [d for d in sorted(preprocessed.iterdir()) if d.is_dir() and d.name in wanted and d != denoise_dir]


def resolve_channels(
    channel_names: list[str],
    *,
    ref_channel: str = "",
    ref_camera_channels: str = "",
    align_channels: str = "auto",
) -> tuple[str, list[str], list[str]]:
    """``(reference, reference_camera, moving)`` for a bead image's own channel names.

    Thin wrapper over :func:`bfs2.preprocessing.channel_alignment.resolve_alignment_channels` — the
    single source of truth shared with the pipeline and the Streamlit page, so the CLI can't drift
    from what preprocessing will actually apply. ``align_channels`` overrides the derived moving set
    with an explicit comma list; ``auto`` (the default) takes everything not on the reference camera.
    """
    from bfs2.preprocessing.channel_alignment import parse_channel_list, resolve_alignment_channels

    reference, camera, moving = resolve_alignment_channels(
        channel_names, ref_channel=ref_channel, ref_camera_channels=ref_camera_channels
    )
    if align_channels.strip().lower() not in ("", "auto"):
        wanted = {c.lower() for c in parse_channel_list(align_channels)}
        movable = moving  # keep the pre-filter set: it is what the message must offer the user
        moving = [c for c in movable if c.strip().lower() in wanted]
        if not moving:
            raise ValueError(
                f"--align-channels {align_channels!r} matched none of the movable channels "
                f"(reference camera {camera}, movable {movable}). Channel names come from the image "
                f"metadata; use --ref-camera-channels to change which ones are treated as reference."
            )
    return reference, camera, moving


def read_roles_and_names(params_csv: Path) -> tuple[dict[str, int], dict[str, int]]:
    """``(name->index, role->index)`` from a params CSV — ``ch{i}_name`` rows give the
    channel-name→index map; ``nuclei/cyto/bf_channel_index`` give the role→index map (so we
    can resolve ``--align-channels 488`` and the brightfield reference to concrete indices)."""
    import csv

    name_to_idx: dict[str, int] = {}
    role_idx: dict[str, int] = {}
    keymap = {"nuclei_channel_index": "nuclei", "cyto_channel_index": "cyto", "bf_channel_index": "brightfield"}
    with open(params_csv, newline="") as fh:
        for row in csv.reader(fh):
            if len(row) < 2:
                continue
            key, val = row[0].strip(), row[1].strip()
            m = re.fullmatch(r"ch(\d+)_name", key)
            if m and val:
                name_to_idx[val.strip().lower()] = int(m.group(1))
            elif key in keymap and val.lstrip("-").isdigit() and int(val) >= 0:
                role_idx[keymap[key]] = int(val)
    return name_to_idx, role_idx


def _discover_projects(root: Path, want: list[str]) -> list[Path]:
    """Processed project dirs under ``root``, or ``[root]`` when it is itself one.

    A project is identified by ``configs/processing_parameters.csv``. ``want`` restricts the result
    to those barcodes; empty means all.
    """
    if (root / "configs" / "processing_parameters.csv").exists():
        return [root]
    out: list[Path] = []
    for child in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        if (child / "configs" / "processing_parameters.csv").exists() and (not want or child.name in want):
            out.append(child)
    return out


def _beads_path(project_dir: Path, override: str) -> str | None:  # pragma: no cover - I/O
    """The bead calibration image for a project, or ``None`` if it has no sidecar.

    Reads ``<barcode>.beads_source.json`` (written by the filelist builder), preferring the key for
    the running platform so the same sidecar works from Windows and from WSL/Linux.
    """
    if override:
        return override
    src = project_dir / f"{project_dir.name}.beads_source.json"
    if not src.exists():
        # also accept it next to configs
        for cand in (project_dir / "beads_source.json", project_dir.parent / f"{project_dir.name}.beads_source.json"):
            if cand.exists():
                src = cand
                break
    if not src.exists():
        return None
    data = json.loads(src.read_text())
    for key in ("windows" if sys.platform.startswith("win") else "linux", "linux", "windows", "s3", "vast_path_raw"):
        if data.get(key):
            return data[key]
    return None


def _voxel_um(params_csv: Path) -> tuple[float, float, float]:
    """``(z, y, x)`` voxel spacing in microns from a params CSV, defaulting to 1.0 per axis.

    Residuals are reported in microns, so this is what makes a fit comparable across datasets.
    """
    import csv

    xy = z = 1.0
    with open(params_csv, newline="") as fh:
        for row in csv.reader(fh):
            if len(row) >= 2 and row[1].strip():
                try:
                    if row[0].strip() == "voxel_xy_um":
                        xy = float(row[1])
                    elif row[0].strip() == "voxel_z_um":
                        z = float(row[1])
                except ValueError:
                    pass
    return (z, xy, xy)


def transform_rows(barcode: str, summary: dict[str, Any]) -> list[dict[str, Any]]:
    """One flat row per aligned channel: stats plus the fitted transform equation itself.

    The JSON is what the pipeline consumes; this is the human/archival record of the same numbers,
    so a run can be audited without parsing JSON. Both the per-barcode
    ``configs/channel_alignment.csv`` and the cross-barcode report are built from this one helper,
    so the two cannot drift. Affine fills ``a00..a22`` + ``b0..b2``; translation fills ``dz,dy,dx``;
    the columns that don't apply are left blank so one schema covers both.
    """
    voxel = list(summary.get("voxel_um") or [1.0, 1.0, 1.0])
    kind = summary.get("transform_kind", "")
    rows: list[dict[str, Any]] = []
    for ch in summary.get("channels", []):
        result = summary["per_channel"][ch]["result"]
        row: dict[str, Any] = {
            "barcode": barcode,
            "channel": ch,
            "reference": summary.get("ref_channel", ""),
            "transform": kind,
            "voxel_z_um": voxel[0],
            "voxel_xy_um": voxel[1],
            "n_beads": result["n_beads_matched"],
            "pre_median_um": result["pre"]["median_um"],
            "post_median_um": result["post"]["median_um"],
            "pre_p95": result["pre"]["p95"],
            "post_p95": result["post"]["p95"],
            "ncc_pre": result["ncc_pre"],
            "ncc_post": result["ncc_post"],
        }
        t = result["transform"]
        if kind == "affine":
            for i in range(3):
                for j in range(3):
                    row[f"a{i}{j}"] = t[i][j]
                row[f"b{i}"] = t[i][3]
        else:
            row["dz"], row["dy"], row["dx"] = t[0], t[1], t[2]
        rows.append(row)
    return rows


#: Column order for the transform record. One schema for both transform kinds.
TRANSFORM_CSV_FIELDS = [
    "barcode",
    "channel",
    "reference",
    "transform",
    "voxel_z_um",
    "voxel_xy_um",
    "n_beads",
    "pre_median_um",
    "post_median_um",
    "pre_p95",
    "post_p95",
    "ncc_pre",
    "ncc_post",
    *[f"a{i}{j}" for i in range(3) for j in range(3)],
    "b0",
    "b1",
    "b2",
    "dz",
    "dy",
    "dx",
]


def write_transform_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write the transform record CSV (``TRANSFORM_CSV_FIELDS`` order, blanks where N/A)."""
    import csv as _csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=TRANSFORM_CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in TRANSFORM_CSV_FIELDS})


def align_project(
    project: Path,
    *,
    align_channels: str = "auto",
    ref_channel: str = "",
    ref_camera_channels: str = "",
    transform: str = "affine",
    beads: str = "",
    check_all_beads: bool = False,
    qc: bool = True,
    force_qc: bool = False,
    qc_dir: str = "",
    min_distance: int = 5,
    threshold_rel: float = 0.2,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fit, record, QC and apply the channel alignment for ONE processed project.

    Returns ``{"barcode", "rows", "ref_channel", "channels", "qc_dir", "qc_written", "applied"}``.
    ``rows`` are the :func:`transform_rows` records (also written to
    ``configs/channel_alignment.csv``). ``applied`` is the
    :func:`apply_channel_alignment_to_denoise_dir` summary, or ``None`` under ``dry_run``.

    Raises ``FileNotFoundError``/``ValueError`` from the fit — the caller decides whether one bad
    project aborts a batch.
    """
    from bfs2.preprocessing.orchestrator import scene_crop_origins

    params_csv = project / "configs" / "processing_parameters.csv"
    name_to_idx, _roles = read_roles_and_names(params_csv)
    voxel_um = _voxel_um(params_csv)
    bead_path = _beads_path(project, beads)
    if not bead_path:
        raise FileNotFoundError(
            f"No bead calibration image for {project.name}: pass beads=..., or add "
            f"{project.name}.beads_source.json next to the project."
        )

    # "auto" lets the library derive the moving set from the bead image's own channel names —
    # everything not on the reference camera — so a new fluorophore needs no flag.
    explicit_moving = [] if align_channels.strip().lower() in ("", "auto") else parse_channel_list(align_channels)

    summary = generate_channel_alignment(
        bead_path,
        project / "configs" / "channel_alignment.json",
        moving_channels=explicit_moving,
        transform_kind=transform,
        voxel_um=voxel_um,
        ref_channel=ref_channel or None,
        ref_camera_channels=ref_camera_channels,
        skip_missing_channels=True,  # a missing channel skips only that channel (batch mode)
        min_distance=min_distance,
        threshold_rel=threshold_rel,
    )

    rows = transform_rows(project.name, summary)
    write_transform_csv(project / "configs" / "channel_alignment.csv", rows)

    # Bead QC depends only on the bead dataset, so render it once and skip it thereafter.
    out_qc_dir = Path(qc_dir) if qc_dir else project / "configs" / BEAD_QC_DIRNAME
    signature = bead_qc_signature(bead_path, summary["channels"], transform)
    qc_written = bool(qc and (force_qc or not bead_qc_is_current(out_qc_dir, signature)))
    if qc_written:
        out_qc_dir.mkdir(parents=True, exist_ok=True)
        ref_vol = summary["volumes"][summary["ref_channel"]]
        for ch in summary["channels"]:
            per = summary["per_channel"][ch]
            if check_all_beads:
                (out_qc_dir / f"radial_{ch}.json").write_text(
                    json.dumps({"pre": per["result"]["radial_pre"], "post": per["result"]["radial_post"]}, indent=2)
                )
            save_slice_png(ref_vol, out_qc_dir / f"{ch}_reference.png")
            save_slice_png(per["moving"], out_qc_dir / f"{ch}_before.png")
            save_slice_png(per["aligned"], out_qc_dir / f"{ch}_after.png")
        write_bead_qc_manifest(out_qc_dir, signature)

    applied = None
    if not dry_run:
        preprocessed = project / "preprocessed"
        denoise_dir = _resolve_denoise_dir(preprocessed)
        scene_names = [p.name for p in denoise_dir.iterdir() if p.is_dir()] if denoise_dir.is_dir() else []
        applied = apply_channel_alignment_to_denoise_dir(
            denoise_dir,
            summary["transforms"],
            name_to_idx,
            also_crop_dirs=_sibling_crop_dirs(preprocessed, denoise_dir),
            # An affine is fit in full-FOV coords; cropped stacks need each scene's crop origin
            # (recorded by preprocessing in configs/detected_crops.csv) to rebase the matrix.
            scene_origins=scene_crop_origins({}, preprocessed, scene_names),
            reference_channels=[summary["ref_channel"], *parse_channel_list(ref_camera_channels)],
        )

    return {
        "barcode": project.name,
        "rows": rows,
        "ref_channel": summary["ref_channel"],
        "channels": summary["channels"],
        "qc_dir": str(out_qc_dir),
        "qc_written": qc_written,
        "applied": applied,
    }


def align_projects(
    project_root: str | Path,
    *,
    barcodes: str = "all",
    align_channels: str = "auto",
    ref_channel: str = "",
    ref_camera_channels: str = "",
    transform: str = "affine",
    beads: str = "",
    check_all_beads: bool = False,
    qc: bool = True,
    force_qc: bool = False,
    qc_dir: str = "",
    min_distance: int = 5,
    threshold_rel: float = 0.2,
    dry_run: bool = False,
    output: str = "",
) -> dict[str, Any]:
    """Align every processed project under ``project_root``; the entry point behind ``bfs align``.

    One project failing (no bead image, unresolvable channels) is recorded and the rest continue —
    a batch must not abort on a single bad barcode. Writes the cross-barcode report to ``output``
    (default ``<project_root>/alignment_report.csv``) using the same schema and helper as each
    project's own record, so the two cannot drift.

    Returns ``{"projects": [...], "failed": [(name, error)], "report_path": str, "rows": [...]}``.
    """
    # The fit dispatches on `kind == "affine"`, so an unrecognised value silently degrades to
    # translation and the run is labelled with a transform it never used. Reject it here rather
    # than in each front end: the wrappers take the value from a free-text prompt.
    if transform not in ("affine", "translation"):
        raise ValueError(f"Unknown transform {transform!r}. Valid: 'affine' (default) or 'translation'.")
    root = Path(project_root)
    want = [b.strip() for b in barcodes.split(",") if b.strip() and b.strip().lower() != "all"]
    projects = _discover_projects(root, want)
    if not projects:
        raise FileNotFoundError(f"No processed projects under {root} (looked for configs/processing_parameters.csv).")

    results: list[dict[str, Any]] = []
    failed: list[tuple[str, str]] = []
    rows: list[dict[str, Any]] = []
    for proj in projects:
        try:
            result = align_project(
                proj,
                align_channels=align_channels,
                ref_channel=ref_channel,
                ref_camera_channels=ref_camera_channels,
                transform=transform,
                beads=beads,
                check_all_beads=check_all_beads,
                qc=qc,
                force_qc=force_qc,
                qc_dir=qc_dir,
                min_distance=min_distance,
                threshold_rel=threshold_rel,
                dry_run=dry_run,
            )
        except (FileNotFoundError, ValueError) as exc:  # one bad barcode must not abort the batch
            logger.warning("%s: skipping (%s)", proj.name, exc)
            failed.append((proj.name, str(exc)))
            continue
        results.append(result)
        rows.extend(result["rows"])

    report_path = Path(output) if output else root / "alignment_report.csv"
    write_transform_csv(report_path, rows)
    return {"projects": results, "failed": failed, "report_path": str(report_path), "rows": rows}
