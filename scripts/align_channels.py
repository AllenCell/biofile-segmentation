"""Camera/channel alignment for label-free training.

On dual-camera microscopes the fluorescence channels (e.g. 488 membrane, 640 nuclei) are
imaged on a different camera than brightfield, so they can be offset/rotated relative to it.
That misregistration degrades label-free membrane training. This tool, per barcode:

1. loads the barcode's **bead calibration image** (format-agnostic: nd2/czi/tiff/zarr),
2. detects beads in each requested FL channel and in brightfield, matches them, and fits a
   transform (**rigid translation** by default, or a **full 3D affine**) that maps each FL
   channel onto the pristine **brightfield reference**,
3. reports **pre/post alignment stats across the whole FOV** — per-bead residuals, whole-image
   NCC, and a **radial residual profile** (residual vs distance from the optical axis, since
   rotation/field distortion grows with radius),
4. **saves the transform per barcode** (`configs/channel_alignment.json`),
5. applies it to the denoised FL channel TIFFs of every stack (**brightfield untouched**), and
6. writes a full report + before/after images.

The bead transform is computed once and applied to all stacks of the barcode. Channels are
specified by name (``--align-channels 488,640`` default; any names allowed).

Usage::

    python scripts/align_channels.py --project-root <root> --barcodes 3500008771 \
        --align-channels 488,640 --transform translation [--check-all-beads] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# The pure registration math + pipeline apply live in bfs2 (single source of truth); this CLI
# imports them so the script and the pipeline never diverge.
from bfs2.preprocessing.channel_alignment import (  # noqa: F401 - re-exported public API
    align_backend,
    align_channel_dual,
    alignment_stats,
    apply_affine,
    apply_channel_alignment_to_denoise_dir,
    apply_translation,
    coarse_shift,
    compute_channel_alignment,
    detect_beads,
    estimate_affine,
    estimate_translation,
    generate_channel_alignment,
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

DENOISE_FOLDER = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"


# ---------------------------------------------------------------------------
# I/O (format-agnostic image loading + applying to preprocessed TIFFs)
# ---------------------------------------------------------------------------


def resolve_bf_channel(channel_names: list[str]) -> str | None:
    """The brightfield channel name from a list of channel names, using the fms tool's role
    classifier (brightfield = ``TL`` / ``Cam1 left``). Lets the issue-driven mode infer the
    BF reference from the bead image's own channel names."""
    from fms_barcode_filelist import classify_channel

    for n in channel_names:
        if classify_channel(n) == "brightfield":
            return n
    return None


def fallback_ref_channel(channel_names: list[str], align_names: list[str]) -> str | None:
    """Reference channel when the bead image has NO brightfield channel: prefer one NOT being
    aligned (e.g. 640, which shares the brightfield camera), else the highest-wavelength-looking
    name. So a beads file with only FL channels can still be QC'd against a fixed reference."""
    pool = [c for c in channel_names if c not in align_names] or list(channel_names)
    if not pool:
        return None

    def wavelength(name: str) -> int:
        m = re.search(r"\d+", name)
        return int(m.group()) if m else -1

    return max(pool, key=wavelength)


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


def max_projections(volume: Any) -> tuple[Any, Any, Any]:
    """Max-intensity projections of a (Z,Y,X) volume: (XY over Z, XZ over Y, YZ over X)."""
    import numpy as np

    v = np.asarray(volume)
    if v.ndim == 2:
        return v, v, v
    return v.max(axis=0), v.max(axis=1), v.max(axis=2)


def norm01(img: Any, lo_pct: float = 1.0, hi_pct: float = 99.5) -> Any:
    """Percentile-stretch to [0,1] for display; flat input -> zeros."""
    import numpy as np

    a = np.asarray(img, dtype=np.float64)
    lo, hi = np.percentile(a, lo_pct), np.percentile(a, hi_pct)
    if hi <= lo:
        lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def to_uint16_stretch(volume: Any) -> Any:
    """Linearly rescale a volume's [min, max] to the full uint16 range for display TIFFs:
    min -> 0, max -> 65535, everything in between preserved (no intensity clipping). Flat
    input -> zeros."""
    import numpy as np

    a = np.asarray(volume, dtype=np.float64)
    lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        return np.zeros(a.shape, dtype=np.uint16)
    return np.rint((a - lo) / (hi - lo) * 65535.0).astype(np.uint16)


def overlay_rgb(fixed_proj: Any, moving_proj: Any) -> Any:
    """Two-colour composite: fixed (BF) in magenta, moving (FL) in green.
    Perfect registration -> the two overlap and read grey/white; misalignment shows
    as magenta/green colour fringing."""
    import numpy as np

    f = norm01(fixed_proj)
    m = norm01(moving_proj)
    return np.dstack([f, m, f])  # R=B=fixed (magenta), G=moving (green)


def save_detection_qc(  # pragma: no cover - needs image + matplotlib
    png_path: Path,
    bf: Any,
    fl: Any,
    bf_name: str,
    channel: str,
    min_distance: int,
    threshold_rel: float,
    fl_pts: Any,
    bf_pts: Any,
) -> tuple[int, int]:
    """Overlay EVERY detected bead centroid (red circles) on the XY and XZ max projections
    of both the FL channel and the BF reference, so you can eyeball whether the detection
    thresholds catch all beads. ``fl_pts``/``bf_pts`` are the already-detected centroids from
    the alignment pass (no re-detection). Returns (n_fl_detected, n_bf_detected). Tune with
    --min-distance / --threshold-rel if beads are missed or noise is picked up."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print(f"  (matplotlib unavailable, skipping detection QC {png_path.name}: {exc})", file=sys.stderr)
        return (0, 0)

    panels = [
        (f"FL {channel}: {len(fl_pts)} beads", fl, fl_pts),
        (f"BF {bf_name}: {len(bf_pts)} beads", bf, bf_pts),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for r, (title, vol, pts) in enumerate(panels):
        xy, xz, _ = max_projections(vol)
        # XY: dots at (x, y); XZ: dots at (x, z)
        for c, (proj, xcol, ycol, cname) in enumerate([(xy, 2, 1, "XY (⊥Z)"), (xz, 2, 0, "XZ (⊥Y)")]):
            ax = axes[r][c]
            ax.imshow(norm01(proj), cmap="gray")
            if len(pts):
                ax.scatter(pts[:, xcol], pts[:, ycol], s=60, facecolors="none", edgecolors="red", linewidths=0.8)
            ax.set_title(f"{title}  —  {cname}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(
        f"{png_path.stem}  —  bead detection (min_distance={min_distance}, threshold_rel={threshold_rel})",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(png_path), dpi=110)
    plt.close(fig)
    return (int(len(fl_pts)), int(len(bf_pts)))


def save_qc_stacks(  # pragma: no cover - needs tifffile + image
    out_dir: Path,
    label: str,
    channel: str,
    bf: Any,
    fl_raw: Any,
    fl_rigid: Any,
    fl_affine: Any,
) -> None:
    """Write TWO-channel z-stacks (reference + FL) as ImageJ composite TIFFs for napari, one per
    stage — ``*_raw`` (before), ``*_rigid``, ``*_affine`` — so opening a file shows BOTH channels
    overlaid and the registration is directly visible: the FL channel snaps onto the reference
    from raw -> affine. Channel 0 = reference (640/BF camera), channel 1 = FL. uint16, each
    channel contrast-stretched to the full range (no intensity clipping)."""
    import numpy as np

    try:
        import tifffile
    except Exception as exc:  # noqa: BLE001
        print(f"  (tifffile unavailable, skipping stacks for {label} {channel}: {exc})", file=sys.stderr)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = to_uint16_stretch(bf)
    for name, fl in (("raw", fl_raw), ("rigid", fl_rigid), ("affine", fl_affine)):
        stack = np.stack([ref, to_uint16_stretch(fl)], axis=1)  # (Z, C=2, Y, X): [reference, FL]
        tifffile.imwrite(
            str(out_dir / f"{label}_{channel}_{name}.tif"),
            stack,
            imagej=True,
            metadata={"axes": "ZCYX", "mode": "composite"},
        )


def select_beads_by_radius(fixed_pts: Any, shape_yx: tuple[int, int], n: int) -> Any:
    """Indices of ``n`` beads spread from the optical axis (centre) out to the edge, by radius —
    so the zoom montage samples the whole field (affine/rotation error grows with radius)."""
    import numpy as np

    f = np.asarray(fixed_pts, dtype=np.float64)
    if f.shape[0] == 0:
        return np.empty(0, dtype=int)
    cy, cx = shape_yx[0] / 2.0, shape_yx[1] / 2.0
    radius = np.sqrt((f[:, 1] - cy) ** 2 + (f[:, 2] - cx) ** 2)
    order = np.argsort(radius)
    if f.shape[0] <= n:
        return order
    picks = np.linspace(0, f.shape[0] - 1, n).round().astype(int)
    return order[picks]


def _crop_projections(vol: Any, center: Any, half: int) -> tuple[Any, Any, Any]:
    """(XY, XZ, YZ) max projections of a cube of half-width ``half`` around ``center`` (z,y,x)."""
    import numpy as np

    v = np.asarray(vol)
    z, y, x = (int(round(c)) for c in center)
    zs = slice(max(0, z - half), z + half + 1)
    ys = slice(max(0, y - half), y + half + 1)
    xs = slice(max(0, x - half), x + half + 1)
    crop = v[zs, ys, xs]
    if crop.size == 0:
        z0 = np.zeros((1, 1))
        return z0, z0, z0
    return crop.max(axis=0), crop.max(axis=1), crop.max(axis=2)


def zbin_edges(z_values: Any, n_bins: int) -> Any:
    """``n_bins+1`` edges spanning the bead z-centroid range (bottom->top of the stack)."""
    import numpy as np

    z = np.asarray(z_values, dtype=np.float64)
    if z.size == 0:
        return np.linspace(0.0, 1.0, n_bins + 1)
    lo, hi = float(z.min()), float(z.max())
    if hi <= lo:
        hi = lo + 1.0
    return np.linspace(lo, hi, n_bins + 1)


def _zoom_grid(  # pragma: no cover - needs image + matplotlib
    png_path: Path,
    bf: Any,
    stages: list[tuple[str, Any]],
    centers: Any,
    labels: list[str],
    title: str,
    voxel_um: tuple[float, float, float],
    half: int,
) -> None:
    """Render one per-bead zoom grid: rows = beads (``centers`` + ``labels``), columns = 3 stages
    x 3 axes (XY/XZ/YZ) reference-vs-FL overlays cropped tight around each bead."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z_um, y_um, x_um = voxel_um
    aspects = [y_um / x_um, z_um / x_um, z_um / y_um]  # XY, XZ, YZ
    axis_names = ["XY", "XZ", "YZ"]
    nrows = len(centers)
    fig, axes = plt.subplots(nrows, 9, figsize=(15, 1.55 * nrows + 1.2), squeeze=False)
    for r, center in enumerate(centers):
        bf_proj = _crop_projections(bf, center, half)
        for s, (stage, fl_vol) in enumerate(stages):
            fl_proj = _crop_projections(fl_vol, center, half)
            for a in range(3):  # XY, XZ, YZ
                col = a * 3 + s
                ax = axes[r][col]
                ax.imshow(overlay_rgb(bf_proj[a], fl_proj[a]), aspect=aspects[a])
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"{axis_names[a]} {stage}", fontsize=8)
                if col == 0:
                    ax.set_ylabel(labels[r], fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(png_path), dpi=120)
    plt.close(fig)


def save_zbinned_zoom_montages(  # pragma: no cover - needs image + matplotlib
    qc_dir: Path,
    label: str,
    channel: str,
    bf: Any,
    fl_raw: Any,
    fl_rigid: Any,
    fl_affine: Any,
    moving_pts: Any,
    fixed_pts: Any,
    res_raw: Any,
    res_rigid: Any,
    res_affine: Any,
    bf_name: str,
    voxel_um: tuple[float, float, float] = (1.0, 1.0, 1.0),
    n_bins: int = 4,
    n_per_bin: int = 6,
    half: int = 10,
) -> int:
    """Per-bead zoom montages split into ``n_bins`` Z bins (bottom->top of the stack) so alignment
    is confirmed through the whole depth, not just one projection. Writes ``{label}_{channel}_
    zoom_z{k}.png`` for each non-empty bin; within a bin beads are sampled centre->edge by radius.
    Each row is labelled with the bead's z, radius, and affine residual; the figure title reports
    the bin's z-range and its median raw->rigid->affine residual overlay. Returns bins written."""
    import numpy as np

    try:
        import matplotlib  # noqa: F401 - probe availability; _zoom_grid does the real import
    except Exception as exc:  # noqa: BLE001
        print(f"  (matplotlib unavailable, skipping zoom montages for {label} {channel}: {exc})", file=sys.stderr)
        return 0
    ff = np.asarray(fixed_pts, dtype=np.float64)
    if ff.shape[0] == 0:
        print(f"  (no matched beads; skipping zoom montages for {label} {channel})", file=sys.stderr)
        return 0
    res_raw = np.asarray(res_raw, dtype=np.float64)
    res_rigid = np.asarray(res_rigid, dtype=np.float64)
    res_affine = np.asarray(res_affine, dtype=np.float64)
    shape_yx = (bf.shape[-2], bf.shape[-1])
    cy, cx = shape_yx[0] / 2.0, shape_yx[1] / 2.0
    stages = [("raw", fl_raw), ("rigid", fl_rigid), ("affine", fl_affine)]
    edges = zbin_edges(ff[:, 0], n_bins)
    written = 0
    for k in range(n_bins):
        lo, hi = edges[k], edges[k + 1]
        in_bin = (ff[:, 0] >= lo) & ((ff[:, 0] <= hi) if k == n_bins - 1 else (ff[:, 0] < hi))
        members = np.flatnonzero(in_bin)
        if members.size == 0:
            continue
        pick_local = select_beads_by_radius(ff[members], shape_yx, n_per_bin)
        pick = members[pick_local]
        labels = [
            f"z={ff[i, 0]:.0f}\nr={np.sqrt((ff[i, 1] - cy) ** 2 + (ff[i, 2] - cx) ** 2):.0f}\naff={res_affine[i]:.1f}"
            for i in pick
        ]
        title = (
            f"{label} {channel}→{bf_name}  Z bin {k + 1}/{n_bins}  z=[{lo:.0f},{hi:.0f}]  "
            f"{members.size} beads, residual raw→rigid→affine "
            f"{np.median(res_raw[members]):.2f}→{np.median(res_rigid[members]):.2f}→"
            f"{np.median(res_affine[members]):.2f} vox  (magenta={bf_name}, green={channel})"
        )
        _zoom_grid(qc_dir / f"{label}_{channel}_zoom_z{k + 1}.png", bf, stages, ff[pick], labels, title, voxel_um, half)
        written += 1
    return written


def _save_slice_png(vol: Any, out: Path) -> None:  # pragma: no cover - needs image + matplotlib
    import numpy as np

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        v = np.asarray(vol)
        mid = v[v.shape[0] // 2] if v.ndim == 3 else v
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.imsave(str(out), mid, cmap="gray")
    except Exception as exc:  # noqa: BLE001
        print(f"  (could not write {out}: {exc})", file=sys.stderr)


def _discover_projects(root: Path, want: list[str]) -> list[Path]:
    if (root / "configs" / "processing_parameters.csv").exists():
        return [root]
    out: list[Path] = []
    for child in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        if (child / "configs" / "processing_parameters.csv").exists() and (not want or child.name in want):
            out.append(child)
    return out


def _beads_path(project_dir: Path, override: str) -> str | None:  # pragma: no cover - I/O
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
        "--align-channels", default="488,640", help="Channel NAMES to align to brightfield (default 488,640)."
    )
    p.add_argument("--bf-channel", default="", help="Brightfield channel name (default: the bf_channel_index role).")
    p.add_argument("--transform", default="translation", choices=["translation", "affine"], help="Transform model.")
    p.add_argument("--beads", default="", help="Override bead image path (else read <barcode>.beads_source.json).")
    p.add_argument("--check-all-beads", action="store_true", help="Include the full per-bead radial residual profile.")
    p.add_argument(
        "--qc",
        action="store_true",
        help="Write human-QC outputs per bead dataset: 4 Z-binned per-bead zoom montages "
        "(bottom->top of the stack; tight crops, raw/rigid/affine x 3 axes, per-bin residual), a "
        "bead-detection overlay, and 2-channel raw/rigid/affine z-stack TIFFs (reference+FL) for "
        "napari. Computes BOTH transform matrices regardless of --transform.",
    )
    p.add_argument("--qc-dir", default="", help="Where to write --qc outputs (default <report-parent>/bead_qc).")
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


def _qc_dir_for(args: argparse.Namespace) -> Path:
    if args.qc_dir:
        return Path(args.qc_dir)
    base = Path(args.output).parent if args.output else Path(".")
    return base / "bead_qc"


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
    align_names = [c.strip() for c in args.align_channels.split(",") if c.strip()]
    label = args.barcode or Path(args.beads_file).stem
    print(f"Loading bead image: {args.beads_file}")
    vols = load_channels(args.beads_file)
    print(f"  channels: {list(vols)}")
    bf_name = args.bf_channel or resolve_bf_channel(list(vols)) or fallback_ref_channel(list(vols), align_names)
    if not bf_name or bf_name not in vols:
        print(f"  no reference channel found (have {list(vols)}); pass --bf-channel.", file=sys.stderr)
        return 1
    if not (args.bf_channel or resolve_bf_channel(list(vols))):
        print(f"  no brightfield channel; using '{bf_name}' as the reference (shared BF camera).")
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
    from build_filelists_from_issues import select_issues_by_scope
    from fms_barcode_filelist import normalize_vast_path, parse_issue
    from github_issue_state import issue_full_text, list_open_issues

    issues = select_issues_by_scope(list_open_issues(args.repo, label=args.label), args.issues)
    align_names = [c.strip() for c in args.align_channels.split(",") if c.strip()]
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
        (dump_dir / f"issue_{num}_{title}.txt".replace("/", "_")).write_text(f"# {title} (#{num})\n\n{body}\n")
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
        bf_name = args.bf_channel or resolve_bf_channel(list(vols)) or fallback_ref_channel(list(vols), align_names)
        if not bf_name or bf_name not in vols:
            print(f"  {ds.barcode}: no reference channel found in bead image; skipping", file=sys.stderr)
            continue
        if not (args.bf_channel or resolve_bf_channel(list(vols))):
            print(f"  {ds.barcode}: no brightfield channel; using '{bf_name}' as reference (shared BF camera)")
        for ch in align_names:
            if ch == bf_name:
                continue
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
    from _winpy import maybe_reexec

    maybe_reexec(__file__, args.python)  # hand off to the FMS-capable Python if configured
    if args.beads_file:
        return align_one_file(args)
    if args.issues:
        return align_from_issues(args)
    if not args.project_root:
        print("error: pass --project-root (processed projects) or --issues (inspect from GitHub).", file=sys.stderr)
        return 2

    root = Path(args.project_root)
    want = [b.strip() for b in args.barcodes.split(",") if b.strip() and b.strip().lower() != "all"]
    projects = _discover_projects(root, want)
    if not projects:
        print(f"No processed projects under {root}.", file=sys.stderr)
        return 1
    align_names = [c.strip() for c in args.align_channels.split(",") if c.strip()]

    report_rows: list[dict[str, Any]] = []
    for proj in projects:
        params = proj / "configs" / "processing_parameters.csv"
        name_to_idx, role_idx = read_roles_and_names(params)
        voxel_um = _voxel_um(params)
        # Brightfield reference: honor the --bf-channel override, else the project's
        # bf_channel_index role name (any name, not just TL) — matches the pre-refactor CLI.
        bf_name = args.bf_channel or next((n for n, i in name_to_idx.items() if i == role_idx.get("brightfield")), "")
        beads = _beads_path(proj, args.beads)
        if not beads:
            print(f"  {proj.name}: skipping (no beads path).", file=sys.stderr)
            continue
        print(f"Aligning {proj.name}: channels={align_names} -> bf={bf_name or 'auto'}, transform={args.transform}")
        try:
            summary = generate_channel_alignment(
                beads,
                proj / "configs" / "channel_alignment.json",
                moving_channels=align_names,
                transform_kind=args.transform,
                voxel_um=voxel_um,
                bf_channel=bf_name or None,
                skip_missing_channels=True,  # a missing channel skips only that channel (batch)
                min_distance=args.min_distance,
                threshold_rel=args.threshold_rel,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"  {proj.name}: skipping ({exc}).", file=sys.stderr)
            continue
        transforms = summary["transforms"]
        bf_name = summary["bf_channel"]
        bf_vol = summary["volumes"][bf_name]
        for ch in summary["channels"]:
            result = summary["per_channel"][ch]["result"]
            aligned = summary["per_channel"][ch]["aligned"]
            mv = summary["per_channel"][ch]["moving"]
            report_rows.append(
                {
                    "barcode": proj.name,
                    "channel": ch,
                    "n_beads": result["n_beads_matched"],
                    "pre_median_um": result["pre"]["median_um"],
                    "post_median_um": result["post"]["median_um"],
                    "pre_p95": result["pre"]["p95"],
                    "post_p95": result["post"]["p95"],
                    "ncc_pre": result["ncc_pre"],
                    "ncc_post": result["ncc_post"],
                }
            )
            print(
                f"  {ch}: matched {result['n_beads_matched']} beads; residual median "
                f"{result['pre']['median_um']:.3f}->{result['post']['median_um']:.3f} um, "
                f"NCC {result['ncc_pre']:.3f}->{result['ncc_post']:.3f}"
            )
            if args.check_all_beads:
                (proj / "configs").mkdir(parents=True, exist_ok=True)
                (proj / "configs" / f"alignment_radial_{ch}.json").write_text(
                    json.dumps({"pre": result["radial_pre"], "post": result["radial_post"]}, indent=2)
                )
            # before/after sample images
            idir = proj / "configs" / "alignment_images"
            _save_slice_png(bf_vol, idir / f"{ch}_bf_reference.png")
            _save_slice_png(mv, idir / f"{ch}_before.png")
            _save_slice_png(aligned, idir / f"{ch}_after.png")

        # Apply to the denoised FL TIFFs of every stack (brightfield untouched). The helper is
        # idempotent (per-scene .aligned sentinel), fails loud on an unmapped channel, and
        # edge-crops all channels to a common FOV.
        if not args.dry_run:
            denoise_dir = proj / "preprocessed" / DENOISE_FOLDER
            summary = apply_channel_alignment_to_denoise_dir(denoise_dir, transforms, name_to_idx)
            print(f"  applied transforms to denoised FL TIFFs under {denoise_dir}: {summary}")

    out = Path(args.output) if args.output else root / "alignment_report.csv"
    import csv as _csv

    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "barcode",
        "channel",
        "n_beads",
        "pre_median_um",
        "post_median_um",
        "pre_p95",
        "post_p95",
        "ncc_pre",
        "ncc_post",
    ]
    with open(out, "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in report_rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"\nWrote {out}. Transforms saved per barcode as configs/channel_alignment.json.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
