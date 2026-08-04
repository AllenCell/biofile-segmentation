"""Bead-alignment QC rendering and the once-per-dataset gate that guards it.

QC depends only on the bead calibration dataset, never on the plate being processed, so it is
rendered once into ``configs/bead_qc/`` and skipped on later runs. The manifest lives here with the
renderers because that is the only thing it exists to gate.

matplotlib is not a core dependency (it arrives via ``install/requirements/requirements.txt``), so
every rendering entry point imports it lazily and degrades to a warning rather than raising — a
missing plotting stack must never fail an alignment run.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Every bead-derived QC artifact lands here, under the barcode's ``configs/``. One folder rather
#: than a three-way split, so a reviewer has one place to look and one thing to delete.
BEAD_QC_DIRNAME = "bead_qc"
BEAD_QC_MANIFEST = "bead_qc.json"


def bead_qc_signature(bead_path: str | Path, channels: list[str], transform: str) -> dict[str, Any]:
    """Identity of the bead dataset a QC folder was generated from.

    QC depends only on the bead image (and which channels/transform were rendered), never on the
    plate being processed — so it is written once and skipped on later runs. Size + mtime rather
    than a hash keeps the check instant on a multi-GB stack; either changing means regenerate.
    """
    p = Path(bead_path)
    try:
        st = p.stat()
        size, mtime = st.st_size, int(st.st_mtime)
    except OSError:  # remote/unstattable bead path — fall back to identity by name alone
        size, mtime = -1, -1
    return {
        "bead_path": str(bead_path),
        "size": size,
        "mtime": mtime,
        "channels": sorted(channels),
        "transform": transform,
    }


def bead_qc_is_current(qc_dir: Path, signature: dict[str, Any]) -> bool:
    """True when ``qc_dir`` already holds QC for exactly this bead dataset."""
    manifest = Path(qc_dir) / BEAD_QC_MANIFEST
    if not manifest.is_file():
        return False
    try:
        return dict(json.loads(manifest.read_text())) == signature
    except (json.JSONDecodeError, OSError, TypeError):
        return False


def write_bead_qc_manifest(qc_dir: Path, signature: dict[str, Any]) -> None:
    """Record what the QC in ``qc_dir`` was generated from, so the next run can skip it."""
    Path(qc_dir).mkdir(parents=True, exist_ok=True)
    (Path(qc_dir) / BEAD_QC_MANIFEST).write_text(json.dumps(signature, indent=2))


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
        logger.warning("matplotlib unavailable, skipping detection QC %s: %s", png_path.name, exc)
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
        logger.warning("tifffile unavailable, skipping QC stacks for %s %s: %s", label, channel, exc)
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
        logger.warning("matplotlib unavailable, skipping zoom montages for %s %s: %s", label, channel, exc)
        return 0
    ff = np.asarray(fixed_pts, dtype=np.float64)
    if ff.shape[0] == 0:
        logger.warning("no matched beads; skipping zoom montages for %s %s", label, channel)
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


def save_slice_png(vol: Any, out: Path) -> None:  # pragma: no cover - needs image + matplotlib
    """Write the mid-Z slice of ``vol`` to ``out`` as a percentile-stretched grayscale PNG.

    Used for the before/after QC pair. Silently no-ops when matplotlib is unavailable, since QC is
    an optional artifact and must never fail an alignment run.
    """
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
        logger.warning("could not write %s: %s", out, exc)
