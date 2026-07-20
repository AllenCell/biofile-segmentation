"""Cross-batch CNR / intensity QC over the preprocessing steps, to decide if batch
normalization is needed before label-free training.

For every processed plate (a "batch") it walks the preprocessing step folders
(Raw -> BlackRef -> Attenuation -> Denoise) and, per scene:

* **FL channels** (nuclei, cyto): a robust **CNR** (contrast-to-noise) so you can see
  how contrast evolves through the steps and how consistent it is across batches.
* **Brightfield**: the intensity **percentile range** (p1..p99) — the label-free input.

It then aggregates per (step, role) across batches and flags whether the spread is large
enough that **batch normalization at the denoise step** is warranted, so the intensity
range going into training is consistent and doesn't degrade the models. Emits a detailed
CSV, a summary CSV, and a recommendation (which denoise_norm settings to apply uniformly).

Usage::

    python scripts/cnr_report.py --project-root <root> [--barcodes 3500008771,3500008806] \
        --output <root>/cnr_report.csv [--stride-z 4]
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any

# Preprocessing steps in pipeline order; folder names are the bfs2 convention.
STEP_FOLDERS: dict[str, str] = {
    "raw": "Raw_Crop",
    "blackref": "BROffsetCorrected_Crop",
    "attenuation": "BROffsetCorrected_AttenuationCorrected_Crop",
    "denoise": "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}
_CH_RE = re.compile(r"_C(\d+)_")


# ---------------------------------------------------------------------------
# Pure metrics (numpy-only, unit-tested)
# ---------------------------------------------------------------------------


def compute_cnr(volume: Any, low_pct: float = 50.0, high_pct: float = 99.5) -> float:
    """Robust contrast-to-noise: (mean of the bright tail - mean of the background)
    / background noise. Background = voxels <= ``low_pct`` percentile; signal = voxels
    >= ``high_pct`` percentile; noise = std of the background. NaN if degenerate."""
    import numpy as np

    v = np.asarray(volume, dtype=np.float64).ravel()
    if v.size == 0:
        return float("nan")
    lo = float(np.percentile(v, low_pct))
    hi = float(np.percentile(v, high_pct))
    bg = v[v <= lo]
    fg = v[v >= hi]
    if bg.size == 0 or fg.size == 0:
        return float("nan")
    noise = float(bg.std())
    if noise <= 0:
        return float("nan")
    return float((fg.mean() - bg.mean()) / noise)


def intensity_stats(volume: Any) -> dict[str, float]:
    """p1/p50/p99, mean, std and the p1..p99 range of a volume."""
    import numpy as np

    v = np.asarray(volume, dtype=np.float64).ravel()
    if v.size == 0:
        return {k: float("nan") for k in ("p1", "p50", "p99", "mean", "std", "range_p1_p99")}
    p1, p50, p99 = (float(x) for x in np.percentile(v, [1, 50, 99]))
    return {
        "p1": p1,
        "p50": p50,
        "p99": p99,
        "mean": float(v.mean()),
        "std": float(v.std()),
        "range_p1_p99": p99 - p1,
    }


def cross_batch_cv(values: list[float]) -> float:
    """Coefficient of variation (std/|mean|) across batches — how much a metric varies
    batch-to-batch. High CV => batches are inconsistent. NaN if < 2 finite values."""
    import numpy as np

    a = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if a.size < 2:
        return float("nan")
    m = float(a.mean())
    if m == 0:
        return float("nan")
    return float(a.std() / abs(m))


def batch_norm_recommended(cv: float, threshold: float = 0.25) -> bool:
    """True if the cross-batch CV exceeds ``threshold`` (default 25%) — i.e. batches differ
    enough that a shared normalization at denoise is worth applying."""
    import numpy as np

    return bool(np.isfinite(cv) and cv > threshold)


def role_of(channel_index: int, roles: dict[str, int]) -> str:
    """nuclei/cyto/brightfield for a channel index, else 'other'."""
    for role, idx in roles.items():
        if idx == channel_index:
            return role
    return "other"


# ---------------------------------------------------------------------------
# I/O (guarded heavy deps)
# ---------------------------------------------------------------------------


def read_roles(params_csv: Path) -> dict[str, int]:
    """{'nuclei': idx, 'cyto': idx, 'brightfield': idx} from a processing_parameters.csv."""
    keymap = {"nuclei_channel_index": "nuclei", "cyto_channel_index": "cyto", "bf_channel_index": "brightfield"}
    roles: dict[str, int] = {}
    with open(params_csv, newline="") as fh:
        for row in csv.reader(fh):
            if len(row) >= 2 and row[0].strip() in keymap:
                val = row[1].strip()
                if val.lstrip("-").isdigit() and int(val) >= 0:
                    roles[keymap[row[0].strip()]] = int(val)
    return roles


def _read_volume(path: Path, stride_z: int):
    import numpy as np
    import tifffile

    arr = tifffile.imread(str(path))
    arr = np.asarray(arr)
    if stride_z > 1 and arr.ndim >= 3:
        arr = arr[::stride_z]
    return arr


def scan_project(project_dir: Path, roles: dict[str, int], stride_z: int) -> list[dict[str, Any]]:
    """One row per (step, scene, channel) with CNR (FL) + intensity stats."""
    rows: list[dict[str, Any]] = []
    barcode = project_dir.name
    pre = project_dir / "preprocessed"
    for step, folder in STEP_FOLDERS.items():
        step_dir = pre / folder
        if not step_dir.is_dir():
            continue
        for scene_dir in sorted(p for p in step_dir.iterdir() if p.is_dir()):
            for tif in sorted(scene_dir.glob("*.tif")):
                m = _CH_RE.search(tif.name)
                if not m:
                    continue
                ch = int(m.group(1))
                role = role_of(ch, roles)
                try:
                    vol = _read_volume(tif, stride_z)
                except Exception as exc:  # noqa: BLE001 — a bad TIFF shouldn't kill the whole report
                    print(f"  WARNING: could not read {tif}: {exc}", file=sys.stderr)
                    continue
                stats = intensity_stats(vol)
                cnr = compute_cnr(vol) if role in ("nuclei", "cyto") else float("nan")
                rows.append(
                    {
                        "barcode": barcode,
                        "step": step,
                        "scene": scene_dir.name,
                        "channel": ch,
                        "role": role,
                        "cnr": cnr,
                        **stats,
                    }
                )
    return rows


def summarize(rows: list[dict[str, Any]], cv_threshold: float) -> list[dict[str, Any]]:
    """Per (step, role): mean CNR + its cross-batch CV, mean p1..p99 range + its CV, and
    whether batch normalization is recommended (either metric's CV over threshold)."""
    import numpy as np

    # per (step, role) -> per barcode mean of cnr / range
    groups: dict[tuple[str, str], dict[str, list[float]]] = {}
    for r in rows:
        key = (r["step"], r["role"])
        g = groups.setdefault(key, {})
        g.setdefault(r["barcode"] + "|cnr", []).append(r["cnr"])
        g.setdefault(r["barcode"] + "|range", []).append(r["range_p1_p99"])

    out: list[dict[str, Any]] = []
    for (step, role), g in sorted(groups.items()):
        barcodes = sorted({k.split("|")[0] for k in g})
        cnr_per_batch = [float(np.nanmean(g.get(b + "|cnr", [float("nan")]))) for b in barcodes]
        range_per_batch = [float(np.nanmean(g.get(b + "|range", [float("nan")]))) for b in barcodes]
        cnr_cv = cross_batch_cv(cnr_per_batch)
        range_cv = cross_batch_cv(range_per_batch)
        rec = batch_norm_recommended(cnr_cv, cv_threshold) or batch_norm_recommended(range_cv, cv_threshold)
        out.append(
            {
                "step": step,
                "role": role,
                "n_batches": len(barcodes),
                "mean_cnr": float(np.nanmean(cnr_per_batch)) if cnr_per_batch else float("nan"),
                "cnr_cross_batch_cv": cnr_cv,
                "mean_range_p1_p99": float(np.nanmean(range_per_batch)) if range_per_batch else float("nan"),
                "range_cross_batch_cv": range_cv,
                "batch_norm_recommended": rec,
            }
        )
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project-root", required=True, help="Root holding <barcode>/ processed project folders.")
    p.add_argument("--barcodes", default="all", help="Comma list of barcodes, or 'all'.")
    p.add_argument("--output", default="", help="Detailed CSV path (default: <project-root>/cnr_report.csv).")
    p.add_argument("--stride-z", type=int, default=4, help="Sample every Nth Z-slice for speed (default 4; 1=all).")
    p.add_argument("--cv-threshold", type=float, default=0.25, help="Cross-batch CV over this flags batch-norm (0.25).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = Path(args.project_root)
    want = [b.strip() for b in args.barcodes.split(",") if b.strip() and b.strip().lower() != "all"]

    projects: list[Path] = []
    self_params = root / "configs" / "processing_parameters.csv"
    if self_params.exists():
        projects = [root]  # pointed straight at a plate folder
    else:
        for child in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
            if (child / "configs" / "processing_parameters.csv").exists():
                if not want or child.name in want:
                    projects.append(child)
    if not projects:
        print(f"No processed projects under {root}.", file=sys.stderr)
        return 1

    rows: list[dict[str, Any]] = []
    for proj in projects:
        roles = read_roles(proj / "configs" / "processing_parameters.csv")
        print(f"Scanning {proj.name} (roles={roles}) ...")
        rows.extend(scan_project(proj, roles, args.stride_z))
    if not rows:
        print("No preprocessed TIFFs found (run processing first).", file=sys.stderr)
        return 1

    detail = Path(args.output) if args.output else root / "cnr_report.csv"
    summary = detail.with_name(detail.stem + "_summary.csv")
    detail_fields = [
        "barcode",
        "step",
        "scene",
        "channel",
        "role",
        "cnr",
        "p1",
        "p50",
        "p99",
        "mean",
        "std",
        "range_p1_p99",
    ]
    summary_fields = [
        "step",
        "role",
        "n_batches",
        "mean_cnr",
        "cnr_cross_batch_cv",
        "mean_range_p1_p99",
        "range_cross_batch_cv",
        "batch_norm_recommended",
    ]
    _write_csv(detail, rows, detail_fields)
    summ = summarize(rows, args.cv_threshold)
    _write_csv(summary, summ, summary_fields)

    print(f"\nWrote {detail} ({len(rows)} rows) and {summary}.")
    flagged = [s for s in summ if s["batch_norm_recommended"]]
    print("\n=== Batch-normalization assessment ===")
    for s in summ:
        mark = "  <-- normalize" if s["batch_norm_recommended"] else ""
        print(
            f"  {s['step']:12} {s['role']:11} CNR cv={s['cnr_cross_batch_cv']:.3f} "
            f"range cv={s['range_cross_batch_cv']:.3f}{mark}"
        )
    if flagged:
        print(
            "\nBatch normalization RECOMMENDED (cross-batch CV over threshold). Apply a uniform "
            "denoise normalization so the intensity range into training is consistent, e.g. set in "
            "every barcode's processing_parameters.csv:\n"
            "    denoise_norm=percentile, denoise_method=constant, denoise_p_low=1, denoise_p_high=99.5"
        )
    else:
        print("\nBatches look consistent — no batch normalization needed at the denoise step.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
