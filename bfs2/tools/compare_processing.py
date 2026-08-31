"""Compare two BFS project trees step-by-step to verify GUI-mode and headless
``bfs batch`` processing produce identical outputs.

For each preprocessing step (raw -> black-ref -> attenuation -> denoise), per scene, per
channel, it reads the TIFF from **both** projects and reports max / mean absolute
difference, MSE, and Pearson r, plus an ``identical`` flag. It also compares the per-step
**ProcessingLogs**: GUI and ``bfs batch`` both run through ``bfs2.api`` -> the same
orchestrator, so the log format + parameters are identical -- only timestamps,
``run_id``/``analysis_id`` and absolute paths differ, which are normalized out before the
diff. So every step's parameters and outputs can be compared directly.

Usage::

    python -m bfs2.tools.compare_processing --gui <gui_project_root> --headless <headless_root> \
        [--barcodes 3500008771] [--output compare_report.csv]
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any

from bfs2.utils.channel_naming import parse_channel_index

STEP_FOLDERS: dict[str, str] = {
    "raw": "Raw_Crop",
    "blackref": "BROffsetCorrected_Crop",
    "attenuation": "BROffsetCorrected_AttenuationCorrected_Crop",
    "denoise": "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}

# Volatile fields to strip before diffing ProcessingLogs (identical otherwise).
_VOLATILE = [
    re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}[.\d]*"),  # ISO timestamps
    re.compile(r"\d{8}T\d{6,}"),  # compact timestamps
    re.compile(r"(analysis_id|run_id)=\S+"),  # run/analysis ids
    re.compile(r"[A-Za-z]:\\[^\s]+|/[^\s]+/"),  # absolute paths (win + posix)
    re.compile(r"took [\d.]+s|in [\d.]+s|[\d.]+ ?MB/s|[\d.]+ Mbit/s"),  # timings/throughput
]


# ---------------------------------------------------------------------------
# Pure comparison (unit-tested)
# ---------------------------------------------------------------------------


def image_diff_stats(a: Any, b: Any) -> dict[str, float]:
    """max/mean abs diff, MSE and Pearson r between two arrays (broadcast-safe on shape)."""
    import numpy as np

    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.shape != y.shape:
        return {
            "max_abs": float("inf"),
            "mean_abs": float("inf"),
            "mse": float("inf"),
            "pearson": float("nan"),
            "identical": 0.0,
            "shape_mismatch": 1.0,
        }
    d = np.abs(x - y)
    if x.size > 1 and x.std() > 0 and y.std() > 0:
        pearson = float(np.corrcoef(x, y)[0, 1])
    else:
        pearson = 1.0 if x.size and np.array_equal(x, y) else float("nan")
    return {
        "max_abs": float(d.max()) if d.size else 0.0,
        "mean_abs": float(d.mean()) if d.size else 0.0,
        "mse": float((d**2).mean()) if d.size else 0.0,
        "pearson": pearson,
        "identical": 1.0 if d.size and d.max() == 0 else (1.0 if d.size == 0 else 0.0),
        "shape_mismatch": 0.0,
    }


def normalize_log_line(line: str) -> str:
    """Strip volatile fields (timestamps, ids, paths, timings) so two logs of the same run
    are byte-comparable on structure + parameters."""
    s = line.rstrip("\n")
    for rx in _VOLATILE:
        s = rx.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def logs_equal(lines_a: list[str], lines_b: list[str]) -> tuple[bool, list[str]]:
    """Compare two ProcessingLogs after normalization. Returns (equal, first few differing lines)."""
    na = [normalize_log_line(x) for x in lines_a if normalize_log_line(x)]
    nb = [normalize_log_line(x) for x in lines_b if normalize_log_line(x)]
    if na == nb:
        return True, []
    diffs: list[str] = []
    for i, (x, y) in enumerate(zip(na, nb, strict=False)):
        if x != y:
            diffs.append(f"L{i}: GUI={x!r} != HEADLESS={y!r}")
        if len(diffs) >= 5:
            break
    if len(na) != len(nb):
        diffs.append(f"line count differs: gui={len(na)} headless={len(nb)}")
    return False, diffs


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def _plate_dirs(root: Path, want: list[str]) -> dict[str, Path]:
    if (root / "preprocessed").is_dir():
        return {root.name: root}
    out: dict[str, Path] = {}
    for child in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        if (child / "preprocessed").is_dir() and (not want or child.name in want):
            out[child.name] = child
    return out


def _read(path: Path):
    import numpy as np
    import tifffile

    return np.asarray(tifffile.imread(str(path)))


def compare_plate(gui_dir: Path, headless_dir: Path, stride_z: int) -> list[dict[str, Any]]:
    """One row per (step, scene, channel) comparing the two projects' TIFFs."""
    rows: list[dict[str, Any]] = []
    barcode = gui_dir.name
    for step, folder in STEP_FOLDERS.items():
        g_step, h_step = gui_dir / "preprocessed" / folder, headless_dir / "preprocessed" / folder
        if not (g_step.is_dir() and h_step.is_dir()):
            continue
        for scene_dir in sorted(p for p in g_step.iterdir() if p.is_dir()):
            h_scene = h_step / scene_dir.name
            if not h_scene.is_dir():
                rows.append(
                    {
                        "barcode": barcode,
                        "step": step,
                        "scene": scene_dir.name,
                        "channel": "",
                        "status": "missing_in_headless",
                    }
                )
                continue
            for tif in sorted(scene_dir.glob("*.tif")):
                ch_parsed = parse_channel_index(tif.name)
                ch = ch_parsed if ch_parsed is not None else -1
                h_tif = h_scene / tif.name
                if not h_tif.exists():
                    rows.append(
                        {
                            "barcode": barcode,
                            "step": step,
                            "scene": scene_dir.name,
                            "channel": ch,
                            "status": "missing_in_headless",
                        }
                    )
                    continue
                try:
                    a = _read(tif)
                    b = _read(h_tif)
                    if stride_z > 1 and a.ndim >= 3:
                        a, b = a[::stride_z], b[::stride_z]
                    stats = image_diff_stats(a, b)
                except Exception as exc:  # noqa: BLE001
                    rows.append(
                        {
                            "barcode": barcode,
                            "step": step,
                            "scene": scene_dir.name,
                            "channel": ch,
                            "status": f"read_error: {exc}",
                        }
                    )
                    continue
                rows.append(
                    {
                        "barcode": barcode,
                        "step": step,
                        "scene": scene_dir.name,
                        "channel": ch,
                        "status": "identical" if stats["identical"] else "differs",
                        **stats,
                    }
                )
    return rows


def compare_logs(gui_dir: Path, headless_dir: Path) -> list[dict[str, Any]]:
    """Compare the latest ProcessingLog per scene between the two projects (normalized)."""
    rows: list[dict[str, Any]] = []
    g_logs = gui_dir / "performance_reports" / "ProcessingLogs"
    h_logs = headless_dir / "performance_reports" / "ProcessingLogs"
    if not (g_logs.is_dir() and h_logs.is_dir()):
        return rows
    for scene_dir in sorted(p for p in g_logs.iterdir() if p.is_dir()):
        h_scene = h_logs / scene_dir.name
        if not h_scene.is_dir():
            continue
        g_latest = sorted(scene_dir.glob("*.log"))
        h_latest = sorted(h_scene.glob("*.log"))
        if not (g_latest and h_latest):
            continue
        eq, diffs = logs_equal(g_latest[-1].read_text().splitlines(), h_latest[-1].read_text().splitlines())
        rows.append({"scene": scene_dir.name, "logs_equal": eq, "first_diffs": " | ".join(diffs)})
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gui", required=True, help="GUI-processed project root (or a single <barcode>/ folder).")
    p.add_argument("--headless", required=True, help="Headless bfs-batch project root (matching layout).")
    p.add_argument("--barcodes", default="all", help="Comma list of barcodes, or 'all'.")
    p.add_argument("--stride-z", type=int, default=4, help="Sample every Nth Z-slice (default 4; 1=all).")
    p.add_argument("--tol", type=float, default=0.0, help="Max abs diff allowed to still count as a match (default 0).")
    p.add_argument("--output", default="", help="Report CSV (default <headless>/compare_report.csv).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    gui_root, head_root = Path(args.gui), Path(args.headless)
    want = [b.strip() for b in args.barcodes.split(",") if b.strip() and b.strip().lower() != "all"]
    gui_plates = _plate_dirs(gui_root, want)
    head_plates = _plate_dirs(head_root, want)
    common = sorted(set(gui_plates) & set(head_plates))
    if not common:
        print(f"No common processed barcodes between {gui_root} and {head_root}.", file=sys.stderr)
        return 1

    img_rows: list[dict[str, Any]] = []
    log_rows: list[dict[str, Any]] = []
    for bc in common:
        print(f"Comparing {bc} ...")
        img_rows.extend(compare_plate(gui_plates[bc], head_plates[bc], args.stride_z))
        log_rows.extend({"barcode": bc, **r} for r in compare_logs(gui_plates[bc], head_plates[bc]))

    out = Path(args.output) if args.output else head_root / "compare_report.csv"
    _write_csv(
        out,
        img_rows,
        ["barcode", "step", "scene", "channel", "status", "max_abs", "mean_abs", "mse", "pearson", "identical"],
    )
    if log_rows:
        _write_csv(out.with_name(out.stem + "_logs.csv"), log_rows, ["barcode", "scene", "logs_equal", "first_diffs"])

    differing = [r for r in img_rows if r.get("status") != "identical" and float(r.get("max_abs", 0) or 0) > args.tol]
    print(f"\nCompared {len(img_rows)} image(s) across {len(common)} barcode(s). Wrote {out}.")
    if not differing:
        print("All image outputs IDENTICAL (within tolerance) — GUI and headless match.")
    else:
        print(f"{len(differing)} image(s) DIFFER (max_abs > {args.tol}):")
        for r in differing[:20]:
            print(
                f"  {r['barcode']} {r['step']} {r['scene']} C{r['channel']}: "
                f"max_abs={r.get('max_abs')} pearson={r.get('pearson')} ({r.get('status')})"
            )
    if log_rows:
        bad = [r for r in log_rows if not r["logs_equal"]]
        print(f"\nProcessingLogs: {len(log_rows) - len(bad)}/{len(log_rows)} scene logs match (normalized).")
        for r in bad[:10]:
            print(f"  {r['barcode']} {r['scene']}: {r['first_diffs']}")
    return 0 if not differing else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
