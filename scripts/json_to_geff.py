#!/usr/bin/env python3
"""Convert existing ``tracking_data.json`` files to geff (Graph Exchange File Format).

The tracking orchestrator only writes ``tracking_graph.geff`` during a fresh
tracking run (when ``track_export_geff`` is enabled). This script backfills geff
stores for datasets that were already tracked, without re-running tracking. It
reuses the exact same converter the orchestrator uses
(:func:`bfs2.tracking.geff_export.write_geff`), so the output is identical to a
re-run.

Voxel sizes scale node coordinates to micrometers (z and xy independently, to
preserve anisotropy). Provide them with ``--voxel-xy-um`` / ``--voxel-z-um``, or
point ``--config`` at the dataset's ``processing_parameters.csv`` to read
``voxel_xy_um`` / ``voxel_z_um`` from it. If neither is given, coordinates are
written in raw voxel (pixel) units.

Usage:
  # Single dataset directory (auto-finds tracking_data.json), explicit voxels:
  python scripts/json_to_geff.py "/path/to/..._S0" --voxel-xy-um 0.145 --voxel-z-um 0.145

  # Read voxel sizes from the dataset's config CSV:
  python scripts/json_to_geff.py "/path/to/..._S0" --config "/path/to/processing_parameters.csv"

  # Many positions at once (recurse for every tracking_data.json under a root):
  python scripts/json_to_geff.py "/path/to/tracked_root" --recursive --config "/path/.../processing_parameters.csv"

  # Pixel coordinates (omit voxel sizes):
  python scripts/json_to_geff.py "/path/to/..._S0"
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from bfs2.tracking.geff_export import write_geff

TRACKING_JSON = "tracking_data.json"
GEFF_NAME = "tracking_graph.geff"


def read_voxel_from_config(config_path: Path) -> tuple[float | None, float | None]:
    """Read ``voxel_xy_um`` and ``voxel_z_um`` from a processing_parameters.csv.

    The CSV is the BFS2 ``Parameter, Value, Stage, Description`` format. Returns
    ``(voxel_xy_um, voxel_z_um)``, with ``None`` for any value that is missing or
    blank.
    """
    values: dict[str, str] = {}
    with config_path.open(newline="") as fh:
        for row in csv.reader(fh):
            if len(row) >= 2 and row[0].strip() in ("voxel_xy_um", "voxel_z_um"):
                values[row[0].strip()] = row[1].strip()

    def _to_float(key: str) -> float | None:
        raw = values.get(key, "")
        return float(raw) if raw not in ("", None) else None

    return _to_float("voxel_xy_um"), _to_float("voxel_z_um")


def find_tracking_jsons(inputs: list[str], recursive: bool) -> list[Path]:
    """Resolve input paths to a list of tracking_data.json files.

    Each input may be a JSON file, or a directory. For a directory, the script
    uses ``<dir>/tracking_data.json`` when present; with ``--recursive`` it
    instead collects every ``tracking_data.json`` found beneath the directory.
    """
    found: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_file() and path.name == TRACKING_JSON:
            found.append(path)
        elif path.is_dir():
            if recursive:
                found.extend(sorted(path.rglob(TRACKING_JSON)))
            else:
                candidate = path / TRACKING_JSON
                if candidate.exists():
                    found.append(candidate)
                else:
                    print(f"  skip: no {TRACKING_JSON} in {path}", file=sys.stderr)
        else:
            print(f"  skip: not a {TRACKING_JSON} file or directory: {path}", file=sys.stderr)
    return found


def convert(
    json_path: Path,
    *,
    voxel_xy_um: float | None,
    voxel_z_um: float | None,
    overwrite: bool,
) -> Path:
    """Convert one tracking_data.json to a sibling tracking_graph.geff store."""
    tracking_data = json.loads(json_path.read_text())
    return write_geff(
        tracking_data,
        json_path.parent / GEFF_NAME,
        voxel_xy_um=voxel_xy_um,
        voxel_z_um=voxel_z_um,
        overwrite=overwrite,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="tracking_data.json file(s) and/or dataset directories")
    ap.add_argument("--voxel-xy-um", type=float, default=None, help="XY voxel size in micrometers")
    ap.add_argument("--voxel-z-um", type=float, default=None, help="Z voxel size in micrometers")
    ap.add_argument(
        "--config",
        type=str,
        default=None,
        help="processing_parameters.csv to read voxel sizes from (explicit --voxel-* flags win)",
    )
    ap.add_argument(
        "--recursive",
        action="store_true",
        help="recurse into directories to find every tracking_data.json",
    )
    ap.add_argument("--no-overwrite", action="store_true", help="error instead of replacing an existing geff store")
    args = ap.parse_args()

    voxel_xy_um, voxel_z_um = args.voxel_xy_um, args.voxel_z_um
    if args.config and (voxel_xy_um is None or voxel_z_um is None):
        cfg_xy, cfg_z = read_voxel_from_config(Path(args.config))
        voxel_xy_um = voxel_xy_um if voxel_xy_um is not None else cfg_xy
        voxel_z_um = voxel_z_um if voxel_z_um is not None else cfg_z

    use_um = voxel_xy_um is not None and voxel_z_um is not None
    units = f"micrometers (xy={voxel_xy_um}, z={voxel_z_um})" if use_um else "voxels (no scaling)"
    print(f"Coordinate units: {units}")

    json_paths = find_tracking_jsons(args.inputs, args.recursive)
    if not json_paths:
        print("No tracking_data.json files found.", file=sys.stderr)
        sys.exit(1)

    print(f"Converting {len(json_paths)} file(s)...")
    failures = 0
    for json_path in json_paths:
        try:
            out = convert(
                json_path,
                voxel_xy_um=voxel_xy_um,
                voxel_z_um=voxel_z_um,
                overwrite=not args.no_overwrite,
            )
            print(f"  ✓ {json_path}  ->  {out}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"  ✗ {json_path}: {exc}", file=sys.stderr)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
