"""Check that a mirrored S-BIAD2254 plate is complete, readable and loads through BFS.

For each plate: (1) every file the archive lists for it (images, CellProfiler feature tables, Cellpose
masks) exists locally with the listed size; (2) every plate image decodes with tifffile as 1024x1024
uint16, one page; (3) every well holds the same planes in all five channels; (4) the site table written
by ``build_sbiad2254_metadata.py`` resolves every plane file through ``read_load_data_csv`` and a sample of
sites loads as ``(C, Z, Y, X)``. A JSON report goes to ``<dest>/manifests/verify_<plate>.json``.

    python scripts/verify_sbiad2254_plate.py --plates PB000137
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_sbiad2254_metadata as meta  # noqa: E402
import fetch_sbiad2254 as fetch  # noqa: E402

EXPECTED_YX = (1024, 1024)


def open_image(path: Path) -> tuple[str, str | None]:
    """``(path, problem)``: a full decode of one plate image, ``None`` when it is 1024x1024 uint16."""
    try:
        with tifffile.TiffFile(path) as tif:
            n_pages = len(tif.pages)  # imread returns the first series only, so extra pages would pass unseen
            data = tif.pages[0].asarray()
    except Exception as e:  # noqa: BLE001 - every decode failure is reported, none is fatal
        return str(path), f"{type(e).__name__}: {e}"
    if n_pages != 1 or data.shape != EXPECTED_YX or data.dtype.name != "uint16":
        return str(path), f"unexpected {data.dtype}{data.shape} x{n_pages}"
    return str(path), None


def verify_plate(dest: Path, plate: str, sites_csv: Path, workers: int, sample_sites: int) -> dict:
    listed = [f for f in fetch.load_listings(dest, False) if f.plate == plate]
    images = meta.load_images(dest / "listings" / "spher_colo52-FileList.json", [plate])
    report: dict = {"plate": plate, "listed_files": len(listed), "listed_bytes": sum(f.size for f in listed)}

    bad_size = [f.path for f in listed if not fetch.is_complete(fetch.local_path(dest, f.path), f.size)]
    report["missing_or_wrong_size"] = len(bad_size)
    report["missing_examples"] = bad_size[:5]
    report["by_kind"] = {
        k: sum(1 for f in listed if f.kind == k and f.path not in set(bad_size))
        for k in sorted({f.kind for f in listed})
    }

    paths = [dest / p for p in images["path"]]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(open_image, paths))
    problems = [(p, why) for p, why in results if why]
    report["images_checked"] = len(results)
    report["image_problems"] = len(problems)
    report["image_problem_examples"] = problems[:5]

    planes = collections.Counter(
        (len(g["z"].unique()), g["channel"].nunique()) for _, g in images.groupby(["plate", "well"])
    )
    report["wells"] = int(images.groupby(["plate", "well"]).ngroups)
    report["planes_x_channels_per_well"] = {f"{z}x{c}": n for (z, c), n in sorted(planes.items())}
    report["sites_per_well"] = 1

    from bfs2.io.cellpainting_plates import load_site_image, read_load_data_csv

    sites = read_load_data_csv(sites_csv, verify=False).select()
    sites = type(sites)(sites.table[sites.table["Metadata_Plate"] == plate].reset_index(drop=True), sites.channels)
    missing_planes = [
        p for i in range(len(sites)) for ch in sites.channels for p in sites.plane_paths(i, ch) if not Path(p).is_file()
    ]
    report["site_table_missing_files"] = len(missing_planes)
    report["sites_resolved"] = len(sites)
    step = max(1, len(sites) // sample_sites)
    shapes: collections.Counter[str] = collections.Counter()
    for i in range(0, len(sites), step):
        try:
            shapes[str(load_site_image(sites, i).shape)] += 1
        except (OSError, ValueError) as e:  # a missing plane is already counted; the report must still be written
            shapes[f"error: {type(e).__name__}"] += 1
    report["sampled_site_shapes"] = dict(shapes)
    report["ok"] = (
        not bad_size
        and not missing_planes
        and not problems
        and not any(k.startswith("error:") for k in shapes)
        and len(sites) == report["wells"]
        and set(report["planes_x_channels_per_well"]) == {f"{len(set(images['z']))}x{images['channel'].nunique()}"}
    )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=Path(r"E:\cellpainting\sbiad2254"))
    ap.add_argument("--plates", nargs="+", required=True)
    ap.add_argument("--sites-csv", type=Path, default=Path(r"E:\cellpainting\metadata\sbiad2254_plate_sites.csv"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--sample-sites", type=int, default=6, help="how many sites to load through BFS as (C, Z, Y, X)")
    args = ap.parse_args(argv)

    status = 0
    for plate in args.plates:
        report = verify_plate(args.dest, plate, args.sites_csv, args.workers, args.sample_sites)
        out = args.dest / "manifests" / f"verify_{plate}.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        status |= 0 if report["ok"] else 1
    return status


if __name__ == "__main__":
    sys.exit(main())
