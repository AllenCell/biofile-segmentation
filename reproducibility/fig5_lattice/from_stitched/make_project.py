"""Make a Figure 5 project that runs from the stitched lattice series on the VAST archive (TIFF folder or OME-Zarr).

usage: python3 -I make_project.py <project folder> --input {tiff,zarr} [--cp3-python <bfs2-cp3 python>]

The settings are those of the published Figure 5 tracking run (Table S3 T3_1, BFS rejoin fix; the CSV also holds the
preprocessing and segmentation settings of its masks), read from its archived copy. Only the project paths, the
Cellpose 3 interpreter and the two image folders the tracker reads change: the appearance term and the bead filter
read this project's own preprocessed images. The file list names one input:

- tiff: the 200 stitched OME-TIFFs (`.../inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/stitched_with_metadata`,
  TP100-TP299). A TIFF folder's tp_start/tp_end are 1-based file indices, so 1-200 is TP100-TP299, as the published
  run read it.
- zarr: the OME-Zarr store BFS wrote from those 200 files (`.../inputs/BFS_fig5_omezarr_20261117/...ome.zarr`, T1-T200;
  voxel-identical to the TIFFs at every timepoint).

Then, from the root of a BFS checkout:

    python -m bfs2.cli batch <proj>/configs/processing_parameters.csv <proj>/paths_csv/file_list.csv \
        --stages preprocess,segment,track --output-dir <proj> --gpu=True

On BFS main 51c3a5e59 (v2.41.0, 2026-11-17) the two inputs gave bit-identical outputs at every stage for all 200
timepoints and identical tracking (377 tracks, 107 divisions); the archived run and its comparison are in
`.../regen_run_outputs/BFS_fig5_omezarr_ab_20261117/` (compare_ab.py, compare/summary.json). A run needs about
300 GB of disk.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import repro_settings  # noqa: E402

G15 = "Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking"
SETTINGS = f"{G15}/regen_run_outputs/BFS_repro_main_20261027/republish_v5/tables3/T3_1_rejoin_fix_main/configs/processing_parameters.csv"
INPUTS = {
    "tiff": (f"{G15}/inputs/Lattice_20260626_AICS61_H2B_2.34_3.13/stitched_with_metadata", 1, 200),
    "zarr": (
        f"{G15}/inputs/BFS_fig5_omezarr_20261117/Lattice_20260626_AICS61_H2B_stitched_TP100-299.ome.zarr",
        1,
        200,
    ),
}
# the published run's crop box (preprocessing reads it from the file list)
CROP = {
    "crop_z_min": 8,
    "crop_z_max": 710,
    "crop_y_min": 210,
    "crop_y_max": 1180,
    "crop_x_min": 279,
    "crop_x_max": 1293,
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("project", type=Path)
    p.add_argument("--input", choices=sorted(INPUTS), required=True)
    p.add_argument("--cp3-python", default="", help="the bfs2-cp3 interpreter (blank: the settings' default)")
    a = p.parse_args()
    settings = repro_settings.vast(SETTINGS)
    source, t0, t1 = INPUTS[a.input]
    source = repro_settings.vast(source)
    for path in (settings, source):
        if not Path(path).exists():
            raise SystemExit(f"not found: {path} (is the VAST archive mounted at $BFS_REPRO_VAST_MOUNT?)")
    proj = a.project.resolve()
    if (proj / "configs").exists():
        raise SystemExit(f"{proj} already holds a project; use a new folder")
    (proj / "configs").mkdir(parents=True)
    (proj / "paths_csv").mkdir()
    files_csv = proj / "paths_csv" / "file_list.csv"
    set_to = {
        "project_root": str(proj),
        "file_list_csv": str(files_csv),
        "input_mode": "CSV File of Paths",
        "track_intensity_image_folder": "",
        "track_bead_image_folder": "",
        "csv_filepath": str(files_csv),
        "raw": str(files_csv),
    }
    if a.cp3_python:
        set_to["cp3_python"] = a.cp3_python
    with open(settings, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    seen = set()
    for i, r in enumerate(rows):
        if len(r) >= 2 and r[0] in set_to:
            rows[i] = [r[0], set_to[r[0]], *r[2:]]
            seen.add(r[0])
    missing = set(set_to) - seen
    if missing:
        raise SystemExit(f"{settings} has no row {sorted(missing)}")
    with open(proj / "configs" / "processing_parameters.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    header = [
        "path",
        "br_path",
        "bead_path",
        "scene_index",
        "valid",
        "selected",
        "scenes",
        "tp_start",
        "tp_end",
        "channels",
        *CROP,
    ]
    with open(files_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerow([str(source), "", "", 0, True, True, "Scene_0", t0, t1, 1, *CROP.values()])
    print(f"{proj}: settings from {settings}, input {source} (T{t0}-T{t1})")
    print(
        f"run from the root of a BFS checkout:\n  python -m bfs2.cli batch {proj}/configs/processing_parameters.csv "
        f"{files_csv} --stages preprocess,segment,track --output-dir {proj} --gpu=True"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
