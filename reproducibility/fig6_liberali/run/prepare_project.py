"""Lay out one Figure 6 BFS project (denoised or raw arm) that starts from the raw OME-Zarr.

    python prepare_project.py --arm denoised --project P --zarr Z --models M --cp3-python X [--frames 95-115]
    python prepare_project.py --arm raw      --project P --zarr Z --models M [--frames 95-115]

Z is the Liberali W1-P11 roi00 ``fused.ome.zarr``. M is the ``models`` folder of the data bundle: the fine-tuned
Cellpose-SAM weights, their TensorRT plan under ``.trt_cache``, and the Cellpose 3 denoise weights and plan, listed
in ``M/SHA256SUMS``. They are copied to ``P/models`` and checked against that list. The project CSV is
``fig6_bfs_<arm>.csv`` with ``{MODELS}`` and ``{CP3_PYTHON}`` filled in. The file list crops z 24-92, y 0-448,
x 32-480 and runs T1-T600 unless ``--frames`` narrows it (the GUI/headless parity window is 95-115).
"""

import argparse
import csv
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILE_LIST_HEADER = "path,br_path,scene_index,valid,selected,scenes,tp_start,tp_end,channels,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max"

ap = argparse.ArgumentParser()
ap.add_argument("--arm", choices=["denoised", "raw"], required=True)
ap.add_argument("--project", type=Path, required=True)
ap.add_argument("--zarr", type=Path, required=True)
ap.add_argument("--models", type=Path, required=True)
ap.add_argument("--cp3-python", default="")
ap.add_argument("--frames", default="1-600")
args = ap.parse_args()
if args.arm == "denoised" and not args.cp3_python:
    ap.error("--cp3-python (the Cellpose 3 environment's python) is required for the denoised arm")
if not (args.zarr / "zarr.json").exists() and not (args.zarr / ".zattrs").exists():
    ap.error(f"{args.zarr} is not an OME-Zarr store")
t0, t1 = (int(x) for x in args.frames.split("-"))

project = args.project.resolve()
models = project / "models"
for sub in ("configs", "paths_csv"):
    (project / sub).mkdir(parents=True, exist_ok=True)
if args.models.resolve() != models:
    shutil.copytree(args.models, models, dirs_exist_ok=True)
for line in (models / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    actual = hashlib.sha256((models / name).read_bytes()).hexdigest()
    if actual != digest:
        raise SystemExit(f"{models / name}: sha256 {actual}, expected {digest}")

fill = {"{MODELS}": str(models), "{CP3_PYTHON}": args.cp3_python}
rows = list(csv.reader(open(HERE / f"fig6_bfs_{args.arm}.csv", newline="", encoding="utf-8")))
for r in rows:
    for key, value in fill.items():
        if len(r) > 1 and key in r[1]:
            r[1] = r[1].replace(key, value)
with open(project / "configs/processing_parameters.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
with open(project / "paths_csv/file_list.csv", "w", newline="", encoding="utf-8") as f:
    f.write(f"{FILE_LIST_HEADER}\n{args.zarr.resolve()},,0,True,True,Image:0,{t0},{t1},all,24,92,0,448,32,480\n")
print(f"{args.arm} project ready: {project} (T{t0}-T{t1}); models verified against {models / 'SHA256SUMS'}")
