"""Static check of parameter CSVs against a BFS checkout's registry (CPU, reads only).

For each CSV it reports:
  - the header and the column counts (bfs batch refuses anything but Parameter,Value,Stage,Description);
  - keys that DEFAULT_PARAMS does not register and migrate_params_csv does not remove;
  - keys migrate_params_csv removes (its duplicate and obsolete lists);
  - the enum values the S1 and Table S3 routes depend on, against the values the checkout accepts;
  - whether migrate_params_csv + load_params_csv (the first two steps of bfs batch) accept a copy.
It runs no BFS stage. It imports only the registry, bfs2.types.requests and bfs2.config.params_io.

usage (from the root of the BFS checkout, with its Python; CUDA_VISIBLE_DEVICES="" is harmless):
    PYTHONDONTWRITEBYTECODE=1 python -B <this file> <scratch dir> <csv> [<csv> ...]
<scratch dir> must be new or empty; the copies are written there and nowhere else.
"""

import csv
import pathlib
import re
import shutil
import sys

sys.path.insert(0, str(pathlib.Path.cwd()))
import bfs2  # noqa: E402

TREE = pathlib.Path.cwd().resolve()
assert pathlib.Path(bfs2.__file__).resolve().is_relative_to(TREE), bfs2.__file__
from bfs2.config._default_params import DEFAULT_PARAMS, PARAMS_COLUMNS  # noqa: E402
from bfs2.config.params_io import load_params_csv, migrate_params_csv  # noqa: E402
from bfs2.types.requests import BOUNDARY_MODES, DENOISE_MODELS, TILE_GRIDS, TRACKING_METHODS  # noqa: E402

REG = {p["Parameter"]: p for p in DEFAULT_PARAMS}
src = (TREE / "bfs2/config/params_io.py").read_text(encoding="utf-8")
body = src[src.index("def migrate_params_csv") :]
removed = set(re.findall(r'^\s+"([a-z0-9_]+)",', body[: body.index("params_default_true")], re.M))
cli = (TREE / "bfs2/cli.py").read_text(encoding="utf-8")
block = cli[cli.index("_source_to_folder = {") :]
labels = set(re.findall(r'^\s+"([^"]+)":', block[: block.index("}")], re.M)) | {"auto"}

# Enum keys: accepted values. The literal sets come from bfs2.types.requests; the others from the
# registry descriptions at this checkout (SegmentationRequest.nuclei_method / relabel_mode literals too).
ENUMS = {
    "seg_nuclei_method": ("2d_stitched", "3d_flows"),
    "seg_cell_method": ("2d_stitched", "3d_flows"),
    "seg_boundary_mode": BOUNDARY_MODES,
    "seg_tile_grid": TILE_GRIDS,
    "seg_relabel_mode": ("cell_by_nuclei", "nuclei_by_cell", "nuclei_by_cell_expand", "none"),
    "denoise_model": DENOISE_MODELS,
    "denoise_method": ("selfcal", "dynamic", "constant"),
    "blackref_mode": ("offset", "image"),
    "zatt_z_model": ("exp", "ma", "none"),
    "zatt_time_model": ("auto", "exp", "ma", "none"),
    "seg_structure_model": ("nellie", "megaseg"),
    "track_method": TRACKING_METHODS,
    "track_output_format": ("parquet", "csv", "hdf5"),
    "seg_nuclei_input_source": tuple(sorted(labels)),
    "seg_cell_input_source": tuple(sorted(labels)),
}
SHOW = (
    "selfcal_reference_tp",
    "zatt_debris_clamp_fit_end",
    "zatt_debris_area_max_um2",
    "seg_tile_grid",
    "seg_roi_extend_dim_edges",
    "track_reclaim_lag_frames",
    "track_masks_folder",
)

scratch = pathlib.Path(sys.argv[1])
scratch.mkdir(parents=True, exist_ok=True)
assert not any(scratch.iterdir()), f"{scratch} is not empty"
print(
    f"BFS tree {TREE} (bfs2 {bfs2.__version__}); {len(REG)} registered keys; {len(removed)} keys migrate_params_csv removes"
)
bad = 0
for i, path in enumerate(sys.argv[2:]):
    rows = [r for r in csv.reader(open(path, newline="", encoding="utf-8-sig")) if r]
    header, data = rows[0], rows[1:]
    widths = sorted({len(r) for r in rows})
    keys = [r[0] for r in data]
    vals = {r[0]: (r[1] if len(r) > 1 else "") for r in data}
    unreg = sorted(k for k in set(keys) if k not in REG and k not in removed)
    dropped = sorted(k for k in set(keys) if k in removed)
    problems = []
    if header != PARAMS_COLUMNS or widths != [4]:
        problems.append(f"header {header} / row widths {widths}")
    for key, allowed in ENUMS.items():
        v = vals.get(key, "")
        if v and v not in allowed and v.lower() not in allowed:
            problems.append(f"{key}={v!r} not in {allowed}")
    copy = scratch / f"{i:02d}_{pathlib.Path(path).name}"
    shutil.copyfile(path, copy)
    try:
        updated, dups, added = migrate_params_csv(copy)
        loaded = load_params_csv(copy)
        migration = f"accepted (stages updated {updated}, duplicates removed {dups}, rows added {added}; {len(loaded)} keys load)"
    except Exception as exc:  # noqa: BLE001 - recorded
        migration = f"REFUSED: {type(exc).__name__}: {exc}"
        problems.append("migration refused")
    bad += bool(problems)
    print(f"-- {path}")
    print(f"   header {header}; row widths {widths}; {len(keys)} rows; {len(keys) - len(set(keys))} duplicate keys")
    print(f"   unregistered (kept as custom rows): {len(unreg)} {unreg}")
    print(f"   removed by migrate_params_csv: {dropped}")
    print("   " + "; ".join(f"{k}={vals[k]!r}" for k in ENUMS if vals.get(k)))
    print(
        "   "
        + "; ".join(
            f"{k}={vals[k]!r}"
            if k in vals
            else f"{k}=<absent, default {REG.get(k, {}).get('Value', '<unregistered>')!r}>"
            for k in SHOW
        )
    )
    print(f"   migrate + load: {migration}")
    print(f"   problems: {problems or 'none'}")
print(f"== {len(sys.argv) - 2} CSVs, {bad} with problems")
sys.exit(1 if bad else 0)
