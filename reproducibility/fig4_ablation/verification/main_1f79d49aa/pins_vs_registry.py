"""Static check of the Figure 4 parameter CSVs against a BFS checkout's registry (CPU, reads only).

For each CSV: its header (two or four columns), every key against DEFAULT_PARAMS and the keys
migrate_params_csv removes, and the enum values the Figure 4 routes depend on:
seg_nuclei_method / seg_cell_method, seg_boundary_mode, seg_tile_grid, and the input-source
labels (the four arm labels must be keys of bfs2/cli.py's _source_to_folder). It also checks that
the rows the guide adds (seg_roi_extend_dim_edges, seg_tile_grid, seg_tile_grid_halo) are
registered, and reports the registry default of the keys a pin leaves out that the route depends
on. It runs no BFS stage and imports only the registry and bfs2.types.requests.

usage (from the root of the BFS checkout, with its Python):
    python -B <this file> <csv> [<csv> ...]
"""

import csv
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path.cwd()))
import bfs2  # noqa: E402

TREE = pathlib.Path.cwd().resolve()
assert pathlib.Path(bfs2.__file__).resolve().is_relative_to(TREE), bfs2.__file__
from bfs2.config._default_params import DEFAULT_PARAMS  # noqa: E402
from bfs2.types.requests import BOUNDARY_MODES, TILE_GRIDS  # noqa: E402

REG = {p["Parameter"]: p for p in DEFAULT_PARAMS}
src = (TREE / "bfs2/config/params_io.py").read_text(encoding="utf-8")
body = src[src.index("def migrate_params_csv") :]
removed = set(re.findall(r'^\s+"([a-z0-9_]+)",', body[: body.index("params_default_true")], re.M))
cli = (TREE / "bfs2/cli.py").read_text(encoding="utf-8")
block = cli[cli.index("_source_to_folder = {") :]
block = block[: block.index("}")]
labels = set(re.findall(r'^\s+"([^"]+)":', block, re.M))
ARMS = {
    "raw": "Raw (no preprocessing)",
    "br": "Black Ref Subtracted",
    "br_atten": "Black Ref + Attenuation Corrected",
    "restored": "Black Ref + Attenuation + Denoised",
}
METHODS = ("2d_stitched", "3d_flows")
ADDED = ("seg_roi_extend_dim_edges", "seg_tile_grid", "seg_tile_grid_halo")

print(f"BFS tree {TREE}; {len(REG)} registered keys; {len(removed)} keys migrate_params_csv removes")
print(
    f"_source_to_folder labels: {len(labels)}; arm labels present: "
    + ", ".join(f"{a}={'yes' if l in labels else 'NO'}" for a, l in ARMS.items())
)
print("guide-added rows registered: " + ", ".join(f"{k}={'yes' if k in REG else 'NO'}" for k in ADDED))
for k in ("seg_roi_extend_dim_edges", "seg_tile_grid", "zatt_debris_clamp_fit_end", "selfcal_reference_tp"):
    if k in REG:
        print(f"registry default {k}={REG[k].get('Value', '')!r}")
bad = 0
for path in sys.argv[1:]:
    rows = [r for r in csv.reader(open(path, newline="", encoding="utf-8-sig")) if r]
    header, data = rows[0], rows[1:]
    keys = [r[0] for r in data]
    vals = {r[0]: (r[1] if len(r) > 1 else "") for r in data}
    unreg = sorted(k for k in set(keys) if k not in REG and k not in removed)
    dropped = sorted(k for k in set(keys) if k in removed)
    problems = []
    for k in ("seg_nuclei_method", "seg_cell_method"):
        if k in vals and vals[k] and vals[k] not in METHODS:
            problems.append(f"{k}={vals[k]!r}")
    if vals.get("seg_boundary_mode") and vals["seg_boundary_mode"] not in BOUNDARY_MODES:
        problems.append(f"seg_boundary_mode={vals['seg_boundary_mode']!r}")
    if vals.get("seg_tile_grid") and vals["seg_tile_grid"].lower() not in TILE_GRIDS:
        problems.append(f"seg_tile_grid={vals['seg_tile_grid']!r}")
    for k in ("seg_nuclei_input_source", "seg_cell_input_source"):
        v = vals.get(k, "")
        if v and v != "auto" and v not in labels:
            problems.append(f"{k}={v!r} not a _source_to_folder label")
    bad += bool(problems)
    print(
        f"-- {pathlib.Path(path).name}: {len(header)} columns {header[:4]}, {len(keys)} rows, "
        f"{len(keys) - len(set(keys))} duplicate keys"
    )
    print(
        f"   not in DEFAULT_PARAMS and not removed by migrate_params_csv: {len(unreg)} {unreg[:12]}"
        + (" ..." if len(unreg) > 12 else "")
    )
    print(f"   removed by migrate_params_csv (deregistered keys): {len(dropped)}")
    show = (
        "seg_nuclei_method",
        "seg_cell_method",
        "seg_boundary_mode",
        "seg_tile_grid",
        "seg_tile_grid_halo",
        "seg_roi_extend_dim_edges",
        "seg_roi_enable",
        "seg_nuclei_input_source",
        "seg_cell_input_source",
        "crop_enabled",
        "seg_use_cropped",
        "zatt_debris_clamp_fit_end",
        "denoise_method",
    )
    print(
        "   "
        + "; ".join(
            f"{k}={vals[k]!r}" if k in vals else f"{k}=<absent, default {REG.get(k, {}).get('Value', '?')!r}>"
            for k in show
        )
    )
    print(f"   enum problems: {problems or 'none'}")
print(f"== {len(sys.argv) - 1} CSVs, {bad} with enum problems")
sys.exit(1 if bad else 0)
