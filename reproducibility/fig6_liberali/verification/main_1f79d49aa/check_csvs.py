"""Check Figure 6 parameter CSVs against BFS main: 4 columns, registered keys, request builders accept them.

Run from the root of a BFS main checkout (bfs2 must import from it):
    python - -- <scratch dir> <csv>... < check_csvs.py
Copies each CSV into <scratch dir> before migrate_params_csv (which may rewrite the file it is given).
"""

import ast
import csv
import shutil
import sys
from pathlib import Path

import bfs2

root = Path.cwd()
assert bfs2.__file__.startswith(str(root) + "/"), bfs2.__file__
print("bfs2:", bfs2.__file__)

from bfs2.adapters import params_adapter as pa  # noqa: E402
from bfs2.config._default_params import DEFAULT_PARAMS  # noqa: E402
from bfs2.config.params_io import load_params_csv, migrate_params_csv  # noqa: E402

args = sys.argv[1:]
if args and args[0] == "--":
    args = args[1:]
out = Path(args[0])
out.mkdir(parents=True, exist_ok=True)
registered = {p["Parameter"]: p["Value"] for p in DEFAULT_PARAMS}

# The two removal sets of migrate_params_csv, read from its source.
tree = ast.parse((root / "bfs2/config/params_io.py").read_text())
removed = set()
for node in ast.walk(tree):
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        if node.targets[0].id in ("duplicates_to_remove", "obsolete_to_remove"):
            removed |= {e.value for e in node.value.elts}

for i, src in enumerate(Path(a) for a in args[1:]):
    print(f"\n== {src}")
    rows = list(csv.reader(open(src, newline="", encoding="utf-8")))
    header, body = rows[0], rows[1:]
    widths = {len(r) for r in body}
    print("header:", header, "| row widths:", sorted(widths), "| rows:", len(body))
    keys = [r[0] for r in body]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    unreg = sorted(set(keys) - set(registered))
    print("duplicate keys:", dup)
    print("unregistered keys:", [(k, "migrate removes" if k in removed else "kept, unread by BFS") for k in unreg])
    missing = sorted(set(registered) - set(keys))
    print(f"registered keys missing from the CSV ({len(missing)}; main adds them with their defaults):")
    for k in missing:
        print(f"   {k} = {registered[k]!r}")
    work = out / f"{i}_{src.name}"
    shutil.copy2(src, work)
    migrate_params_csv(work)
    params = load_params_csv(work)
    pre = pa.params_to_preprocess_request(params, "/x/fused.ome.zarr", out / "proj", project_root=out / "proj")
    seg = pa.params_to_segmentation_request(params, out / "in", out / "proj", "C0")
    trk = pa.params_to_tracking_request(params, out / "masks", out / "proj")
    print("preprocess request: ok;", {k: getattr(pre, k) for k in ("denoise_enabled",) if hasattr(pre, k)})
    print(
        "segmentation request: ok;",
        {k: getattr(seg, k, None) for k in ("nuclei_method", "use_3d", "use_tensorrt", "use_bfloat16", "tile_grid")},
    )
    print(
        "tracking request: ok;",
        {
            k: getattr(trk, k, None)
            for k in ("tracking_method", "reclaim_lag_frames", "merge_split_backward", "use_gpu", "profile")
        },
    )
print("\nCHECK_DONE")
