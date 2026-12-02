"""Check parameter CSVs against the parameter registry of a BFS checkout, without importing bfs2.

    python -I check_pins_registry.py <BFS checkout> <params CSV> [<params CSV> ...]

For each CSV it reports the header and column count (bfs batch reads 4 columns), the rows whose key is
not registered in bfs2/config/_default_params.py (DEFAULT_PARAMS) and is not one of the legacy names
migrate_params_csv removes, enum values outside the set the checkout validates, duplicate rows, and
whether the CSV has a row for each CHANGED_DEFAULTS key (a missing row picks up the new default).
It reads the registry module by path (it imports nothing from bfs2), so it runs without a GPU, CUDA
or the BFS environment, and it starts no BFS process. Exit 1 if a header, a column count or an enum
value is wrong; unregistered keys are reported, not failed, because bfs batch keeps and ignores them.
"""

import ast
import csv
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path


def literal_tuple(source: str, name: str) -> tuple[str, ...]:
    """The string arguments of ``name = Literal[...]`` at module level."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            sl = node.value.slice
            return tuple(e.value for e in (sl.elts if isinstance(sl, ast.Tuple) else [sl]))
    raise SystemExit(f"{name} not found")


def set_literal(source: str, name: str) -> set[str]:
    """The strings of a set literal assigned to ``name`` anywhere in the module."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return {e.value for e in node.value.elts}
    raise SystemExit(f"{name} not found")


def main(tree: str, *csvs: str) -> int:
    root = Path(tree)
    registry_file = root / "bfs2/config/_default_params.py"
    spec = importlib.util.spec_from_file_location("_default_params", registry_file)
    registry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registry)
    registered = {r["Parameter"] for r in registry.DEFAULT_PARAMS}
    params_io = (root / "bfs2/config/params_io.py").read_text(encoding="utf-8")
    migrated = set_literal(params_io, "duplicates_to_remove") | set_literal(params_io, "obsolete_to_remove")
    migrated |= {"post_zarr_pyramid"}
    changed = [k for k in ("seg_tile_grid", "label_free_backend") if f'"{k}"' in params_io]
    requests = (root / "bfs2/types/requests.py").read_text(encoding="utf-8")
    methods = ("2d_stitched", "3d_flows")  # params_adapter's as_literal sets for both compartments
    enums = {
        "seg_nuclei_method": methods,
        "seg_cell_method": methods,
        "seg_tile_grid": literal_tuple(requests, "TileGrid"),
        "seg_boundary_mode": literal_tuple(requests, "BoundaryMode"),
        "seg_relabel_mode": ("cell_by_nuclei", "nuclei_by_cell", "nuclei_by_cell_expand", "none"),
        "denoise_model": literal_tuple(requests, "DenoiseModel"),
        "track_method": literal_tuple(requests, "TrackingMethod"),
    }
    git = ["git", "-C", str(root)]
    head = subprocess.run([*git, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run([*git, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
    print(f"# BFS checkout at {head} ({len(dirty.stdout.splitlines())} modified tracked files)")
    digest = hashlib.sha256(registry_file.read_bytes()).hexdigest()[:16]
    print(f"# DEFAULT_PARAMS: {len(registered)} rows (_default_params.py sha256 {digest}…)")
    print(f"# legacy names migrate_params_csv removes: {len(migrated)}; CHANGED_DEFAULTS keys: {changed}")
    bad = 0
    unregistered_union: dict[str, int] = {}
    for name in csvs:
        with open(name, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        header, body = rows[0], rows[1:]
        widths = sorted({len(r) for r in body})
        keys = [r[0] for r in body]
        values = {r[0]: r[1].strip() for r in body}
        unknown = [k for k in keys if k not in registered and k not in migrated]
        legacy = [k for k in keys if k not in registered and k in migrated]
        wrong = [f"{k}={values[k]!r}" for k in enums if values.get(k) and values[k] not in enums[k]]
        dups = sorted({k for k in keys if keys.count(k) > 1})
        no_row = [k for k in changed if k not in values]
        bad += (header != registry.PARAMS_COLUMNS) + (widths != [4]) + len(wrong)
        for k in unknown:
            unregistered_union[k] = unregistered_union.get(k, 0) + 1
        print(
            f"{name}: header {'ok' if header == registry.PARAMS_COLUMNS else header}; columns {widths}; "
            f"{len(body)} rows; unregistered {len(unknown)}; legacy {legacy or 'none'}; "
            f"bad enum {wrong or 'none'}; duplicates {dups or 'none'}; "
            f"no row for {no_row or 'none'}; methods {values.get('seg_nuclei_method')}/{values.get('seg_cell_method')}"
        )
    if unregistered_union:
        print("unregistered keys (key: number of CSVs carrying it):")
        print("  " + ", ".join(f"{k}: {n}" for k, n in unregistered_union.items()))
    print(f"{'FAIL' if bad else 'PASS'}: {bad} header, column or enum problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
