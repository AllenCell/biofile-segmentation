"""Check the Figure 2 pins, file lists and helper tools against a BFS checkout, CPU only (first run: main 1f79d49aa).

For each pinned parameter CSV (the 8 segmentation pins, the 4 preprocessing pins, and regen_main's F2-L_main.csv,
which the Beaker route fig2_F2L_pre feeds to `bfs batch`, and F2-H_main.csv):
- the header; a two-column pin must be refused by `bfs batch`'s migration, which is why four_columns.py exists;
- every key: registered in this checkout's DEFAULT_PARAMS, removed by the migration (an alias or an obsolete row),
  or kept unregistered (bfs batch keeps it, a GUI save drops it);
- the enumerated values BFS validates or maps (methods, tile grid, boundary mode, input sources, black-reference
  mode, denoise model and method), after the migration;
- the rows the migration adds (this checkout's defaults for rows the pin lacks), and which of them are new or have
  a different default than in an older checkout (default df2b8ce56): those rows can change a rerun's output.
Then it writes every copy the guide's commands write (four_columns.py for the segmentation pins: the raw and restored
arms, each plain and with the F2-H and F2-L replacement rows; set_params.py for the preprocessing pins), runs
`migrate_params_csv` and `load_params_csv` on each (the first two steps of `bfs batch`) and checks the rows set.
The archived Beaker copy (regen_main/beaker/fig2_cpsam_raw/params/) must equal a conversion made here.
File lists: columns, 25 rows, crop boxes; select_scenes.py on the replacement scenes.
It runs no `bfs` command, starts no GPU and writes only WORK.

usage (from the root of the BFS checkout under test, with its Python):
    CUDA_VISIBLE_DEVICES= python -B -I <this file> <reproducibility folder> <WORK> [<older commit>]
"""

import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import bfs2  # noqa: E402
from bfs2.config._default_params import DEFAULT_PARAMS  # noqa: E402
from bfs2.config.params_io import load_params_csv, migrate_params_csv  # noqa: E402
from bfs2.types.requests import BOUNDARY_MODES, DENOISE_MODELS, TILE_GRIDS  # noqa: E402
from bfs2.utils.folder_naming import AUTO_INPUT_SOURCE, PREPROC_SOURCE_FOLDERS, SEG_METHODS  # noqa: E402

repro, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
older = sys.argv[3] if len(sys.argv) > 3 else "df2b8ce56"
assert Path(bfs2.__file__).resolve().is_relative_to(Path.cwd().resolve()), bfs2.__file__
work.mkdir(parents=True, exist_ok=False)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


head = git("rev-parse", "--short=9", "HEAD").strip()
print(f"# BFS {head}, bfs2 {bfs2.__version__} imported from {Path(bfs2.__file__).parent}")
REG = {p["Parameter"]: p for p in DEFAULT_PARAMS}
ns: dict = {}
exec(compile(git("show", f"{older}:bfs2/config/_default_params.py"), f"{older}:_default_params.py", "exec"), ns)
OLD = {p["Parameter"]: p for p in ns["DEFAULT_PARAMS"]}
new_rows = sorted(set(REG) - set(OLD))
changed = sorted(k for k in set(REG) & set(OLD) if REG[k]["Value"] != OLD[k]["Value"])
print(f"# registry: {len(REG)} rows here, {len(OLD)} at {older}; {len(new_rows)} new: {new_rows}")
print(
    f"#   {len(changed)} with a different default: "
    + "; ".join(f"{k} {OLD[k]['Value']!r} -> {REG[k]['Value']!r}" for k in changed)
)

G = repro / "fig2_h2b"
T = G / "verification/run_it_yourself"
PP = G / "paper_params"
SOURCES = [*PREPROC_SOURCE_FOLDERS, AUTO_INPUT_SOURCE]
ENUMS = {
    "seg_nuclei_method": SEG_METHODS,
    "seg_cell_method": SEG_METHODS,
    "seg_tile_grid": TILE_GRIDS,
    "seg_boundary_mode": BOUNDARY_MODES,
    "seg_nuclei_input_source": SOURCES,
    "seg_cell_input_source": SOURCES,
    "blackref_mode": ("offset", "image", "none"),
    "denoise_model": DENOISE_MODELS,
    "denoise_method": ("selfcal", "dynamic", "constant"),
}
fails = 0


def fail(msg):
    global fails
    fails += 1
    print(f"   FAIL {msg}")


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.reader(f) if r]


def tool(script, *args, py=sys.executable):
    r = subprocess.run([py, "-B", "-I", str(script), *map(str, args)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{script.name} failed: {r.stdout}{r.stderr}")
    return r.stdout


def check_pin(pin):
    rows = read_rows(pin)
    header, body = rows[0], rows[1:]
    keys = [r[0] for r in body]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    print(
        f"-- {pin.relative_to(repro)}: {len(header)} columns {header}, {len(body)} rows"
        + (f", duplicates {dup}" if dup else "")
    )
    plain = work / f"{pin.stem}__plain.csv"
    plain.write_bytes(pin.read_bytes())
    four = work / f"{pin.stem}__4col.csv"
    if header == ["Parameter", "Value"]:
        try:
            migrate_params_csv(plain)
            fail("the two-column pin was accepted by migrate_params_csv")
        except ValueError as exc:
            print(f"   two-column pin refused by migrate_params_csv: {str(exc)[:90]}...")
        tool(T / "four_columns.py", pin, four)
    else:
        four.write_bytes(pin.read_bytes())
    migrate_params_csv(four)
    loaded = load_params_csv(four)
    pinned = {r[0]: r[1] if len(r) > 1 else "" for r in body}
    unreg = [k for k in pinned if k not in REG]
    removed = [k for k in unreg if k not in loaded]
    kept = [k for k in unreg if k in loaded]
    added = sorted(set(loaded) - set(pinned))
    moved = sorted(k for k in pinned if k in loaded and str(loaded[k]) != str(pinned[k]))
    print(
        f"   keys: {len(pinned) - len(unreg)} registered; {len(removed)} removed by the migration (aliases and obsolete"
        f" rows); {len(kept)} kept unregistered: {kept}"
    )
    print(
        f"   migration changed {len(moved)} pinned values: "
        + "; ".join(f"{k} {pinned[k]!r} -> {loaded[k]!r}" for k in moved)
    )
    new_here = [k for k in added if k not in OLD]
    diff_here = [k for k in added if k in OLD and OLD[k]["Value"] != REG[k]["Value"]]
    print(
        f"   migration added {len(added)} rows: {len(new_here)} of the {len(new_rows)} rows new since {older}; "
        f"rows whose default changed since {older}: {diff_here}"
    )
    for key, allowed in ENUMS.items():
        value = str(loaded.get(key, "")).strip()
        if key == "seg_tile_grid":
            value = value.lower() or "anchored"
        if value and value not in allowed:
            fail(f"{key}={value!r} is not one of {list(allowed)}")
    print("   enumerated values: " + ", ".join(f"{k}={loaded.get(k, '')!r}" for k in ENUMS if k in loaded))
    return loaded


def check_copy(path, want):
    migrate_params_csv(path)
    got = load_params_csv(path)
    bad = {k: got.get(k) for k, v in want.items() if str(got.get(k)) != str(v)}
    if bad:
        fail(f"{path.name}: {bad} (wanted {want})")
    return not bad


print("== segmentation pins")
project = work / "project"
for pin in sorted((PP / "segmentation").glob("F2_*_cellpose.csv")):
    loaded = check_pin(pin)
    for k, v in {
        "seg_nuclei_method": "3d_flows",
        "seg_tile_grid": "cellpose",
        "seg_tile_grid_halo": "False",
        "seg_anisotropy_override": "true",
        "seg_anisotropy_override_value": "3.09",
    }.items():
        if str(loaded.get(k)) != v:
            fail(f"{pin.name}: {k}={loaded.get(k)!r}, expected {v!r}")
    arm = {"project_root": str(project), "seg_roi_extend_dim_edges": "False"}
    if "_raw_" in pin.name:
        arm["seg_nuclei_input_source"] = "Raw (no preprocessing)"
    variants = {
        "arm": {},
        "H_replacement": {"seg_roi_enable": "false", "seg_flow_enable_percentile_stretch": "false"},
        "L_S23": {"seg_flow_enable_percentile_stretch": "false"},
    }
    ok = 0
    for name, extra in variants.items():
        rows = {**arm, **extra}
        out = work / f"{pin.stem}__{name}.csv"
        tool(T / "four_columns.py", pin, out, *[f"{k}={v}" for k, v in rows.items()])
        ok += check_copy(
            out, {**rows, "seg_tile_grid": "cellpose", "seg_tile_grid_halo": "False", "seg_nuclei_method": "3d_flows"}
        )
    print(f"   four_columns.py copies (arm, F2-H replacement, F2-L S23) that load with every row as set: {ok}/3")

print("== preprocessing pins")
for pin in sorted((PP / "preprocessing").glob("F2-*.csv")):
    check_pin(pin)
    out = work / f"{pin.stem}__project.csv"
    tool(T / "set_params.py", pin, out, f"project_root={project}", "cp3_python=/opt/cp3/bin/python", py="python3")
    ok = check_copy(out, {"project_root": str(project), "cp3_python": "/opt/cp3/bin/python"})
    print(f"   set_params.py copy loads with project_root and cp3_python as set: {ok}")
print("== regen_main pins (F2-L_main.csv: Beaker route fig2_F2L_pre; F2-H_main.csv)")
for name in ("F2-L_main.csv", "F2-H_main.csv"):
    pin = repro / "regen_main/preprocessing/pins" / name
    check_pin(pin)
    out = work / f"{pin.stem}__project.csv"
    tool(T / "set_params.py", pin, out, f"project_root={project}", "cp3_python=/opt/cp3/bin/python", py="python3")
    zatt = {k: "False" for k in ("zatt_debris_mask", "zatt_debris_clamp_fit_end", "zatt_trust_crop_extent")}
    ok = check_copy(out, {"project_root": str(project), "cp3_python": "/opt/cp3/bin/python", **zatt})
    print(f"   set_params.py copy loads as set, with the three #900 rows False: {ok}")

print("== the archived Beaker conversion (regen_main/beaker/fig2_cpsam_raw, made with an older registry)")
archived = repro / "regen_main/beaker/fig2_cpsam_raw/params/F2_cpsam_raw_cellpose_4col.csv"
here = work / "F2_cpsam_raw__beaker_rows.csv"
tool(T / "four_columns.py", PP / "segmentation/F2_cpsam_raw_cellpose.csv", here, "seg_roi_extend_dim_edges=False")
pairs = [{r[0]: r[1] for r in read_rows(p)} for p in (archived, here)]
copy = work / "F2_cpsam_raw__beaker_archived.csv"
copy.write_bytes(archived.read_bytes())
migrate_params_csv(copy)
migrate_params_csv(here)
same_load = load_params_csv(copy) == load_params_csv(here)
print(
    f"   Parameter,Value pairs equal: {pairs[0] == pairs[1]} ({len(pairs[0])} rows); loaded values equal: {same_load}"
)
if pairs[0] != pairs[1] or not same_load:
    fail("the archived Beaker conversion differs from this checkout's")

print("== file lists")
need = ["path", "br_path", "scene_index", "selected", *(f"crop_{a}_{b}" for a in "zyx" for b in ("min", "max"))]
for fl, cohort, picks in (
    (PP / "file_lists/F2-H_file_list_20260325_181524.csv", "F2-H", "11,12,15,21"),
    (PP / "file_lists/F2-L_file_list_20260624_163324.csv", "F2-L", "23"),
):
    with open(fl, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    missing = [c for c in need if c not in rows[0]]
    blank = sum(1 for r in rows for c in need[4:] if not str(r.get(c, "")).strip())
    nd2 = sorted({Path(r["path"].replace("\\", "/")).name for r in rows})
    print(
        f"-- {fl.name}: {len(rows)} rows, scene_index {rows[0]['scene_index']}..{rows[-1]['scene_index']}, "
        f"missing columns {missing}, blank crop cells {blank}, selected {sum(r['selected'] == 'True' for r in rows)}, ND2 {nd2}"
    )
    if len(rows) != 25 or missing or blank:
        fail(f"{fl.name}: not 25 rows with every crop box")
    sel = work / f"{cohort}_replacements.csv"
    print("   " + tool(T / "select_scenes.py", fl, sel, picks, py="python3").strip())
print(f"== {fails} failures")
sys.exit(1 if fails else 0)
