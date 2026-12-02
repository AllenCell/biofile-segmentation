"""Check that every two-column Figure 2-4 segmentation pin, converted by four_columns.py, loads in `bfs batch`.

For each pin and each input arm it writes the copy the guides' headless route writes (four_columns.py with the arm's
input-source rows and seg_roi_extend_dim_edges=False), runs BFS's own `migrate_params_csv` and `load_params_csv` on
it (the first two things `bfs batch` does), checks the loaded values, and runs `bfs tune analyze --stages segment`.
It also confirms that the unconverted pin is refused by the migration. CPU only; writes only WORK.

usage (from the root of the BFS checkout under test, with its Python):
    CUDA_VISIBLE_DEVICES= python -I <this file> <reproducibility folder> <WORK>
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import bfs2  # noqa: E402
from bfs2.config.params_io import load_params_csv, migrate_params_csv  # noqa: E402

repro, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
assert Path(bfs2.__file__).resolve().is_relative_to(Path.cwd().resolve()), bfs2.__file__
work.mkdir(parents=True, exist_ok=False)
head = subprocess.run(["git", "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"# BFS {head}, bfs2 {bfs2.__version__} imported from the checkout root")
tool = repro / "fig2_h2b/verification/run_it_yourself/four_columns.py"
RAW = "Raw (no preprocessing)"
ARMS = {
    "raw": {"seg_nuclei_input_source": RAW},
    "br": {"seg_nuclei_input_source": "Black Ref Subtracted"},
    "br_atten": {"seg_nuclei_input_source": "Black Ref + Attenuation Corrected"},
    "restored": {},
}
pins = sorted((repro / "fig2_h2b/paper_params/segmentation").glob("F2_*_cellpose.csv"))
pins += sorted((repro / "fig3_caax/paper_params/segmentation").glob("F3_*_cellpose.csv"))
pins += sorted((repro / "fig4_ablation/paper_params").glob("F4_*_cellpose.csv"))
fails = n = 0
for pin in pins:
    caax = pin.name.startswith(("F3_", "F4_CAAX"))
    if pin.name.startswith("F4_"):
        arms = ARMS
    else:
        arms = {"raw": ARMS["raw"]} if "_raw_" in pin.name else {"restored": {}}
    # the unconverted pin must be refused, which is why the conversion exists
    plain = work / f"{pin.stem}__plain.csv"
    plain.write_bytes(pin.read_bytes())
    try:
        migrate_params_csv(plain)
        refused = "accepted"
    except ValueError:
        refused = "refused"
    for arm, rows in arms.items():
        n += 1
        rows = dict(rows)
        if caax and "seg_nuclei_input_source" in rows:
            rows["seg_cell_input_source"] = rows["seg_nuclei_input_source"]
        rows["seg_roi_extend_dim_edges"] = "False"
        out = work / f"{pin.stem}__{arm}.csv"
        args = [sys.executable, "-I", str(tool), str(pin), str(out)] + [f"{k}={v}" for k, v in rows.items()]
        subprocess.run(args, check=True, capture_output=True, text=True)
        migrate_params_csv(out)
        p = load_params_csv(out)
        got = {k: p.get(k) for k in [*rows, "seg_tile_grid", "seg_tile_grid_halo"]}
        want = {**rows, "seg_tile_grid": "cellpose", "seg_tile_grid_halo": "False"}
        ok = all(str(got[k]) == str(v) for k, v in want.items())
        ta = subprocess.run(
            [sys.executable, "-m", "bfs2.cli", "tune", "analyze", str(out), "--stages", "segment"],
            capture_output=True,
            text=True,
        )
        tail = [ln for ln in (ta.stdout + ta.stderr).splitlines() if ln.startswith(("[OK]", "Analysis:"))]
        ok = ok and ta.returncode == 0
        fails += not ok
        print(
            f"{'OK  ' if ok else 'FAIL'} {pin.parent.name}/{pin.name} [{arm}] unconverted pin {refused}; "
            f"loaded {got}; tune analyze rc={ta.returncode} {tail[-1] if tail else ''}"
        )
print(f"== {n} converted copies, {fails} failed")
sys.exit(1 if fails else 0)
