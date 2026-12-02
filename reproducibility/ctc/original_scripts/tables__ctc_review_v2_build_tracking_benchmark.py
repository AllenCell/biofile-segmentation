"""Build the v2 BFS-vs-HOCT tracking review package (29 September 2026).

One command rebuilds every output, including published_comparison/, from one BFS result directory
(harness layout <dir>/bfs/<ds>/<seq>_RES with per-root scores_*.csv and timings.csv):

    cd /mnt/f/BFS_tracking_figure/ctc_review_v2_2026-09-29
    PYTHONPATH=/mnt/c/Users/derekt/Documents/GitHub/bfs-paper-figures/src \
        /home/derekt/miniforge3/envs/bfs2/bin/python build_tracking_benchmark.py \
        --bfs-dir /mnt/d/BFS_tracking_figure/exp/combined_r6

--bfs-dir refreshes the snapshot in inputs/ from the live result files (BFS and HOCT CTC scores, held-out TRIF
scores, resource measurements, lattice truth) and records their hashes. Without --bfs-dir the bundled snapshot is
re-rendered after its hashes are verified. The run's status (INTERIM/FINAL), code SHA and completion checks come
from RUNS below. CPU only: no tracker runs, no GPU use, no network.
"""

from pathlib import Path
import argparse
import datetime
import glob
import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from bfs_figures.settings.style import use_crm_style
from bfs_figures.library.pdf_spec import require_pdf_spec

HERE = Path(__file__).resolve().parent
DATE = "2026-09-29"
PREVIOUS = "2026-09-28"
D = Path("/mnt/d/BFS_tracking_figure")
F = Path("/mnt/f/BFS_tracking_figure")
REPO = Path("/mnt/c/dev/BFS_main_local_github_runners/BFS")

# Each BFS result directory the package may be built from. The directory name is the only build parameter.
RUNS = {
    "divhyp_final2": dict(
        status="INTERIM",
        label="division branch, divhyp_final2",
        branch="fix/tracking-division-hypotheses",
        commit="9c231dab88d02a311b6067855dac6ec152a798fa",
        worktree=Path("/home/derekt/bfs_wt/wt_divhyp"),
        description="exp/fixes-on-780 (dd9e9218) + competing division hypotheses. Best single codebase while the "
        "combined run (exp/combined-r6) was still running.",
        done_markers=[(D / "work/divhyp/final2.out", "REGRESSION_DONE")],
        lattice_score=(D / "exp/divhyp_lattice/score.json", "divhyp"),
        lattice_resources=None,
    ),
    "combined_r6": dict(
        status="FINAL",
        label="combined, combined_r6",
        branch="exp/combined-r6",
        commit=None,
        commit_log=D / "work/combined/lat.out",
        worktree=Path("/home/derekt/bfs_wt/combined"),
        description="exp/fixes-on-780 (dd9e9218) + perf round 2 (0b822017a) + motion (ecd5437a9) + division "
        "(9c231dab8), branch exp/combined-r6.",
        done_markers=[
            (D / "work/combined/run_all.out", "ALL_DONE"),
            (D / "work/combined/regress.out", "REGRESSION_DONE"),
        ],
        lattice_score=(D / "exp/combined_r6_lattice/score.json", "combined_r6_lattice"),
        lattice_resources=D / "exp/combined_r6_lattice/monrun.json",
    ),
}
HOCT_SCORE_DIRS = [F / "final/hoct", F / "dev2d/hoct", F / "final_heldout/hoct_clean"]  # compare_all.py order
KEY = ["dataset", "sequence"]
METRICS = ["OP_CLB(0)", "LNK", "BIO(0)", "CT", "TF", "BC(0)", "CCA", "TRA", "DET"]
LABEL = {"OP_CLB(0)": "CLB", "BIO(0)": "BIO", "BC(0)": "BC(0)"}
COLORS = {"BFS": "#2678b2", "HOCT": "#ce652e"}
PUBLISHED_COLORS = {"HOCT": COLORS["HOCT"], "Trackastra": "#7950a3", "ByoTrack": "#16836a"}
UNSEEN_SHADE = "#f7eed3"
STATUS_STYLE = {"INTERIM": ("#8a5a00", "#fff1cc", "#c99a2e"), "FINAL": ("#1d6b3f", "#e1f2e7", "#4f9a6c")}
# HOCT preprint 2607.11754, Sec. 4.1 and App. A: trained on these 16 CTC datasets (sequence 01 train, 02 validation);
# the leaderboard model was trained jointly on all of them. Never seen by HOCT: Huh7, DRO, TRIC, TRIF.
HOCT_TRAINING = {
    "BF-C2DL-HSC",
    "BF-C2DL-MuSC",
    "DIC-C2DH-HeLa",
    "Fluo-C2DL-MSC",
    "Fluo-C3DH-A549",
    "Fluo-C3DH-A549-SIM",
    "Fluo-C3DH-H157",
    "Fluo-C3DL-MDA231",
    "Fluo-N2DH-GOWT1",
    "Fluo-N2DH-SIM+",
    "Fluo-N2DL-HeLa",
    "Fluo-N3DH-CE",
    "Fluo-N3DH-CHO",
    "Fluo-N3DH-SIM+",
    "PhC-C2DH-U373",
    "PhC-C2DL-PSC",
}
ORDERS = {
    "3D": [
        "Fluo-C3DH-A549",
        "Fluo-C3DL-MDA231",
        "Fluo-N3DH-CE",
        "Fluo-N3DH-CHO",
        "Fluo-N3DH-SIM+",
        "Fluo-C3DH-A549-SIM",
        "Fluo-C3DH-H157",
        "Fluo-N3DL-DRO",
        "Fluo-N3DL-TRIC",
    ],
    "2D": [
        "BF-C2DL-HSC",
        "Fluo-N2DH-SIM+",
        "Fluo-N2DL-HeLa",
        "PhC-C2DH-U373",
        "PhC-C2DL-PSC",
        "BF-C2DL-MuSC",
        "DIC-C2DH-HeLa",
        "Fluo-C2DL-Huh7",
        "Fluo-C2DL-MSC",
        "Fluo-N2DH-GOWT1",
    ],
}
RES_INPUTS = ["TRIF-1", "TRIF-2", "CE ×9", "Lattice"]
# (input, tracker, role, source, CTC dataset/sequence selector or None for monrun.json, code, note)
RESOURCE_SPEC = [
    (
        "TRIF-1",
        "BFS",
        "shown",
        D / "perf2/trif_new/timings.csv",
        ("Fluo-N3DL-TRIF", "01"),
        "dd71b7beb",
        "perf branch; tracking output identical to dd9e9218 (work/perf2/same_trif_new.out)",
    ),
    (
        "TRIF-2",
        "BFS",
        "shown",
        D / "perf2/trif_new2/timings.csv",
        ("Fluo-N3DL-TRIF", "02"),
        "de178f2f5",
        "perf branch; sequence 02 output identical to dd9e9218 (work/perf2/same_trif_new2.out)",
    ),
    (
        "CE ×9",
        "BFS",
        "shown",
        D / "perf2/ce9_new2/timings.csv",
        ("Fluo-N3DH-CE-x9", "01"),
        "de178f2f5",
        "perf branch; output identical to ce9_base2 on dd9e9218 (work/perf2/same_ce9_q5.out)",
    ),
    (
        "Lattice",
        "BFS",
        "shown",
        D / "perf2/lat_new_fix3/monrun.json",
        None,
        "0b822017a",
        "perf branch head, two-pass; 372 tracks; lat_new_fix (de178f2f5) verified identical to the reference output",
    ),
    (
        "TRIF-1",
        "BFS base",
        "reference",
        D / "final_trif_merged/bfs_run/timings.csv",
        ("Fluo-N3DL-TRIF", "01"),
        "dd9e9218",
        "scored TRIF code before the perf branch",
    ),
    (
        "TRIF-2",
        "BFS base",
        "reference",
        D / "final_trif_merged/bfs_run/timings.csv",
        ("Fluo-N3DL-TRIF", "02"),
        "dd9e9218",
        "scored TRIF code before the perf branch",
    ),
    ("CE ×9", "BFS base", "reference", D / "perf2/ce9_base2/timings.csv", ("Fluo-N3DH-CE-x9", "01"), "dd9e9218", ""),
    (
        "Lattice",
        "BFS base",
        "reference",
        D / "perf2/lat_base3/monrun.json",
        None,
        "dd9e9218",
        "two-pass, back to back with lat_new_fix3",
    ),
    (
        "TRIF-1",
        "HOCT",
        "shown",
        D / "final_trif/hoct_run/timings.csv",
        ("Fluo-N3DL-TRIF", "01"),
        "hoct 0.2.0 general_v1",
        "",
    ),
    (
        "TRIF-2",
        "HOCT",
        "shown",
        D / "final_trif/hoct_run/timings.csv",
        ("Fluo-N3DL-TRIF", "02"),
        "hoct 0.2.0 general_v1",
        "",
    ),
    (
        "CE ×9",
        "HOCT",
        "shown",
        F / "scaling/hoct_clean/timings.csv",
        ("Fluo-N3DH-CE-x9", "01"),
        "hoct 0.2.0 general_v1",
        "whole-device peak: HOCT held the whole card; torch allocated 4.6 GB (figure_final/scaling.csv torch_alloc_gb)",
    ),
    (
        "Lattice",
        "HOCT",
        "shown",
        D / "lattice_hoct/hoct/resources.json",
        None,
        "hoct 0.2.0 general_v1",
        "torch allocated 0.07 GB (work/lathoct/PROGRESS.md)",
    ),
]
LATTICE_TRUTH_SRC = D / "lattice_hoct/score_beadfilt.json"
LATTICE_PARTIAL_SRC = D / "lattice_hoct/ctc_partial_metrics_compact.json"
TRIF_SRC = {"BFS": D / "trif_compact/out/bfs/scores.csv", "HOCT": D / "trif_compact/out/hoct/scores.csv"}
TRIF_SUMMARY_SRC = F / "figure_final/trif_heldout_2026-09-28.csv"
PERF_PROGRESS = D / "work/perf2/PROGRESS.md"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--bfs-dir", type=Path, help="BFS result directory to snapshot; omit to re-render the snapshot")
parser.add_argument("--skip-published", action="store_true", help="do not rebuild published_comparison/")
args = parser.parse_args()
OUT = HERE
IN = HERE / "inputs"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*a, repo=REPO):
    return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True).stdout.strip()


def fmt4(x):
    return float(f"{x:.4f}")


def load_scores(pattern, method):
    files = sorted(glob.glob(pattern))
    assert files, pattern
    x = pd.concat([pd.read_csv(f, dtype={"sequence": str}).assign(source_file=f) for f in files], ignore_index=True)
    x = x[x.method == method]
    assert not x.duplicated(KEY).any(), f"duplicate {method} rows under {pattern}"
    return x


def load_hoct():
    h = pd.concat([load_scores(f"{p}/scores*.csv", "hoct") for p in HOCT_SCORE_DIRS], ignore_index=True)
    assert not h.duplicated(KEY).any(), "a HOCT sequence is scored in two HOCT directories"
    return h


def monrun_or_timings(path, selector):
    if selector is None:
        j = json.loads(Path(path).read_text())
        assert j.get("returncode", 0) == 0 and not j.get("killed")
        return dict(
            seconds=j["seconds"],
            peak_ram_gb=j["peak_ram_gb"],
            peak_gpu_gb=j["peak_gpu_gb"],
            gpu_idle_gb=j["gpu_idle_gb"],
        )
    t = pd.read_csv(path, dtype={"sequence": str})
    r = t[(t.dataset == selector[0]) & (t.sequence == selector[1])]
    assert len(r) == 1, (path, selector)
    r = r.iloc[0]
    return dict(
        seconds=float(r.seconds),
        peak_ram_gb=float(r.peak_ram_gb),
        peak_gpu_gb=float(r.peak_gpu_gb),
        gpu_idle_gb=float(r.gpu_idle_gb),
    )


def run_finished(run):
    """Every completion marker is present; a regression log must END with REGRESSION_DONE."""
    for log, marker in run["done_markers"]:
        lines = [ln.strip() for ln in log.read_text().splitlines() if ln.strip()] if log.exists() else []
        if marker not in lines or (marker == "REGRESSION_DONE" and lines[-1] != marker):
            return f"{log} has no final {marker} line yet"
    return None


# ---------------------------------------------------------------------------------------------------------------
# 1. Snapshot the live result files (only with --bfs-dir)
# ---------------------------------------------------------------------------------------------------------------
if args.bfs_dir:
    src = args.bfs_dir.resolve()
    run = RUNS.get(src.name)
    if run is None:
        sys.exit(f"{src} is not in RUNS; add an entry with its status, commit and completion markers.")
    problem = run_finished(run)
    if problem:
        sys.exit(f"{src.name} is not finished: {problem}.")
    commit = run["commit"]
    if commit is None:  # lat.sh logs `git log --oneline -1` of the worktree it ran
        first = next(
            ln
            for ln in run["commit_log"].read_text().splitlines()
            if ln.split() and len(ln.split()[0]) >= 7 and all(c in "0123456789abcdef" for c in ln.split()[0])
        )
        commit = first.split()[0]
    commit = git("rev-parse", commit)
    wt_head = subprocess.run(
        ["git", "-C", str(run["worktree"]), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    wt_dirty = subprocess.run(
        ["git", "-C", str(run["worktree"]), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    if wt_head and wt_head != commit:
        sys.exit(
            f"worktree {run['worktree']} HEAD {wt_head[:9]} != recorded run commit {commit[:9]}; check which code ran."
        )
    # A build from another run (e.g. FINAL after INTERIM) replaces this one: keep the old outputs and snapshot.
    prov_path = OUT / "provenance.json"
    prev = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    if prev.get("bfs_run") and (prev.get("status"), prev.get("bfs_run")) != (run["status"], src.name):
        dest = OUT / "archive" / f"{prev['status'].lower()}_{prev['bfs_run']}"
        (dest / "published_comparison").mkdir(parents=True, exist_ok=True)
        for p in [*OUT.glob("*.pdf"), *OUT.glob("*.png"), *OUT.glob("*.csv"), *OUT.glob("*.json"), OUT / "README.md"]:
            if p.exists():
                shutil.copy2(p, dest / p.name)
        for pat in ["*.pdf", "*.png", "*.csv", "*.xlsx", "*.json", "*.md"]:
            for p in (OUT / "published_comparison").glob(pat):
                shutil.copy2(p, dest / "published_comparison" / p.name)
        for sub in ["run_scores", "hoct", "trif", "resources", "lattice"]:
            if (IN / sub).exists():
                shutil.copytree(IN / sub, dest / "inputs" / sub, dirs_exist_ok=True)
        for name in ["run_info.json", "source_manifest.json"]:
            if (IN / name).exists():
                shutil.copy2(IN / name, dest / "inputs" / name)
        print(f"archived the {prev['status']} build of {prev['bfs_run']} to {dest}")
    for sub in ["run_scores", "hoct", "trif", "resources", "lattice"]:
        shutil.rmtree(IN / sub, ignore_errors=True)
        (IN / sub).mkdir(parents=True, exist_ok=True)
    manifest = []

    def snap(source, dest, note=""):
        source, dest = Path(source), IN / dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        manifest.append(
            dict(
                file=str(dest.relative_to(IN)),
                source=str(source),
                sha256=sha256(dest),
                source_mtime=datetime.datetime.fromtimestamp(source.stat().st_mtime).isoformat(timespec="seconds"),
                note=note,
            )
        )

    for f in sorted(src.glob("scores*.csv")):
        snap(f, f"run_scores/{f.name}", "BFS CTC scores (py-ctcmetrics via the harness)")
    snap(src / "timings.csv", "run_scores/timings.csv", "BFS per-sequence wall time/RAM/GPU on CTC (not plotted)")
    if (src / "compare_all.csv").exists():
        snap(
            src / "compare_all.csv",
            "run_scores/compare_all.csv",
            "tools/compare_all.py output written by the regression",
        )
    for p in HOCT_SCORE_DIRS:
        for f in sorted(p.glob("scores*.csv")):
            snap(f, f"hoct/{p.parent.name}_{p.name}_{f.name}", "HOCT CTC scores")
    for tracker, p in TRIF_SRC.items():
        snap(p, f"trif/{tracker.lower()}_scores.csv", "held-out TRIF, compact exact CTC scoring (work/compact_ctc.py)")
    snap(TRIF_SUMMARY_SRC, "trif/trif_heldout_2026-09-28.csv", "cross-check copy of the reported TRIF result")
    snap(D / "work/compact_ctc.py", "trif/compact_ctc.py", "the exact compaction scorer")
    for name in ["validate_compact.log", "validate_compact2.log", "validate_compact_markers.log"]:
        lines = [ln for ln in (D / "work" / name).read_text().splitlines() if "IDENTICAL" in ln]
        dest = IN / "trif" / f"{name}.identical_lines.txt"
        dest.write_text("\n".join(lines) + "\n")
        manifest.append(
            dict(
                file=str(dest.relative_to(IN)),
                source=str(D / "work" / name),
                sha256=sha256(dest),
                note="the IDENTICAL verdict lines of the compaction validation",
            )
        )
    spec_rows = list(RESOURCE_SPEC)
    if run["lattice_resources"] is not None:  # the scored code has its own lattice measurement: show it
        spec_rows = [
            (i, "BFS perf branch", "reference", s, sel, c, n)
            if (i, t) == ("Lattice", "BFS")
            else (i, t, r, s, sel, c, n)
            for i, t, r, s, sel, c, n in spec_rows
        ]
        spec_rows.append(
            (
                "Lattice",
                "BFS",
                "shown",
                run["lattice_resources"],
                None,
                commit[:9],
                f"the scored code itself ({src.name}), two-pass, run alone on GPU 1 (work/combined/lat.out)",
            )
        )
    seen, res_rows = {}, []
    for inp, tracker, role, path, sel, code, note in spec_rows:
        if str(path) not in seen:
            seen[str(path)] = f"resources/{path.parent.name}_{path.name}"
            snap(path, seen[str(path)], "resource measurement")
            if path.name == "monrun.json" and (path.parent / "runtime.json").exists():
                snap(path.parent / "runtime.json", f"resources/{path.parent.name}_runtime.json", "own CuPy pool peak")
        res_rows.append(
            dict(
                input=inp,
                tracker=tracker,
                role=role,
                snapshot=seen[str(path)],
                source=str(path),
                selector=json.dumps(sel),
                code=code,
                note=note,
            )
        )
    pd.DataFrame(res_rows).to_csv(IN / "resources/resource_spec.csv", index=False)
    manifest.append(
        dict(
            file="resources/resource_spec.csv",
            source="RESOURCE_SPEC in build_tracking_benchmark.py",
            sha256=sha256(IN / "resources/resource_spec.csv"),
            note="which measurement fills which cell",
        )
    )
    snap(PERF_PROGRESS, "resources/perf2_PROGRESS.md", "perf agent notes (identity proofs, contamination notes)")
    snap(
        D / "work/lathoct/PROGRESS.md",
        "resources/lathoct_PROGRESS.md",
        "lattice agent notes (HOCT lattice torch allocation)",
    )
    snap(F / "figure_final/scaling.csv", "resources/figure_final_scaling.csv", "HOCT CE x9 torch_alloc_gb")
    for log in ["same_trif_new.out", "same_trif_new2.out", "same_ce9_q5.out", "same_lat_new_fix.out"]:
        snap(D / "work/perf2" / log, f"resources/{log}", "output identity check")
    snap(LATTICE_TRUTH_SRC, "lattice/score_beadfilt.json", "HOCT and dd9e9218 lattice truth (bead-filtered)")
    snap(LATTICE_PARTIAL_SRC, "lattice/ctc_partial_metrics_compact.json", "partial-GT CTC metrics (valid ones only)")
    snap(
        run["lattice_score"][0],
        "lattice/run_lattice_score.json",
        f"lattice truth of the scored code, arm {run['lattice_score'][1]}",
    )
    info = dict(
        run=src.name,
        bfs_dir=str(src),
        status=run["status"],
        label=run["label"],
        branch=run["branch"],
        commit=commit,
        description=run["description"],
        worktree=str(run["worktree"]),
        worktree_head_at_build=wt_head or "worktree not found",
        worktree_tracked_changes_at_build=wt_dirty or "none",
        lattice_arm=run["lattice_score"][1],
        lattice_resources_from_scored_code=run["lattice_resources"] is not None,
        completion_markers=[f"{log}: {m}" for log, m in run["done_markers"]],
        snapshot_taken=datetime.datetime.now().isoformat(timespec="seconds"),
    )
    (IN / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    manifest.append(
        dict(file="run_info.json", source="this script", sha256=sha256(IN / "run_info.json"), note="run record")
    )
    previous = [
        dict(
            file=str(p.relative_to(IN)),
            source=str(F / "figure_final/ctc_review_2026-09-28"),
            sha256=sha256(p),
            note="copy of the previous package (outputs, inputs or published_comparison)",
        )
        for p in sorted((IN / "previous_2026-09-28").glob("*"))
    ]
    frozen = [
        dict(
            file=n,
            source=str(F / "figure_final/ctc_review_2026-09-28/inputs" / n),
            sha256=sha256(IN / n),
            note="unchanged",
        )
        for n in [
            "dataset_names.json",
            "published_ctc_all_dataset_scores_2025-01-31.csv",
            "published_hoct_dataset_scores_2026-07-13.csv",
        ]
    ]
    (IN / "source_manifest.json").write_text(json.dumps(manifest + previous + frozen, indent=2) + "\n")

manifest = json.loads((IN / "source_manifest.json").read_text())
for item in manifest:
    assert sha256(IN / item["file"]) == item["sha256"], f"snapshot changed: {item['file']}"
info = json.loads((IN / "run_info.json").read_text())
RUN = RUNS[info["run"]]
STATUS, SHORT_SHA = info["status"], info["commit"][:9]
TAG = f"{STATUS}: BFS {info['label']} @ {SHORT_SHA}"

# ---------------------------------------------------------------------------------------------------------------
# 2. Paired CTC table
# ---------------------------------------------------------------------------------------------------------------
bfs = pd.concat(
    [pd.read_csv(p, dtype={"sequence": str}) for p in sorted((IN / "run_scores").glob("scores*.csv"))],
    ignore_index=True,
)
bfs = bfs[bfs.method == "bfs"]
hoct = pd.concat(
    [pd.read_csv(p, dtype={"sequence": str}) for p in sorted((IN / "hoct").glob("*.csv"))], ignore_index=True
)
hoct = hoct[hoct.method == "hoct"]
assert not bfs.duplicated(KEY).any() and not hoct.duplicated(KEY).any()
short = json.loads((IN / "dataset_names.json").read_text())
d = bfs[KEY + METRICS].merge(
    hoct[KEY + METRICS], on=KEY, suffixes=("_BFS", "_HOCT"), validate="one_to_one", how="outer", indicator=True
)
assert d["_merge"].eq("both").all() and len(d) == 38 and d.dataset.nunique() == 19
d = d.drop(columns="_merge")
assert d.sequence.isin(["01", "02"]).all() and d.groupby("dataset").size().eq(2).all()
assert set(d.dataset) == set(short) == set(ORDERS["3D"]) | set(ORDERS["2D"])
for s in COLORS:
    assert d[[m + "_" + s for m in METRICS]].apply(lambda c: c.dropna().between(0, 1).all()).all()
    assert d[[m + "_" + s for m in METRICS if m not in ["BC(0)", "CCA"]]].notna().all().all()
    assert np.allclose(d["OP_CLB(0)_" + s], (d["LNK_" + s] + d["BIO(0)_" + s]) / 2, atol=1e-9, rtol=0)
for m in ["BC(0)", "CCA"]:
    assert d[m + "_BFS"].isna().equals(d[m + "_HOCT"].isna()), m
d["dim"] = np.where(d.dataset.str.contains("3D"), "3D", "2D")
d["hoct_training_dataset"] = d.dataset.isin(HOCT_TRAINING)
d["delta_CLB"] = d["OP_CLB(0)_BFS"] - d["OP_CLB(0)_HOCT"]
disp = d["OP_CLB(0)_BFS"].map(fmt4) - d["OP_CLB(0)_HOCT"].map(fmt4)
d["CLB_winner"] = np.where(disp > 5e-5, "BFS", np.where(disp < -5e-5, "HOCT", "tie"))
d["CLB_winner_full_precision"] = np.where(d.delta_CLB > 1e-9, "BFS", np.where(d.delta_CLB < -1e-9, "HOCT", "tie"))
d = d.sort_values(KEY).reset_index(drop=True)


def compare(b, h):
    dd = b.map(fmt4) - h.map(fmt4)
    return dict(
        BFS_wins=int((dd > 5e-5).sum()),
        ties=int((dd.abs() <= 5e-5).sum()),
        HOCT_wins=int((dd < -5e-5).sum()),
        BFS_at_least_HOCT=int((dd >= -5e-5).sum()),
        BFS_at_least_HOCT_full_precision=int((b - h >= -1e-9).sum()),
    )


def summarize(frame):
    rows = []
    for group, g in [("All", frame), ("3D", frame[frame.dim == "3D"]), ("2D", frame[frame.dim == "2D"])]:
        for metric in METRICS:
            x = g[[metric + "_BFS", metric + "_HOCT"]].dropna()
            b, h = x.iloc[:, 0], x.iloc[:, 1]
            rows.append(
                dict(
                    group=group,
                    metric=LABEL.get(metric, metric),
                    source_metric=metric,
                    n=len(x),
                    BFS_mean=b.mean(),
                    HOCT_mean=h.mean(),
                    delta_mean=b.mean() - h.mean(),
                    **compare(b, h),
                )
            )
    return pd.DataFrame(rows)


summary = summarize(d)
clb = summary[(summary.group == "All") & (summary.metric == "CLB")].iloc[0]
HOCT_WINS_ON_TRAINING = bool(d[d.CLB_winner == "HOCT"].hoct_training_dataset.all())
unseen = d[~d.hoct_training_dataset]
unseen_ok = int((unseen.CLB_winner != "HOCT").sum())
precision_flips = d[d.CLB_winner != d.CLB_winner_full_precision][
    KEY + ["OP_CLB(0)_BFS", "OP_CLB(0)_HOCT", "delta_CLB", "CLB_winner", "CLB_winner_full_precision"]
]
summary.to_csv(OUT / "ctc_metric_summary.csv", index=False)
paired_cols = (
    KEY
    + ["dim", "hoct_training_dataset"]
    + [m + "_BFS" for m in METRICS]
    + [m + "_HOCT" for m in METRICS]
    + ["delta_CLB", "CLB_winner", "CLB_winner_full_precision"]
)
d[paired_cols].to_csv(OUT / "ctc_paired_scores.csv", index=False)

# ---------------------------------------------------------------------------------------------------------------
# 3. Held-out TRIF, resources, lattice truth
# ---------------------------------------------------------------------------------------------------------------
trif = {}
for tracker in COLORS:
    t = pd.read_csv(IN / "trif" / f"{tracker.lower()}_scores.csv", dtype={"sequence": str})
    assert len(t) == 2 and set(t.sequence) == {"01", "02"} and (t.dataset == "Fluo-N3DL-TRIF").all()
    assert np.allclose(t["OP_CLB(0)"], (t.LNK + t["BIO(0)"]) / 2, atol=1e-9, rtol=0)
    trif[tracker] = t.set_index("sequence")
reported = pd.read_csv(IN / "trif/trif_heldout_2026-09-28.csv")
for _, r in reported.iterrows():
    t = trif["BFS" if r.method == "bfs" else "HOCT"].loc[f"{int(r.sequence):02d}"]
    for c in [
        "OP_CLB(0)",
        "LNK",
        "BIO(0)",
        "TRA",
        "DET",
        "CT",
        "TF",
        "BC(0)",
        "tp_div(0)",
        "fp_div(0)",
        "fn_div(0)",
        "AOGM",
    ]:
        assert abs(t[c] - r[c]) < 1e-12, ("TRIF report mismatch", c)
trif_rows = []
for seq in ["01", "02"]:
    for m in METRICS + ["tp_div(0)", "fp_div(0)", "fn_div(0)", "AOGM"]:
        b, h = trif["BFS"].loc[seq, m], trif["HOCT"].loc[seq, m]
        trif_rows.append(
            dict(
                dataset="Fluo-N3DL-TRIF",
                sequence=seq,
                metric=LABEL.get(m, m),
                source_metric=m,
                BFS=b,
                HOCT=h,
                delta=b - h,
            )
        )
trif_table = pd.DataFrame(trif_rows)
trif_table.to_csv(OUT / "trif_heldout_scores.csv", index=False)
for seq in ["01", "02"]:
    for m in ["OP_CLB(0)", "LNK", "BIO(0)"]:
        assert trif["BFS"].loc[seq, m] > trif["HOCT"].loc[seq, m]

spec = pd.read_csv(IN / "resources/resource_spec.csv", keep_default_na=False)
res = []
for r in spec.itertuples():
    sel = json.loads(r.selector)
    v = monrun_or_timings(IN / r.snapshot, tuple(sel) if sel else None)
    res.append(
        dict(
            input=r.input,
            tracker=r.tracker,
            role=r.role,
            code=r.code,
            wall_s=v["seconds"],
            wall_min=v["seconds"] / 60,
            peak_ram_gb=v["peak_ram_gb"],
            peak_gpu_gb_whole_device=v["peak_gpu_gb"],
            gpu_idle_gb=v["gpu_idle_gb"],
            source=r.source,
            note=r.note,
        )
    )
resources = pd.DataFrame(res)
shown = resources[resources.role == "shown"]
assert sorted(map(tuple, shown[["input", "tracker"]].values)) == sorted((i, t) for i in RES_INPUTS for t in COLORS)
resources.to_csv(OUT / "resources.csv", index=False)

truth_all = json.loads((IN / "lattice/score_beadfilt.json").read_text())
run_truth_all = json.loads((IN / "lattice/run_lattice_score.json").read_text())
partial = json.loads((IN / "lattice/ctc_partial_metrics_compact.json").read_text())


def truth_counts(arm):
    t = pd.Series([v[0] for v in arm["truth"].values()]).value_counts()
    f = pd.Series([v[0] for v in arm["followup"].values()]).value_counts()
    return dict(
        real_found=int(t.get("FOUND", 0)),
        real_total=int(t.get("FOUND", 0) + t.get("MISSED", 0)),
        false_called=int(t.get("FALSE_DIV_PRESENT", 0)),
        false_total=int(t.get("FALSE_DIV_PRESENT", 0) + t.get("ok_absent", 0)),
        followup_ok=int(f.get("OK", 0)),
        followup_total=int(f.sum()),
        continuation_links=int(arm["summary"]["continuation_links"]),
        tracks=int(arm["summary"]["tracks"]),
        divisions=int(arm["summary"]["divisions"]),
        gate_violations=int(arm["summary"]["gate_violations"]),
    )


lat = {
    "HOCT": truth_counts(truth_all["hoct"]),
    "BFS": truth_counts(run_truth_all[info["lattice_arm"]]),
    "BFS dd9e9218": truth_counts(truth_all["merged"]),
}
for k in lat:
    assert (lat[k]["real_total"], lat[k]["false_total"], lat[k]["followup_total"]) == (52, 13, 17), k
p_h, p_b = partial["arms"]["hoct"], partial["arms"]["merged"]
assert p_h["gt_divisions"] == p_b["gt_divisions"] == 39 and p_h["Valid"] == p_b["Valid"] == 1
# The scored code's lattice run is scored by g_score against the dd9e9218 reference run ('merged') in the same file:
# identical truth and follow-up records (event -> track ids) mean the partial-CTC numbers of 'merged' carry over.
_me, _ref = run_truth_all[info["lattice_arm"]], run_truth_all["merged"]
same_as_partial_arm = bool(_me["truth"] == _ref["truth"] and _me["followup"] == _ref["followup"]
                           and {k: v for k, v in _me["summary"].items() if k != "gate_examples"}
                           == {k: v for k, v in _ref["summary"].items() if k != "gate_examples"})
for k in ["real_found", "false_called", "followup_ok"]:
    assert lat["BFS"][k] == lat["BFS dd9e9218"][k], k
lattice_table = pd.DataFrame(
    [
        dict(
            measure="Real divisions found",
            denominator=52,
            BFS=lat["BFS"]["real_found"],
            HOCT=lat["HOCT"]["real_found"],
            better="higher",
            source=f"bead-filtered curated truth; BFS arm {info['lattice_arm']}",
        ),
        dict(
            measure="Curated follow-up checks correct",
            denominator=17,
            BFS=lat["BFS"]["followup_ok"],
            HOCT=lat["HOCT"]["followup_ok"],
            better="higher",
            source=f"bead-filtered curated truth; BFS arm {info['lattice_arm']}",
        ),
        dict(
            measure="Division recall, partial CTC GT",
            denominator=39,
            BFS=p_b["tp_div(0)"],
            HOCT=p_h["tp_div(0)"],
            better="higher",
            source="ctc_partial_metrics_compact.json; BFS arm = dd9e9218 output (merged)",
        ),
        dict(
            measure="False divisions called",
            denominator=13,
            BFS=lat["BFS"]["false_called"],
            HOCT=lat["HOCT"]["false_called"],
            better="lower",
            source=f"bead-filtered curated truth; BFS arm {info['lattice_arm']}",
        ),
        dict(
            measure="Wrong GT edges EC, partial CTC GT",
            denominator=np.nan,
            BFS=p_b["AOGM_EC"],
            HOCT=p_h["AOGM_EC"],
            better="lower",
            source="ctc_partial_metrics_compact.json; BFS arm = dd9e9218 output (merged)",
        ),
        dict(
            measure="Missing GT edges EA, partial CTC GT",
            denominator=np.nan,
            BFS=p_b["AOGM_EA"],
            HOCT=p_h["AOGM_EA"],
            better="lower",
            source="ctc_partial_metrics_compact.json; BFS arm = dd9e9218 output (merged)",
        ),
    ]
)
lattice_table.to_csv(OUT / "lattice_truth.csv", index=False)

# ---------------------------------------------------------------------------------------------------------------
# 4. What moved against the 28 September package
# ---------------------------------------------------------------------------------------------------------------
PV = IN / "previous_2026-09-28"
old_pairs = pd.read_csv(PV / "ctc_paired_scores.csv", dtype={"sequence": str})
old_summary = pd.read_csv(PV / "ctc_metric_summary.csv")
changes = []
for _, new in d.iterrows():
    o = old_pairs[(old_pairs.dataset == new.dataset) & (old_pairs.sequence == new.sequence)].iloc[0]
    for m in METRICS:
        for s in COLORS:
            a, b = o[f"{m}_{s}"], new[f"{m}_{s}"]
            if pd.isna(a) and pd.isna(b):
                continue
            if pd.isna(a) != pd.isna(b) or abs(fmt4(b) - a) > 5e-5:
                changes.append(
                    dict(
                        table="per-sequence score",
                        group=new.dim,
                        dataset=new.dataset,
                        sequence=new.sequence,
                        tracker=s,
                        metric=LABEL.get(m, m),
                        old=a,
                        new=fmt4(b) if pd.notna(b) else np.nan,
                        delta=fmt4(b) - a if pd.notna(a) and pd.notna(b) else np.nan,
                        cause="BFS code change" if s == "BFS" else "HOCT result changed",
                    )
                )
    if o.CLB_winner != new.CLB_winner:
        changes.append(
            dict(
                table="per-sequence CLB winner",
                group=new.dim,
                dataset=new.dataset,
                sequence=new.sequence,
                tracker="",
                metric="CLB winner",
                old=o.CLB_winner,
                new=new.CLB_winner,
                delta=np.nan,
                cause="BFS code change",
            )
        )
# The same summary computed from four-decimal new scores separates a rounding-only shift from a code change.
d4 = d.copy()
for m in METRICS:
    for s in COLORS:
        d4[f"{m}_{s}"] = d4[f"{m}_{s}"].map(lambda v: fmt4(v) if pd.notna(v) else np.nan)
summary4 = summarize(d4)
for _, r in summary.iterrows():
    o = old_summary[(old_summary.group == r.group) & (old_summary.metric == r.metric)].iloc[0]
    r4 = summary4[(summary4.group == r.group) & (summary4.metric == r.metric)].iloc[0]
    for col in ["BFS_mean", "HOCT_mean", "delta_mean", "BFS_wins", "ties", "HOCT_wins", "BFS_at_least_HOCT"]:
        is_mean = "mean" in col
        new_v, old_v = (fmt4(r[col]), fmt4(o[col])) if is_mean else (int(r[col]), int(o[col]))
        if new_v != old_v:
            rounding_only = (fmt4(r4[col]) if is_mean else int(r4[col])) == old_v
            changes.append(
                dict(
                    table="metric summary",
                    group=r.group,
                    dataset="",
                    sequence="",
                    tracker="",
                    metric=f"{r.metric} {col}",
                    old=old_v,
                    new=new_v,
                    delta=round(new_v - old_v, 4) if is_mean else new_v - old_v,
                    cause="precision only (full-precision scores replace the four-decimal export)"
                    if rounding_only
                    else "BFS code change",
                )
            )
old_scaling = pd.read_csv(PV / "earlier_scaling.csv")
for tracker in COLORS:
    o = old_scaling[(old_scaling.series == tracker) & (old_scaling.x == 9)].iloc[0]
    n = shown[(shown.input == "CE ×9") & (shown.tracker == tracker)].iloc[0]
    for oc, nc, lab in [("seconds", "wall_s", "wall s"), ("peak_ram_gb", "peak_ram_gb", "peak RAM GB")]:
        if abs(o[oc] - n[nc]) > 1e-9:
            changes.append(
                dict(
                    table="resources (old E/F scaling replaced)",
                    group="CE ×9",
                    dataset="Fluo-N3DH-CE-x9",
                    sequence="01",
                    tracker=tracker,
                    metric=lab,
                    old=o[oc],
                    new=n[nc],
                    delta=n[nc] - o[oc],
                    cause="different BFS version (16917fae -> perf branch) and harness; not a like-for-like test",
                )
            )
# The published comparison's local columns: dataset means (and the overall means) of the same scores.
for metric, col in [("clb", "OP_CLB(0)"), ("lnk", "LNK"), ("bio", "BIO(0)")]:
    old_m = pd.read_csv(PV / f"combined_dataset_{metric}.csv")
    for _, o in old_m.iterrows():
        for s in COLORS:
            if o.Dataset == "Fluo-N3DL-TRIF":
                new_v, cause = trif[s][col].mean(), "added: held-out TRIF row (outside the 38-sequence means)"
            else:
                new_v, cause = d[d.dataset == o.Dataset][f"{col}_{s}"].mean(), "BFS code change" if s == "BFS" else "HOCT result changed"
            old_v = o[f"Local: {s}"]
            if pd.isna(old_v) != pd.isna(new_v) or (pd.notna(old_v) and abs(fmt4(new_v) - fmt4(old_v)) > 5e-5):
                rounding_only = s == "HOCT" or (pd.notna(old_v) and abs(fmt4(d4[d4.dataset == o.Dataset][f"{col}_{s}"].mean()) - fmt4(old_v)) <= 5e-5)
                changes.append(dict(table=f"published_comparison/combined_dataset_{metric}.csv", group="", dataset=o.Dataset, sequence="01+02",
                                    tracker=s, metric=f"Local {metric.upper()} (dataset mean)", old=old_v, new=fmt4(new_v),
                                    delta=round(fmt4(new_v) - fmt4(old_v), 4) if pd.notna(old_v) else np.nan,
                                    cause=cause if pd.isna(old_v) or not rounding_only or o.Dataset == "Fluo-N3DL-TRIF"
                                    else "precision only (full-precision scores replace the four-decimal export)"))
old_ov = pd.read_csv(PV / "combined_overall_comparison.csv").set_index("Method")
for metric, col in [("CLB", "OP_CLB(0)"), ("LNK", "LNK"), ("BIO", "BIO(0)")]:
    for s in COLORS:
        old_v, new_v = old_ov.loc[s, f"Local {metric}"], d[f"{col}_{s}"].mean()
        if abs(fmt4(new_v) - fmt4(old_v)) > 5e-5:
            changes.append(dict(table="published_comparison/combined_overall_comparison.csv", group="All", dataset="", sequence="",
                                tracker=s, metric=f"Local {metric} (38-sequence mean)", old=fmt4(old_v), new=fmt4(new_v),
                                delta=round(fmt4(new_v) - fmt4(old_v), 4), cause="BFS code change" if s == "BFS" else "precision only"))
changes = pd.DataFrame(changes)
changes["delta"] = [round(v, 4) if isinstance(v, float) and pd.notna(v) else v for v in changes.delta]

# ---------------------------------------------------------------------------------------------------------------
# 5. Published hidden-test comparators (unchanged numbers)
# ---------------------------------------------------------------------------------------------------------------
public_all = pd.read_csv(IN / "published_ctc_all_dataset_scores_2025-01-31.csv")
paper = pd.read_csv(IN / "published_hoct_dataset_scores_2026-07-13.csv")
public = public_all[public_all.method.isin(["Trackastra", "ByoTrack"]) & public_all.CLB.notna()].copy()
assert len(public) == 32 and public.ranked.all()
lookup = public_all[["dataset", "abbreviation", "dimension"]].drop_duplicates()
paper = paper.merge(
    lookup, left_on="dataset_paper_abbreviation", right_on="abbreviation", validate="one_to_one", how="left"
)
assert len(paper) == 16 and paper.dataset.notna().all()
published = pd.concat([public, paper], ignore_index=True)
assert len(published) == 48 and not published.duplicated(["dataset", "method"]).any()
assert published.groupby("dataset").method.nunique().eq(3).all()
assert published.groupby("dimension").dataset.nunique().to_dict() == {"2D": 9, "3D": 7}
assert set(published.dataset) == HOCT_TRAINING
published["evidence_scope"] = "Published hidden-test dataset means; not the local CTC training sequences"
published[["dataset", "dimension", "method", "CLB", "LNK", "BIO", "source", "source_date", "evidence_scope"]].to_csv(
    OUT / "published_panel_scores.csv", index=False
)

# ---------------------------------------------------------------------------------------------------------------
# 6. Main figure
# ---------------------------------------------------------------------------------------------------------------
use_crm_style(strict=True)
plt.rcParams.update(
    {
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1,
        "lines.markeredgewidth": 0.6,
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
checks = {}


def save(fig, stem):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height
    texts = list(fig.texts)
    for ax in fig.axes:
        texts += [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels(), *ax.texts]
    for text in texts:
        if text.get_text() and text.get_visible():
            bb = text.get_window_extent(renderer)
            assert bb.x0 >= 0 and bb.y0 >= 0 and bb.x1 <= fw and bb.y1 <= fh, f"clipped: {text.get_text()!r}"
    fig.savefig(OUT / (stem + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / (stem + ".png"), dpi=240)
    checks[stem] = require_pdf_spec(OUT / (stem + ".pdf"))
    plt.close(fig)


def status_tag(fig, x, y):
    fg, bg, edge = STATUS_STYLE[STATUS]
    fig.text(
        x,
        y,
        STATUS,
        ha="right",
        va="top",
        fontsize=9,
        weight="bold",
        color=fg,
        bbox=dict(boxstyle="round,pad=0.3", fc=bg, ec=edge, lw=0.6),
    )


def dumbbell(ax, y, b, h):
    ax.plot([b, h], [y, y], color="#a9adb0", lw=0.6, zorder=1)
    ax.plot(b, y, "o", color=COLORS["BFS"], ms=3.5, zorder=3)
    ax.plot(h, y, "s", mfc="none", mec=COLORS["HOCT"], ms=4, zorder=4)


H_MM = 279
fig = plt.figure(figsize=(174 / 25.4, H_MM / 25.4), facecolor="white")


def fy(mm):
    return 1 - mm / H_MM


def axis(x0, w, top_mm, h_mm, letter, title, pad=5, letter_x=None):
    ax = fig.add_axes([x0, fy(top_mm + h_mm), w, h_mm / H_MM])
    if letter:
        fig.text(letter_x or (0.035 if x0 < 0.5 else 0.533), fy(top_mm - 1.3), letter, fontsize=10, weight="bold", va="bottom")
    ax.set_title(title, loc="left", pad=pad)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    return ax


L, R = (0.14, 0.345), (0.635, 0.34)
fig.text(0.035, fy(4), "CTC tracking: local benchmark, held-out data, resources and published results", fontsize=9, weight="bold", va="top")
status_tag(fig, 0.98, fy(3.6))
fig.text(0.035, fy(9.4), "Local: 38 CTC training sequences, used for BFS development. Published: separate hidden-test movies.", fontsize=7, va="top")
fig.text(0.035, fy(13), "BFS: learned division veto evaluated leave-one-dataset-out. Both trackers link the same detections.", fontsize=7, va="top")
legend = [
    Line2D([], [], marker="o", color=COLORS["BFS"], lw=0, markersize=4, label="BFS"),
    Line2D([], [], marker="s", color=COLORS["HOCT"], markerfacecolor="none", lw=0, markersize=4, label="HOCT"),
    Line2D([], [], marker="D", color=PUBLISHED_COLORS["Trackastra"], lw=0, markersize=4, label="Trackastra"),
    Line2D([], [], marker="^", color=PUBLISHED_COLORS["ByoTrack"], lw=0, markersize=4, label="ByoTrack"),
    Patch(facecolor=UNSEEN_SHADE, edgecolor="none", label="not in HOCT training"),
    Patch(facecolor="none", edgecolor="none", label="† = HOCT training dataset"),
]
fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(0.99, fy(16.2)), frameon=False, ncol=6,
           handlelength=1.2, columnspacing=1.0, handletextpad=0.4)

# A/B: local CLB per sequence --------------------------------------------------------------------------------
sequence_labels, sequence_axes = [], []
ROW1, ROW1_H = 27, 55
for dim, (x0, w), letter in [("3D", L, "A"), ("2D", R, "B")]:
    ax = axis(x0, w, ROW1, ROW1_H, letter, f"{dim}: local CTC training sequences")
    ticks, labels = [], []
    for ds in ORDERS[dim]:
        for _, r in d[d.dataset == ds].sort_values("sequence").iterrows():
            y = len(ticks)
            label = f"{short[ds]}-{int(r['sequence'])}" + ("†" if ds in HOCT_TRAINING else "")
            ticks.append(y)
            labels.append(label)
            if ds not in HOCT_TRAINING:
                ax.axhspan(y - 0.5, y + 0.5, facecolor=UNSEEN_SHADE, edgecolor="none", lw=0, zorder=0)
            b, h = r["OP_CLB(0)_BFS"], r["OP_CLB(0)_HOCT"]
            sequence_labels.append({"panel": letter, "dataset": ds, "sequence": r["sequence"], "label": label, "y": y,
                                    "hoct_training_dataset": ds in HOCT_TRAINING, "BFS_CLB": b, "HOCT_CLB": h,
                                    "CLB_winner": r["CLB_winner"]})
            dumbbell(ax, y, b, h)
    ax.set_yticks(ticks, labels)
    ax.set_ylim(len(ticks) - 0.5, -0.5)
    ax.set_xlim(0.5, 1.012)
    ax.set_xticks(np.arange(0.5, 1.01, 0.1))
    ax.grid(axis="x", color="#e1e4e5")
    ax.set_xlabel("CLB score (higher is better)")
    sequence_axes.append((letter, ax))
    r = summary[(summary.group == dim) & (summary.metric == "CLB")].iloc[0]
    fig.text(x0, fy(ROW1 + ROW1_H + 10.8), f"BFS {r.BFS_wins} wins  ·  {r.ties} ties  ·  HOCT {r.HOCT_wins} {'win' if r.HOCT_wins == 1 else 'wins'}",
             fontsize=7, va="top")
    fig.text(x0, fy(ROW1 + ROW1_H + 14.4), f"Mean CLB: BFS {r.BFS_mean:.4f}; HOCT {r.HOCT_mean:.4f}", fontsize=7, va="top")

# A/B lower: published hidden-test means ---------------------------------------------------------------------
published_labels = []
ROW2, ROW2_H = 107, 25
for dim, (x0, w), letter in [("3D", L, "A"), ("2D", R, "B")]:
    ax = fig.add_axes([x0, fy(ROW2 + ROW2_H), w, ROW2_H / H_MM])
    ax.set_title(f"{dim}: published hidden-test means", loc="left", pad=5)
    ax.set_facecolor("#f2f6f7")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    order = [ds for ds in ORDERS[dim] if ds in set(published.dataset)]
    for y, ds in enumerate(order):
        for method, marker, offset in [("HOCT", "s", 0), ("Trackastra", "D", -0.20), ("ByoTrack", "^", 0.20)]:
            r = published[(published.dataset == ds) & (published.method == method)].iloc[0]
            ax.plot(r.CLB, y + offset, marker, ms=3.2, color=PUBLISHED_COLORS[method],
                    mfc="none" if method == "HOCT" else PUBLISHED_COLORS[method], linestyle="none")
            published_labels.append(dict(panel=letter, dataset=ds, label=short[ds] + "†", method=method, CLB=r.CLB,
                                         y=y + offset, source_date=r.source_date, evidence_scope=r.evidence_scope))
    ax.set_yticks(range(len(order)), [short[ds] + "†" for ds in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0.5, 1.012)
    ax.set_xticks(np.arange(0.5, 1.01, 0.1))
    ax.grid(axis="x", color="#d8e0e3")
    ax.set_xlabel("Published CLB (higher is better)")
    sequence_axes.append((f"{letter} published", ax))
pd.DataFrame(published_labels).to_csv(OUT / "panel_published_labels.csv", index=False)
assert len(published_labels) == 48
pcheck = pd.DataFrame(published_labels).merge(published[["dataset", "method", "CLB"]], on=["dataset", "method"], how="outer",
                                              validate="one_to_one", suffixes=("_plot", "_source"), indicator=True)
assert pcheck["_merge"].eq("both").all() and np.allclose(pcheck.CLB_plot, pcheck.CLB_source, rtol=0, atol=1e-12)
fig.text(0.035, fy(ROW2 + ROW2_H + 10.3),
         "Shaded: published hidden-test means (Trackastra, ByoTrack: CTC Jan 2025; HOCT: July 2026 preprint). Different movies",
         fontsize=7, va="top")
fig.text(0.035, fy(ROW2 + ROW2_H + 13.9),
         "from the local rows: not the same benchmark, never pooled. No BFS hidden-test score exists.", fontsize=7, va="top")

label_rows = pd.DataFrame(sequence_labels)
assert len(label_rows) == len(d) and not label_rows.duplicated(KEY).any()
lc = label_rows.merge(d[KEY + ["dim", "OP_CLB(0)_BFS", "OP_CLB(0)_HOCT", "CLB_winner"]], on=KEY, validate="one_to_one",
                      how="outer", indicator=True, suffixes=("", "_data"))
assert lc["_merge"].eq("both").all()
assert (lc.BFS_CLB == lc["OP_CLB(0)_BFS"]).all() and (lc.HOCT_CLB == lc["OP_CLB(0)_HOCT"]).all()
assert ((lc.panel == "A") == (lc.dim == "3D")).all() and (lc.CLB_winner == lc.CLB_winner_data).all()
label_rows.to_csv(OUT / "panel_sequence_labels.csv", index=False)

# C: tracking components as grouped bars -----------------------------------------------------------------------
BW = 0.4


def bar_pair(ax, x, b, h):
    """BFS solid blue and HOCT outlined orange bars at x, each labelled with its value."""
    ax.bar(x - BW / 2, b, BW, color=COLORS["BFS"], edgecolor="none", lw=0, zorder=2)
    ax.bar(x + BW / 2, h, BW, facecolor="white", edgecolor=COLORS["HOCT"], lw=0.6, zorder=2)
    for off, v, color in [(-BW / 2, b, "white"), (BW / 2, h, COLORS["HOCT"])]:
        ax.text(x + off, v - 0.03, f"{v:.3f}", rotation=90, ha="center", va="top", fontsize=7, zorder=3, color=color)



ROW3, ROW3_H = 155, 22
ax = axis(0.085, 0.395, ROW3, ROW3_H, "C", "Tracking components: sequence means", letter_x=0.035)
xt, xl, comp_rows = [], [], []
for dim, base in [("3D", 0), ("2D", 4.5)]:
    g = d[d.dim == dim]
    for i, m in enumerate(["LNK", "CT", "TF", "BC(0)"]):
        x = g[[m + "_BFS", m + "_HOCT"]].dropna()
        bar_pair(ax, base + i, x[f"{m}_BFS"].mean(), x[f"{m}_HOCT"].mean())
        for series in COLORS:
            comp_rows.append(dict(dim=dim, metric=m, tracker=series, n=len(x), mean=x[f"{m}_{series}"].mean()))
        xt.append(base + i)
        xl.append(f"{m}\nn={len(x)}")
    ax.text(base + 1.5, 1.07, f"{dim} sequences", ha="center", va="bottom", fontsize=7)
ax.axvline(3.75, color="#c8cdd0", lw=0.5)
ax.set_xticks(xt, xl)
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.6, 8.1)
ax.set_ylim(0, 1.17)
ax.set_yticks(np.arange(0, 1.01, 0.5))
ax.yaxis.set_minor_locator(MultipleLocator(0.25))
ax.grid(axis="y", which="both", color="#e1e4e5")
ax.set_ylabel("Mean score")
pd.DataFrame(comp_rows).to_csv(OUT / "panel_component_values.csv", index=False)

# D: held-out TRIF --------------------------------------------------------------------------------------------
ax = axis(0.59, 0.385, ROW3, ROW3_H, "D", "Held-out TRIF: CTC training seq 01, 02", letter_x=0.533)
ax.set_facecolor(UNSEEN_SHADE)
xt, xl, trif_plot = [], [], []
for seq, base in [("01", 0), ("02", 3.5)]:
    for i, m in enumerate(["OP_CLB(0)", "LNK", "BIO(0)"]):
        bar_pair(ax, base + i, trif["BFS"].loc[seq, m], trif["HOCT"].loc[seq, m])
        for series in COLORS:
            trif_plot.append(dict(sequence=seq, metric=LABEL.get(m, m), source_metric=m, tracker=series, value=trif[series].loc[seq, m]))
        xt.append(base + i)
        xl.append(LABEL.get(m, m))
    ax.text(base + 1, 1.07, f"Seq {seq}", ha="center", va="bottom", fontsize=7)
ax.axvline(2.75, color="#d9ccaa", lw=0.5)
ax.set_xticks(xt, xl)
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.6, 6.1)
ax.set_ylim(0, 1.17)
ax.set_yticks(np.arange(0, 1.01, 0.5))
ax.yaxis.set_minor_locator(MultipleLocator(0.25))
ax.grid(axis="y", which="both", color="#e3d6b3")
ax.set_ylabel("Score")
pd.DataFrame(trif_plot).to_csv(OUT / "panel_trif_values.csv", index=False)

# E: lattice truth as explicit k/N counts ---------------------------------------------------------------------
ROW4 = 191
fig.text(0.035, fy(ROW4 - 1.3), "E", fontsize=10, weight="bold", va="bottom")
fig.text(0.085, fy(ROW4 - 1.1), "Lattice AICS61: curated truth, counts", fontsize=8, weight="bold", va="bottom")
E_ROWS = [
    ("Confirmed real divisions found (higher is better)", "real_found", 52),
    ("Curated identity checks passed (higher is better)", "followup_ok", 17),
    ("Known false divisions still called (LOWER is better)", "false_called", 13),
    ("Division recall, CTC partial GT (higher is better)¹", "recall", 39),
]
lat_counts = {"real_found": (lat["BFS"]["real_found"], lat["HOCT"]["real_found"]),
              "followup_ok": (lat["BFS"]["followup_ok"], lat["HOCT"]["followup_ok"]),
              "false_called": (lat["BFS"]["false_called"], lat["HOCT"]["false_called"]),
              "recall": (p_b["tp_div(0)"], p_h["tp_div(0)"])}
lattice_plot = []
for k, (heading, key, n) in enumerate(E_ROWS):
    top = ROW4 + 2 + k * 10.6
    fig.text(0.085, fy(top + 3.0), heading, fontsize=7, va="bottom", weight="bold" if key == "false_called" else "normal")
    ax = fig.add_axes([0.14, fy(top + 3.4 + 6.2), 0.25, 6.2 / H_MM])
    for y, (series, count) in enumerate(zip(COLORS, lat_counts[key])):
        ax.barh(y, n, 0.72, color="#e6e9eb", edgecolor="none", lw=0, zorder=1)
        if series == "BFS":
            ax.barh(y, count, 0.72, color=COLORS["BFS"], edgecolor="none", lw=0, zorder=2)
        elif count:
            ax.barh(y, count, 0.72, facecolor="white", edgecolor=COLORS["HOCT"], lw=0.6, zorder=2)
        ax.text(n * 1.03, y, f"{count}/{n}", ha="left", va="center", fontsize=7, color=COLORS[series])
        lattice_plot.append(dict(measure=heading, tracker=series, k=count, N=n))
    ax.set_xlim(0, n * 1.3)
    ax.set_ylim(1.5, -0.5)
    ax.set_yticks([0, 1], list(COLORS))
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
pd.DataFrame(lattice_plot).to_csv(OUT / "panel_lattice_values.csv", index=False)
e_notes = ["Curator's napari review; HOCT output bead-filtered. Identity checks:",
           "continuity, relabel and 'not a division' checks. False divisions: 13",
           "confirmed non-divisions (beads, prophase fragments, debris, merges).",
           "¹ N = 39: divisions whose mother and both daughters could be marked."]
for i, line in enumerate(e_notes):
    fig.text(0.035, fy(ROW4 + 44.6 + 3.3 * i), line, fontsize=7, va="top")

# F-H: resources, ratios in a fixed column right of the axes -------------------------------------------------------
res_plot = []
RX, RW = 0.635, 0.265
for k, (letter, title, col, scale, xmax, step) in enumerate([
        ("F", "Wall time (min)", "wall_s", 60, 180, 30),
        ("G", "Peak host RAM (GB)", "peak_ram_gb", 1, 60, 10),
        ("H", "Peak GPU, whole device (GB)", "peak_gpu_gb_whole_device", 1, 50, 10)]):
    top = ROW4 + 1.5 + k * 20.6
    ax = axis(RX, RW, top, 11, letter, title, pad=3)
    for y, inp in enumerate(RES_INPUTS):
        b = shown[(shown.input == inp) & (shown.tracker == "BFS")].iloc[0][col]
        h = shown[(shown.input == inp) & (shown.tracker == "HOCT")].iloc[0][col]
        assert max(b, h) / scale < xmax
        dumbbell(ax, y, b / scale, h / scale)
        star = "*" if (inp, col) == ("CE ×9", "peak_gpu_gb_whole_device") else ""
        ax.text(1.03, y, f"×{h / b:.1f}{star}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7, color="#3d4448")
        res_plot.append(dict(panel=letter, input=inp, measure=col, BFS=b, HOCT=h, ratio=h / b))
    if k == 0:
        ax.text(1.03, 1.12, "HOCT÷BFS", transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color="#3d4448")
    ax.set_yticks(range(len(RES_INPUTS)), [i.replace("TRIF-", "TRIF 0") for i in RES_INPUTS])
    ax.set_ylim(len(RES_INPUTS) - 0.5, -0.5)
    ax.set_xlim(0, xmax)
    ax.set_xticks(np.arange(0, xmax + 0.1, step))
    ax.grid(axis="x", color="#e1e4e5")
    sequence_axes.append((letter, ax))
res_plot = pd.DataFrame(res_plot)
res_plot.to_csv(OUT / "panel_resource_values.csv", index=False)

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
label_readability = []
for letter, ax in sequence_axes:
    boxes = [t.get_window_extent(renderer) for t in ax.get_yticklabels()]
    assert all(b.x0 >= 0 and b.x1 <= fig.bbox.width for b in boxes), letter
    ordered = sorted(boxes, key=lambda b: b.y0)
    gaps = [right.y0 - left.y1 for left, right in zip(ordered, ordered[1:])]
    assert min(gaps) > 0, (letter, gaps)
    label_readability.append({"panel": letter, "labels": len(boxes), "minimum_vertical_gap_pt": min(gaps) * 72 / fig.dpi})

foot = [
    "† HOCT training dataset (HOCT paper App. A: sequence 01 train, 02 validation). "
    + ("Every HOCT CLB win in A/B is on one." if HOCT_WINS_ON_TRAINING else "Not every HOCT CLB win in A/B is on one."),
    "D: both sequences have GT; they are not the hidden-test movies. Exact compacted CTC scoring. BFS was never tuned on",
    "TRIF and HOCT never trained on it. F–H: single runs. H: * HOCT held the whole card on CE ×9 (torch allocated 4.6 GB).",
]
for i, line in enumerate(foot):
    fig.text(0.035, fy(251.5 + 3.5 * i), line, fontsize=7, va="top")
fig.patches.append(matplotlib.patches.FancyBboxPatch(
    (0.03, fy(278.8)), 0.94, 13.6 / H_MM, boxstyle="round,pad=0,rounding_size=0.004", transform=fig.transFigure,
    facecolor="#f2f4f5", edgecolor="none", lw=0, zorder=0))
fig.text(0.035, fy(265.8), "Metrics, all higher is better (definitions and weights: METRICS.md)", fontsize=7, weight="bold", va="top")
glossary_lines = [("CLB = (LNK + BIO)/2, the CTC linking score.", "LNK = 1 − AOGM_A/AOGM_0, link errors only."),
                  ("BIO = mean of CT, TF, BC(i), CCA (defined ones).", "CT = 2·complete GT tracks / (GT + result tracks)."),
                  ("TF = mean longest correctly followed GT fraction.", "BC(0) = F1 of divisions at the exact frame.")]
for i, (left, right) in enumerate(glossary_lines):
    fig.text(0.035, fy(269.2 + 3.4 * i), left, fontsize=7, va="top")
    fig.text(0.52, fy(269.2 + 3.4 * i), right, fontsize=7, va="top")
save(fig, f"tracking_benchmark_{DATE}")

# ---------------------------------------------------------------------------------------------------------------
# 7. All-metrics companion
# ---------------------------------------------------------------------------------------------------------------
H2 = 279
fig = plt.figure(figsize=(174 / 25.4, H2 / 25.4), facecolor="white")


def fy2(mm):
    return 1 - mm / H2


fig.text(0.04, fy2(7), "CTC tracking: all nine metrics", fontsize=9, weight="bold", va="top")
status_tag(fig, 0.96, fy2(6.4))
fig.text(0.04, fy2(12), f"{DATE} · BFS vs HOCT · means over paired sequences with defined scores",
         fontsize=7, va="top")


WIN_TINT = {"BFS": "#d9e8f4", "HOCT": "#f8e1d4", "tie": "#eceff1"}


def winner4(b, h):
    if pd.isna(b) or pd.isna(h):
        return None
    diff = fmt4(b) - fmt4(h)
    return "BFS" if diff > 5e-5 else "HOCT" if diff < -5e-5 else "tie"


def mark_winners(table, row, cols, win):
    """Bold + tint on the winning cell of a BFS/HOCT column pair; grey on both for a tie; nothing when undefined."""
    if win is None:
        return
    for name, col in zip(COLORS, cols):
        if win == "tie":
            table[row, col].set_facecolor(WIN_TINT["tie"])
        elif win == name:
            table[row, col].set_facecolor(WIN_TINT[name])
            table[row, col].get_text().set_weight("bold")


def styled_table(ax, rows, labels, widths, align="center"):
    table = ax.table(cellText=rows, colLabels=labels, colWidths=widths, cellLoc=align, bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0.5)
        cell.set_edgecolor("#d7dde0")
        if row == 0:
            cell.set_facecolor("#eef2f4")
            cell.get_text().set_weight("bold")
        if labels[col].startswith("BFS") and "−" not in labels[col]:
            cell.get_text().set_color(COLORS["BFS"])
        elif labels[col].startswith("HOCT"):
            cell.get_text().set_color(COLORS["HOCT"])
    return table


TABLE_H = 34
for group, top, letter in [("All", 17, "A"), ("3D", 58, "B"), ("2D", 99, "C")]:
    g = summary[summary.group == group]
    fig.text(0.04, fy2(top), f"{letter}   {group} CTC training sequences", fontsize=9, weight="bold", va="top")
    ax = fig.add_axes([0.04, fy2(top + 5 + TABLE_H), 0.92, TABLE_H / H2])
    ax.axis("off")
    rows = [[r.metric, str(r.n), f"{r.BFS_mean:.4f}", f"{r.HOCT_mean:.4f}", f"{r.delta_mean:+.4f}",
             f"{r.BFS_wins} / {r.ties} / {r.HOCT_wins}"] for r in g.itertuples()]
    tbl = styled_table(ax, rows, ["Metric", "Paired n", "BFS", "HOCT", "BFS − HOCT", "Wins / ties / losses"], [0.12, 0.12, 0.15, 0.15, 0.18, 0.28])
    for i, r in enumerate(g.itertuples(), 1):
        mark_winners(tbl, i, (2, 3), winner4(r.BFS_mean, r.HOCT_mean))
fig.text(0.04, fy2(140), "D   Held-out Fluo-N3DL-TRIF: CTC training sequences 01 and 02", fontsize=9, weight="bold", va="top")
fig.text(0.04, fy2(144.8), "Ground truth exists for both; these are not the hidden-test movies. BFS was never tuned on TRIF and HOCT never trained on it.",
         fontsize=7, va="top")
ax = fig.add_axes([0.04, fy2(149 + TABLE_H), 0.92, TABLE_H / H2])
ax.axis("off")
rows = []
for m in METRICS:
    row = [LABEL.get(m, m)]
    for seq in ["01", "02"]:
        b, h = trif["BFS"].loc[seq, m], trif["HOCT"].loc[seq, m]
        row += ["—" if pd.isna(b) else f"{b:.4f}", "—" if pd.isna(h) else f"{h:.4f}", "—" if pd.isna(b) else f"{b - h:+.4f}"]
    rows.append(row)
tbl = styled_table(ax, rows, ["Metric", "BFS seq 01", "HOCT seq 01", "Δ seq 01", "BFS seq 02", "HOCT seq 02", "Δ seq 02"],
                   [0.12, 0.14, 0.14, 0.16, 0.14, 0.14, 0.16])
for i, m in enumerate(METRICS, 1):
    for seq, cols in [("01", (1, 2)), ("02", (4, 5))]:
        mark_winners(tbl, i, cols, winner4(trif["BFS"].loc[seq, m], trif["HOCT"].loc[seq, m]))
fig.text(0.04, fy2(188), "E   Metric definitions (py-ctcmetrics 1.3.3; all scores higher is better)", fontsize=9, weight="bold", va="top")
GLOSSARY = [
    ("CLB", "Cell Linking Benchmark score, 0.5·LNK + 0.5·BIO: the CTC ranking metric for linking"),
    ("LNK", "Linking accuracy, 1 − AOGM_A/AOGM_0: link errors only (ED ×1, EA ×1.5, EC ×1); AOGM_0 = 1.5 × GT links"),
    ("BIO", "Biological score: mean of CT, TF, BC(i) and CCA, skipping any that are undefined"),
    ("CT", "Complete tracks, 2·T_rc/(T_gt + T_res): GT tracks reconstructed correctly from start to end"),
    ("TF", "Track fractions: longest continuously correct fraction of each GT track, averaged over GT tracks"),
    ("BC(i)", "Branching correctness: F1 of detected divisions matched within i frames; BC(0) needs the exact frame"),
    ("CCA", "Cell cycle accuracy: 1 − max gap between cumulative cycle-length distributions; undefined without GT cycles"),
    ("TRA", "Tracking accuracy, 1 − AOGM/AOGM_0: detection and link errors (NS ×5, FN ×10, FP ×1, ED ×1, EA ×1.5, EC ×1)"),
    ("DET", "Detection accuracy: detection-only TRA; equal for BFS and HOCT because both link the same detections"),
    ("AOGM", "Weighted count of edits turning the result lineage graph into the GT graph (Matula 2015); lower is better"),
]
ax = fig.add_axes([0.04, fy2(193 + 42), 0.92, 42 / H2])
ax.axis("off")
t = styled_table(ax, [[a, b] for a, b in GLOSSARY], ["Metric", "Definition"], [0.1, 0.9])
for (row, col), cell in t.get_celld().items():
    if col == 1 and row > 0:
        cell.get_text().set_ha("left")
        cell.PAD = 0.01
companion_notes = [
    "A–D: bold with a blue (BFS) or orange (HOCT) tint marks the higher value in each row at the displayed four decimals; grey marks",
    "a tie at that precision; undefined cells (—) are unmarked. Wins, ties and losses use the same rule. Undefined pairs are left out of means.",
    "CCA is “—” for TRIF: py-ctcmetrics returns no CCA when the ground truth has no complete cell cycle (a track that is born by a",
    "division and divides again). That depends on the ground truth only, so it is undefined for both trackers.",
    "A–C are development data (the BFS fixes were designed on them). D was scored with an exact compacted CTC evaluation, validated",
    "identical to full scoring on CE, HeLa and DRO. Sources: Ulman et al., Nat. Methods 2017 (CT, TF, BC, CCA); Matula et al.,",
    "PLoS ONE 2015 (AOGM, TRA, DET, LNK); celltrackingchallenge.net (CLB).",
]
for i, line in enumerate(companion_notes):
    fig.text(0.04, fy2(238.5 + 3.6 * i), line, fontsize=7, va="top")
save(fig, f"ctc_all_metrics_{DATE}")

# ---------------------------------------------------------------------------------------------------------------
# 8. Published comparison (local inputs refreshed; published numbers unchanged)
# ---------------------------------------------------------------------------------------------------------------
PC = OUT / "published_comparison"
PCI = PC / "inputs"
PCI.mkdir(parents=True, exist_ok=True)
shutil.copy2(OUT / "ctc_metric_summary.csv", PCI / "local_ctc_metric_summary.csv")
shutil.copy2(OUT / "ctc_paired_scores.csv", PCI / "local_ctc_paired_scores.csv")
shutil.copy2(OUT / "trif_heldout_scores.csv", PCI / "local_trif_heldout_scores.csv")
(PCI / "local_run_info.json").write_text(
    json.dumps(
        dict(
            status=STATUS,
            label=info["label"],
            commit=info["commit"],
            run=info["run"],
            date=DATE,
            hoct_training=sorted(HOCT_TRAINING),
        ),
        indent=2,
    )
    + "\n"
)
published_result = None
if not args.skip_published:
    proc = subprocess.run([sys.executable, "-B", "build_published_comparison.py"], cwd=PC, capture_output=True, text=True)
    if proc.returncode:
        sys.exit(f"published comparison failed:\n{proc.stdout}\n{proc.stderr}")
    published_result = json.loads((PC / "validation.json").read_text())

# ---------------------------------------------------------------------------------------------------------------
# 9. Validation: re-read every output number against the source files
# ---------------------------------------------------------------------------------------------------------------
live = Path(info["bfs_dir"]).exists()
src_bfs = load_scores(f"{info['bfs_dir']}/scores*.csv", "bfs") if live else bfs
src_hoct = load_hoct()
nchk = {}


def check_equal(name, a, b, atol=0.0):
    if not (pd.isna(a) and pd.isna(b)):
        assert not (pd.isna(a) or pd.isna(b)) and abs(float(a) - float(b)) <= atol, (name, a, b)
    nchk[name] = nchk.get(name, 0) + 1


def src_row(frame, ds, seq):
    x = frame[(frame.dataset == ds) & (frame.sequence == seq)]
    assert len(x) == 1, (ds, seq)
    return x.iloc[0]


for _, r in pd.read_csv(OUT / "ctc_paired_scores.csv", dtype={"sequence": str}).iterrows():
    sb, sh = src_row(src_bfs, r.dataset, r.sequence), src_row(src_hoct, r.dataset, r.sequence)
    for m in METRICS:
        check_equal("ctc_paired_scores.csv", r[f"{m}_BFS"], sb[m], 1e-12)
        check_equal("ctc_paired_scores.csv", r[f"{m}_HOCT"], sh[m], 1e-12)
for _, r in pd.read_csv(OUT / "panel_sequence_labels.csv", dtype={"sequence": str}).iterrows():
    check_equal("panel_sequence_labels.csv", r.BFS_CLB, src_row(src_bfs, r.dataset, r.sequence)["OP_CLB(0)"], 1e-12)
    check_equal("panel_sequence_labels.csv", r.HOCT_CLB, src_row(src_hoct, r.dataset, r.sequence)["OP_CLB(0)"], 1e-12)
src_pairs = src_bfs[KEY + METRICS].merge(src_hoct[KEY + METRICS], on=KEY, suffixes=("_BFS", "_HOCT"))
src_pairs["dim"] = np.where(src_pairs.dataset.str.contains("3D"), "3D", "2D")
for _, r in pd.read_csv(OUT / "ctc_metric_summary.csv").iterrows():
    g = src_pairs if r.group == "All" else src_pairs[src_pairs.dim == r.group]
    x = g[[r.source_metric + "_BFS", r.source_metric + "_HOCT"]].dropna()
    check_equal("ctc_metric_summary.csv", r.n, len(x))
    check_equal("ctc_metric_summary.csv", r.BFS_mean, x.iloc[:, 0].mean(), 1e-12)
    check_equal("ctc_metric_summary.csv", r.HOCT_mean, x.iloc[:, 1].mean(), 1e-12)
    for k, v in compare(x.iloc[:, 0], x.iloc[:, 1]).items():
        check_equal("ctc_metric_summary.csv", r[k], v)
fresh_trif = (
    {t: pd.read_csv(p, dtype={"sequence": str}).set_index("sequence") for t, p in TRIF_SRC.items()}
    if TRIF_SRC["BFS"].exists()
    else trif
)
for _, r in pd.read_csv(OUT / "trif_heldout_scores.csv", dtype={"sequence": str}).iterrows():
    check_equal("trif_heldout_scores.csv", r.BFS, fresh_trif["BFS"].loc[r.sequence, r.source_metric], 1e-12)
    check_equal("trif_heldout_scores.csv", r.HOCT, fresh_trif["HOCT"].loc[r.sequence, r.source_metric], 1e-12)
out_res = pd.read_csv(OUT / "resources.csv")
for r in out_res.itertuples():
    srow = spec[(spec.input == r.input) & (spec.tracker == r.tracker)].iloc[0]
    sel = json.loads(srow.selector)
    v = monrun_or_timings(
        Path(srow.source) if Path(srow.source).exists() else IN / srow.snapshot, tuple(sel) if sel else None
    )
    check_equal("resources.csv", r.wall_s, v["seconds"], 1e-9)
    check_equal("resources.csv", r.peak_ram_gb, v["peak_ram_gb"], 1e-9)
    check_equal("resources.csv", r.peak_gpu_gb_whole_device, v["peak_gpu_gb"], 1e-9)
for r in pd.read_csv(OUT / "panel_resource_values.csv").itertuples():
    s = out_res[(out_res.input == r.input) & (out_res.role == "shown")]
    check_equal("panel_resource_values.csv", r.BFS, s[s.tracker == "BFS"].iloc[0][r.measure], 1e-12)
    check_equal("panel_resource_values.csv", r.HOCT, s[s.tracker == "HOCT"].iloc[0][r.measure], 1e-12)
fresh_truth = json.loads(LATTICE_TRUTH_SRC.read_text())
fresh_run = json.loads(RUN["lattice_score"][0].read_text())
fresh_partial = json.loads(LATTICE_PARTIAL_SRC.read_text())
fh, fb = truth_counts(fresh_truth["hoct"]), truth_counts(fresh_run[info["lattice_arm"]])
pa_b, pa_h = fresh_partial["arms"]["merged"], fresh_partial["arms"]["hoct"]
expect = {
    "Real divisions found": (fb["real_found"], fh["real_found"]),
    "Curated follow-up checks correct": (fb["followup_ok"], fh["followup_ok"]),
    "Division recall, partial CTC GT": (pa_b["tp_div(0)"], pa_h["tp_div(0)"]),
    "False divisions called": (fb["false_called"], fh["false_called"]),
    "Wrong GT edges EC, partial CTC GT": (pa_b["AOGM_EC"], pa_h["AOGM_EC"]),
    "Missing GT edges EA, partial CTC GT": (pa_b["AOGM_EA"], pa_h["AOGM_EA"]),
}
for r in pd.read_csv(OUT / "lattice_truth.csv").itertuples():
    check_equal("lattice_truth.csv", r.BFS, expect[r.measure][0])
    check_equal("lattice_truth.csv", r.HOCT, expect[r.measure][1])
E_KEY = {"Confirmed real divisions found": "Real divisions found", "Curated identity checks passed": "Curated follow-up checks correct",
         "Known false divisions still called": "False divisions called", "Division recall, CTC partial GT": "Division recall, partial CTC GT"}
for r in pd.read_csv(OUT / "panel_lattice_values.csv").itertuples():
    measure = next(v for k, v in E_KEY.items() if r.measure.startswith(k))
    check_equal("panel_lattice_values.csv", r.k, expect[measure][0 if r.tracker == "BFS" else 1])
for r in pd.read_csv(OUT / "panel_trif_values.csv", dtype={"sequence": str}).itertuples():
    check_equal("panel_trif_values.csv", r.value, fresh_trif[r.tracker].loc[r.sequence, r.source_metric], 1e-12)
for r in pd.read_csv(OUT / "panel_component_values.csv").itertuples():
    g = src_pairs[src_pairs.dim == r.dim][[f"{r.metric}_BFS", f"{r.metric}_HOCT"]].dropna()
    check_equal("panel_component_values.csv", r.mean, g[f"{r.metric}_{r.tracker}"].mean(), 1e-12)
    check_equal("panel_component_values.csv", r.n, len(g))
if published_result is not None:
    for metric, col in [("clb", "OP_CLB(0)"), ("lnk", "LNK"), ("bio", "BIO(0)")]:
        for _, r in pd.read_csv(PC / f"combined_dataset_{metric}.csv").iterrows():
            g = src_pairs[src_pairs.dataset == r.Dataset]
            if len(g):
                check_equal(
                    f"published_comparison/combined_dataset_{metric}.csv",
                    r["Local: BFS"],
                    g[f"{col}_BFS"].mean(),
                    1e-12,
                )
                check_equal(
                    f"published_comparison/combined_dataset_{metric}.csv",
                    r["Local: HOCT"],
                    g[f"{col}_HOCT"].mean(),
                    1e-12,
                )
            elif r.Dataset == "Fluo-N3DL-TRIF":
                check_equal(
                    f"published_comparison/combined_dataset_{metric}.csv",
                    r["Local: BFS"],
                    fresh_trif["BFS"][col].mean(),
                    1e-12,
                )
                check_equal(
                    f"published_comparison/combined_dataset_{metric}.csv",
                    r["Local: HOCT"],
                    fresh_trif["HOCT"][col].mean(),
                    1e-12,
                )
    ov = pd.read_csv(PC / "combined_overall_comparison.csv").set_index("Method")
    for metric, col in [("CLB", "OP_CLB(0)"), ("LNK", "LNK"), ("BIO", "BIO(0)")]:
        check_equal(
            "published_comparison/combined_overall_comparison.csv",
            ov.loc["BFS", f"Local {metric}"],
            src_pairs[f"{col}_BFS"].mean(),
            1e-12,
        )
        check_equal(
            "published_comparison/combined_overall_comparison.csv",
            ov.loc["HOCT", f"Local {metric}"],
            src_pairs[f"{col}_HOCT"].mean(),
            1e-12,
        )
compare_all_check = "no compare_all.csv in the run directory"
if (IN / "run_scores/compare_all.csv").exists():
    ca = pd.read_csv(IN / "run_scores/compare_all.csv", dtype={"sequence": str}).merge(
        d[KEY + ["OP_CLB(0)_BFS", "OP_CLB(0)_HOCT"]], on=KEY
    )
    assert (
        len(ca) == 38
        and np.allclose(ca.run, ca["OP_CLB(0)_BFS"], rtol=0, atol=1e-12)
        and np.allclose(ca.HOCT, ca["OP_CLB(0)_HOCT"], rtol=0, atol=1e-12)
    )
    compare_all_check = "the regression's own compare_all.csv agrees on all 38 run and HOCT CLB values"
# changes_vs: each "new" value re-read from the source files
for r in changes.itertuples():
    if r.table == "per-sequence score":
        srcm = next(m for m in METRICS if LABEL.get(m, m) == r.metric)
        check_equal(
            f"changes_vs_{PREVIOUS}.csv",
            r.new,
            fmt4(src_row(src_bfs if r.tracker == "BFS" else src_hoct, r.dataset, r.sequence)[srcm]),
        )
changes.to_csv(OUT / f"changes_vs_{PREVIOUS}.csv", index=False)

validation = dict(
    status=STATUS,
    bfs_run=info["run"],
    bfs_commit=info["commit"],
    numbers_rechecked_against_source_files=nchk,
    rechecked_total=int(sum(nchk.values())),
    source_files_read_live=live,
    compare_all_check=compare_all_check,
    sequence_labels_verified=len(label_rows),
    published_points_verified=len(published_labels),
    published_3D_datasets=7,
    published_2D_datasets=9,
    published_scores_separate_from_local=True,
    published_datasets_all_in_hoct_training=True,
    sequence_label_readability=label_readability,
    rows=len(d),
    datasets=int(d.dataset.nunique()),
    paired_2D=int((d.dim == "2D").sum()),
    paired_3D=int((d.dim == "3D").sum()),
    missing_BC_pairs=int(d["BC(0)_BFS"].isna().sum()),
    missing_CCA_pairs=int(d["CCA_BFS"].isna().sum()),
    duplicate_pairs=0,
    CLB_identity_tolerance=1e-9,
    source_precision="full (py-ctcmetrics float64)",
    tie_rule="winners on four-decimal displayed values; BFS_at_least_HOCT_full_precision uses delta >= -1e-9 (tools/compare_all.py)",
    winner_differs_between_display_and_full_precision=json.loads(precision_flips.to_json(orient="records")),
    CLB_headline=dict(
        BFS_mean=float(clb.BFS_mean),
        HOCT_mean=float(clb.HOCT_mean),
        wins=int(clb.BFS_wins),
        ties=int(clb.ties),
        losses=int(clb.HOCT_wins),
        at_least_HOCT=int(clb.BFS_at_least_HOCT),
        at_least_HOCT_full_precision=int(clb.BFS_at_least_HOCT_full_precision),
    ),
    HOCT_wins_all_on_HOCT_training_datasets=HOCT_WINS_ON_TRAINING,
    unseen_datasets_BFS_at_least_HOCT=f"{unseen_ok}/{len(unseen)} local sequences (Huh7, DRO, TRIC) + 2/2 TRIF",
    TRIF_BFS_ahead_on_CLB_LNK_BIO_both_sequences=True,
    TRIF_matches_reported_2026_09_28_csv=True,
    lattice_scored_code_truth_equals_dd9e9218_truth=same_as_partial_arm,
    resource_rows=len(out_res),
    changes_rows=len(changes),
    source_hashes_verified=True,
    raw_masks_or_run_receipts_reverified=False,
    reason="Scores are re-read from the py-ctcmetrics score files the harness wrote; no inference or mask scoring was rerun here.",
    published_comparison=None
    if published_result is None
    else {k: v for k, v in published_result.items() if k != "sources"},
    final_layout_visually_reviewed=(lambda r: r if r.get("commit") == info["commit"] and r.get("run") == info["run"] else False)(
        json.loads((OUT / "layout_review.json").read_text()) if (OUT / "layout_review.json").exists() else {}),
)
(OUT / "validation.json").write_text(json.dumps(validation, indent=2, default=float) + "\n")
(OUT / "artwork_check.json").write_text(json.dumps(checks, indent=2) + "\n")

# ---------------------------------------------------------------------------------------------------------------
# 10. Provenance, sources payload, README
# ---------------------------------------------------------------------------------------------------------------
code_shas = {
    "BFS scored CTC code (this build)": f"{info['commit']} ({info['branch']})",
    "BFS PR candidate base": git("rev-parse", "dd9e9218")
    + " (exp/fixes-on-780; TRIF held-out scores; lattice partial-CTC BFS arm)",
    "BFS division branch": git("rev-parse", "9c231dab8") + " (fix/tracking-division-hypotheses; exp/divhyp_final2)",
    "BFS motion branch": git("rev-parse", "ecd5437a9") + " (fix/tracking-motion-appearance; exp/motion_vox_full)",
    "BFS perf branch head": git("rev-parse", "0b822017a") + " (perf/tracking-memory-round2; perf2/lat_new_fix3)",
    "BFS perf TRIF-1 build": git("rev-parse", "dd71b7beb") + " (perf2/trif_new)",
    "BFS perf TRIF-2 and CE x9 build": git("rev-parse", "de178f2f5")
    + " (perf2/trif_new2, perf2/ce9_new2; queue5 ran 2026-09-28 20:52 to 09-29 00:12)",
    "BFS earlier frozen scaling (old E/F, removed)": "16917fae93d7a58c16ccf7b352d494911731629b (bench-frozen-20260926)",
    "HOCT": "hoct 0.2.0, general_v1 checkpoint, default options, SCIP solver",
    "figure style and PDF checker": "bfs-paper-figures "
    + git("rev-parse", "HEAD", repo="/mnt/c/Users/derekt/Documents/GitHub/bfs-paper-figures"),
}
source_dirs = {
    "BFS CTC scores": info["bfs_dir"],
    "HOCT CTC scores": [str(p) for p in HOCT_SCORE_DIRS],
    "TRIF held-out scores": [str(p.parent) for p in TRIF_SRC.values()],
    "TRIF compaction scorer and validation logs": [
        str(D / "work/compact_ctc.py"),
        str(D / "work/validate_compact.log"),
        str(D / "work/validate_compact2.log"),
        str(D / "work/validate_compact_markers.log"),
    ],
    "resources": sorted({str(Path(s).parent) for s in spec.source}),
    "lattice truth": [str(LATTICE_TRUTH_SRC), str(LATTICE_PARTIAL_SRC), str(RUN["lattice_score"][0])],
    "published results": "inputs/published_*.csv and published_comparison/inputs (unchanged copies from the 2026-09-28 package)",
    "previous package (read only)": str(F / "figure_final/ctc_review_2026-09-28"),
}
provenance = dict(
    date=DATE,
    status=STATUS,
    status_meaning=(
        "INTERIM: built from the best single codebase while the combined run was still running; "
        "rebuild from exp/combined_r6 for FINAL."
    )
    if STATUS == "INTERIM"
    else "FINAL: built from the combined branch (perf + motion + division) full leave-one-dataset-out regression.",
    bfs_run=info["run"],
    bfs_dir=info["bfs_dir"],
    bfs_branch=info["branch"],
    bfs_commit=info["commit"],
    bfs_description=info["description"],
    worktree_head_at_build=info["worktree_head_at_build"],
    worktree_tracked_changes_at_build=info["worktree_tracked_changes_at_build"],
    completion_markers=info["completion_markers"],
    code_shas=code_shas,
    source_directories=source_dirs,
    source_manifest=manifest,
    HOCT_training_datasets=dict(
        source="HOCT preprint arXiv 2607.11754, Sec. 4.1 and App. A (checked in the PDF text)",
        datasets=sorted(HOCT_TRAINING),
        protocol="sequence 01 training, 02 validation; leaderboard model trained jointly on all 16",
        never_seen=["Fluo-C2DL-Huh7", "Fluo-N3DL-DRO", "Fluo-N3DL-TRIC", "Fluo-N3DL-TRIF"],
    ),
    scope=(
        "All 38 local sequences are CTC training data used as BFS development data (the fixes were designed on them); the learned "
        "division veto is evaluated leave-one-dataset-out. TRIF is held out: BFS was never tuned on it and HOCT never trained on it. "
        "The official CTC test set was not accessed; published hidden-test scores are imported numbers."
    ),
    TRIF_code="TRIF scores are for BFS dd9e9218 with the shipped model; the division and motion changes in this build were not run on TRIF.",
    TRIF_scoring=(
        "work/compact_ctc.py keeps, per frame, exactly the voxels where GT or RES is non-zero; validated bit-identical to full "
        "py-ctcmetrics scoring on CE 01, HeLa 2D 02 and DRO 01 (markers) for BFS and HOCT (work/validate_compact*.log)."
    ),
    resources_scope=(
        "Wall time, peak process-tree RSS and whole-device GPU peak (monrun.py or harness timings), single runs. BFS rows come "
        "from perf-branch builds whose tracking output was verified identical to dd9e9218, the TRIF-scored code and the base of the "
        "scored CTC code (see resources.csv notes); the scored CTC code's own lattice truth equals dd9e9218's. "
        "Lattice BFS row: "
        + (
            "the scored combined code itself (exp/combined_r6_lattice/monrun.json)."
            if info["lattice_resources_from_scored_code"]
            else "perf2/lat_new_fix3 (0b822017a); its identity check was still queued, lat_new_fix (de178f2f5) passed it."
        )
    ),
    lattice_scope=(
        "Curator's napari truth: 52 confirmed real divisions, 13 confirmed false divisions, 17 identity checks. HOCT counts "
        "from the bead-filtered HOCT output (lattice_hoct/score_beadfilt.json); BFS counts from the scored code's own lattice run "
        "(g_score). Partial CTC GT (39 divisions whose three markers could be placed + 3 identity links), valid metrics only; "
        "its BFS arm is the dd9e9218 output (merged). The scored code's truth and follow-up records (event -> track ids) are "
        f"identical to that run's: {same_as_partial_arm}."
    ),
    published_panel_scope=(
        "A/B shaded sections show published hidden-test dataset means (CTC workbook 2025-01-31; HOCT preprint Table 6). "
        "They are a different benchmark from the local training-sequence rows and never enter local means or win counts."
    ),
    published_sources=[
        "CTC official workbook, 31 January 2025: Trackastra and ByoTrack",
        "HOCT preprint Table 6, July 2026: HOCT",
    ],
    previous_package_BFS_source=(
        "The 2026-09-28 package's BFS column equals exp/final_port_lodo exactly (38/38 CLB values; mean 0.9348), "
        "a 2026-09-27 run from scratch worktree wt_port780 whose commit was not recorded. It is not "
        "merged_guards_final (dd9e9218, mean 0.9346), which differs on 10 sequences."
    ),
    score_precision="Full-precision py-ctcmetrics scores; the 2026-09-28 package used a four-decimal export.",
)
(OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

receipt = {
    "schemaVersion": 1,
    "items": [
        {
            "id": "updated-ctc",
            "title": f"CTC scores ({STATUS})",
            "queries": [
                {
                    "id": "metric-summary",
                    "source": {
                        "label": f"BFS {info['run']} ({SHORT_SHA}) vs HOCT general_v1, py-ctcmetrics score files",
                        "caveats": [
                            "All 38 sequences are CTC training data used for development; these are not hidden-test scores.",
                            "Wins, ties and losses at the four displayed decimals.",
                            "Undefined division and cell-cycle scores are omitted with paired denominators shown.",
                        ],
                    },
                    "columns": list(summary.columns),
                    "rows": json.loads(summary.to_json(orient="records")),
                    "summary": "Paired sequence means and win/tie/loss counts for all nine metrics, all, 3D and 2D sequences.",
                }
            ],
        },
        {
            "id": "trif",
            "title": "Held-out TRIF",
            "queries": [
                {
                    "id": "trif-scores",
                    "source": {
                        "label": "Exact compacted CTC scoring of Fluo-N3DL-TRIF 01/02",
                        "caveats": [
                            "BFS dd9e9218 with the shipped model; never tuned on TRIF. HOCT never trained on TRIF."
                        ],
                    },
                    "columns": list(trif_table.columns),
                    "rows": json.loads(trif_table.to_json(orient="records")),
                }
            ],
        },
        {
            "id": "resources",
            "title": "Resources",
            "queries": [
                {
                    "id": "resources",
                    "source": {
                        "label": "monrun.py or harness timings; single runs",
                        "caveats": [
                            "GPU is the whole-device peak; HOCT held the whole card on CE x9 (torch allocated 4.6 GB)."
                        ],
                    },
                    "columns": list(resources.columns),
                    "rows": json.loads(resources.to_json(orient="records")),
                }
            ],
        },
        {
            "id": "lattice",
            "title": "Lattice AICS61 truth",
            "queries": [
                {
                    "id": "lattice",
                    "source": {
                        "label": "g_score bead-filtered truth and partial-GT CTC metrics",
                        "caveats": ["Partial GT: only the valid metrics are reported."],
                    },
                    "columns": list(lattice_table.columns),
                    "rows": json.loads(lattice_table.to_json(orient="records")),
                }
            ],
        },
        {
            "id": "published-comparators",
            "title": "Published Trackastra, ByoTrack and HOCT scores",
            "queries": [
                {
                    "id": "published-panel-data",
                    "source": {
                        "label": "Official CTC workbook (January 2025) and HOCT Table 6 (July 2026)",
                        "links": [
                            {
                                "label": "Official CTC workbook",
                                "url": "https://public.celltrackingchallenge.net/documents/CellLinkingBenchmark.xlsx",
                            },
                            {"label": "HOCT preprint", "url": "https://arxiv.org/abs/2607.11754"},
                        ],
                        "caveats": [
                            "Published points are hidden-test dataset means, not the local training sequences.",
                            "No BFS hidden-test scores exist. Published results never enter local means or win counts.",
                        ],
                    },
                    "columns": ["dataset", "dimension", "method", "CLB", "source_date"],
                    "rows": json.loads(
                        published[["dataset", "dimension", "method", "CLB", "source_date"]].to_json(orient="records")
                    ),
                }
            ],
        },
    ],
}
(OUT / "sources_payload.json").write_text(json.dumps(receipt, indent=2) + "\n")

# README ------------------------------------------------------------------------------------------------------


def headline(group):
    r = summary[(summary.group == group) & (summary.metric == "CLB")].iloc[0]
    o = old_summary[(old_summary.group == group) & (old_summary.metric == "CLB")].iloc[0]
    return (
        f"| {group} | {r.n} | {o.BFS_mean:.4f} → **{r.BFS_mean:.4f}** | {r.HOCT_mean:.4f} | "
        f"{int(o.BFS_wins)}/{int(o.ties)}/{int(o.HOCT_wins)} → **{r.BFS_wins}/{r.ties}/{r.HOCT_wins}** | "
        f"{int(o.BFS_at_least_HOCT)} → **{r.BFS_at_least_HOCT}** |"
    )


def seq_name(ds, seq):
    return f"{short[ds]}-{int(seq)}"


moved = changes[(changes.table == "per-sequence score") & (changes.metric == "CLB") & (changes.tracker == "BFS")]
moved_lines = "\n".join(
    f"   | {seq_name(r.dataset, r.sequence)} | {r.old:.4f} | {r.new:.4f} | {r.delta:+.4f} | "
    f"{src_row(d, r.dataset, r.sequence)['OP_CLB(0)_HOCT']:.4f} |"
    for r in moved.itertuples()
)
flips = changes[changes.table == "per-sequence CLB winner"]
flip_text = "; ".join(f"{seq_name(r.dataset, r.sequence)} {r.old} → {r.new}" for r in flips.itertuples()) or "none"
hoct_win_text = ", ".join(
    f"{seq_name(r.dataset, r.sequence)} ({r.delta_CLB:+.4f})" for r in d[d.CLB_winner == "HOCT"].itertuples()
)
flip_note = (
    ", ".join(
        f"{seq_name(r['dataset'], r['sequence'])} (Δ {r['delta_CLB']:+.5f}, a tie at four decimals)"
        for r in precision_flips.to_dict("records")
    )
    or "none"
)


def res_cell(inp, t):
    r = shown[(shown.input == inp) & (shown.tracker == t)].iloc[0]
    return f"{r.wall_s:.0f} / {r.peak_ram_gb:.2f} / {r.peak_gpu_gb_whole_device:.2f}"


res_lines = "\n".join(
    f"| {inp} | {res_cell(inp, 'BFS')} | {res_cell(inp, 'HOCT')} | "
    f"{shown[(shown.input == inp) & (shown.tracker == 'BFS')].iloc[0].code} |"
    for inp in RES_INPUTS
)
tr = {
    s: {m: (trif["BFS"].loc[s, m], trif["HOCT"].loc[s, m]) for m in ["OP_CLB(0)", "LNK", "BIO(0)"]}
    for s in ["01", "02"]
}
ce_b = shown[(shown.input == "CE ×9") & (shown.tracker == "BFS")].iloc[0]
lb, lh = lat["BFS"], lat["HOCT"]
readme = f"""# BFS vs HOCT tracking review, v2 ({DATE}): **{STATUS}**

**{TAG}.** {provenance["status_meaning"]}

This package supersedes `figure_final/ctc_review_2026-09-28/`, which is left untouched because another session reads it.
The structure, styling, dataset names and ordering are the same, and the builders were adapted here. No tracker was run
for this package. Every number is re-read from the score, timing and truth files that the runs wrote.

## Headline: CTC CLB over the 38 local training sequences (ties at four displayed decimals)

| Group | n | BFS CLB (09-28 → v2) | HOCT CLB | W/T/L (09-28 → v2) | BFS ≥ HOCT (09-28 → v2) |
|---|---:|---:|---:|---:|---:|
{headline("All")}
{headline("3D")}
{headline("2D")}

At full precision BFS ≥ HOCT on {int(clb.BFS_at_least_HOCT_full_precision)}/38 sequences (the `tools/compare_all.py` rule).
{('Sequences whose winner depends on precision: ' + flip_note + '.') if len(precision_flips) else 'No sequence changes winner between four-decimal and full precision.'}

The remaining HOCT CLB wins are {hoct_win_text}. **{'All of them are' if HOCT_WINS_ON_TRAINING else 'Not all of them are'} on datasets HOCT was trained on.** HOCT paper Sec. 4.1
and App. A list 16 CTC training datasets, with sequence 01 for training and 02 for validation. On datasets HOCT never saw,
BFS ≥ HOCT on {unseen_ok}/{len(unseen)} local sequences (Huh7, DRO, TRIC) and on both held-out TRIF sequences.

## What changed vs 2026-09-28, and why

1. **BFS code.** The old BFS column came from the four-decimal export `ctc_bfs_vs_hoct_2026-09-28.csv`. That export
   equals `exp/final_port_lodo` exactly: a 2026-09-27 run of an `exp/fixes-on-780` ancestor from a lost scratch
   worktree, with no recorded commit. The new column is `{info["bfs_dir"]}` at `{info["commit"]}` ({info["branch"]}).
   These per-sequence BFS CLB values moved (HOCT for reference):

   | Sequence | 09-28 | v2 | Δ | HOCT |
   |---|---:|---:|---:|---:|
{moved_lines}

   CLB winner changes: {flip_text}. `changes_vs_2026-09-28.csv` lists every moved number: all nine metrics for all
   38 sequences, and every summary cell. Its cause column marks mean shifts that come only from rounding as
   "precision only".
2. **Precision.** Scores now come straight from the py-ctcmetrics score files (float64) instead of a four-decimal export.
   This settles the old TRA note (CSV 31/38 vs note 30/38). Ties are still judged at the four displayed decimals.
3. **HOCT training datasets are marked.** Every HOCT training dataset carries †. The rows HOCT never saw (Huh7, DRO,
   TRIC) and the TRIF panel are shaded.
4. **New panels.** D shows held-out TRIF: CLB {tr["01"]["OP_CLB(0)"][0]:.4f} vs {tr["01"]["OP_CLB(0)"][1]:.4f} on 01 and
   {tr["02"]["OP_CLB(0)"][0]:.4f} vs {tr["02"]["OP_CLB(0)"][1]:.4f} on 02, with BFS ahead on CLB, LNK and BIO in both sequences.
   E shows the lattice AICS61 division truth as explicit counts, and F–H the current resources. C shows the 3D and 2D
   components as grouped bars.
5. **The old E/F panels are removed.** They showed the earlier frozen CE scaling of BFS 16917fae. Current measurements on
   four inputs replace them. At CE ×9, BFS wall time is higher than the frozen-scaling point (188 s → {ce_b.wall_s:.0f} s)
   and RAM is lower (5.20 → {ce_b.peak_ram_gb:.2f} GB). The version and harness differ, so this is not a like-for-like test.
6. **Published comparison.** The published numbers are unchanged and the local BFS columns are updated. Every page now
   states the training-set vs hidden-test distinction. TRIF is added as a held-out local row and is kept out of the
   38-sequence means.

## Held-out TRIF (Fluo-N3DL-TRIF): BFS was never tuned on it and HOCT never trained on it

| Seq | CLB BFS / HOCT | LNK BFS / HOCT | BIO BFS / HOCT |
|---|---|---|---|
| 01 | {tr["01"]["OP_CLB(0)"][0]:.4f} / {tr["01"]["OP_CLB(0)"][1]:.4f} | {tr["01"]["LNK"][0]:.4f} / {tr["01"]["LNK"][1]:.4f} | {tr["01"]["BIO(0)"][0]:.4f} / {tr["01"]["BIO(0)"][1]:.4f} |
| 02 | {tr["02"]["OP_CLB(0)"][0]:.4f} / {tr["02"]["OP_CLB(0)"][1]:.4f} | {tr["02"]["LNK"][0]:.4f} / {tr["02"]["LNK"][1]:.4f} | {tr["02"]["BIO(0)"][0]:.4f} / {tr["02"]["BIO(0)"][1]:.4f} |

The TRIF scores are for BFS dd9e9218 with the shipped model. The division and motion changes in this build have not been
run on TRIF. Scoring used an exact compaction (`/mnt/d/BFS_tracking_figure/work/compact_ctc.py`). Per frame it keeps exactly
the voxels where GT or RES is non-zero, which preserves every quantity that DET, TRA, LNK and BIO depend on. It was
validated bit-identical to full py-ctcmetrics scoring on CE 01, HeLa 2D 02 and DRO 01 for both trackers
(`work/validate_compact.log`, `validate_compact2.log` and `validate_compact_markers.log`, all ALL_IDENTICAL). Full
py-ctcmetrics scoring of TRIF needs about 30 GB per worker and crashed WSL once.

## Resources (wall s / peak RAM GB / peak GPU GB, whole device; single runs)

| Input | BFS | HOCT | BFS code |
|---|---|---|---|
{res_lines}

The BFS {'TRIF and CE ×9' if info["lattice_resources_from_scored_code"] else ''} numbers come from perf-branch builds whose tracking output was verified identical to dd9e9218, which is the
TRIF-scored code and the base of the scored CTC code. The perf changes are memory and speed only; this build's own
lattice output reproduces the dd9e9218 truth summary. {'The lattice row is this build\'s own code, measured by its own lattice run; the TRIF and CE ×9 rows were not re-measured on it.' if info["lattice_resources_from_scored_code"] else 'The TRIF, CE ×9 and lattice rows were not re-measured on this build\'s code.'}
The identity notes are in `resources.csv`, which also carries the dd9e9218 base rows. On CE ×9, HOCT held the whole card (torch allocated
4.6 GB). On the lattice, torch allocated 0.07 GB of HOCT's 9.1 GB whole-device peak. Whole-device peaks include the idle
baseline (`gpu_idle_gb`).

## Lattice AICS61 truth

Bead-filtered curated truth:

- Real divisions found: BFS {lb["real_found"]}/52, HOCT {lh["real_found"]}/52.
- False divisions called: BFS {lb["false_called"]}/13, HOCT {lh["false_called"]}/13.
- Curated follow-up checks correct: BFS {lb["followup_ok"]}/17, HOCT {lh["followup_ok"]}/17.

Partial CTC GT (39 confirmed divisions + 3 identity links; only the valid metrics are computed):

- Division recall: BFS {p_b["tp_div(0)"]}/39, HOCT {p_h["tp_div(0)"]}/39.
- Wrong edges (EC): BFS {p_b["AOGM_EC"]}, HOCT {p_h["AOGM_EC"]}.
- Missing edges (EA): BFS {p_b["AOGM_EA"]}, HOCT {p_h["AOGM_EA"]}.

The truth checks come from the curator's napari review of AICS61. The 17 identity checks are specific continuity,
relabel and "is not a division" checks. The 13 known false divisions are events the curator confirmed are not divisions:
bead artefacts, prophase fragments, debris and merges. HOCT's counts are for its bead-filtered output. BFS's counts
come from the scored code's own lattice run (arm `{info["lattice_arm"]}`). The partial-CTC BFS arm is the dd9e9218
output. The scored code's truth and follow-up records (event → track ids) are identical to that output's:
{same_as_partial_arm}.

**Why N = 39.** A division could only be encoded in the partial CTC reference when its mother and both daughters
could be placed as markers. `lattice_hoct/ctc_gt_partial/events.json` lists 9 dropped candidates with reasons: mother
not detected at T (1), a daughter 67.9 µm from the mother (1), daughters not both present at T+1 (5), and mother id
not in the run (2).

**Why BFS finds 52/52 in the truth scorer but 37/39 in the CTC scoring.** The scorers match differently. The truth
scorer follows the curated events through track ids. CTC matching needs a result mask to cover more than 50% of each
GT marker at the exact frame, and a result mother with exactly as many children as the GT mother. Both missed
divisions are in BFS's output (`analysis/lattice_missed_divisions.py`, which replicates py-ctcmetrics `is_matching`):

- GT 89 → 90 + 91 (T128 → T129). BFS divides 56 → 322 + 325 at T129, but only 50 of the 123 voxels (41%) of the GT
  mother marker at T128 lie inside BFS mask 56, so the mother is unmatched. This is consistent with the one AOGM_FN
  and the two AOGM_EA.
- GT 37 → 38 + 39 (T81 → T82). BFS divides 66 → 225 + 226 at T82 and both daughters match. BFS's CTC export also
  gives 66 a third child, 230 (T85–86, a short fragment linked across a 3-frame gap). The result mother therefore has
  three children, and BC does not count the division.

## Published comparison

See `published_comparison/all_trackers_comparison_{DATE}.pdf`, plus its workbook and CSVs. The published CTC
leaderboard numbers are on the **hidden test set**. Our BFS and HOCT numbers are on the **CTC training sequences**. The
old package already kept these in separate column groups. v2 keeps the separation, relabels the groups "local, CTC
training sequences" and "published, hidden test set", and adds a caption line to each page: they are not the same
benchmark and are never ranked together. The published numbers did not change.

## Revisions after the review of the first INTERIM build (2026-09-29)

- **C** is now a grouped bar chart (BFS solid blue, HOCT outlined orange, the same colours as elsewhere). Each bar
  carries its value to three decimals, and each group keeps its n; four decimals are in `ctc_all_metrics`.
- **E** shows explicit counts, k/N, per tracker. Each measure has its own row, with its N as the grey track. Known
  false divisions has its own row, headed "LOWER is better". The CTC partial-GT recall has its own row, with a footnote
  explaining N = 39.
- **F–H** ratio labels (HOCT ÷ BFS) are in a fixed column to the right of each plot, aligned per row, so they cannot
  touch a marker. The units moved into the titles.
- **D** (both figures) names the sequences: Fluo-N3DL-TRIF CTC training sequences 01 and 02. GT exists for both, and
  they are not the hidden-test movies. The companion table headers read "BFS seq 01 / HOCT seq 01 / Δ seq 01", and the
  same for seq 02.
- The companion's footnote explains CCA "—". py-ctcmetrics `cca()` returns no value when the **ground truth** has no
  complete cell cycle (a track that is born by a division and divides again). That depends only on the GT, so CCA is
  undefined for both trackers.
- Metric glossary: a three-line box at the bottom of the main figure (the six metrics it shows), a ten-row
  definitions table in the companion (E), and `METRICS.md` with the full definitions and AOGM weights, checked against
  the py-ctcmetrics 1.3.3 source.
- **D** (main figure) now matches C: grouped bars, BFS against HOCT, one group per metric (CLB, LNK, BIO), with
  seq 01 and seq 02 as two sub-blocks and values on the bars.
- **No build identifiers in figure text.** Branch names, commit SHAs, run names and the perf-branch footnote are gone
  from both figures and from the comparison PDF. The figures just say "BFS". Provenance lives only in this README,
  `provenance.json` and `inputs/run_info.json`. The INTERIM/FINAL tag stays.
- **Winner highlighting in `ctc_all_metrics` A–D.** In every row, the higher value at the displayed four decimals is
  bold with a light tint of its tracker's colour (blue BFS, orange HOCT). A tie at that precision is grey on both
  cells, and undefined cells (—) are unmarked. The footer explains this.
- Layout was checked on a 480 dpi render of the PDF (2× the PNG), cropped per panel: no overlaps or clipped labels.

## Issues found in the 2026-09-28 package

- Its BFS column is `exp/final_port_lodo` (mean 0.9348), not `merged_guards_final` (dd9e9218, mean 0.9346), so the PR
  candidate commit never appeared in a figure. Its provenance says no commit was supplied, which is accurate.
- The old E/F scaling panels used BFS 16917fae (bench-frozen), two code generations older than the accuracy panels.
- The TRA 30/38 vs 31/38 note was a four-decimal rounding artefact. Full precision settles it (see `ctc_metric_summary.csv`).
- `published_comparison/comparison_report.md` calls the BFS/HOCT local numbers the "verified 28 September summary". They
  were the four-decimal export described above.
- HOCT's training overlap was not marked anywhere, although every published dataset and every dataset where HOCT wins is
  a HOCT training dataset.

## Files

- `tracking_benchmark_{DATE}.pdf/.png`: the main figure. A/B hold the local CLB and published sections, C the components,
  D TRIF, E the lattice truth and F–H the resources.
- `ctc_all_metrics_{DATE}.pdf/.png`: all nine metrics for all/3D/2D sequences, plus TRIF per sequence.
- `ctc_paired_scores.csv`, `ctc_metric_summary.csv`, `panel_sequence_labels.csv`, `panel_published_labels.csv`,
  `published_panel_scores.csv` and `panel_resource_values.csv`.
- `trif_heldout_scores.csv`, `resources.csv` and `lattice_truth.csv`, plus the plotted values of C, E and F–H
  (`panel_component_values.csv`, `panel_trif_values.csv`, `panel_lattice_values.csv`, `panel_resource_values.csv`).
- `METRICS.md`: plain-language metric definitions.
- `analysis/`: the lattice missed-division analysis (script and output).
- `changes_vs_2026-09-28.csv`: every number that moved, with old, new, delta and cause.
- `validation.json`: {int(sum(nchk.values()))} output numbers re-read against the source files.
- `artwork_check.json` (CRM PDF checks), `provenance.json` and `sources_payload.json`.
- `inputs/`: a hashed snapshot of every source file (`source_manifest.json`), the run record (`run_info.json`) and the
  previous package's numbers.
- `published_comparison/`: the all-trackers comparison (builder, inputs, workbook, PDF and CSVs).
- `archive/`: earlier builds of this package. An INTERIM build is kept there when a FINAL build replaces it.
- The old `tracking-sources.html` was a viewer page generated from `sources_payload.json` and was not regenerated. The
  payload carries the same data.

## Rebuild

Each build is one command, and the directory name selects the status and the commit:

```bash
cd /mnt/f/BFS_tracking_figure/ctc_review_v2_2026-09-29
PYTHONPATH=/mnt/c/Users/derekt/Documents/GitHub/bfs-paper-figures/src \\
  /home/derekt/miniforge3/envs/bfs2/bin/python build_tracking_benchmark.py --bfs-dir /mnt/d/BFS_tracking_figure/exp/combined_r6
```

The FINAL build refuses to run until:

- `work/combined/run_all.out` contains `ALL_DONE`;
- `work/combined/regress.out` ends with `REGRESSION_DONE`;
- the combined worktree HEAD equals the commit that the lattice run logged.

It then takes the lattice truth and the lattice BFS resource row from `exp/combined_r6_lattice`, and archives this
INTERIM build under `archive/interim_divhyp_final2/`. The INTERIM build is
`--bfs-dir /mnt/d/BFS_tracking_figure/exp/divhyp_final2`. Without `--bfs-dir`, the snapshot in `inputs/` is
re-rendered. CPU only.
"""
(OUT / "README.md").write_text(readme)
print(
    json.dumps(
        {
            "output": str(OUT),
            "status": STATUS,
            "run": info["run"],
            "commit": info["commit"],
            "CLB": validation["CLB_headline"],
            "rechecked": validation["rechecked_total"],
            "changes": len(changes),
            "PDF_checks": {k: v["errors"] for k, v in checks.items()},
        },
        indent=2,
        default=float,
    )
)
