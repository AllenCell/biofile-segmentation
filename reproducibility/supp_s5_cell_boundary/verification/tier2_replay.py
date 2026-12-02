"""Tier 2 CPU replay: re-derive the frozen S5 / perimeter tables from their sources.

Runs, in a fresh WORK folder (never in the figures repo, never in the archive):
  1. score_perimeter_human.py on review round 2 and on review round 1 (native crops, VAST copy)
  2. stage_perimeter_human_review.py in a copy of the repo layout -> data/perimeter_human_2026-10-23
  3. stage_boundary_paired.py in a copy of the repo layout     -> data/boundary_paired_2026-10-22
and compares every output with the committed file (bytes first, then values).

usage (from anywhere):
  FIGREPO=<AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT> WORK=<new empty folder> \
      $FIGREPO/.venv/bin/python -I tier2_replay.py
Reads the VAST copies of F:\\BFS_membrane_perimeter_review_20261023 and _round2_20261023 only.
"""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FIG = Path(os.environ["FIGREPO"]).resolve()
WORK = Path(os.environ["WORK"]).resolve()
PY = FIG / ".venv/bin/python"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import repro_settings  # noqa: E402

R1 = repro_settings.to_vast("F:\\BFS_membrane_perimeter_review_20261023")
R2 = repro_settings.to_vast("F:\\BFS_membrane_perimeter_round2_20261023")
FAIL = []


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(args, cwd):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    done = subprocess.run([str(PY), *map(str, args)], cwd=cwd, env=env, text=True, capture_output=True)
    print(done.stdout.strip())
    if done.returncode:
        print(done.stderr)
        raise SystemExit(f"failed: {args}")


def compare_csv(rebuilt, committed, label, columns=None):
    a, b = Path(rebuilt), Path(committed)
    if columns is None and sha(a) == sha(b):
        print(f"BYTE-IDENTICAL {label} {sha(a)[:16]}")
        return
    x, y = pd.read_csv(a), pd.read_csv(b)
    cols = columns or list(y.columns)
    missing = [c for c in cols if c not in x.columns]
    if missing or len(x) != len(y):
        FAIL.append(label)
        print(f"DIFFERENT {label}: rows {len(x)} vs {len(y)}, missing columns {missing}")
        return
    worst = 0.0
    for c in cols:
        if pd.api.types.is_numeric_dtype(y[c]):
            u, v = x[c].to_numpy(float), y[c].to_numpy(float)
            if not np.array_equal(np.isnan(u), np.isnan(v)):
                FAIL.append(label)
                print(f"DIFFERENT {label}: NaN pattern differs in {c}")
                return
            ok = ~np.isnan(v)
            worst = max(worst, float(np.max(np.abs(u[ok] - v[ok]), initial=0.0)))
        elif not x[c].fillna("<NA>").astype(str).equals(y[c].fillna("<NA>").astype(str)):
            FAIL.append(label)
            print(f"DIFFERENT {label}: column {c}")
            return
    status = "VALUE-IDENTICAL" if worst == 0 else ("EQUAL<=1e-12" if worst <= 1e-12 else "DIFFERENT")
    if status == "DIFFERENT":
        FAIL.append(label)
    print(f"{status} {label}: {len(y)} rows, {len(cols)} columns, max |diff| {worst:.3g}")


def compare_bytes(rebuilt, committed, label):
    same = sha(rebuilt) == sha(committed)
    if not same:
        FAIL.append(label)
    print(f"{'BYTE-IDENTICAL' if same else 'DIFFERENT'} {label} {sha(committed)[:16]}")


def score_rounds():
    out = WORK / "score"
    run(
        [
            FIG / "scripts/score_perimeter_human.py",
            "--manifest",
            FIG / "reviews/perimeter-round2-validation-2026-10-23/manifest.json.gz",
            "--csv",
            FIG / "reviews/perimeter-round2-validation-2026-10-23/ANNOTATE_PERIMETERS.csv",
            "--source",
            R2,
            "--out",
            out / "round2",
        ],
        WORK,
    )
    ref = FIG / "reviews/perimeter-round2-human-2026-10-23"
    for name in ["mask_measurements_with_coverage", "cnr_orientation_diagnostic", "human_metadata"]:
        compare_csv(out / f"round2/{name}.csv", ref / f"{name}.csv", f"round2 {name}.csv")
    compare_bytes(out / "round2/receipt.json", ref / "receipt.json", "round2 receipt.json")
    run(
        [
            FIG / "scripts/score_perimeter_human.py",
            "--manifest",
            FIG / "reviews/perimeter-validation-2026-10-23/manifest.json",
            "--csv",
            FIG / "reviews/perimeter-validation-2026-10-23/ANNOTATE_PERIMETERS.csv",
            "--source",
            R1,
            "--out",
            out / "round1",
        ],
        WORK,
    )
    ref = FIG / "reviews/perimeter-validation-2026-10-23"
    committed = pd.read_csv(ref / "mask_measurements_with_coverage.csv")
    shared = [
        c for c in pd.read_csv(out / "round1/mask_measurements_with_coverage.csv").columns if c in committed.columns
    ]
    compare_csv(
        out / "round1/mask_measurements_with_coverage.csv",
        ref / "mask_measurements_with_coverage.csv",
        "round1 mask_measurements_with_coverage.csv (shared columns)",
        shared,
    )
    # The committed round-1 file predates score_perimeter_human.py and leaves
    # normal_cnr_status blank where the current scorer writes "unavailable"
    # (guides whose neighbours are not located). Compare everything else exactly.
    new = pd.read_csv(out / "round1/cnr_orientation_diagnostic.csv")
    old = pd.read_csv(ref / "cnr_orientation_diagnostic.csv")
    m = new.merge(old, on="case_id", suffixes=("_new", "_old"), validate="one_to_one")
    blank = m.normal_cnr_status_old.isna()
    relabel = blank & m.normal_cnr_status_new.eq("unavailable")
    values = np.array_equal(m.normal_cnr_new.to_numpy(float), m.normal_cnr_old.to_numpy(float), equal_nan=True)
    ok = (
        len(m) == len(old) == len(new)
        and m.orientation_status_new.equals(m.orientation_status_old)
        and m.loc[~blank, "normal_cnr_status_new"].equals(m.loc[~blank, "normal_cnr_status_old"])
        and relabel.sum() == blank.sum()
        and m.loc[blank, "orientation_status_new"].eq("neighbors_unlocated").all()
        and m.loc[blank, "normal_cnr_new"].isna().all()
        and values
    )
    if not ok:
        FAIL.append("round1 cnr_orientation_diagnostic.csv")
    print(
        f"{'EQUAL-EXCEPT-BLANK-STATUS' if ok else 'DIFFERENT'} round1 cnr_orientation_diagnostic.csv: "
        f"{len(m)} guides; orientation_status identical; normal_cnr identical (NaN-aware) = {values}; "
        f"normal_cnr_status identical on {int((~blank).sum())}; {int(blank.sum())} blank in the committed "
        f"file are 'unavailable' now, all neighbors_unlocated with NaN CNR"
    )


def copy_tree(paths, root):
    for rel in paths:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if (FIG / rel).is_dir():
            shutil.copytree(FIG / rel, target)
        else:
            shutil.copy2(FIG / rel, target)


def stage_human():
    root = WORK / "stage_human"
    copy_tree(
        [
            "scripts/stage_perimeter_human_review.py",
            "scripts/membrane_review_data.py",
            "reviews/perimeter-validation-2026-10-23",
            "reviews/perimeter-round2-human-2026-10-23",
            "reviews/perimeter-round2-validation-2026-10-23",
        ],
        root,
    )
    (root / "data").mkdir()
    run([root / "scripts/stage_perimeter_human_review.py"], root)
    new, old = root / "data/perimeter_human_2026-10-23", FIG / "data/perimeter_human_2026-10-23"
    for f in sorted(old.iterdir()):
        if f.suffix == ".npz":
            with np.load(f) as a, np.load(new / f.name) as b:
                same = sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
                arrays = len(a.files)
            print(
                f"{'ARRAYS-IDENTICAL' if same else 'DIFFERENT'} {f.name}: {arrays} arrays; "
                f"bytes {'identical' if sha(f) == sha(new / f.name) else 'differ (zip timestamps)'}"
            )
            if not same:
                FAIL.append(f.name)
        else:
            compare_bytes(new / f.name, f, f"perimeter_human/{f.name}")


def stage_paired():
    root = WORK / "stage_paired"
    copy_tree(
        ["scripts/stage_boundary_paired.py", "data/boundary_alignment_2026-10-15/figure3/reference_objects.csv.gz"],
        root,
    )
    run([root / "scripts/stage_boundary_paired.py"], root)
    new, old = root / "data/boundary_paired_2026-10-22", FIG / "data/boundary_paired_2026-10-22"
    for f in sorted(old.iterdir()):
        if f.name == "README.md":
            continue
        compare_bytes(new / f.name, f, f"boundary_paired/{f.name}")


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=False)
    import bfs_figures

    print(
        "bfs_figures",
        bfs_figures.__file__,
        "python",
        sys.version.split()[0],
        "pandas",
        pd.__version__,
        "numpy",
        np.__version__,
    )
    assert bfs_figures.__file__.startswith(str(FIG)), "bfs_figures resolves outside FIGREPO"
    score_rounds()
    stage_human()
    stage_paired()
    print("FAILURES:", FAIL or "none")
    sys.exit(1 if FAIL else 0)
