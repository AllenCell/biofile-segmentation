"""Rebuild the Fig 6 curated lineage (Liberali W1-P11 roi00) from the tracked runs and the reviewer's answers.

    python run_curation.py --root WORK [--link-from PROJECT] [--checks] [--override-run RUN]

WORK must hold the four BFS tracking runs the curation reads, under the original project layout:

    sweeps/seg/H4_minv100/{tracked,configs}              hand-edit base (T7-T824)
    sweeps/seg/B2_bfs_mitotic_group/{tracked,configs}    the run the queue answers were made on (T7-T824)
    sweeps/seg/M5_mitofix/tracked                        the prototype run (only for --checks)
    sweeps/seg/B4_bfs_T1_600/{tracked,segmented,configs} the figure's run (T1-T600)
    sweeps/seg/G_seg_a/segmented                         the T1-T6 masks the progenitor block was assigned on
    sweeps/seg/H_trk7_v4/preprocessed                    denoised C0 (only for --checks)

``--link-from PROJECT`` makes those as read-only symlinks into an existing project (the original
Project_Liberali_Organoid folder, or a reproduction laid out by ../setup_work.py tracking). Nothing is ever written
through them. Step 0 writes every curation decision from liberali_curation_annotations.csv (the single source of
truth) into WORK/annotations/ in the per-step file layout, checked byte for byte against SOURCE_SHA256.txt, and
copies each file to where its step reads it. Every step below then runs in order with CURATION_ROOT=WORK, and the
outputs are checked against expected_sha256.txt.

``--checks`` also rebuilds the two review queues the reviewer answered (M5 and B2) and the M5 -> B2 answer carry-over,
in WORK/checks/, and compares them with what the reviewer saw. ``--override-run`` runs verify_override_run.py on a
BFS run made with the final lineage_override.csv (e.g. B7_bfs_T1_600_override_resolved).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ANNOTATIONS = HERE / "liberali_curation_annotations.csv"
SOURCE_SHA256 = HERE / "SOURCE_SHA256.txt"
EXPECTED = HERE / "expected_sha256.txt"
SEG = Path("sweeps/seg")
POS = "FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0"
T_FIG = "600"
# B2's corrected table was built at 2026-10-12 16:14:28. The five queue_answers.csv rows saved after that (17:44-17:53)
# answer the open-points sheet; step 6 applies them (the open_point_edit rows Q1-Q4 and D26), so step 3 reads the
# answers as they were when it ran. Dropping them changes no table, only three SKIPPED lines in its log.
B2_ANSWERS_CUTOFF = "2026-10-12T16:14:28"

LINKS = {
    "H4_minv100": ("tracked", "configs", "paths_csv", "segmented", "preprocessed"),
    "B2_bfs_mitotic_group": ("tracked", "configs", "paths_csv", "segmented", "preprocessed"),
    "M5_mitofix": ("tracked", "configs", "paths_csv", "segmented", "preprocessed"),
    "B4_bfs_T1_600": ("tracked", "configs", "paths_csv", "segmented", "preprocessed"),
    "G_seg_a": ("segmented",),
    "H_trk7_v4": ("preprocessed",),
}
REQUIRED = [
    SEG / "H4_minv100/tracked" / POS / "tracking_data.json",
    SEG / "H4_minv100/configs/processing_parameters.csv",
    SEG / "B2_bfs_mitotic_group/tracked" / POS / "tracking_data.json",
    SEG / "B2_bfs_mitotic_group/configs/processing_parameters.csv",
    SEG / "B4_bfs_T1_600/tracked" / POS / "object_id_to_track_id.csv",
    SEG / "B4_bfs_T1_600/segmented/FixedOffsetCorrected_Crop_3d_flows/fused.ome_S0/fused.ome_S0_C0_T0007_cp_masks.tif",
    SEG / "G_seg_a/segmented/FixedOffsetCorrected_Crop_3d_flows/fused.ome_S0/fused.ome_S0_C0_T0006_cp_masks.tif",
]
DERIVED = [
    SEG / "H4_minv100/lineage_edits/corrected_t400",
    SEG / "B2_bfs_mitotic_group/lineage_edits/corrected",
    SEG / "B2_bfs_mitotic_group/lineage_edits/final",
    SEG / "B2_op",
    SEG / "B4_op",
    Path("analysis/figures"),
    Path("checks"),
    Path("annotations"),
]


def link_inputs(root: Path, project: Path) -> None:
    for run, subs in LINKS.items():
        for sub in subs:
            src = project / SEG / run / sub
            if not src.exists():
                continue
            dst = root / SEG / run / sub
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.symlink_to(src.resolve(), target_is_directory=True)


def explode(root: Path) -> Path:
    """Step 0: the single annotations CSV -> the per-step input files, verified against SOURCE_SHA256.txt."""
    out = root / "annotations"
    print(f"\n=== 0 explode {ANNOTATIONS.name} -> {out}", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(HERE / "explode_annotations.py"),
            "--csv",
            str(ANNOTATIONS),
            "--out",
            str(out),
            "--check",
            str(SOURCE_SHA256),
        ],
        check=True,
    )
    return out


def stage_inputs(root: Path, ann: Path) -> None:
    """Copy each exploded decision file to where its step reads it."""
    for name in (
        "H4_minv100/lineage_edits/edits.csv",
        "H4_minv100/lineage_edits/progenitor_graft.csv",
        "B2_bfs_mitotic_group/lineage_edits/open_point_edits.csv",
        "B2_bfs_mitotic_group/lineage_edits/review/answer_overrides.csv",
    ):
        (root / SEG / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ann / name, root / SEG / name)
    name = "B2_bfs_mitotic_group/lineage_edits/review/queue_answers.csv"
    answers = pd.read_csv(ann / name, keep_default_na=False, dtype=str)
    answers[answers.saved_at <= B2_ANSWERS_CUTOFF].to_csv(root / SEG / name, index=False)


def run(root: Path, step: str, script: str, *args: str) -> None:
    print(f"\n=== {step}: {script} {' '.join(args)}", flush=True)
    env = {**os.environ, "CURATION_ROOT": str(root), "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([sys.executable, str(HERE / script), *args], cwd=root, env=env, check=True)


def link(dst: Path, src: Path) -> None:
    """Read-only input: an absolute symlink to the resolved source folder (skipped when the source is absent)."""
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src.resolve(), target_is_directory=True)


def chain(root: Path) -> None:
    h4 = SEG / "H4_minv100"
    run(
        root,
        "1 hand edits on H4",
        "apply_lineage_edits.py",
        str(h4 / "tracked" / POS),
        str(h4 / "lineage_edits/edits.csv"),
        str(h4 / "lineage_edits/corrected_t400"),
    )
    run(root, "2 hand tree + T1-T6 progenitor graft", "build_viewer_project.py")
    b2 = str(SEG / "B2_bfs_mitotic_group")
    run(root, "3 queue answers + H4 edits on B2", "apply_queue_answers.py", b2)
    run(root, "4 final lineage on B2 (hand tree to T400)", "build_final_lineage.py", b2, T_FIG)
    run(root, "5 B2 viewer project", "build_final_viewer_project.py", b2, T_FIG)
    run(root, "6 open points, origins, P1-P4", "apply_open_point_fixes.py", b2, str(SEG / "B2_op"))
    # B4_op: the B4 run's inputs, with the curated lineage written beside them (the scripts write only lineage_edits/)
    for sub in ("tracked", "segmented", "configs", "paths_csv"):
        link(root / SEG / "B4_op" / sub, root / SEG / "B4_bfs_T1_600" / sub)
    run(root, "7 transplant B2_op -> B4_op", "transplant_lineage.py", str(SEG / "B2_op"), str(SEG / "B4_op"), T_FIG)
    run(root, "8 fragment-fold fix", "fix_fragment_folds.py", str(SEG / "B4_op"))
    run(root, "9 B4_op viewer project", "build_final_viewer_project.py", str(SEG / "B4_op"), T_FIG)
    run(root, "10 lineage tree figure", "plot_lineage_tree.py", str(SEG / "B4_op"), T_FIG)
    # the project keeps this figure as lineage_T1-600_resolved.*; its lineage_T1-600.* is the superseded truth's tree
    fig = root / "analysis/figures"
    for f in sorted(fig.glob(f"lineage_T1-{T_FIG}*")):
        f.rename(fig / f.name.replace(f"lineage_T1-{T_FIG}", f"lineage_T1-{T_FIG}_resolved"))


def checks(root: Path, ann: Path) -> None:
    """Rebuild what the reviewer answered against, in separate roots so nothing feeds back into the chain."""
    c0 = root / SEG / "H_trk7_v4/preprocessed"
    if not c0.exists() or not (root / SEG / "M5_mitofix/tracked").exists():
        print("\n=== checks skipped: they need sweeps/seg/M5_mitofix/tracked and sweeps/seg/H_trk7_v4/preprocessed")
        return
    for name, runs in (("m5_queue", ("M5_mitofix",)), ("b2_queue", ("M5_mitofix", "B2_bfs_mitotic_group"))):
        c = root / "checks" / name
        for r in ("H4_minv100", *runs):
            link(c / SEG / r / "tracked", root / SEG / r / "tracked")
        link(c / SEG / "H_trk7_v4/preprocessed", c0)
        (c / SEG / "H4_minv100/lineage_edits").mkdir(parents=True)
        shutil.copyfile(ann / "H4_minv100/lineage_edits/edits.csv", c / SEG / "H4_minv100/lineage_edits/edits.csv")

    def script(c: Path, name: str, *args: str, **env: str) -> None:
        full = {**os.environ, "CURATION_ROOT": str(c), "CUDA_VISIBLE_DEVICES": "", **env}
        subprocess.run([sys.executable, str(HERE / name), *args], cwd=c, env=full, check=True)

    print("\n=== check: the M5 review queue (what the M5 answers were made on)", flush=True)
    script(root / "checks/m5_queue", "build_review_queue.py", QUEUE_RUN=str(SEG / "M5_mitofix"))

    b2 = root / "checks/b2_queue"
    review = b2 / SEG / "M5_mitofix/lineage_edits/review"
    review.mkdir(parents=True)
    for f in ("queue_answers.csv", "queue_notes.csv", "seg_flags.csv"):
        shutil.copyfile(ann / "M5_mitofix/lineage_edits/review" / f, review / f)
    (b2 / SEG / "B2_bfs_mitotic_group/lineage_edits/review").mkdir(parents=True)
    print("\n=== check: M5 -> B2 answer carry-over (review_queue_bfs.bat ran it once, 2026-10-12 13:35)", flush=True)
    script(b2, "transfer_answers.py", str(SEG / "M5_mitofix"), str(SEG / "B2_bfs_mitotic_group"))
    stamp = re.compile(r"from M5_mitofix [0-9T:-]+")

    def answers(p: Path) -> pd.DataFrame:
        a = pd.read_csv(p, keep_default_na=False, dtype=str)
        return a.assign(note=a.note.str.replace(stamp, "from M5_mitofix <time>", regex=True))

    carried = answers(b2 / SEG / "B2_bfs_mitotic_group/lineage_edits/review/queue_answers.csv")
    b2_answers = ann / "B2_bfs_mitotic_group/lineage_edits/review/queue_answers.csv"
    now = {r.orphan: r for r in answers(b2_answers).itertuples()}
    same = [r.orphan for r in carried.itertuples() if r.orphan in now and r[1:] == now[r.orphan][1:]]
    redone = [f"{o} (re-answered {now[o].saved_at})" for o in carried.orphan if o not in same and o in now]
    print(
        f"carried-over answers identical to B2's answer file (but for the carry-over time): {len(same)} of "
        f"{len(carried)}; superseded by the reviewer's later answer on B2: {', '.join(redone) or 'none'}"
    )
    print("\n=== check: the B2 review queue (what the B2 answers were made on)", flush=True)
    script(b2, "build_review_queue.py", QUEUE_RUN=str(SEG / "B2_bfs_mitotic_group"), QUEUE_TMAX=T_FIG)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compare(root: Path, with_checks: bool) -> bool:
    ok, headline = True, None
    print("\n=== outputs vs expected_sha256.txt")
    for line in EXPECTED.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        want, rel = line.split(maxsplit=1)
        if rel.startswith("checks/") and not with_checks:
            continue
        p = root / rel
        got = sha256(p) if p.exists() else "missing"
        good = got == want
        ok &= good
        print(f"  {'OK  ' if good else 'FAIL'} {rel}" + ("" if good else f"  (got {got[:16]}, want {want[:16]})"))
        if rel.endswith("B4_op/lineage_edits/final/lineage_override.csv"):
            headline = good
    print(f"\nlineage_override.csv: {'IDENTICAL to the published curated lineage' if headline else 'DIFFERS'}")
    print("all outputs identical" if ok else "SOME OUTPUTS DIFFER")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="work folder (created if missing)")
    ap.add_argument("--link-from", type=Path, help="project to link the tracked runs from (read-only symlinks)")
    ap.add_argument("--checks", action="store_true", help="also rebuild the review queues and the M5->B2 carry-over")
    ap.add_argument("--override-run", type=Path, help="a BFS run made with the final lineage_override.csv, to verify")
    a = ap.parse_args()
    root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    stale = [str(d) for d in DERIVED if (root / d).exists()]
    if stale:
        sys.exit(f"{root} already holds outputs ({', '.join(stale)}); use a fresh folder")
    if a.link_from:
        link_inputs(root, a.link_from.resolve())
    missing = [str(p) for p in REQUIRED if not (root / p).exists()]
    if missing:
        sys.exit("missing inputs under the work root:\n  " + "\n  ".join(missing))
    ann = explode(root)
    stage_inputs(root, ann)
    chain(root)
    if a.checks:
        checks(root, ann)
    if a.override_run:
        run(
            root,
            "verify the override run",
            "verify_override_run.py",
            str(a.override_run.resolve()),
            str(SEG / "B4_bfs_T1_600"),
            str(SEG / "B4_op/lineage_edits/final/lineage_override.csv"),
        )
    sys.exit(0 if compare(root, a.checks) else 1)


if __name__ == "__main__":
    main()
