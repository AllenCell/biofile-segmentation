#!/usr/bin/env python3
"""Rank label-free loss-sweep arms by held-out segmentation AP@0.5.

Reads each arm's ``--seg-eval`` outputs written under ``<OUT>/training/<model_name>/``:
``accuracy_vs_iou.csv`` (AP by IoU threshold) and ``accuracy_vs_depth_and_cnr.csv``
(accuracy vs z-centroid depth). Prints a table ranked by AP@0.5 (tiebreak: mean
depth accuracy) and echoes the winning arm id on the last line so a shell can capture it.

Usage:
    python collate_ap.py <OUT> <phase-label> <arm_id>=<model_name> [<arm_id>=<model_name> ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def ap_at_0_5(model_dir: Path) -> float:
    """Held-out AP@0.5 from a run's accuracy_vs_iou.csv, or NaN if absent."""
    iou = model_dir / "accuracy_vs_iou.csv"
    if not iou.exists():
        return float("nan")
    df = pd.read_csv(iou)
    match = df[df["iou_threshold"] == 0.5]
    return float(match["average_precision"].iloc[0]) if len(match) else float("nan")


def mean_depth_accuracy(model_dir: Path) -> float:
    """Mean accuracy-vs-depth (fraction matched across z-centroid bins), or NaN if absent."""
    dc = model_dir / "accuracy_vs_depth_and_cnr.csv"
    if not dc.exists():
        return float("nan")
    df = pd.read_csv(dc)
    depth = df[df["row"] == "accuracy_vs_z_centroid_um"]
    return float(depth["y"].mean()) if len(depth) else float("nan")


def mitotic_recall_at_0_5(model_dir: Path) -> float:
    """Held-out MITOTIC recall@0.5 from a run's recall_vs_iou_by_class.csv, or NaN if absent.

    This is the phenotype-subset metric (fraction of mitotic gold nuclei recovered at IoU>=0.5),
    written only when a classifier predictions CSV tagged the eval objects. It is the metric the
    mitotic-oversampling scan should rank on — global AP@0.5 barely moves for rare mitotics.
    """
    rc = model_dir / "recall_vs_iou_by_class.csv"
    if not rc.exists():
        return float("nan")
    df = pd.read_csv(rc)
    m = df[(df["gt_class"] == "mitotic") & (df["iou_threshold"] == 0.5)]
    return float(m["recall"].iloc[0]) if len(m) else float("nan")


def rank_arms(out_root: Path, arms: list[tuple[str, str]], rank_by: str = "AP@0.5") -> pd.DataFrame:
    """Build a ranked table for ``arms`` = list of (arm_id, model_name).

    ``rank_by`` selects the primary sort column: ``"AP@0.5"`` (default, global) or
    ``"mitotic_recall@0.5"`` (the phenotype-subset metric, for the mitotic-oversampling scan).
    """
    rows = []
    for arm_id, model_name in arms:
        model_dir = out_root / "training" / model_name
        rows.append(
            {
                "arm": arm_id,
                "AP@0.5": ap_at_0_5(model_dir),
                "mitotic_recall@0.5": mitotic_recall_at_0_5(model_dir),
                "depth_acc(mean)": mean_depth_accuracy(model_dir),
                "model": model_name,
            }
        )
    df = pd.DataFrame(rows, columns=["arm", "AP@0.5", "mitotic_recall@0.5", "depth_acc(mean)", "model"])
    if rank_by not in ("AP@0.5", "mitotic_recall@0.5"):
        raise ValueError(f"rank_by must be 'AP@0.5' or 'mitotic_recall@0.5', got {rank_by!r}.")
    if not df[rank_by].notna().any():
        raise ValueError(
            f"No arm has a valid {rank_by} result — check that --seg-eval produced the metric "
            f"(mitotic_recall@0.5 needs a classifier predictions CSV; AP@0.5 needs accuracy_vs_iou.csv)."
        )
    tiebreak = "AP@0.5" if rank_by == "mitotic_recall@0.5" else "depth_acc(mean)"
    return df.sort_values([rank_by, tiebreak], ascending=False).reset_index(drop=True)


def main(argv: list[str]) -> int:
    # Optional leading --rank-by=mitotic_recall|ap flag; default ranks on global AP@0.5.
    rank_by = "AP@0.5"
    rest = list(argv[1:])
    if rest and rest[0].startswith("--rank-by="):
        choice = rest.pop(0).split("=", 1)[1].lower()
        if choice in ("mitotic", "mitotic_recall", "mitotic_recall@0.5"):
            rank_by = "mitotic_recall@0.5"
        elif choice in ("ap", "ap@0.5", "ap_at_0.5"):
            rank_by = "AP@0.5"
        else:
            print(f"unknown --rank-by={choice!r}; use 'ap' or 'mitotic_recall'", file=sys.stderr)
            return 2
    if len(rest) < 3:
        print(__doc__)
        return 2
    out_root, phase = Path(rest[0]), rest[1]
    arms = [(a.split("=", 1)[0], a.split("=", 1)[1]) for a in rest[2:]]
    ranked = rank_arms(out_root, arms, rank_by=rank_by)
    print(f"\n===== {phase}: ranked by held-out {rank_by} =====")
    print(ranked.to_string(index=False))
    winner = ranked.iloc[0]
    print(
        f"\nWINNER: {winner['arm']}  (ranked by {rank_by}={winner[rank_by]:.4f}; "
        f"AP@0.5={winner['AP@0.5']:.4f}, mitotic_recall@0.5={winner['mitotic_recall@0.5']:.4f})\n"
    )
    print(winner["arm"])  # last line: machine-readable winner id
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
