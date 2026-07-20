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


def rank_arms(out_root: Path, arms: list[tuple[str, str]]) -> pd.DataFrame:
    """Build an AP@0.5-ranked table for ``arms`` = list of (arm_id, model_name)."""
    rows = []
    for arm_id, model_name in arms:
        model_dir = out_root / "training" / model_name
        rows.append(
            {
                "arm": arm_id,
                "AP@0.5": ap_at_0_5(model_dir),
                "depth_acc(mean)": mean_depth_accuracy(model_dir),
                "model": model_name,
            }
        )
    df = pd.DataFrame(rows, columns=["arm", "AP@0.5", "depth_acc(mean)", "model"])
    if not df["AP@0.5"].notna().any():
        raise ValueError(
            "No arm has a valid AP@0.5 result — check that --seg-eval produced accuracy_vs_iou.csv "
            "for each run (all arms are missing the 0.5 IoU row or the CSV)."
        )
    return df.sort_values(["AP@0.5", "depth_acc(mean)"], ascending=False).reset_index(drop=True)


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        print(__doc__)
        return 2
    out_root, phase = Path(argv[1]), argv[2]
    arms = [(a.split("=", 1)[0], a.split("=", 1)[1]) for a in argv[3:]]
    ranked = rank_arms(out_root, arms)
    print(f"\n===== {phase}: ranked by held-out AP@0.5 (tiebreak: depth accuracy) =====")
    print(ranked.to_string(index=False))
    winner = ranked.iloc[0]
    print(f"\nWINNER: {winner['arm']}  (AP@0.5={winner['AP@0.5']:.4f}, depth_acc={winner['depth_acc(mean)']:.3f})\n")
    print(winner["arm"])  # last line: machine-readable winner id
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
