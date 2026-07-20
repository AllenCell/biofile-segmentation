#!/usr/bin/env python
"""Backfill the ``intrinsic_cnr`` column into existing ``volumetric_object_eval.csv`` results
WITHOUT re-running any do_3D segmentation.

``intrinsic_cnr`` is model- and prediction-independent — it is just the CNR of the raw
(intrinsic) image per ground-truth object. A reference eval table whose ``cnr`` was computed
on the raw image (e.g. the raw condition's table) therefore already holds it, so we build a
``(scene, gt_label) -> cnr`` lookup from that table and join it into every target table, then
regenerate an ``accuracy_vs_intrinsic_cnr`` plot next to each. Use this only for results
produced before the column existed; new ``eval_models.py`` runs emit ``intrinsic_cnr`` natively.

Usage:
  python scripts/backfill_intrinsic_cnr.py \
    --lut-from ".../eval_raw_models_25stacks/raw/model_cpdino/volumetric_object_eval.csv" \
    --results-dir ".../training"
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

SCENE_RE = re.compile(r"(S\d+_C\d+_T\d+)")


def scene(volume: object) -> str:
    """Extract the BFS scene token (e.g. ``S0_C1_T0001``) from a volume name; identity if none."""
    m = SCENE_RE.search(str(volume))
    return m.group(1) if m else str(volume)


def build_lut(records: list[dict]) -> dict[tuple[str, int], float]:
    """Build a ``(scene, gt_label) -> intrinsic CNR`` lookup from reference-table rows."""
    lut: dict[tuple[str, int], float] = {}
    for r in records:
        try:
            lut[(scene(r["volume"]), int(float(r["gt_label"])))] = float(r["cnr"])
        except (KeyError, ValueError, TypeError):
            continue
    return lut


def intrinsic_cnr_for(volumes, gt_labels, lut: dict[tuple[str, int], float]) -> list[float]:
    """Map (volume, gt_label) pairs to their intrinsic CNR via the lookup (NaN if absent)."""
    out: list[float] = []
    for v, g in zip(volumes, gt_labels):
        out.append(lut.get((scene(v), int(g)), float("nan")))
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Backfill intrinsic_cnr into volumetric_object_eval.csv results.")
    ap.add_argument("--lut-from", required=True, help="reference volumetric_object_eval.csv whose cnr = raw-image CNR")
    ap.add_argument("--results-dir", required=True, help="dir tree to search for volumetric_object_eval.csv targets")
    args = ap.parse_args(argv)

    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import pandas as pd

    from bfs2.training.volumetric_eval import plot_accuracy_vs

    with open(args.lut_from) as f:
        lut = build_lut(list(csv.DictReader(f)))
    print(f"intrinsic-CNR LUT: {len(lut)} (scene,label) entries from {args.lut_from}", flush=True)

    targets = sorted(Path(args.results_dir).rglob("volumetric_object_eval.csv"))
    for csv_path in targets:
        df = pd.read_csv(csv_path)
        if "volume" not in df or "gt_label" not in df:
            print(f"  SKIP {csv_path} (no volume/gt_label)", flush=True)
            continue
        df["intrinsic_cnr"] = intrinsic_cnr_for(df["volume"], df["gt_label"], lut)
        df.to_csv(csv_path, index=False)
        plot_accuracy_vs(
            df,
            "intrinsic_cnr",
            csv_path.parent / "accuracy_vs_intrinsic_cnr.png",
            xlabel="intrinsic CNR (raw image)",
            x_min=0.1,
        )
        miss = int(df["intrinsic_cnr"].isna().sum())
        print(f"  {csv_path.parent}: +intrinsic_cnr ({len(df)} obj, {miss} unmatched)", flush=True)
    print(f"backfilled {len(targets)} table(s) — no segmentation re-run", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
