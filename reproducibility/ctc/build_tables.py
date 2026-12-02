"""Build the paper's BFS-vs-HOCT CTC tables from run outputs.

This is the table part of the figure builder that produced the published package
(/mnt/f/BFS_tracking_figure/ctc_review_v2_2026-09-29/build_tracking_benchmark.py, sections 2 and 3:
"Paired CTC table" and "Held-out TRIF"). It is a line-for-line port of the code that wrote the
published CSVs: same inputs, same pandas reads, same row order, same tie rule. No tracker runs here.

    python build_tables.py --bfs-dir OUT/bfs_ctc --hoct-dir OUT/hoct_ctc \
        --trif-bfs OUT/trif_bfs/compact/out/bfs/scores.csv --trif-hoct OUT/trif_hoct/compact/out/hoct/scores.csv \
        --out tables/ [--reference /path/to/published/package]

Inputs
  --bfs-dir    folder holding the harness's ``scores*.csv`` for method ``bfs`` (score.sh writes
               scores_training.csv, scores_dev.csv, scores_heldout.csv, scores_tric.csv).
  --hoct-dir   one or more folders holding ``scores*.csv`` for method ``hoct``.
  --trif-bfs / --trif-hoct
               the compact-scored TRIF score files (one row each for 01 and 02).

Outputs (in --out)
  ctc_paired_scores.csv   38 rows: every metric for both trackers, delta CLB, CLB winner
  ctc_metric_summary.csv  All/3D/2D x 9 metrics: means and BFS wins / ties / HOCT wins (W/T/L)
  ctc_clb_headline.csv    the CLB rows of the summary (the figure's headline table)
  trif_heldout_scores.csv held-out Fluo-N3DL-TRIF, both trackers, per sequence

Ties: a sequence is a tie when the two values agree at the four displayed decimals
(|round4(BFS) - round4(HOCT)| <= 5e-5); ``*_full_precision`` columns use 1e-9 instead.

--reference DIR compares each output with the file of the same name in DIR, cell by cell, and
exits non-zero when any cell differs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["dataset", "sequence"]
METRICS = ["OP_CLB(0)", "LNK", "BIO(0)", "CT", "TF", "BC(0)", "CCA", "TRA", "DET"]
LABEL = {"OP_CLB(0)": "CLB", "BIO(0)": "BIO", "BC(0)": "BC(0)"}
TRIF_EXTRA = ["tp_div(0)", "fp_div(0)", "fn_div(0)", "AOGM"]
TRACKERS = ["BFS", "HOCT"]
# HOCT preprint 2607.11754, Sec. 4.1 and App. A: trained on these 16 CTC datasets (sequence 01 train,
# 02 validation). Never seen by HOCT: Huh7, DRO, TRIC, TRIF.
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
DATASETS_3D = [
    "Fluo-C3DH-A549",
    "Fluo-C3DL-MDA231",
    "Fluo-N3DH-CE",
    "Fluo-N3DH-CHO",
    "Fluo-N3DH-SIM+",
    "Fluo-C3DH-A549-SIM",
    "Fluo-C3DH-H157",
    "Fluo-N3DL-DRO",
    "Fluo-N3DL-TRIC",
]
DATASETS_2D = [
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
]


def fmt4(x):
    return float(f"{x:.4f}")


def read_scores(folders: list[Path], method: str) -> pd.DataFrame:
    files = [f for d in folders for f in sorted(Path(d).glob("scores*.csv"))]
    if not files:
        sys.exit(f"no scores*.csv under {[str(d) for d in folders]}; run score.sh first")
    x = pd.concat([pd.read_csv(f, dtype={"sequence": str}) for f in files], ignore_index=True)
    x = x[x.method == method]
    dup = x[x.duplicated(KEY, keep=False)]
    if len(dup):
        sys.exit(f"{method}: a sequence is scored twice under {folders}:\n{dup[KEY].to_string()}")
    return x


def paired_table(bfs: pd.DataFrame, hoct: pd.DataFrame) -> pd.DataFrame:
    d = bfs[KEY + METRICS].merge(
        hoct[KEY + METRICS], on=KEY, suffixes=("_BFS", "_HOCT"), validate="one_to_one", how="outer", indicator=True
    )
    missing = d[d["_merge"] != "both"]
    if len(missing) or len(d) != 38:
        sys.exit(f"expected 38 paired sequences, got {len(d)}; unpaired:\n{missing[KEY + ['_merge']].to_string()}")
    d = d.drop(columns="_merge")
    assert d.sequence.isin(["01", "02"]).all() and d.groupby("dataset").size().eq(2).all()
    assert set(d.dataset) == set(DATASETS_3D) | set(DATASETS_2D)
    for s in TRACKERS:
        assert d[[m + "_" + s for m in METRICS]].apply(lambda c: c.dropna().between(0, 1).all()).all()
        assert d[[m + "_" + s for m in METRICS if m not in ["BC(0)", "CCA"]]].notna().all().all()
        assert np.allclose(d["OP_CLB(0)_" + s], (d["LNK_" + s] + d["BIO(0)_" + s]) / 2, atol=1e-9, rtol=0)
    for m in ["BC(0)", "CCA"]:  # undefined only when the GT has no division / complete cycle: same for both
        assert d[m + "_BFS"].isna().equals(d[m + "_HOCT"].isna()), m
    d["dim"] = np.where(d.dataset.str.contains("3D"), "3D", "2D")
    d["hoct_training_dataset"] = d.dataset.isin(HOCT_TRAINING)
    d["delta_CLB"] = d["OP_CLB(0)_BFS"] - d["OP_CLB(0)_HOCT"]
    disp = d["OP_CLB(0)_BFS"].map(fmt4) - d["OP_CLB(0)_HOCT"].map(fmt4)
    d["CLB_winner"] = np.where(disp > 5e-5, "BFS", np.where(disp < -5e-5, "HOCT", "tie"))
    d["CLB_winner_full_precision"] = np.where(d.delta_CLB > 1e-9, "BFS", np.where(d.delta_CLB < -1e-9, "HOCT", "tie"))
    d = d.sort_values(KEY).reset_index(drop=True)
    cols = (
        KEY
        + ["dim", "hoct_training_dataset"]
        + [m + "_BFS" for m in METRICS]
        + [m + "_HOCT" for m in METRICS]
        + ["delta_CLB", "CLB_winner", "CLB_winner_full_precision"]
    )
    return d[cols]


def compare(b, h):
    dd = b.map(fmt4) - h.map(fmt4)
    return {
        "BFS_wins": int((dd > 5e-5).sum()),
        "ties": int((dd.abs() <= 5e-5).sum()),
        "HOCT_wins": int((dd < -5e-5).sum()),
        "BFS_at_least_HOCT": int((dd >= -5e-5).sum()),
        "BFS_at_least_HOCT_full_precision": int((b - h >= -1e-9).sum()),
    }


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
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


def trif_table(bfs_file: Path, hoct_file: Path) -> pd.DataFrame:
    trif = {}
    for tracker, f in zip(TRACKERS, [bfs_file, hoct_file], strict=True):
        t = pd.read_csv(f, dtype={"sequence": str})
        if "method" not in t or not (t.method == tracker.lower()).all():
            sys.exit(f"{f}: expected method {tracker.lower()!r} on every row, got {sorted(set(t.get('method', [])))}")
        assert len(t) == 2 and set(t.sequence) == {"01", "02"} and (t.dataset == "Fluo-N3DL-TRIF").all(), f
        assert np.allclose(t["OP_CLB(0)"], (t.LNK + t["BIO(0)"]) / 2, atol=1e-9, rtol=0)
        trif[tracker] = t.set_index("sequence")
    rows = []
    for seq in ["01", "02"]:
        for m in METRICS + TRIF_EXTRA:
            b, h = trif["BFS"].loc[seq, m], trif["HOCT"].loc[seq, m]
            rows.append(
                {
                    "dataset": "Fluo-N3DL-TRIF",
                    "sequence": seq,
                    "metric": LABEL.get(m, m),
                    "source_metric": m,
                    "BFS": b,
                    "HOCT": h,
                    "delta": b - h,
                }
            )
    return pd.DataFrame(rows)


def diff_against(out: Path, ref: Path, names: list[str]) -> int:
    """Cell-by-cell comparison with the published CSVs; returns the number of differing cells."""
    bad = 0
    for name in names:
        if not (ref / name).exists():
            print(f"{name}: no reference file in {ref}")
            bad += 1
            continue
        a = pd.read_csv(out / name, dtype=str, keep_default_na=False)
        b = pd.read_csv(ref / name, dtype=str, keep_default_na=False)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            print(f"{name}: shape/columns differ {a.shape} vs {b.shape}")
            bad += 1
            continue
        neq = a.ne(b)
        n = int(neq.values.sum())
        bytes_same = (out / name).read_bytes() == (ref / name).read_bytes()
        print(f"{name}: {n} differing cells; byte-identical: {bytes_same}")
        for r, c in zip(*np.nonzero(neq.values), strict=True):
            label = " ".join(str(a.iloc[r][k]) for k in a.columns[:3])
            col = a.columns[c]
            try:
                delta = f"  delta {float(a.iat[r, c]) - float(b.iat[r, c]):+.6g}"
            except ValueError:
                delta = ""
            print(f"  [{label}] {col}: reference {b.iat[r, c]} -> now {a.iat[r, c]}{delta}")
        bad += n
    return bad


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bfs-dir", type=Path, nargs="+", required=True)
    p.add_argument("--hoct-dir", type=Path, nargs="+", required=True)
    p.add_argument("--trif-bfs", type=Path, required=True)
    p.add_argument("--trif-hoct", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path, help="published package folder to diff against")
    args = p.parse_args()

    d = paired_table(read_scores(args.bfs_dir, "bfs"), read_scores(args.hoct_dir, "hoct"))
    summary = summarize(d)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "ctc_metric_summary.csv", index=False)
    d.to_csv(args.out / "ctc_paired_scores.csv", index=False)
    summary[summary.metric == "CLB"].to_csv(args.out / "ctc_clb_headline.csv", index=False)
    trif_table(args.trif_bfs, args.trif_hoct).to_csv(args.out / "trif_heldout_scores.csv", index=False)

    for _, r in summary[summary.metric == "CLB"].iterrows():
        print(
            f"{r.group:>3} n={r.n:2d}  CLB BFS {r.BFS_mean:.4f}  HOCT {r.HOCT_mean:.4f}  "
            f"W/T/L {r.BFS_wins}/{r.ties}/{r.HOCT_wins}  BFS>=HOCT {r.BFS_at_least_HOCT} "
            f"(full precision {r.BFS_at_least_HOCT_full_precision})"
        )
    print(f"tables written to {args.out}")
    if args.reference:
        names = ["ctc_paired_scores.csv", "ctc_metric_summary.csv", "trif_heldout_scores.csv"]
        n = diff_against(args.out, args.reference, names)
        print(
            "REFERENCE: IDENTICAL"
            if n == 0
            else f"REFERENCE: {n} cells differ (a missing or reshaped table counts as one)"
        )
        sys.exit(1 if n else 0)


if __name__ == "__main__":
    main()
