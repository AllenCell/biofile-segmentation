"""Compare build_tables.py output with the Figure S7 tables in bfs-paper-figures, value by value.

    python compare_s7_tables.py <build_tables --out dir> <figrepo>/data/ctc_review_2026-10-22_current

The two writers differ in layout only: the figures repo stores `sequence` as an integer (1, not
01) and its metric_summary.csv has no `source_metric` / `BFS_at_least_HOCT*` columns. Rows are
matched on (dataset, sequence) and (group, metric). Every shared column is compared: text and
counts exactly, floats to 1e-12 absolute (delta_mean is a difference of means in one writer and a
mean of differences in the other, so it agrees to rounding only). Exit 1 on any mismatch.
"""

import math
import sys
from pathlib import Path

import pandas as pd


def compare(a, b, keys, name):
    bad, worst = 0, 0.0
    a, b = a.set_index(keys), b.set_index(keys)
    if set(a.index) != set(b.index):
        print(f"{name}: row keys differ: {sorted(set(a.index) ^ set(b.index))}")
        return 1
    shared = [c for c in b.columns if c in a.columns]
    for key in b.index:
        for col in shared:
            x, y = a.at[key, col], b.at[key, col]
            if isinstance(x, float) or isinstance(y, float):
                if pd.isna(x) and pd.isna(y):
                    continue
                d = abs(float(x) - float(y))
                worst = max(worst, d)
                ok = math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-12)
            else:
                ok = str(x) == str(y)
            if not ok:
                bad += 1
                print(f"{name}: {key} {col}: {x!r} != {y!r}")
    print(f"{name}: {len(b)} rows x {len(shared)} shared columns, {bad} mismatches, max float diff {worst:.3g}")
    return bad


def main():
    built, fig = Path(sys.argv[1]), Path(sys.argv[2])
    pa = pd.read_csv(built / "ctc_paired_scores.csv", dtype={"sequence": str})
    pb = pd.read_csv(fig / "paired_scores.csv", dtype={"sequence": str})
    for p in (pa, pb):
        p["sequence"] = p.sequence.astype(int)
    bad = compare(pa, pb, ["dataset", "sequence"], "paired_scores")
    sa = pd.read_csv(built / "ctc_metric_summary.csv")
    sb = pd.read_csv(fig / "metric_summary.csv")
    bad += compare(sa, sb, ["group", "metric"], "metric_summary")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
