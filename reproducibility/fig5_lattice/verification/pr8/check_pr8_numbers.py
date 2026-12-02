"""Check the numbers the PR #8 Figure 5 prints against the tables a `bfs-figures figure-5` build wrote.

    python check_pr8_numbers.py <build dir, e.g. results/<date>/figure_5> [--expected expected_pr8_numbers.csv]

Each expected row (legend value, with its source) is read from the build's own plotting tables:
census.csv (last row), current_exclusion_summary.csv, joint_curated_checks.csv,
joint_review_metrics.csv and population_balance.csv. Values with `decimals` > 0 are compared after
rounding to that many places, as the legend prints them; counts are compared exactly.
Exit 1 on any mismatch. Standard library plus pandas only; CPU.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def computed(build):
    census = pd.read_csv(build / "census.csv").iloc[-1]
    excl = pd.read_csv(build / "current_exclusion_summary.csv").iloc[0]
    checks = pd.read_csv(build / "joint_curated_checks.csv").set_index(["tracker", "check"])
    metrics = pd.read_csv(build / "joint_review_metrics.csv").set_index("tracker")
    balance = pd.read_csv(build / "population_balance.csv").set_index("tracker")
    v = {
        ("BFS", "retained_track_ids"): census.cumulative_track_ids,
        ("HOCT", "retained_track_ids"): census.hoct_cumulative_track_ids,
        ("BFS", "raw_track_ids"): excl.raw_ids,
        ("BFS", "removed_noncell_ids"): excl.removed_ids,
        ("HOCT", "raw_track_ids"): census.original_hoct_cumulative_track_ids,
        ("budget", "expected_track_ids"): census.division_only_track_id_budget,
        ("budget", "expected_cells"): census.division_only_cell_budget,
        ("budget", "viable_cells"): census.viable_cell_budget,
        ("budget", "confirmed_divisions"): census.cumulative_confirmed_real_divisions,
        ("budget", "confirmed_apoptosis"): census.cumulative_confirmed_apoptosis,
    }
    for tracker in ("BFS", "HOCT"):
        for name, check in (
            ("division_checks", "Reviewed division checks"),
            ("followup_checks", "Tracking follow-up checks"),
            ("false_division_checks", "False-division checks"),
        ):
            v[(tracker, name + "_passed")] = checks.at[(tracker, check), "passed"]
            v[(tracker, name + "_total")] = checks.at[(tracker, check), "total"]
        m = metrics.loc[tracker]
        v[(tracker, "predicted_divisions_reviewed")] = m.predicted_divisions
        for name, col in (
            ("true_positive", "true_positive_checks"),
            ("false_negative", "false_negative_checks"),
            ("false_positive", "false_positive_checks"),
            ("true_negative", "true_negative_checks"),
            ("precision", "precision"),
            ("recall", "recall"),
            ("f1", "f1"),
        ):
            v[(tracker, name)] = m[col]
        for col in balance.columns:
            v[(tracker, col)] = balance.at[tracker, col]
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build", type=Path)
    ap.add_argument("--expected", type=Path, default=HERE / "expected_pr8_numbers.csv")
    a = ap.parse_args()
    values = computed(a.build)
    expected = pd.read_csv(a.expected)
    bad = 0
    for r in expected.itertuples():
        got = values.get((r.tracker, r.quantity))
        if got is None:
            ok = False
        elif r.decimals:
            ok = round(float(got), int(r.decimals)) == round(float(r.expected), int(r.decimals))
        else:
            ok = float(got) == float(r.expected)
        bad += not ok
        print(
            f"{'OK  ' if ok else 'DIFF'} {r.panel} {r.tracker:6} {r.quantity:34} expected={r.expected:<8} computed={got}"
        )
    reviewed = values[("BFS", "predicted_divisions_reviewed")], values[("HOCT", "predicted_divisions_reviewed")]
    print(f"predictions covered by reviewed windows: BFS {reviewed[0]}, HOCT {reviewed[1]}")
    print(f"{len(expected) - bad}/{len(expected)} PR #8 Figure 5 numbers reproduced from {a.build}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
