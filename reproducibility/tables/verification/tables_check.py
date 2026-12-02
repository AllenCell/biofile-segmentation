"""Independent checks of Tables S1-S3 against their frozen sources (CPU, read-only).

  1. Each frozen source table in the figures repo equals its run-folder copy on F: (S1, S2).
  2. Table S1 is recomputed from the two stack_scores.csv files without the builder's code, and
     compared with the published figures/table_S1.csv and with the AP@0.5 means that the
     Figure 2 and Figure 3 guides of PR #841 list.
  3. Table S2 equals the three stack_scores.csv files concatenated, with *_path columns dropped.
  4. Table S3 rows equal comparison_metrics.csv joined to the population balance, and every row
     satisfies initial + divisions + later starts - ends = final cells.

Run from the figures repo root:  uv run --frozen python <this file>
"""

import hashlib
import sys
from pathlib import Path

import pandas as pd

D = Path("data")
FIG = Path("figures")
bad = []


def check(ok, msg):
    print(("ok   " if ok else "FAIL ") + msg)
    if not ok:
        bad.append(msg)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# 1. Frozen sources equal the run folders.
pairs = {
    D
    / "figure2_reference_options_2026-09-23/matched_cpdino/stack_scores.csv": "/mnt/f/BFS_figure2_reference_options_20260923/tables/stack_scores.csv",
    D
    / "figure3_reference_options_2026-09-23/matched_cpdino/stack_scores.csv": "/mnt/f/BFS_figure3_reference_options_20260923/tables/stack_scores.csv",
    D / "figure4_ablation_2026-09-23/stack_scores.csv": "/mnt/f/BFS_figure4_ablation_20260923/tables/stack_scores.csv",
}
for frozen, run in pairs.items():
    check(sha(frozen) == sha(run), f"{frozen} == {run}  ({sha(frozen)[:16]})")

# 2. Table S1, recomputed.
published = pd.read_csv(FIG / "table_S1.csv")
rows = []
for number in (2, 3):
    s = pd.read_csv(D / f"figure{number}_reference_options_2026-09-23/matched_cpdino/stack_scores.csv")
    assert len(s) == 400
    means = s[s.model != "cpdino"].groupby(["power", "input", "model"]).ap50.mean()
    for (power, inp), group in means.groupby(level=[0, 1]):
        n_scenes = s[(s.model != "cpdino") & (s.power == power) & (s.input == inp)]["stack"].nunique()
        rows.append((number, power, inp, n_scenes, len(group), group.min(), group.max()))
for number, power, inp, n, k, lo, hi in rows:
    p = published[(published.figure == number) & (published.irradiance == power) & (published.input == inp)]
    check(
        len(p) == 1
        and int(p.scenes.iloc[0]) == n
        and int(p.nonreference_models.iloc[0]) == k
        and abs(p.ap50_min.iloc[0] - lo) < 5e-7
        and abs(p.ap50_max.iloc[0] - hi) < 5e-7,
        f"S1 fig{number} {power}/{inp}: scenes {n}, models {k}, AP50 {lo:.6f}-{hi:.6f}",
    )
# AP@0.5 means listed in the PR #841 guides (fig2_h2b/README.md, fig3_caax/README.md), non-cpdino models.
guide = {
    (2, "high", "raw"): (0.7274, 0.8332),
    (2, "high", "restored"): (0.9602, 0.9670),
    (2, "low", "raw"): (0.1709, 0.5480),
    (2, "low", "restored"): (0.9496, 0.9694),
    (3, "high", "raw"): (0.895675, 0.898425),
    (3, "high", "restored"): (0.966212, 0.972065),
    (3, "low", "raw"): (0.821187, 0.834176),
    (3, "low", "restored"): (0.951787, 0.962215),
}
for number, power, inp, _, _, lo, hi in rows:
    glo, ghi = guide[(number, power, inp)]
    places = 4 if number == 2 else 6
    check(
        round(lo, places) == glo and round(hi, places) == ghi,
        f"S1 fig{number} {power}/{inp} min/max equals the PR #841 guide ({glo}/{ghi})",
    )

# 3. Table S2.
parts = []
for label, path in (
    ("Figure 2 matched benchmark", D / "figure2_reference_options_2026-09-23/matched_cpdino/stack_scores.csv"),
    ("Figure 3 matched benchmark", D / "figure3_reference_options_2026-09-23/matched_cpdino/stack_scores.csv"),
    ("Figure 4 preprocessing ablation", D / "figure4_ablation_2026-09-23/stack_scores.csv"),
):
    frame = pd.read_csv(path)
    frame.insert(0, "experiment", label)
    parts.append(frame)
expected = pd.concat(parts, ignore_index=True)
expected = expected.drop(columns=[c for c in expected if c.endswith("_path")])
s2 = pd.read_csv(FIG / "table_S2.csv")
counts = s2.experiment.value_counts().to_dict()
check(
    len(s2) == 1600
    and counts
    == {"Figure 4 preprocessing ablation": 800, "Figure 2 matched benchmark": 400, "Figure 3 matched benchmark": 400},
    f"S2 has 1600 rows: {counts}",
)
check(not any(c.endswith("_path") for c in s2), "S2 carries no *_path column")
key = ["experiment", "figure", "power", "model", "input", "stack"]
a = expected.sort_values(key).reset_index(drop=True)[list(s2.columns)]
b = s2.sort_values(key).reset_index(drop=True)
try:
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    check(True, "S2 equals the three stack_scores.csv files concatenated (sorted, *_path dropped)")
except AssertionError as error:
    check(False, f"S2 content: {str(error)[:200]}")

# 4. Table S3.
s3 = pd.read_csv(FIG / "table_S3.csv")
L = D / "lattice_tracking_2026-10-06"
metrics = pd.read_csv(L / "rejoin_fix_full_2026-10-22/comparison_metrics.csv")
check(list(s3.tracker) == list(metrics.tracker), f"S3 trackers {list(s3.tracker)}")
for col in metrics.columns:
    if col == "tracker":
        continue
    x = s3[col].fillna("").astype(str).tolist()
    y = metrics[col].fillna("").astype(str).tolist()
    check(x == y, f"S3 column {col} equals rejoin_fix_full_2026-10-22/comparison_metrics.csv")
check(
    (
        (
            s3.initial_cells
            + s3.predicted_divisions_accounting
            + s3.later_starts_without_parent
            - s3.ends_without_children
        )
        == s3.final_cells
    ).all(),
    "S3 population balance holds on every row",
)
check(
    (s3.predicted_divisions == s3.predicted_divisions_accounting).all(),
    "S3 predicted divisions equal in the event table and the accounting",
)
check(
    s3.set_index("tracker").shown_in_figure_5.to_dict()
    == {"BFS original": False, "BFS rerun": False, "HOCT": True, "BFS merge fix": False, "BFS rejoin fix": True},
    "S3 marks BFS rejoin fix and HOCT as the Figure 5 pair",
)
print(
    s3[
        [
            "tracker",
            "true_positive_checks",
            "false_negative_checks",
            "false_positive_checks",
            "true_negative_checks",
            "f1",
            "track_ids",
            "final_cells",
        ]
    ].to_string(index=False)
)
print(f"\n{len(bad)} failure(s)")
sys.exit(1 if bad else 0)
