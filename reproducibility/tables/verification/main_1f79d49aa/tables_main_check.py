"""Tables S1-S4 as published on a bfs-paper-figures ref, checked against that ref's own data (CPU, read-only).

Everything is read with `git show <ref>:<path>`, so no checkout is needed and nothing is written. For each table:
  S1  recomputed without the builder's code (non-cpdino AP@0.5 means per model, their min and max, scene and model
      counts) from the two matched stack_scores.csv, and the training strings, against figures/table_S1.csv;
  S2  the three stack_scores.csv concatenated, *_path columns dropped, against figures/table_S2.csv (sorted);
  S3  comparison_metrics.csv joined to the population balance (plus the merge- and rejoin-fix census rows, as the
      builder makes them), the balance identity on every row, against figures/table_S3.csv;
  S4  the section row counts against the source tables the builder reads directly.
It also prints the sha256 of every published table file on each ref given.

usage:  python -I <this file> <figures repo> <ref> [<other ref> ...]
"""

import hashlib
import io
import subprocess
import sys

import pandas as pd

repo, ref, others = sys.argv[1], sys.argv[2], sys.argv[3:]
bad = []


def raw(path, at=ref):
    return subprocess.run(["git", "-C", repo, "show", f"{at}:{path}"], capture_output=True, check=True).stdout


def table(path, at=ref):
    return pd.read_csv(io.BytesIO(raw(path, at)))


def check(ok, msg):
    print(("ok   " if ok else "FAIL ") + msg)
    if not ok:
        bad.append(msg)


print(
    f"figures repo {repo}, ref {ref} = {subprocess.run(['git', '-C', repo, 'rev-parse', '--short', ref], capture_output=True, text=True).stdout.strip()}"
)
OUT = [
    "table_S1.csv",
    "table_S2.csv",
    "table_S3.csv",
    "table_S4.csv",
    "supplementary_tables.md",
    "supplementary_tables.xlsx",
]
for at in [ref, *others]:
    print(f"  {at}: " + ", ".join(f"{f} {hashlib.sha256(raw('figures/' + f, at)).hexdigest()[:16]}" for f in OUT))
D = "data/"
M2 = D + "figure2_reference_options_2026-09-23/matched_cpdino/stack_scores.csv"
M3 = D + "figure3_reference_options_2026-09-23/matched_cpdino/stack_scores.csv"
A4 = D + "figure4_ablation_2026-09-23/stack_scores.csv"
for p in (M2, M3, A4):
    print(f"  source {p} sha256 {hashlib.sha256(raw(p)).hexdigest()[:16]}")

# S1
s1 = table("figures/table_S1.csv")
for number, path in ((2, M2), (3, M3)):
    s = table(path)
    check(len(s) == 400, f"S1 fig{number}: {len(s)} score rows")
    other = s[s.model != "cpdino"]
    for (power, inp), g in other.groupby(["power", "input"]):
        means = g.groupby("model").ap50.mean()
        p = s1[(s1.figure == number) & (s1.irradiance == power) & (s1.input == inp)]
        check(
            len(p) == 1
            and int(p.scenes.iloc[0]) == g["stack"].nunique()
            and int(p.nonreference_models.iloc[0]) == means.size
            and abs(p.ap50_min.iloc[0] - means.min()) < 5e-7
            and abs(p.ap50_max.iloc[0] - means.max()) < 5e-7,
            f"S1 fig{number} {power}/{inp}: {g['stack'].nunique()} scenes, {means.size} models, "
            f"AP50 {means.min():.6f}-{means.max():.6f}",
        )
for number, text in sorted(s1.groupby("figure").training.unique().items()):
    print(f"  S1 training text, Figure {number}: {list(text)}")

# S2
parts = []
for label, path in (
    ("Figure 2 matched benchmark", M2),
    ("Figure 3 matched benchmark", M3),
    ("Figure 4 preprocessing ablation", A4),
):
    frame = table(path)
    frame.insert(0, "experiment", label)
    parts.append(frame)
expected = pd.concat(parts, ignore_index=True)
expected = expected.drop(columns=[c for c in expected if c.endswith("_path")])
s2 = table("figures/table_S2.csv")
check(
    len(s2) == 1600 and not any(c.endswith("_path") for c in s2),
    f"S2: {len(s2)} rows {s2.experiment.value_counts().to_dict()}",
)
key = ["experiment", "figure", "power", "model", "input", "stack"]
try:
    pd.testing.assert_frame_equal(
        expected.sort_values(key).reset_index(drop=True)[list(s2.columns)],
        s2.sort_values(key).reset_index(drop=True),
        check_dtype=False,
    )
    check(True, "S2 equals the three stack_scores.csv concatenated (sorted, *_path dropped)")
except AssertionError as error:
    check(False, f"S2 content: {str(error)[:300]}")

# S3
L = D + "lattice_tracking_2026-10-06/"
metrics = table(L + "rejoin_fix_full_2026-10-22/comparison_metrics.csv")
balance = table(L + "review_update_2026-10-21/comparison_population_balance.csv")
for tracker, folder in (
    ("BFS merge fix", "merge_fix_full_2026-10-21"),
    ("BFS rejoin fix", "rejoin_fix_full_2026-10-22"),
):
    census = table(L + folder + "/candidate_census.csv")
    accounts = table(L + folder + "/candidate_accounting.csv")
    first, last = census.iloc[0], census.iloc[-1]
    row = dict(
        tracker=tracker,
        initial_cells=int(first.tracked_cells),
        predicted_divisions=int(last.cumulative_predicted_divisions),
        later_starts_without_parent=int(last.cumulative_later_parentless_starts),
        ends_without_children=int(last.cumulative_ends_without_children),
        final_cells=int(last.tracked_cells),
        track_ids=int(accounts.track_identifiers.sum()),
        object_frame_observations=int(census.tracked_cells.sum()),
    )
    balance = pd.concat([balance, pd.DataFrame([row])], ignore_index=True)
mine = metrics.merge(balance, on="tracker", suffixes=("", "_accounting"), validate="one_to_one")
s3 = table("figures/table_S3.csv")
check(list(s3.tracker) == list(mine.tracker), f"S3 trackers {list(s3.tracker)}")
for col in mine.columns:
    a, b = mine[col], s3[col]
    same = a.equals(b) or (a.isna() == b.isna()).all() and ((a == b) | a.isna()).all()
    if not same:
        check(False, f"S3 column {col}: {list(a)} vs {list(b)}")
identity = s3.initial_cells + s3.predicted_divisions + s3.later_starts_without_parent - s3.ends_without_children
check((identity == s3.final_cells).all(), "S3: initial + divisions + later starts - ends = final cells on every row")
check(
    list(s3.tracker[s3.shown_in_figure_5]) == ["HOCT", "BFS rejoin fix"]
    or set(s3.tracker[s3.shown_in_figure_5]) == {"HOCT", "BFS rejoin fix"},
    "S3: Figure 5 shows HOCT and BFS rejoin fix",
)
print(
    "  S3 "
    + "; ".join(
        f"{r.tracker}: F1 {r.f1:.6f}, track ids {r.track_ids}, observations {r.object_frame_observations}"
        for r in s3.itertuples()
    )
)

# S4
s4 = table("figures/table_S4.csv")
counts = s4.experiment.value_counts().to_dict()
print(f"  S4: {len(s4)} rows {counts}")
for section, path in (
    ("Single-stack throughput", D + "performance/results.csv"),
    ("Masks-only CPU tracking", D + "tracking_ooc_2026-10-22/points.csv"),
    ("GPU object ladder", D + "tracking_fresh_2026-10-24/ladder.csv"),
    ("Out-of-core tracking 2026-10-24", D + "tracking_fresh_2026-10-24/points.csv"),
    ("In-RAM versus out-of-core identity", D + "tracking_fresh_2026-10-24/identity_gate.csv"),
    ("TensorRT rebuild reproducibility", D + "trt_reproducibility_2026-10-22/comparisons.csv"),
):
    n = len(table(path))
    check(
        counts.get(section) == n,
        f"S4 {section}: {counts.get(section)} rows = {path} ({n} rows, sha256 {hashlib.sha256(raw(path)).hexdigest()[:16]})",
    )
print(f"== {len(bad)} failures")
sys.exit(1 if bad else 0)
