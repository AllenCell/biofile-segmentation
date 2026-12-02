"""Mean AP@0.5 per cohort x model x stage from two stack_scores.csv files, side by side (CPU, pandas).

Re-derives the guide's "Expected outputs" table from the published (PR #8) and the republished (PR #17, figures
main) scores, checks each against its own model_summary.csv, and counts the empty predictions.

usage: python -I ap50_means.py <PR #8 stack_scores.csv> <its model_summary.csv> <republished stack_scores.csv>
                               <its model_summary.csv>
"""

import sys

import pandas as pd

COHORT = {(2, "high"): "H2B high", (2, "low"): "H2B low", (3, "high"): "CAAX high", (3, "low"): "CAAX low"}
STAGES = ["raw", "br", "br_atten", "restored"]


def means(scores_csv, summary_csv):
    s = pd.read_csv(scores_csv)
    assert len(s) == 800 and s.groupby(["figure", "power", "model", "input"]).size().eq(25).all()
    m = s.groupby(["figure", "power", "model", "input"]).ap50.mean()
    summ = pd.read_csv(summary_csv, header=[0, 1], index_col=[0, 1, 2, 3])
    ref = summ[("ap50", "mean")]
    ref.index = ref.index.set_levels([ref.index.levels[0].astype(int), *ref.index.levels[1:]])
    gap = float((m - ref.reindex(m.index)).abs().max())
    empty = int((s.n_prediction_scored == 0).sum())
    return m, gap, empty


old, gap_old, e_old = means(sys.argv[1], sys.argv[2])
new, gap_new, e_new = means(sys.argv[3], sys.argv[4])
print(f"max |mean - model_summary|: published {gap_old:.1e}, republished {gap_new:.1e}")
print(f"empty predictions: published {e_old}, republished {e_new}")
print("| Cohort | Model | raw | br | br_atten | restored |")
print("|---|---|---|---|---|---|")
for (fig, power), name in COHORT.items():
    for model in ("cpsam", "cpdino"):
        cells = [f"{old[(fig, power, model, st)]:.4f} → {new[(fig, power, model, st)]:.4f}" for st in STAGES]
        print(f"| {name} | {model} | " + " | ".join(cells) + " |")
d = (new - old).abs()
print(f"largest |change|: {d.max():.4f} at {d.idxmax()}; cpdino largest {d.xs('cpdino', level=2).max():.4f}")
