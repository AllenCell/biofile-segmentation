"""Recompute the numbers quoted in the S5 and membrane perimeter review legends
from the frozen figures-repo tables (CPU, read only).

usage: FIGREPO=<checkout> $FIGREPO/.venv/bin/python -I legend_numbers.py
"""

import json
import os
from pathlib import Path

import pandas as pd

D = Path(os.environ["FIGREPO"]) / "data"
ba = D / "boundary_alignment_2026-10-15"
ph = D / "perimeter_human_2026-10-23"
bp = D / "boundary_paired_2026-10-22"

print("== S5 pages 1-2 (population, CAAX) ==")
obj = pd.read_csv(ba / "figure3/reference_objects.csv.gz")
r = obj[obj.scoring.eq("restored_image")]
paired = r[r.paired]
print("stacks:", sorted(r["stack"].unique()))
per_model = paired[paired.input.eq("raw")].groupby(["power", "model"]).size()
print("paired reference cells per power/model (raw rows):", per_model.to_dict())
print("max over models per power:", per_model.groupby(level=0).max().to_dict())
any_model = paired.drop_duplicates(["stack", "gt_label"]).groupby("power").size()
print("distinct reference cells paired in >=1 model, per power:", any_model.to_dict())
retained = r.drop_duplicates(["stack", "gt_label"]).groupby("power").size()
print("distinct retained reference cells per power (after exclusions):", retained.to_dict())
prov = json.loads((ba / "figure3/provenance.json").read_text())
print("exclusions:", prov["excluded_reference_objects"])
ex = pd.read_csv(ba / "excluded_objects.csv")
ex3 = ex[ex.figure.eq("figure3") & ex["stack"].isin(r["stack"].unique())]
print(
    "figure3 excluded rows in the 8 scored stacks:",
    len(ex3),
    "by reason:",
    ex3.reason.value_counts().to_dict(),
    "by pass:",
    ex3.reviewed_in.value_counts().to_dict(),
)

shell = pd.read_csv(ba / "figure3/membrane_shell.csv")
ref = pd.read_csv(D / "figure3_reference_options_2026-09-23/matched_cpdino/reference_object_scores.csv.gz")
ref = ref[ref.retained & ref.model.eq("cpdino") & ref.input.eq("restored")][["stack", "gt_label", "local_cnr"]]
m = shell.merge(ref, on=["stack", "gt_label"], validate="one_to_one")
ratio_of_medians = m.groupby("stack").apply(
    lambda g: g.membrane_cnr.median() / g.local_cnr.median(), include_groups=False
)
median_of_ratios = m.groupby("stack").apply(lambda g: (g.membrane_cnr / g.local_cnr).median(), include_groups=False)
print("membrane/whole-cell CNR, ratio of per-stack medians:", ratio_of_medians.round(3).to_dict())
print("  range", round(ratio_of_medians.min(), 3), "-", round(ratio_of_medians.max(), 3))
print("membrane/whole-cell CNR, per-stack median of per-cell ratio:", median_of_ratios.round(3).to_dict())
print("  range", round(median_of_ratios.min(), 3), "-", round(median_of_ratios.max(), 3))
# The definition that gives the legend's 1.24-1.39x: per stack, median membrane CNR over
# median whole-cell CNR, taken over the paired restored-image rows of all four models.
pr = r[r.paired].groupby("stack")
legend_ratio = pr.local_cnr.median() / pr.local_cnr_whole_cell.median()
print("membrane/whole-cell CNR, paired restored-image rows, ratio of per-stack medians:",
      legend_ratio.round(4).to_dict())
print(f"  range {legend_ratio.min():.4f} - {legend_ratio.max():.4f}")

s = pd.read_csv(bp / "summary.csv")
for metric in ["roughness", "no_abs_offset_shared_median_um", "no_ridge_fraction_median"]:
    sub = s[s.metric.eq(metric)]
    for power in ["low", "high"]:
        p = sub[sub.power.eq(power)]
        print(
            f"{metric} {power}: median-of-stack delta {p.median_stack_delta.min():.4f} to {p.median_stack_delta.max():.4f};"
            f" every stack same sign as median: {bool(((p.max_stack_delta < 0) | (p.min_stack_delta > 0)).all())}"
        )

print("== Human perimeter comparison (S5 page 3, membrane perimeter review) ==")
prov = json.loads((ph / "provenance.json").read_text())
print(
    "guides",
    prov["guides"],
    "located",
    prov["located"],
    "cells",
    prov["cells"],
    "stacks",
    prov["stacks"],
    "rounds",
    prov["rounds"],
    "status",
    prov["human_status_counts"],
)
edges = pd.read_csv(ph / "all_edges.csv")
r2 = edges[edges.review_round.eq(2)].drop_duplicates("case_id")
r2l = r2[r2.human_status.eq("located")]
print(
    "round 2 located edges",
    len(r2l),
    "planes",
    r2l.plane_id.nunique(),
    "depth range of planes",
    r2l.depth_um.min(),
    "-",
    r2l.depth_um.max(),
    "depth bands",
    sorted(r2l.depth_band.unique()),
)
per_power = edges.drop_duplicates("case_id")
print("stacks per power:", per_power.groupby("power")["stack"].nunique().to_dict())
bc = pd.read_csv(ph / "boundary_cells.csv")
print(
    "conditional view planes",
    bc.plane_id.nunique(),
    "planes per power/model:",
    bc.groupby(["power", "model"]).plane_id.nunique().to_dict(),
)
print("excluded:", [c["plane_id"] for c in prov["conditional_boundary_view"]["excluded_cells"]])
# raw - restored improvement, cells averaged within stack, then stacks equally (as the figure aggregates CNR)
bc["improvement_nm"] = (bc.raw_um - bc.restored_um) * 1000
stack_means = bc.groupby(["power", "model", "stack"]).improvement_nm.mean().groupby(["power", "model"]).mean()
cell_means = bc.groupby(["power", "model"]).improvement_nm.mean()
print("raw-restored mean error (nm), equal-stack mean:", stack_means.round(0).to_dict())
print("raw-restored mean error (nm), cell mean:", cell_means.round(0).to_dict())
# The definition that gives the S5 legend's "190-280 nm in the human comparison":
# median over conditional-view cell planes of (raw - restored) mean error, low irradiance.
cell_medians = bc.groupby(["power", "model"]).improvement_nm.median()
print("raw-restored mean error (nm), median over cell planes:", cell_medians.round(1).to_dict())
ex = json.loads((ph / "examples.json").read_text())
print("examples:", len(ex), [(e["power"], e["depth_band"], e["plane_id"]) for e in ex])
