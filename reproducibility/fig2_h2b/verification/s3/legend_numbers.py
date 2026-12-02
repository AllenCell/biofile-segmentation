"""Recompute every number in the Figure S3 legend from the frozen S3 tables.

Scoring: restored_image (both inputs' masks against the restored H2B edge map),
paired objects only, as render_v2 plots them.
usage: python legend_numbers.py <bfs-paper-figures checkout>
"""

import json
import sys
from pathlib import Path

import pandas as pd

repo = Path(sys.argv[1])
d = repo / "data/boundary_alignment_2026-10-15"
t = pd.read_csv(d / "figure2/reference_objects.csv.gz")
c = pd.read_csv(d / "figure2/curves.csv")
prov = json.loads((d / "figure2/provenance.json").read_text())
r = t[(t.scoring == "restored_image") & t.paired]
c = c[c.scoring == "restored_image"]

n = r[["power", "stack", "gt_label"]].drop_duplicates().groupby("power").size()
print("paired nuclei (reference objects paired for >=1 model): high", n["high"], "low", n["low"],
      "| legend 1,468 and 749")
print("stacks per irradiance:", r.groupby("power").stack.nunique().to_dict(), "| legend 4 and 4")
so = c[c.row == "signed_offset_vs_local_cnr"].groupby(["power", "condition", "x"]).y.median()
print(f"signed offset, high, restored, CNR 10.5 (median of 4 models): {so['high', 'preprocessed', 10.5]:.3f} | legend -0.25")
print(f"signed offset, high, raw, CNR 2.5 (median of 4 models): {so['high', 'raw', 2.5]:.3f} | legend +0.25")
low = so["low"]
print(f"signed offset, low, all bins and inputs (median of 4 models): {low.min():.3f} to {low.max():.3f} | legend -0.15 to +0.06")
pooled = r.groupby(["power", "condition"])[["sa_v_ratio", "no_abs_offset_lateral_median_um", "edge_fraction_of_ceiling"]].median()
print(f"SA:V ratio, low, raw vs restored (pooled median over the 4 models' paired objects): "
      f"{pooled.loc[('low', 'raw'), 'sa_v_ratio']:.3f} vs {pooled.loc[('low', 'preprocessed'), 'sa_v_ratio']:.3f} | legend 1.33 against 1.10")
print(f"lateral |offset|, low, raw vs restored (pooled median): "
      f"{pooled.loc[('low', 'raw'), 'no_abs_offset_lateral_median_um']:.3f} vs "
      f"{pooled.loc[('low', 'preprocessed'), 'no_abs_offset_lateral_median_um']:.3f} um | legend 0.31 against 0.22")
per_model = r.groupby(["power", "model", "condition"]).edge_fraction_of_ceiling.median().groupby(["power", "condition"]).median()
for p, cond, want in (("high", "preprocessed", 97), ("low", "preprocessed", 98), ("high", "raw", 97), ("low", "raw", 90)):
    print(f"fraction of edge ceiling, {p}, {cond}: median of models {per_model[p, cond]:.3f}, "
          f"pooled {pooled.loc[(p, cond), 'edge_fraction_of_ceiling']:.3f} | legend {want}%")
e = prov["excluded_reference_objects"]
print("excluded nuclei applied:", e["n_applied"], "of", e["n_listed_for_figure"], "listed | legend 26")
print("PSF FWHM lateral/axial um:", prov["psf_fwhm_um"]["lateral"], prov["psf_fwhm_um"]["axial"])
print("min objects per plotted bin:", int(c[c.model != "perfect_mask"].n.min()), "| legend at least 30")
