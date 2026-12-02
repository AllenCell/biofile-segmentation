"""Plane and guide counts of the two perimeter-review rounds, from the committed manifests and sheets
(CPU, read only). They back the round sizes in README step 2.2a and the 28-of-32 planes of round 2.

usage: FIGREPO=<checkout> $FIGREPO/.venv/bin/python -I round_counts.py
"""

import gzip
import json
import os
from pathlib import Path

import pandas as pd

R = Path(os.environ["FIGREPO"]) / "reviews"
r2 = json.load(gzip.open(R / "perimeter-round2-validation-2026-10-23/manifest.json.gz"))["cases"]
r1 = json.load(open(R / "perimeter-validation-2026-10-23/manifest.json"))["cases"]
m2 = pd.DataFrame(r2)
planes2 = m2.drop_duplicates("plane_id")
print(
    "round2 planes", len(planes2), "guides", len(m2), "depth", round(planes2.cell_depth_um.min(), 2),
    round(planes2.cell_depth_um.max(), 2), sorted(m2.depth_band.unique()),
)
sheet2 = pd.read_csv(R / "perimeter-round2-validation-2026-10-23/ANNOTATE_PERIMETERS.csv")
s = sheet2.merge(m2[["case_id", "plane_id"]], on="case_id")
located = s.groupby("plane_id").shared_status.apply(lambda v: int(v.eq("located").sum()))
empty = sorted(located[located.eq(0)].index)
print("planes with 0 located", len(empty), empty)
m1 = pd.DataFrame(r1)
print("round1 planes", m1.plane_id.nunique(), "guides", len(m1))
